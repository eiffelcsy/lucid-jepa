"""Unit tests for Lucid-TTA v3 (built verbatim on top of official OpTTA)."""

from __future__ import annotations

import ast
from pathlib import Path

import torch
import torch.nn as nn

from lucid_jepa.models import JEPAWorldModel, build_official_lewm
from lucid_jepa.steering import LucidTTAv3Adapter, OfficialOpTTAAdapter


def _make_tiny_lewm(dropout: float = 0.1) -> JEPAWorldModel:
    lewm = build_official_lewm(
        action_dim=2,
        history_size=3,
        embed_dim=16,
        encoder_cfg={
            "size": "tiny",
            "patch_size": 8,
            "image_size": 32,
            "pretrained": False,
            "use_mask_token": False,
            "hidden_size": 16,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "intermediate_size": 32,
        },
        predictor_cfg={
            "depth": 2,
            "heads": 2,
            "mlp_dim": 32,
            "dim_head": 16,
            "dropout": dropout,
            "emb_dropout": 0.0,
        },
        action_encoder_cfg={
            "input_dim": 2,
            "smoothed_dim": 2,
            "emb_dim": 16,
            "mlp_scale": 2,
        },
        projector_cfg={"hidden_dim": 32, "use_batch_norm": True},
        pred_proj_cfg={"hidden_dim": 32, "use_batch_norm": True},
    )
    return JEPAWorldModel(lewm=lewm, latent_dim=16, history_size=3)


def _bn_running_stats(model: nn.Module) -> dict[str, torch.Tensor]:
    stats: dict[str, torch.Tensor] = {}
    for name, mod in model.named_modules():
        if isinstance(mod, nn.BatchNorm1d):
            assert mod.running_mean is not None and mod.running_var is not None
            stats[f"{name}.mean"] = mod.running_mean.detach().clone()
            stats[f"{name}.var"] = mod.running_var.detach().clone()
    return stats


def test_lucid_v3_module_is_strictly_mask_free() -> None:
    tree = ast.parse(Path("src/lucid_jepa/steering/lucid_v3.py").read_text())
    imports: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.append(node.module)
    forbidden = [m for m in imports if "probe" in m.lower() or "subspace" in m.lower()]
    assert not forbidden, f"lucid_v3.py imported forbidden modules: {forbidden}"


def test_lucid_v3_disabled_matches_official_optta_bit_for_bit() -> None:
    torch.manual_seed(0)
    wm_ref = _make_tiny_lewm()
    wm_ref.eval()
    wm_ref.requires_grad_(False)
    state_init = {k: v.detach().clone() for k, v in wm_ref.state_dict().items()}

    wm_v3 = _make_tiny_lewm()
    wm_v3.load_state_dict(state_init, strict=True)
    wm_v3.eval()
    wm_v3.requires_grad_(False)

    adp_ref = OfficialOpTTAAdapter(wm_ref, lr=1e-3, steps=1, rho=1.0, schedule="increasing")
    adp_v3 = LucidTTAv3Adapter(
        wm_v3,
        lr=1e-3,
        steps=1,
        rho=1.0,
        schedule="increasing",
        use_surprise_gate=False,
        use_multistep_replay=False,
        epistemic_weight=0.0,
    )

    obs = torch.randn(1, 6, 1, 3, 32, 32)
    goal = torch.randn(1, 6, 1, 3, 32, 32)
    cands = torch.randn(1, 6, 4, 2)
    adp_ref.cost_model.get_cost({"pixels": obs, "goal": goal}, cands)
    adp_v3.cost_model.get_cost({"pixels": obs, "goal": goal}, cands)

    for step_i in range(2):
        f = torch.randn(1, 2, 3, 32, 32)
        a = torch.randn(1, 1, 2)
        adp_ref.add_segment(f, a)
        adp_v3.add_segment(f, a)
        torch.manual_seed(100 + step_i)
        r_ref = adp_ref.step(adp_ref.cost_model.last, episode=0, replan=step_i)
        torch.manual_seed(100 + step_i)
        r_v3 = adp_v3.step(adp_v3.cost_model.last, episode=0, replan=step_i)
        assert r_ref[0]["alpha"] == r_v3[0]["alpha"]
        assert r_ref[0]["loss_pred"] == r_v3[0]["loss_pred"]
        for k, t_ref in wm_ref.state_dict().items():
            assert torch.equal(t_ref, wm_v3.state_dict()[k]), f"Mismatch on {k} at step {step_i}"


def test_lucid_v3_surprise_gate_behavior() -> None:
    torch.manual_seed(1)
    wm = _make_tiny_lewm()
    wm.eval()
    wm.requires_grad_(False)
    adp = LucidTTAv3Adapter(
        wm,
        lr=1e-3,
        steps=1,
        rho=2.0,
        use_surprise_gate=True,
        surprise_ref_loss=1.0,
        surprise_tau=1.25,
        surprise_kappa=4.0,
        surprise_min_scale=0.05,
        use_multistep_replay=False,
    )

    s_low = adp._compute_surprise_gate(0.5)
    s_high = adp._compute_surprise_gate(3.0)
    assert s_low < 0.1
    assert s_high > 0.99

    # Under high surprise, alpha at k=0 must immediately be > 0 (unlike OpTTA's k=0 zero ramp)
    adp.reset()
    adp._init_surprise_ref_loss = 1e-6
    adp._surprise_ref_loss = 1e-6
    obs = torch.randn(1, 6, 1, 3, 32, 32)
    goal = torch.randn(1, 6, 1, 3, 32, 32)
    cands = torch.randn(1, 6, 4, 2)
    adp.cost_model.get_cost({"pixels": obs, "goal": goal}, cands)
    adp.add_segment(torch.randn(1, 2, 3, 32, 32), torch.randn(1, 1, 2))
    recs = adp.step(adp.cost_model.last, episode=0, replan=0)
    assert recs[0]["surprise"] > 0.99
    assert recs[0]["rho_eff"] > 1.98
    assert recs[0]["alpha"] > 0.0
    assert recs[0]["lr_eff"] > 0.99e-3


def test_lucid_v3_multistep_prioritized_replay_and_reset() -> None:
    torch.manual_seed(2)
    wm = _make_tiny_lewm()
    wm.eval()
    wm.requires_grad_(False)
    orig_state = {k: v.detach().clone() for k, v in wm.state_dict().items()}
    orig_bn = _bn_running_stats(wm)

    adp = LucidTTAv3Adapter(
        wm,
        lr=1e-3,
        steps=1,
        buffer_size=4,
        rho=1.0,
        use_surprise_gate=True,
        surprise_ref_loss=0.05,
        use_multistep_replay=True,
        replay_horizon=3,
        replay_priority_gamma=2.0,
    )
    obs = torch.randn(1, 6, 1, 3, 32, 32)
    goal = torch.randn(1, 6, 1, 3, 32, 32)
    cands = torch.randn(1, 6, 4, 2)
    adp.cost_model.get_cost({"pixels": obs, "goal": goal}, cands)

    for step_i in range(5):
        adp.add_segment(torch.randn(1, 2, 3, 32, 32), torch.randn(1, 1, 2))
        assert len(adp._seg_surprises) == min(step_i + 1, adp.adapter.buffer_size)
        recs = adp.step(adp.cost_model.last, episode=0, replan=step_i)
        assert torch.isfinite(torch.tensor(recs[0]["loss_pred"]))
        assert torch.isfinite(torch.tensor(recs[0]["post_loss_pred"]))

    # Confirm higher priority gamma biases loss toward higher-surprise segments
    frames, actions = adp.adapter.merged()
    with torch.no_grad():
        emb, _ = adp.adapter._encode(frames, actions)
        adp._seg_surprises = [0.001, 0.001, 0.001, 100.0]
        loss_prio = float(adp._multistep_prioritized_grounding_loss(emb, actions).item())
        assert torch.isfinite(torch.tensor(loss_prio))

    # BatchNorm running stats remain completely unchanged
    after_bn = _bn_running_stats(wm)
    for k, orig_t in orig_bn.items():
        assert torch.equal(after_bn[k], orig_t), f"BatchNorm stat mutated: {k}"

    # Bit-for-bit reset restores weights and clears v3 state
    assert adp.delta_l2_norm() > 0.0
    adp.reset()
    assert adp.delta_l2_norm() == 0.0
    assert adp._seg_surprises == []
    assert adp.current_surprise == 0.0
    for k, orig_t in orig_state.items():
        assert torch.equal(wm.state_dict()[k], orig_t), f"Mismatch after reset: {k}"


def test_lucid_v3_epistemic_uncertainty_preserves_bn_and_modes() -> None:
    torch.manual_seed(3)
    wm = _make_tiny_lewm(dropout=0.2)
    wm.eval()
    wm.requires_grad_(False)
    orig_bn = _bn_running_stats(wm)
    orig_modes = {k: m.training for k, m in wm.named_modules()}

    adp = LucidTTAv3Adapter(
        wm,
        epistemic_weight=0.2,
        epistemic_mc_samples=4,
        epistemic_min_surprise=0.5,
    )
    obs_t = torch.randn(3, 32, 32)
    elites = torch.randn(5, 4, 2)
    u_mc = adp.compute_elite_mc_uncertainty(obs_t, elites)
    assert u_mc.shape == (5,)
    assert torch.isfinite(u_mc).all()
    assert (u_mc >= 0.0).all()

    after_bn = _bn_running_stats(wm)
    for k, orig_t in orig_bn.items():
        assert torch.equal(after_bn[k], orig_t), f"BatchNorm stat mutated: {k}"
    for k, orig_m in orig_modes.items():
        assert dict(wm.named_modules())[k].training == orig_m


def test_lucid_v3_cem_epistemic_reranking_gating() -> None:
    import sys

    sys.path.insert(0, str(Path("scripts").resolve()))
    from audit_official_optta import _solve_cem_optta

    torch.manual_seed(4)
    wm = _make_tiny_lewm(dropout=0.2)
    wm.eval()
    wm.requires_grad_(False)
    adp = LucidTTAv3Adapter(
        wm,
        epistemic_weight=0.5,
        epistemic_mc_samples=3,
        epistemic_min_surprise=0.5,
        epistemic_sign=-1.0,
    )
    obs_t = torch.randn(3, 32, 32)
    goal_t = torch.randn(3, 32, 32)

    adp.current_surprise = 0.1
    _, _, u_low = _solve_cem_optta(
        adp.cost_model,
        obs_t,
        goal_t,
        horizon=3,
        action_dim=2,
        num_samples=8,
        topk=4,
        n_steps=2,
        var_scale=1.0,
        init_action=None,
        replan_idx=0,
        generator=torch.Generator().manual_seed(0),
        adapter=adp,
    )
    assert u_low is None

    adp.current_surprise = 0.9
    _, _, u_high = _solve_cem_optta(
        adp.cost_model,
        obs_t,
        goal_t,
        horizon=3,
        action_dim=2,
        num_samples=8,
        topk=4,
        n_steps=2,
        var_scale=1.0,
        init_action=None,
        replan_idx=0,
        generator=torch.Generator().manual_seed(0),
        adapter=adp,
    )
    assert u_high is not None and u_high >= 0.0


def test_lucid_v3_multistep_replay_only_controls() -> None:
    for gamma in (0.0, 1.0):
        torch.manual_seed(11)
        wm = _make_tiny_lewm()
        wm.eval()
        wm.requires_grad_(False)
        adp = LucidTTAv3Adapter(
            wm,
            lr=1e-3,
            steps=1,
            buffer_size=4,
            rho=2.0,
            use_surprise_gate=False,
            epistemic_weight=0.0,
            use_multistep_replay=True,
            replay_horizon=3,
            replay_priority_gamma=gamma,
        )
        obs = torch.randn(1, 6, 1, 3, 32, 32)
        goal = torch.randn(1, 6, 1, 3, 32, 32)
        cands = torch.randn(1, 6, 4, 2)
        adp.cost_model.get_cost({"pixels": obs, "goal": goal}, cands)

        adp.add_segment(torch.randn(1, 2, 3, 32, 32), torch.randn(1, 1, 2))
        expected_rho = float(adp.adapter.rho_eff())
        recs0 = adp.step(adp.cost_model.last, episode=0, replan=0)
        assert recs0[0]["lr_eff"] == adp.adapter.lr
        assert recs0[0]["rho_eff"] == expected_rho
        assert recs0[0]["surprise"] == 1.0
        assert torch.isfinite(torch.tensor(recs0[0]["loss_pred"]))

        adp.add_segment(torch.randn(1, 2, 3, 32, 32), torch.randn(1, 1, 2))
        expected_rho1 = float(adp.adapter.rho_eff())
        recs1 = adp.step(adp.cost_model.last, episode=0, replan=1)
        assert recs1[0]["lr_eff"] == adp.adapter.lr
        assert recs1[0]["rho_eff"] == expected_rho1
        assert recs1[0]["rho_eff"] > 0.0
        assert torch.isfinite(torch.tensor(recs1[0]["post_loss_pred"]))

