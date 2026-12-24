"""Unit tests for mask-free Lucid-TTA, ReferenceReplayBuffer, grounded CEM, and Oracle ablation."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
import torch

from lucid_jepa.models import JEPAWorldModel, build_official_lewm
from lucid_jepa.motivation import CompositeSatisfactionScorer
from lucid_jepa.planning import CEMPlanner
from lucid_jepa.probes import SegmentationProbe
from lucid_jepa.steering import (
    LucidTTAAdapter,
    ProbeGuidedOracleAdapter,
    ReferenceReplayBuffer,
)
from lucid_jepa.steering.subspace import compute_probe_jacobian_subspace


def _make_model(dropout: float = 0.1) -> JEPAWorldModel:
    lewm = build_official_lewm(
        action_dim=2,
        history_size=4,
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
    return JEPAWorldModel(lewm=lewm, latent_dim=16, history_size=4)


def test_lucid_tta_module_is_strictly_mask_free() -> None:
    """Verify lucid_tta.py and replay_buffer.py never import probes or subspace."""
    for rel in (
        "src/lucid_jepa/steering/lucid_tta.py",
        "src/lucid_jepa/steering/replay_buffer.py",
    ):
        tree = ast.parse(Path(rel).read_text())
        imports: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imports.append(node.module)
        forbidden = [m for m in imports if "probe" in m.lower() or "subspace" in m.lower()]
        assert not forbidden, f"Mask-free module {rel} imported forbidden modules: {forbidden}"


def test_reference_replay_buffer_roundtrip_and_unlabeled_guard(tmp_path: Path) -> None:
    z0 = torch.randn(10, 16)
    acts = torch.randn(10, 3, 2)
    z_next = torch.randn(10, 3, 16)
    zh = torch.randn(10, 2, 16)
    ah = torch.randn(10, 2, 2)

    buf = ReferenceReplayBuffer(
        z0, acts, z_next, z_history=zh, action_history=ah, metadata={"src": "train"}
    )
    assert len(buf) == 10

    # Mutating caller tensor must not mutate internal buffer
    orig_val = buf.z_0[0, 0].item()
    z0[0, 0] = orig_val + 999.0
    assert buf.z_0[0, 0].item() == orig_val

    batch = buf.sample(4, device="cpu", generator=torch.Generator().manual_seed(0))
    assert batch["z_0"] is not None and batch["z_0"].shape == (4, 16)
    assert batch["actions"] is not None and batch["actions"].shape == (4, 3, 2)
    assert batch["z_history"] is not None and batch["z_history"].shape == (4, 2, 16)

    out_pt = tmp_path / "ref_buf.pt"
    buf.save(out_pt)
    loaded = ReferenceReplayBuffer.load(out_pt)
    assert torch.equal(loaded.z_0, buf.z_0)
    assert torch.equal(loaded.z_next, buf.z_next)

    with pytest.raises(ValueError, match="unlabeled"):
        ReferenceReplayBuffer(z0, acts, z_next, metadata={"gt_masks": True})


def test_lucid_tta_pcgrad_projection_orthogonality() -> None:
    g_phys = [torch.tensor([1.0, 0.0]), torch.tensor([0.0, 1.0])]
    g_goal_conflict = [torch.tensor([-2.0, 0.5]), torch.tensor([-1.0, 0.0])]
    proj, cos, did_proj = LucidTTAAdapter._project_conflicting_grad(
        g_goal=g_goal_conflict, g_phys=g_phys, use_proj=True
    )
    assert did_proj is True
    assert cos < 0.0
    dot_after = float(sum((a * b).sum().item() for a, b in zip(proj, g_phys, strict=True)))
    assert abs(dot_after) < 1e-6

    # Aligned gradients must remain unchanged
    g_goal_aligned = [torch.tensor([2.0, 0.0]), torch.tensor([0.0, 1.0])]
    proj2, cos2, did_proj2 = LucidTTAAdapter._project_conflicting_grad(
        g_goal=g_goal_aligned, g_phys=g_phys, use_proj=True
    )
    assert did_proj2 is False
    assert cos2 > 0.0
    for a, b in zip(proj2, g_goal_aligned, strict=True):
        assert torch.equal(a, b)


def test_lucid_tta_rollout_stability_under_no_grad_and_non_mutating() -> None:
    torch.manual_seed(0)
    model = _make_model()
    ref_buf = ReferenceReplayBuffer(torch.randn(6, 16), torch.randn(6, 3, 2), torch.randn(6, 3, 16))
    adapter = LucidTTAAdapter(rank=4, alpha=1.0, lr=0.05)
    adapter.set_ref_buffer(ref_buf)
    adapter.apply(model)

    snap_before = adapter.snapshot_target_weights()
    z_obs = torch.randn(1, 3, 16)
    acts = torch.randn(1, 3, 2)
    z_nxt = torch.randn(1, 3, 16)
    cand = torch.randn(5, 3, 2)

    with torch.no_grad():
        u_steer = adapter.compute_rollout_stability(
            z_init=z_obs[:, -1], candidate_actions=cand, z_obs=z_obs, actions=acts, z_next_obs=z_nxt
        )
    assert u_steer.shape == (5,)
    assert torch.isfinite(u_steer).all()
    assert (u_steer >= 0.0).all()

    for name, mod in adapter._target_layers.items():
        assert torch.equal(mod.weight.detach(), snap_before[name])
    adapter.reset()


def test_lucid_tta_backtracking_rejection_and_exact_reset() -> None:
    torch.manual_seed(1)
    model = _make_model()
    orig_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    orig_modes = {k: m.training for k, m in model.named_modules()}

    ref_buf = ReferenceReplayBuffer(torch.randn(8, 16), torch.randn(8, 3, 2), torch.randn(8, 3, 16))
    # Impossibly tight tolerance forces backtracking and clean rejection
    adapter = LucidTTAAdapter(
        rank=4,
        alpha=2.0,
        lr=0.1,
        replay_breakage_tol=-1.0,
        max_backtracks=2,
        use_replay_breakage_gate=True,
    )
    adapter.set_ref_buffer(ref_buf)
    adapter.apply(model)

    scorer = CompositeSatisfactionScorer.from_weights()
    metrics = adapter.episodic_update(
        z_obs=torch.randn(1, 3, 16),
        actions=torch.randn(1, 3, 2),
        z_next_obs=torch.randn(1, 3, 16),
        z_goal=torch.randn(16),
        scorer=scorer,
        candidate_actions=torch.randn(4, 3, 2),
        satisfaction_weight=0.1,
        num_steps=1,
        generator=torch.Generator().manual_seed(7),
    )
    assert metrics["lucid/backtracks"] == 2.0
    assert metrics["lucid/rejected"] == 1.0
    assert metrics["lucid/alpha_eff"] == 0.0
    # Rejected update must leave adapter delta exactly 0
    assert adapter.delta_l2_norm() == 0.0

    # Now allow normal update and verify exact reset & BatchNorm invariance
    adapter.replay_breakage_tol = 1e6
    metrics_ok = adapter.episodic_update(
        z_obs=torch.randn(1, 3, 16),
        actions=torch.randn(1, 3, 2),
        z_next_obs=torch.randn(1, 3, 16),
        z_goal=torch.randn(16),
        scorer=scorer,
        candidate_actions=torch.randn(4, 3, 2),
        satisfaction_weight=0.05,
        num_steps=2,
        generator=torch.Generator().manual_seed(8),
    )
    assert metrics_ok["lucid/rejected"] == 0.0
    assert adapter.delta_l2_norm() > 0.0
    assert all(torch.isfinite(torch.tensor(v)) for v in metrics_ok.values())

    adapter.reset()
    for k, orig_t in orig_state.items():
        assert torch.equal(model.state_dict()[k], orig_t), f"Mismatch after reset: {k}"
    for k, orig_m in orig_modes.items():
        assert dict(model.named_modules())[k].training == orig_m


def test_cem_planner_grounded_rehearsal_updates_warm_start() -> None:
    torch.manual_seed(2)
    model = _make_model()
    model.eval()
    scorer = CompositeSatisfactionScorer.from_weights(
        goal_weight=0.0, smoothness_weight=0.0, plausibility_weight=0.0
    )
    planner = CEMPlanner(
        horizon=3,
        action_dim=2,
        num_samples=16,
        num_elites=6,
        num_iterations=2,
        warm_start=True,
    )

    def _pen(elite_a: torch.Tensor, _det_z: torch.Tensor) -> torch.Tensor:
        # Strongly penalize positive action coordinates so grounded best moves negative
        return elite_a.mean(dim=(1, 2))

    res = planner.plan(
        model,
        z_0=torch.randn(16),
        scorer=scorer,
        z_goal=torch.zeros(16),
        generator=torch.Generator().manual_seed(11),
        grounding_penalty_fn=_pen,
        grounding_weight=10.0,
        grounded_proposal_rehearsal=True,
    )
    assert "u_ground" in res.diagnostics["components"]
    assert planner._prev_mean is not None
    # Top grounded half should have strictly lower mean than bottom half
    assert res.elite_actions[:3].mean() < res.elite_actions[3:].mean()
    assert torch.allclose(planner._prev_mean, res.elite_actions[:3].mean(dim=0), atol=1e-5)


def test_probe_guided_oracle_adapter_preserves_frozen_probe_and_logs_penalties() -> None:
    torch.manual_seed(3)
    model = _make_model()
    probe = SegmentationProbe(
        latent_dim=16, num_classes=3, mask_size=16, base_channels=16, arch="coord_res_unet"
    )
    probe.freeze()
    probe_state = {k: v.detach().clone() for k, v in probe.state_dict().items()}

    basis, _ = compute_probe_jacobian_subspace(
        probe, torch.randn(8, 16), target_classes=(1, 2), top_k=4, max_samples=8
    )
    adapter = ProbeGuidedOracleAdapter(
        rank=4, alpha=1.0, lr=0.02, protected_basis=basis, cons_weight=0.5, obs_weight=0.5
    )
    adapter.set_probe(probe, object_classes=(1, 2), wall_class=2, agent_class=1)
    adapter.apply(model)

    metrics = adapter.episodic_update(
        z_obs=torch.randn(1, 3, 16),
        actions=torch.randn(1, 3, 2),
        z_next_obs=torch.randn(1, 3, 16),
        z_goal=torch.randn(16),
        scorer=CompositeSatisfactionScorer.from_weights(),
        candidate_actions=torch.randn(4, 3, 2),
        satisfaction_weight=0.05,
        num_steps=2,
    )
    assert metrics["oracle/cons_loss"] >= 0.0
    assert metrics["oracle/obs_loss"] >= 0.0
    assert adapter.delta_l2_norm() > 0.0
    for k, orig_t in probe_state.items():
        assert torch.equal(probe.state_dict()[k], orig_t), f"Frozen probe mutated on {k}"
    adapter.reset()


def test_reference_replay_buffer_sample_disjoint_pair() -> None:
    ids = torch.arange(16, dtype=torch.float32).unsqueeze(1).expand(16, 16).clone()
    acts = torch.zeros(16, 3, 2)
    z_next = torch.zeros(16, 3, 16)
    buf = ReferenceReplayBuffer(ids, acts, z_next, metadata={"unlabeled": True})

    tr, va = buf.sample_disjoint_pair(
        6, 6, device="cpu", generator=torch.Generator().manual_seed(3)
    )
    assert tr["z_0"] is not None and va["z_0"] is not None
    tr_ids = {int(x) for x in tr["z_0"][:, 0].tolist()}
    va_ids = {int(x) for x in va["z_0"][:, 0].tolist()}
    assert len(tr_ids) == 6 and len(va_ids) == 6
    assert tr_ids.isdisjoint(va_ids)

    # Tiny buffer n=1 falls back cleanly without crashing
    buf1 = ReferenceReplayBuffer(ids[:1], acts[:1], z_next[:1])
    tr1, va1 = buf1.sample_disjoint_pair(4, 4, device="cpu")
    assert tr1["z_0"] is not None and tr1["z_0"].shape == (1, 16)
    assert va1["z_0"] is not None and va1["z_0"].shape == (1, 16)


def test_lucid_tta_uses_disjoint_ref_val_and_unit_norm_lookahead() -> None:
    torch.manual_seed(4)
    model = _make_model()
    ids = torch.arange(20, dtype=torch.float32).unsqueeze(1).expand(20, 16).clone()
    ref_buf = ReferenceReplayBuffer(ids, torch.randn(20, 3, 2), torch.randn(20, 3, 16))
    adapter = LucidTTAAdapter(rank=4, alpha=1.0, lr=0.02, ref_batch_size=6, phys_lookahead_lr=0.05)
    adapter.set_ref_buffer(ref_buf)
    adapter.apply(model)

    seen_phys: list[set[int]] = []
    seen_val: list[set[int]] = []
    orig_phys = adapter._compute_physics_loss
    orig_eval = adapter._eval_ref_loss

    def _wrap_phys(z_obs, actions, z_next_obs, ref_batch=None):
        if ref_batch is not None and ref_batch["z_0"] is not None:
            seen_phys.append({int(x) for x in ref_batch["z_0"][:, 0].tolist()})
        return orig_phys(z_obs, actions, z_next_obs, ref_batch=ref_batch)

    def _wrap_eval(ref_batch):
        if ref_batch["z_0"] is not None:
            seen_val.append({int(x) for x in ref_batch["z_0"][:, 0].tolist()})
        return orig_eval(ref_batch)

    adapter._compute_physics_loss = _wrap_phys  # type: ignore[method-assign]
    adapter._eval_ref_loss = _wrap_eval  # type: ignore[method-assign]

    metrics = adapter.episodic_update(
        z_obs=torch.randn(1, 3, 16),
        actions=torch.randn(1, 3, 2),
        z_next_obs=torch.randn(1, 3, 16),
        z_goal=torch.randn(16),
        scorer=CompositeSatisfactionScorer.from_weights(),
        candidate_actions=torch.randn(4, 3, 2),
        satisfaction_weight=0.05,
        num_steps=1,
        generator=torch.Generator().manual_seed(9),
    )
    assert len(seen_phys) >= 1 and len(seen_val) >= 1
    assert seen_phys[0].isdisjoint(seen_val[0])
    assert metrics["lucid/u_steer_mean"] > 0.0
    assert torch.isfinite(torch.tensor(metrics["lucid/u_steer_mean"]))
    adapter.reset()


def test_cem_planner_scale_matched_grounding_reranking() -> None:
    torch.manual_seed(5)
    model = _make_model()
    model.eval()
    scorer = CompositeSatisfactionScorer.from_weights(
        goal_weight=1.0, smoothness_weight=0.0, plausibility_weight=0.0
    )
    planner = CEMPlanner(
        horizon=3,
        action_dim=2,
        num_samples=16,
        num_elites=6,
        num_iterations=2,
        warm_start=False,
    )
    z0 = torch.randn(16)
    zg = torch.randn(16)

    # First run without grounding to get the top elite sequence
    res_plain = planner.plan(
        model, z_0=z0, scorer=scorer, z_goal=zg, generator=torch.Generator().manual_seed(17)
    )
    top_seq_plain = res_plain.action_sequence.clone()

    # Tiny O(1e-5) penalty that penalizes the plain #1 elite most heavily
    def _tiny_pen(elite_a: torch.Tensor, _det_z: torch.Tensor) -> torch.Tensor:
        dists = (elite_a - top_seq_plain.unsqueeze(0)).square().mean(dim=(1, 2))
        return 1e-5 * (-dists)

    res_grounded = planner.plan(
        model,
        z_0=z0,
        scorer=scorer,
        z_goal=zg,
        generator=torch.Generator().manual_seed(17),
        grounding_penalty_fn=_tiny_pen,
        grounding_weight=5.0,
        grounded_proposal_rehearsal=False,
    )
    assert not torch.allclose(res_grounded.action_sequence, top_seq_plain)
    assert "u_ground" in res_grounded.diagnostics["components"]
