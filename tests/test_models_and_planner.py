"""Unit tests for the official LeWM wrapper, scorers, and CEM planner."""

from __future__ import annotations

import torch

from lucid_jepa.models import JEPAWorldModel, SIGReg, build_official_lewm
from lucid_jepa.models.lewm import _remap_vit_state_dict
from lucid_jepa.motivation import (
    CompositeSatisfactionScorer,
    GoalEnergyScorer,
    ManifoldPlausibilityScorer,
    TrajectorySmoothnessScorer,
)
from lucid_jepa.planning import CEMPlanner


def _make_tiny_lewm(
    img_size: int = 32,
    latent_dim: int = 16,
    action_dim: int = 2,
    stop_grad: bool = False,
) -> JEPAWorldModel:
    lewm = build_official_lewm(
        action_dim=action_dim,
        history_size=4,
        embed_dim=latent_dim,
        encoder_cfg={
            "size": "tiny",
            "patch_size": 8,
            "image_size": img_size,
            "pretrained": False,
            "use_mask_token": False,
            "hidden_size": latent_dim,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "intermediate_size": latent_dim * 2,
        },
        predictor_cfg={
            "depth": 2,
            "heads": 2,
            "mlp_dim": 32,
            "dim_head": 16,
            "dropout": 0.0,
            "emb_dropout": 0.0,
        },
        action_encoder_cfg={
            "input_dim": action_dim,
            "smoothed_dim": action_dim,
            "emb_dim": latent_dim,
            "mlp_scale": 2,
        },
        projector_cfg={"hidden_dim": 32, "use_batch_norm": True},
        pred_proj_cfg={"hidden_dim": 32, "use_batch_norm": True},
    )
    return JEPAWorldModel(
        lewm=lewm,
        latent_dim=latent_dim,
        history_size=4,
        sigreg=SIGReg(knots=9, num_proj=32),
        sigreg_weight=0.09,
        stop_grad=stop_grad,
    )


def test_published_lewm_pusht_param_count() -> None:
    lewm = build_official_lewm(action_dim=10, history_size=3, embed_dim=192)
    total_params = sum(p.numel() for p in lewm.parameters())
    assert 15_000_000 <= total_params <= 25_000_000, f"Unexpected param count: {total_params}"
    enc_params = sum(p.numel() for p in lewm.encoder.parameters())
    assert 5_000_000 <= enc_params <= 6_500_000, f"Unexpected ViT-Tiny params: {enc_params}"


def test_encoder_shapes_and_sigreg() -> None:
    torch.manual_seed(0)
    model = _make_tiny_lewm()
    model.eval()

    obs_single = torch.randn(4, 3, 32, 32)
    with torch.no_grad():
        z_single = model.encode(obs_single)
    assert z_single.shape == (4, 16)

    obs_seq = torch.randn(2, 5, 3, 32, 32)
    z_seq = model.encode(obs_seq)
    assert z_seq.shape == (2, 5, 16)

    assert model.sigreg is not None
    reg = model.sigreg(z_seq.transpose(0, 1))
    assert reg.ndim == 0
    assert torch.isfinite(reg)
    reg.backward()
    assert model.projector.net[0].weight.grad is not None


def test_predictor_causality_and_steerable_names() -> None:
    torch.manual_seed(1)
    model = _make_tiny_lewm()
    # Break AdaLN-Zero initialization so action conditioning actively modulates output
    with torch.no_grad():
        for layer in model.predictor.transformer.layers:
            layer.adaLN_modulation[-1].weight.fill_(0.05)
    model.eval()

    z_seq = torch.randn(2, 4, 16)
    a_seq_1 = torch.randn(2, 4, 2)
    a_seq_2 = a_seq_1.clone()
    # Perturb only future actions at t >= 2
    a_seq_2[:, 2:] += 5.0

    with torch.no_grad():
        out_1 = model.predict_next(z_seq, a_seq_1)
        out_2 = model.predict_next(z_seq, a_seq_2)

    assert out_1.shape == (2, 4, 16)
    assert torch.allclose(out_1[:, :2], out_2[:, :2], atol=1e-5)
    assert not torch.allclose(out_1[:, 2:], out_2[:, 2:])

    names = model.steerable_module_names()
    assert any("action_encoder" in n for n in names)
    assert any("adaLN_modulation" in n for n in names)


def test_rollout_and_loss_backward() -> None:
    torch.manual_seed(2)
    for stop_grad in (False, True):
        model = _make_tiny_lewm(stop_grad=stop_grad)
        model.train()

        obs_seq = torch.randn(2, 5, 3, 32, 32)
        act_seq = torch.randn(2, 4, 2)
        loss, metrics = model.compute_loss(obs_seq, act_seq, rollout_horizon=2)
        assert torch.isfinite(loss)
        assert set(metrics.keys()) == {"loss", "pred_loss", "sigreg_loss"}
        loss.backward()
        assert model.pred_proj.net[0].weight.grad is not None

    model = _make_tiny_lewm()
    model.eval()
    z_0 = torch.randn(3, 16)
    actions = torch.randn(3, 6, 2)
    with torch.no_grad():
        z_hat = model.rollout(z_0, actions)
        z_hat_init = model.rollout(z_0, actions, include_init=True)
    assert z_hat.shape == (3, 6, 16)
    assert z_hat_init.shape == (3, 7, 16)
    assert torch.equal(z_hat_init[:, 0], z_0)


def test_self_satisfaction_scorers() -> None:
    goal = torch.zeros(16)
    near_traj = torch.full((1, 5, 16), 0.1)
    far_traj = torch.full((1, 5, 16), 2.0)

    goal_scorer = GoalEnergyScorer(gamma=0.9)
    assert goal_scorer.score(near_traj, z_goal=goal).score.item() > (
        goal_scorer.score(far_traj, z_goal=goal).score.item()
    )

    t = torch.linspace(0.0, 1.0, 5).view(1, 5, 1).expand(1, 5, 16)
    straight = t.clone()
    zigzag = t.clone()
    zigzag[:, 1::2] += 1.0
    smooth_scorer = TrajectorySmoothnessScorer()
    assert smooth_scorer.score(straight).score.item() > smooth_scorer.score(zigzag).score.item()

    plaus_scorer = ManifoldPlausibilityScorer(norm_threshold=1.0)
    assert plaus_scorer.score(near_traj).score.item() > plaus_scorer.score(far_traj).score.item()

    comp = CompositeSatisfactionScorer.from_weights(
        goal_weight=1.0, smoothness_weight=0.2, plausibility_weight=0.1
    )
    out = comp.score(torch.cat([near_traj, far_traj], dim=0), z_goal=goal, z_0=torch.zeros(2, 16))
    assert out.score.shape == (2,)
    assert out.score[0].item() > out.score[1].item()
    assert {"goal", "smoothness", "plausibility"}.issubset(out.components.keys())


def test_remap_vit_v4_to_v5_strict_load() -> None:
    model = _make_tiny_lewm()
    v5_sd = {k: v.detach().clone() for k, v in model.lewm.state_dict().items()}
    v5_to_v4 = (
        (".attention.q_proj.", ".attention.attention.query."),
        (".attention.k_proj.", ".attention.attention.key."),
        (".attention.v_proj.", ".attention.attention.value."),
        (".attention.o_proj.", ".attention.output.dense."),
        (".mlp.fc1.", ".intermediate.dense."),
        (".mlp.fc2.", ".output.dense."),
    )
    v4_sd: dict[str, torch.Tensor] = {}
    for k, v in v5_sd.items():
        if k.startswith("encoder.layers."):
            nk = "encoder.encoder.layer." + k[len("encoder.layers.") :]
            for new_sub, old_sub in v5_to_v4:
                if new_sub in nk:
                    nk = nk.replace(new_sub, old_sub, 1)
                    break
            v4_sd[nk] = v
        else:
            v4_sd[k] = v

    remapped = _remap_vit_state_dict(v4_sd, set(v5_sd.keys()))
    model.lewm.load_state_dict(remapped, strict=True)
    for k, v in v5_sd.items():
        assert torch.equal(model.lewm.state_dict()[k], v)


def test_cem_planner_shapes_and_bounds() -> None:
    torch.manual_seed(3)
    model = _make_tiny_lewm()
    model.eval()
    scorer = CompositeSatisfactionScorer.from_weights()
    planner = CEMPlanner(
        horizon=5,
        action_dim=2,
        num_samples=16,
        num_elites=4,
        num_iterations=2,
        action_low=-0.5,
        action_high=0.5,
    )
    z_0 = torch.randn(16)
    z_goal = torch.randn(16)
    gen = torch.Generator().manual_seed(7)
    res = planner.plan(model, z_0, scorer=scorer, z_goal=z_goal, generator=gen)

    assert res.best_action.shape == (2,)
    assert res.action_sequence.shape == (5, 2)
    assert res.imagined_latents.shape == (5, 16)
    assert res.elite_actions.shape == (4, 5, 2)
    assert torch.all(res.action_sequence >= -0.5)
    assert torch.all(res.action_sequence <= 0.5)
    planner.reset()
    assert planner._prev_mean is None
