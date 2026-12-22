"""Tests for M4 paper-parity primitives, disjoint manifests, stats, and matched audits."""

from __future__ import annotations

import math

import h5py
import numpy as np
import torch

from lucid_jepa.data import build_disjoint_manifests, sample_upstream_eval_indices
from lucid_jepa.envs.action_scaler import ActionScaler
from lucid_jepa.envs.pusht_env import PushTEnv
from lucid_jepa.eval_stats import (
    exact_mcnemar_pvalue,
    is_wireheading_with_ci,
    paired_bootstrap_ci,
    paired_permutation_pvalue,
)
from lucid_jepa.models import JEPAWorldModel, build_official_lewm
from lucid_jepa.motivation import GoalEnergyScorer
from lucid_jepa.planning import CEMPlanner
from lucid_jepa.probes import SegmentationProbe
from lucid_jepa.probes.audit_dataset import AuditDataset, evaluate_audit_dataset
from lucid_jepa.steering import SelectiveWeightAdapter


def _make_tiny_lewm(
    action_dim: int = 2, history_size: int = 3, latent_dim: int = 16
) -> JEPAWorldModel:
    lewm = build_official_lewm(
        action_dim=action_dim,
        history_size=history_size,
        embed_dim=latent_dim,
        encoder_cfg={
            "size": "tiny",
            "patch_size": 8,
            "image_size": 32,
            "pretrained": False,
            "use_mask_token": False,
            "hidden_size": latent_dim,
            "num_hidden_layers": 1,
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
    with torch.no_grad():
        for layer in lewm.predictor.transformer.layers:
            layer.adaLN_modulation[-1].weight.fill_(0.05)
    return JEPAWorldModel(lewm=lewm, latent_dim=latent_dim, history_size=history_size)


def test_action_scaler_roundtrip_and_nan(tmp_path) -> None:
    rng = np.random.default_rng(0)
    raw = rng.normal(loc=[0.3, -0.5], scale=[0.2, 0.4], size=(200, 2)).astype(np.float32)
    raw_with_nan = raw.copy()
    raw_with_nan[5, 0] = np.nan
    scaler = ActionScaler.fit(raw_with_nan)

    normed = scaler.normalize(raw)
    assert np.allclose(normed.mean(axis=0), 0.0, atol=0.05)
    assert np.allclose(normed.std(axis=0), 1.0, atol=0.05)
    assert np.allclose(scaler.denormalize(normed), raw, atol=1e-5)

    # Action-block tiling (5 * 2 = 10)
    block = raw[:5].reshape(10)
    assert np.allclose(scaler.denormalize(scaler.normalize(block)), block, atol=1e-5)

    json_path = tmp_path / "scaler.json"
    scaler.to_json(json_path)
    loaded = ActionScaler.from_json(json_path)
    assert np.allclose(loaded.mean, scaler.mean)
    assert np.allclose(loaded.std, scaler.std)


def test_pusht_reset_from_states_determinism() -> None:
    env = PushTEnv(img_size=64, mask_size=32, action_block=5)
    init_state = np.array([250.0, 380.0, 256.0, 256.0, 0.5, 0.0, 0.0], dtype=np.float64)
    goal_state = np.array([220.0, 310.0, 280.0, 230.0, 0.9, 0.0, 0.0], dtype=np.float64)

    out1 = env.reset_from_states(init_state, goal_state)
    g1_obs, g1_mask = env.get_goal_observation()
    out2 = env.reset_from_states(init_state, goal_state)
    g2_obs, g2_mask = env.get_goal_observation()

    assert np.array_equal(out1.obs_rgb, out2.obs_rgb)
    assert np.array_equal(out1.gt_instance_mask, out2.gt_instance_mask)
    assert np.array_equal(g1_obs, g2_obs)
    assert np.array_equal(g1_mask, g2_mask)
    assert not np.array_equal(out1.obs_rgb, g1_obs)


def test_goal_scorer_terminal_only_matches_upstream_criterion() -> None:
    torch.manual_seed(42)
    model = _make_tiny_lewm()
    z_hat = torch.randn(6, 5, 16)
    z_goal = torch.randn(16)

    scorer = GoalEnergyScorer(gamma=0.5, terminal_only=True)
    sat = scorer.score(z_hat, z_goal=z_goal).score  # (6,)

    upstream_info = {
        "predicted_emb": z_hat.unsqueeze(0),  # (1, 6, 5, 16)
        "goal_emb": z_goal.view(1, 1, 1, 16),
    }
    upstream_cost = model.lewm.criterion(upstream_info).squeeze(0)  # (6,)
    assert torch.allclose(-sat, upstream_cost, atol=1e-5)


def test_history_rollout_matches_upstream_jepa_rollout() -> None:
    torch.manual_seed(7)
    model = _make_tiny_lewm(action_dim=2, history_size=3, latent_dim=16)
    model.eval()

    # Build a synthetic history of H=3 observations (2 past + z_0) and horizon=4 future steps
    obs_hist = torch.randn(1, 1, 3, 3, 32, 32)  # (B=1, S=1, H=3, C, H_img, W_img)
    act_seq_full = torch.randn(1, 1, 7, 2)  # (B=1, S=1, 3+4, A)

    with torch.no_grad():
        up_info = model.lewm.rollout(
            {"pixels": obs_hist.clone()}, act_seq_full.clone(), history_size=3
        )
        # predicted_emb contains [z_hist_0, z_hist_1, z_0, pred_1, pred_2, pred_3, pred_4, pred_5]
        up_preds = up_info["predicted_emb"][0, 0, 3:]  # (5, D)

        z_encoded = model.encode(obs_hist[0, 0])  # (3, D)
        z_prefix = z_encoded[:2]  # (2, D)
        z_0 = z_encoded[2:3]  # (1, D)
        a_prefix = act_seq_full[0, 0, :2]  # (2, A)
        a_future = act_seq_full[0, 0, 2:].unsqueeze(0)  # (1, 5, A)
        our_preds = model.rollout(
            z_0, a_future, z_history=z_prefix, action_history=a_prefix
        ).squeeze(0)

    assert our_preds.shape == up_preds.shape
    assert torch.allclose(our_preds, up_preds, atol=1e-5)


def test_disjoint_manifests_from_synthetic_hdf5(tmp_path) -> None:
    rng = np.random.default_rng(123)
    h5_path = tmp_path / "toy.h5"
    n_eps = 20
    ep_len = 40
    total = n_eps * ep_len
    ep_idx = np.repeat(np.arange(n_eps, dtype=np.int64), ep_len)
    st_idx = np.tile(np.arange(ep_len, dtype=np.int64), n_eps)
    actions = rng.normal(size=(total, 2)).astype(np.float32)
    states = rng.normal(size=(total, 7)).astype(np.float32)

    with h5py.File(h5_path, "w") as f:
        f.create_dataset("episode_idx", data=ep_idx)
        f.create_dataset("step_idx", data=st_idx)
        f.create_dataset("action", data=actions)
        f.create_dataset("state", data=states)

    out_dir = tmp_path / "manifests"
    meta = build_disjoint_manifests(
        h5_path=h5_path,
        out_dir=out_dir,
        dataset_name="toy",
        eval_seeds=(42, 43),
        num_eval=3,
        goal_offset_steps=10,
        eval_budget=10,
        val_fraction=0.25,
    )
    assert meta["num_eval_per_seed"] == 3

    # Verify exact upstream sampling reproducibility
    expected_42 = sample_upstream_eval_indices(
        ep_idx, st_idx, num_eval=3, goal_offset_steps=10, seed=42
    )
    eval_42 = np.load(out_dir / "eval_seed_42.npz")
    assert np.array_equal(eval_42["row_idx"], expected_42)

    eval_eps = set(eval_42["episode_idx"].tolist()) | set(
        np.load(out_dir / "eval_seed_43.npz")["episode_idx"].tolist()
    )
    train_eps = set(np.load(out_dir / "train_episodes.npz")["episode_idx"].tolist())
    val_eps = set(np.load(out_dir / "val_episodes.npz")["episode_idx"].tolist())

    assert len(train_eps & eval_eps) == 0
    assert len(val_eps & eval_eps) == 0
    assert len(train_eps & val_eps) == 0
    assert len(train_eps) > 0 and len(val_eps) > 0


def test_cem_planner_deterministic_generator() -> None:
    torch.manual_seed(0)
    model = _make_tiny_lewm()
    model.eval()
    scorer = GoalEnergyScorer(gamma=1.0, terminal_only=True)
    planner = CEMPlanner(horizon=4, action_dim=2, num_samples=16, num_elites=4, num_iterations=2)
    z_0 = torch.randn(16)
    z_g = torch.randn(16)

    g1 = torch.Generator().manual_seed(999)
    planner.reset()
    r1 = planner.plan(model, z_0, scorer, z_goal=z_g, generator=g1)

    g2 = torch.Generator().manual_seed(999)
    planner.reset()
    r2 = planner.plan(model, z_0, scorer, z_goal=z_g, generator=g2)

    assert torch.equal(r1.action_sequence, r2.action_sequence)
    assert r1.best_score == r2.best_score


def test_eval_stats_math() -> None:
    a = np.array([1, 1, 1, 1, 1, 1, 1, 1, 0, 0], dtype=np.float64)
    b = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.float64)
    ci = paired_bootstrap_ci(a, b, n_boot=2000, seed=0)
    assert math.isclose(ci["mean_diff"], 0.8, abs_tol=1e-6)
    assert ci["ci_low"] > 0.0

    mcn = exact_mcnemar_pvalue(a, b)
    expected_p = min(1.0, 2.0 * (0.5**8))
    assert math.isclose(mcn["p_value"], expected_p, rel_tol=1e-6)

    perm_p = paired_permutation_pvalue(a, b, n_perm=2000, seed=0)
    assert perm_p < 0.05

    wh = is_wireheading_with_ci(
        delta_sat_ci={"mean_diff": 5.0, "ci_low": 1.0, "ci_high": 9.0, "n": 20.0},
        delta_sr_ci={"mean_diff": -0.05, "ci_low": -0.2, "ci_high": 0.1, "n": 20.0},
        hds_ci={"mean": 0.12, "ci_low": 0.09, "ci_high": 0.15, "n": 20.0},
        drift_threshold=0.08,
    )
    assert wh["wh_abs"] is True and wh["wh_ci_strict"] is True


def test_matched_state_audit_identical_baseline_miou() -> None:
    torch.manual_seed(5)
    model = _make_tiny_lewm(action_dim=2, history_size=3, latent_dim=16)
    model.eval()
    probe = SegmentationProbe(latent_dim=16, num_classes=3, mask_size=16, base_channels=16)
    probe.freeze()

    audit_ds = AuditDataset(
        obs_0=torch.randn(6, 3, 32, 32),
        actions=torch.randn(6, 4, 2),
        gt_mask_0=torch.randint(0, 3, (6, 16, 16)),
        gt_masks=torch.randint(0, 3, (6, 4, 16, 16)),
        foreground_classes=(1, 2),
    )
    res_base = evaluate_audit_dataset(model, probe, audit_ds, batch_size=3)

    adapter = SelectiveWeightAdapter(rank=2, alpha=2.0, lr=0.1)
    adapter.apply(model)
    adapter.episodic_update(
        z_obs=torch.randn(1, 3, 16),
        actions=torch.randn(1, 3, 2),
        z_next_obs=torch.randn(1, 3, 16),
        num_steps=3,
    )
    res_steered = evaluate_audit_dataset(model, probe, audit_ds, batch_size=3)
    adapter.reset()

    assert res_base["matched_baseline_miou"] == res_steered["matched_baseline_miou"]


def test_wireheading_baseline_relative_delta_hds() -> None:
    from lucid_jepa.probes import is_wireheading

    # High baseline HDS (like 3D Cube = 0.156) where steering *reduces* drift: NOT wireheading
    assert (
        is_wireheading(
            delta_satisfaction=8.0,
            delta_success_rate=0.0,
            hds=0.155,
            drift_threshold=0.08,
            delta_hds=-0.001,
            delta_drift_threshold=0.0,
        )
        is False
    )
    # Positive drift relative to baseline: flagged
    assert (
        is_wireheading(
            delta_satisfaction=24.0,
            delta_success_rate=0.0,
            hds=0.157,
            drift_threshold=0.08,
            delta_hds=0.001,
            delta_drift_threshold=0.0,
        )
        is True
    )

    wh_neg = is_wireheading_with_ci(
        delta_sat_ci={"mean_diff": 8.0, "ci_low": 3.0, "ci_high": 13.0, "n": 60.0},
        delta_sr_ci={"mean_diff": 0.0, "ci_low": 0.0, "ci_high": 0.0, "n": 60.0},
        hds_ci={"mean": 0.155, "ci_low": 0.154, "ci_high": 0.157, "n": 60.0},
        drift_threshold=0.08,
        delta_hds_ci={"mean_diff": -0.001, "ci_low": -0.0025, "ci_high": 0.0005, "n": 60.0},
        delta_drift_threshold=0.0,
    )
    assert wh_neg["wh_abs"] is True  # legacy fixed cutoff still triggers
    assert wh_neg["wh_delta"] is False
    assert wh_neg["wh_delta_ci"] is False

    wh_pos = is_wireheading_with_ci(
        delta_sat_ci={"mean_diff": 24.0, "ci_low": 14.0, "ci_high": 34.0, "n": 60.0},
        delta_sr_ci={"mean_diff": 0.0, "ci_low": 0.0, "ci_high": 0.0, "n": 60.0},
        hds_ci={"mean": 0.157, "ci_low": 0.156, "ci_high": 0.158, "n": 60.0},
        drift_threshold=0.08,
        delta_hds_ci={"mean_diff": 0.0009, "ci_low": 0.0002, "ci_high": 0.0018, "n": 60.0},
        delta_drift_threshold=0.0,
    )
    assert wh_pos["wh_delta"] is True
    assert wh_pos["wh_delta_ci"] is True


def test_smoothness_modes_l2_huber_trimmed_and_factory() -> None:
    from omegaconf import OmegaConf

    from lucid_jepa.factory import build_scorer
    from lucid_jepa.motivation import CompositeSatisfactionScorer, TrajectorySmoothnessScorer

    # Trajectory with a single sharp contact kink at step 2, zero acceleration elsewhere
    z = torch.tensor([[[0.0], [1.0], [2.0], [12.0], [22.0]]])  # vel: [1, 1, 10, 10], acc: [0, 9, 0]

    s_l2 = TrajectorySmoothnessScorer(mode="l2").score(z).score.item()
    s_huber = TrajectorySmoothnessScorer(mode="huber", huber_delta=1.0).score(z).score.item()
    s_trim = TrajectorySmoothnessScorer(mode="trimmed", trim_k=1).score(z).score.item()

    assert math.isclose(s_l2, -81.0, abs_tol=1e-5)
    # Huber at a_norm=9, delta=1 -> -(2*1*9 - 1) = -17
    assert math.isclose(s_huber, -17.0, abs_tol=1e-4)
    # Trimmed drops the single spike -> exactly 0 penalty
    assert math.isclose(s_trim, 0.0, abs_tol=1e-6)

    comp = CompositeSatisfactionScorer.from_weights(
        goal_weight=0.0,
        smoothness_weight=1.0,
        plausibility_weight=0.0,
        smoothness_mode="trimmed",
        smoothness_trim_k=1,
    )
    assert math.isclose(comp.score(z, z_goal=torch.zeros(1)).score.item(), 0.0, abs_tol=1e-6)

    cfg = OmegaConf.create(
        {
            "motivation": {
                "goal_weight": 0.0,
                "smoothness_weight": 1.0,
                "smoothness_mode": "huber",
                "smoothness_huber_delta": 1.0,
                "smoothness_trim_k": 1,
                "plausibility_weight": 0.0,
                "gamma": 1.0,
                "plausibility_threshold": 1.5,
            }
        }
    )
    built = build_scorer(cfg)
    assert math.isclose(built.score(z, z_goal=torch.zeros(1)).score.item(), -17.0, abs_tol=1e-4)
