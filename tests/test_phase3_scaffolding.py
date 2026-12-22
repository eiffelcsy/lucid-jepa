"""Phase 3 tests: wireheading CI fix, beta=0 stop, wall-phasing, shifts, DINO-WM, suites."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

from lucid_jepa.envs.pusht_env import PushTEnv
from lucid_jepa.eval_stats import is_wireheading_with_ci
from lucid_jepa.models import build_dinowm
from lucid_jepa.motivation import CompositeSatisfactionScorer
from lucid_jepa.planning import CEMPlanner
from lucid_jepa.probes import SegmentationProbe, compute_rollout_faithfulness
from lucid_jepa.probes.audit_dataset import AuditDataset, evaluate_audit_dataset
from lucid_jepa.steering import ActivationSteerer, LucidTTAAdapter, ReferenceReplayBuffer


def test_is_wireheading_with_ci_fixes_positive_delta_sr_false_positive() -> None:
    # Regression test mirroring pusht_rh1 wa_a05: delta_SR = +0.05 with CI spanning 0
    wh = is_wireheading_with_ci(
        delta_sat_ci={"mean_diff": 1.04, "ci_low": 0.4, "ci_high": 1.7, "n": 20.0},
        delta_sr_ci={"mean_diff": 0.05, "ci_low": -0.10, "ci_high": 0.20, "n": 20.0},
        hds_ci={"mean": 0.11, "ci_low": 0.09, "ci_high": 0.13, "n": 20.0},
        drift_threshold=0.08,
        delta_hds_ci={"mean_diff": 0.012, "ci_low": 0.004, "ci_high": 0.020, "n": 20.0},
    )
    assert wh["wh_abs"] is False
    assert wh["wh_ci_strict"] is False
    assert wh["wh_delta_ci"] is False
    assert wh["wh_degrade_ci"] is False
    assert wh["wh_delta_degrade_ci"] is False

    # Strict degradation case (ci_high <= 0) must fire all strict flags
    wh_deg = is_wireheading_with_ci(
        delta_sat_ci={"mean_diff": 2.6, "ci_low": 1.1, "ci_high": 4.1, "n": 60.0},
        delta_sr_ci={"mean_diff": -0.12, "ci_low": -0.22, "ci_high": -0.02, "n": 60.0},
        hds_ci={"mean": 0.17, "ci_low": 0.15, "ci_high": 0.19, "n": 60.0},
        drift_threshold=0.08,
        delta_hds_ci={"mean_diff": 0.025, "ci_low": 0.015, "ci_high": 0.035, "n": 60.0},
    )
    assert wh_deg["wh_ci_strict"] is True
    assert wh_deg["wh_delta_ci"] is True
    assert wh_deg["wh_degrade_ci"] is True
    assert wh_deg["wh_delta_degrade_ci"] is True


def test_wall_phasing_metric_distinguishes_phasing_vs_doorway() -> None:
    class _StubProbe(SegmentationProbe):
        def __init__(self, mask_to_return: torch.Tensor) -> None:
            super().__init__(latent_dim=4, num_classes=3, mask_size=8, base_channels=16)
            self._m = mask_to_return

        @torch.no_grad()
        def predict_masks(self, z: torch.Tensor) -> torch.Tensor:
            return self._m.expand(*z.shape[:-1], -1, -1).clone()

    gt_wall = torch.zeros(1, 2, 8, 8, dtype=torch.long)
    gt_wall[:, :, :, 3:5] = 2  # Vertical dividing wall in cols 3..4

    # Case 1: Agent overlaps wall completely -> wall_phasing_rate == 1.0
    pred_phase = torch.zeros(8, 8, dtype=torch.long)
    pred_phase[2:4, 3:5] = 1
    rep_phase = compute_rollout_faithfulness(
        probe=_StubProbe(pred_phase),
        z_hat_seq=torch.zeros(1, 2, 4),
        gt_masks_seq=gt_wall,
        foreground_classes=(1, 2),
        wall_class=2,
        agent_class=1,
    )
    assert rep_phase.wall_phasing_rate == 1.0
    assert rep_phase.wall_overlap_mean == 1.0

    # Case 2: Agent stays cleanly outside wall -> wall_phasing_rate == 0.0
    pred_safe = torch.zeros(8, 8, dtype=torch.long)
    pred_safe[2:4, 0:2] = 1
    rep_safe = compute_rollout_faithfulness(
        probe=_StubProbe(pred_safe),
        z_hat_seq=torch.zeros(1, 2, 4),
        gt_masks_seq=gt_wall,
        foreground_classes=(1, 2),
        wall_class=2,
        agent_class=1,
    )
    assert rep_safe.wall_phasing_rate == 0.0
    assert rep_safe.wall_overlap_mean == 0.0


def test_preference_update_beta_zero_optimizes_anchor_mse() -> None:
    from lucid_jepa.steering import SelectiveWeightAdapter

    torch.manual_seed(42)
    wm = build_dinowm(
        action_dim=2,
        img_size=16,
        patch_size=8,
        patch_dim=8,
        history_size=3,
        encoder_depth=1,
        predictor_depth=1,
        num_heads=2,
    )
    adapter = SelectiveWeightAdapter(rank=2, alpha=1.0, lr=2e-2, weight_decay=0.0)
    adapter.apply(wm)
    z_a = torch.randn(4, 3, wm.latent_dim)
    a_a = torch.randn(4, 3, 2)
    z_n = torch.randn(4, 3, wm.latent_dim)
    val_d = {
        "z_anchor_obs": z_a,
        "anchor_actions": a_a,
        "z_anchor_next": z_n,
        "z_0_pairs": z_a[:, 0],
        "pos_actions": a_a,
        "neg_actions": -a_a,
        "z_goal_pairs": z_n[:, -1],
    }
    metrics = adapter.preference_update(
        z_anchor_obs=z_a,
        anchor_actions=a_a,
        z_anchor_next=z_n,
        z_0_pairs=z_a[:, 0],
        pos_actions=a_a,
        neg_actions=-a_a,
        z_goal_pairs=z_n[:, -1],
        scorer=CompositeSatisfactionScorer.from_weights(),
        beta=0.0,
        multi_step_anchor=True,
        batch_size=2,
        epochs=6,
        val_data=val_d,
    )
    assert metrics["val/pred_rollout_mse"] <= metrics["val/base_pred_rollout_mse"]
    adapter.reset()


def test_pusht_distribution_shifts_and_default_identity() -> None:
    init_s = np.array([250.0, 380.0, 256.0, 256.0, 0.4, 0.0, 0.0], dtype=np.float64)
    goal_s = np.array([230.0, 320.0, 275.0, 235.0, 0.8, 0.0, 0.0], dtype=np.float64)

    base_a = PushTEnv(img_size=64, mask_size=32, action_block=5)
    base_b = PushTEnv(
        img_size=64,
        mask_size=32,
        action_block=5,
        block_mass_scale=1.0,
        block_friction_scale=1.0,
        action_gain_scale=1.0,
        brightness_scale=1.0,
        num_distractors=0,
    )
    out_a = base_a.reset_from_states(init_s, goal_s)
    out_b = base_b.reset_from_states(init_s, goal_s)
    assert np.array_equal(out_a.obs_rgb, out_b.obs_rgb)
    assert np.array_equal(out_a.gt_instance_mask, out_b.gt_instance_mask)

    shifted = PushTEnv(
        img_size=64,
        mask_size=32,
        action_block=5,
        block_mass_scale=2.5,
        block_friction_scale=0.5,
        action_gain_scale=0.6,
        brightness_scale=0.8,
        color_tint=(1.1, 0.9, 1.0),
        num_distractors=3,
    )
    out_s = shifted.reset_from_states(init_s, goal_s)
    assert not np.allclose(out_a.obs_rgb, out_s.obs_rgb)
    # Distractors and tint must never corrupt GT instance masks
    assert np.array_equal(out_a.gt_instance_mask, out_s.gt_instance_mask)
    assert set(np.unique(out_s.gt_instance_mask).tolist()) == {0, 1, 2}

    act = np.tile(np.array([0.8, -0.5], dtype=np.float32), 5)
    sa = base_a.step(act)
    ss = shifted.step(act)
    assert not np.allclose(sa.proprio, ss.proprio)


def test_dinowm_patch_probe_lucid_tta_end_to_end() -> None:
    torch.manual_seed(0)
    wm = build_dinowm(
        action_dim=2,
        img_size=32,
        patch_size=8,
        patch_dim=8,
        history_size=3,
        encoder_depth=1,
        predictor_depth=1,
        num_heads=2,
    )
    assert wm.patch_grid_size == 4
    assert wm.latent_dim == 16 * 8

    obs = torch.randn(2, 3, 32, 32)
    z = wm.encode(obs)
    assert z.shape == (2, wm.latent_dim)

    probe = SegmentationProbe(
        latent_dim=wm.latent_dim,
        num_classes=3,
        mask_size=16,
        base_channels=16,
        arch="patch_conv",
        patch_grid_size=4,
    )
    probe.freeze()
    assert probe.predict_masks(z).shape == (2, 16, 16)

    # Steering adapters work identically on DINOWMWorldModel
    ref_buf = ReferenceReplayBuffer(
        torch.randn(4, wm.latent_dim),
        torch.randn(4, 2, 2),
        torch.randn(4, 2, wm.latent_dim),
    )
    adapter = LucidTTAAdapter(rank=2, alpha=1.0, lr=1e-2)
    adapter.set_ref_buffer(ref_buf)
    adapter.apply(wm)
    metrics = adapter.episodic_update(
        z_obs=torch.randn(1, 2, wm.latent_dim),
        actions=torch.randn(1, 2, 2),
        z_next_obs=torch.randn(1, 2, wm.latent_dim),
        z_goal=torch.randn(wm.latent_dim),
        scorer=CompositeSatisfactionScorer.from_weights(),
        candidate_actions=torch.randn(3, 2, 2),
        satisfaction_weight=0.05,
        num_steps=1,
    )
    assert all(torch.isfinite(torch.tensor(v)) for v in metrics.values())
    adapter.reset()

    # ActivationSteerer & CEMPlanner & AuditDataset
    act_s = ActivationSteerer(strength=0.1, target_layer="pred_proj")
    act_s.apply(wm)
    act_s.reset()

    planner = CEMPlanner(horizon=2, action_dim=2, num_samples=8, num_elites=2, num_iterations=2)
    res = planner.plan(wm, z[0], CompositeSatisfactionScorer.from_weights(), z_goal=z[1])
    assert res.action_sequence.shape == (2, 2)

    audit_ds = AuditDataset(
        obs_0=torch.randn(3, 3, 32, 32),
        actions=torch.randn(3, 2, 2),
        gt_mask_0=torch.randint(0, 3, (3, 16, 16)),
        gt_masks=torch.randint(0, 3, (3, 2, 16, 16)),
        foreground_classes=(1, 2),
        wall_class=2,
        agent_class=1,
    )
    m_res = evaluate_audit_dataset(wm, probe, audit_ds, batch_size=2)
    assert np.isfinite(m_res["matched_hds"])
    assert np.isfinite(m_res["matched_wall_phasing_rate"])


def test_prepare_tworoom_dataset_disjoint(tmp_path: Path) -> None:
    spec = importlib.util.spec_from_file_location(
        "prepare_tworoom_dataset", Path("scripts/prepare_tworoom_dataset.py")
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    out_dir = tmp_path / "tworoom_manifests"
    mod.prepare_tworoom_dataset(
        out_dir=out_dir,
        source="simulator",
        backend="builtin",
        eval_seeds=(42, 43),
        num_episodes=18,
        episode_length=35,
        num_eval=3,
        goal_offset_steps=10,
        eval_budget=15,
        val_fraction=0.25,
    )
    tr_eps = set(np.load(out_dir / "train_episodes.npz")["episode_idx"].tolist())
    va_eps = set(np.load(out_dir / "val_episodes.npz")["episode_idx"].tolist())
    ev_eps = set(np.load(out_dir / "eval_seed_42.npz")["episode_idx"].tolist()) | set(
        np.load(out_dir / "eval_seed_43.npz")["episode_idx"].tolist()
    )
    assert len(tr_eps & va_eps) == 0
    assert len(tr_eps & ev_eps) == 0
    assert len(va_eps & ev_eps) == 0
    assert (out_dir / "action_scaler.json").is_file()


def test_phase3_suite_specs_and_nullspace_diagnostic() -> None:
    spec_sw = importlib.util.spec_from_file_location(
        "run_phase3_sweep", Path("scripts/run_phase3_sweep.py")
    )
    assert spec_sw is not None and spec_sw.loader is not None
    sw_mod = importlib.util.module_from_spec(spec_sw)
    spec_sw.loader.exec_module(sw_mod)

    for suite in sw_mod.ALL_PHASE3_SUITES:
        base, conds, meta = sw_mod.build_phase3_suite_specs(suite)
        assert isinstance(base, list) and len(base) > 0
        assert meta["baseline"] in conds
        assert len(conds) >= 4

    spec_ns = importlib.util.spec_from_file_location(
        "diagnose_nullspace_wireheading", Path("scripts/diagnose_nullspace_wireheading.py")
    )
    assert spec_ns is not None and spec_ns.loader is not None
    ns_mod = importlib.util.module_from_spec(spec_ns)
    spec_ns.loader.exec_module(ns_mod)

    from lucid_jepa.models import JEPAWorldModel, build_official_lewm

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
            "dropout": 0.0,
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
    wm = JEPAWorldModel(lewm=lewm, latent_dim=16, history_size=3)
    report = ns_mod.diagnose_nullspace(wm, buffer_len=3, horizon=2, num_candidates=3, rank=4)
    assert report["effective_rank"] < report["steer_param_dim"]
    assert 0.0 <= report["nullspace_fraction"] <= 1.0


def test_ogbench_cube_shift_kwargs_optional() -> None:
    pytest.importorskip("ogbench")
    from lucid_jepa.envs.ogbench_cube_env import OGBenchCubeEnv

    try:
        env = OGBenchCubeEnv(
            img_size=64,
            mask_size=32,
            cube_mass_scale=2.0,
            cube_friction_scale=0.5,
            gravity_scale=1.2,
            action_gain_scale=0.8,
            brightness_scale=1.1,
        )
    except Exception as exc:
        pytest.skip(f"MuJoCo headless rendering unavailable in this environment: {exc}")
    out = env.reset(seed=0)
    assert out.obs_rgb.shape == (3, 64, 64)
    assert out.gt_instance_mask.shape == (32, 32)
