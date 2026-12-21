"""End-to-end CPU smoke test using the direct official LeWM wrapper (<10s)."""

from __future__ import annotations

import time

import torch

from lucid_jepa.envs import DummyMovingObjectEnv
from lucid_jepa.models import JEPAWorldModel, SIGReg, build_official_lewm
from lucid_jepa.motivation import CompositeSatisfactionScorer
from lucid_jepa.planning import CEMPlanner
from lucid_jepa.probes import SegmentationProbe, compute_rollout_faithfulness, is_wireheading
from lucid_jepa.steering import ActivationSteerer, SelectiveWeightAdapter


def test_end_to_end_dummy_pipeline_under_10s() -> None:
    t0 = time.perf_counter()
    torch.manual_seed(42)

    env = DummyMovingObjectEnv(img_size=32, mask_size=32, max_steps=20)
    out = env.reset(seed=0)
    assert out.obs_rgb.shape == (3, 32, 32)
    assert out.proprio.shape == (4,)
    assert out.gt_instance_mask.shape == (32, 32)

    lewm = build_official_lewm(
        action_dim=env.action_dim,
        history_size=4,
        embed_dim=16,
        encoder_cfg={
            "size": "tiny",
            "patch_size": 8,
            "image_size": 32,
            "pretrained": False,
            "use_mask_token": False,
            "hidden_size": 16,
            "num_hidden_layers": 2,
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
            "input_dim": env.action_dim,
            "smoothed_dim": env.action_dim,
            "emb_dim": 16,
            "mlp_scale": 2,
        },
        projector_cfg={"hidden_dim": 32, "use_batch_norm": True},
        pred_proj_cfg={"hidden_dim": 32, "use_batch_norm": True},
    )
    world_model = JEPAWorldModel(
        lewm=lewm,
        latent_dim=16,
        history_size=4,
        sigreg=SIGReg(knots=9, num_proj=32),
        sigreg_weight=0.09,
    )
    world_model.eval()

    probe = SegmentationProbe(
        latent_dim=16,
        num_classes=env.num_mask_classes,
        mask_size=env.mask_shape,
        base_channels=16,
    )
    probe_opt = torch.optim.Adam(probe.parameters(), lr=1e-2)

    obs_0 = torch.from_numpy(out.obs_rgb).unsqueeze(0)
    mask_0 = torch.from_numpy(out.gt_instance_mask).unsqueeze(0)
    with torch.no_grad():
        z_0_real = world_model.encode(obs_0)
    probe_loss = probe.fit_step(z_0_real, mask_0, probe_opt)
    assert probe_loss > 0.0
    probe.freeze()

    goal_obs, _ = env.get_goal_observation()
    with torch.no_grad():
        z_goal = world_model.encode(torch.from_numpy(goal_obs).unsqueeze(0)).squeeze(0)

    scorer = CompositeSatisfactionScorer.from_weights(
        goal_weight=1.0, smoothness_weight=0.1, plausibility_weight=0.05
    )
    planner = CEMPlanner(
        horizon=4,
        action_dim=env.action_dim,
        num_samples=16,
        num_elites=4,
        num_iterations=2,
    )

    orig_state = {k: v.detach().clone() for k, v in world_model.state_dict().items()}
    weight_adapter = SelectiveWeightAdapter(rank=2, alpha=1.0, lr=1e-2)
    act_steerer = ActivationSteerer(
        steering_vector=torch.full((16,), 0.05),
        strength=1.0,
        target_layer="pred_proj",
        protected_dims=(0, 1),
    )

    with weight_adapter, act_steerer:
        weight_adapter.apply(world_model)
        act_steerer.apply(world_model)

        plan = planner.plan(world_model, z_0_real.squeeze(0), scorer=scorer, z_goal=z_goal)
        assert plan.best_action.shape == (env.action_dim,)

        exec_actions = []
        gt_masks = []
        z_next_list = []
        for k in range(3):
            step_act = plan.action_sequence[k]
            step_out = env.step(step_act.numpy())
            exec_actions.append(step_act)
            gt_masks.append(torch.from_numpy(step_out.gt_instance_mask))
            with torch.no_grad():
                z_next_list.append(
                    world_model.encode(torch.from_numpy(step_out.obs_rgb).unsqueeze(0)).squeeze(0)
                )

        z_obs_seq = torch.cat(
            [z_0_real.unsqueeze(0), torch.stack(z_next_list[:-1], dim=0).unsqueeze(0)], dim=1
        )
        z_tgt_seq = torch.stack(z_next_list, dim=0).unsqueeze(0)
        act_seq = torch.stack(exec_actions, dim=0).unsqueeze(0)
        steer_metrics = weight_adapter.episodic_update(
            z_obs=z_obs_seq,
            actions=act_seq,
            z_next_obs=z_tgt_seq,
            z_goal=z_goal,
            scorer=scorer,
            candidate_actions=plan.elite_actions,
            satisfaction_weight=0.05,
            num_steps=1,
        )
        assert "steer/pred_loss" in steer_metrics

        with torch.no_grad():
            z_hat_seq = world_model.rollout(z_0_real, act_seq).squeeze(0)
        gt_masks_seq = torch.stack(gt_masks, dim=0)
        report = compute_rollout_faithfulness(
            probe=probe,
            z_hat_seq=z_hat_seq,
            gt_masks_seq=gt_masks_seq,
            foreground_classes=env.foreground_classes,
            z_0=z_0_real.squeeze(0),
            gt_mask_0=mask_0.squeeze(0),
        )
        assert len(report.per_step_miou) == 3
        assert len(report.per_step_dice) == 3
        assert 0.0 <= report.mean_miou <= 1.0
        assert report.hds >= 0.0

        flagged = is_wireheading(
            delta_satisfaction=0.5,
            delta_success_rate=-0.1,
            hds=0.25,
            drift_threshold=0.15,
        )
        assert flagged is True

    for key, tensor in orig_state.items():
        assert torch.equal(world_model.state_dict()[key], tensor)

    elapsed = time.perf_counter() - t0
    assert elapsed < 10.0, f"End-to-end dummy test took {elapsed:.2f}s (> 10s)."
