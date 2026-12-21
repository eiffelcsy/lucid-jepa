"""Tests for the PushTEnv wrapper matching swm/PushT-v1 and lewm-pusht."""

from __future__ import annotations

import numpy as np

from lucid_jepa.envs.pusht_env import PushTEnv


def test_pusht_env_contract_and_determinism() -> None:
    env = PushTEnv(img_size=224, mask_size=64, action_block=5, goal_mode="reachable")
    assert env.action_dim == 10
    assert env.proprio_dim == 4
    assert env.obs_shape == (3, 224, 224)
    assert env.mask_shape == (64, 64)
    assert env.num_mask_classes == 3
    assert env.foreground_classes == (1, 2)

    out1 = env.reset(seed=7)
    out2 = env.reset(seed=7)
    assert out1.obs_rgb.shape == (3, 224, 224)
    assert out1.obs_rgb.dtype == np.float32
    assert out1.proprio.shape == (4,)
    assert out1.gt_instance_mask.shape == (64, 64)
    assert out1.gt_instance_mask.dtype == np.int64
    assert np.array_equal(out1.obs_rgb, out2.obs_rgb)
    assert np.array_equal(out1.gt_instance_mask, out2.gt_instance_mask)

    # Background (0), agent circle (1), and T-block (2) should all appear
    unique_cls = set(np.unique(out1.gt_instance_mask).tolist())
    assert unique_cls == {0, 1, 2}, f"Expected all 3 mask classes, got {unique_cls}"

    goal_obs, goal_mask = env.get_goal_observation()
    assert goal_obs.shape == (3, 224, 224)
    assert set(np.unique(goal_mask).tolist()) == {0, 1, 2}

    rng = np.random.default_rng(123)
    action = env.sample_interaction_action(rng)
    assert action.shape == (10,)
    step_out = env.step(action)
    assert step_out.obs_rgb.shape == (3, 224, 224)
    assert "block_pos_err" in step_out.info
    assert "block_angle_err" in step_out.info
    assert "agent_pos_err" in step_out.info
