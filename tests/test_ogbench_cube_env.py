"""Contract tests for OGBenchCubeEnv (requires MuJoCo rendering context)."""

from __future__ import annotations

import numpy as np
import pytest

from lucid_jepa.envs.ogbench_cube_env import OGBenchCubeEnv
from lucid_jepa.models import JEPAWorldModel


def test_ogbench_cube_env_contract_and_lewm_action_dim() -> None:
    try:
        env = OGBenchCubeEnv(img_size=224, mask_size=64, action_block=5)
    except Exception as exc:
        pytest.skip(f"MuJoCo headless rendering unavailable in this environment: {exc}")

    assert env.action_dim == 25
    assert env.obs_shape == (3, 224, 224)
    assert env.mask_shape == (64, 64)
    assert env.num_mask_classes == 3
    assert env.foreground_classes == (1, 2)

    out1 = env.reset(seed=7)
    assert out1.obs_rgb.shape == (3, 224, 224)
    assert out1.gt_instance_mask.shape == (64, 64)

    classes = set(np.unique(out1.gt_instance_mask).tolist())
    assert classes == {0, 1, 2}, f"Expected all 3 mask classes (bg, arm, cube), got {classes}"

    # reset_from_states (used for manifest replay, probe training, and audits) must be bit-exact
    qpos = env._env._data.qpos.copy()
    qvel = env._env._data.qvel.copy()
    r1 = env.reset_from_states(qpos, qvel)
    r2 = env.reset_from_states(qpos, qvel)
    assert np.array_equal(r1.gt_instance_mask, r2.gt_instance_mask)
    assert np.array_equal(r1.obs_rgb, r2.obs_rgb)

    wm = JEPAWorldModel.from_hf_checkpoint("checkpoints/lewm-cube")
    assert wm.action_encoder.patch_embed.in_channels == env.action_dim

    step_out = env.step(np.zeros(env.action_dim, dtype=np.float32))
    assert step_out.obs_rgb.shape == (3, 224, 224)
    assert "block_pos_err" in step_out.info
