"""Contract and physics tests for TwoRoomEnv (builtin backend)."""

from __future__ import annotations

import numpy as np

from lucid_jepa.envs.tworoom_env import TwoRoomEnv


def test_tworoom_env_contract_and_determinism() -> None:
    env = TwoRoomEnv(img_size=224, mask_size=64, action_block=5, backend="builtin")
    assert env.action_dim == 10
    assert env.obs_shape == (3, 224, 224)
    assert env.mask_shape == (64, 64)
    assert env.num_mask_classes == 3
    assert env.foreground_classes == (1, 2)

    out1 = env.reset_from_states([-0.5, 0.0], [0.5, 0.0])
    out2 = env.reset_from_states([-0.5, 0.0], [0.5, 0.0])
    assert np.array_equal(out1.obs_rgb, out2.obs_rgb)
    assert np.array_equal(out1.gt_instance_mask, out2.gt_instance_mask)
    assert set(np.unique(out1.gt_instance_mask).tolist()) == {0, 1, 2}


def test_tworoom_wall_blocks_and_doorway_allows_crossing() -> None:
    env = TwoRoomEnv(img_size=64, mask_size=32, action_block=5, backend="builtin")

    # Attempt to drive straight into the upper wall (y=0.6 > doorway 0.25)
    env.reset_from_states([-0.3, 0.6], [0.5, 0.6])
    right_action = np.tile(np.array([1.0, 0.0], dtype=np.float32), 5)
    out_wall = env.step(right_action)
    assert float(out_wall.proprio[0]) < 0.0, "Agent must not tunnel through solid wall"

    # Attempt to drive straight through the open doorway (y=0.0)
    env.reset_from_states([-0.2, 0.0], [0.5, 0.0])
    out_door = env.step(right_action)
    assert float(out_door.proprio[0]) > 0.1, "Agent should pass cleanly through doorway"
