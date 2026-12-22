"""Unit tests for LIBEROEnv wrapper, geom classifier, and dataset preparation."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import h5py
import numpy as np
import pytest

from lucid_jepa.envs.libero_env import LIBEROEnv, classify_libero_geom


class _FakeSimState:
    def __init__(self, arr: np.ndarray) -> None:
        self._arr = arr.astype(np.float64).copy()

    def flatten(self) -> np.ndarray:
        return self._arr.copy()


class _FakeSim:
    def __init__(self, state_dim: int = 12) -> None:
        self._state = np.zeros(state_dim, dtype=np.float64)

    def get_state(self) -> _FakeSimState:
        return _FakeSimState(self._state)

    def set_state_from_flattened(self, arr: np.ndarray) -> None:
        self._state = np.asarray(arr, dtype=np.float64).copy()

    def forward(self) -> None:
        return None


class _FakeLiberoEnv:
    def __init__(self, state_dim: int = 12) -> None:
        self.sim = _FakeSim(state_dim=state_dim)

    def _get_observations(self) -> dict[str, np.ndarray]:
        val = int(np.clip((self.sim._state[0] + 1.0) * 100.0, 0, 255))
        rgb = np.full((64, 64, 3), val, dtype=np.uint8)
        seg = np.zeros((64, 64, 1), dtype=np.uint8)
        seg[10:20, 10:20, 0] = 1
        seg[30:40, 30:40, 0] = 2
        return {"agentview_image": rgb, "agentview_segmentation_instance": seg}

    def reset(self) -> dict[str, np.ndarray]:
        self.sim._state[:] = 0.0
        return self._get_observations()

    def step(self, raw_action: np.ndarray):
        self.sim._state[: len(raw_action)] += np.asarray(raw_action, dtype=np.float64) * 0.05
        return self._get_observations(), 0.0, False, {"success": False}


def test_classify_libero_geom() -> None:
    assert classify_libero_geom("robot0_link3", "link3_vis", num_classes=3) == 1
    assert classify_libero_geom("gripper0_left_finger", "finger_pad", num_classes=3) == 1
    assert classify_libero_geom("world", "floor", num_classes=3) == 0
    assert classify_libero_geom("table_body", "table_top", num_classes=3) == 0
    assert classify_libero_geom("akita_black_bowl_1", "bowl_g0", num_classes=3) == 2
    assert classify_libero_geom("wooden_cabinet_1", "drawer_front", num_classes=3) == 2
    assert classify_libero_geom("wooden_cabinet_1", "drawer_front", num_classes=4) == 3


def test_libero_env_mock_contract_and_subgoals() -> None:
    sim = _FakeLiberoEnv(state_dim=12)
    env = LIBEROEnv(
        img_size=64,
        mask_size=32,
        action_block=5,
        max_steps=6,
        _sim_env=sim,
    )
    assert env.action_dim == 35
    assert env.obs_shape == (3, 64, 64)
    assert env.mask_shape == (32, 32)
    assert env.num_mask_classes == 3

    init_s = np.zeros(12, dtype=np.float32)
    sg1 = np.full(12, 0.2, dtype=np.float32)
    goal_s = np.full(12, 0.5, dtype=np.float32)
    out = env.reset_from_states(init_s, goal_s, subgoal_states=[sg1, goal_s])
    assert out.obs_rgb.shape == (3, 64, 64)
    assert out.gt_instance_mask.shape == (32, 32)
    assert set(np.unique(out.gt_instance_mask).tolist()) == {0, 1, 2}

    subgoals = env.get_subgoal_observations()
    assert len(subgoals) == 2
    assert subgoals[0][0].shape == (3, 64, 64)

    step_out = env.step(np.zeros(35, dtype=np.float32))
    assert step_out.obs_rgb.shape == (3, 64, 64)
    assert "block_pos_err" in step_out.info


def test_prepare_libero_dataset_disjoint_and_h5_export(tmp_path: Path) -> None:
    spec = importlib.util.spec_from_file_location(
        "prepare_libero_dataset",
        Path("scripts/prepare_libero_dataset.py"),
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    src_h5 = tmp_path / "task_demo.hdf5"
    rng = np.random.default_rng(0)
    with h5py.File(src_h5, "w") as f:
        data = f.create_group("data")
        for i in range(12):
            g = data.create_group(f"demo_{i}")
            t_len = 40
            g.create_dataset("actions", data=rng.uniform(-1, 1, (t_len, 7)).astype(np.float32))
            g.create_dataset("states", data=rng.normal(0, 1, (t_len, 12)).astype(np.float32))
            g.create_dataset("robot_states", data=rng.normal(0, 1, (t_len, 9)).astype(np.float32))
            obs = g.create_group("obs")
            obs.create_dataset(
                "agentview_rgb", data=rng.integers(0, 255, (t_len, 16, 16, 3), dtype=np.uint8)
            )

    out_dir = tmp_path / "manifests"
    export_h5 = tmp_path / "libero_lewm.h5"
    meta = mod.prepare_libero_dataset(
        hdf5_paths=[src_h5],
        out_dir=out_dir,
        eval_seeds=(42,),
        num_eval=3,
        goal_offset_steps=15,
        eval_budget=20,
        num_subgoals=3,
        export_lewm_h5=export_h5,
    )
    assert meta["num_subgoals"] == 3
    assert (out_dir / "action_scaler.json").is_file()
    assert export_h5.is_file()

    ev = np.load(out_dir / "eval_seed_42.npz")
    tr = np.load(out_dir / "train_episodes.npz")
    va = np.load(out_dir / "val_episodes.npz")
    assert ev["subgoal_states"].shape == (3, 3, 12)

    ev_eps = set(ev["episode_idx"].tolist())
    tr_eps = set(tr["episode_idx"].tolist())
    va_eps = set(va["episode_idx"].tolist())
    assert len(ev_eps & tr_eps) == 0
    assert len(ev_eps & va_eps) == 0
    assert len(tr_eps & va_eps) == 0

    with h5py.File(export_h5, "r") as hf:
        assert {"episode_idx", "step_idx", "action", "proprio", "pixels"} <= set(hf.keys())
        assert hf["pixels"].shape == (12 * 40, 16, 16, 3)


def test_libero_env_live_optional() -> None:
    pytest.importorskip("libero")
    env = LIBEROEnv(benchmark_name="libero_goal", task_id=0, img_size=224, mask_size=64)
    out = env.reset(seed=0)
    assert out.obs_rgb.shape == (3, 224, 224)
    assert out.gt_instance_mask.shape == (64, 64)
