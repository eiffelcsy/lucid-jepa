"""LIBERO 3D multi-object manipulation environment wrapping ``libero``/``robosuite``.

All ``libero`` and ``mujoco`` imports are deferred so importing this module
works cleanly on machines without ``libero`` installed (e.g., local macOS dev).

Ground-truth instance mask classes (default ``num_classes=3``):
    0: background / world / floor / wall / table / mount
    1: Franka Panda robot arm & gripper
    2: interactable objects & fixtures (or split ``3`` for fixtures when ``num_classes=4``)
"""

from __future__ import annotations

import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from lucid_jepa.envs.action_scaler import LIBERO_DEFAULT_SCALER, ActionScaler
from lucid_jepa.envs.base import BaseEnv, EnvStepOutput

if sys.platform != "darwin" and "MUJOCO_GL" not in os.environ:
    os.environ["MUJOCO_GL"] = "egl"

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)

_ROBOT_TOKENS = ("robot0", "gripper0", "panda", "finger", "link")
_BACKGROUND_TOKENS = ("world", "floor", "wall", "table", "mount", "arena", "backdrop", "sky")
_FIXTURE_TOKENS = ("cabinet", "drawer", "stove", "microwave", "oven", "shelf", "rack", "basket")


def classify_libero_geom(body_name: str, geom_name: str, num_classes: int = 3) -> int:
    """Map a MuJoCo ``(body_name, geom_name)`` pair to a semantic mask class."""
    b = (body_name or "").lower()
    g = (geom_name or "").lower()
    combined = f"{b} {g}"

    if any(tok in combined for tok in _ROBOT_TOKENS):
        return 1
    if not b and not g:
        return 0
    if any(tok in combined for tok in _BACKGROUND_TOKENS):
        # Note: keep articulated fixtures placed on table as foreground objects
        if not any(ftok in combined for ftok in _FIXTURE_TOKENS):
            return 0
    if num_classes >= 4 and any(tok in combined for tok in _FIXTURE_TOKENS):
        return 3
    return 2


def _resolve_libero_bddl(benchmark_name: str, task_id: int) -> str:
    """Resolve the BDDL file path for a named LIBERO benchmark suite and task ID."""
    from libero.libero import benchmark as libero_benchmark
    from libero.libero import get_libero_path

    bench_dict = libero_benchmark.get_benchmark_dict()
    if benchmark_name not in bench_dict:
        raise ValueError(
            f"Unknown LIBERO benchmark '{benchmark_name}'. Available: {sorted(bench_dict.keys())}"
        )
    suite = bench_dict[benchmark_name]()
    task = suite.get_task(int(task_id))
    return str(Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file)


class LIBEROEnv(BaseEnv):
    """Action-blocked LIBERO environment with native MuJoCo instance masks."""

    def __init__(
        self,
        bddl_file: str | None = None,
        benchmark_name: str = "libero_goal",
        task_id: int = 0,
        img_size: int = 224,
        mask_size: int = 64,
        action_block: int = 5,
        max_steps: int = 10,
        goal_offset_steps: int = 25,
        normalize_imagenet: bool = True,
        action_scaler_path: str | None = None,
        camera_name: str = "agentview",
        num_mask_classes: int = 3,
        success_pos_threshold: float = 0.04,
        _sim_env: Any | None = None,
    ) -> None:
        self._img_size = int(img_size)
        self._mask_size = int(mask_size)
        self.action_block = int(action_block)
        self.max_steps = int(max_steps)
        self.goal_offset_steps = int(goal_offset_steps)
        self.normalize_imagenet = bool(normalize_imagenet)
        self._camera_name = str(camera_name)
        self._num_mask_classes = int(num_mask_classes)
        self.success_pos_threshold = float(success_pos_threshold)

        scaler = (
            ActionScaler.from_json(action_scaler_path)
            if action_scaler_path is not None and os.path.isfile(action_scaler_path)
            else LIBERO_DEFAULT_SCALER
        )
        self.action_mean = scaler.mean.copy()
        self.action_std = scaler.std.copy()
        self._sub_action_dim = int(scaler.dim)

        self._seg_renderer: Any | None = None
        self._geom_to_class: np.ndarray | None = None

        if _sim_env is not None:
            self._env = _sim_env
            self._bddl_file = bddl_file or ""
            self._build_seg_lookup_if_possible()
        else:
            from libero.libero.envs import OffScreenRenderEnv

            resolved_bddl = (
                str(bddl_file)
                if bddl_file is not None
                else _resolve_libero_bddl(benchmark_name=benchmark_name, task_id=task_id)
            )
            self._bddl_file = resolved_bddl
            self._env = OffScreenRenderEnv(
                bddl_file_name=resolved_bddl,
                camera_names=[self._camera_name],
                camera_height=self._img_size,
                camera_width=self._img_size,
            )
            self._env.reset()
            self._init_mujoco_seg_renderer()

        self._step_count = 0
        self._rng = np.random.default_rng(0)
        self._goal_obs = np.zeros((3, self._img_size, self._img_size), dtype=np.float32)
        self._goal_mask = np.zeros((self._mask_size, self._mask_size), dtype=np.int64)
        self._subgoals: list[tuple[np.ndarray, np.ndarray]] = []
        self._goal_state_ref: np.ndarray | None = None
        self._last_obs_dict: dict[str, Any] = {}

    def _build_seg_lookup_if_possible(self) -> None:
        sim = getattr(self._env, "sim", None)
        model = getattr(sim, "model", None)
        if model is None or not hasattr(model, "ngeom"):
            return
        ngeom = int(model.ngeom)
        lookup = np.zeros(ngeom + 1, dtype=np.int64)
        for gid in range(ngeom):
            body_id = int(model.geom_bodyid[gid])
            bname = (
                model.body_id2name(body_id)
                if hasattr(model, "body_id2name")
                else model.body(body_id).name
            )
            gname = (
                model.geom_id2name(gid) if hasattr(model, "geom_id2name") else model.geom(gid).name
            )
            lookup[gid] = classify_libero_geom(
                str(bname or ""), str(gname or ""), num_classes=self._num_mask_classes
            )
        self._geom_to_class = lookup

    def _init_mujoco_seg_renderer(self) -> None:
        import mujoco

        self._build_seg_lookup_if_possible()
        sim = self._env.sim
        raw_model = getattr(sim.model, "_model", sim.model)
        self._seg_renderer = mujoco.Renderer(
            raw_model, height=self._mask_size, width=self._mask_size
        )
        self._seg_renderer.enable_segmentation_rendering()

    @property
    def action_dim(self) -> int:
        return self._sub_action_dim * self.action_block

    @property
    def proprio_dim(self) -> int:
        sim = getattr(self._env, "sim", None)
        if sim is not None and hasattr(sim, "get_state"):
            return int(np.asarray(sim.get_state().flatten()).shape[0])
        return 0

    @property
    def obs_shape(self) -> tuple[int, int, int]:
        return (3, self._img_size, self._img_size)

    @property
    def mask_shape(self) -> tuple[int, int]:
        return (self._mask_size, self._mask_size)

    @property
    def num_mask_classes(self) -> int:
        return self._num_mask_classes

    def _format_rgb(self, raw_hwc: np.ndarray) -> np.ndarray:
        raw = np.asarray(raw_hwc)
        if raw.shape[0] != self._img_size or raw.shape[1] != self._img_size:
            raw = np.asarray(
                Image.fromarray(raw).resize(
                    (self._img_size, self._img_size), resample=Image.Resampling.BILINEAR
                ),
                dtype=np.uint8,
            )
        img = np.transpose(raw.astype(np.float32) / 255.0, axes=(2, 0, 1))
        if self.normalize_imagenet:
            img = (img - _IMAGENET_MEAN) / _IMAGENET_STD
        return np.ascontiguousarray(img, dtype=np.float32)

    def _render_rgb(self, obs_dict: dict[str, Any] | None = None) -> np.ndarray:
        d = obs_dict if obs_dict is not None else self._last_obs_dict
        key = f"{self._camera_name}_image"
        if key in d:
            # robosuite returns upside-down OpenGL buffer images
            raw = np.asarray(d[key])[::-1].copy()
            return self._format_rgb(raw)
        sim = self._env.sim
        raw = sim.render(width=self._img_size, height=self._img_size, camera_name=self._camera_name)
        return self._format_rgb(np.asarray(raw)[::-1].copy())

    def _render_mask(self) -> np.ndarray:
        if self._seg_renderer is None or self._geom_to_class is None:
            key = f"{self._camera_name}_segmentation_instance"
            if key in self._last_obs_dict:
                raw_m = np.asarray(self._last_obs_dict[key])[::-1].squeeze()
                pil_m = Image.fromarray(raw_m.astype(np.uint8)).resize(
                    (self._mask_size, self._mask_size), resample=Image.Resampling.NEAREST
                )
                return np.clip(np.asarray(pil_m, dtype=np.int64), 0, self._num_mask_classes - 1)
            return np.zeros((self._mask_size, self._mask_size), dtype=np.int64)

        import mujoco

        sim = self._env.sim
        raw_data = getattr(sim.data, "_data", sim.data)
        self._seg_renderer.update_scene(raw_data, camera=self._camera_name)
        seg = self._seg_renderer.render()
        obj_ids = seg[:, :, 0]
        obj_types = seg[:, :, 1]
        is_geom = obj_types == int(mujoco.mjtObj.mjOBJ_GEOM)
        safe_ids = np.clip(obj_ids, 0, len(self._geom_to_class) - 1)
        mask = np.where(is_geom, self._geom_to_class[safe_ids], 0)[::-1].copy()
        return np.ascontiguousarray(mask, dtype=np.int64)

    def _get_flat_state(self) -> np.ndarray:
        return np.asarray(self._env.sim.get_state().flatten(), dtype=np.float32).copy()

    def _set_flat_state(self, flat_state: Sequence[float] | np.ndarray) -> dict[str, Any]:
        arr = np.asarray(flat_state, dtype=np.float64).reshape(-1)
        self._env.sim.set_state_from_flattened(arr)
        self._env.sim.forward()
        if hasattr(self._env, "_get_observations"):
            return self._env._get_observations()
        return {}

    def _build_info(self, done_env: bool = False, task_success: bool = False) -> dict[str, object]:
        cur_state = self._get_flat_state()
        if self._goal_state_ref is not None and self._goal_state_ref.shape == cur_state.shape:
            dist = float(np.linalg.norm(cur_state - self._goal_state_ref))
        else:
            dist = float("nan")
        success = bool(task_success or (np.isfinite(dist) and dist < self.success_pos_threshold))
        done = bool(done_env or success or self._step_count >= self.max_steps)
        return {
            "reward": -dist if np.isfinite(dist) else (1.0 if success else 0.0),
            "done": done,
            "success": success,
            "object_to_goal_dist": dist,
            "block_pos_err": dist * 1000.0 if np.isfinite(dist) else float("nan"),
            "step": self._step_count,
        }

    def reset_from_states(
        self,
        init_state: Sequence[float] | np.ndarray,
        goal_state: Sequence[float] | np.ndarray,
        subgoal_states: Sequence[np.ndarray] | np.ndarray | None = None,
    ) -> EnvStepOutput:
        """Reset deterministically from flattened MuJoCo states and optional subgoals."""
        self._step_count = 0
        self._goal_state_ref = np.asarray(goal_state, dtype=np.float32).reshape(-1).copy()

        # Render goal observation
        g_obs_d = self._set_flat_state(goal_state)
        self._last_obs_dict = g_obs_d
        self._goal_obs = self._render_rgb(g_obs_d)
        self._goal_mask = self._render_mask()

        # Render optional intermediate subgoal frames
        self._subgoals = []
        if subgoal_states is not None:
            for sg in subgoal_states:
                sg_d = self._set_flat_state(sg)
                self._last_obs_dict = sg_d
                self._subgoals.append((self._render_rgb(sg_d), self._render_mask()))

        # Restore initial state
        init_d = self._set_flat_state(init_state)
        self._last_obs_dict = init_d
        return EnvStepOutput(
            self._render_rgb(init_d),
            self._get_flat_state(),
            self._render_mask(),
            self._build_info(done_env=False, task_success=False),
        )

    def reset(self, seed: int | None = None) -> EnvStepOutput:
        if seed is not None:
            self._rng = np.random.default_rng(int(seed))
            if hasattr(self._env, "seed"):
                self._env.seed(int(seed))
        self._step_count = 0
        self._subgoals = []
        obs_d = self._env.reset()
        self._last_obs_dict = obs_d if isinstance(obs_d, dict) else {}
        init_state = self._get_flat_state()
        self._goal_state_ref = init_state.copy()
        self._goal_obs = self._render_rgb(self._last_obs_dict)
        self._goal_mask = self._render_mask()
        return EnvStepOutput(
            self._goal_obs.copy(),
            init_state,
            self._goal_mask.copy(),
            self._build_info(done_env=False, task_success=False),
        )

    def step(self, action: np.ndarray) -> EnvStepOutput:
        act = np.asarray(action, dtype=np.float32).reshape(self.action_block, self._sub_action_dim)
        terminated = False
        task_success = False
        obs_d: dict[str, Any] = {}
        for sub_idx in range(self.action_block):
            raw = np.clip(act[sub_idx] * self.action_std + self.action_mean, -1.0, 1.0)
            step_res = self._env.step(raw)
            obs_d, _reward, done, info = step_res
            if isinstance(info, dict) and info.get("success", False):
                task_success = True
            if bool(done):
                terminated = True
                break

        self._step_count += 1
        self._last_obs_dict = obs_d if isinstance(obs_d, dict) else {}
        return EnvStepOutput(
            self._render_rgb(self._last_obs_dict),
            self._get_flat_state(),
            self._render_mask(),
            self._build_info(done_env=terminated, task_success=task_success),
        )

    def get_goal_observation(self) -> tuple[np.ndarray, np.ndarray]:
        return self._goal_obs.copy(), self._goal_mask.copy()

    def get_subgoal_observations(self) -> list[tuple[np.ndarray, np.ndarray]]:
        """Return ordered ``[(obs_rgb, mask), ...]`` ending with the final goal."""
        if not self._subgoals:
            return [self.get_goal_observation()]
        return [(o.copy(), m.copy()) for o, m in self._subgoals]
