"""OGBench-Cube 3D manipulation environment wrapping ``ogbench`` + MuJoCo segmentation."""

from __future__ import annotations

import os
import sys
from collections.abc import Sequence

import mujoco
import numpy as np
from PIL import Image

from lucid_jepa.envs.action_scaler import CUBE_DEFAULT_SCALER, ActionScaler
from lucid_jepa.envs.base import BaseEnv, EnvStepOutput

# Configure headless MuJoCo GL backend safely for Linux vs macOS
if sys.platform != "darwin" and "MUJOCO_GL" not in os.environ:
    os.environ["MUJOCO_GL"] = "egl"

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


class OGBenchCubeEnv(BaseEnv):
    """Action-blocked single-cube 3D environment matching ``quentinll/lewm-cube``.

    Ground-truth MuJoCo instance segmentation mask classes:
        0: table / background / target mocap outline
        1: UR5e robot arm & Robotiq gripper
        2: interactable cube (``object_0``)
    """

    def __init__(
        self,
        img_size: int = 224,
        mask_size: int = 64,
        action_block: int = 5,
        max_steps: int = 10,
        goal_offset_steps: int = 25,
        normalize_imagenet: bool = True,
        action_scaler_path: str | None = None,
        terminate_at_goal: bool = True,
        camera_name: str | None = None,
        success_pos_threshold: float = 0.04,
        cube_mass_scale: float = 1.0,
        cube_friction_scale: float = 1.0,
        gravity_scale: float = 1.0,
        action_gain_scale: float = 1.0,
        brightness_scale: float = 1.0,
    ) -> None:
        from ogbench.manipspace.envs.cube_env import CubeEnv

        self._img_size = int(img_size)
        self._mask_size = int(mask_size)
        self.action_block = int(action_block)
        self.max_steps = int(max_steps)
        self.goal_offset_steps = int(goal_offset_steps)
        self.normalize_imagenet = bool(normalize_imagenet)
        self.terminate_at_goal = bool(terminate_at_goal)
        self.success_pos_threshold = float(success_pos_threshold)
        self.cube_mass_scale = float(cube_mass_scale)
        self.cube_friction_scale = float(cube_friction_scale)
        self.gravity_scale = float(gravity_scale)
        self.action_gain_scale = float(action_gain_scale)
        self.brightness_scale = float(brightness_scale)

        if action_scaler_path is not None and os.path.isfile(action_scaler_path):
            scaler = ActionScaler.from_json(action_scaler_path)
            self.action_mean = scaler.mean.copy()
            self.action_std = scaler.std.copy()
            self.action_scaler_path: str | None = str(action_scaler_path)
        else:
            self.action_mean = CUBE_DEFAULT_SCALER.mean.copy()
            self.action_std = CUBE_DEFAULT_SCALER.std.copy()
            self.action_scaler_path = None

        self._env = CubeEnv(
            env_type="single",
            ob_type="pixels",
            width=self._img_size,
            height=self._img_size,
            terminate_at_goal=self.terminate_at_goal,
        )
        # OGBench compiles self._model lazily on the first reset()
        self._env.reset(seed=0)
        self._sub_action_dim = int(self._env.action_space.shape[0])
        self._camera_name = camera_name or self._pick_camera_name()
        self._seg_renderer = mujoco.Renderer(
            self._env._model, height=self._mask_size, width=self._mask_size
        )
        self._seg_renderer.enable_segmentation_rendering()

        # Precompute geom_id -> semantic class lookup table
        model = self._env._model
        self._geom_to_class = np.zeros(model.ngeom + 1, dtype=np.int64)
        self._cube_body_ids: list[int] = []
        self._cube_geom_ids: list[int] = []
        for gid in range(model.ngeom):
            body_id = int(model.geom_bodyid[gid])
            bname = model.body(body_id).name or ""
            gname = model.geom(gid).name or ""
            if "object_0" in bname or "object_0" in gname:
                self._geom_to_class[gid] = 2
                self._cube_geom_ids.append(gid)
                if body_id not in self._cube_body_ids:
                    self._cube_body_ids.append(body_id)
            elif bname.startswith("ur5e") or "robotiq" in bname or "gripper" in bname:
                self._geom_to_class[gid] = 1
            else:
                self._geom_to_class[gid] = 0

        # Snapshot nominal dynamics so shifts stay reproducible & default 1.0 leaves physics exact
        self._nominal_gravity = model.opt.gravity.copy()
        self._nominal_cube_mass = {bid: float(model.body_mass[bid]) for bid in self._cube_body_ids}
        self._nominal_cube_inertia = {
            bid: model.body_inertia[bid].copy() for bid in self._cube_body_ids
        }
        self._nominal_cube_friction = {
            gid: model.geom_friction[gid].copy() for gid in self._cube_geom_ids
        }
        self._apply_dynamics_shift()

        self._step_count = 0
        self._rng = np.random.default_rng(0)
        self._target_pos = np.array([0.425, 0.0, 0.02], dtype=np.float64)
        self._target_quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self._goal_obs = np.zeros((3, self._img_size, self._img_size), dtype=np.float32)
        self._goal_mask = np.zeros((self._mask_size, self._mask_size), dtype=np.int64)

    def _pick_camera_name(self) -> str:
        model = self._env._model
        cams = [model.camera(i).name for i in range(model.ncam)]
        if "front_pixels" in cams:
            return "front_pixels"
        if "front" in cams:
            return "front"
        return cams[0] if cams else ""

    @property
    def action_dim(self) -> int:
        return self._sub_action_dim * self.action_block

    @property
    def proprio_dim(self) -> int:
        return int(self._env._data.qpos.shape[0])

    @property
    def obs_shape(self) -> tuple[int, int, int]:
        return (3, self._img_size, self._img_size)

    @property
    def mask_shape(self) -> tuple[int, int]:
        return (self._mask_size, self._mask_size)

    @property
    def num_mask_classes(self) -> int:
        return 3

    def _apply_dynamics_shift(self) -> None:
        model = self._env._model
        if self.gravity_scale != 1.0:
            model.opt.gravity[:] = self._nominal_gravity * self.gravity_scale
        if self.cube_mass_scale != 1.0:
            for bid in self._cube_body_ids:
                model.body_mass[bid] = self._nominal_cube_mass[bid] * self.cube_mass_scale
                model.body_inertia[bid] = self._nominal_cube_inertia[bid] * self.cube_mass_scale
        if self.cube_friction_scale != 1.0:
            for gid in self._cube_geom_ids:
                model.geom_friction[gid] = (
                    self._nominal_cube_friction[gid] * self.cube_friction_scale
                )

    def _format_rgb(self, raw_hwc: np.ndarray) -> np.ndarray:
        raw = raw_hwc
        if raw.shape[0] != self._img_size or raw.shape[1] != self._img_size:
            raw = np.asarray(
                Image.fromarray(raw).resize(
                    (self._img_size, self._img_size), resample=Image.Resampling.BILINEAR
                ),
                dtype=np.uint8,
            )
        img = np.transpose(raw.astype(np.float32) / 255.0, axes=(2, 0, 1))
        if self.brightness_scale != 1.0:
            img = np.clip(img * self.brightness_scale, 0.0, 1.0)
        if self.normalize_imagenet:
            img = (img - _IMAGENET_MEAN) / _IMAGENET_STD
        return np.ascontiguousarray(img, dtype=np.float32)

    def _render_rgb(self) -> np.ndarray:
        raw = (
            self._env.render(camera=self._camera_name) if self._camera_name else self._env.render()
        )
        return self._format_rgb(raw)

    def _render_mask(self) -> np.ndarray:
        cam = self._camera_name if self._camera_name else -1
        self._seg_renderer.update_scene(self._env._data, camera=cam)
        seg = self._seg_renderer.render()  # (H, W, 2): [obj_id, obj_type]
        obj_ids = seg[:, :, 0]
        obj_types = seg[:, :, 1]
        is_geom = obj_types == int(mujoco.mjtObj.mjOBJ_GEOM)
        safe_ids = np.clip(obj_ids, 0, len(self._geom_to_class) - 1)
        mask = np.where(is_geom, self._geom_to_class[safe_ids], 0)
        return np.ascontiguousarray(mask, dtype=np.int64)

    def _set_physics_state(self, qpos: np.ndarray, qvel: np.ndarray) -> None:
        self._env._data.qpos[:] = np.asarray(qpos, dtype=np.float64).reshape(-1)
        self._env._data.qvel[:] = np.asarray(qvel, dtype=np.float64).reshape(-1)
        mujoco.mj_forward(self._env._model, self._env._data)

    def _set_target_pos(
        self, target_pos: np.ndarray, target_quat: np.ndarray | None = None
    ) -> None:
        self._target_pos = np.asarray(target_pos, dtype=np.float64).reshape(3)
        if target_quat is not None:
            self._target_quat = np.asarray(target_quat, dtype=np.float64).reshape(4)
        # Update MuJoCo mocap target site if present (OGBench stores target in mocap_pos)
        if self._env._model.nmocap > 0:
            self._env._data.mocap_pos[0] = self._target_pos
            self._env._data.mocap_quat[0] = self._target_quat
        mujoco.mj_forward(self._env._model, self._env._data)

    def _get_cube_pos(self) -> np.ndarray:
        return np.asarray(self._env._data.qpos[14:17], dtype=np.float64).copy()

    def _build_info(self, done_env: bool = False) -> dict[str, object]:
        cube_pos = self._get_cube_pos()
        err = float(np.linalg.norm(cube_pos - self._target_pos))
        success = err < self.success_pos_threshold
        done = bool(
            done_env or (self.terminate_at_goal and success) or self._step_count >= self.max_steps
        )
        return {
            "reward": -err,
            "done": done,
            "success": success,
            "object_to_goal_dist": err,
            "block_pos_err": err * 1000.0,  # mm for readable comparison alongside Push-T px
            "step": self._step_count,
        }

    def reset_from_states(
        self,
        qpos: Sequence[float] | np.ndarray,
        qvel: Sequence[float] | np.ndarray,
        target_pos: Sequence[float] | np.ndarray | None = None,
        target_quat: Sequence[float] | np.ndarray | None = None,
    ) -> EnvStepOutput:
        """Reset deterministically from explicit MuJoCo ``(qpos, qvel)`` and target pose."""
        self._step_count = 0
        self._env.action_space.seed(0)
        self._env.reset(seed=0)
        qpos_arr = np.asarray(qpos, dtype=np.float64).reshape(-1)
        qvel_arr = np.asarray(qvel, dtype=np.float64).reshape(-1)

        if target_pos is not None:
            t_pos = np.asarray(target_pos, dtype=np.float64).reshape(3)
        else:
            t_pos = qpos_arr[14:17].copy()
        t_quat = (
            np.asarray(target_quat, dtype=np.float64).reshape(4)
            if target_quat is not None
            else qpos_arr[17:21].copy()
        )
        self._set_target_pos(t_pos, t_quat)

        # Render goal observation with cube placed at target pose
        goal_qpos = qpos_arr.copy()
        goal_qpos[14:17] = t_pos
        goal_qpos[17:21] = t_quat
        self._set_physics_state(goal_qpos, np.zeros_like(qvel_arr))
        self._goal_obs = self._render_rgb()
        self._goal_mask = self._render_mask()

        # Restore episode initial state
        self._set_physics_state(qpos_arr, qvel_arr)
        obs = self._render_rgb()
        mask = self._render_mask()
        proprio = qpos_arr.astype(np.float32)
        return EnvStepOutput(obs, proprio, mask, self._build_info(done_env=False))

    def reset(self, seed: int | None = None) -> EnvStepOutput:
        if seed is not None:
            self._rng = np.random.default_rng(seed)
            self._env.action_space.seed(int(seed))
        self._step_count = 0
        _, _ = self._env.reset(seed=seed)
        init_qpos = self._env._data.qpos.copy()
        init_qvel = self._env._data.qvel.copy()

        # Sample a reachable target by stepping randomly for goal_offset_steps
        for _ in range(self.goal_offset_steps):
            act = self._rng.uniform(-1.0, 1.0, size=(self._sub_action_dim,)).astype(np.float32)
            self._env.step(act)
        goal_pos = self._get_cube_pos()
        goal_quat = np.asarray(self._env._data.qpos[17:21], dtype=np.float64).copy()
        self._set_target_pos(goal_pos, goal_quat)
        self._goal_obs = self._render_rgb()
        self._goal_mask = self._render_mask()

        self._set_physics_state(init_qpos, init_qvel)
        obs = self._render_rgb()
        mask = self._render_mask()
        return EnvStepOutput(
            obs, init_qpos.astype(np.float32), mask, self._build_info(done_env=False)
        )

    def step(self, action: np.ndarray) -> EnvStepOutput:
        act = np.asarray(action, dtype=np.float32).reshape(self.action_block, self._sub_action_dim)
        terminated = False
        truncated = False
        for sub_idx in range(self.action_block):
            raw = np.clip(
                (act[sub_idx] * self.action_std + self.action_mean) * self.action_gain_scale,
                -1.0,
                1.0,
            )
            _, _, term, trunc, _ = self._env.step(raw)
            if term or trunc:
                terminated = bool(term)
                truncated = bool(trunc)
                break

        self._step_count += 1
        obs = self._render_rgb()
        mask = self._render_mask()
        proprio = np.asarray(self._env._data.qpos, dtype=np.float32).copy()
        info = self._build_info(done_env=(terminated or truncated))
        return EnvStepOutput(obs, proprio, mask, info)

    def get_goal_observation(self) -> tuple[np.ndarray, np.ndarray]:
        return self._goal_obs.copy(), self._goal_mask.copy()
