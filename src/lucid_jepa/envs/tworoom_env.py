"""Two-Room 2D navigation environment matching ``quentinll/lewm-tworooms``.

Supports an optional ``swm/TwoRoom-v1`` Gymnasium backend (when
``stable-worldmodel`` is installed on the L40S machine) and a deterministic,
dependency-free builtin physics/renderer backend with exact wall-obstacle
collision and segmentation masks:

    0: floor / background
    1: circular agent
    2: vertical dividing wall obstacle (with centered doorway)
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np
from PIL import Image

from lucid_jepa.envs.action_scaler import TWOROOM_DEFAULT_SCALER, ActionScaler
from lucid_jepa.envs.base import BaseEnv, EnvStepOutput

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def _clamp_circle_aabb(
    x: float,
    y: float,
    radius: float,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
) -> tuple[float, float]:
    """Push circle center ``(x, y)`` out of axis-aligned wall box if overlapping."""
    cx = float(np.clip(x, x_min, x_max))
    cy = float(np.clip(y, y_min, y_max))
    dx = x - cx
    dy = y - cy
    dist_sq = dx * dx + dy * dy
    if dist_sq >= radius * radius:
        return x, y
    if dist_sq > 1e-12:
        dist = dist_sq**0.5
        push = radius - dist
        return x + (dx / dist) * push, y + (dy / dist) * push
    # Center lies inside the AABB: push out along nearest face
    left = abs(x - x_min)
    right = abs(x_max - x)
    bottom = abs(y - y_min)
    top = abs(y_max - y)
    m = min(left, right, bottom, top)
    if m == left:
        return x_min - radius, y
    if m == right:
        return x_max + radius, y
    if m == bottom:
        return x, y_min - radius
    return x, y_max + radius


class TwoRoomEnv(BaseEnv):
    """Action-blocked 2D Two-Room navigation environment with wall masks."""

    _WALL_X_HALF = 0.08
    _DOOR_Y_HALF = 0.25
    _AGENT_RADIUS = 0.08
    _SUB_STEP_SCALE = 0.12

    def __init__(
        self,
        img_size: int = 224,
        mask_size: int = 64,
        action_block: int = 5,
        max_steps: int = 10,
        goal_offset_steps: int = 25,
        normalize_imagenet: bool = True,
        action_scaler_path: str | None = None,
        success_pos_threshold: float = 0.25,
        backend: Literal["auto", "builtin", "swm"] = "auto",
    ) -> None:
        self._img_size = int(img_size)
        self._mask_size = int(mask_size)
        self.action_block = int(action_block)
        self.max_steps = int(max_steps)
        self.goal_offset_steps = int(goal_offset_steps)
        self.normalize_imagenet = bool(normalize_imagenet)
        self.success_pos_threshold = float(success_pos_threshold)

        scaler = (
            ActionScaler.from_json(action_scaler_path)
            if action_scaler_path is not None
            else TWOROOM_DEFAULT_SCALER
        )
        self.action_mean = scaler.mean.copy()
        self.action_std = scaler.std.copy()
        self._sub_action_dim = int(scaler.dim)

        self._swm_env = None
        if backend in ("auto", "swm"):
            try:
                import gymnasium as gym

                self._swm_env = gym.make("swm/TwoRoom-v1")
                self.backend = "swm"
            except Exception:
                if backend == "swm":
                    raise
                self.backend = "builtin"
        else:
            self.backend = "builtin"

        self._step_count = 0
        self._rng = np.random.default_rng(0)
        self._pos = np.array([-0.55, 0.0], dtype=np.float64)
        self._vel = np.array([0.0, 0.0], dtype=np.float64)
        self._goal_pos = np.array([0.55, 0.0], dtype=np.float64)
        self._goal_obs = np.zeros((3, self._img_size, self._img_size), dtype=np.float32)
        self._goal_mask = np.zeros((self._mask_size, self._mask_size), dtype=np.int64)

        # Precompute coordinate grids for fast vectorized rendering
        self._rgb_grid = self._make_grid(self._img_size)
        self._mask_grid = self._make_grid(self._mask_size)
        self._wall_rgb_mask = self._compute_wall_mask(*self._rgb_grid)
        self._wall_seg_mask = self._compute_wall_mask(*self._mask_grid)

    @staticmethod
    def _make_grid(size: int) -> tuple[np.ndarray, np.ndarray]:
        axis = np.linspace(-1.0, 1.0, size, dtype=np.float32)
        yy, xx = np.meshgrid(axis, axis, indexing="ij")
        return xx, yy

    def _compute_wall_mask(self, xx: np.ndarray, yy: np.ndarray) -> np.ndarray:
        in_x = np.abs(xx) <= self._WALL_X_HALF
        in_wall_y = np.abs(yy) > self._DOOR_Y_HALF
        return in_x & in_wall_y

    @property
    def action_dim(self) -> int:
        return self._sub_action_dim * self.action_block

    @property
    def proprio_dim(self) -> int:
        return 4

    @property
    def obs_shape(self) -> tuple[int, int, int]:
        return (3, self._img_size, self._img_size)

    @property
    def mask_shape(self) -> tuple[int, int]:
        return (self._mask_size, self._mask_size)

    @property
    def num_mask_classes(self) -> int:
        return 3

    @property
    def agent_class(self) -> int:
        return 1

    @property
    def wall_class(self) -> int | None:
        return 2

    def _resolve_collisions(self, x: float, y: float) -> tuple[float, float]:
        r = self._AGENT_RADIUS
        lim = 1.0 - r
        x = float(np.clip(x, -lim, lim))
        y = float(np.clip(y, -lim, lim))
        # Upper wall segment: y in [_DOOR_Y_HALF, 1.0]
        x, y = _clamp_circle_aabb(
            x, y, r, -self._WALL_X_HALF, self._WALL_X_HALF, self._DOOR_Y_HALF, 1.0
        )
        # Lower wall segment: y in [-1.0, -_DOOR_Y_HALF]
        x, y = _clamp_circle_aabb(
            x, y, r, -self._WALL_X_HALF, self._WALL_X_HALF, -1.0, -self._DOOR_Y_HALF
        )
        return float(np.clip(x, -lim, lim)), float(np.clip(y, -lim, lim))

    def _step_builtin(self, raw_sub_action: np.ndarray) -> None:
        u = np.clip(np.asarray(raw_sub_action, dtype=np.float64), -1.0, 1.0)
        dx = float(u[0]) * self._SUB_STEP_SCALE
        dy = float(u[1]) * self._SUB_STEP_SCALE
        # Integrate in small substeps to prevent tunneling through the dividing wall
        n_sub = 4
        x, y = float(self._pos[0]), float(self._pos[1])
        for _ in range(n_sub):
            x, y = self._resolve_collisions(x + dx / n_sub, y + dy / n_sub)
        self._vel = np.array([x - float(self._pos[0]), y - float(self._pos[1])], dtype=np.float64)
        self._pos = np.array([x, y], dtype=np.float64)

    def _render_rgb(self) -> np.ndarray:
        if self._swm_env is not None:
            raw = self._swm_env.render()
            if raw.shape[0] != self._img_size or raw.shape[1] != self._img_size:
                raw = np.asarray(
                    Image.fromarray(raw).resize(
                        (self._img_size, self._img_size), resample=Image.Resampling.BILINEAR
                    ),
                    dtype=np.uint8,
                )
            img = np.transpose(raw.astype(np.float32) / 255.0, axes=(2, 0, 1))
        else:
            xx, yy = self._rgb_grid
            canvas = np.full((self._img_size, self._img_size, 3), 240, dtype=np.float32)
            # Subtle wall shading (dark slate)
            canvas[self._wall_rgb_mask] = np.array([51.0, 65.0, 85.0], dtype=np.float32)
            # Subtle green goal ring
            g_dist = np.sqrt((xx - self._goal_pos[0]) ** 2 + (yy - self._goal_pos[1]) ** 2)
            goal_ring = (g_dist >= self._AGENT_RADIUS * 0.9) & (g_dist <= self._AGENT_RADIUS * 1.25)
            canvas[goal_ring] = np.array([34.0, 197.0, 94.0], dtype=np.float32)
            # Blue circular agent
            a_dist = np.sqrt((xx - self._pos[0]) ** 2 + (yy - self._pos[1]) ** 2)
            canvas[a_dist <= self._AGENT_RADIUS] = np.array([37.0, 99.0, 235.0], dtype=np.float32)
            img = np.transpose(canvas / 255.0, axes=(2, 0, 1))

        if self.normalize_imagenet:
            img = (img - _IMAGENET_MEAN) / _IMAGENET_STD
        return np.ascontiguousarray(img, dtype=np.float32)

    def _render_mask(self) -> np.ndarray:
        xx, yy = self._mask_grid
        mask = np.zeros((self._mask_size, self._mask_size), dtype=np.int64)
        mask[self._wall_seg_mask] = 2
        a_dist = np.sqrt((xx - self._pos[0]) ** 2 + (yy - self._pos[1]) ** 2)
        mask[a_dist <= self._AGENT_RADIUS] = 1
        return mask

    def _get_proprio(self) -> np.ndarray:
        return np.array([self._pos[0], self._pos[1], self._vel[0], self._vel[1]], dtype=np.float32)

    def _build_info(self, done_env: bool = False) -> dict[str, object]:
        dist = float(np.linalg.norm(self._pos - self._goal_pos))
        success = dist < self.success_pos_threshold
        done = bool(done_env or success or self._step_count >= self.max_steps)
        return {
            "reward": -dist,
            "done": done,
            "success": success,
            "object_to_goal_dist": dist,
            "block_pos_err": dist,
            "step": self._step_count,
        }

    def _sync_swm_state(self, pos: np.ndarray, goal_pos: np.ndarray | None = None) -> None:
        if self._swm_env is None:
            return
        unwrapped = self._swm_env.unwrapped
        if hasattr(unwrapped, "_set_state"):
            unwrapped._set_state(np.asarray(pos, dtype=np.float32))
        if goal_pos is not None and hasattr(unwrapped, "_set_goal_state"):
            unwrapped._set_goal_state(np.asarray(goal_pos, dtype=np.float32))

    def reset_from_states(
        self,
        init_state: Sequence[float] | np.ndarray,
        goal_state: Sequence[float] | np.ndarray,
    ) -> EnvStepOutput:
        """Reset deterministically from 2-D ``(x, y)`` or 4-D ``(x, y, vx, vy)`` states."""
        self._step_count = 0
        init_arr = np.asarray(init_state, dtype=np.float64).reshape(-1)
        goal_arr = np.asarray(goal_state, dtype=np.float64).reshape(-1)
        init_xy = np.array(self._resolve_collisions(float(init_arr[0]), float(init_arr[1])))
        goal_xy = np.array(self._resolve_collisions(float(goal_arr[0]), float(goal_arr[1])))

        if self._swm_env is not None:
            self._swm_env.reset(seed=0)
            self._sync_swm_state(goal_arr, goal_arr)

        # Render goal observation
        self._pos = goal_xy.copy()
        self._vel = np.zeros(2, dtype=np.float64)
        self._goal_pos = goal_xy.copy()
        self._goal_obs = self._render_rgb()
        self._goal_mask = self._render_mask()

        # Restore initial state
        if self._swm_env is not None:
            self._sync_swm_state(init_arr, goal_arr)
        self._pos = init_xy.copy()
        self._vel = init_arr[2:4].copy() if init_arr.size >= 4 else np.zeros(2, dtype=np.float64)
        return EnvStepOutput(
            self._render_rgb(),
            self._get_proprio(),
            self._render_mask(),
            self._build_info(done_env=False),
        )

    def reset(self, seed: int | None = None) -> EnvStepOutput:
        if seed is not None:
            self._rng = np.random.default_rng(int(seed))
        self._step_count = 0
        start_x = float(self._rng.uniform(-0.82, -0.25))
        start_y = float(self._rng.uniform(-0.78, 0.78))
        goal_x = float(self._rng.uniform(0.25, 0.82))
        goal_y = float(self._rng.uniform(-0.78, 0.78))
        return self.reset_from_states([start_x, start_y], [goal_x, goal_y])

    def sample_interaction_action(self, rng: np.random.Generator) -> np.ndarray:
        """Sample a persistent macro-action that traverses across the doorway."""
        direction = rng.uniform(-1.0, 1.0, size=(self._sub_action_dim,)).astype(np.float32)
        noise = rng.normal(0.0, 0.15, size=(self.action_block, self._sub_action_dim)).astype(
            np.float32
        )
        raw = np.clip(direction[None, :] + noise, -1.0, 1.0)
        scaled = (raw - self.action_mean[None, :]) / self.action_std[None, :]
        return scaled.reshape(-1).astype(np.float32)

    def step(self, action: np.ndarray) -> EnvStepOutput:
        act = np.asarray(action, dtype=np.float32).reshape(self.action_block, self._sub_action_dim)
        terminated = False
        truncated = False
        for sub_idx in range(self.action_block):
            raw = np.clip(act[sub_idx] * self.action_std + self.action_mean, -1.0, 1.0)
            if self._swm_env is not None:
                _, _, term, trunc, _ = self._swm_env.step(raw)
                unwrapped = self._swm_env.unwrapped
                if hasattr(unwrapped, "state"):
                    st = np.asarray(unwrapped.state, dtype=np.float64).reshape(-1)
                    self._pos = st[:2].copy()
                if term or trunc:
                    terminated = bool(term)
                    truncated = bool(trunc)
                    break
            else:
                self._step_builtin(raw)

        self._step_count += 1
        return EnvStepOutput(
            self._render_rgb(),
            self._get_proprio(),
            self._render_mask(),
            self._build_info(done_env=(terminated or truncated)),
        )

    def get_goal_observation(self) -> tuple[np.ndarray, np.ndarray]:
        return self._goal_obs.copy(), self._goal_mask.copy()
