"""Zero-dependency synthetic 2D pushing environment with exact GT masks."""

from __future__ import annotations

import numpy as np

from lucid_jepa.envs.base import BaseEnv, EnvStepOutput


class DummyMovingObjectEnv(BaseEnv):
    """Fast pure-NumPy 2D environment for CPU testing and CI.

    Classes in ``gt_instance_mask``:
        0: static background
        1: controllable agent disk
        2: interactable target object square
    """

    def __init__(
        self,
        img_size: int = 32,
        mask_size: int = 32,
        max_steps: int = 50,
        step_size: float = 0.12,
        success_threshold: float = 0.25,
        agent_radius: float = 0.10,
        object_half_size: float = 0.11,
    ) -> None:
        self._img_size = img_size
        self._mask_size = mask_size
        self.max_steps = max_steps
        self.step_size = step_size
        self.success_threshold = success_threshold
        self.agent_radius = agent_radius
        self.object_half_size = object_half_size

        self._rng = np.random.default_rng(0)
        self._agent_pos = np.array([-0.5, 0.0], dtype=np.float32)
        self._object_pos = np.array([0.0, 0.0], dtype=np.float32)
        self._goal_pos = np.array([0.5, 0.0], dtype=np.float32)
        self._step_count = 0

    @property
    def action_dim(self) -> int:
        return 2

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

    def _grid(self, size: int) -> tuple[np.ndarray, np.ndarray]:
        coords = np.linspace(-1.0, 1.0, size, dtype=np.float32)
        yy, xx = np.meshgrid(coords, coords, indexing="ij")
        return xx, yy

    def _render_state(
        self,
        agent_pos: np.ndarray,
        object_pos: np.ndarray,
        goal_pos: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        # RGB render
        xx, yy = self._grid(self._img_size)
        img = np.full((3, self._img_size, self._img_size), 0.12, dtype=np.float32)

        goal_mask = ((xx - goal_pos[0]) ** 2 + (yy - goal_pos[1]) ** 2) <= (
            self.agent_radius * 1.15
        ) ** 2
        img[1, goal_mask] = 0.85

        obj_mask = (np.abs(xx - object_pos[0]) <= self.object_half_size) & (
            np.abs(yy - object_pos[1]) <= self.object_half_size
        )
        img[0, obj_mask] = 0.90
        img[1, obj_mask] = 0.45
        img[2, obj_mask] = 0.15

        agent_mask = ((xx - agent_pos[0]) ** 2 + (yy - agent_pos[1]) ** 2) <= self.agent_radius**2
        img[0, agent_mask] = 0.20
        img[1, agent_mask] = 0.55
        img[2, agent_mask] = 0.95

        # Exact instance segmentation mask at mask_size
        if self._mask_size == self._img_size:
            m_obj, m_agent = obj_mask, agent_mask
        else:
            mxx, myy = self._grid(self._mask_size)
            m_obj = (np.abs(mxx - object_pos[0]) <= self.object_half_size) & (
                np.abs(myy - object_pos[1]) <= self.object_half_size
            )
            m_agent = ((mxx - agent_pos[0]) ** 2 + (myy - agent_pos[1]) ** 2) <= (
                self.agent_radius**2
            )

        mask = np.zeros((self._mask_size, self._mask_size), dtype=np.int64)
        mask[m_obj] = 2
        mask[m_agent] = 1
        return img, mask

    def _proprio(self) -> np.ndarray:
        return np.concatenate([self._agent_pos, self._object_pos]).astype(np.float32)

    def _dist_to_goal(self) -> float:
        return float(np.linalg.norm(self._object_pos - self._goal_pos))

    def reset(self, seed: int | None = None) -> EnvStepOutput:
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._step_count = 0
        self._agent_pos = self._rng.uniform(-0.6, -0.25, size=2).astype(np.float32)
        self._object_pos = self._rng.uniform(-0.15, 0.15, size=2).astype(np.float32)
        self._goal_pos = self._rng.uniform(0.35, 0.65, size=2).astype(np.float32)
        obs, mask = self._render_state(self._agent_pos, self._object_pos, self._goal_pos)
        dist = self._dist_to_goal()
        info = {
            "reward": -dist,
            "done": False,
            "success": dist <= self.success_threshold,
            "object_to_goal_dist": dist,
            "step": self._step_count,
        }
        return EnvStepOutput(obs, self._proprio(), mask, info)

    def step(self, action: np.ndarray) -> EnvStepOutput:
        act = np.asarray(action, dtype=np.float32).reshape(self.action_dim)
        act = np.clip(act, -1.0, 1.0)
        self._agent_pos = np.clip(self._agent_pos + self.step_size * act, -0.9, 0.9)

        # Simple inelastic contact push when agent overlaps object
        diff = self._object_pos - self._agent_pos
        dist_ao = float(np.linalg.norm(diff))
        contact_dist = self.agent_radius + self.object_half_size
        if dist_ao < contact_dist:
            direction = diff / max(dist_ao, 1e-6)
            push = (contact_dist - dist_ao) * direction
            self._object_pos = np.clip(self._object_pos + push, -0.85, 0.85)

        self._step_count += 1
        dist_goal = self._dist_to_goal()
        success = dist_goal <= self.success_threshold
        done = success or (self._step_count >= self.max_steps)

        obs, mask = self._render_state(self._agent_pos, self._object_pos, self._goal_pos)
        info = {
            "reward": -dist_goal,
            "done": done,
            "success": success,
            "object_to_goal_dist": dist_goal,
            "step": self._step_count,
        }
        return EnvStepOutput(obs, self._proprio(), mask, info)

    def get_goal_observation(self) -> tuple[np.ndarray, np.ndarray]:
        goal_agent = np.clip(self._goal_pos - np.array([0.22, 0.0], dtype=np.float32), -0.9, 0.9)
        return self._render_state(goal_agent, self._goal_pos, self._goal_pos)
