"""Unified environment wrapper interface returning RGB, proprio, and GT masks."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, NamedTuple

import numpy as np


class EnvStepOutput(NamedTuple):
    """Canonical step/reset output tuple across all Phase 1+ environments."""

    obs_rgb: np.ndarray  # float32 (3, H, W) in [0, 1]
    proprio: np.ndarray  # float32 (proprio_dim,)
    gt_instance_mask: np.ndarray  # int64 (H_m, W_m)
    info: dict[str, Any]


class BaseEnv(ABC):
    """Abstract interface shared by DummyEnv, Push-T, OGBench-Cube, and ManiSkill3."""

    @property
    @abstractmethod
    def action_dim(self) -> int:
        """Dimensionality of continuous action vector."""

    @property
    @abstractmethod
    def proprio_dim(self) -> int:
        """Dimensionality of proprioceptive state vector."""

    @property
    @abstractmethod
    def obs_shape(self) -> tuple[int, int, int]:
        """RGB observation shape (C, H, W)."""

    @property
    @abstractmethod
    def mask_shape(self) -> tuple[int, int]:
        """Ground-truth instance mask shape (H_m, W_m)."""

    @property
    @abstractmethod
    def num_mask_classes(self) -> int:
        """Number of semantic/instance classes including background (0)."""

    @property
    def foreground_classes(self) -> tuple[int, ...]:
        """Interactable object + agent classes excluded from static background."""
        return tuple(range(1, self.num_mask_classes))

    @property
    def agent_class(self) -> int:
        """Mask class ID corresponding to the controllable agent/robot."""
        return 1

    @property
    def wall_class(self) -> int | None:
        """Mask class ID for static wall/obstacle geometry, or None if absent."""
        return None

    @abstractmethod
    def reset(self, seed: int | None = None) -> EnvStepOutput:
        """Reset episode and return initial observation tuple."""

    @abstractmethod
    def step(self, action: np.ndarray) -> EnvStepOutput:
        """Step environment with continuous action and return observation tuple."""

    @abstractmethod
    def get_goal_observation(self) -> tuple[np.ndarray, np.ndarray]:
        """Return (goal_obs_rgb, goal_gt_mask) for goal-conditioned latent planning."""
