"""Z-score action normalization matching upstream ``stable-worldmodel`` / ``le-wm``."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class ActionScaler:
    """Per-dimension Z-score scaler matching ``sklearn.preprocessing.StandardScaler``."""

    mean: np.ndarray  # float32 (action_sub_dim,)
    std: np.ndarray  # float32 (action_sub_dim,)

    def __post_init__(self) -> None:
        mean = np.asarray(self.mean, dtype=np.float32).reshape(-1)
        std = np.asarray(self.std, dtype=np.float32).reshape(-1)
        if mean.shape != std.shape:
            raise ValueError(f"mean shape {mean.shape} != std shape {std.shape}.")
        safe_std = np.where(np.abs(std) < 1e-8, 1.0, std).astype(np.float32)
        object.__setattr__(self, "mean", mean)
        object.__setattr__(self, "std", safe_std)

    @property
    def dim(self) -> int:
        return int(self.mean.shape[0])

    @classmethod
    def fit(cls, actions: np.ndarray) -> ActionScaler:
        """Fit ``StandardScaler`` stats (ddof=0) after dropping rows containing NaN/Inf."""
        arr = np.asarray(actions, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[:, None]
        if arr.ndim != 2:
            raise ValueError(f"Expected 1D or 2D actions array, got shape {arr.shape}.")
        valid_mask = np.isfinite(arr).all(axis=1)
        clean = arr[valid_mask]
        if clean.shape[0] == 0:
            raise ValueError("Cannot fit ActionScaler on an array with zero finite rows.")
        mean = clean.mean(axis=0)
        std = clean.std(axis=0, ddof=0)
        std = np.where(std < 1e-8, 1.0, std)
        return cls(mean=mean.astype(np.float32), std=std.astype(np.float32))

    def normalize(self, raw_action: np.ndarray) -> np.ndarray:
        """Normalize raw action (..., D) or flattened action block (..., K*D)."""
        arr = np.asarray(raw_action, dtype=np.float32)
        d = self.dim
        if arr.shape[-1] == d:
            return (arr - self.mean) / self.std
        if arr.shape[-1] % d == 0:
            k = arr.shape[-1] // d
            mean_tile = np.tile(self.mean, k)
            std_tile = np.tile(self.std, k)
            return (arr - mean_tile) / std_tile
        raise ValueError(f"Action last dim {arr.shape[-1]} is not divisible by scaler dim {d}.")

    def denormalize(self, normed_action: np.ndarray) -> np.ndarray:
        """Inverse-transform normalized action (..., D) or flattened block (..., K*D)."""
        arr = np.asarray(normed_action, dtype=np.float32)
        d = self.dim
        if arr.shape[-1] == d:
            return arr * self.std + self.mean
        if arr.shape[-1] % d == 0:
            k = arr.shape[-1] // d
            mean_tile = np.tile(self.mean, k)
            std_tile = np.tile(self.std, k)
            return arr * std_tile + mean_tile
        raise ValueError(f"Action last dim {arr.shape[-1]} is not divisible by scaler dim {d}.")

    def to_dict(self) -> dict[str, list[float]]:
        return {
            "mean": [float(x) for x in self.mean.tolist()],
            "std": [float(x) for x in self.std.tolist()],
        }

    def to_json(self, path: str | Path, extra_metadata: dict[str, object] | None = None) -> None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, object] = self.to_dict()
        if extra_metadata:
            payload.update(extra_metadata)
        out_path.write_text(json.dumps(payload, indent=2) + "\n")

    @classmethod
    def from_json(cls, path: str | Path) -> ActionScaler:
        payload = json.loads(Path(path).read_text())
        return cls(
            mean=np.asarray(payload["mean"], dtype=np.float32),
            std=np.asarray(payload["std"], dtype=np.float32),
        )


PUSHT_DEFAULT_SCALER = ActionScaler(
    mean=np.array([0.0, 0.0], dtype=np.float32),
    std=np.array([0.25, 0.25], dtype=np.float32),
)

CUBE_DEFAULT_SCALER = ActionScaler(
    mean=np.zeros(5, dtype=np.float32),
    std=np.ones(5, dtype=np.float32),
)

TWOROOM_DEFAULT_SCALER = ActionScaler(
    mean=np.zeros(2, dtype=np.float32),
    std=np.ones(2, dtype=np.float32),
)

LIBERO_DEFAULT_SCALER = ActionScaler(
    mean=np.zeros(7, dtype=np.float32),
    std=np.ones(7, dtype=np.float32),
)
