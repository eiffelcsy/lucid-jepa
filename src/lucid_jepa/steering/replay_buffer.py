"""Strictly unlabeled, read-only reference replay buffer for mask-free Lucid-TTA."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

_FORBIDDEN_META_KEYS = ("mask", "masks", "gt_mask", "gt_masks", "segmentation", "label", "labels")


@dataclass
class ReferenceReplayBuffer:
    """Fixed read-only buffer of unlabeled multi-step real latent transitions.

    Used exclusively by mask-free ``LucidTTAAdapter`` to compute:
      - joint real-transition physics gradients ``g_phys``, and
      - multi-step replay-physics breakage ``E_ground(Delta phi_opt)``.
    Carries zero segmentation masks or simulator labels.
    """

    z_0: torch.Tensor  # float32 (N, D)
    actions: torch.Tensor  # float32 (N, H, A)
    z_next: torch.Tensor  # float32 (N, H, D)
    z_history: torch.Tensor | None = None  # float32 (N, L, D)
    action_history: torch.Tensor | None = None  # float32 (N, L, A)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.z_0.ndim != 2:
            raise ValueError(f"Expected z_0 shape (N, D), got {tuple(self.z_0.shape)}.")
        if self.actions.ndim != 3:
            raise ValueError(f"Expected actions shape (N, H, A), got {tuple(self.actions.shape)}.")
        if self.z_next.ndim != 3:
            raise ValueError(f"Expected z_next shape (N, H, D), got {tuple(self.z_next.shape)}.")
        n, h, _ = self.actions.shape
        if self.z_0.shape[0] != n or self.z_next.shape[:2] != (n, h):
            raise ValueError(
                f"Inconsistent shapes: z_0={tuple(self.z_0.shape)}, "
                f"actions={tuple(self.actions.shape)}, z_next={tuple(self.z_next.shape)}."
            )
        if self.z_0.shape[1] != self.z_next.shape[2]:
            raise ValueError(
                f"Latent dim mismatch: z_0={self.z_0.shape[1]}, z_next={self.z_next.shape[2]}."
            )
        if (self.z_history is None) != (self.action_history is None):
            raise ValueError("z_history and action_history must either both be set or both None.")
        if self.z_history is not None and self.action_history is not None:
            if (
                self.z_history.ndim != 3
                or self.action_history.ndim != 3
                or self.z_history.shape[0] != n
                or self.action_history.shape[0] != n
                or self.z_history.shape[1] != self.action_history.shape[1]
            ):
                raise ValueError(
                    f"Invalid history shapes: z_history={tuple(self.z_history.shape)}, "
                    f"action_history={tuple(self.action_history.shape)}."
                )

        bad_keys = [
            k
            for k in self.metadata
            if any(
                tok in str(k).lower().replace("-", "_").split("_")
                or str(k).lower() in _FORBIDDEN_META_KEYS
                for tok in _FORBIDDEN_META_KEYS
            )
        ]
        if bad_keys:
            raise ValueError(
                "ReferenceReplayBuffer must remain strictly unlabeled; "
                f"forbidden metadata keys: {bad_keys}"
            )

        # Store immutable detached float32 copies so TTA steps can never mutate the buffer
        self.z_0 = self.z_0.detach().float().clone()
        self.actions = self.actions.detach().float().clone()
        self.z_next = self.z_next.detach().float().clone()
        if self.z_history is not None:
            self.z_history = self.z_history.detach().float().clone()
        if self.action_history is not None:
            self.action_history = self.action_history.detach().float().clone()
        self.metadata = dict(self.metadata)

    def __len__(self) -> int:
        return int(self.z_0.shape[0])

    def sample(
        self,
        batch_size: int,
        device: torch.device | str,
        generator: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor | None]:
        """Draw a read-only minibatch of unlabeled multi-step real transitions."""
        n = len(self)
        if n == 0:
            raise ValueError("Cannot sample from an empty ReferenceReplayBuffer.")
        k = min(max(1, int(batch_size)), n)
        if k == n:
            idx = torch.arange(n, dtype=torch.long)
        else:
            if generator is not None:
                gen_dev = generator.device
                idx = torch.randperm(n, generator=generator, device=gen_dev)[:k].cpu()
            else:
                idx = torch.randperm(n)[:k]
        return {
            "z_0": self.z_0[idx].to(device=device),
            "actions": self.actions[idx].to(device=device),
            "z_next": self.z_next[idx].to(device=device),
            "z_history": (
                self.z_history[idx].to(device=device) if self.z_history is not None else None
            ),
            "action_history": (
                self.action_history[idx].to(device=device)
                if self.action_history is not None
                else None
            ),
        }

    def _slice_indices(
        self, idx: torch.Tensor, device: torch.device | str
    ) -> dict[str, torch.Tensor | None]:
        return {
            "z_0": self.z_0[idx].to(device=device),
            "actions": self.actions[idx].to(device=device),
            "z_next": self.z_next[idx].to(device=device),
            "z_history": (
                self.z_history[idx].to(device=device) if self.z_history is not None else None
            ),
            "action_history": (
                self.action_history[idx].to(device=device)
                if self.action_history is not None
                else None
            ),
        }

    def sample_disjoint_pair(
        self,
        train_batch_size: int,
        val_batch_size: int,
        device: torch.device | str,
        generator: torch.Generator | None = None,
    ) -> tuple[dict[str, torch.Tensor | None], dict[str, torch.Tensor | None]]:
        """Draw strictly disjoint ``(ref_train, ref_val)`` minibatches from the buffer."""
        n = len(self)
        if n == 0:
            raise ValueError("Cannot sample from an empty ReferenceReplayBuffer.")
        if generator is not None:
            perm = torch.randperm(n, generator=generator, device=generator.device).cpu()
        else:
            perm = torch.randperm(n)
        if n == 1:
            single = self._slice_indices(perm[:1], device=device)
            return single, single
        k_train = min(max(1, int(train_batch_size)), n - 1)
        k_val = min(max(1, int(val_batch_size)), n - k_train)
        train_idx = perm[:k_train]
        val_idx = perm[k_train : k_train + k_val]
        return (
            self._slice_indices(train_idx, device=device),
            self._slice_indices(val_idx, device=device),
        )

    def save(self, path: str | Path) -> None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "z_0": self.z_0.cpu(),
            "actions": self.actions.cpu(),
            "z_next": self.z_next.cpu(),
            "z_history": self.z_history.cpu() if self.z_history is not None else None,
            "action_history": (
                self.action_history.cpu() if self.action_history is not None else None
            ),
            "metadata": self.metadata,
        }
        torch.save(payload, out_path)

    @classmethod
    def load(cls, path: str | Path) -> ReferenceReplayBuffer:
        payload = torch.load(Path(path), map_location="cpu", weights_only=False)
        for bad in _FORBIDDEN_META_KEYS:
            if bad in payload:
                raise ValueError(
                    f"Refusing to load ReferenceReplayBuffer containing forbidden key '{bad}'."
                )
        return cls(
            z_0=payload["z_0"],
            actions=payload["actions"],
            z_next=payload["z_next"],
            z_history=payload.get("z_history"),
            action_history=payload.get("action_history"),
            metadata=dict(payload.get("metadata") or {}),
        )

    @classmethod
    def from_unlabeled_rollouts(
        cls,
        z_0: torch.Tensor,
        actions: torch.Tensor,
        z_next: torch.Tensor,
        z_history: torch.Tensor | None = None,
        action_history: torch.Tensor | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> ReferenceReplayBuffer:
        return cls(
            z_0=z_0,
            actions=actions,
            z_next=z_next,
            z_history=z_history,
            action_history=action_history,
            metadata=metadata or {},
        )
