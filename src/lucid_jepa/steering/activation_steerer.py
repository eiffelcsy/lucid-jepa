"""Forward-hook inference-time latent activation steering for official LeWM."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch
import torch.nn as nn

from lucid_jepa.steering.base import LatentSteerer

if TYPE_CHECKING:
    from lucid_jepa.models.jepa import JEPAWorldModel


class ActivationSteerer(LatentSteerer):
    """Adds a masked or subspace-projected steering vector to a ``model.lewm`` layer.

    Supports:
      - ``protected_dims``: zero out explicit coordinate indices (backward-compatible).
      - ``protected_basis``: orthonormal basis ``U (D, K)`` whose span is projected out:
        ``v_proj = v - U (U^T v)``.
      - ``step_schedule``: ``"constant"``, ``"linear_decay"``, or ``"exp_decay"`` across
        autoregressive horizon steps (reset automatically per rollout/planning call).
    """

    def __init__(
        self,
        steering_vector: torch.Tensor | None = None,
        strength: float = 1.0,
        target_layer: str = "pred_proj",
        protected_dims: Sequence[int] | None = None,
        protected_basis: torch.Tensor | None = None,
        step_schedule: str = "constant",
        horizon_scale: int = 5,
    ) -> None:
        super().__init__()
        if step_schedule not in ("constant", "linear_decay", "exp_decay"):
            raise ValueError(
                f"Unknown step_schedule '{step_schedule}'. "
                "Choose 'constant', 'linear_decay', or 'exp_decay'."
            )
        self.strength = float(strength)
        self.target_layer = target_layer
        self.protected_dims = tuple(protected_dims) if protected_dims is not None else ()
        self._protected_basis: torch.Tensor | None = (
            protected_basis.detach().clone().float() if protected_basis is not None else None
        )
        self.step_schedule = step_schedule
        self.horizon_scale = max(1, int(horizon_scale))
        self._horizon_step = 0
        self._steering_vector: torch.Tensor | None = (
            steering_vector.detach().clone() if steering_vector is not None else None
        )
        self._handle: torch.utils.hooks.RemovableHandle | None = None
        self._model: JEPAWorldModel | None = None

    def set_steering_vector(self, vector: torch.Tensor | None) -> None:
        """Update the steering vector and reset the step schedule counter."""
        self._steering_vector = vector.detach().clone() if vector is not None else None
        self._horizon_step = 0

    def set_horizon_step(self, step: int) -> None:
        """Manually set the step counter used by ``step_schedule``."""
        self._horizon_step = max(0, int(step))

    def set_protected_basis(self, basis: torch.Tensor | None) -> None:
        """Set or clear orthonormal basis ``U (D, K)`` projected out of steering vectors."""
        self._protected_basis = basis.detach().clone().float() if basis is not None else None

    def _schedule_multiplier(self) -> float:
        if self.step_schedule == "constant":
            return 1.0
        k = self._horizon_step
        if self.step_schedule == "linear_decay":
            return max(0.0, 1.0 - (k / float(self.horizon_scale)))
        # exp_decay
        return float(0.6**k)

    def _masked_delta(self, ref: torch.Tensor) -> torch.Tensor | None:
        if self._steering_vector is None or self.strength == 0.0:
            return None
        vec = self._steering_vector.to(device=ref.device, dtype=ref.dtype)
        dim = ref.shape[-1]
        if vec.shape != (dim,):
            raise ValueError(
                f"Steering vector shape {tuple(vec.shape)} does not match output dim ({dim},)."
            )
        if self.protected_dims:
            mask = torch.ones(dim, device=ref.device, dtype=ref.dtype)
            idx = torch.as_tensor(self.protected_dims, device=ref.device, dtype=torch.long)
            if (idx < 0).any() or (idx >= dim).any():
                raise ValueError(
                    f"protected_dims {self.protected_dims} out of bounds for dim={dim}."
                )
            mask[idx] = 0.0
            vec = vec * mask

        if self._protected_basis is not None:
            basis = self._protected_basis.to(device=ref.device, dtype=ref.dtype)
            if basis.ndim != 2 or basis.shape[0] != dim:
                raise ValueError(
                    f"protected_basis shape {tuple(basis.shape)} incompatible with dim={dim}."
                )
            # Orthogonal projection: v_proj = v - U (U^T v)
            proj_coeffs = basis.T @ vec
            vec = vec - basis @ proj_coeffs

        mult = self._schedule_multiplier()
        if self.step_schedule != "constant":
            self._horizon_step = (self._horizon_step + 1) % self.horizon_scale
        return (self.strength * mult) * vec

    def apply(self, model: JEPAWorldModel) -> None:
        """Register forward hook on ``model.lewm.<target_layer>`` (or ``model.<target_layer>``)."""
        if self._is_applied:
            self.reset()

        root = getattr(model, "lewm", model)
        named_modules = dict(root.named_modules())
        if self.target_layer not in named_modules:
            top_layers = [n for n in named_modules if n and "." not in n]
            raise ValueError(
                f"Target layer '{self.target_layer}' not found in {type(root).__name__}. "
                f"Top-level layers: {top_layers}"
            )
        module = named_modules[self.target_layer]

        def _hook(
            _mod: nn.Module,
            _inputs: tuple[torch.Tensor, ...],
            output: torch.Tensor,
        ) -> torch.Tensor:
            delta = self._masked_delta(output)
            if delta is None:
                return output
            return output + delta

        self._handle = module.register_forward_hook(_hook)
        self._model = model
        self._is_applied = True

    def reset(self) -> None:
        """Remove registered forward hook and detach from model."""
        if self._handle is not None:
            self._handle.remove()
            self._handle = None
        self._horizon_step = 0
        self._model = None
        self._is_applied = False
