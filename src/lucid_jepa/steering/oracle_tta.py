"""Probe-guided oracle steering adapter (ABLATION / UPPER-BOUND ONLY).

Unlike primary mask-free ``LucidTTAAdapter``, this variant optionally uses a
frozen external ``SegmentationProbe`` (and its Jacobian subspace basis ``U``)
to project optimistic latent gradients onto ``P_perp = I - U U^T`` and add
unsupervised mass-conservation (``L_cons``) and wall-overlap (``L_obs``)
regularizers. Keep this strictly as an ablation against mask-free Lucid-TTA.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from lucid_jepa.steering.weight_adapter import SelectiveWeightAdapter

if TYPE_CHECKING:
    from lucid_jepa.motivation.self_satisfaction import SelfSatisfactionScorer
    from lucid_jepa.probes.segmentation_probe import SegmentationProbe


class ProbeGuidedOracleAdapter(SelectiveWeightAdapter):
    """Ablation-only oracle steerer using frozen probe subspace & conservation penalties."""

    def __init__(
        self,
        target_modules: tuple[str, ...] = ("action_encoder", "adaLN_modulation"),
        rank: int = 4,
        alpha: float = 1.0,
        lr: float = 1e-2,
        weight_decay: float = 1e-2,
        protected_basis: torch.Tensor | None = None,
        cons_weight: float = 0.0,
        obs_weight: float = 0.0,
        object_classes: Sequence[int] = (1, 2),
        agent_class: int = 1,
        wall_class: int | None = None,
    ) -> None:
        super().__init__(
            target_modules=target_modules,
            rank=rank,
            alpha=alpha,
            lr=lr,
            weight_decay=weight_decay,
        )
        self._protected_basis: torch.Tensor | None = (
            protected_basis.detach().clone().float() if protected_basis is not None else None
        )
        self.cons_weight = float(cons_weight)
        self.obs_weight = float(obs_weight)
        self.object_classes = tuple(int(c) for c in object_classes)
        self.agent_class = int(agent_class)
        self.wall_class = int(wall_class) if wall_class is not None else None
        self._probe: SegmentationProbe | None = None

    def set_protected_basis(self, basis: torch.Tensor | None) -> None:
        self._protected_basis = basis.detach().clone().float() if basis is not None else None

    def set_probe(
        self,
        probe: SegmentationProbe | None,
        object_classes: Sequence[int] | None = None,
        wall_class: int | None = None,
        agent_class: int | None = None,
    ) -> None:
        """Attach a strictly frozen external probe for ablation-only penalties."""
        if probe is not None:
            if probe.training:
                raise ValueError("ProbeGuidedOracleAdapter requires a frozen probe in eval mode.")
            if any(p.requires_grad for p in probe.parameters()):
                raise ValueError("ProbeGuidedOracleAdapter requires all probe params frozen.")
        self._probe = probe
        if object_classes is not None:
            self.object_classes = tuple(int(c) for c in object_classes)
        if wall_class is not None:
            self.wall_class = int(wall_class)
        if agent_class is not None:
            self.agent_class = int(agent_class)

    def _compute_probe_penalties(
        self,
        z_hat: torch.Tensor,
        z_init: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute unsupervised mass-conservation ``L_cons`` and wall-overlap ``L_obs``."""
        zero = z_hat.new_tensor(0.0)
        if self._probe is None or (self.cons_weight <= 0.0 and self.obs_weight <= 0.0):
            return zero, zero

        probs_hat = torch.softmax(self._probe(z_hat), dim=-3)  # (K, H, C, H_m, W_m)
        with torch.no_grad():
            probs_0 = torch.softmax(self._probe(z_init.detach()), dim=-3)  # (K, C, H_m, W_m)

        cons_loss = zero
        if self.cons_weight > 0.0 and self.object_classes:
            valid_c = [c for c in self.object_classes if c < probs_hat.shape[-3]]
            if valid_c:
                mass_hat = probs_hat[..., valid_c, :, :].mean(dim=(-2, -1))  # (K, H, |C_obj|)
                mass_0 = (
                    probs_0[:, valid_c, :, :].mean(dim=(-2, -1)).unsqueeze(1)
                )  # (K, 1, |C_obj|)
                cons_loss = (mass_hat - mass_0).square().sum(dim=-1).mean()

        obs_loss = zero
        if (
            self.obs_weight > 0.0
            and self.wall_class is not None
            and self.wall_class < probs_0.shape[-3]
            and self.agent_class < probs_hat.shape[-3]
        ):
            p_agent = probs_hat[..., self.agent_class, :, :]  # (K, H, H_m, W_m)
            p_wall = probs_0[:, self.wall_class, :, :].unsqueeze(1)  # (K, 1, H_m, W_m)
            obs_loss = (p_agent * p_wall).mean(dim=(-2, -1)).mean()

        return cons_loss, obs_loss

    def episodic_update(
        self,
        z_obs: torch.Tensor,
        actions: torch.Tensor,
        z_next_obs: torch.Tensor,
        z_goal: torch.Tensor | None = None,
        scorer: SelfSatisfactionScorer | None = None,
        candidate_actions: torch.Tensor | None = None,
        satisfaction_weight: float = 0.0,
        num_steps: int = 1,
    ) -> dict[str, float]:
        if not self._is_applied or self._model is None:
            raise RuntimeError("ProbeGuidedOracleAdapter must be applied before episodic_update().")

        adapter_params = list(self._adapters.parameters())
        optimizer = torch.optim.Adam(adapter_params, lr=self.lr)
        handles = self._install_lora_hooks()

        last_pred = 0.0
        last_sat = 0.0
        last_reg = 0.0
        last_cons = 0.0
        last_obs = 0.0

        try:
            for _ in range(num_steps):
                optimizer.zero_grad()

                z_seq = z_obs.unsqueeze(0) if z_obs.ndim == 2 else z_obs
                a_seq = actions.unsqueeze(0) if actions.ndim == 2 else actions
                z_tgt = z_next_obs.unsqueeze(0) if z_next_obs.ndim == 2 else z_next_obs

                z_pred = self._model.predict_next(z_seq, a_seq)
                pred_loss = F.mse_loss(z_pred, z_tgt.detach())

                cons_loss = pred_loss.new_tensor(0.0)
                obs_loss = pred_loss.new_tensor(0.0)
                sat_mean = pred_loss.new_tensor(0.0)

                z_hook = None
                if scorer is not None and candidate_actions is not None and satisfaction_weight > 0:
                    z_init = z_seq[:, -1].detach()
                    if z_init.shape[0] == 1 and candidate_actions.shape[0] > 1:
                        z_init = z_init.expand(candidate_actions.shape[0], -1)
                    z_hat = self._model.rollout(z_init, candidate_actions)

                    # Optional probe-Jacobian nullspace projection on optimistic gradient
                    # (kept attached until after total_loss.backward()).
                    if self._protected_basis is not None and z_hat.requires_grad:
                        u_mat = self._protected_basis.to(device=z_hat.device, dtype=z_hat.dtype)

                        def _proj_hook(
                            grad: torch.Tensor, basis: torch.Tensor = u_mat
                        ) -> torch.Tensor:
                            return grad - (grad @ basis) @ basis.T

                        z_hook = z_hat.register_hook(_proj_hook)

                    sat_out = scorer.score(z_hat, z_goal=z_goal, z_0=z_init)
                    sat_mean = sat_out.score.mean()

                    # Unsupervised conservation & obstacle penalties (unprojected)
                    if self._probe is not None and (
                        self.cons_weight > 0.0 or self.obs_weight > 0.0
                    ):
                        z_hat_pen = self._model.rollout(z_init, candidate_actions)
                        cons_loss, obs_loss = self._compute_probe_penalties(z_hat_pen, z_init)

                reg_loss = sum(
                    self._adapter_for(name).delta_weight().square().sum()
                    for name in self._target_layers
                )
                total_loss = (
                    pred_loss
                    - satisfaction_weight * sat_mean
                    + self.cons_weight * cons_loss
                    + self.obs_weight * obs_loss
                    + self.weight_decay * reg_loss
                )
                try:
                    total_loss.backward()
                finally:
                    if z_hook is not None:
                        z_hook.remove()
                optimizer.step()

                last_pred = float(pred_loss.detach().item())
                last_sat = float(sat_mean.detach().item())
                last_reg = float(reg_loss.detach().item())
                last_cons = float(cons_loss.detach().item())
                last_obs = float(obs_loss.detach().item())
        finally:
            for handle in handles:
                handle.remove()

        self.sync_weights()
        return {
            "steer/pred_loss": last_pred,
            "steer/satisfaction": last_sat,
            "steer/delta_norm_sq": last_reg,
            "oracle/cons_loss": last_cons,
            "oracle/obs_loss": last_obs,
        }
