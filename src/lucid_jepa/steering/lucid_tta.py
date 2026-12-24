"""Mask-free physically grounded test-time steering (Lucid-TTA / Regime C).

STRICT ARCHITECTURAL ISOLATION:
    This module intentionally imports ZERO segmentation probes, masks, or
    probe-Jacobian subspace utilities. Every physical-grounding signal comes
    solely from weight-steering dynamics on unlabeled real transitions
    (``B_ep`` and read-only ``B_ref``).
"""

from __future__ import annotations

import copy
import math
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from lucid_jepa.steering.replay_buffer import ReferenceReplayBuffer
from lucid_jepa.steering.weight_adapter import SelectiveWeightAdapter

if TYPE_CHECKING:
    from lucid_jepa.motivation.self_satisfaction import SelfSatisfactionScorer


class LucidTTAAdapter(SelectiveWeightAdapter):
    """Mask-free grounded test-time adaptation via weight-steering dynamics.

    Combines:
      1. Physics-vs-goal gradient conflict projection (weight-space PCGrad) on
         steerable conditioning weights ``phi_steer``.
      2. Multi-step replay-physics breakage gating (``E_ground``) on a fixed
         read-only unlabeled reference buffer ``B_ref`` with backtracking.
      3. Weight-update rollout stability (``U_steer``) via a virtual pure-physics
         lookahead step ``phi' = phi + Delta phi_phys``.
      4. Adaptive grounding-gated optimism ``alpha_t``.
    """

    def __init__(
        self,
        target_modules: tuple[str, ...] = ("action_encoder", "adaLN_modulation"),
        rank: int = 4,
        alpha: float = 1.0,
        lr: float = 1e-2,
        weight_decay: float = 1e-2,
        use_grad_conflict_proj: bool = True,
        use_replay_breakage_gate: bool = True,
        use_rollout_stability_gate: bool = True,
        use_adaptive_alpha: bool = True,
        replay_breakage_tol: float = 0.002,
        backtrack_factor: float = 0.5,
        max_backtracks: int = 3,
        gamma_u: float = 5.0,
        tau_u: float = 0.005,
        gamma_g: float = 4.0,
        ref_loss_weight: float = 0.5,
        ref_batch_size: int = 8,
        multi_step_ep_loss: bool = True,
        phys_lookahead_lr: float | None = None,
        mc_dropout_weight: float = 0.0,
        mc_dropout_samples: int = 4,
    ) -> None:
        super().__init__(
            target_modules=target_modules,
            rank=rank,
            alpha=alpha,
            lr=lr,
            weight_decay=weight_decay,
        )
        self.use_grad_conflict_proj = bool(use_grad_conflict_proj)
        self.use_replay_breakage_gate = bool(use_replay_breakage_gate)
        self.use_rollout_stability_gate = bool(use_rollout_stability_gate)
        self.use_adaptive_alpha = bool(use_adaptive_alpha)
        self.replay_breakage_tol = float(replay_breakage_tol)
        self.backtrack_factor = float(backtrack_factor)
        self.max_backtracks = max(0, int(max_backtracks))
        self.gamma_u = float(gamma_u)
        self.tau_u = float(tau_u)
        self.gamma_g = float(gamma_g)
        self.ref_loss_weight = float(ref_loss_weight)
        self.ref_batch_size = max(1, int(ref_batch_size))
        self.multi_step_ep_loss = bool(multi_step_ep_loss)
        self.phys_lookahead_lr = (
            float(phys_lookahead_lr) if phys_lookahead_lr is not None else 0.05
        )
        self.mc_dropout_weight = float(mc_dropout_weight)
        self.mc_dropout_samples = max(1, int(mc_dropout_samples))

        self._ref_buffer: ReferenceReplayBuffer | None = None
        self._hooks_active: bool = False

    def set_ref_buffer(self, ref_buffer: ReferenceReplayBuffer | None) -> None:
        """Attach or clear the read-only unlabeled reference replay buffer."""
        self._ref_buffer = ref_buffer

    def _ensure_batched_ep(
        self,
        z_obs: torch.Tensor,
        actions: torch.Tensor,
        z_next_obs: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z_seq = z_obs.unsqueeze(0) if z_obs.ndim == 2 else z_obs
        a_seq = actions.unsqueeze(0) if actions.ndim == 2 else actions
        z_tgt = z_next_obs.unsqueeze(0) if z_next_obs.ndim == 2 else z_next_obs
        return z_seq, a_seq, z_tgt

    def _compute_physics_loss(
        self,
        z_obs: torch.Tensor,
        actions: torch.Tensor,
        z_next_obs: torch.Tensor,
        ref_batch: dict[str, torch.Tensor | None] | None = None,
    ) -> torch.Tensor:
        assert self._model is not None
        z_seq, a_seq, z_tgt = self._ensure_batched_ep(z_obs, actions, z_next_obs)
        if self.multi_step_ep_loss and a_seq.shape[1] >= 2:
            z_hat_ep = self._model.rollout(z_seq[:, 0], a_seq)
            ep_loss = F.mse_loss(z_hat_ep, z_tgt.detach())
        else:
            z_pred = self._model.predict_next(z_seq, a_seq)
            ep_loss = F.mse_loss(z_pred, z_tgt.detach())

        if ref_batch is not None and self.ref_loss_weight > 0.0:
            z0_r = ref_batch["z_0"]
            a_r = ref_batch["actions"]
            zt_r = ref_batch["z_next"]
            assert z0_r is not None and a_r is not None and zt_r is not None
            z_hat_r = self._model.rollout(
                z0_r,
                a_r,
                z_history=ref_batch.get("z_history"),
                action_history=ref_batch.get("action_history"),
            )
            ref_loss = F.mse_loss(z_hat_r, zt_r.detach())
            return ep_loss + self.ref_loss_weight * ref_loss
        return ep_loss

    @torch.no_grad()
    def _eval_ref_loss(self, ref_batch: dict[str, torch.Tensor | None]) -> float:
        assert self._model is not None
        z0_r = ref_batch["z_0"]
        a_r = ref_batch["actions"]
        zt_r = ref_batch["z_next"]
        assert z0_r is not None and a_r is not None and zt_r is not None
        z_hat_r = self._model.rollout(
            z0_r,
            a_r,
            z_history=ref_batch.get("z_history"),
            action_history=ref_batch.get("action_history"),
        )
        return float(F.mse_loss(z_hat_r, zt_r).item())

    def _adapter_reg_loss(self) -> torch.Tensor:
        return sum(
            self._adapter_for(name).delta_weight().square().sum() for name in self._target_layers
        )

    def _grad_list_to_flat(self, grads: list[torch.Tensor]) -> torch.Tensor:
        return torch.cat([g.reshape(-1) for g in grads], dim=0)

    def _snapshot_adapters(self) -> dict[str, torch.Tensor]:
        return {k: v.detach().clone() for k, v in self._adapters.state_dict().items()}

    def _restore_adapters(self, state: dict[str, torch.Tensor]) -> None:
        self._adapters.load_state_dict(state, strict=True)

    @staticmethod
    def _project_conflicting_grad(
        g_goal: list[torch.Tensor],
        g_phys: list[torch.Tensor],
        use_proj: bool = True,
    ) -> tuple[list[torch.Tensor], float, bool]:
        """Project ``g_goal`` onto half-space orthogonal to ``g_phys`` if ``dot < 0``."""
        eps = 1e-8
        flat_p = torch.cat([g.reshape(-1) for g in g_phys], dim=0)
        flat_g = torch.cat([g.reshape(-1) for g in g_goal], dim=0)
        p_norm_sq = float(flat_p.dot(flat_p).item())
        g_norm = float(flat_g.norm().item())
        p_norm = p_norm_sq**0.5
        dot = float(flat_g.dot(flat_p).item())
        cos = dot / (p_norm * g_norm + eps) if (p_norm > 0.0 and g_norm > 0.0) else 0.0

        if use_proj and dot < 0.0 and p_norm_sq > eps:
            scale = dot / (p_norm_sq + eps)
            proj = [gg - scale * gp for gg, gp in zip(g_goal, g_phys, strict=True)]
            return proj, cos, True
        return g_goal, cos, False

    def compute_rollout_stability(
        self,
        z_init: torch.Tensor,
        candidate_actions: torch.Tensor,
        z_obs: torch.Tensor,
        actions: torch.Tensor,
        z_next_obs: torch.Tensor,
        z_history: torch.Tensor | None = None,
        action_history: torch.Tensor | None = None,
        ref_batch: dict[str, torch.Tensor | None] | None = None,
    ) -> torch.Tensor:
        """Compute mask-free weight-update rollout stability ``U_steer(a)`` of shape ``(K,)``.

        Takes one virtual pure-physics step ``phi' = phi + Delta phi_phys`` on real
        unlabeled transitions and measures mean squared latent rollout shift across
        candidate action sequences. Strictly non-mutating: restores exact adapter
        weights and hook state in ``finally:``.
        """
        if not self._is_applied or self._model is None:
            raise RuntimeError(
                "LucidTTAAdapter must be applied before compute_rollout_stability()."
            )

        k_cand = candidate_actions.shape[0]
        if z_init.ndim == 1:
            z0_b = z_init.unsqueeze(0).expand(k_cand, -1)
        elif z_init.shape[0] == 1 and k_cand > 1:
            z0_b = z_init.expand(k_cand, -1)
        else:
            z0_b = z_init
        z0_b = z0_b.detach()
        cand_a = candidate_actions.detach()
        zh_b = z_history.detach() if z_history is not None else None
        ah_b = action_history.detach() if action_history is not None else None

        adapter_params = list(self._adapters.parameters())
        saved_state = self._snapshot_adapters()
        installed_here = False
        handles: list[torch.utils.hooks.RemovableHandle] = []
        if not self._hooks_active:
            handles = self._install_lora_hooks()
            self._hooks_active = True
            installed_here = True

        try:
            with torch.no_grad():
                z_phi = self._model.rollout(z0_b, cand_a, z_history=zh_b, action_history=ah_b)

            # Explicitly enable grad so callers like CEMPlanner (@torch.no_grad) work cleanly
            with torch.enable_grad():
                phys_loss = self._compute_physics_loss(
                    z_obs.detach(), actions.detach(), z_next_obs.detach(), ref_batch=ref_batch
                )
                reg_loss = self._adapter_reg_loss()
                g_phys_raw = torch.autograd.grad(
                    phys_loss + self.weight_decay * reg_loss,
                    adapter_params,
                    allow_unused=True,
                )

            with torch.no_grad():
                sq_sum = z0_b.new_tensor(0.0)
                for g in g_phys_raw:
                    if g is not None and torch.isfinite(g).all():
                        sq_sum = sq_sum + g.square().sum()
                g_norm = float(sq_sum.sqrt().item())
                if g_norm > 1e-12:
                    inv_norm = 1.0 / (g_norm + 1e-8)
                    for p, g in zip(adapter_params, g_phys_raw, strict=True):
                        if g is not None and torch.isfinite(g).all():
                            p.data.sub_(self.phys_lookahead_lr * (g * inv_norm))
                z_phi_prime = self._model.rollout(z0_b, cand_a, z_history=zh_b, action_history=ah_b)
                u_steer = (z_phi - z_phi_prime).square().sum(dim=-1).mean(dim=-1)
            return u_steer.detach()
        finally:
            self._restore_adapters(saved_state)
            if installed_here:
                for handle in handles:
                    handle.remove()
                self._hooks_active = False
            self.sync_weights()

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
        z_history: torch.Tensor | None = None,
        action_history: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> dict[str, float]:
        """Run mask-free grounded TTA (Regime C) on steerable adapter parameters only."""
        if not self._is_applied or self._model is None:
            raise RuntimeError("LucidTTAAdapter must be applied before episodic_update().")

        adapter_params = list(self._adapters.parameters())
        optimizer = torch.optim.Adam(adapter_params, lr=self.lr)
        device = adapter_params[0].device

        ref_train: dict[str, torch.Tensor | None] | None = None
        ref_val: dict[str, torch.Tensor | None] | None = None
        if self._ref_buffer is not None and len(self._ref_buffer) > 0:
            ref_train, ref_val = self._ref_buffer.sample_disjoint_pair(
                self.ref_batch_size,
                self.ref_batch_size,
                device=device,
                generator=generator,
            )

        handles = self._install_lora_hooks()
        self._hooks_active = True

        last_pred = 0.0
        last_sat = 0.0
        last_reg = 0.0
        last_cos = 0.0
        last_projected = 0.0
        last_breakage = 0.0
        last_u_steer = 0.0
        last_alpha_eff = 0.0
        total_backtracks = 0.0
        last_rejected = 0.0

        try:
            for _ in range(num_steps):
                ref_loss_before = self._eval_ref_loss(ref_val) if ref_val is not None else 0.0

                # 1. Pure physics gradient on real transitions (B_ep U B_ref_train)
                phys_loss = self._compute_physics_loss(
                    z_obs, actions, z_next_obs, ref_batch=ref_train
                )
                reg_loss = self._adapter_reg_loss()
                phys_obj = phys_loss + self.weight_decay * reg_loss
                g_phys_raw = torch.autograd.grad(phys_obj, adapter_params, allow_unused=True)
                g_phys = [
                    g.detach() if g is not None else torch.zeros_like(p)
                    for p, g in zip(adapter_params, g_phys_raw, strict=True)
                ]

                last_pred = float(phys_loss.detach().item())
                last_reg = float(reg_loss.detach().item())

                # 2. Optimistic planning gradient, stability signal, PCGrad, & adaptive alpha_t
                has_opt = (
                    scorer is not None
                    and candidate_actions is not None
                    and satisfaction_weight > 0.0
                )
                if has_opt:
                    assert scorer is not None and candidate_actions is not None
                    z_seq, _, _ = self._ensure_batched_ep(z_obs, actions, z_next_obs)
                    z_init = z_seq[:, -1].detach()
                    if z_init.shape[0] == 1 and candidate_actions.shape[0] > 1:
                        z_init = z_init.expand(candidate_actions.shape[0], -1)

                    u_ground_val = 0.0
                    if self.use_rollout_stability_gate:
                        u_vec = self.compute_rollout_stability(
                            z_init=z_init,
                            candidate_actions=candidate_actions,
                            z_obs=z_obs,
                            actions=actions,
                            z_next_obs=z_next_obs,
                            z_history=z_history,
                            action_history=action_history,
                            ref_batch=ref_train,
                        )
                        u_steer_val = float(u_vec.mean().item())
                        last_u_steer = u_steer_val
                        u_ground_val += u_steer_val

                    if self.mc_dropout_weight > 0.0:
                        with torch.no_grad():
                            mc_trajs = self._model.rollout_with_mc_dropout(
                                z_init,
                                candidate_actions.detach(),
                                num_samples=self.mc_dropout_samples,
                                z_history=z_history,
                                action_history=action_history,
                            )
                            mc_mean = mc_trajs.mean(dim=0, keepdim=True)
                            u_mc = float((mc_trajs - mc_mean).square().sum(dim=-1).mean().item())
                        u_ground_val += self.mc_dropout_weight * u_mc

                    z_hat = self._model.rollout(
                        z_init,
                        candidate_actions.detach(),
                        z_history=z_history,
                        action_history=action_history,
                    )
                    sat_mean = scorer.score(z_hat, z_goal=z_goal, z_0=z_init).score.mean()
                    last_sat = float(sat_mean.detach().item())
                    g_goal_raw = torch.autograd.grad(-sat_mean, adapter_params, allow_unused=True)
                    g_goal = [
                        g.detach() if g is not None else torch.zeros_like(p)
                        for p, g in zip(adapter_params, g_goal_raw, strict=True)
                    ]

                    g_goal_proj, cos, did_proj = self._project_conflicting_grad(
                        g_goal=g_goal,
                        g_phys=g_phys,
                        use_proj=self.use_grad_conflict_proj,
                    )
                    last_cos = cos
                    last_projected = 1.0 if did_proj else 0.0

                    if self.use_adaptive_alpha:
                        exponent = -self.gamma_u * max(
                            0.0, u_ground_val - self.tau_u
                        ) - self.gamma_g * max(0.0, -cos)
                        alpha_t = float(satisfaction_weight) * math.exp(exponent)
                    else:
                        alpha_t = float(satisfaction_weight)
                else:
                    g_goal_proj = [torch.zeros_like(p) for p in adapter_params]
                    alpha_t = 0.0
                    last_cos = 0.0
                    last_projected = 0.0

                # 3. Backtracking update gated by multi-step replay-physics breakage
                pre_state = self._snapshot_adapters()
                pre_opt_state = copy.deepcopy(optimizer.state_dict())
                alpha_try = alpha_t
                accepted = False
                last_rejected = 0.0
                last_breakage = 0.0

                for attempt in range(self.max_backtracks + 1):
                    optimizer.zero_grad(set_to_none=True)
                    for p, gp, gg in zip(adapter_params, g_phys, g_goal_proj, strict=True):
                        p.grad = gp + alpha_try * gg
                    optimizer.step()

                    if self.use_replay_breakage_gate and ref_val is not None:
                        breakage = self._eval_ref_loss(ref_val) - ref_loss_before
                        last_breakage = breakage
                        if breakage <= self.replay_breakage_tol:
                            accepted = True
                            break
                        # Reject tentative update and backtrack
                        self._restore_adapters(pre_state)
                        optimizer.load_state_dict(copy.deepcopy(pre_opt_state))
                        if attempt < self.max_backtracks:
                            total_backtracks += 1.0
                            if attempt == self.max_backtracks - 1:
                                # Final retry falls back to pure physics update (alpha=0)
                                alpha_try = 0.0
                            else:
                                alpha_try *= self.backtrack_factor
                    else:
                        accepted = True
                        break

                if not accepted:
                    self._restore_adapters(pre_state)
                    optimizer.load_state_dict(copy.deepcopy(pre_opt_state))
                    last_alpha_eff = 0.0
                    last_rejected = 1.0
                else:
                    last_alpha_eff = alpha_try
        finally:
            for handle in handles:
                handle.remove()
            self._hooks_active = False

        self.sync_weights()
        return {
            "steer/pred_loss": last_pred,
            "steer/satisfaction": last_sat,
            "steer/delta_norm_sq": last_reg,
            "lucid/grad_cos": last_cos,
            "lucid/grad_projected": last_projected,
            "lucid/replay_breakage": last_breakage,
            "lucid/u_steer_mean": last_u_steer,
            "lucid/alpha_eff": last_alpha_eff,
            "lucid/backtracks": total_backtracks,
            "lucid/rejected": last_rejected,
        }
