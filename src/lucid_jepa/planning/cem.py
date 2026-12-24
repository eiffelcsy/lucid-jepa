"""Cross-Entropy Method (CEM) latent MPC planner over JEPA rollouts."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch

from lucid_jepa.models.jepa import JEPAWorldModel
from lucid_jepa.motivation.self_satisfaction import SelfSatisfactionScorer


@dataclass
class PlanResult:
    """Output of a single CEM planning step."""

    best_action: torch.Tensor  # (A,)
    action_sequence: torch.Tensor  # (H, A)
    imagined_latents: torch.Tensor  # (H, D)
    best_score: float
    elite_actions: torch.Tensor  # (K, H, A)
    diagnostics: dict[str, Any]


class CEMPlanner:
    """Optimizes action sequences via latent mental rehearsal and SelfSatisfactionScorer."""

    def __init__(
        self,
        horizon: int = 8,
        action_dim: int = 2,
        num_samples: int = 64,
        num_elites: int = 8,
        num_iterations: int = 3,
        action_low: float = -1.0,
        action_high: float = 1.0,
        init_std: float = 0.5,
        min_std: float = 0.05,
        momentum: float = 0.1,
        warm_start: bool = True,
    ) -> None:
        if num_elites < 1 or num_elites > num_samples:
            raise ValueError(
                f"num_elites ({num_elites}) must be in [1, num_samples={num_samples}]."
            )
        if horizon < 1:
            raise ValueError(f"horizon must be >= 1, got {horizon}.")
        self.horizon = horizon
        self.action_dim = action_dim
        self.num_samples = num_samples
        self.num_elites = num_elites
        self.num_iterations = num_iterations
        self.action_low = float(action_low)
        self.action_high = float(action_high)
        self.init_std = float(init_std)
        self.min_std = float(min_std)
        self.momentum = float(momentum)
        self.warm_start = warm_start
        self._prev_mean: torch.Tensor | None = None

    def reset(self) -> None:
        """Clear warm-start action distribution between episodes."""
        self._prev_mean = None

    @torch.no_grad()
    def plan(
        self,
        world_model: JEPAWorldModel,
        z_0: torch.Tensor,
        scorer: SelfSatisfactionScorer,
        z_goal: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
        z_history: torch.Tensor | None = None,
        action_history: torch.Tensor | None = None,
        mc_dropout_weight: float = 0.0,
        mc_dropout_samples: int = 4,
        grounding_penalty_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
        grounding_weight: float = 0.0,
        grounded_proposal_rehearsal: bool = False,
    ) -> PlanResult:
        """Plan an optimal action sequence starting from latent state ``z_0``.

        Args:
            world_model: JEPAWorldModel (or DINOWMWorldModel) used for rollouts.
            z_0: Current latent state of shape (D,) or (1, D).
            scorer: SelfSatisfactionScorer evaluating imagined trajectories.
            z_goal: Optional goal latent of shape (D,) or (1, D).
            generator: Optional torch.Generator for deterministic sampling.
            z_history: Optional past latent states (L, D) or (1, L, D) prior to ``z_0``.
            action_history: Optional past actions (L, A) or (1, L, A) paired with ``z_history``.
            mc_dropout_weight: Optional penalty weight on elite MC-Dropout disagreement.
            mc_dropout_samples: Number of MC-Dropout forward passes when weight > 0.
            grounding_penalty_fn: Optional callback ``(elite_actions, det_z) -> (K,)``
                returning mask-free grounding instability (e.g., ``U_steer``).
            grounding_weight: Penalty weight ``lambda_u`` on ``grounding_penalty_fn``.
            grounded_proposal_rehearsal: If True and ``warm_start`` is enabled, update
                the warm-start proposal mean from the top grounded elites.
        """
        if z_0.ndim == 1:
            z_init = z_0.unsqueeze(0)
        elif z_0.ndim == 2 and z_0.shape[0] == 1:
            z_init = z_0
        else:
            raise ValueError(f"Expected z_0 of shape (D,) or (1, D), got {tuple(z_0.shape)}.")

        device = z_init.device
        dtype = z_init.dtype

        if self.warm_start and self._prev_mean is not None:
            mean = torch.zeros(self.horizon, self.action_dim, device=device, dtype=dtype)
            prev = self._prev_mean.to(device=device, dtype=dtype)
            if self.horizon > 1:
                mean[:-1] = prev[1:]
        else:
            mean = torch.zeros(self.horizon, self.action_dim, device=device, dtype=dtype)
        std = torch.full((self.horizon, self.action_dim), self.init_std, device=device, dtype=dtype)

        z_batch = z_init.expand(self.num_samples, -1)
        z_goal_batch = None
        if z_goal is not None:
            g = z_goal.unsqueeze(0) if z_goal.ndim == 1 else z_goal
            z_goal_batch = g.to(device=device, dtype=dtype).expand(self.num_samples, -1)

        zh_batch = None
        ah_batch = None
        if z_history is not None and action_history is not None and z_history.numel() > 0:
            zh_1 = z_history.unsqueeze(0) if z_history.ndim == 2 else z_history
            ah_1 = action_history.unsqueeze(0) if action_history.ndim == 2 else action_history
            zh_batch = zh_1.to(device=device, dtype=dtype).expand(self.num_samples, -1, -1)
            ah_batch = ah_1.to(device=device, dtype=dtype).expand(self.num_samples, -1, -1)

        best_score = -float("inf")
        best_seq = mean.clone()
        best_latents: torch.Tensor | None = None
        elite_actions = torch.zeros(
            self.num_elites, self.horizon, self.action_dim, device=device, dtype=dtype
        )
        last_components: dict[str, float] = {}

        for _ in range(self.num_iterations):
            noise = torch.randn(
                self.num_samples,
                self.horizon,
                self.action_dim,
                device=device,
                dtype=dtype,
                generator=generator,
            )
            samples = (mean.unsqueeze(0) + std.unsqueeze(0) * noise).clamp(
                self.action_low, self.action_high
            )
            z_hat_seq = world_model.rollout(
                z_batch, samples, z_history=zh_batch, action_history=ah_batch
            )
            sat_out = scorer.score(z_hat_seq, z_goal=z_goal_batch, z_0=z_batch)
            scores = sat_out.score

            elite_idx = torch.topk(scores, k=self.num_elites, largest=True).indices
            elite_actions = samples[elite_idx]
            new_mean = elite_actions.mean(dim=0)
            new_std = elite_actions.std(dim=0, unbiased=False).clamp_min(self.min_std)

            mean = self.momentum * mean + (1.0 - self.momentum) * new_mean
            std = self.momentum * std + (1.0 - self.momentum) * new_std

            iter_best_idx = elite_idx[0]
            iter_best_score = float(scores[iter_best_idx].item())
            if iter_best_score >= best_score:
                best_score = iter_best_score
                best_seq = samples[iter_best_idx].clone()
                best_latents = z_hat_seq[iter_best_idx].clone()
                last_components = {
                    k: float(v[iter_best_idx].item()) for k, v in sat_out.components.items()
                }

        # Optional selective MC-Dropout & mask-free grounding reranking on final top-K elites
        use_grounding = grounding_weight > 0.0 and grounding_penalty_fn is not None
        if (mc_dropout_weight > 0.0 or use_grounding) and elite_actions.shape[0] > 0:
            k_e = elite_actions.shape[0]
            z_e = z_init.expand(k_e, -1)
            zh_e = zh_batch[:k_e] if zh_batch is not None else None
            ah_e = ah_batch[:k_e] if ah_batch is not None else None
            zg_e = z_goal_batch[:k_e] if z_goal_batch is not None else None
            det_z = world_model.rollout(z_e, elite_actions, z_history=zh_e, action_history=ah_e)
            det_sat = scorer.score(det_z, z_goal=zg_e, z_0=z_e)
            rerank_scores = det_sat.score.clone()

            mc_var: torch.Tensor | None = None
            if mc_dropout_weight > 0.0:
                mc_trajs = world_model.rollout_with_mc_dropout(
                    z_e,
                    elite_actions,
                    num_samples=mc_dropout_samples,
                    z_history=zh_e,
                    action_history=ah_e,
                )  # (M, K, H, D)
                mc_mean = mc_trajs.mean(dim=0, keepdim=True)
                mc_var = (mc_trajs - mc_mean).square().sum(dim=-1).mean(dim=0).sum(dim=-1)  # (K,)
                rerank_scores = rerank_scores - mc_dropout_weight * mc_var

            u_ground: torch.Tensor | None = None
            if use_grounding:
                assert grounding_penalty_fn is not None
                u_ground = grounding_penalty_fn(elite_actions, det_z).to(
                    device=rerank_scores.device, dtype=rerank_scores.dtype
                )
                if u_ground.numel() > 1:
                    u_std = u_ground.std(unbiased=False)
                    sat_std = det_sat.score.std(unbiased=False)
                    if float(u_std.item()) > 1e-12 and float(sat_std.item()) > 1e-12:
                        u_eff = ((u_ground - u_ground.mean()) / u_std) * sat_std
                    else:
                        u_eff = u_ground
                else:
                    u_eff = u_ground
                rerank_scores = rerank_scores - float(grounding_weight) * u_eff

            order = torch.argsort(rerank_scores, descending=True)
            elite_actions = elite_actions[order]
            det_z = det_z[order]
            rerank_scores = rerank_scores[order]
            top_orig = int(order[0].item())

            best_score = float(rerank_scores[0].item())
            best_seq = elite_actions[0].clone()
            best_latents = det_z[0].clone()
            last_components = {k: float(v[top_orig].item()) for k, v in det_sat.components.items()}
            if mc_var is not None:
                last_components["mc_uncertainty"] = float(-mc_var[top_orig].item())
            if u_ground is not None:
                last_components["u_ground"] = float(-u_ground[top_orig].item())

            if grounded_proposal_rehearsal and self.warm_start:
                top_k_rehearsal = max(1, k_e // 2)
                mean = elite_actions[:top_k_rehearsal].mean(dim=0)

        if self.warm_start:
            self._prev_mean = mean.detach().clone()

        assert best_latents is not None
        return PlanResult(
            best_action=best_seq[0],
            action_sequence=best_seq,
            imagined_latents=best_latents,
            best_score=best_score,
            elite_actions=elite_actions,
            diagnostics={
                "mean_elite_std": float(std.mean().item()),
                "components": last_components,
            },
        )
