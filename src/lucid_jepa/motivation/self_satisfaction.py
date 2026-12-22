"""Internal latent self-satisfaction scorers for JEPA mental rehearsal."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class SatisfactionOutput:
    """Scalar satisfaction score per trajectory plus diagnostic breakdowns."""

    score: torch.Tensor  # (B,)
    per_step: dict[str, torch.Tensor]
    components: dict[str, torch.Tensor]


class SelfSatisfactionScorer(ABC, nn.Module):
    """Abstract interface evaluating imagined latent rollouts without pixels."""

    @abstractmethod
    def score(
        self,
        z_hat_seq: torch.Tensor,
        z_goal: torch.Tensor | None = None,
        z_0: torch.Tensor | None = None,
    ) -> SatisfactionOutput:
        """Score imagined latent sequences of shape (B, H, D)."""

    def forward(
        self,
        z_hat_seq: torch.Tensor,
        z_goal: torch.Tensor | None = None,
        z_0: torch.Tensor | None = None,
    ) -> SatisfactionOutput:
        return self.score(z_hat_seq=z_hat_seq, z_goal=z_goal, z_0=z_0)


def _ensure_batched_seq(z_hat_seq: torch.Tensor) -> torch.Tensor:
    if z_hat_seq.ndim != 3:
        raise ValueError(f"Expected z_hat_seq of shape (B, H, D), got {tuple(z_hat_seq.shape)}.")
    return z_hat_seq


class GoalEnergyScorer(SelfSatisfactionScorer):
    """Negative discounted L2 energy toward a goal latent embedding z_g.

    When ``terminal_only=True``, evaluates only the final imagined step
    ``pred[:, -1]`` matching ``third_party/le-wm/jepa.py:criterion`` MSE sum.
    """

    def __init__(self, gamma: float = 0.95, terminal_only: bool = False) -> None:
        super().__init__()
        if not (0.0 < gamma <= 1.0):
            raise ValueError(f"gamma must be in (0, 1], got {gamma}.")
        self.gamma = gamma
        self.terminal_only = bool(terminal_only)

    def score(
        self,
        z_hat_seq: torch.Tensor,
        z_goal: torch.Tensor | None = None,
        z_0: torch.Tensor | None = None,
    ) -> SatisfactionOutput:
        del z_0
        z_hat_seq = _ensure_batched_seq(z_hat_seq)
        if z_goal is None:
            raise ValueError("GoalEnergyScorer requires z_goal.")

        if z_goal.ndim == 1:
            goal = z_goal.view(1, 1, -1)
        elif z_goal.ndim == 2:
            goal = z_goal.unsqueeze(1)
        else:
            raise ValueError(f"Expected z_goal shape (D,) or (B, D), got {tuple(z_goal.shape)}.")

        if self.terminal_only:
            sq_dist = (z_hat_seq[:, -1:] - goal.detach()).square().sum(dim=-1)  # (B, 1)
            energy = sq_dist.squeeze(-1)
            total = -energy
            return SatisfactionOutput(
                score=total,
                per_step={"goal_energy": sq_dist},
                components={"goal": total},
            )

        horizon = z_hat_seq.shape[1]
        exponents = torch.arange(
            horizon - 1, -1, -1, device=z_hat_seq.device, dtype=z_hat_seq.dtype
        )
        discounts = self.gamma**exponents  # (H,)

        sq_dist = (z_hat_seq - goal).square().sum(dim=-1)  # (B, H)
        weighted = sq_dist * discounts.unsqueeze(0)
        energy = weighted.sum(dim=-1)
        total = -energy

        return SatisfactionOutput(
            score=total,
            per_step={"goal_energy": weighted},
            components={"goal": total},
        )


class TrajectorySmoothnessScorer(SelfSatisfactionScorer):
    """Negative second-order latent curvature with optional contact-aware gating.

    Modes:
      - ``"l2"``: standard sum of squared accelerations ``||a_k||^2``.
      - ``"huber"``: C1 pseudo-Huber penalty on acceleration norm ``||a_k||``
        (quadratic below ``huber_delta``, linear above) so discrete contact or
        grasp transitions in 3D manipulation are not excessively penalized.
      - ``"trimmed"``: drops the top ``trim_k`` largest curvature steps per
        rollout when summing energy, allowing sharp phase switches while still
        discouraging sustained jitter.
    """

    def __init__(
        self,
        mode: str = "l2",
        huber_delta: float = 1.0,
        trim_k: int = 1,
    ) -> None:
        super().__init__()
        if mode not in ("l2", "huber", "trimmed"):
            raise ValueError(f"Unknown smoothness mode '{mode}'. Use 'l2', 'huber', or 'trimmed'.")
        if huber_delta <= 0.0:
            raise ValueError(f"huber_delta must be > 0, got {huber_delta}.")
        if trim_k < 0:
            raise ValueError(f"trim_k must be >= 0, got {trim_k}.")
        self.mode = mode
        self.huber_delta = float(huber_delta)
        self.trim_k = int(trim_k)

    def score(
        self,
        z_hat_seq: torch.Tensor,
        z_goal: torch.Tensor | None = None,
        z_0: torch.Tensor | None = None,
    ) -> SatisfactionOutput:
        del z_goal
        z_hat_seq = _ensure_batched_seq(z_hat_seq)

        if z_0 is not None:
            if z_0.ndim == 1:
                init = z_0.view(1, 1, -1).expand(z_hat_seq.shape[0], -1, -1)
            elif z_0.ndim == 2:
                init = z_0.unsqueeze(1)
            else:
                raise ValueError(f"Expected z_0 shape (D,) or (B, D), got {tuple(z_0.shape)}.")
            traj = torch.cat([init, z_hat_seq], dim=1)
        else:
            traj = z_hat_seq

        if traj.shape[1] < 3:
            zeros_b = z_hat_seq.new_zeros(z_hat_seq.shape[0])
            zeros_bh = z_hat_seq.new_zeros(z_hat_seq.shape[0], 0)
            return SatisfactionOutput(
                score=zeros_b,
                per_step={"curvature_energy": zeros_bh},
                components={"smoothness": zeros_b},
            )

        vel = traj[:, 1:] - traj[:, :-1]  # (B, L-1, D)
        accel = vel[:, 1:] - vel[:, :-1]  # (B, L-2, D)
        if self.mode == "huber":
            a_norm = torch.sqrt(accel.square().sum(dim=-1) + 1e-8)
            d = self.huber_delta
            curvature = torch.where(a_norm <= d, a_norm.square(), 2.0 * d * a_norm - d * d)
            energy = curvature.sum(dim=-1)
        elif self.mode == "trimmed":
            curvature = accel.square().sum(dim=-1)  # (B, L-2)
            n_steps = curvature.shape[1]
            if n_steps > 1 and self.trim_k > 0:
                keep_k = max(1, n_steps - min(self.trim_k, n_steps - 1))
                kept, _ = torch.topk(curvature, k=keep_k, dim=-1, largest=False)
                energy = kept.sum(dim=-1)
            else:
                energy = curvature.sum(dim=-1)
        else:
            curvature = accel.square().sum(dim=-1)  # (B, L-2)
            energy = curvature.sum(dim=-1)
        total = -energy

        return SatisfactionOutput(
            score=total,
            per_step={"curvature_energy": curvature},
            components={"smoothness": total},
        )


class ManifoldPlausibilityScorer(SelfSatisfactionScorer):
    """Lightweight OOD drift penalty under an isotropic Gaussian latent prior."""

    def __init__(self, norm_threshold: float = 1.5) -> None:
        super().__init__()
        self.norm_threshold = norm_threshold

    def score(
        self,
        z_hat_seq: torch.Tensor,
        z_goal: torch.Tensor | None = None,
        z_0: torch.Tensor | None = None,
    ) -> SatisfactionOutput:
        del z_goal, z_0
        z_hat_seq = _ensure_batched_seq(z_hat_seq)
        mean_sq_norm = z_hat_seq.square().mean(dim=-1)  # (B, H)
        excess = F.relu(mean_sq_norm - self.norm_threshold).square()
        energy = excess.sum(dim=-1)
        total = -energy

        return SatisfactionOutput(
            score=total,
            per_step={"plausibility_energy": excess},
            components={"plausibility": total},
        )


class EmpiricalPlausibilityScorer(SelfSatisfactionScorer):
    """SIGReg-calibrated plausibility penalty fitted on real training-set latents.

    Standardizes each latent dimension by empirical ``(mean, std)`` and penalizes
    squared-norm excess above the empirical ``quantile`` (default 95th percentile)
    so the penalty fires actively on OOD drift rather than sitting idle at 1.5.
    """

    def __init__(
        self,
        mean: torch.Tensor,
        std: torch.Tensor,
        threshold: float,
        quantile: float = 0.95,
    ) -> None:
        super().__init__()
        mean_t = mean.detach().float().reshape(1, 1, -1)
        std_t = std.detach().float().clamp_min(1e-4).reshape(1, 1, -1)
        self.register_buffer("mean", mean_t)
        self.register_buffer("std", std_t)
        self.threshold = float(threshold)
        self.quantile = float(quantile)

    @classmethod
    def fit(cls, z_samples: torch.Tensor, quantile: float = 0.95) -> EmpiricalPlausibilityScorer:
        """Fit per-dim stats and threshold from real encoded latents ``(N, D)``."""
        z = z_samples.detach().float()
        if z.ndim != 2:
            raise ValueError(f"Expected 2D latent samples (N, D), got {tuple(z.shape)}.")
        mean = z.mean(dim=0)
        std = z.std(dim=0, unbiased=False).clamp_min(1e-4)
        z_norm_sq = ((z - mean) / std).square().mean(dim=-1)
        threshold = float(torch.quantile(z_norm_sq, q=float(quantile)).item())
        return cls(mean=mean, std=std, threshold=threshold, quantile=quantile)

    def to_json(self, path: str, extra: dict[str, object] | None = None) -> None:
        import json
        from pathlib import Path

        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, object] = {
            "mean": [float(x) for x in self.mean.reshape(-1).cpu().tolist()],
            "std": [float(x) for x in self.std.reshape(-1).cpu().tolist()],
            "threshold": self.threshold,
            "quantile": self.quantile,
        }
        if extra:
            payload.update(extra)
        out.write_text(json.dumps(payload, indent=2) + "\n")

    @classmethod
    def from_json(cls, path: str) -> EmpiricalPlausibilityScorer:
        import json
        from pathlib import Path

        payload = json.loads(Path(path).read_text())
        return cls(
            mean=torch.tensor(payload["mean"], dtype=torch.float32),
            std=torch.tensor(payload["std"], dtype=torch.float32),
            threshold=float(payload["threshold"]),
            quantile=float(payload.get("quantile", 0.95)),
        )

    def score(
        self,
        z_hat_seq: torch.Tensor,
        z_goal: torch.Tensor | None = None,
        z_0: torch.Tensor | None = None,
    ) -> SatisfactionOutput:
        del z_goal, z_0
        z_hat_seq = _ensure_batched_seq(z_hat_seq)
        mean = self.mean.to(device=z_hat_seq.device, dtype=z_hat_seq.dtype)
        std = self.std.to(device=z_hat_seq.device, dtype=z_hat_seq.dtype)
        z_sq = ((z_hat_seq - mean) / std).square().mean(dim=-1)  # (B, H)
        excess = F.relu(z_sq - self.threshold)
        # Scale by latent dim so magnitude is meaningful alongside GoalEnergyScorer
        energy = (excess * z_hat_seq.shape[-1]).sum(dim=-1)
        total = -energy
        return SatisfactionOutput(
            score=total,
            per_step={"plausibility_energy": excess},
            components={"plausibility": total},
        )


class MCDropoutUncertaintyScorer(SelfSatisfactionScorer):
    """Ensemble disagreement energy ``U(z) = (1/M) sum_m ||z^(m) - z_bar||_2^2``."""

    def score_mc_samples(self, mc_trajs: torch.Tensor) -> SatisfactionOutput:
        """Score pre-sampled MC-Dropout trajectories of shape ``(M, B, H, D)``."""
        if mc_trajs.ndim != 4:
            raise ValueError(f"Expected mc_trajs (M, B, H, D), got {tuple(mc_trajs.shape)}.")
        z_bar = mc_trajs.mean(dim=0, keepdim=True)
        disagree = (mc_trajs - z_bar).square().sum(dim=-1).mean(dim=0)  # (B, H)
        energy = disagree.sum(dim=-1)
        total = -energy
        return SatisfactionOutput(
            score=total,
            per_step={"mc_disagreement": disagree},
            components={"plausibility": total},
        )

    def score(
        self,
        z_hat_seq: torch.Tensor,
        z_goal: torch.Tensor | None = None,
        z_0: torch.Tensor | None = None,
    ) -> SatisfactionOutput:
        del z_goal, z_0
        z_hat_seq = _ensure_batched_seq(z_hat_seq)
        zeros_b = z_hat_seq.new_zeros(z_hat_seq.shape[0])
        zeros_bh = z_hat_seq.new_zeros(z_hat_seq.shape[0], z_hat_seq.shape[1])
        return SatisfactionOutput(
            score=zeros_b,
            per_step={"mc_disagreement": zeros_bh},
            components={"plausibility": zeros_b},
        )


class CompositeSatisfactionScorer(SelfSatisfactionScorer):
    """Weighted combination of SelfSatisfactionScorer components."""

    def __init__(
        self,
        scorers: Mapping[str, SelfSatisfactionScorer],
        weights: Mapping[str, float],
    ) -> None:
        super().__init__()
        if not scorers:
            raise ValueError("CompositeSatisfactionScorer requires at least one scorer.")
        self.scorers = nn.ModuleDict(scorers)
        self.weights = {name: float(weights.get(name, 1.0)) for name in scorers}

    @classmethod
    def from_weights(
        cls,
        goal_weight: float = 1.0,
        smoothness_weight: float = 0.1,
        plausibility_weight: float = 0.05,
        gamma: float = 0.95,
        plausibility_threshold: float = 1.5,
        terminal_only: bool = False,
        plausibility_scorer: SelfSatisfactionScorer | None = None,
        smoothness_mode: str = "l2",
        smoothness_huber_delta: float = 1.0,
        smoothness_trim_k: int = 1,
    ) -> CompositeSatisfactionScorer:
        plaus = (
            plausibility_scorer
            if plausibility_scorer is not None
            else ManifoldPlausibilityScorer(norm_threshold=plausibility_threshold)
        )
        scorers: dict[str, SelfSatisfactionScorer] = {
            "goal": GoalEnergyScorer(gamma=gamma, terminal_only=terminal_only),
            "smoothness": TrajectorySmoothnessScorer(
                mode=smoothness_mode,
                huber_delta=smoothness_huber_delta,
                trim_k=smoothness_trim_k,
            ),
            "plausibility": plaus,
        }
        weights = {
            "goal": goal_weight,
            "smoothness": smoothness_weight,
            "plausibility": plausibility_weight,
        }
        return cls(scorers=scorers, weights=weights)

    def score(
        self,
        z_hat_seq: torch.Tensor,
        z_goal: torch.Tensor | None = None,
        z_0: torch.Tensor | None = None,
    ) -> SatisfactionOutput:
        z_hat_seq = _ensure_batched_seq(z_hat_seq)
        total = z_hat_seq.new_zeros(z_hat_seq.shape[0])
        per_step: dict[str, torch.Tensor] = {}
        components: dict[str, torch.Tensor] = {}

        for name, scorer in self.scorers.items():
            weight = self.weights[name]
            out = scorer.score(z_hat_seq=z_hat_seq, z_goal=z_goal, z_0=z_0)
            total = total + weight * out.score
            components[name] = out.score
            for step_key, step_val in out.per_step.items():
                per_step[f"{name}/{step_key}"] = step_val

        return SatisfactionOutput(
            score=total,
            per_step=per_step,
            components=components,
        )
