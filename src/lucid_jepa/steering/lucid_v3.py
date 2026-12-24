"""Lucid-TTA v3: Precision-Weighted Free-Energy TTA built directly on official OpTTA.

STRICT ARCHITECTURAL ISOLATION:
    This module intentionally imports ZERO segmentation probes, masks, or
    probe-Jacobian subspace utilities. Every adaptation and planning signal is
    derived strictly from prequential latent prediction error, predictor
    epistemic uncertainty (MC-Dropout with BatchNorm frozen), and current-episode
    transitions.

When ``use_surprise_gate=False``, ``use_multistep_replay=False``, and
``epistemic_weight=0.0``, this adapter delegates verbatim to
``OfficialOpTTAAdapter`` (``third_party/optta``).
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F

from lucid_jepa.steering.optta_official import OfficialOpTTAAdapter


class LucidTTAv3Adapter(OfficialOpTTAAdapter):
    """Precision-weighted augmentation of verbatim ``akshaymete/optta`` LeWM TTA.

    Adds three independently toggleable ML/control modules on top of upstream
    ``OpTTAAdapter`` (same ``layers[-1] + norm + pred_proj`` scope, Adam,
    gradient-norm-balanced optimism, and ``pool='all'``):

      1. **Prequential Surprise-Gated Plasticity & Optimism**
         (``use_surprise_gate``):
         Computes ``s_t = sigmoid(kappa * (e_t / e_ref - tau))`` from the
         prequential loss ``e_t = pre_new_loss`` on the newest segment before
         training on it. Scales learning rate and optimism gain by ``s_t``
         instead of a blind ``sqrt(k / K)`` time ramp.

      2. **Uncertainty-Aware Rehearsal Helper**
         (``compute_elite_mc_uncertainty``):
         Estimates epistemic disagreement ``U_MC`` across final CEM elites via
         predictor-only MC-Dropout (keeping ``BatchNorm1d`` in ``.eval()``) so
         the planner can combine pragmatic goal cost with surprise-gated
         epistemic exploration.

      3. **Multi-Step Autoregressive Consistency & Error-Prioritized Replay**
         (``use_multistep_replay``):
         Replaces uniform 1-step teacher-forced ``grounding_loss`` with a
         surprise-weighted multi-step rollout consistency loss over the current
         episode buffer (zero stale pre-shift reference replay).
    """

    def __init__(
        self,
        world_model: Any,
        *,
        # Verbatim upstream OpTTA arguments
        lr: float = 5e-5,
        steps: int = 1,
        buffer_size: int = 5,
        rho: float = 1.0,
        schedule: str = "increasing",
        schedule_steps: int = 30,
        pool: str = "all",
        elites: int = 30,
        ratio_eps: float = 1e-12,
        finetune_encoder: bool = False,
        encoder_lr: float | None = None,
        objective_base: float = 2.0,
        # Module 1: Prequential surprise-gated plasticity & optimism
        use_surprise_gate: bool = True,
        surprise_ref_loss: float | None = 0.031,
        surprise_tau: float = 1.25,
        surprise_kappa: float = 4.0,
        surprise_min_scale: float = 0.05,
        gate_lr: bool = True,
        gate_rho: bool = True,
        # Module 2: Uncertainty-aware rehearsal parameters
        epistemic_weight: float = 0.0,
        epistemic_mc_samples: int = 4,
        epistemic_min_surprise: float = 0.5,
        epistemic_sign: float = -1.0,
        # Module 3: Multi-step autoregressive consistency & prioritized replay
        use_multistep_replay: bool = True,
        replay_horizon: int = 3,
        replay_priority_gamma: float = 1.0,
        replay_priority_eps: float = 1e-4,
    ) -> None:
        super().__init__(
            world_model,
            lr=lr,
            steps=steps,
            buffer_size=buffer_size,
            rho=rho,
            schedule=schedule,
            schedule_steps=schedule_steps,
            pool=pool,
            elites=elites,
            ratio_eps=ratio_eps,
            finetune_encoder=finetune_encoder,
            encoder_lr=encoder_lr,
            objective_base=objective_base,
        )
        # Module 1 config & state
        self.use_surprise_gate = bool(use_surprise_gate)
        self._init_surprise_ref_loss = (
            float(surprise_ref_loss)
            if (surprise_ref_loss is not None and float(surprise_ref_loss) > 0.0)
            else None
        )
        self._surprise_ref_loss: float | None = self._init_surprise_ref_loss
        self.surprise_tau = float(surprise_tau)
        self.surprise_kappa = float(surprise_kappa)
        self.surprise_min_scale = float(surprise_min_scale)
        self.gate_lr = bool(gate_lr)
        self.gate_rho = bool(gate_rho)

        # Module 2 config
        self.epistemic_weight = float(epistemic_weight)
        self.epistemic_mc_samples = max(1, int(epistemic_mc_samples))
        self.epistemic_min_surprise = float(epistemic_min_surprise)
        self.epistemic_sign = float(epistemic_sign)

        # Module 3 config & synchronized segment-surprise list
        self.use_multistep_replay = bool(use_multistep_replay)
        self.replay_horizon = max(1, int(replay_horizon))
        self.replay_priority_gamma = float(replay_priority_gamma)
        self.replay_priority_eps = float(replay_priority_eps)
        self._seg_surprises: list[float] = []

        # Live episode state read by CEM planner for Module 2
        self.current_surprise: float = 0.0
        self.last_pre_new_loss: float = 0.0

    def reset(self) -> None:
        super().reset()
        self._seg_surprises.clear()
        self._surprise_ref_loss = self._init_surprise_ref_loss
        self.current_surprise = 0.0
        self.last_pre_new_loss = 0.0

    @torch.no_grad()
    def _measure_segment_loss(self, frames: torch.Tensor, actions: torch.Tensor) -> float:
        dev = self.adapter.device
        f_dev = frames.to(dev)
        a_dev = actions.to(dev)
        n = min(f_dev.shape[1] - 1, a_dev.shape[1])
        if n < 1:
            return 0.0
        self.adapter._set_mode(grounding=False)
        emb, act_emb = self.adapter._encode(f_dev[:, : n + 1], a_dev[:, :n])
        return float(self.adapter.grounding_loss(emb, act_emb).item())

    def add_segment(self, frames: torch.Tensor, actions: torch.Tensor) -> None:
        n = min(frames.shape[1] - 1, actions.shape[1])
        seg_loss = 0.0
        if n >= 1 and (self.use_surprise_gate or self.use_multistep_replay):
            seg_loss = self._measure_segment_loss(frames, actions)
        super().add_segment(frames, actions)
        if n >= 1:
            self._seg_surprises.append(max(0.0, float(seg_loss)))
            max_buf = int(self.adapter.buffer_size)
            if len(self._seg_surprises) > max_buf:
                del self._seg_surprises[: len(self._seg_surprises) - max_buf]

    def _compute_surprise_gate(self, pre_new_loss: float) -> float:
        e_t = max(0.0, float(pre_new_loss))
        self.last_pre_new_loss = e_t
        if self._surprise_ref_loss is None:
            self._surprise_ref_loss = max(e_t, 1e-6)
        else:
            ref = self._surprise_ref_loss
            # Update EMA slowly only when no fixed reference was provided
            if self._init_surprise_ref_loss is None:
                self._surprise_ref_loss = 0.95 * ref + 0.05 * max(e_t, 1e-6)
        ratio = e_t / max(self._surprise_ref_loss, 1e-8)
        logit = self.surprise_kappa * (ratio - self.surprise_tau)
        # Numerically safe sigmoid
        if logit >= 0.0:
            s_t = 1.0 / (1.0 + math.exp(-logit))
        else:
            exp_l = math.exp(logit)
            s_t = exp_l / (1.0 + exp_l)
        self.current_surprise = float(s_t)
        return float(s_t)

    def _step_surprises(self, num_steps_t: int) -> list[float]:
        """Map each transition index ``t in [0, T)`` to its segment's prequential loss."""
        per_step: list[float] = []
        for idx, (_, seg_acts) in enumerate(self.adapter.buffer):
            seg_len = int(seg_acts.shape[1])
            val = self._seg_surprises[idx] if idx < len(self._seg_surprises) else 1.0
            per_step.extend([val] * seg_len)
        if len(per_step) < num_steps_t:
            per_step.extend([1.0] * (num_steps_t - len(per_step)))
        return per_step[:num_steps_t]

    def _multistep_prioritized_grounding_loss(
        self, emb: torch.Tensor, actions: torch.Tensor
    ) -> torch.Tensor:
        """Surprise-prioritized autoregressive multi-step rollout MSE over current buffer."""
        total_t = min(emb.shape[1] - 1, actions.shape[1])
        if total_t < 1:
            return emb.new_tensor(0.0)

        hs = int(self.adapter.history_size)
        raw_surprises = self._step_surprises(total_t)
        weights_raw = [
            (max(0.0, s) + self.replay_priority_eps) ** self.replay_priority_gamma
            for s in raw_surprises
        ]
        w_sum = sum(weights_raw)
        if w_sum <= 0.0 or not math.isfinite(w_sum):
            weights = [1.0 / total_t] * total_t
        else:
            weights = [w / w_sum for w in weights_raw]

        weighted_loss = emb.new_tensor(0.0)
        for t in range(total_t):
            h = min(self.replay_horizon, total_t - t)
            prefix_start = max(0, t - max(0, hs - 1))
            z_hist = emb[:, prefix_start : t + 1]  # (1, L, D)
            a_prefix = actions[:, prefix_start:t]  # (1, L-1, A)

            preds: list[torch.Tensor] = []
            z_roll = z_hist
            a_roll = a_prefix
            for k in range(h):
                next_a = actions[:, t + k : t + k + 1]
                a_roll = next_a if a_roll.shape[1] == 0 else torch.cat([a_roll, next_a], dim=1)
                z_ctx = z_roll[:, -hs:]
                a_ctx = self.proxy.action_encoder(a_roll[:, -hs:])
                z_pred = self.proxy.predict(z_ctx, a_ctx)[:, -1:]  # (1, 1, D)
                preds.append(z_pred)
                z_roll = torch.cat([z_roll, z_pred], dim=1)

            pred_seq = torch.cat(preds, dim=1)  # (1, h, D)
            tgt_seq = emb[:, t + 1 : t + 1 + h].detach()
            loss_t = F.mse_loss(pred_seq, tgt_seq)
            weighted_loss = weighted_loss + weights[t] * loss_t

        return weighted_loss

    @torch.no_grad()
    def compute_elite_mc_uncertainty(
        self,
        obs_t: torch.Tensor,
        elite_actions: torch.Tensor,
        num_samples: int | None = None,
    ) -> torch.Tensor:
        """Return per-elite MC-Dropout trajectory disagreement of shape ``(K,)``.

        Encodes ``obs_t`` once and rolls out ``elite_actions`` via
        ``world_model.rollout_with_mc_dropout`` with ``BatchNorm1d`` frozen in
        ``.eval()``.
        """
        m_samples = (
            self.epistemic_mc_samples if num_samples is None else max(1, int(num_samples))
        )
        if elite_actions.ndim != 3:
            raise ValueError(
                f"Expected elite_actions shape (K, H, A), got {tuple(elite_actions.shape)}."
            )
        obs_in = obs_t.unsqueeze(0) if obs_t.ndim == 3 else obs_t
        z_0 = self.world_model.encode(obs_in)  # (1, D)
        z_batch = z_0.expand(elite_actions.shape[0], -1)
        mc_trajs = self.world_model.rollout_with_mc_dropout(
            z_batch,
            elite_actions,
            num_samples=m_samples,
        )  # (M, K, H, D)
        z_bar = mc_trajs.mean(dim=0, keepdim=True)
        return (mc_trajs - z_bar).square().sum(dim=-1).mean(dim=(0, 2)).detach()

    def _optimism_gradient_with_rho(
        self, loss_pred: torch.Tensor, loss_opt: torch.Tensor, rho_eff: float
    ) -> tuple[list[torch.Tensor | None], torch.Tensor, float, float, float]:
        pred_params = self.adapter.pred_params
        enc_params = self.adapter.enc_params
        n_p = len(pred_params)
        g_all = torch.autograd.grad(loss_pred, pred_params + enc_params, allow_unused=True)
        g_pred, g_enc = g_all[:n_p], g_all[n_p:]
        g_opt = torch.autograd.grad(loss_opt, pred_params, allow_unused=True)
        n_pred = self.adapter._global_norm(g_pred)
        n_opt = self.adapter._global_norm(g_opt)
        alpha = (float(rho_eff) * n_pred / (n_opt + self.adapter.eps)).detach()
        grads: list[torch.Tensor | None] = []
        for gp, go in zip(g_pred, g_opt, strict=True):
            if go is None:
                grads.append(gp)
            elif gp is None:
                grads.append(alpha * go)
            else:
                grads.append(gp + alpha * go)
        grads.extend(g_enc)
        return grads, alpha, float(n_pred), float(n_opt), float(rho_eff)

    def _make_optimizer_with_lr(self, lr_eff: float) -> torch.optim.Adam:
        groups = [{"params": self.adapter.pred_params, "lr": float(lr_eff)}]
        if self.adapter.finetune_encoder:
            scale = float(lr_eff) / max(float(self.adapter.lr), 1e-12)
            groups.append(
                {
                    "params": self.adapter.enc_params,
                    "lr": float(self.adapter.encoder_lr) * scale,
                }
            )
        return torch.optim.Adam(groups)

    def step(
        self, plan_ctx: Any | None, *, episode: int, replan: int
    ) -> list[dict[str, Any]]:
        """Run one adaptation step; delegates verbatim to official OpTTA if v3 flags are off."""
        if not (self.use_surprise_gate or self.use_multistep_replay):
            return super().step(plan_ctx, episode=episode, replan=replan)

        if not self.adapter.buffer:
            return []

        frames, actions = self.adapter.merged()
        with torch.inference_mode(False):
            pre_new = float(self.adapter.prequential_loss())

        if self.use_surprise_gate:
            s_t = self._compute_surprise_gate(pre_new)
            lr_scale = (
                self.surprise_min_scale + (1.0 - self.surprise_min_scale) * s_t
                if self.gate_lr
                else 1.0
            )
            lr_eff = float(self.adapter.lr) * lr_scale
            if self.adapter.optimism_on:
                rho_eff = (
                    float(self.adapter.rho) * s_t
                    if self.gate_rho
                    else float(self.adapter.rho_eff())
                )
            else:
                rho_eff = 0.0
        else:
            s_t = 1.0
            self.last_pre_new_loss = max(0.0, pre_new)
            self.current_surprise = 1.0
            lr_eff = float(self.adapter.lr)
            rho_eff = float(self.adapter.rho_eff())

        if self.adapter.steps <= 0:
            with torch.no_grad(), torch.inference_mode(False):
                self.adapter._set_mode(grounding=False)
                emb_eval, act_eval = self.adapter._encode(frames, actions)
                pre = float(
                    self._multistep_prioritized_grounding_loss(emb_eval, actions)
                    if self.use_multistep_replay
                    else self.adapter.grounding_loss(emb_eval, act_eval)
                )
            self.adapter.n_updates += 1
            return [
                {
                    "episode": episode,
                    "replan": replan,
                    "k": self.adapter.n_updates - 1,
                    "adapt_step": 0,
                    "n_frames": int(frames.shape[1]),
                    "pre_new_loss": pre_new,
                    "pre_loss_pred": pre,
                    "loss_pred": pre,
                    "loss_opt": None,
                    "alpha": None,
                    "n_pred": None,
                    "n_opt": None,
                    "rho_eff": 0.0,
                    "lr_eff": 0.0,
                    "surprise": s_t,
                    "loss_total": pre,
                    "post_loss_pred": pre,
                    "enc_delta": None,
                }
            ]

        use_opt = self.adapter.optimism_on and plan_ctx is not None
        records: list[dict[str, Any]] = []
        params = self.adapter.pred_params + self.adapter.enc_params

        with torch.inference_mode(False), torch.enable_grad():
            for p in params:
                p.requires_grad_(True)
            optimizer = self._make_optimizer_with_lr(lr_eff)

            with torch.no_grad():
                self.adapter._set_mode(grounding=False)
                emb_eval, act_eval = self.adapter._encode(frames, actions)
                pre = float(
                    self._multistep_prioritized_grounding_loss(emb_eval, actions)
                    if self.use_multistep_replay
                    else self.adapter.grounding_loss(emb_eval, act_eval)
                )
            emb_fixed, act_fixed = emb_eval.detach(), act_eval.detach()

            for s in range(self.adapter.steps):
                optimizer.zero_grad(set_to_none=True)
                self.adapter._set_mode(grounding=True)
                if self.adapter.finetune_encoder:
                    emb_g, act_g = self.adapter._encode(frames, actions)
                    loss_pred = (
                        self._multistep_prioritized_grounding_loss(emb_g, actions)
                        if self.use_multistep_replay
                        else self.adapter.grounding_loss(emb_g, act_g)
                    )
                else:
                    loss_pred = (
                        self._multistep_prioritized_grounding_loss(emb_fixed, actions)
                        if self.use_multistep_replay
                        else self.adapter.grounding_loss(emb_fixed, act_fixed)
                    )
                self.adapter._set_mode(grounding=False)

                rec: dict[str, Any] = {
                    "episode": episode,
                    "replan": replan,
                    "k": self.adapter.n_updates,
                    "adapt_step": s + 1,
                    "n_frames": int(frames.shape[1]),
                    "pre_new_loss": pre_new,
                    "pre_loss_pred": pre,
                    "loss_pred": float(loss_pred.detach()),
                    "loss_opt": None,
                    "alpha": None,
                    "n_pred": None,
                    "n_opt": None,
                    "rho_eff": rho_eff,
                    "lr_eff": lr_eff,
                    "surprise": s_t,
                }
                if use_opt:
                    loss_opt = self.cost_model.score_population(
                        plan_ctx, self.adapter.pool, self.adapter.elites
                    )
                    if self.adapter.finetune_encoder and not self.adapter._scope_checked:
                        self.adapter._check_optimism_scope(loss_opt)
                    grads, alpha, n_pred, n_opt, rho_val = self._optimism_gradient_with_rho(
                        loss_pred, loss_opt, rho_eff=rho_eff
                    )
                    for p, g in zip(params, grads, strict=True):
                        p.grad = g
                    loss_total = loss_pred.detach() + alpha * loss_opt.detach()
                    rec.update(
                        loss_opt=float(loss_opt.detach()),
                        alpha=float(alpha),
                        n_pred=n_pred,
                        n_opt=n_opt,
                        rho_eff=rho_val,
                    )
                else:
                    loss_pred.backward()
                    loss_total = loss_pred.detach()

                optimizer.step()
                rec["loss_total"] = float(loss_total)
                rec["enc_delta"] = self.adapter._enc_delta()
                records.append(rec)

            with torch.no_grad():
                self.adapter._set_mode(grounding=False)
                emb_eval, act_eval = self.adapter._encode(frames, actions)
                post = float(
                    self._multistep_prioritized_grounding_loss(emb_eval, actions)
                    if self.use_multistep_replay
                    else self.adapter.grounding_loss(emb_eval, act_eval)
                )
            for p in params:
                p.requires_grad_(False)

        self.proxy.eval()
        for rec in records:
            rec["post_loss_pred"] = post
        self.adapter.n_updates += 1
        return records
