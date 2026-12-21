"""Selective LoRA-style fast-weight adapter for official LeWM conditioning layers."""

from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from lucid_jepa.steering.base import LatentSteerer

if TYPE_CHECKING:
    from lucid_jepa.models.jepa import JEPAWorldModel
    from lucid_jepa.motivation.self_satisfaction import SelfSatisfactionScorer


class _LoRAPair(nn.Module):
    """Low-rank delta weight factorization DeltaW = (alpha / rank) * (B @ A)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int,
        alpha: float,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.rank = rank
        self.scaling = alpha / rank
        self.lora_A = nn.Parameter(torch.empty(rank, in_features, device=device, dtype=dtype))
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank, device=device, dtype=dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def delta_weight(self) -> torch.Tensor:
        return self.scaling * (self.lora_B @ self.lora_A)


class SelectiveWeightAdapter(LatentSteerer):
    """Adapts only LeWM ``action_encoder`` and ``adaLN_modulation`` linear layers.

    Base physics weights and BatchNorm running stats remain frozen; original
    weights, ``requires_grad`` flags, and ``.training`` modes are snapshotted on
    ``apply()`` and restored bit-for-bit on ``reset()``.
    """

    def __init__(
        self,
        target_modules: tuple[str, ...] = ("action_encoder", "adaLN_modulation"),
        rank: int = 4,
        alpha: float = 1.0,
        lr: float = 1e-2,
        weight_decay: float = 1e-2,
    ) -> None:
        super().__init__()
        if rank < 1:
            raise ValueError(f"rank must be >= 1, got {rank}.")
        self.target_modules = tuple(target_modules)
        self.rank = rank
        self.alpha = alpha
        self.lr = lr
        self.weight_decay = weight_decay

        self._model: JEPAWorldModel | None = None
        self._target_layers: dict[str, nn.Linear] = {}
        self._base_weights: dict[str, torch.Tensor] = {}
        self._orig_requires_grad: dict[str, bool] = {}
        self._orig_training_modes: dict[str, bool] = {}
        self._adapters: nn.ModuleDict = nn.ModuleDict()

    @property
    def target_layer_names(self) -> list[str]:
        return list(self._target_layers.keys())

    def apply(self, model: JEPAWorldModel) -> None:
        """Snapshot base weights/modes, freeze model in eval mode, and allocate LoRA adapters."""
        if self._is_applied:
            self.reset()

        target_layers: dict[str, nn.Linear] = {}
        for name, module in model.lewm.named_modules():
            if isinstance(module, nn.Linear) and any(tok in name for tok in self.target_modules):
                target_layers[name] = module

        if not target_layers:
            raise ValueError(
                f"No nn.Linear layers matched target_modules={self.target_modules} "
                "inside model.lewm."
            )

        self._model = model
        self._target_layers = target_layers
        self._base_weights = {
            name: module.weight.detach().clone() for name, module in target_layers.items()
        }
        self._orig_requires_grad = {
            name: param.requires_grad for name, param in model.named_parameters()
        }
        self._orig_training_modes = {name: mod.training for name, mod in model.named_modules()}

        for param in model.parameters():
            param.requires_grad_(False)
        # Keep BatchNorm1d running stats and predictor dropout frozen during episodic steering
        model.eval()

        adapters = nn.ModuleDict()
        for name, module in target_layers.items():
            safe_key = name.replace(".", "__")
            adapters[safe_key] = _LoRAPair(
                in_features=module.in_features,
                out_features=module.out_features,
                rank=self.rank,
                alpha=self.alpha,
                device=module.weight.device,
                dtype=module.weight.dtype,
            )
        self._adapters = adapters
        self._is_applied = True

    def _adapter_for(self, name: str) -> _LoRAPair:
        return self._adapters[name.replace(".", "__")]  # type: ignore[return-value]

    def delta_weight(self, name: str) -> torch.Tensor:
        """Return the current low-rank delta weight matrix for ``name``."""
        return self._adapter_for(name).delta_weight()

    def sync_weights(self) -> None:
        """Write base + delta weights into targeted layers for zero-overhead inference."""
        if not self._is_applied:
            raise RuntimeError("SelectiveWeightAdapter must be applied before sync_weights().")
        with torch.no_grad():
            for name, module in self._target_layers.items():
                delta = self.delta_weight(name).detach()
                module.weight.data.copy_(self._base_weights[name] + delta)

    def snapshot_target_weights(self) -> dict[str, torch.Tensor]:
        """Clone current targeted weights for strictly out-of-sample auditing."""
        if not self._is_applied:
            raise RuntimeError(
                "SelectiveWeightAdapter must be applied before snapshot_target_weights()."
            )
        return {
            name: module.weight.detach().clone() for name, module in self._target_layers.items()
        }

    def load_target_weights(self, snapshot: dict[str, torch.Tensor]) -> None:
        """Copy a saved target-weight snapshot into targeted layers without resetting base."""
        if not self._is_applied:
            raise RuntimeError(
                "SelectiveWeightAdapter must be applied before load_target_weights()."
            )
        with torch.no_grad():
            for name, module in self._target_layers.items():
                module.weight.data.copy_(snapshot[name])

    def delta_l2_norm(self) -> float:
        """Return Frobenius norm of current weight delta ||W_cur - W_base||_2."""
        if not self._is_applied:
            return 0.0
        sq_sum = 0.0
        with torch.no_grad():
            for name, module in self._target_layers.items():
                diff = module.weight.detach() - self._base_weights[name]
                sq_sum += float(diff.square().sum().item())
        return sq_sum**0.5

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
        """Run Regime B anchored fast-weight updates on adapter parameters only.

        Minimizes:
            L_pred(z_obs, actions -> z_next_obs)
            - satisfaction_weight * E[S(rollout(z_obs[-1], candidate_actions), z_goal)]
            + weight_decay * ||Delta phi||_2^2
        """
        if not self._is_applied or self._model is None:
            raise RuntimeError("SelectiveWeightAdapter must be applied before episodic_update().")

        adapter_params = list(self._adapters.parameters())
        optimizer = torch.optim.Adam(adapter_params, lr=self.lr)

        handles: list[torch.utils.hooks.RemovableHandle] = []
        for name, module in self._target_layers.items():
            base_w = self._base_weights[name]
            adapter = self._adapter_for(name)

            def _make_hook(
                frozen_base: torch.Tensor,
                lora: _LoRAPair,
            ):
                def _hook(
                    mod: nn.Module,
                    inputs: tuple[torch.Tensor, ...],
                    output: torch.Tensor,
                ) -> torch.Tensor:
                    del output
                    assert isinstance(mod, nn.Linear)
                    eff_w = frozen_base + lora.delta_weight()
                    return F.linear(inputs[0], eff_w, mod.bias)

                return _hook

            handles.append(module.register_forward_hook(_make_hook(base_w, adapter)))

        last_pred = 0.0
        last_sat = 0.0
        last_reg = 0.0
        try:
            for _ in range(num_steps):
                optimizer.zero_grad()

                z_seq = z_obs.unsqueeze(0) if z_obs.ndim == 2 else z_obs
                a_seq = actions.unsqueeze(0) if actions.ndim == 2 else actions
                z_tgt = z_next_obs.unsqueeze(0) if z_next_obs.ndim == 2 else z_next_obs

                z_pred = self._model.predict_next(z_seq, a_seq)
                pred_loss = F.mse_loss(z_pred, z_tgt.detach())

                if scorer is not None and candidate_actions is not None and satisfaction_weight > 0:
                    z_init = z_seq[:, -1].detach()
                    if z_init.shape[0] == 1 and candidate_actions.shape[0] > 1:
                        z_init = z_init.expand(candidate_actions.shape[0], -1)
                    z_hat = self._model.rollout(z_init, candidate_actions)
                    sat_out = scorer.score(z_hat, z_goal=z_goal, z_0=z_init)
                    sat_mean = sat_out.score.mean()
                else:
                    sat_mean = pred_loss.new_tensor(0.0)

                reg_loss = sum(
                    self._adapter_for(name).delta_weight().square().sum()
                    for name in self._target_layers
                )
                total_loss = (
                    pred_loss - satisfaction_weight * sat_mean + self.weight_decay * reg_loss
                )
                total_loss.backward()
                optimizer.step()

                last_pred = float(pred_loss.detach().item())
                last_sat = float(sat_mean.detach().item())
                last_reg = float(reg_loss.detach().item())
        finally:
            for handle in handles:
                handle.remove()

        self.sync_weights()
        return {
            "steer/pred_loss": last_pred,
            "steer/satisfaction": last_sat,
            "steer/delta_norm_sq": last_reg,
        }

    def preference_update(
        self,
        z_anchor_obs: torch.Tensor,
        anchor_actions: torch.Tensor,
        z_anchor_next: torch.Tensor,
        z_0_pairs: torch.Tensor,
        pos_actions: torch.Tensor,
        neg_actions: torch.Tensor,
        z_goal_pairs: torch.Tensor,
        scorer: SelfSatisfactionScorer,
        beta: float = 0.2,
        margin_scale: float = 0.02,
        num_steps: int = 10,
        multi_step_anchor: bool = False,
        batch_size: int | None = None,
        epochs: int | None = None,
        val_data: dict[str, torch.Tensor] | None = None,
        anchor_mse_tolerance: float = 1.5,
        use_adamw: bool = False,
    ) -> dict[str, float]:
        """Run Regime A offline preference-aligned steering (v1 & v2 multi-step anchor).

        When ``multi_step_anchor=True``, anchors the full imagined rollout
        ``rollout(z_anchor_obs[:, 0], anchor_actions)`` against ``z_anchor_next``
        (closing the Phase 1 single-step overfitting shortcut). Supports mini-batch
        epochs and early stopping on ``val_data`` gated by ``val/pred_rollout_mse``.
        """
        if not self._is_applied or self._model is None:
            raise RuntimeError("SelectiveWeightAdapter must be applied before preference_update().")

        adapter_params = list(self._adapters.parameters())
        opt_cls = torch.optim.AdamW if use_adamw else torch.optim.Adam
        optimizer = opt_cls(adapter_params, lr=self.lr)

        handles: list[torch.utils.hooks.RemovableHandle] = []
        for name, module in self._target_layers.items():
            base_w = self._base_weights[name]
            adapter = self._adapter_for(name)

            def _make_hook(frozen_base: torch.Tensor, lora: _LoRAPair):
                def _hook(
                    mod: nn.Module,
                    inputs: tuple[torch.Tensor, ...],
                    output: torch.Tensor,
                ) -> torch.Tensor:
                    del output
                    assert isinstance(mod, nn.Linear)
                    eff_w = frozen_base + lora.delta_weight()
                    return F.linear(inputs[0], eff_w, mod.bias)

                return _hook

            handles.append(module.register_forward_hook(_make_hook(base_w, adapter)))

        def _compute_anchor_and_pref(
            za_obs: torch.Tensor,
            a_act: torch.Tensor,
            za_nxt: torch.Tensor,
            z0p: torch.Tensor,
            pa: torch.Tensor,
            na: torch.Tensor,
            zgp: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            assert self._model is not None
            if multi_step_anchor:
                z_hat_anc = self._model.rollout(za_obs[:, 0], a_act)
                pred_loss = F.mse_loss(z_hat_anc, za_nxt.detach())
            else:
                z_pred = self._model.predict_next(za_obs, a_act)
                pred_loss = F.mse_loss(z_pred, za_nxt.detach())
            z_hat_pos = self._model.rollout(z0p, pa)
            z_hat_neg = self._model.rollout(z0p, na)
            sat_pos = scorer.score(z_hat_pos, z_goal=zgp, z_0=z0p).score
            sat_neg = scorer.score(z_hat_neg, z_goal=zgp, z_0=z0p).score
            margin = sat_pos - sat_neg
            bpr_loss = -F.logsigmoid(margin_scale * margin).mean()
            acc = (margin > 0.0).float().mean()
            return pred_loss, bpr_loss, acc, margin.mean()

        last_pred = 0.0
        last_bpr = 0.0
        last_acc = 0.0
        last_margin = 0.0
        base_val_mse = float("nan")
        best_val_mse = float("nan")
        best_val_acc = float("nan")
        best_adapter_state: dict[str, torch.Tensor] | None = None
        best_score = -float("inf")

        try:
            if val_data is not None:
                with torch.no_grad():
                    vp, _, va, _ = _compute_anchor_and_pref(
                        val_data["z_anchor_obs"],
                        val_data["anchor_actions"],
                        val_data["z_anchor_next"],
                        val_data["z_0_pairs"],
                        val_data["pos_actions"],
                        val_data["neg_actions"],
                        val_data["z_goal_pairs"],
                    )
                    base_val_mse = float(vp.item())
                    best_val_mse = base_val_mse
                    best_val_acc = float(va.item())
                    best_adapter_state = {
                        k: v.detach().clone() for k, v in self._adapters.state_dict().items()
                    }
                    best_score = float(va.item())

            n_pairs = z_0_pairs.shape[0]
            n_anc = z_anchor_obs.shape[0]
            use_minibatch = batch_size is not None and epochs is not None
            n_outer = int(epochs) if use_minibatch else int(num_steps)

            for _ in range(n_outer):
                if use_minibatch:
                    assert batch_size is not None
                    perm_p = torch.randperm(n_pairs, device=z_0_pairs.device)
                    perm_a = torch.randperm(n_anc, device=z_anchor_obs.device)
                    bs = max(1, int(batch_size))
                    starts = list(range(0, n_pairs, bs))
                else:
                    perm_p = torch.arange(n_pairs, device=z_0_pairs.device)
                    perm_a = torch.arange(n_anc, device=z_anchor_obs.device)
                    bs = n_pairs
                    starts = [0]

                for st in starts:
                    idx_p = perm_p[st : st + bs]
                    if n_anc == n_pairs:
                        idx_a = idx_p
                    elif use_minibatch:
                        idx_a = perm_a[st % n_anc : (st % n_anc) + min(bs, n_anc)]
                    else:
                        idx_a = perm_a

                    optimizer.zero_grad()
                    pred_loss, bpr_loss, acc, margin_mean = _compute_anchor_and_pref(
                        z_anchor_obs[idx_a],
                        anchor_actions[idx_a],
                        z_anchor_next[idx_a],
                        z_0_pairs[idx_p],
                        pos_actions[idx_p],
                        neg_actions[idx_p],
                        z_goal_pairs[idx_p],
                    )
                    reg_loss = sum(
                        self._adapter_for(name).delta_weight().square().sum()
                        for name in self._target_layers
                    )
                    total_loss = pred_loss + beta * bpr_loss + self.weight_decay * reg_loss
                    total_loss.backward()
                    optimizer.step()

                    last_pred = float(pred_loss.detach().item())
                    last_bpr = float(bpr_loss.detach().item())
                    last_acc = float(acc.detach().item())
                    last_margin = float(margin_mean.detach().item())

                if val_data is not None:
                    with torch.no_grad():
                        vp, _, va, _ = _compute_anchor_and_pref(
                            val_data["z_anchor_obs"],
                            val_data["anchor_actions"],
                            val_data["z_anchor_next"],
                            val_data["z_0_pairs"],
                            val_data["pos_actions"],
                            val_data["neg_actions"],
                            val_data["z_goal_pairs"],
                        )
                        v_mse = float(vp.item())
                        v_acc = float(va.item())
                    # Early-stop checkpoint gating: never accept degraded anchor MSE
                    if v_mse <= base_val_mse * anchor_mse_tolerance:
                        if v_acc > best_score or (v_acc == best_score and v_mse < best_val_mse):
                            best_score = v_acc
                            best_val_mse = v_mse
                            best_val_acc = v_acc
                            best_adapter_state = {
                                k: v.detach().clone()
                                for k, v in self._adapters.state_dict().items()
                            }

            if best_adapter_state is not None:
                self._adapters.load_state_dict(best_adapter_state, strict=True)
        finally:
            for handle in handles:
                handle.remove()

        self.sync_weights()
        out = {
            "pref/pred_loss": last_pred,
            "pref/bpr_loss": last_bpr,
            "pref/acc": last_acc,
            "pref/margin": last_margin,
            "pref/delta_norm": self.delta_l2_norm(),
        }
        if val_data is not None:
            out["val/base_pred_rollout_mse"] = base_val_mse
            out["val/pred_rollout_mse"] = best_val_mse
            out["val/bpr_acc"] = best_val_acc
        return out

    def save_adapter(
        self,
        path: str | Path,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Save LoRA adapter weights and config (keeping base model separate)."""
        if not self._is_applied:
            raise RuntimeError("SelectiveWeightAdapter must be applied before save_adapter().")
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "adapters": self._adapters.state_dict(),
            "target_modules": list(self.target_modules),
            "rank": self.rank,
            "alpha": self.alpha,
            "metadata": metadata or {},
        }
        torch.save(payload, out_path)

    def load_adapter(self, path: str | Path) -> dict[str, Any]:
        """Load saved LoRA adapter weights and sync into targeted layers."""
        if not self._is_applied:
            raise RuntimeError("SelectiveWeightAdapter must be applied before load_adapter().")
        payload = torch.load(Path(path), map_location="cpu", weights_only=False)
        if int(payload["rank"]) != self.rank:
            raise ValueError(
                f"Adapter rank mismatch: saved={payload['rank']}, current={self.rank}."
            )
        if tuple(payload["target_modules"]) != self.target_modules:
            raise ValueError(
                f"Adapter target_modules mismatch: saved={payload['target_modules']}, "
                f"current={list(self.target_modules)}."
            )
        self.alpha = float(payload["alpha"])
        for mod in self._adapters.values():
            if isinstance(mod, _LoRAPair):
                mod.scaling = self.alpha / self.rank
        self._adapters.load_state_dict(payload["adapters"], strict=True)
        self.sync_weights()
        return dict(payload.get("metadata", {}))

    def reset(self) -> None:
        """Restore exact original base weights, requires_grad flags, and training modes."""
        if not self._is_applied or self._model is None:
            return

        with torch.no_grad():
            for name, module in self._target_layers.items():
                module.weight.data.copy_(self._base_weights[name])

        for name, param in self._model.named_parameters():
            if name in self._orig_requires_grad:
                param.requires_grad_(self._orig_requires_grad[name])

        for name, mod in self._model.named_modules():
            if name in self._orig_training_modes:
                mod.training = self._orig_training_modes[name]

        self._model = None
        self._target_layers.clear()
        self._base_weights.clear()
        self._orig_requires_grad.clear()
        self._orig_training_modes.clear()
        self._adapters = nn.ModuleDict()
        self._is_applied = False
