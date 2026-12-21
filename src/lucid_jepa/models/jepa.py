"""Unified JEPAWorldModel wrapper around official LeWorldModel (lucas-maes/le-wm)."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from lucid_jepa.models.lewm import SIGReg, UpstreamJEPA, load_lewm_from_hf_dir


class JEPAWorldModel(nn.Module):
    """Adapts official ``lucas-maes/le-wm`` ``JEPA`` to the lucid-jepa planning/audit API."""

    def __init__(
        self,
        lewm: UpstreamJEPA,
        latent_dim: int,
        history_size: int = 3,
        sigreg: SIGReg | None = None,
        sigreg_weight: float = 0.09,
        stop_grad: bool = False,
    ) -> None:
        super().__init__()
        self.lewm = lewm
        self.latent_dim = latent_dim
        self.history_size = history_size
        self.sigreg = sigreg
        self.sigreg_weight = sigreg_weight
        # Published LeWM uses end-to-end training with stop_grad=False (no EMA / no sg).
        self.stop_grad = stop_grad

    @property
    def encoder(self) -> nn.Module:
        return self.lewm.encoder

    @property
    def predictor(self) -> nn.Module:
        return self.lewm.predictor

    @property
    def action_encoder(self) -> nn.Module:
        return self.lewm.action_encoder

    @property
    def projector(self) -> nn.Module:
        return self.lewm.projector

    @property
    def pred_proj(self) -> nn.Module:
        return self.lewm.pred_proj

    @classmethod
    def from_hf_checkpoint(
        cls,
        model_dir: str | Path,
        sigreg_weight: float = 0.09,
        stop_grad: bool = False,
        map_location: str | torch.device = "cpu",
    ) -> JEPAWorldModel:
        """Load an official Hugging Face LeWM checkpoint directory (e.g., lewm-pusht)."""
        lewm, cfg = load_lewm_from_hf_dir(model_dir=model_dir, map_location=map_location)
        latent_dim = int(cfg["pred_proj"]["output_dim"])
        history_size = int(cfg["predictor"]["num_frames"])
        return cls(
            lewm=lewm,
            latent_dim=latent_dim,
            history_size=history_size,
            sigreg=SIGReg(),
            sigreg_weight=sigreg_weight,
            stop_grad=stop_grad,
        )

    def steerable_module_names(
        self,
        target_modules: tuple[str, ...] = ("action_encoder", "adaLN_modulation"),
    ) -> list[str]:
        """Return ``nn.Linear`` names inside ``self.lewm`` matching ``target_modules``."""
        names: list[str] = []
        for name, module in self.lewm.named_modules():
            if isinstance(module, nn.Linear) and any(tok in name for tok in target_modules):
                names.append(name)
        return names

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        """Encode single images (B, C, H, W) or sequences (B, T, C, H, W) via official LeWM."""
        if obs.ndim == 4:
            out = self.lewm.encode({"pixels": obs.unsqueeze(1)})
            return out["emb"].squeeze(1)
        if obs.ndim == 5:
            out = self.lewm.encode({"pixels": obs})
            return out["emb"]
        raise ValueError(f"Expected 4D or 5D observation tensor, got shape {tuple(obs.shape)}.")

    def predict_next(self, z_seq: torch.Tensor, action_seq: torch.Tensor) -> torch.Tensor:
        """Predict next latent embeddings causally using official ``action_encoder`` + ``predict``.

        Args:
            z_seq: Latent state sequence of shape (B, T, D).
            action_seq: Raw action sequence of shape (B, T, A).
        """
        if z_seq.ndim != 3 or action_seq.ndim != 3:
            raise ValueError(
                f"Expected 3D tensors (B, T, D/A), got z_seq={tuple(z_seq.shape)}, "
                f"action_seq={tuple(action_seq.shape)}."
            )
        if z_seq.shape[1] != action_seq.shape[1]:
            raise ValueError(
                f"Sequence length mismatch: z_seq={z_seq.shape[1]}, "
                f"action_seq={action_seq.shape[1]}."
            )
        act_emb = self.lewm.action_encoder(action_seq)
        return self.lewm.predict(z_seq, act_emb)

    def rollout(
        self,
        z_0: torch.Tensor,
        actions: torch.Tensor,
        include_init: bool = False,
        z_history: torch.Tensor | None = None,
        action_history: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Autoregressively roll out imagined latent trajectories with ``history_size`` window.

        Args:
            z_0: Initial latent state of shape (B, D).
            actions: Candidate action sequence of shape (B, H, A).
            include_init: If True, prepend z_0 to return (B, H + 1, D).
            z_history: Optional past latent states (B, L, D) or (L, D) strictly prior to ``z_0``.
            action_history: Optional past actions (B, L, A) or (L, A) paired with ``z_history``.
        """
        if z_0.ndim != 2:
            raise ValueError(f"Expected z_0 of shape (B, D), got {tuple(z_0.shape)}.")
        if actions.ndim != 3:
            raise ValueError(f"Expected actions of shape (B, H, A), got {tuple(actions.shape)}.")
        if z_0.shape[0] != actions.shape[0]:
            raise ValueError(
                f"Batch size mismatch: z_0={z_0.shape[0]}, actions={actions.shape[0]}."
            )

        batch_size, horizon, _ = actions.shape
        hist_len = self.history_size

        if z_history is not None and action_history is not None and z_history.numel() > 0:
            zh = (
                z_history.unsqueeze(0).expand(batch_size, -1, -1)
                if z_history.ndim == 2
                else z_history
            )
            ah = (
                action_history.unsqueeze(0).expand(batch_size, -1, -1)
                if action_history.ndim == 2
                else action_history
            )
            if zh.shape[1] != ah.shape[1]:
                raise ValueError(
                    f"History length mismatch: z_history={zh.shape[1]}, "
                    f"action_history={ah.shape[1]}."
                )
            max_prefix = max(0, hist_len - 1)
            if max_prefix == 0:
                z_hist = z_0.unsqueeze(1)
                a_hist_prefix: torch.Tensor | None = None
            else:
                z_prefix = zh[:, -max_prefix:].to(device=z_0.device, dtype=z_0.dtype)
                a_hist_prefix = ah[:, -max_prefix:].to(device=actions.device, dtype=actions.dtype)
                z_hist = torch.cat([z_prefix, z_0.unsqueeze(1)], dim=1)
        else:
            z_hist = z_0.unsqueeze(1)
            a_hist_prefix = None

        a_full = (
            torch.cat([a_hist_prefix, actions], dim=1) if a_hist_prefix is not None else actions
        )
        prefix_len = z_hist.shape[1] - 1
        preds: list[torch.Tensor] = []

        for step in range(horizon):
            end = prefix_len + step + 1
            start = max(0, end - hist_len)
            z_ctx = z_hist[:, start:end]
            a_ctx = a_full[:, start:end]
            z_next = self.predict_next(z_ctx, a_ctx)[:, -1]
            preds.append(z_next)
            z_hist = torch.cat([z_hist, z_next.unsqueeze(1)], dim=1)

        z_hat_seq = torch.stack(preds, dim=1)
        if include_init:
            return torch.cat([z_0.unsqueeze(1), z_hat_seq], dim=1)
        return z_hat_seq

    def rollout_with_mc_dropout(
        self,
        z_0: torch.Tensor,
        actions: torch.Tensor,
        num_samples: int = 4,
        z_history: torch.Tensor | None = None,
        action_history: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Roll out ``num_samples`` stochastic trajectories via predictor Dropout only.

        Toggles ``.train()`` strictly on ``nn.Dropout`` submodules inside
        ``self.lewm.predictor`` while keeping all ``BatchNorm1d``, ``encoder``,
        ``projector``, and ``pred_proj`` layers strictly in ``.eval()``.
        """
        if num_samples < 1:
            raise ValueError(f"num_samples must be >= 1, got {num_samples}.")
        orig_modes: dict[nn.Module, bool] = {}
        dropout_mods: list[nn.Module] = []
        for mod in self.lewm.predictor.modules():
            if isinstance(mod, nn.Dropout):
                orig_modes[mod] = mod.training
                dropout_mods.append(mod)
        # Ensure non-dropout modules (incl. BatchNorm1d) stay in eval mode
        orig_self_mode = self.training
        try:
            self.eval()
            for mod in dropout_mods:
                mod.train()
            samples = [
                self.rollout(
                    z_0,
                    actions,
                    include_init=False,
                    z_history=z_history,
                    action_history=action_history,
                )
                for _ in range(num_samples)
            ]
        finally:
            self.train(orig_self_mode)
            for mod, mode in orig_modes.items():
                mod.training = mode
        return torch.stack(samples, dim=0)  # (M, B, H, D)

    def compute_loss(
        self,
        obs_seq: torch.Tensor,
        action_seq: torch.Tensor,
        rollout_horizon: int = 1,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute official LeWM MSE + SIGReg loss (optional stop-grad via ``self.stop_grad``)."""
        if obs_seq.ndim != 5:
            raise ValueError(f"Expected obs_seq (B, T, C, H, W), got {tuple(obs_seq.shape)}.")
        num_steps = obs_seq.shape[1]
        if action_seq.shape[1] < num_steps - 1:
            raise ValueError(
                f"action_seq length ({action_seq.shape[1]}) must be >= T-1 ({num_steps - 1})."
            )
        if rollout_horizon < 1 or rollout_horizon >= num_steps:
            raise ValueError(
                f"rollout_horizon ({rollout_horizon}) must be in [1, {num_steps - 1}]."
            )

        clean_actions = torch.nan_to_num(action_seq, 0.0)
        encoded = self.lewm.encode({"pixels": obs_seq, "action": clean_actions})
        emb = encoded["emb"]  # (B, T, D)
        act_emb = encoded["act_emb"]

        if rollout_horizon == 1:
            ctx_len = min(self.history_size, num_steps - 1)
            ctx_emb = emb[:, :ctx_len]
            ctx_act = act_emb[:, :ctx_len]
            tgt_emb = emb[:, 1 : 1 + ctx_len]
            if self.stop_grad:
                tgt_emb = tgt_emb.detach()
            pred_emb = self.lewm.predict(ctx_emb, ctx_act)
            pred_loss = F.mse_loss(pred_emb, tgt_emb)
        else:
            z_0 = emb[:, 0]
            tgt_emb = emb[:, 1 : 1 + rollout_horizon]
            if self.stop_grad:
                tgt_emb = tgt_emb.detach()
            z_hat = self.rollout(z_0, clean_actions[:, :rollout_horizon])
            pred_loss = F.mse_loss(z_hat, tgt_emb)

        if self.sigreg is not None and self.sigreg_weight > 0.0:
            reg_loss = self.sigreg(emb.transpose(0, 1))
            total_loss = pred_loss + self.sigreg_weight * reg_loss
        else:
            reg_loss = pred_loss.new_tensor(0.0)
            total_loss = pred_loss

        metrics = {
            "loss": float(total_loss.detach().item()),
            "pred_loss": float(pred_loss.detach().item()),
            "sigreg_loss": float(reg_loss.detach().item()),
        }
        return total_loss, metrics
