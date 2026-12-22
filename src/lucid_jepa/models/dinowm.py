"""Cross-architecture DINO-WM patch-token world model matching the JEPAWorldModel API.

Preserves dense ``G x G`` spatial patch tokens (flattened to ``(B, P * C_p)``)
instead of compressing observations into a single 192-D ``[CLS]`` vector.
Exposes ``action_encoder`` and per-block ``adaLN_modulation`` ``nn.Linear``
layers plus ``nn.Dropout`` so ``SelectiveWeightAdapter``, ``LucidTTAAdapter``,
``ActivationSteerer``, ``rollout_with_mc_dropout``, ``CEMPlanner``, and
``AuditDataset`` work identically across ``LeWM`` and ``DINO-WM``.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


class _PatchViTEncoder(nn.Module):
    """Lightweight patch-token encoder producing ``(B, G*G, C_p)`` spatial tokens."""

    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 14,
        in_chans: int = 3,
        patch_dim: int = 64,
        depth: int = 2,
        num_heads: int = 4,
    ) -> None:
        super().__init__()
        if img_size % patch_size != 0:
            raise ValueError(
                f"img_size ({img_size}) must be divisible by patch_size ({patch_size})."
            )
        self.img_size = int(img_size)
        self.patch_size = int(patch_size)
        self.grid_size = self.img_size // self.patch_size
        self.num_patches = self.grid_size * self.grid_size
        self.patch_dim = int(patch_dim)

        self.patch_embed = nn.Conv2d(
            in_chans, self.patch_dim, kernel_size=self.patch_size, stride=self.patch_size
        )
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, self.patch_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=self.patch_dim,
            nhead=num_heads,
            dim_feedforward=self.patch_dim * 2,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(enc_layer, num_layers=depth)
        self.norm = nn.LayerNorm(self.patch_dim)

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        """Encode ``(B, 3, H, W)`` into ``(B, num_patches, patch_dim)``."""
        x = self.patch_embed(pixels)  # (B, C_p, G, G)
        x = x.flatten(2).transpose(1, 2)  # (B, P, C_p)
        if x.shape[1] != self.pos_embed.shape[1]:
            g_in = int(round(math.sqrt(x.shape[1])))
            pos = self.pos_embed.transpose(1, 2).reshape(
                1, self.patch_dim, self.grid_size, self.grid_size
            )
            pos = F.interpolate(pos, size=(g_in, g_in), mode="bilinear", align_corners=False)
            pos = pos.flatten(2).transpose(1, 2)
        else:
            pos = self.pos_embed
        x = x + pos
        return self.norm(self.blocks(x))


class _AdaLNPatchBlock(nn.Module):
    """Action-conditioned transformer block with AdaLN-Zero modulation & dropout."""

    def __init__(
        self,
        dim: int,
        num_heads: int = 4,
        mlp_ratio: float = 2.0,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.attn = nn.MultiheadAttention(
            dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
            nn.Dropout(dropout),
        )
        # Named ``adaLN_modulation`` so SelectiveWeightAdapter targets it cleanly
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(dim, 6 * dim),
        )
        nn.init.zeros_(self.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.adaLN_modulation[-1].bias)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """Apply AdaLN-conditioned attention & MLP over ``(B, P, D)`` with ``cond (B, D)``."""
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(
            cond
        ).chunk(6, dim=-1)
        h = self.norm1(x) * (1.0 + scale_msa.unsqueeze(1)) + shift_msa.unsqueeze(1)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + gate_msa.unsqueeze(1) * self.drop(attn_out)

        h2 = self.norm2(x) * (1.0 + scale_mlp.unsqueeze(1)) + shift_mlp.unsqueeze(1)
        x = x + gate_mlp.unsqueeze(1) * self.mlp(h2)
        return x


class _PatchActionEncoder(nn.Module):
    """Maps continuous action ``(B, T, A)`` into conditioning vector ``(B, D)``."""

    def __init__(self, action_dim: int, emb_dim: int, mlp_scale: int = 2) -> None:
        super().__init__()
        hidden = max(32, emb_dim * mlp_scale)
        self.net = nn.Sequential(
            nn.Linear(action_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, emb_dim),
        )

    def forward(self, action_seq: torch.Tensor) -> torch.Tensor:
        return self.net(action_seq)


class PatchARPredictor(nn.Module):
    """Autoregressive spatial-patch predictor operating on ``(B, T, P, C_p)``."""

    def __init__(
        self,
        num_patches: int,
        patch_dim: int,
        history_size: int = 3,
        depth: int = 2,
        num_heads: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.num_patches = int(num_patches)
        self.patch_dim = int(patch_dim)
        self.history_size = int(history_size)
        self.time_embed = nn.Parameter(torch.zeros(1, self.history_size, 1, self.patch_dim))
        nn.init.trunc_normal_(self.time_embed, std=0.02)
        self.blocks = nn.ModuleList(
            [
                _AdaLNPatchBlock(
                    dim=self.patch_dim, num_heads=num_heads, mlp_ratio=2.0, dropout=dropout
                )
                for _ in range(depth)
            ]
        )
        self.final_norm = nn.LayerNorm(self.patch_dim)
        self.delta_head = nn.Linear(self.patch_dim, self.patch_dim)

    def forward(self, patch_seq: torch.Tensor, act_emb: torch.Tensor) -> torch.Tensor:
        """Predict next patch grid ``(B, P, C_p)`` from ``(B, T, P, C_p)`` & ``(B, T, C_p)``."""
        _, t_len, _, _ = patch_seq.shape
        t_emb = self.time_embed[:, -t_len:]
        # Pool temporally via learned additive embeddings onto the latest frame tokens
        cur = patch_seq[:, -1] + (patch_seq + t_emb).mean(dim=1) * 0.25
        cond = act_emb.mean(dim=1)
        h = cur
        for blk in self.blocks:
            h = blk(h, cond)
        delta = self.delta_head(self.final_norm(h))
        return patch_seq[:, -1] + delta


class DINOWMWorldModel(nn.Module):
    """Patch-token world model sharing the exact API of ``JEPAWorldModel``."""

    def __init__(
        self,
        encoder: nn.Module,
        predictor: nn.Module,
        action_encoder: nn.Module,
        num_patches: int,
        patch_dim: int,
        history_size: int = 3,
        pred_proj: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.predictor = predictor
        self.action_encoder = action_encoder
        self.pred_proj = pred_proj if pred_proj is not None else nn.Identity()
        self.num_patches = int(num_patches)
        self.patch_dim = int(patch_dim)
        self.patch_grid_size = int(round(math.sqrt(self.num_patches)))
        self.latent_dim = self.num_patches * self.patch_dim
        self.history_size = int(history_size)

    def unflatten_patches(self, z: torch.Tensor) -> torch.Tensor:
        """Reshape flattened patch latent ``(..., P * C_p)`` into ``(..., P, C_p)``."""
        return z.reshape(*z.shape[:-1], self.num_patches, self.patch_dim)

    def steerable_module_names(
        self,
        target_modules: tuple[str, ...] = ("action_encoder", "adaLN_modulation"),
    ) -> list[str]:
        names: list[str] = []
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear) and any(tok in name for tok in target_modules):
                names.append(name)
        return names

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        """Encode ``(B, C, H, W)`` -> ``(B, P*C_p)`` or ``(B, T, C, H, W)`` -> ``(B, T, P*C_p)``."""
        if obs.ndim == 4:
            tokens = self.encoder(obs)  # (B, P, C_p)
            return tokens.reshape(obs.shape[0], self.latent_dim)
        if obs.ndim == 5:
            b, t, c, h, w = obs.shape
            tokens = self.encoder(obs.reshape(b * t, c, h, w))
            return tokens.reshape(b, t, self.latent_dim)
        raise ValueError(f"Expected 4D or 5D observation tensor, got shape {tuple(obs.shape)}.")

    def predict_next(self, z_seq: torch.Tensor, action_seq: torch.Tensor) -> torch.Tensor:
        """Predict next flattened patch latent ``(B, T, D)`` (aligned with ``JEPAWorldModel``)."""
        if z_seq.ndim != 3 or action_seq.ndim != 3:
            raise ValueError(
                f"Expected 3D tensors (B, T, D/A), got z_seq={tuple(z_seq.shape)}, "
                f"action_seq={tuple(action_seq.shape)}."
            )
        patches = self.unflatten_patches(z_seq)  # (B, T, P, C_p)
        act_emb = self.action_encoder(action_seq)  # (B, T, C_p)
        next_patch = self.predictor(patches, act_emb)  # (B, P, C_p)
        flat_next = self.pred_proj(next_patch.reshape(z_seq.shape[0], self.latent_dim))
        # Return shape (B, T, D) so callers reading [:, -1] match JEPAWorldModel exactly
        return flat_next.unsqueeze(1).expand(-1, z_seq.shape[1], -1)

    def rollout(
        self,
        z_0: torch.Tensor,
        actions: torch.Tensor,
        include_init: bool = False,
        z_history: torch.Tensor | None = None,
        action_history: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if z_0.ndim != 2:
            raise ValueError(f"Expected z_0 shape (B, D), got {tuple(z_0.shape)}.")
        if actions.ndim != 3:
            raise ValueError(f"Expected actions shape (B, H, A), got {tuple(actions.shape)}.")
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
            z_next = self.predict_next(z_hist[:, start:end], a_full[:, start:end])[:, -1]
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
        if num_samples < 1:
            raise ValueError(f"num_samples must be >= 1, got {num_samples}.")
        orig_modes: dict[nn.Module, bool] = {}
        dropout_mods: list[nn.Module] = []
        for mod in self.predictor.modules():
            if isinstance(mod, nn.Dropout):
                orig_modes[mod] = mod.training
                dropout_mods.append(mod)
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
        return torch.stack(samples, dim=0)

    def compute_loss(
        self,
        obs_seq: torch.Tensor,
        action_seq: torch.Tensor,
        rollout_horizon: int = 1,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Multi-step MSE loss over flattened spatial patch tokens."""
        emb = self.encode(obs_seq)
        z_0 = emb[:, 0]
        tgt = emb[:, 1 : 1 + rollout_horizon].detach()
        z_hat = self.rollout(z_0, action_seq[:, :rollout_horizon])
        loss = F.mse_loss(z_hat, tgt)
        val = float(loss.detach().item())
        return loss, {"loss": val, "pred_loss": val, "sigreg_loss": 0.0}

    @classmethod
    def from_checkpoint(
        cls,
        path: str | Path,
        map_location: str | torch.device = "cpu",
    ) -> DINOWMWorldModel:
        """Load a saved ``DINOWMWorldModel`` state dict + config payload."""
        payload: dict[str, Any] = torch.load(
            Path(path), map_location=map_location, weights_only=False
        )
        if isinstance(payload, cls):
            return payload.to(map_location)
        if isinstance(payload, dict) and "config" in payload and "state_dict" in payload:
            cfg = payload["config"]
            model = build_dinowm(
                action_dim=int(cfg["action_dim"]),
                img_size=int(cfg.get("img_size", 224)),
                patch_size=int(cfg.get("patch_size", 14)),
                patch_dim=int(cfg.get("patch_dim", 64)),
                history_size=int(cfg.get("history_size", 3)),
                encoder_depth=int(cfg.get("encoder_depth", 2)),
                predictor_depth=int(cfg.get("predictor_depth", 2)),
                num_heads=int(cfg.get("num_heads", 4)),
                dropout=float(cfg.get("dropout", 0.1)),
            ).to(map_location)
            model.load_state_dict(payload["state_dict"], strict=True)
            return model
        raise ValueError(
            f"Unsupported DINO-WM checkpoint format at {path}. "
            "Expected DINOWMWorldModel instance or {'config', 'state_dict'} dict."
        )


def build_dinowm(
    action_dim: int,
    img_size: int = 224,
    patch_size: int = 14,
    patch_dim: int = 64,
    history_size: int = 3,
    encoder_depth: int = 2,
    predictor_depth: int = 2,
    num_heads: int = 4,
    dropout: float = 0.1,
) -> DINOWMWorldModel:
    """Construct a ``DINOWMWorldModel`` preserving spatial patch tokens."""
    encoder = _PatchViTEncoder(
        img_size=img_size,
        patch_size=patch_size,
        patch_dim=patch_dim,
        depth=encoder_depth,
        num_heads=num_heads,
    )
    predictor = PatchARPredictor(
        num_patches=encoder.num_patches,
        patch_dim=patch_dim,
        history_size=history_size,
        depth=predictor_depth,
        num_heads=num_heads,
        dropout=dropout,
    )
    action_encoder = _PatchActionEncoder(action_dim=action_dim, emb_dim=patch_dim)
    return DINOWMWorldModel(
        encoder=encoder,
        predictor=predictor,
        action_encoder=action_encoder,
        num_patches=encoder.num_patches,
        patch_dim=patch_dim,
        history_size=history_size,
    )
