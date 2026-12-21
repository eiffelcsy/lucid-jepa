"""Diagnose the k=0 ViT [CLS]-token bottleneck vs. 16x16 spatial patch tokens.

Strictly a single-frame perception ceiling diagnostic to separate encoder
information loss from decoder capacity. Patch tokens cannot audit imagined
steps k>=1 because unmodified LeWM's ARPredictor predicts 192-D [CLS] vectors.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import OmegaConf

from lucid_jepa.factory import build_env
from lucid_jepa.models import JEPAWorldModel
from lucid_jepa.probes import SegmentationProbe


class _PatchSpatialProbe(nn.Module):
    """Lightweight Conv decoder on ViT spatial patch tokens ``(B, H*W, D)``."""

    def __init__(self, hidden_dim: int, num_classes: int, mask_size: int = 64) -> None:
        super().__init__()
        self.mask_size = mask_size
        self.net = nn.Sequential(
            nn.Conv2d(hidden_dim, 64, kernel_size=3, padding=1),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Upsample(scale_factor=2.0, mode="bilinear", align_corners=False),
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.GroupNorm(4, 32),
            nn.GELU(),
            nn.Upsample(scale_factor=2.0, mode="bilinear", align_corners=False),
            nn.Conv2d(32, num_classes, kernel_size=1),
        )

    def forward(self, patch_tokens: torch.Tensor) -> torch.Tensor:
        b, n_tok, d = patch_tokens.shape
        side = int(round(n_tok**0.5))
        feat = patch_tokens.transpose(1, 2).reshape(b, d, side, side)
        logits = self.net(feat)
        if logits.shape[-1] != self.mask_size:
            logits = F.interpolate(
                logits, size=(self.mask_size, self.mask_size), mode="bilinear", align_corners=False
            )
        return logits


@torch.no_grad()
def _collect_cls_and_patches(
    env,
    world_model: JEPAWorldModel,
    npz_path: Path,
    max_frames: int,
    device: torch.device,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    data = np.load(npz_path)
    keys = set(data.files)
    n_total = len(data["episode_idx"])
    rng = np.random.default_rng(seed)
    idx = (
        np.sort(rng.choice(n_total, size=max_frames, replace=False))
        if n_total > max_frames
        else np.arange(n_total)
    )
    is_cube = "OGBenchCube" in type(env).__name__ and "qpos" in keys and "qvel" in keys
    if not is_cube:
        env._setup_space()
        env._goal_state = np.array(
            [256.0, 400.0, 256.0, 256.0, float(np.pi / 4.0), 0.0, 0.0], dtype=np.float64
        )

    cls_list, pat_list, mask_list = [], [], []
    obs_buf, m_buf = [], []
    for k, i in enumerate(idx.tolist(), start=1):
        if is_cube:
            out = env.reset_from_states(
                data["qpos"][i],
                data["qvel"][i],
                data["block_pos"][i] if "block_pos" in keys else None,
                data["block_quat"][i] if "block_quat" in keys else None,
            )
            obs_buf.append(out.obs_rgb)
            m_buf.append(out.gt_instance_mask)
        else:
            env._set_state(data["state"][i])
            obs_buf.append(env._render_rgb())
            m_buf.append(env._render_mask())
        if len(obs_buf) >= 32 or k == len(idx):
            obs_t = torch.from_numpy(np.stack(obs_buf, axis=0)).to(device)
            enc_out = world_model.encoder(obs_t, interpolate_pos_encoding=True)
            hs = enc_out.last_hidden_state
            z_cls = world_model.projector(hs[:, 0]).cpu()
            cls_list.append(z_cls)
            pat_list.append(hs[:, 1:].cpu().half())
            mask_list.append(torch.from_numpy(np.stack(m_buf, axis=0)))
            obs_buf.clear()
            m_buf.clear()
    return torch.cat(cls_list), torch.cat(pat_list), torch.cat(mask_list)


@torch.no_grad()
def _eval_miou(
    preds: torch.Tensor, gts: torch.Tensor, fg_classes: tuple[int, ...]
) -> tuple[float, dict[int, float]]:
    per_c = {}
    for c in fg_classes:
        pc = preds == c
        gc = gts == c
        u = float((pc | gc).sum().item())
        per_c[c] = float((pc & gc).sum().item()) / u if u > 0 else 0.0
    return float(np.mean(list(per_c.values()))), per_c


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env", choices=("pusht", "ogbench_cube"), required=True)
    parser.add_argument("--lewm-hf-dir", required=True)
    parser.add_argument("--manifest-dir", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--train-frames", type=int, default=1200)
    parser.add_argument("--val-frames", type=int, default=400)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    env_cfg = OmegaConf.load(Path("configs/env") / f"{args.env}.yaml")
    env = build_env(OmegaConf.create({"env": env_cfg}))
    wm = JEPAWorldModel.from_hf_checkpoint(args.lewm_hf_dir, map_location=device).to(device)
    wm.eval()

    print(f"Collecting {args.train_frames} train & {args.val_frames} val CLS+patch features...")
    z_tr, p_tr, m_tr = _collect_cls_and_patches(
        env, wm, args.manifest_dir / "train_episodes.npz", args.train_frames, device, 42
    )
    z_va, p_va, m_va = _collect_cls_and_patches(
        env, wm, args.manifest_dir / "val_episodes.npz", args.val_frames, device, 43
    )

    fg = env.foreground_classes
    cls_probe = SegmentationProbe(
        latent_dim=wm.latent_dim,
        num_classes=env.num_mask_classes,
        mask_size=env.mask_shape,
        base_channels=64,
        arch="coord_res_unet",
    ).to(device)
    opt_cls = torch.optim.AdamW(cls_probe.parameters(), lr=2e-3)

    patch_probe = _PatchSpatialProbe(
        hidden_dim=p_tr.shape[-1],
        num_classes=env.num_mask_classes,
        mask_size=env.mask_shape[0],
    ).to(device)
    opt_pat = torch.optim.AdamW(patch_probe.parameters(), lr=2e-3)

    bs = 64
    for ep in range(1, args.epochs + 1):
        perm = torch.randperm(z_tr.shape[0])
        for st in range(0, z_tr.shape[0], bs):
            idx = perm[st : st + bs]
            cls_probe.fit_step(z_tr[idx].to(device), m_tr[idx].to(device), opt_cls, dice_weight=1.0)

            opt_pat.zero_grad()
            logits = patch_probe(p_tr[idx].float().to(device))
            tgt = m_tr[idx].to(device).long()
            loss = F.cross_entropy(logits, tgt)
            probs = torch.softmax(logits, dim=1)[:, 1:]
            fg_t = (
                F.one_hot(tgt, num_classes=env.num_mask_classes).permute(0, 3, 1, 2)[:, 1:].float()
            )
            inter = (probs * fg_t).sum(dim=(0, 2, 3))
            denom = probs.sum(dim=(0, 2, 3)) + fg_t.sum(dim=(0, 2, 3))
            present = fg_t.sum(dim=(0, 2, 3)) > 0
            if present.any():
                loss = loss + (
                    1.0 - ((2.0 * inter[present] + 1e-5) / (denom[present] + 1e-5)).mean()
                )
            loss.backward()
            opt_pat.step()
        if ep in (1, args.epochs // 2, args.epochs):
            cls_probe.eval()
            patch_probe.eval()
            with torch.no_grad():
                c_pred = cls_probe.predict_masks(z_va.to(device)).cpu()
                p_pred = torch.cat(
                    [
                        patch_probe(p_va[s : s + 64].float().to(device)).argmax(dim=1).cpu()
                        for s in range(0, p_va.shape[0], 64)
                    ],
                    dim=0,
                )
            c_miou, c_pc = _eval_miou(c_pred, m_va, fg)
            p_miou, p_pc = _eval_miou(p_pred, m_va, fg)
            print(
                f"[diag ep {ep:02d}] cls_miou={c_miou:.4f} {c_pc} | patch_miou={p_miou:.4f} {p_pc}"
            )

    report = {
        "env": args.env,
        "train_frames": int(z_tr.shape[0]),
        "val_frames": int(z_va.shape[0]),
        "cls_coord_res_unet_val_miou": c_miou,
        "cls_per_class_iou": {str(k): v for k, v in c_pc.items()},
        "patch_spatial_val_miou": p_miou,
        "patch_per_class_iou": {str(k): v for k, v in p_pc.items()},
        "bottleneck_gap": float(p_miou - c_miou),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Saved CLS bottleneck report -> {args.out_json}")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
