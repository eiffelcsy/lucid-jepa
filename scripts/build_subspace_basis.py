"""Extract a frozen SegmentationProbe's Jacobian semantic subspace basis."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from lucid_jepa.probes import SegmentationProbe
from lucid_jepa.steering.subspace import compute_probe_jacobian_subspace, save_subspace_basis


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe-ckpt", type=Path, required=True)
    parser.add_argument("--probe-cache", type=Path, required=True)
    parser.add_argument("--out-path", type=Path, required=True)
    parser.add_argument("--top-k", type=int, default=32)
    parser.add_argument("--max-samples", type=int, default=64)
    parser.add_argument("--classes", default="1,2")
    args = parser.parse_args()

    p_ckpt = torch.load(args.probe_ckpt, map_location="cpu", weights_only=False)
    p_state = p_ckpt["probe"] if isinstance(p_ckpt, dict) and "probe" in p_ckpt else p_ckpt
    arch = (
        str(p_ckpt.get("arch", "coord_res_unet")) if isinstance(p_ckpt, dict) else "coord_res_unet"
    )
    base_ch = int(p_ckpt.get("base_channels", 64)) if isinstance(p_ckpt, dict) else 64
    latent_dim = (
        int(p_state["stem.0.weight"].shape[1])
        if "stem.0.weight" in p_state
        else int(p_state["proj.weight"].shape[1])
    )
    num_classes = (
        int(p_state["head.weight"].shape[0])
        if "head.weight" in p_state
        else int(p_state["decoder.8.weight"].shape[0])
    )

    probe = SegmentationProbe(
        latent_dim=latent_dim,
        num_classes=num_classes,
        mask_size=64,
        base_channels=base_ch,
        arch=arch,
    )
    probe.load_state_dict(p_state, strict=True)
    probe.freeze()

    cache = torch.load(args.probe_cache, map_location="cpu", weights_only=False)
    z_train = cache["z_train"]
    target_classes = tuple(int(c.strip()) for c in args.classes.split(",") if c.strip())

    basis, s_vals = compute_probe_jacobian_subspace(
        probe=probe,
        z_samples=z_train,
        target_classes=target_classes,
        top_k=args.top_k,
        max_samples=args.max_samples,
    )
    save_subspace_basis(
        args.out_path,
        basis=basis,
        singular_values=s_vals,
        metadata={
            "probe_ckpt": str(args.probe_ckpt),
            "target_classes": list(target_classes),
            "top_k": int(basis.shape[1]),
            "max_samples": args.max_samples,
            "s_max": float(s_vals[0].item()),
            "s_min": float(s_vals[-1].item()),
            "explained_energy_top_k": float(s_vals.square().sum().item()),
        },
    )
    ortho_err = float((basis.T @ basis - torch.eye(basis.shape[1])).abs().max().item())
    print(
        f"Saved semantic subspace basis {tuple(basis.shape)} -> {args.out_path} "
        f"(ortho_err={ortho_err:.2e}, s_max={s_vals[0]:.4f}, s_min={s_vals[-1]:.4f})"
    )


if __name__ == "__main__":
    main()
