"""Semantic subspace extraction from a frozen SegmentationProbe's Jacobian."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from lucid_jepa.probes.segmentation_probe import SegmentationProbe


def compute_probe_jacobian_subspace(
    probe: SegmentationProbe,
    z_samples: torch.Tensor,
    target_classes: Sequence[int] = (1, 2),
    top_k: int = 32,
    max_samples: int = 64,
    batch_size: int = 8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute orthonormal basis ``U (D, K)`` spanning probe-sensitive latent directions.

    For each sample ``z_i`` and target foreground class ``c``, differentiates
    mean foreground probability (and spatial centroid sensitivity via x/y
    probability-weighted coordinates) w.r.t. ``z_i``, stacks all Jacobian rows,
    and runs SVD.

    Returns ``(basis, singular_values)`` where ``basis`` has shape ``(D, K)``
    with orthonormal columns (``basis.T @ basis == I_K``).
    """
    probe.eval()
    device = next(probe.parameters()).device
    z_all = z_samples.detach().float()
    if z_all.ndim != 2:
        raise ValueError(f"Expected 2D latent samples (N, D), got {tuple(z_all.shape)}.")
    if z_all.shape[0] > max_samples:
        idx = torch.linspace(0, z_all.shape[0] - 1, steps=max_samples).long()
        z_all = z_all[idx]

    h_m, w_m = probe.mask_size
    ys = torch.linspace(-1.0, 1.0, steps=h_m, device=device)
    xs = torch.linspace(-1.0, 1.0, steps=w_m, device=device)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")

    grad_rows: list[torch.Tensor] = []
    for start in range(0, z_all.shape[0], batch_size):
        zb = z_all[start : start + batch_size].to(device)
        for i in range(zb.shape[0]):
            zi = zb[i : i + 1].detach().clone().requires_grad_(True)
            logits = probe(zi)  # (1, C, H_m, W_m)
            probs = torch.softmax(logits, dim=1)
            for c in target_classes:
                p_c = probs[0, int(c)]
                mass = p_c.sum().clamp_min(1e-6)
                scalars = [
                    p_c.mean(),
                    (p_c * xx).sum() / mass,
                    (p_c * yy).sum() / mass,
                ]
                for s_idx, scalar in enumerate(scalars):
                    retain = not (c == target_classes[-1] and s_idx == len(scalars) - 1)
                    g = torch.autograd.grad(
                        scalar,
                        zi,
                        retain_graph=retain,
                        create_graph=False,
                    )[0]
                    if torch.isfinite(g).all():
                        grad_rows.append(g.detach().cpu().squeeze(0))

    if not grad_rows:
        raise RuntimeError("No finite Jacobian rows computed for semantic subspace.")

    jac = torch.stack(grad_rows, dim=0)  # (M, D)
    # Centering keeps principal object-geometry sensitivity directions crisp
    jac = jac - jac.mean(dim=0, keepdim=True)
    _, s_vals, vh = torch.linalg.svd(jac, full_matrices=False)
    k = min(int(top_k), vh.shape[0], vh.shape[1])
    basis = vh[:k].T.contiguous()  # (D, K)
    return basis, s_vals[:k].detach().cpu()


def save_subspace_basis(
    path: str | Path,
    basis: torch.Tensor,
    singular_values: torch.Tensor | None = None,
    metadata: dict[str, object] | None = None,
) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "basis": basis.detach().cpu(),
            "singular_values": (
                singular_values.detach().cpu() if singular_values is not None else None
            ),
            "metadata": metadata or {},
        },
        out_path,
    )
