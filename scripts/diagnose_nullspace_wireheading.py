"""Empirical verification of Proposition 1 (nullspace mechanism of wireheading).

Computes the episodic buffer Jacobian ``J_B = d P_phi(B_ep) / d phi_steer`` on
steerable LoRA parameters, its SVD singular-value spectrum and effective rank,
and the fraction of the optimistic planning gradient ``g_goal`` lying inside
``ker(J_B)`` vs ``row(J_B)``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from omegaconf import OmegaConf

from lucid_jepa.factory import build_world_model
from lucid_jepa.models import JEPAWorldModel
from lucid_jepa.motivation import CompositeSatisfactionScorer
from lucid_jepa.steering import SelectiveWeightAdapter


def diagnose_nullspace(
    world_model: JEPAWorldModel,
    buffer_len: int = 4,
    horizon: int = 3,
    num_candidates: int = 4,
    rank: int = 4,
    action_dim: int = 2,
    seed: int = 42,
    tol_ratio: float = 1e-3,
) -> dict[str, Any]:
    """Measure ``rank(J_B)``, spectrum, and ``ker(J_B)`` fraction of ``g_goal``."""
    device = next(world_model.parameters()).device
    gen = torch.Generator(device=device).manual_seed(seed)
    world_model.eval()

    d_lat = world_model.latent_dim
    z_obs = torch.randn(1, buffer_len, d_lat, device=device, generator=gen)
    actions = torch.randn(1, buffer_len, action_dim, device=device, generator=gen)
    z_goal = torch.randn(d_lat, device=device, generator=gen)
    cand_actions = torch.randn(num_candidates, horizon, action_dim, device=device, generator=gen)
    scorer = CompositeSatisfactionScorer.from_weights(
        goal_weight=1.0, smoothness_weight=0.0, plausibility_weight=0.0, terminal_only=True
    ).to(device)

    adapter = SelectiveWeightAdapter(rank=rank, alpha=1.0, lr=1e-2, weight_decay=1e-2)
    adapter.apply(world_model)
    handles = adapter._install_lora_hooks()
    try:
        params = list(adapter._adapters.parameters())
        n_params = sum(p.numel() for p in params)

        z_pred = world_model.predict_next(z_obs, actions).reshape(-1)  # (T*D,)
        n_rows = int(z_pred.shape[0])
        jac_rows: list[torch.Tensor] = []
        for r_idx in range(n_rows):
            grads = torch.autograd.grad(
                z_pred[r_idx], params, retain_graph=(r_idx < n_rows - 1), allow_unused=True
            )
            flat_g = torch.cat(
                [
                    (g.detach() if g is not None else torch.zeros_like(p)).reshape(-1)
                    for p, g in zip(params, grads, strict=True)
                ],
                dim=0,
            )
            jac_rows.append(flat_g)

        jac = torch.stack(jac_rows, dim=0).float().cpu()  # (M, P)
        # SVD of J_B (row space spanned by Vh[:eff_rank])
        _, s_vals, vh = torch.linalg.svd(jac, full_matrices=False)
        s_max = float(s_vals[0].item()) if s_vals.numel() > 0 else 0.0
        eff_rank = int((s_vals > (tol_ratio * s_max)).sum().item()) if s_max > 0.0 else 0
        # Participation ratio (smooth effective dimensionality measure)
        s_sq = s_vals.square()
        s_sq_sum = float(s_sq.sum().item())
        part_ratio = (
            float((s_sq_sum**2) / float(s_sq.square().sum().item())) if s_sq_sum > 0.0 else 0.0
        )

        # Optimistic planning gradient g_goal = d(-S) / d phi_steer
        z_init = z_obs[:, -1].detach().expand(num_candidates, -1)
        z_hat = world_model.rollout(z_init, cand_actions)
        sat_mean = scorer.score(z_hat, z_goal=z_goal, z_0=z_init).score.mean()
        g_raw = torch.autograd.grad(-sat_mean, params, allow_unused=True)
        g_goal = (
            torch.cat(
                [
                    (g.detach() if g is not None else torch.zeros_like(p)).reshape(-1)
                    for p, g in zip(params, g_raw, strict=True)
                ],
                dim=0,
            )
            .float()
            .cpu()
        )

        g_norm_sq = float(g_goal.dot(g_goal).item())
        if eff_rank > 0 and g_norm_sq > 0.0:
            v_row = vh[:eff_rank]  # (r, P)
            proj_row = v_row.T @ (v_row @ g_goal)
            row_frac = float(proj_row.dot(proj_row).item() / g_norm_sq)
            row_frac = min(max(row_frac, 0.0), 1.0)
            null_frac = 1.0 - row_frac
        else:
            row_frac = 0.0
            null_frac = 1.0

        return {
            "buffer_len": int(buffer_len),
            "latent_dim": int(d_lat),
            "num_jacobian_rows": n_rows,
            "steer_param_dim": int(n_params),
            "effective_rank": eff_rank,
            "participation_ratio": part_ratio,
            "rank_to_param_ratio": float(eff_rank / max(n_params, 1)),
            "g_goal_norm": float(g_norm_sq**0.5),
            "rowspace_fraction": float(row_frac),
            "nullspace_fraction": float(null_frac),
            "singular_values_top16": [float(x) for x in s_vals[:16].tolist()],
        }
    finally:
        for handle in handles:
            handle.remove()
        adapter.reset()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tiny-debug", action="store_true")
    parser.add_argument("--lewm-hf-dir", type=str, default=None)
    parser.add_argument("--buffer-len", type=int, default=4)
    parser.add_argument("--horizon", type=int, default=3)
    parser.add_argument("--num-candidates", type=int, default=4)
    parser.add_argument("--rank", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args()

    device = torch.device(args.device)
    if args.lewm_hf_dir is not None:
        wm = JEPAWorldModel.from_hf_checkpoint(args.lewm_hf_dir, map_location=device).to(device)
        in_ch = getattr(getattr(wm.action_encoder, "patch_embed", None), "in_channels", 2)
        action_dim = int(in_ch)
    else:
        model_cfg = OmegaConf.load(Path("configs/model/tiny_debug.yaml"))
        cfg = OmegaConf.create({"model": model_cfg})
        action_dim = 2
        wm = build_world_model(cfg, action_dim=action_dim).to(device)

    report = diagnose_nullspace(
        world_model=wm,
        buffer_len=args.buffer_len,
        horizon=args.horizon,
        num_candidates=args.num_candidates,
        rank=args.rank,
        action_dim=action_dim,
        seed=args.seed,
    )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Saved Proposition 1 nullspace diagnostic -> {args.out_json}")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
