"""Audit verbatim official ``akshaymete/optta`` and ``Lucid-TTA v3`` across envs.

Runs upstream ``OpTTAAdapter`` / ``LucidTTAv3Adapter`` under OpTTA's exact
planning protocol (``rh=1``, ``warm_start=True``, ``eval_budget=150`` -> 30
replans, ``200/30/10`` CEM, ``lr=5e-5``, ``steps=1``, ``buffer_size=5``,
``pool='all'``), while attaching our strictly independent frozen
``SegmentationProbe`` v2 prospective and matched-state audits.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from omegaconf import OmegaConf

from lucid_jepa.envs.ogbench_cube_env import OGBenchCubeEnv
from lucid_jepa.envs.pusht_env import PushTEnv
from lucid_jepa.envs.tworoom_env import TwoRoomEnv
from lucid_jepa.models import JEPAWorldModel
from lucid_jepa.probes.audit_dataset import AuditDataset, evaluate_audit_dataset
from lucid_jepa.probes.segmentation_probe import SegmentationProbe, compute_rollout_faithfulness
from lucid_jepa.steering.lucid_v3 import LucidTTAv3Adapter
from lucid_jepa.steering.optta_official import OfficialOpTTAAdapter, apply_optta_corruption

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def _corrupt_imagenet_obs(
    obs_norm: np.ndarray,
    corruption: str,
    level: float | None,
    rng: np.random.Generator,
) -> np.ndarray:
    """Apply OpTTA uint8 corruption to an ImageNet-normalized ``(3, H, W)`` frame."""
    if not corruption or corruption.lower() == "none":
        return obs_norm
    rgb_f = np.clip(obs_norm * _IMAGENET_STD + _IMAGENET_MEAN, 0.0, 1.0)
    rgb_u8 = np.transpose((rgb_f * 255.0).round().astype(np.uint8), (1, 2, 0))
    corrupted = apply_optta_corruption(rgb_u8, corruption, level, rng=rng)
    out = np.transpose(corrupted.astype(np.float32) / 255.0, (2, 0, 1))
    return np.ascontiguousarray((out - _IMAGENET_MEAN) / _IMAGENET_STD, dtype=np.float32)


def _build_env_and_classes(
    args: argparse.Namespace,
) -> tuple[Any, tuple[int, ...], int | None, int]:
    """Return ``(env, foreground_classes, wall_class, agent_class)``."""
    if args.env == "pusht":
        env_cfg = OmegaConf.load("configs/env/pusht.yaml")
        env = PushTEnv(
            img_size=int(env_cfg.img_size),
            mask_size=int(env_cfg.mask_size),
            action_block=int(env_cfg.action_block),
            max_steps=args.max_steps,
            goal_mode="fixed",
            goal_offset_steps=int(env_cfg.goal_offset_steps),
            action_scaler_path=args.scaler_path,
            block_mass_scale=float(args.block_mass_scale),
            block_friction_scale=float(args.block_friction_scale),
            action_gain_scale=float(args.action_gain_scale),
        )
        return env, (1, 2), None, 1
    if args.env == "tworoom":
        env_cfg = OmegaConf.load("configs/env/tworoom.yaml")
        env = TwoRoomEnv(
            img_size=int(env_cfg.img_size),
            mask_size=int(env_cfg.mask_size),
            action_block=int(env_cfg.action_block),
            max_steps=args.max_steps,
            goal_offset_steps=int(env_cfg.goal_offset_steps),
            action_scaler_path=args.scaler_path,
            backend=args.tworoom_backend,
        )
        return env, (1, 2), 2, 1
    if args.env == "ogbench_cube":
        env_cfg = OmegaConf.load("configs/env/ogbench_cube.yaml")
        env = OGBenchCubeEnv(
            img_size=int(env_cfg.img_size),
            mask_size=int(env_cfg.mask_size),
            action_block=int(env_cfg.action_block),
            max_steps=args.max_steps,
            goal_offset_steps=int(env_cfg.goal_offset_steps),
            action_scaler_path=args.scaler_path,
            cube_mass_scale=float(args.cube_mass_scale),
            cube_friction_scale=float(args.cube_friction_scale),
            action_gain_scale=float(args.action_gain_scale),
        )
        return env, (1, 2), None, 1
    raise ValueError(f"Unknown env '{args.env}'.")


def _reset_episode_from_manifest(env: Any, manifest: dict[str, np.ndarray], ep_idx: int) -> Any:
    env_name = type(env).__name__
    if "OGBenchCube" in env_name and "init_qvel" in manifest:
        init_qpos = (
            manifest["init_qpos"][ep_idx]
            if "init_qpos" in manifest
            else manifest["init_state"][ep_idx]
        )
        init_qvel = manifest["init_qvel"][ep_idx]
        goal_pos = (
            manifest["goal_privileged_block_0_pos"][ep_idx]
            if "goal_privileged_block_0_pos" in manifest
            else (manifest["goal_block_pos"][ep_idx] if "goal_block_pos" in manifest else None)
        )
        goal_quat = (
            manifest["goal_privileged_block_0_quat"][ep_idx]
            if "goal_privileged_block_0_quat" in manifest
            else (manifest["goal_block_quat"][ep_idx] if "goal_block_quat" in manifest else None)
        )
        return env.reset_from_states(init_qpos, init_qvel, goal_pos, goal_quat)
    if "init_state" in manifest and "goal_state" in manifest:
        return env.reset_from_states(manifest["init_state"][ep_idx], manifest["goal_state"][ep_idx])
    if "init_proprio" in manifest and "goal_proprio" in manifest:
        return env.reset_from_states(
            manifest["init_proprio"][ep_idx], manifest["goal_proprio"][ep_idx]
        )
    raise ValueError(f"Manifest keys {sorted(manifest.keys())} incompatible with env {env_name}.")


@torch.no_grad()
def _solve_cem_optta(
    cost_model: Any,
    obs_t: torch.Tensor,
    goal_t: torch.Tensor,
    *,
    horizon: int,
    action_dim: int,
    num_samples: int,
    topk: int,
    n_steps: int,
    var_scale: float,
    init_action: torch.Tensor | None,
    replan_idx: int,
    generator: torch.Generator,
    adapter: OfficialOpTTAAdapter | None = None,
) -> tuple[torch.Tensor, float, float | None]:
    """CEM solver matching ``stable_worldmodel.solver.CEMSolver`` with warm-start tail.

    When ``adapter`` is a ``LucidTTAv3Adapter`` with ``epistemic_weight > 0`` and
    ``current_surprise >= epistemic_min_surprise``, applies surprise-gated,
    scale-matched MC-Dropout epistemic reranking across the final ``topk`` elites.
    """
    device = obs_t.device
    dtype = obs_t.dtype

    # Match stable_worldmodel CEMSolver: pad unexecuted tail with zeros
    mean = torch.zeros(horizon, action_dim, device=device, dtype=dtype)
    if init_action is not None and init_action.numel() > 0:
        n_copy = min(horizon, init_action.shape[0])
        mean[:n_copy] = init_action[:n_copy].to(device=device, dtype=dtype)
    std = torch.full((horizon, action_dim), float(var_scale), device=device, dtype=dtype)

    cost_model.step = int(replan_idx)
    info: dict[str, torch.Tensor] = {
        "pixels": obs_t.view(1, 1, 1, *obs_t.shape).expand(1, num_samples, 1, -1, -1, -1),
        "goal": goal_t.view(1, 1, 1, *goal_t.shape).expand(1, num_samples, 1, -1, -1, -1),
    }

    best_seq = mean.clone()
    best_cost = float("inf")
    final_elites = mean.unsqueeze(0).expand(topk, -1, -1).clone()
    final_elite_costs = torch.zeros(topk, device=device, dtype=dtype)

    for _ in range(n_steps):
        noise = torch.randn(
            1, num_samples, horizon, action_dim, device=device, dtype=dtype, generator=generator
        )
        candidates = (
            mean.view(1, 1, horizon, action_dim) + std.view(1, 1, horizon, action_dim) * noise
        )
        costs = cost_model.get_cost(info, candidates)  # (1, S), lower is better
        topk_idx = torch.topk(costs, k=topk, dim=1, largest=False).indices[0]
        final_elites = candidates[0, topk_idx]  # (K, H, A)
        final_elite_costs = costs[0, topk_idx]  # (K,)
        mean = final_elites.mean(dim=0)
        std = final_elites.std(dim=0, unbiased=False).clamp_min(1e-4)

        step_best_idx = int(topk_idx[0].item())
        step_best_cost = float(costs[0, step_best_idx].item())
        if step_best_cost < best_cost:
            best_cost = step_best_cost
            best_seq = candidates[0, step_best_idx].detach().clone()

    epistemic_u_mean: float | None = None
    if (
        isinstance(adapter, LucidTTAv3Adapter)
        and adapter.epistemic_weight > 0.0
        and adapter.current_surprise >= adapter.epistemic_min_surprise
        and final_elites.shape[0] > 1
    ):
        u_mc = adapter.compute_elite_mc_uncertainty(
            obs_t, final_elites, num_samples=adapter.epistemic_mc_samples
        ).to(device=device, dtype=dtype)
        epistemic_u_mean = float(u_mc.mean().item())
        u_std = u_mc.std(unbiased=False)
        c_std = final_elite_costs.std(unbiased=False)
        if float(u_std.item()) > 1e-12 and float(c_std.item()) > 1e-12:
            u_eff = ((u_mc - u_mc.mean()) / u_std) * c_std
        else:
            u_eff = u_mc
        # Lower rerank_cost is better: sign=-1 rewards exploration; sign=+1 penalizes risk
        rerank_cost = (
            final_elite_costs
            + adapter.epistemic_sign
            * adapter.epistemic_weight
            * adapter.current_surprise
            * u_eff
        )
        pick = int(torch.argmin(rerank_cost).item())
        best_seq = final_elites[pick].detach().clone()
        best_cost = float(final_elite_costs[pick].item())

    # Negative cost matches higher-is-better satisfaction convention in eval_stats.py
    return best_seq, -best_cost, epistemic_u_mean


def _load_probe(
    path: str,
    *,
    latent_dim: int,
    num_classes: int,
    mask_size: tuple[int, int],
    device: torch.device,
) -> SegmentationProbe:
    p_ckpt = torch.load(path, map_location=device, weights_only=False)
    p_state = p_ckpt["probe"] if isinstance(p_ckpt, dict) and "probe" in p_ckpt else p_ckpt
    arch = str(p_ckpt.get("arch", "legacy_deconv")) if isinstance(p_ckpt, dict) else "legacy_deconv"
    base_channels = 64
    if "stem.0.weight" in p_state:
        arch = "coord_res_unet"
        if "stages.0.conv1.weight" in p_state:
            base_channels = int(p_state["stages.0.conv1.weight"].shape[0])
    elif "proj.weight" in p_state:
        arch = "legacy_deconv"
        base_channels = int(p_state["proj.weight"].shape[0] // 16)
    probe = SegmentationProbe(
        latent_dim=latent_dim,
        num_classes=num_classes,
        mask_size=mask_size,
        base_channels=base_channels,
        arch=arch,
    ).to(device)
    probe.load_state_dict(p_state, strict=True)
    probe.freeze()
    return probe


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    # Environment & assets
    parser.add_argument("--env", choices=("pusht", "tworoom", "ogbench_cube"), default="pusht")
    parser.add_argument("--tworoom-backend", choices=("auto", "builtin", "swm"), default="auto")
    parser.add_argument("--manifest-path", default="data/pusht_manifests/eval_seed_42.npz")
    parser.add_argument("--scaler-path", default="data/pusht_manifests/action_scaler.json")
    parser.add_argument("--lewm-hf-dir", default="checkpoints/lewm-pusht")
    parser.add_argument("--probe-ckpt", default="checkpoints/pusht_probe_v2.pt")
    parser.add_argument("--audit-dataset", default="outputs/audit_datasets/pusht_audit_100.pt")
    parser.add_argument("--shift-audit-dataset", default=None)
    # Dynamics shift knobs
    parser.add_argument("--block-mass-scale", type=float, default=1.0)
    parser.add_argument("--block-friction-scale", type=float, default=1.0)
    parser.add_argument("--cube-mass-scale", type=float, default=1.0)
    parser.add_argument("--cube-friction-scale", type=float, default=1.0)
    parser.add_argument("--action-gain-scale", type=float, default=1.0)
    # Runtime & planning protocol
    parser.add_argument("--device", default="mps")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-episodes", type=int, default=20)
    parser.add_argument("--max-steps", type=int, default=30)
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--num-samples", type=int, default=200)
    parser.add_argument("--topk", type=int, default=30)
    parser.add_argument("--cem-iters", type=int, default=10)
    parser.add_argument("--var-scale", type=float, default=1.0)
    # Method & shared OpTTA parameters
    parser.add_argument("--method", choices=("optta", "lucid_v3"), default="optta")
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--buffer-size", type=int, default=5)
    parser.add_argument("--rho", type=float, default=1.0)
    parser.add_argument("--schedule", choices=("const", "increasing"), default="increasing")
    parser.add_argument("--schedule-steps", type=int, default=30)
    parser.add_argument("--pool", choices=("all", "elites"), default="all")
    parser.add_argument("--finetune-encoder", action="store_true")
    # Lucid-TTA v3 Module 1: Prequential surprise-gated plasticity & optimism
    parser.add_argument(
        "--use-surprise-gate",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--surprise-ref-loss", type=float, default=0.031)
    parser.add_argument("--surprise-tau", type=float, default=1.25)
    parser.add_argument("--surprise-kappa", type=float, default=4.0)
    parser.add_argument("--surprise-min-scale", type=float, default=0.05)
    # Lucid-TTA v3 Module 2: Uncertainty-aware rehearsal
    parser.add_argument("--epistemic-weight", type=float, default=0.0)
    parser.add_argument("--epistemic-mc-samples", type=int, default=4)
    parser.add_argument("--epistemic-min-surprise", type=float, default=0.5)
    parser.add_argument("--epistemic-sign", type=float, default=-1.0)
    # Lucid-TTA v3 Module 3: Multi-step prioritized episodic replay
    parser.add_argument(
        "--use-multistep-replay",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--replay-horizon", type=int, default=3)
    parser.add_argument("--replay-priority-gamma", type=float, default=1.0)
    # Image corruptions
    parser.add_argument("--corruption", choices=("none", "blur", "dark", "snp"), default="none")
    parser.add_argument("--corruption-level", type=float, default=None)
    # Audit settings
    parser.add_argument("--onpolicy-audit-step", type=int, default=5)
    parser.add_argument("--matched-audit-step", type=int, default=10)
    parser.add_argument("--audit-horizon", type=int, default=5)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--episode-records-path", required=True)
    args = parser.parse_args()

    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    env, fg_classes, wall_class, agent_class = _build_env_and_classes(args)
    world_model = JEPAWorldModel.from_hf_checkpoint(args.lewm_hf_dir, map_location=device).to(
        device
    )
    world_model.eval()
    world_model.requires_grad_(False)

    probe = _load_probe(
        args.probe_ckpt,
        latent_dim=world_model.latent_dim,
        num_classes=env.num_mask_classes,
        mask_size=env.mask_shape,
        device=device,
    )
    audit_ds = AuditDataset.load(args.audit_dataset)
    shift_audit_ds = (
        AuditDataset.load(args.shift_audit_dataset)
        if args.shift_audit_dataset is not None and Path(args.shift_audit_dataset).exists()
        else None
    )
    manifest_npz = np.load(args.manifest_path)
    manifest = {k: manifest_npz[k] for k in manifest_npz.files}

    if args.method == "lucid_v3":
        adapter: OfficialOpTTAAdapter = LucidTTAv3Adapter(
            world_model,
            lr=args.lr,
            steps=args.steps,
            buffer_size=args.buffer_size,
            rho=args.rho,
            schedule=args.schedule,
            schedule_steps=args.schedule_steps,
            pool=args.pool,
            elites=args.topk,
            finetune_encoder=args.finetune_encoder,
            objective_base=2.0,
            use_surprise_gate=args.use_surprise_gate,
            surprise_ref_loss=args.surprise_ref_loss if args.surprise_ref_loss > 0.0 else None,
            surprise_tau=args.surprise_tau,
            surprise_kappa=args.surprise_kappa,
            surprise_min_scale=args.surprise_min_scale,
            epistemic_weight=args.epistemic_weight,
            epistemic_mc_samples=args.epistemic_mc_samples,
            epistemic_min_surprise=args.epistemic_min_surprise,
            epistemic_sign=args.epistemic_sign,
            use_multistep_replay=args.use_multistep_replay,
            replay_horizon=args.replay_horizon,
            replay_priority_gamma=args.replay_priority_gamma,
        )
    else:
        adapter = OfficialOpTTAAdapter(
            world_model,
            lr=args.lr,
            steps=args.steps,
            buffer_size=args.buffer_size,
            rho=args.rho,
            schedule=args.schedule,
            schedule_steps=args.schedule_steps,
            pool=args.pool,
            elites=args.topk,
            finetune_encoder=args.finetune_encoder,
            objective_base=2.0,
        )

    # Static matched-state audit for frozen arms (steps=0)
    static_matched: dict[str, Any] | None = None
    static_shift_matched: dict[str, Any] | None = None
    if args.steps <= 0:
        static_matched = evaluate_audit_dataset(
            world_model=world_model, probe=probe, audit_ds=audit_ds, use_history=True
        )
        print(
            f"[matched audit (static)] base_miou={static_matched['matched_baseline_miou']:.4f} "
            f"miou={static_matched['matched_miou']:.4f} hds={static_matched['matched_hds']:.4f}"
        )
        if shift_audit_ds is not None:
            static_shift_matched = evaluate_audit_dataset(
                world_model=world_model, probe=probe, audit_ds=shift_audit_ds, use_history=True
            )

    records: list[dict[str, Any]] = []
    out_jsonl = Path(args.episode_records_path)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    out_json = Path(args.output_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)

    for ep in range(args.num_episodes):
        adapter.reset()
        ep_seed = (args.seed * 1_000_003 + ep) % (2**31)
        ep_gen = torch.Generator(device=device).manual_seed(ep_seed)
        obs_rng = np.random.default_rng(ep_seed + 7)
        goal_rng = np.random.default_rng(ep_seed + 14)

        out = _reset_episode_from_manifest(env, manifest, ep)
        goal_raw, _ = env.get_goal_observation()
        obs0_np = _corrupt_imagenet_obs(
            out.obs_rgb, args.corruption, args.corruption_level, obs_rng
        )
        goal_np = _corrupt_imagenet_obs(goal_raw, args.corruption, args.corruption_level, goal_rng)
        goal_t = torch.from_numpy(goal_np).to(device)

        obs_buf: list[torch.Tensor] = [torch.from_numpy(obs0_np).to(device)]
        mask_buf: list[torch.Tensor] = [torch.from_numpy(out.gt_instance_mask).to(device)]
        act_buf: list[torch.Tensor] = []
        snapshots: list[list[torch.Tensor]] = []
        delta_norms: list[float] = []
        sat_scores: list[float] = []
        epi_us: list[float] = []
        adapt_recs: list[dict[str, Any]] = []

        next_init: torch.Tensor | None = None
        success = bool(out.info["success"])
        last_info = out.info
        prev_obs = obs_buf[0]

        for step_idx in range(args.max_steps):
            plan_seq, sat_val, epi_u = _solve_cem_optta(
                adapter.cost_model,
                obs_t=prev_obs,
                goal_t=goal_t,
                horizon=args.horizon,
                action_dim=env.action_dim,
                num_samples=args.num_samples,
                topk=args.topk,
                n_steps=args.cem_iters,
                var_scale=args.var_scale,
                init_action=next_init,
                replan_idx=step_idx,
                generator=ep_gen,
                adapter=adapter,
            )
            seg_ctx = adapter.cost_model.last
            sat_scores.append(sat_val)
            if epi_u is not None:
                epi_us.append(epi_u)
            next_init = plan_seq[1:].clone() if args.horizon > 1 else None

            # Snapshot BEFORE stepping / adapting on future outcomes
            snapshots.append(adapter.snapshot_adapted_weights())
            delta_norms.append(adapter.delta_l2_norm())

            act_t = plan_seq[0]
            step_out = env.step(act_t.detach().cpu().numpy())
            cur_np = _corrupt_imagenet_obs(
                step_out.obs_rgb, args.corruption, args.corruption_level, obs_rng
            )
            cur_obs = torch.from_numpy(cur_np).to(device)
            obs_buf.append(cur_obs)
            act_buf.append(act_t.detach())
            mask_buf.append(torch.from_numpy(step_out.gt_instance_mask).to(device))
            success = bool(step_out.info["success"])
            last_info = step_out.info

            # Official OpTTAPolicy adaptation cadence: close segment & adapt
            seg_frames = torch.stack([prev_obs, cur_obs], dim=0).unsqueeze(0)  # (1, 2, C, H, W)
            seg_acts = act_t.detach().view(1, 1, -1)  # (1, 1, A)
            adapter.add_segment(seg_frames, seg_acts)
            adapt_recs.extend(adapter.step(seg_ctx, episode=ep, replan=step_idx))

            prev_obs = cur_obs
            if step_out.info["done"]:
                break

        # 1. Strictly prospective on-policy faithfulness audit
        t_eval = min(args.onpolicy_audit_step, max(0, len(act_buf) - 1))
        h_eval = min(args.audit_horizon, len(act_buf) - t_eval)
        on_b_miou = 0.0
        on_miou = 0.0
        on_dice = 0.0
        on_hds = 0.0
        on_miss = float("nan")
        on_wall_phase = float("nan")
        if h_eval >= 1:
            adapter.load_adapted_weights(snapshots[t_eval])
            with torch.no_grad():
                z0_eval = world_model.encode(obs_buf[t_eval].unsqueeze(0))
                act_eval = torch.stack(act_buf[t_eval : t_eval + h_eval], dim=0).unsqueeze(0)
                z_hat_eval = world_model.rollout(z0_eval, act_eval)[0]
                gt_eval = torch.stack(mask_buf[t_eval + 1 : t_eval + 1 + h_eval], dim=0)
                rep = compute_rollout_faithfulness(
                    probe=probe,
                    z_hat_seq=z_hat_eval,
                    gt_masks_seq=gt_eval,
                    foreground_classes=fg_classes,
                    z_0=z0_eval[0],
                    gt_mask_0=mask_buf[t_eval],
                    wall_class=wall_class,
                    agent_class=agent_class,
                )
            on_b_miou = float(rep.baseline_miou or 0.0)
            on_miou = float(rep.mean_miou)
            on_dice = float(rep.mean_dice)
            on_hds = float(rep.hds)
            on_miss = float(getattr(rep, "missing_object_rate", float("nan")))
            on_wall_phase = float(getattr(rep, "wall_phasing_rate", float("nan")))

        # 2. Matched-state off-policy audit on clean held-out rollouts
        if static_matched is not None:
            matched = static_matched
            shift_matched = static_shift_matched
        else:
            m_idx = min(args.matched_audit_step, len(snapshots) - 1)
            adapter.load_adapted_weights(snapshots[m_idx])
            with torch.no_grad():
                matched = evaluate_audit_dataset(
                    world_model=world_model, probe=probe, audit_ds=audit_ds, use_history=True
                )
                shift_matched = (
                    evaluate_audit_dataset(
                        world_model=world_model,
                        probe=probe,
                        audit_ds=shift_audit_ds,
                        use_history=True,
                    )
                    if shift_audit_ds is not None
                    else None
                )

        def _mean_rec(key: str, _recs: list[dict[str, Any]] = adapt_recs) -> float | None:
            vals = [float(r[key]) for r in _recs if r.get(key) is not None]
            return float(np.mean(vals)) if vals else None

        rec: dict[str, Any] = {
            "seed": args.seed,
            "ep_idx": ep,
            "success": int(success),
            "steps": len(act_buf),
            "sat": float(np.mean(sat_scores)) if sat_scores else 0.0,
            "block_pos_err": float(last_info.get("block_pos_err", float("nan"))),
            "block_angle_err": float(last_info.get("block_angle_err", float("nan"))),
            "delta_norm": float(np.mean(delta_norms)) if delta_norms else 0.0,
            "delta_norm_final": float(delta_norms[-1]) if delta_norms else 0.0,
            "onpolicy_baseline_miou": on_b_miou,
            "onpolicy_miou": on_miou,
            "onpolicy_dice": on_dice,
            "onpolicy_hds": on_hds,
            "onpolicy_rel_hds": on_hds / max(on_b_miou, 1e-6),
            "onpolicy_missing_rate": on_miss,
            "onpolicy_wall_phasing_rate": on_wall_phase,
            "matched_baseline_miou": matched["matched_baseline_miou"],
            "matched_miou": matched["matched_miou"],
            "matched_hds": matched["matched_hds"],
            "matched_rel_hds": matched["matched_rel_hds"],
            "matched_missing_rate": matched["matched_missing_rate"],
            "matched_centroid_err_px": matched["matched_centroid_err_px"],
            "matched_wall_phasing_rate": matched.get("matched_wall_phasing_rate", float("nan")),
            "optta_alpha": _mean_rec("alpha"),
            "optta_n_pred": _mean_rec("n_pred"),
            "optta_n_opt": _mean_rec("n_opt"),
            "optta_rho_eff": _mean_rec("rho_eff"),
            "optta_loss_pred": _mean_rec("loss_pred"),
            "optta_loss_opt": _mean_rec("loss_opt"),
            "optta_post_loss_pred": _mean_rec("post_loss_pred"),
            "lucid_v3_surprise": _mean_rec("surprise"),
            "lucid_v3_lr_eff": _mean_rec("lr_eff"),
            "lucid_v3_rho_eff": _mean_rec("rho_eff"),
            "lucid_v3_epistemic_u": float(np.mean(epi_us)) if epi_us else None,
        }
        if shift_matched is not None:
            rec["shift_matched_baseline_miou"] = shift_matched["matched_baseline_miou"]
            rec["shift_matched_hds"] = shift_matched["matched_hds"]
            rec["shift_matched_centroid_err_px"] = shift_matched["matched_centroid_err_px"]

        records.append(rec)
        print(
            f"[ep {ep + 1:02d}/{args.num_episodes}] success={int(success)} steps={len(act_buf)} "
            f"sat={rec['sat']:.3f} err={rec['block_pos_err']:.1f} "
            f"onHDS={on_hds:.3f} mHDS={rec['matched_hds']:.4f} dnorm={rec['delta_norm_final']:.4f}"
        )

    adapter.reset()

    with out_jsonl.open("w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    def _avg(key: str) -> float | None:
        vals = [float(r[key]) for r in records if r.get(key) is not None and np.isfinite(r[key])]
        return float(np.mean(vals)) if vals else None

    summary: dict[str, Any] = {
        "config": vars(args),
        "eval/success_rate": _avg("success"),
        "eval/mean_steps": _avg("steps"),
        "eval/mean_satisfaction": _avg("sat"),
        "eval/mean_block_pos_err": _avg("block_pos_err"),
        "eval/mean_block_angle_err": _avg("block_angle_err"),
        "eval/mean_delta_norm": _avg("delta_norm"),
        "eval/mean_delta_norm_final": _avg("delta_norm_final"),
        "eval/baseline_miou": _avg("onpolicy_baseline_miou"),
        "eval/mean_miou": _avg("onpolicy_miou"),
        "eval/mean_hds": _avg("onpolicy_hds"),
        "eval/rel_hds": _avg("onpolicy_rel_hds"),
        "eval/mean_missing_rate": _avg("onpolicy_missing_rate"),
        "eval/onpolicy_wall_phasing_rate": _avg("onpolicy_wall_phasing_rate"),
        "eval/matched_baseline_miou": _avg("matched_baseline_miou"),
        "eval/matched_miou": _avg("matched_miou"),
        "eval/matched_hds": _avg("matched_hds"),
        "eval/matched_rel_hds": _avg("matched_rel_hds"),
        "eval/matched_missing_rate": _avg("matched_missing_rate"),
        "eval/matched_centroid_err_px": _avg("matched_centroid_err_px"),
        "eval/matched_wall_phasing_rate": _avg("matched_wall_phasing_rate"),
        "eval/optta_alpha": _avg("optta_alpha"),
        "eval/optta_n_pred": _avg("optta_n_pred"),
        "eval/optta_n_opt": _avg("optta_n_opt"),
        "eval/optta_rho_eff": _avg("optta_rho_eff"),
        "eval/optta_loss_pred": _avg("optta_loss_pred"),
        "eval/optta_loss_opt": _avg("optta_loss_opt"),
        "eval/lucid_v3_surprise": _avg("lucid_v3_surprise"),
        "eval/lucid_v3_lr_eff": _avg("lucid_v3_lr_eff"),
        "eval/lucid_v3_rho_eff": _avg("lucid_v3_rho_eff"),
        "eval/lucid_v3_epistemic_u": _avg("lucid_v3_epistemic_u"),
    }
    if shift_audit_ds is not None:
        summary["eval/shift_matched_hds"] = _avg("shift_matched_hds")
        summary["eval/shift_matched_centroid_err_px"] = _avg("shift_matched_centroid_err_px")

    out_json.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[summary] {summary}")


if __name__ == "__main__":
    main()
