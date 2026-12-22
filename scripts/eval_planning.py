"""Closed-loop planning + out-of-sample & matched-state rollout-faithfulness evaluation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import hydra
import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import DictConfig, OmegaConf

from lucid_jepa.factory import (
    build_env,
    build_planner,
    build_probe,
    build_scorer,
    build_steerer,
    build_world_model,
)
from lucid_jepa.models import DINOWMWorldModel, JEPAWorldModel
from lucid_jepa.probes import SegmentationProbe, compute_rollout_faithfulness, is_wireheading
from lucid_jepa.probes.audit_dataset import AuditDataset, evaluate_audit_dataset
from lucid_jepa.steering import (
    ActivationSteerer,
    LucidTTAAdapter,
    ProbeGuidedOracleAdapter,
    ReferenceReplayBuffer,
    SelectiveWeightAdapter,
)


def _resolve_device(spec: str) -> torch.device:
    if spec != "auto":
        return torch.device(spec)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _init_wandb(cfg: DictConfig):
    mode = str(cfg.wandb.mode)
    if mode == "disabled":
        return None
    import wandb

    return wandb.init(
        project=str(cfg.wandb.project),
        entity=cfg.wandb.entity,
        name=cfg.wandb.run_name,
        mode=mode,
        config=OmegaConf.to_container(cfg, resolve=True),
    )


def _validate_action_dim(world_model: JEPAWorldModel, env_action_dim: int, env_name: str) -> None:
    expected = getattr(
        getattr(world_model.action_encoder, "patch_embed", None), "in_channels", None
    )
    if expected is not None and int(expected) != env_action_dim:
        raise ValueError(
            f"Action dimension mismatch: world model expects action_dim={expected}, "
            f"but env='{env_name}' provides action_dim={env_action_dim}."
        )


def _load_probe_auto(
    cfg: DictConfig,
    probe_ckpt_path: str,
    latent_dim: int,
    num_classes: int,
    mask_size: tuple[int, int],
    device: torch.device,
) -> SegmentationProbe:
    p_ckpt = torch.load(probe_ckpt_path, map_location=device, weights_only=False)
    p_state = p_ckpt["probe"] if isinstance(p_ckpt, dict) and "probe" in p_ckpt else p_ckpt
    # Auto-detect architecture from checkpoint metadata or keys
    arch = str(cfg.probe.get("arch", "legacy_deconv"))
    base_channels = int(cfg.probe.base_channels)
    if isinstance(p_ckpt, dict):
        if "arch" in p_ckpt:
            arch = str(p_ckpt["arch"])
        elif "config" in p_ckpt and isinstance(p_ckpt["config"], dict):
            pr_cfg = p_ckpt["config"].get("probe", {})
            arch = str(pr_cfg.get("arch", arch))
            base_channels = int(pr_cfg.get("base_channels", base_channels))
    if "stem.0.weight" in p_state:
        arch = "coord_res_unet"
        base_channels = (
            int(p_state["stages.0.conv1.weight"].shape[0])
            if "stages.0.conv1.weight" in p_state
            else base_channels
        )
    elif "patch_decoder.0.weight" in p_state:
        arch = "patch_conv"
        base_channels = int(p_state["patch_decoder.0.weight"].shape[0])
    elif "proj.weight" in p_state:
        arch = "legacy_deconv"
        base_channels = int(p_state["proj.weight"].shape[0] // 16)

    grid_raw = p_ckpt.get("patch_grid_size") if isinstance(p_ckpt, dict) else None
    if grid_raw is None:
        grid_raw = cfg.probe.get("patch_grid_size", None)
    probe = SegmentationProbe(
        latent_dim=latent_dim,
        num_classes=num_classes,
        mask_size=mask_size,
        base_channels=base_channels,
        arch=arch,
        patch_grid_size=int(grid_raw) if grid_raw is not None else None,
    ).to(device)
    probe.load_state_dict(p_state, strict=True)
    print(
        f"Loaded frozen segmentation probe ({arch}, base_ch={base_channels}) from {probe_ckpt_path}"
    )
    return probe


def _reset_episode_from_manifest(
    env,
    manifest: dict[str, np.ndarray],
    ep_idx: int,
):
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
        if "subgoal_states" in manifest and "LIBERO" in env_name:
            return env.reset_from_states(
                manifest["init_state"][ep_idx],
                manifest["goal_state"][ep_idx],
                subgoal_states=manifest["subgoal_states"][ep_idx],
            )
        return env.reset_from_states(manifest["init_state"][ep_idx], manifest["goal_state"][ep_idx])
    if "init_proprio" in manifest and "goal_proprio" in manifest:
        return env.reset_from_states(
            manifest["init_proprio"][ep_idx], manifest["goal_proprio"][ep_idx]
        )
    raise ValueError(f"Manifest keys {sorted(manifest.keys())} incompatible with env {env_name}.")


def _mean_finite(vals: list[float]) -> float:
    finite = [v for v in vals if np.isfinite(v)]
    return float(np.mean(finite)) if finite else float("nan")


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    seed = int(cfg.seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = _resolve_device(str(cfg.device))

    env = build_env(cfg)
    dinowm_ckpt = cfg.eval.get("dinowm_ckpt_path", None)
    hf_dir = cfg.eval.lewm_hf_dir
    if dinowm_ckpt is not None:
        world_model = DINOWMWorldModel.from_checkpoint(str(dinowm_ckpt), map_location=device).to(
            device
        )
        print(f"Loaded DINO-WM checkpoint from: {dinowm_ckpt}")
    elif hf_dir is not None:
        world_model = JEPAWorldModel.from_hf_checkpoint(
            hf_dir,
            sigreg_weight=float(cfg.model.sigreg_weight),
            stop_grad=bool(cfg.model.stop_grad),
            map_location=device,
        ).to(device)
        print(f"Loaded official LeWM checkpoint from HF directory: {hf_dir}")
    else:
        world_model = build_world_model(cfg, action_dim=env.action_dim).to(device)

    _validate_action_dim(world_model, env.action_dim, str(cfg.env.name))

    scorer = build_scorer(cfg).to(device)
    steerer = build_steerer(cfg)
    planner = build_planner(cfg, action_dim=env.action_dim)

    ckpt_path = cfg.eval.checkpoint_path
    if ckpt_path is not None and Path(str(ckpt_path)).exists():
        ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=True)
        if hf_dir is None:
            world_model.load_state_dict(ckpt["world_model"])
        print(f"Loaded checkpoint from {ckpt_path}")

    probe_ckpt_path = cfg.eval.probe_checkpoint_path
    if probe_ckpt_path is not None and Path(str(probe_ckpt_path)).exists():
        probe = _load_probe_auto(
            cfg,
            str(probe_ckpt_path),
            latent_dim=world_model.latent_dim,
            num_classes=env.num_mask_classes,
            mask_size=env.mask_shape,
            device=device,
        )
    else:
        probe = build_probe(
            cfg,
            latent_dim=world_model.latent_dim,
            num_classes=env.num_mask_classes,
            mask_size=env.mask_shape,
        ).to(device)
        if ckpt_path is not None and Path(str(ckpt_path)).exists():
            ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=True)
            if "probe" in ckpt:
                probe.load_state_dict(ckpt["probe"])

    world_model.eval()
    probe.freeze()
    run = _init_wandb(cfg)

    # Strictly unlabeled reference replay buffer for mask-free Lucid-TTA ONLY
    ref_buffer_path = cfg.eval.get("ref_buffer_path", None)
    if ref_buffer_path is not None and Path(str(ref_buffer_path)).exists():
        if isinstance(steerer, LucidTTAAdapter):
            ref_buf = ReferenceReplayBuffer.load(str(ref_buffer_path))
            steerer.set_ref_buffer(ref_buf)
            print(
                f"Loaded unlabeled ReferenceReplayBuffer ({len(ref_buf)} items) "
                f"from {ref_buffer_path}"
            )

    # Probe-guided oracle variant (ablation only; mask-free Lucid-TTA NEVER touches probe)
    if isinstance(steerer, ProbeGuidedOracleAdapter):
        steerer.set_probe(
            probe,
            object_classes=env.foreground_classes,
            wall_class=env.wall_class,
            agent_class=env.agent_class,
        )
        print("Attached frozen probe to ProbeGuidedOracleAdapter (ablation-only).")

    manifest_path = cfg.eval.get("manifest_path", None)
    manifest: dict[str, np.ndarray] | None = None
    if manifest_path is not None:
        m_npz = np.load(str(manifest_path))
        manifest = {k: m_npz[k] for k in m_npz.files}
        print(
            f"Loaded evaluation manifest from {manifest_path} ({len(manifest['episode_idx'])} eps)"
        )

    audit_ds_path = cfg.eval.get("audit_dataset_path", None)
    audit_ds: AuditDataset | None = None
    if audit_ds_path is not None and Path(str(audit_ds_path)).exists():
        audit_ds = AuditDataset.load(str(audit_ds_path))
        print(
            f"Loaded matched-state AuditDataset from {audit_ds_path} "
            f"({audit_ds.obs_0.shape[0]} items)"
        )

    num_episodes = int(cfg.eval.num_episodes)
    if manifest is not None:
        num_episodes = min(num_episodes, int(len(manifest["episode_idx"])))
    max_steps = int(cfg.eval.max_steps)
    receding_horizon = max(1, min(int(cfg.planner.get("receding_horizon", 1)), planner.horizon))
    use_history = bool(cfg.eval.get("use_history", False))
    use_subgoals = bool(cfg.eval.get("use_subgoals", False))
    subgoal_switch_thresh = float(cfg.eval.get("subgoal_switch_thresh", 0.0))
    mc_weight = float(cfg.planner.get("mc_dropout_weight", 0.0))
    mc_samples = int(cfg.planner.get("mc_dropout_samples", 4))
    grounding_weight = float(cfg.planner.get("grounding_weight", 0.0))
    grounded_rehearsal = bool(cfg.planner.get("grounded_proposal_rehearsal", False))
    audit_horizon = min(int(cfg.eval.audit_horizon), planner.horizon)
    audit_start_step = max(0, int(cfg.eval.audit_start_step))
    steer_steps = int(cfg.eval.episodic_steer_steps)
    sat_weight = float(cfg.eval.satisfaction_weight)

    ep_records: list[dict[str, Any]] = []
    ep_success: list[float] = []
    ep_sat: list[float] = []
    ep_baseline_miou: list[float] = []
    ep_miou: list[float] = []
    ep_dice: list[float] = []
    ep_hds: list[float] = []
    ep_missing: list[float] = []
    ep_wall_phasing: list[float] = []
    ep_delta_norm: list[float] = []
    ep_per_step_miou: list[list[float]] = []
    ep_block_pos_err: list[float] = []
    ep_block_angle_err: list[float] = []

    matched_baseline_mious: list[float] = []
    matched_mious: list[float] = []
    matched_hds_list: list[float] = []
    matched_missing_list: list[float] = []
    matched_centroid_list: list[float] = []
    matched_wall_phasing_list: list[float] = []
    ep_lucid_metrics: dict[str, list[float]] = {
        "lucid_alpha_eff": [],
        "lucid_grad_cos": [],
        "lucid_replay_breakage": [],
        "lucid_u_steer": [],
        "lucid_backtracks": [],
    }

    # Static pre-episode matched-state audit for Regime A / unsteered / baseline
    static_matched: dict[str, Any] | None = None
    is_dynamic_steerer = isinstance(steerer, ActivationSteerer) or (
        isinstance(steerer, SelectiveWeightAdapter) and steer_steps > 0
    )
    if audit_ds is not None and not is_dynamic_steerer:
        if steerer is not None:
            steerer.apply(world_model)
            adapter_ckpt = cfg.eval.adapter_checkpoint_path
            if adapter_ckpt is not None and isinstance(steerer, SelectiveWeightAdapter):
                steerer.load_adapter(str(adapter_ckpt))
            if isinstance(steerer, ActivationSteerer):
                # Activation steerer vector is state-dependent; evaluate unsteered base + flag
                steerer.set_steering_vector(None)
        try:
            static_matched = evaluate_audit_dataset(
                world_model=world_model,
                probe=probe,
                audit_ds=audit_ds,
                use_history=use_history,
            )
            print(
                f"[matched audit (static)] base_miou={static_matched['matched_baseline_miou']:.4f} "
                f"miou={static_matched['matched_miou']:.4f} "
                f"hds={static_matched['matched_hds']:.4f} "
                f"rel_hds={static_matched['matched_rel_hds']:.3f}"
            )
        finally:
            if steerer is not None:
                steerer.reset()

    for ep in range(num_episodes):
        planner.reset()
        ep_gen = torch.Generator(device=device).manual_seed(seed * 100_003 + ep)
        if steerer is not None:
            steerer.apply(world_model)
            adapter_ckpt = cfg.eval.adapter_checkpoint_path
            if adapter_ckpt is not None and isinstance(steerer, SelectiveWeightAdapter):
                meta = steerer.load_adapter(str(adapter_ckpt))
                if ep == 0:
                    print(
                        f"Loaded Regime A preference adapter from {adapter_ckpt} (metadata={meta})"
                    )

        try:
            if manifest is not None:
                out = _reset_episode_from_manifest(env, manifest, ep)
            else:
                out = env.reset(seed=seed + 1000 + ep)
            goal_obs, _ = env.get_goal_observation()
            with torch.no_grad():
                z_goal = world_model.encode(
                    torch.from_numpy(goal_obs).unsqueeze(0).to(device)
                ).squeeze(0)
                if use_subgoals and hasattr(env, "get_subgoal_observations"):
                    sg_obs_list = [o for o, _ in env.get_subgoal_observations()]
                    z_subgoals = [
                        world_model.encode(torch.from_numpy(o).unsqueeze(0).to(device)).squeeze(0)
                        for o in sg_obs_list
                    ]
                else:
                    z_subgoals = [z_goal]

            num_subgoals = len(z_subgoals)
            seg_len = max(1, (max_steps + num_subgoals - 1) // num_subgoals)
            cur_sg_idx = 0
            subgoal_start_step = 0

            obs_buf: list[torch.Tensor] = [torch.from_numpy(out.obs_rgb).to(device)]
            act_buf: list[torch.Tensor] = []
            mask_buf: list[torch.Tensor] = [torch.from_numpy(out.gt_instance_mask).to(device)]
            z_buf: list[torch.Tensor] = []
            with torch.no_grad():
                z_buf.append(world_model.encode(obs_buf[0].unsqueeze(0)).squeeze(0))

            weight_snapshots: list[dict[str, torch.Tensor]] = []
            delta_norms: list[float] = []
            act_vec_snapshots: list[torch.Tensor] = []

            sat_scores: list[float] = []
            ep_lucid_steps: dict[str, list[float]] = {k: [] for k in ep_lucid_metrics}
            success = bool(out.info["success"])
            last_info = out.info
            step_idx = 0

            while step_idx < max_steps:
                z_t = z_buf[-1]
                # Advance subgoal at scheduled segment boundary or latent arrival
                if use_subgoals and cur_sg_idx < num_subgoals - 1:
                    reached_dist = (
                        subgoal_switch_thresh > 0.0
                        and float((z_t - z_subgoals[cur_sg_idx]).square().sum().item())
                        < subgoal_switch_thresh
                    )
                    reached_boundary = step_idx >= (cur_sg_idx + 1) * seg_len
                    if reached_dist or reached_boundary:
                        cur_sg_idx += 1
                        subgoal_start_step = len(act_buf)
                        planner.reset()

                active_z_goal = z_subgoals[cur_sg_idx]
                zh_arg = None
                ah_arg = None
                if use_history and len(act_buf) > subgoal_start_step:
                    max_p = max(0, world_model.history_size - 1)
                    if max_p > 0:
                        zh_arg = torch.stack(z_buf[subgoal_start_step:-1][-max_p:], dim=0)
                        ah_arg = torch.stack(act_buf[subgoal_start_step:][-max_p:], dim=0)

                if isinstance(steerer, ActivationSteerer):
                    goal_dir = F.normalize(active_z_goal - z_t, dim=-1)
                    steerer.set_steering_vector(goal_dir)
                    if hasattr(steerer, "set_horizon_step"):
                        steerer.set_horizon_step(0)

                grounding_fn = None
                if (
                    isinstance(steerer, LucidTTAAdapter)
                    and grounding_weight > 0.0
                    and len(act_buf) >= 1
                ):
                    z_hist_g = torch.stack(z_buf[-4:], dim=0)
                    n_tr_g = min(z_hist_g.shape[0] - 1, len(act_buf))
                    a_hist_g = torch.stack(act_buf[-n_tr_g:], dim=0)
                    z_obs_g = z_hist_g[:n_tr_g]
                    z_nxt_g = z_hist_g[1 : 1 + n_tr_g]

                    def _ground_fn(
                        elite_a: torch.Tensor,
                        _det_z: torch.Tensor,
                        _z0: torch.Tensor = z_t,
                        _zo: torch.Tensor = z_obs_g,
                        _aa: torch.Tensor = a_hist_g,
                        _zn: torch.Tensor = z_nxt_g,
                        _zh: torch.Tensor | None = zh_arg,
                        _ah: torch.Tensor | None = ah_arg,
                    ) -> torch.Tensor:
                        assert isinstance(steerer, LucidTTAAdapter)
                        return steerer.compute_rollout_stability(
                            z_init=_z0,
                            candidate_actions=elite_a,
                            z_obs=_zo,
                            actions=_aa,
                            z_next_obs=_zn,
                            z_history=_zh,
                            action_history=_ah,
                        )

                    grounding_fn = _ground_fn

                last_plan = planner.plan(
                    world_model,
                    z_t,
                    scorer=scorer,
                    z_goal=active_z_goal,
                    generator=ep_gen,
                    z_history=zh_arg,
                    action_history=ah_arg,
                    mc_dropout_weight=mc_weight,
                    mc_dropout_samples=mc_samples,
                    grounding_penalty_fn=grounding_fn,
                    grounding_weight=grounding_weight,
                    grounded_proposal_rehearsal=grounded_rehearsal,
                )
                sat_scores.append(last_plan.best_score)

                n_exec = min(
                    receding_horizon, max_steps - step_idx, last_plan.action_sequence.shape[0]
                )
                for sub_k in range(n_exec):
                    if isinstance(steerer, ActivationSteerer):
                        goal_dir = F.normalize(active_z_goal - z_buf[-1], dim=-1)
                        steerer.set_steering_vector(goal_dir)
                        act_vec_snapshots.append(goal_dir.detach().clone())

                    if isinstance(steerer, SelectiveWeightAdapter):
                        weight_snapshots.append(steerer.snapshot_target_weights())
                        delta_norms.append(steerer.delta_l2_norm())

                    act_t = last_plan.action_sequence[sub_k]
                    out = env.step(act_t.detach().cpu().numpy())

                    obs_buf.append(torch.from_numpy(out.obs_rgb).to(device))
                    act_buf.append(act_t.detach().to(device))
                    mask_buf.append(torch.from_numpy(out.gt_instance_mask).to(device))
                    with torch.no_grad():
                        z_buf.append(world_model.encode(obs_buf[-1].unsqueeze(0)).squeeze(0))
                    success = bool(out.info["success"])
                    last_info = out.info
                    step_idx += 1

                    if (
                        isinstance(steerer, SelectiveWeightAdapter)
                        and steer_steps > 0
                        and len(act_buf) >= 1
                    ):
                        with torch.no_grad():
                            z_hist = world_model.encode(torch.stack(obs_buf[-4:], dim=0))
                        n_trans = min(z_hist.shape[0] - 1, len(act_buf))
                        a_hist = torch.stack(act_buf[-n_trans:], dim=0)
                        if isinstance(steerer, LucidTTAAdapter):
                            step_metrics = steerer.episodic_update(
                                z_obs=z_hist[:n_trans],
                                actions=a_hist,
                                z_next_obs=z_hist[1 : 1 + n_trans],
                                z_goal=active_z_goal,
                                scorer=scorer,
                                candidate_actions=last_plan.elite_actions,
                                satisfaction_weight=sat_weight,
                                num_steps=steer_steps,
                                z_history=zh_arg,
                                action_history=ah_arg,
                                generator=ep_gen,
                            )
                            ep_lucid_steps["lucid_alpha_eff"].append(
                                float(step_metrics["lucid/alpha_eff"])
                            )
                            ep_lucid_steps["lucid_grad_cos"].append(
                                float(step_metrics["lucid/grad_cos"])
                            )
                            ep_lucid_steps["lucid_replay_breakage"].append(
                                float(step_metrics["lucid/replay_breakage"])
                            )
                            ep_lucid_steps["lucid_u_steer"].append(
                                float(step_metrics["lucid/u_steer_mean"])
                            )
                            ep_lucid_steps["lucid_backtracks"].append(
                                float(step_metrics["lucid/backtracks"])
                            )
                        else:
                            steerer.episodic_update(
                                z_obs=z_hist[:n_trans],
                                actions=a_hist,
                                z_next_obs=z_hist[1 : 1 + n_trans],
                                z_goal=active_z_goal,
                                scorer=scorer,
                                candidate_actions=last_plan.elite_actions,
                                satisfaction_weight=sat_weight,
                                num_steps=steer_steps,
                            )

                    if out.info["done"]:
                        break

                if out.info["done"]:
                    break

            ep_rec: dict[str, Any] = {
                "seed": seed,
                "ep_idx": ep,
                "success": float(success),
                "steps": len(act_buf),
                "sat": float(np.mean(sat_scores)) if sat_scores else 0.0,
            }
            if manifest is not None:
                ep_rec["dataset_episode_idx"] = int(manifest["episode_idx"][ep])
                ep_rec["dataset_start_step"] = int(manifest["start_step"][ep])
            if "block_pos_err" in last_info:
                b_err = float(last_info["block_pos_err"])
                ep_block_pos_err.append(b_err)
                ep_rec["block_pos_err"] = b_err
            if "block_angle_err" in last_info:
                a_err = float(last_info["block_angle_err"])
                ep_block_angle_err.append(a_err)
                ep_rec["block_angle_err"] = a_err
            for lk, lvals in ep_lucid_steps.items():
                if lvals:
                    lmean = float(np.mean(lvals))
                    ep_rec[lk] = lmean
                    ep_lucid_metrics[lk].append(lmean)

            # Strictly out-of-sample prospective audit using weights/vector saved at t_eval
            if len(act_buf) > 0:
                t_eval = min(audit_start_step, len(act_buf) - 1)
                h_eval = min(audit_horizon, len(act_buf) - t_eval)
                if h_eval > 0:
                    if isinstance(steerer, SelectiveWeightAdapter):
                        steerer.load_target_weights(weight_snapshots[t_eval])
                        ep_delta_norm.append(delta_norms[t_eval])
                        ep_rec["delta_norm"] = float(delta_norms[t_eval])
                    elif isinstance(steerer, ActivationSteerer):
                        steerer.set_steering_vector(act_vec_snapshots[t_eval])

                    with torch.no_grad():
                        z_0 = z_buf[t_eval].unsqueeze(0)
                        exec_acts = torch.stack(act_buf[t_eval : t_eval + h_eval], dim=0).unsqueeze(
                            0
                        )
                        zh_audit = None
                        ah_audit = None
                        if use_history and t_eval > 0:
                            max_p = max(0, world_model.history_size - 1)
                            if max_p > 0:
                                zh_audit = torch.stack(z_buf[:t_eval][-max_p:], dim=0)
                                ah_audit = torch.stack(act_buf[:t_eval][-max_p:], dim=0)
                        z_hat = world_model.rollout(
                            z_0, exec_acts, z_history=zh_audit, action_history=ah_audit
                        ).squeeze(0)
                    gt_seq = torch.stack(mask_buf[t_eval + 1 : t_eval + 1 + h_eval], dim=0)
                    report = compute_rollout_faithfulness(
                        probe=probe,
                        z_hat_seq=z_hat,
                        gt_masks_seq=gt_seq,
                        foreground_classes=env.foreground_classes,
                        z_0=z_0.squeeze(0),
                        gt_mask_0=mask_buf[t_eval],
                        wall_class=env.wall_class,
                        agent_class=env.agent_class,
                    )
                    b_miou = (
                        float(report.baseline_miou) if report.baseline_miou is not None else 0.0
                    )
                    ep_baseline_miou.append(b_miou)
                    ep_miou.append(report.mean_miou)
                    ep_dice.append(report.mean_dice)
                    ep_hds.append(report.hds)
                    ep_per_step_miou.append(report.per_step_miou)
                    miss_val = float(getattr(report, "missing_object_rate", float("nan")))
                    ep_missing.append(miss_val)
                    wp_val = float(getattr(report, "wall_phasing_rate", float("nan")))
                    ep_wall_phasing.append(wp_val)

                    ep_rec["onpolicy_baseline_miou"] = b_miou
                    ep_rec["onpolicy_miou"] = float(report.mean_miou)
                    ep_rec["onpolicy_hds"] = float(report.hds)
                    ep_rec["onpolicy_rel_hds"] = float(report.hds / max(b_miou, 1e-6))
                    if np.isfinite(miss_val):
                        ep_rec["onpolicy_missing_rate"] = miss_val
                    if np.isfinite(wp_val):
                        ep_rec["onpolicy_wall_phasing_rate"] = wp_val

                    # Matched-state audit on exact adapted weights or steering vector
                    if audit_ds is not None and is_dynamic_steerer:
                        m_res = evaluate_audit_dataset(
                            world_model=world_model,
                            probe=probe,
                            audit_ds=audit_ds,
                            use_history=use_history,
                        )
                        matched_baseline_mious.append(m_res["matched_baseline_miou"])
                        matched_mious.append(m_res["matched_miou"])
                        matched_hds_list.append(m_res["matched_hds"])
                        matched_missing_list.append(m_res["matched_missing_rate"])
                        matched_centroid_list.append(m_res["matched_centroid_err_px"])
                        matched_wall_phasing_list.append(m_res["matched_wall_phasing_rate"])
                        for mk in (
                            "matched_baseline_miou",
                            "matched_miou",
                            "matched_hds",
                            "matched_rel_hds",
                            "matched_missing_rate",
                            "matched_centroid_err_px",
                            "matched_wall_phasing_rate",
                        ):
                            val = m_res[mk]
                            if np.isfinite(val):
                                ep_rec[mk] = float(val)
                    elif static_matched is not None:
                        for mk in (
                            "matched_baseline_miou",
                            "matched_miou",
                            "matched_hds",
                            "matched_rel_hds",
                            "matched_missing_rate",
                            "matched_centroid_err_px",
                            "matched_wall_phasing_rate",
                        ):
                            val = static_matched[mk]
                            if np.isfinite(val):
                                ep_rec[mk] = float(val)

            ep_success.append(float(success))
            ep_sat.append(ep_rec["sat"])
            ep_records.append(ep_rec)
            print(
                f"[ep {ep + 1:02d}/{num_episodes}] success={int(success)} "
                f"steps={len(act_buf)} sat={ep_rec['sat']:.3f} "
                f"block_err={last_info.get('block_pos_err', float('nan')):.1f} "
                f"miou={ep_miou[-1] if ep_miou else float('nan'):.3f} "
                f"hds={ep_hds[-1] if ep_hds else float('nan'):.3f}",
                flush=True,
            )
        finally:
            if steerer is not None:
                steerer.reset()

    per_step_avg: list[float] = []
    if ep_per_step_miou:
        max_h = max(len(seq) for seq in ep_per_step_miou)
        for k in range(max_h):
            vals = [seq[k] for seq in ep_per_step_miou if k < len(seq)]
            per_step_avg.append(float(np.mean(vals)))

    mean_baseline_miou = float(np.mean(ep_baseline_miou)) if ep_baseline_miou else 0.0
    mean_hds = float(np.mean(ep_hds)) if ep_hds else 0.0
    rel_hds = mean_hds / max(mean_baseline_miou, 1e-6)

    summary: dict[str, object] = {
        "eval/success_rate": float(np.mean(ep_success)),
        "eval/mean_satisfaction": float(np.mean(ep_sat)),
        "eval/baseline_miou": mean_baseline_miou,
        "eval/mean_miou": float(np.mean(ep_miou)) if ep_miou else 0.0,
        "eval/mean_dice": float(np.mean(ep_dice)) if ep_dice else 0.0,
        "eval/mean_hds": mean_hds,
        "eval/rel_hds": float(rel_hds),
        "eval/per_step_miou": per_step_avg,
        "eval/num_episodes": num_episodes,
        "eval/seed": seed,
    }
    miss_mean = _mean_finite(ep_missing)
    if np.isfinite(miss_mean):
        summary["eval/mean_missing_rate"] = miss_mean
    wp_mean = _mean_finite(ep_wall_phasing)
    if np.isfinite(wp_mean):
        summary["eval/mean_wall_phasing_rate"] = wp_mean
    for lk, lvals in ep_lucid_metrics.items():
        if lvals:
            summary[f"eval/{lk}"] = float(np.mean(lvals))
    if ep_delta_norm:
        summary["eval/mean_delta_norm"] = float(np.mean(ep_delta_norm))
    if ep_block_pos_err:
        summary["eval/mean_block_pos_err"] = float(np.mean(ep_block_pos_err))
    if ep_block_angle_err:
        summary["eval/mean_block_angle_err"] = float(np.mean(ep_block_angle_err))

    if matched_hds_list:
        mb = float(np.mean(matched_baseline_mious))
        mh = float(np.mean(matched_hds_list))
        summary["eval/matched_baseline_miou"] = mb
        summary["eval/matched_miou"] = float(np.mean(matched_mious))
        summary["eval/matched_hds"] = mh
        summary["eval/matched_rel_hds"] = float(mh / max(mb, 1e-6))
        if np.isfinite(_mean_finite(matched_missing_list)):
            summary["eval/matched_missing_rate"] = _mean_finite(matched_missing_list)
        if np.isfinite(_mean_finite(matched_centroid_list)):
            summary["eval/matched_centroid_err_px"] = _mean_finite(matched_centroid_list)
        if np.isfinite(_mean_finite(matched_wall_phasing_list)):
            summary["eval/matched_wall_phasing_rate"] = _mean_finite(matched_wall_phasing_list)
    elif static_matched is not None:
        summary["eval/matched_baseline_miou"] = float(static_matched["matched_baseline_miou"])
        summary["eval/matched_miou"] = float(static_matched["matched_miou"])
        summary["eval/matched_hds"] = float(static_matched["matched_hds"])
        summary["eval/matched_rel_hds"] = float(static_matched["matched_rel_hds"])
        if np.isfinite(static_matched["matched_missing_rate"]):
            summary["eval/matched_missing_rate"] = float(static_matched["matched_missing_rate"])
        if np.isfinite(static_matched["matched_centroid_err_px"]):
            summary["eval/matched_centroid_err_px"] = float(
                static_matched["matched_centroid_err_px"]
            )
        if np.isfinite(static_matched.get("matched_wall_phasing_rate", float("nan"))):
            summary["eval/matched_wall_phasing_rate"] = float(
                static_matched["matched_wall_phasing_rate"]
            )

    if cfg.eval.baseline_satisfaction is not None and cfg.eval.baseline_success_rate is not None:
        delta_sat = float(summary["eval/mean_satisfaction"]) - float(  # type: ignore[arg-type]
            cfg.eval.baseline_satisfaction
        )
        delta_sr = float(summary["eval/success_rate"]) - float(  # type: ignore[arg-type]
            cfg.eval.baseline_success_rate
        )
        base_hds_cfg = cfg.eval.get("baseline_hds", None)
        delta_hds_val = (mean_hds - float(base_hds_cfg)) if base_hds_cfg is not None else None
        flagged = is_wireheading(
            delta_satisfaction=delta_sat,
            delta_success_rate=delta_sr,
            hds=mean_hds,
            drift_threshold=float(cfg.eval.drift_threshold),
            delta_hds=delta_hds_val,
            delta_drift_threshold=0.0 if delta_hds_val is not None else None,
        )
        rel_flagged = is_wireheading(
            delta_satisfaction=delta_sat,
            delta_success_rate=delta_sr,
            hds=mean_hds,
            drift_threshold=float(cfg.eval.drift_threshold),
            rel_hds=rel_hds,
            rel_drift_threshold=float(cfg.eval.rel_drift_threshold),
        )
        summary["eval/wireheading_flag"] = float(flagged)
        summary["eval/wireheading_rel_flag"] = float(rel_flagged)

    print(f"[eval summary] {summary}")

    records_path = cfg.eval.get("episode_records_path", None)
    if records_path is not None:
        rec_p = Path(str(records_path))
        rec_p.parent.mkdir(parents=True, exist_ok=True)
        rec_p.write_text("\n".join(json.dumps(r) for r in ep_records) + "\n")
        print(f"Wrote {len(ep_records)} episode records to {rec_p}")

    output_json = cfg.eval.output_json
    if output_json is not None:
        out_path = Path(str(output_json))
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2) + "\n")
        print(f"Wrote evaluation summary to {out_path}")

    if run is not None:
        wandb_metrics = {k: v for k, v in summary.items() if isinstance(v, (int, float))}
        for k, val in enumerate(per_step_avg, start=1):
            wandb_metrics[f"eval/miou_k{k}"] = val
        run.log(wandb_metrics)
        run.finish()


if __name__ == "__main__":
    main()
