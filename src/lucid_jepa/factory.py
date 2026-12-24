"""Shared Hydra config builders for training and evaluation scripts."""

from __future__ import annotations

from omegaconf import DictConfig, OmegaConf

from lucid_jepa.envs import BaseEnv, DummyMovingObjectEnv
from lucid_jepa.models import JEPAWorldModel, SIGReg, build_dinowm, build_official_lewm
from lucid_jepa.motivation import CompositeSatisfactionScorer
from lucid_jepa.planning import CEMPlanner
from lucid_jepa.probes import SegmentationProbe
from lucid_jepa.steering import (
    ActivationSteerer,
    LatentSteerer,
    LucidTTAAdapter,
    ProbeGuidedOracleAdapter,
    SelectiveWeightAdapter,
)


def build_env(cfg: DictConfig) -> BaseEnv:
    name = str(cfg.env.name)
    if name == "dummy":
        return DummyMovingObjectEnv(
            img_size=int(cfg.env.img_size),
            mask_size=int(cfg.env.mask_size),
            max_steps=int(cfg.env.max_steps),
            step_size=float(cfg.env.step_size),
            success_threshold=float(cfg.env.success_threshold),
        )
    if name == "pusht":
        from lucid_jepa.envs.pusht_env import PushTEnv

        scaler_path = cfg.env.get("action_scaler_path", None)
        color_tint = tuple(float(x) for x in cfg.env.get("color_tint", [1.0, 1.0, 1.0]))
        bg_raw = cfg.env.get("bg_color", None)
        bg_color = tuple(int(x) for x in bg_raw) if bg_raw is not None else None
        return PushTEnv(
            img_size=int(cfg.env.img_size),
            mask_size=int(cfg.env.mask_size),
            action_block=int(cfg.env.action_block),
            max_steps=int(cfg.env.max_steps),
            goal_mode=str(cfg.env.goal_mode),  # type: ignore[arg-type]
            goal_offset_steps=int(cfg.env.goal_offset_steps),
            normalize_imagenet=bool(cfg.env.normalize_imagenet),
            with_target=bool(cfg.env.with_target),
            action_mean=tuple(float(x) for x in cfg.env.action_mean),  # type: ignore[arg-type]
            action_std=tuple(float(x) for x in cfg.env.action_std),  # type: ignore[arg-type]
            action_scaler_path=str(scaler_path) if scaler_path is not None else None,
            success_pos_threshold=float(cfg.env.success_pos_threshold),
            success_angle_threshold=float(cfg.env.success_angle_threshold),
            block_mass_scale=float(cfg.env.get("block_mass_scale", 1.0)),
            block_friction_scale=float(cfg.env.get("block_friction_scale", 1.0)),
            action_gain_scale=float(cfg.env.get("action_gain_scale", 1.0)),
            brightness_scale=float(cfg.env.get("brightness_scale", 1.0)),
            color_tint=color_tint,  # type: ignore[arg-type]
            bg_color=bg_color,  # type: ignore[arg-type]
            num_distractors=int(cfg.env.get("num_distractors", 0)),
        )
    if name == "ogbench_cube":
        from lucid_jepa.envs.ogbench_cube_env import OGBenchCubeEnv

        scaler_path = cfg.env.get("action_scaler_path", None)
        return OGBenchCubeEnv(
            img_size=int(cfg.env.img_size),
            mask_size=int(cfg.env.mask_size),
            action_block=int(cfg.env.action_block),
            max_steps=int(cfg.env.max_steps),
            goal_offset_steps=int(cfg.env.goal_offset_steps),
            normalize_imagenet=bool(cfg.env.normalize_imagenet),
            action_scaler_path=str(scaler_path) if scaler_path is not None else None,
            terminate_at_goal=bool(cfg.env.get("terminate_at_goal", True)),
            camera_name=cfg.env.get("camera_name", None),
            cube_mass_scale=float(cfg.env.get("cube_mass_scale", 1.0)),
            cube_friction_scale=float(cfg.env.get("cube_friction_scale", 1.0)),
            gravity_scale=float(cfg.env.get("gravity_scale", 1.0)),
            action_gain_scale=float(cfg.env.get("action_gain_scale", 1.0)),
            brightness_scale=float(cfg.env.get("brightness_scale", 1.0)),
        )
    if name == "tworoom":
        from lucid_jepa.envs.tworoom_env import TwoRoomEnv

        scaler_path = cfg.env.get("action_scaler_path", None)
        return TwoRoomEnv(
            img_size=int(cfg.env.img_size),
            mask_size=int(cfg.env.mask_size),
            action_block=int(cfg.env.action_block),
            max_steps=int(cfg.env.max_steps),
            goal_offset_steps=int(cfg.env.goal_offset_steps),
            normalize_imagenet=bool(cfg.env.normalize_imagenet),
            action_scaler_path=str(scaler_path) if scaler_path is not None else None,
            success_pos_threshold=float(cfg.env.get("success_pos_threshold", 0.25)),
            backend=str(cfg.env.get("backend", "auto")),  # type: ignore[arg-type]
        )
    if name == "libero":
        from lucid_jepa.envs.libero_env import LIBEROEnv

        scaler_path = cfg.env.get("action_scaler_path", None)
        bddl = cfg.env.get("bddl_file", None)
        return LIBEROEnv(
            bddl_file=str(bddl) if bddl is not None else None,
            benchmark_name=str(cfg.env.get("benchmark_name", "libero_goal")),
            task_id=int(cfg.env.get("task_id", 0)),
            img_size=int(cfg.env.img_size),
            mask_size=int(cfg.env.mask_size),
            action_block=int(cfg.env.action_block),
            max_steps=int(cfg.env.max_steps),
            goal_offset_steps=int(cfg.env.goal_offset_steps),
            normalize_imagenet=bool(cfg.env.normalize_imagenet),
            action_scaler_path=str(scaler_path) if scaler_path is not None else None,
            camera_name=str(cfg.env.get("camera_name", "agentview")),
            num_mask_classes=int(cfg.env.get("num_mask_classes", 3)),
            success_pos_threshold=float(cfg.env.get("success_pos_threshold", 0.04)),
        )
    raise ValueError(
        f"Unsupported env '{name}'. "
        "Supported envs: 'dummy', 'pusht', 'ogbench_cube', 'tworoom', 'libero'."
    )


def build_world_model(cfg: DictConfig, action_dim: int):
    model_cfg = cfg.model
    if str(model_cfg.get("arch", "lewm")) == "dinowm":
        return build_dinowm(
            action_dim=action_dim,
            img_size=int(model_cfg.get("img_size", 224)),
            patch_size=int(model_cfg.get("patch_size", 14)),
            patch_dim=int(model_cfg.get("patch_dim", 64)),
            history_size=int(model_cfg.get("history_size", 3)),
            encoder_depth=int(model_cfg.get("encoder_depth", 2)),
            predictor_depth=int(model_cfg.get("predictor_depth", 2)),
            num_heads=int(model_cfg.get("num_heads", 4)),
            dropout=float(model_cfg.get("dropout", 0.1)),
        )
    history_size = int(model_cfg.history_size)
    embed_dim = int(model_cfg.embed_dim)

    enc_cfg = dict(OmegaConf.to_container(model_cfg.encoder, resolve=True))  # type: ignore[arg-type]
    pred_cfg = dict(OmegaConf.to_container(model_cfg.predictor, resolve=True))  # type: ignore[arg-type]
    act_raw = dict(OmegaConf.to_container(model_cfg.action_encoder, resolve=True))  # type: ignore[arg-type]
    smoothed_dim = act_raw.get("smoothed_dim")
    act_cfg = {
        "input_dim": action_dim,
        "smoothed_dim": action_dim if smoothed_dim is None else int(smoothed_dim),
        "emb_dim": embed_dim,
        "mlp_scale": int(act_raw.get("mlp_scale", 4)),
    }
    proj_cfg = dict(OmegaConf.to_container(model_cfg.projector, resolve=True))  # type: ignore[arg-type]
    pred_proj_cfg = dict(OmegaConf.to_container(model_cfg.pred_proj, resolve=True))  # type: ignore[arg-type]

    lewm = build_official_lewm(
        action_dim=action_dim,
        history_size=history_size,
        embed_dim=embed_dim,
        encoder_cfg=enc_cfg,
        predictor_cfg=pred_cfg,
        action_encoder_cfg=act_cfg,
        projector_cfg=proj_cfg,
        pred_proj_cfg=pred_proj_cfg,
    )
    sigreg = SIGReg(
        knots=int(model_cfg.sigreg_knots),
        num_proj=int(model_cfg.sigreg_num_proj),
    )
    return JEPAWorldModel(
        lewm=lewm,
        latent_dim=embed_dim,
        history_size=history_size,
        sigreg=sigreg,
        sigreg_weight=float(model_cfg.sigreg_weight),
        stop_grad=bool(model_cfg.stop_grad),
    )


def build_scorer(cfg: DictConfig) -> CompositeSatisfactionScorer:
    mot = cfg.motivation
    plaus_mode = str(mot.get("plausibility_mode", "norm_excess"))
    stats_path = mot.get("plausibility_stats_path", None)
    plaus_scorer = None
    if plaus_mode == "empirical" and stats_path is not None:
        from lucid_jepa.motivation.self_satisfaction import EmpiricalPlausibilityScorer

        plaus_scorer = EmpiricalPlausibilityScorer.from_json(str(stats_path))

    return CompositeSatisfactionScorer.from_weights(
        goal_weight=float(mot.goal_weight),
        smoothness_weight=float(mot.smoothness_weight),
        plausibility_weight=float(mot.plausibility_weight),
        gamma=float(mot.gamma),
        plausibility_threshold=float(mot.plausibility_threshold),
        terminal_only=bool(mot.get("terminal_only", False)),
        plausibility_scorer=plaus_scorer,
        smoothness_mode=str(mot.get("smoothness_mode", "l2")),
        smoothness_huber_delta=float(mot.get("smoothness_huber_delta", 1.0)),
        smoothness_trim_k=int(mot.get("smoothness_trim_k", 1)),
    )


def build_steerer(cfg: DictConfig) -> LatentSteerer | None:
    kind = str(cfg.steering.kind)
    if kind == "none":
        return None
    if kind == "weight_adapter":
        return SelectiveWeightAdapter(
            target_modules=tuple(str(m) for m in cfg.steering.target_modules),
            rank=int(cfg.steering.rank),
            alpha=float(cfg.steering.alpha),
            lr=float(cfg.steering.lr),
            weight_decay=float(cfg.steering.weight_decay),
        )
    if kind == "lucid_tta":
        s = cfg.steering
        lookahead_raw = s.get("phys_lookahead_lr", None)
        return LucidTTAAdapter(
            target_modules=tuple(str(m) for m in s.target_modules),
            rank=int(s.rank),
            alpha=float(s.alpha),
            lr=float(s.lr),
            weight_decay=float(s.weight_decay),
            use_grad_conflict_proj=bool(s.get("use_grad_conflict_proj", True)),
            use_replay_breakage_gate=bool(s.get("use_replay_breakage_gate", True)),
            use_rollout_stability_gate=bool(s.get("use_rollout_stability_gate", True)),
            use_adaptive_alpha=bool(s.get("use_adaptive_alpha", True)),
            replay_breakage_tol=float(s.get("replay_breakage_tol", 0.002)),
            backtrack_factor=float(s.get("backtrack_factor", 0.5)),
            max_backtracks=int(s.get("max_backtracks", 3)),
            gamma_u=float(s.get("gamma_u", 5.0)),
            tau_u=float(s.get("tau_u", 0.005)),
            gamma_g=float(s.get("gamma_g", 4.0)),
            ref_loss_weight=float(s.get("ref_loss_weight", 0.5)),
            ref_batch_size=int(s.get("ref_batch_size", 8)),
            multi_step_ep_loss=bool(s.get("multi_step_ep_loss", True)),
            phys_lookahead_lr=float(lookahead_raw) if lookahead_raw is not None else None,
            mc_dropout_weight=float(s.get("mc_dropout_weight", 0.0)),
            mc_dropout_samples=int(s.get("mc_dropout_samples", 4)),
        )
    if kind == "oracle_tta":
        import torch

        s = cfg.steering
        basis_path = s.get("protected_basis_path", None)
        protected_basis = None
        if basis_path is not None:
            payload = torch.load(str(basis_path), map_location="cpu", weights_only=False)
            protected_basis = payload["basis"] if isinstance(payload, dict) else payload
        return ProbeGuidedOracleAdapter(
            target_modules=tuple(str(m) for m in s.target_modules),
            rank=int(s.rank),
            alpha=float(s.alpha),
            lr=float(s.lr),
            weight_decay=float(s.weight_decay),
            protected_basis=protected_basis,
            cons_weight=float(s.get("cons_weight", 0.0)),
            obs_weight=float(s.get("obs_weight", 0.0)),
        )
    if kind == "activation":
        import torch

        basis_path = cfg.steering.get("protected_basis_path", None)
        protected_basis = None
        if basis_path is not None:
            payload = torch.load(str(basis_path), map_location="cpu", weights_only=False)
            protected_basis = payload["basis"] if isinstance(payload, dict) else payload
        return ActivationSteerer(
            strength=float(cfg.steering.strength),
            target_layer=str(cfg.steering.target_layer),
            protected_dims=tuple(int(d) for d in cfg.steering.protected_dims),
            protected_basis=protected_basis,
            step_schedule=str(cfg.steering.get("step_schedule", "constant")),
        )
    raise ValueError(f"Unknown steering kind '{kind}'.")


def build_planner(cfg: DictConfig, action_dim: int) -> CEMPlanner:
    p = cfg.planner
    return CEMPlanner(
        horizon=int(p.horizon),
        action_dim=action_dim,
        num_samples=int(p.num_samples),
        num_elites=int(p.num_elites),
        num_iterations=int(p.num_iterations),
        action_low=float(p.action_low),
        action_high=float(p.action_high),
        init_std=float(p.init_std),
        min_std=float(p.min_std),
        momentum=float(p.momentum),
        warm_start=bool(p.warm_start),
    )


def build_probe(cfg: DictConfig, latent_dim: int, num_classes: int, mask_size: tuple[int, int]):
    pr = cfg.probe
    arch = str(pr.get("arch", "legacy_deconv"))
    grid_raw = pr.get("patch_grid_size", None)
    return SegmentationProbe(
        latent_dim=latent_dim,
        num_classes=num_classes,
        mask_size=mask_size,
        base_channels=int(pr.base_channels),
        arch=arch,
        patch_grid_size=int(grid_raw) if grid_raw is not None else None,
    )
