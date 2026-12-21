"""Shared Hydra config builders for training and evaluation scripts."""

from __future__ import annotations

from omegaconf import DictConfig, OmegaConf

from lucid_jepa.envs import BaseEnv, DummyMovingObjectEnv
from lucid_jepa.models import JEPAWorldModel, SIGReg, build_official_lewm
from lucid_jepa.motivation import CompositeSatisfactionScorer
from lucid_jepa.planning import CEMPlanner
from lucid_jepa.probes import SegmentationProbe
from lucid_jepa.steering import ActivationSteerer, LatentSteerer, SelectiveWeightAdapter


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
        )
    raise ValueError(f"Unsupported env '{name}'. Supported envs: 'dummy', 'pusht', 'ogbench_cube'.")


def build_world_model(cfg: DictConfig, action_dim: int) -> JEPAWorldModel:
    model_cfg = cfg.model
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
    return SegmentationProbe(
        latent_dim=latent_dim,
        num_classes=num_classes,
        mask_size=mask_size,
        base_channels=int(pr.base_channels),
        arch=arch,
    )
