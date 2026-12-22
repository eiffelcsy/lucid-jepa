"""Train and validate a frozen-backbone SegmentationProbe (v1 or v2) on real latents.

Supports re-rendering exact ground-truth masks from disjoint dataset manifests
(``data/pusht_manifests`` or ``data/cube_manifests``), optional simulator
interaction rollouts, disk caching of encoded ``(z, mask)`` tensors, AdamW +
cosine LR scheduling, and empirical latent stats export for
``EmpiricalPlausibilityScorer``.
"""

from __future__ import annotations

from pathlib import Path

import hydra
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf

from lucid_jepa.factory import build_env, build_probe, build_world_model
from lucid_jepa.models import JEPAWorldModel
from lucid_jepa.motivation import EmpiricalPlausibilityScorer


def _resolve_device(spec: str) -> torch.device:
    if spec != "auto":
        return torch.device(spec)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _collect_sim_frames(
    env,
    num_episodes: int,
    steps_per_episode: int,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    rng = np.random.default_rng(seed)
    obs_list: list[np.ndarray] = []
    mask_list: list[np.ndarray] = []

    for ep in range(num_episodes):
        out = env.reset(seed=seed + ep)
        obs_list.append(out.obs_rgb)
        mask_list.append(out.gt_instance_mask)
        for _ in range(steps_per_episode):
            if hasattr(env, "sample_interaction_action"):
                action = env.sample_interaction_action(rng)
            else:
                action = rng.uniform(-1.0, 1.0, size=(env.action_dim,)).astype(np.float32)
            out = env.step(action)
            obs_list.append(out.obs_rgb)
            mask_list.append(out.gt_instance_mask)

    return (
        torch.from_numpy(np.stack(obs_list, axis=0)),
        torch.from_numpy(np.stack(mask_list, axis=0)),
    )


@torch.no_grad()
def _encode_and_render_manifest(
    env,
    world_model: JEPAWorldModel,
    npz_path: Path,
    max_frames: int,
    batch_size: int,
    device: torch.device,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Re-render real RGB + GT mask frames from manifest states and encode in batches."""
    data = np.load(npz_path)
    keys = set(data.files)
    n_total = len(data["episode_idx"])
    rng = np.random.default_rng(seed)
    if n_total > max_frames:
        indices = np.sort(rng.choice(n_total, size=max_frames, replace=False))
    else:
        indices = np.arange(n_total, dtype=np.int64)

    env_name = type(env).__name__
    is_cube = "OGBenchCube" in env_name and "qpos" in keys and "qvel" in keys
    is_pusht = "PushT" in env_name
    if is_pusht:
        env._setup_space()
        env._goal_state = np.array(
            [256.0, 400.0, 256.0, 256.0, float(np.pi / 4.0), 0.0, 0.0], dtype=np.float64
        )
    state_col = "state" if "state" in keys else ("proprio" if "proprio" in keys else None)

    z_chunks: list[torch.Tensor] = []
    mask_chunks: list[torch.Tensor] = []
    obs_batch: list[np.ndarray] = []
    mask_batch: list[np.ndarray] = []

    for count, idx in enumerate(indices.tolist(), start=1):
        if is_cube:
            qpos = data["qpos"][idx]
            qvel = data["qvel"][idx]
            bpos_key = (
                "privileged_block_0_pos"
                if "privileged_block_0_pos" in keys
                else ("block_pos" if "block_pos" in keys else None)
            )
            bquat_key = (
                "privileged_block_0_quat"
                if "privileged_block_0_quat" in keys
                else ("block_quat" if "block_quat" in keys else None)
            )
            bpos = data[bpos_key][idx] if bpos_key is not None else None
            bquat = data[bquat_key][idx] if bquat_key is not None else None
            out = env.reset_from_states(qpos, qvel, bpos, bquat)
            obs_batch.append(out.obs_rgb)
            mask_batch.append(out.gt_instance_mask)
        elif is_pusht:
            env._set_state(data["state"][idx])
            obs_batch.append(env._render_rgb())
            mask_batch.append(env._render_mask())
        elif state_col is not None and hasattr(env, "reset_from_states"):
            st = data[state_col][idx]
            out = env.reset_from_states(st, st)
            obs_batch.append(out.obs_rgb)
            mask_batch.append(out.gt_instance_mask)
        else:
            raise ValueError(
                f"Manifest {npz_path} keys {sorted(keys)} incompatible with env {env_name}."
            )

        if len(obs_batch) >= batch_size or count == len(indices):
            obs_t = torch.from_numpy(np.stack(obs_batch, axis=0)).to(device)
            z_chunks.append(world_model.encode(obs_t).cpu())
            mask_chunks.append(torch.from_numpy(np.stack(mask_batch, axis=0)))
            obs_batch.clear()
            mask_batch.clear()
        if count % 2000 == 0 or count == len(indices):
            print(f"  encoded {count}/{len(indices)} frames from {npz_path.name}", flush=True)

    return torch.cat(z_chunks, dim=0), torch.cat(mask_chunks, dim=0)


@torch.no_grad()
def _encode_in_batches(
    world_model: JEPAWorldModel,
    obs: torch.Tensor,
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    latents: list[torch.Tensor] = []
    for start in range(0, obs.shape[0], batch_size):
        batch = obs[start : start + batch_size].to(device)
        latents.append(world_model.encode(batch).cpu())
    return torch.cat(latents, dim=0)


@torch.no_grad()
def _eval_mask_metrics(
    probe,
    z: torch.Tensor,
    gt_masks: torch.Tensor,
    foreground_classes: tuple[int, ...],
    batch_size: int,
    device: torch.device,
) -> tuple[float, dict[int, float], dict[int, float], float]:
    probe.eval()
    inter_sum = {c: 0.0 for c in foreground_classes}
    union_sum = {c: 0.0 for c in foreground_classes}
    centroid_errs: dict[int, list[float]] = {c: [] for c in foreground_classes}
    missing = 0
    present = 0

    for start in range(0, z.shape[0], batch_size):
        zb = z[start : start + batch_size].to(device)
        gtb = gt_masks[start : start + batch_size]
        predb = probe.predict_masks(zb).cpu()
        for c in foreground_classes:
            pred_c = predb == c
            gt_c = gtb == c
            inter_sum[c] += float((pred_c & gt_c).sum().item())
            union_sum[c] += float((pred_c | gt_c).sum().item())

            for i in range(gt_c.shape[0]):
                if bool(gt_c[i].any().item()):
                    present += 1
                    if not bool(pred_c[i].any().item()):
                        missing += 1
                    else:
                        g_coords = torch.nonzero(gt_c[i], as_tuple=False).float().mean(dim=0)
                        p_coords = torch.nonzero(pred_c[i], as_tuple=False).float().mean(dim=0)
                        centroid_errs[c].append(float(torch.norm(g_coords - p_coords).item()))

    per_class = {
        c: (inter_sum[c] / union_sum[c] if union_sum[c] > 0 else 0.0) for c in foreground_classes
    }
    per_class_cent = {
        c: (float(np.mean(errs)) if errs else float("nan")) for c, errs in centroid_errs.items()
    }
    mean_iou = float(np.mean(list(per_class.values()))) if per_class else 0.0
    miss_rate = float(missing / present) if present > 0 else 0.0
    return mean_iou, per_class, per_class_cent, miss_rate


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    torch.manual_seed(int(cfg.seed))
    np.random.seed(int(cfg.seed))
    device = _resolve_device(str(cfg.device))

    env = build_env(cfg)
    hf_dir = cfg.eval.lewm_hf_dir
    if hf_dir is not None:
        world_model = JEPAWorldModel.from_hf_checkpoint(
            hf_dir,
            sigreg_weight=float(cfg.model.sigreg_weight),
            stop_grad=bool(cfg.model.stop_grad),
            map_location=device,
        ).to(device)
        print(f"Loaded frozen LeWM encoder from HF directory: {hf_dir}")
    else:
        world_model = build_world_model(cfg, action_dim=env.action_dim).to(device)
        ckpt_path = cfg.eval.checkpoint_path
        if ckpt_path is not None and Path(str(ckpt_path)).exists():
            ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=True)
            world_model.load_state_dict(ckpt["world_model"])
            print(f"Loaded frozen world model from {ckpt_path}")

    world_model.eval()
    for p in world_model.parameters():
        p.requires_grad_(False)

    pt_cfg = cfg.probe_train
    batch_size = int(pt_cfg.batch_size)
    epochs = int(pt_cfg.epochs)
    dice_weight = float(pt_cfg.dice_weight)
    focal_gamma = float(pt_cfg.get("focal_gamma", 0.0))
    manifest_dir = pt_cfg.get("manifest_dir", None)
    cache_path = pt_cfg.get("cache_path", None)
    stats_out = pt_cfg.get("stats_save_path", None)

    if cache_path is not None and Path(str(cache_path)).is_file():
        print(f"Loading cached encoded latents & masks from {cache_path} ...")
        cached = torch.load(str(cache_path), map_location="cpu", weights_only=False)
        z_train = cached["z_train"]
        train_masks = cached["train_masks"]
        z_val = cached["z_val"]
        val_masks = cached["val_masks"]
    elif manifest_dir is not None:
        m_dir = Path(str(manifest_dir))
        max_tr = int(pt_cfg.get("max_train_frames", 16000))
        max_va = int(pt_cfg.get("max_val_frames", 3000))
        print(f"Rendering & encoding train/val frames from manifest {m_dir} ...")
        z_train, train_masks = _encode_and_render_manifest(
            env, world_model, m_dir / "train_episodes.npz", max_tr, 64, device, int(cfg.seed)
        )
        z_val, val_masks = _encode_and_render_manifest(
            env, world_model, m_dir / "val_episodes.npz", max_va, 64, device, int(cfg.seed) + 1
        )
        sim_aug = int(pt_cfg.get("sim_aug_episodes", 0))
        if sim_aug > 0:
            print(f"Augmenting with {sim_aug} simulator interaction episodes ...")
            aug_obs, aug_masks = _collect_sim_frames(
                env, sim_aug, int(pt_cfg.steps_per_episode), seed=int(cfg.seed) + 50_000
            )
            z_aug = _encode_in_batches(world_model, aug_obs, batch_size=64, device=device)
            z_train = torch.cat([z_train, z_aug], dim=0)
            train_masks = torch.cat([train_masks, aug_masks], dim=0)
        if cache_path is not None:
            cp = Path(str(cache_path))
            cp.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "z_train": z_train,
                    "train_masks": train_masks,
                    "z_val": z_val,
                    "val_masks": val_masks,
                },
                cp,
            )
            print(f"Cached encoded latents & masks to {cp}")
    else:
        n_train = int(pt_cfg.num_train_episodes)
        n_val = int(pt_cfg.num_val_episodes)
        steps_ep = int(pt_cfg.steps_per_episode)
        print(f"Collecting train ({n_train} ep) and val ({n_val} ep) frames...")
        train_obs, train_masks = _collect_sim_frames(env, n_train, steps_ep, seed=int(cfg.seed))
        val_obs, val_masks = _collect_sim_frames(env, n_val, steps_ep, seed=int(cfg.seed) + 10_000)
        print(f"Encoding {train_obs.shape[0]} train and {val_obs.shape[0]} val real frames...")
        z_train = _encode_in_batches(world_model, train_obs, batch_size=32, device=device)
        z_val = _encode_in_batches(world_model, val_obs, batch_size=32, device=device)

    print(f"Train samples: {z_train.shape[0]} | Val samples: {z_val.shape[0]}")

    if stats_out is not None:
        emp = EmpiricalPlausibilityScorer.fit(z_train, quantile=0.95)
        emp.to_json(str(stats_out), extra={"num_samples": int(z_train.shape[0])})
        print(f"Saved EmpiricalPlausibilityScorer stats (q95={emp.threshold:.4f}) -> {stats_out}")

    probe = build_probe(
        cfg,
        latent_dim=world_model.latent_dim,
        num_classes=env.num_mask_classes,
        mask_size=env.mask_shape,
    ).to(device)
    print(f"Probe arch={probe.arch}, params={sum(p.numel() for p in probe.parameters()):,}")

    optimizer = torch.optim.AdamW(probe.parameters(), lr=float(pt_cfg.lr), weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    best_val_miou = -1.0
    best_per_class: dict[int, float] = {}
    best_cent: dict[int, float] = {}
    best_miss = 0.0
    best_state: dict[str, torch.Tensor] | None = None

    n_samples = z_train.shape[0]
    for epoch in range(1, epochs + 1):
        perm = torch.randperm(n_samples)
        losses: list[float] = []
        for start in range(0, n_samples, batch_size):
            idx = perm[start : start + batch_size]
            zb = z_train[idx].to(device)
            mb = train_masks[idx].to(device)
            losses.append(
                probe.fit_step(
                    zb,
                    mb,
                    optimizer,
                    dice_weight=dice_weight,
                    focal_gamma=focal_gamma,
                )
            )
        scheduler.step()

        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            val_miou, per_class, per_cent, miss_rate = _eval_mask_metrics(
                probe,
                z_val,
                val_masks,
                foreground_classes=env.foreground_classes,
                batch_size=batch_size,
                device=device,
            )
            cls_str = ", ".join(f"c{c}={v:.3f}" for c, v in per_class.items())
            cent_str = ", ".join(f"c{c}={v:.2f}px" for c, v in per_cent.items())
            print(
                f"[probe {epoch:03d}/{epochs}] loss={float(np.mean(losses)):.4f} "
                f"val_miou={val_miou:.4f} ({cls_str}) cent=({cent_str}) miss={miss_rate:.3f}",
                flush=True,
            )
            if val_miou >= best_val_miou:
                best_val_miou = val_miou
                best_per_class = per_class
                best_cent = per_cent
                best_miss = miss_rate
                best_state = {k: v.detach().cpu().clone() for k, v in probe.state_dict().items()}

    if best_state is not None:
        probe.load_state_dict(best_state)
    probe.freeze()

    save_path = pt_cfg.save_path
    if save_path is not None:
        out_path = Path(str(save_path))
        out_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "probe": probe.state_dict(),
                "arch": probe.arch,
                "base_channels": probe.base_channels,
                "patch_grid_size": probe.patch_grid_size,
                "val_miou": best_val_miou,
                "per_class_val_iou": best_per_class,
                "per_class_centroid_err_px": best_cent,
                "missing_object_rate": best_miss,
                "config": OmegaConf.to_container(cfg, resolve=True),
            },
            out_path,
        )
        print(
            f"Saved frozen probe ({probe.arch}) to {out_path} "
            f"(best val_miou={best_val_miou:.4f}, per_class={best_per_class}, "
            f"centroid={best_cent}, miss={best_miss:.3f})"
        )


if __name__ == "__main__":
    main()
