"""Phase 1 JEPA world model + frozen segmentation probe training script."""

from __future__ import annotations

from pathlib import Path

import hydra
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf

from lucid_jepa.factory import build_env, build_probe, build_world_model


def _resolve_device(spec: str) -> torch.device:
    if spec != "auto":
        return torch.device(spec)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _collect_random_episodes(
    env,
    num_episodes: int,
    seq_len: int,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rng = np.random.default_rng(seed)
    obs_list: list[np.ndarray] = []
    act_list: list[np.ndarray] = []
    mask_list: list[np.ndarray] = []

    for ep in range(num_episodes):
        out = env.reset(seed=seed + ep)
        ep_obs = [out.obs_rgb]
        ep_masks = [out.gt_instance_mask]
        ep_acts: list[np.ndarray] = []

        for _ in range(seq_len - 1):
            action = rng.uniform(-1.0, 1.0, size=(env.action_dim,)).astype(np.float32)
            out = env.step(action)
            ep_obs.append(out.obs_rgb)
            ep_masks.append(out.gt_instance_mask)
            ep_acts.append(action)

        obs_list.append(np.stack(ep_obs, axis=0))
        act_list.append(np.stack(ep_acts, axis=0))
        mask_list.append(np.stack(ep_masks, axis=0))

    return (
        torch.from_numpy(np.stack(obs_list, axis=0)),
        torch.from_numpy(np.stack(act_list, axis=0)),
        torch.from_numpy(np.stack(mask_list, axis=0)),
    )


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


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    torch.manual_seed(int(cfg.seed))
    np.random.seed(int(cfg.seed))
    device = _resolve_device(str(cfg.device))

    env = build_env(cfg)
    world_model = build_world_model(cfg, action_dim=env.action_dim).to(device)
    probe = build_probe(
        cfg,
        latent_dim=world_model.latent_dim,
        num_classes=env.num_mask_classes,
        mask_size=env.mask_shape,
    ).to(device)

    run = _init_wandb(cfg)
    obs_all, act_all, mask_all = _collect_random_episodes(
        env=env,
        num_episodes=int(cfg.train.num_episodes),
        seq_len=int(cfg.train.seq_len),
        seed=int(cfg.seed),
    )

    optimizer = torch.optim.AdamW(
        world_model.parameters(),
        lr=float(cfg.train.lr),
        weight_decay=float(cfg.train.weight_decay),
    )

    num_episodes = obs_all.shape[0]
    batch_size = min(int(cfg.train.batch_size), num_episodes)
    rollout_horizon = int(cfg.train.rollout_horizon)

    world_model.train()
    for epoch in range(1, int(cfg.train.epochs) + 1):
        perm = torch.randperm(num_episodes)
        epoch_metrics: dict[str, list[float]] = {"loss": [], "pred_loss": [], "sigreg_loss": []}

        for start in range(0, num_episodes, batch_size):
            idx = perm[start : start + batch_size]
            obs_b = obs_all[idx].to(device)
            act_b = act_all[idx].to(device)

            optimizer.zero_grad()
            loss, metrics = world_model.compute_loss(obs_b, act_b, rollout_horizon=rollout_horizon)
            loss.backward()
            optimizer.step()

            for k, v in metrics.items():
                epoch_metrics[k].append(v)

        avg = {f"train/{k}": float(np.mean(v)) for k, v in epoch_metrics.items()}
        print(f"[epoch {epoch:03d}] {avg}")
        if run is not None:
            run.log(avg, step=epoch)

    # Train segmentation probe strictly on frozen real encoded observations
    world_model.eval()
    probe_opt = torch.optim.Adam(probe.parameters(), lr=float(cfg.train.probe_lr))
    for p_epoch in range(1, int(cfg.train.probe_epochs) + 1):
        perm = torch.randperm(num_episodes)
        probe_losses: list[float] = []
        for start in range(0, num_episodes, batch_size):
            idx = perm[start : start + batch_size]
            obs_b = obs_all[idx].to(device)
            mask_b = mask_all[idx].to(device)
            with torch.no_grad():
                z_b = world_model.encode(obs_b)
            probe_losses.append(probe.fit_step(z_b, mask_b, probe_opt))
        avg_p = float(np.mean(probe_losses))
        print(f"[probe {p_epoch:03d}] probe/ce_loss={avg_p:.4f}")
        if run is not None:
            run.log({"probe/ce_loss": avg_p}, step=int(cfg.train.epochs) + p_epoch)

    probe.freeze()

    save_path = cfg.train.save_path
    if save_path is not None:
        out_path = Path(str(save_path))
        out_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "world_model": world_model.state_dict(),
                "probe": probe.state_dict(),
                "config": OmegaConf.to_container(cfg, resolve=True),
            },
            out_path,
        )
        print(f"Saved checkpoint to {out_path}")

    if run is not None:
        run.finish()


if __name__ == "__main__":
    main()
