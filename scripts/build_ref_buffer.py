"""Build a strictly unlabeled read-only ReferenceReplayBuffer for mask-free Lucid-TTA.

Never renders, encodes, or stores segmentation masks or simulator labels.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from lucid_jepa.envs.action_scaler import ActionScaler
from lucid_jepa.factory import build_env, build_world_model
from lucid_jepa.models import DINOWMWorldModel, JEPAWorldModel
from lucid_jepa.steering.replay_buffer import ReferenceReplayBuffer


def _resolve_device(spec: str) -> torch.device:
    if spec != "auto":
        return torch.device(spec)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def _encode_batched(
    world_model,
    obs_list: list[np.ndarray],
    device: torch.device,
    batch_size: int = 64,
) -> torch.Tensor:
    outs: list[torch.Tensor] = []
    for start in range(0, len(obs_list), batch_size):
        batch = torch.from_numpy(np.stack(obs_list[start : start + batch_size], axis=0)).to(device)
        outs.append(world_model.encode(batch).cpu())
    return torch.cat(outs, dim=0)


def _reset_manifest_row(env, data, keys: set[str], row_idx: int, goal_row_idx: int):
    env_name = type(env).__name__
    if "OGBenchCube" in env_name and "qpos" in keys and "qvel" in keys:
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
        t_pos = data[bpos_key][goal_row_idx] if bpos_key is not None else None
        t_quat = data[bquat_key][goal_row_idx] if bquat_key is not None else None
        return env.reset_from_states(data["qpos"][row_idx], data["qvel"][row_idx], t_pos, t_quat)

    state_key = "state" if "state" in keys else ("proprio" if "proprio" in keys else None)
    if state_key is None:
        raise ValueError(f"Manifest keys {sorted(keys)} missing state/proprio/qpos.")
    return env.reset_from_states(data[state_key][row_idx], data[state_key][goal_row_idx])


def _build_from_train_manifest(
    env,
    world_model,
    train_npz: Path,
    scaler: ActionScaler,
    num_items: int,
    horizon: int,
    action_block: int,
    history_len: int,
    seed: int,
    device: torch.device,
) -> ReferenceReplayBuffer:
    data = np.load(train_npz)
    keys = set(data.files)
    ep_idx = data["episode_idx"].reshape(-1)
    st_idx = data["step_idx"].reshape(-1)
    raw_actions = data["action"]

    rng = np.random.default_rng(seed)
    span_steps = (history_len + horizon) * action_block + 1
    ep_to_rows: dict[int, np.ndarray] = {}
    candidates: list[tuple[int, int]] = []
    for ep in np.unique(ep_idx).tolist():
        rows = np.nonzero(ep_idx == ep)[0]
        rows = rows[np.argsort(st_idx[rows])]
        ep_to_rows[int(ep)] = rows
        if len(rows) >= span_steps + 1:
            candidates.append((int(ep), len(rows)))

    if not candidates:
        raise ValueError(f"No episodes in {train_npz} long enough for span={span_steps}.")

    obs0_l: list[np.ndarray] = []
    nxt_obs_flat: list[np.ndarray] = []
    acts_l: list[np.ndarray] = []
    hist_obs_flat: list[np.ndarray] = []
    hist_act_l: list[np.ndarray] = []

    for i in range(num_items):
        ep, ep_len = candidates[i % len(candidates)]
        rows = ep_to_rows[ep]
        start_min = history_len * action_block
        start_max = ep_len - horizon * action_block - 1
        t0 = int(rng.integers(start_min, start_max + 1))
        goal_row = int(rows[min(t0 + 25, ep_len - 1)])

        if history_len > 0:
            h_acts: list[np.ndarray] = []
            for h in range(history_len, 0, -1):
                ts = t0 - h * action_block
                out_h = _reset_manifest_row(env, data, keys, int(rows[ts]), goal_row)
                hist_obs_flat.append(out_h.obs_rgb)
                blk = raw_actions[rows[ts : ts + action_block]]
                h_acts.append(np.concatenate([scaler.normalize(a) for a in blk], axis=0))
            hist_act_l.append(np.stack(h_acts, axis=0).astype(np.float32))

        out0 = _reset_manifest_row(env, data, keys, int(rows[t0]), goal_row)
        obs0_l.append(out0.obs_rgb)

        act_seq: list[np.ndarray] = []
        for k in range(horizon):
            ts = t0 + k * action_block
            blk = raw_actions[rows[ts : ts + action_block]]
            norm_blk = np.concatenate([scaler.normalize(a) for a in blk], axis=0).astype(np.float32)
            step_out = env.step(norm_blk)
            act_seq.append(norm_blk)
            nxt_obs_flat.append(step_out.obs_rgb)
        acts_l.append(np.stack(act_seq, axis=0))

    z_0 = _encode_batched(world_model, obs0_l, device=device)
    z_next = _encode_batched(world_model, nxt_obs_flat, device=device).reshape(
        num_items, horizon, -1
    )
    z_hist = None
    a_hist = None
    if history_len > 0:
        z_hist = _encode_batched(world_model, hist_obs_flat, device=device).reshape(
            num_items, history_len, -1
        )
        a_hist = torch.from_numpy(np.stack(hist_act_l, axis=0))

    return ReferenceReplayBuffer(
        z_0=z_0,
        actions=torch.from_numpy(np.stack(acts_l, axis=0)),
        z_next=z_next,
        z_history=z_hist,
        action_history=a_hist,
        metadata={
            "source": str(train_npz),
            "num_items": num_items,
            "horizon": horizon,
            "history_len": history_len,
            "seed": seed,
            "unlabeled": True,
        },
    )


def _build_from_simulator(
    env,
    world_model,
    num_items: int,
    horizon: int,
    seed: int,
    device: torch.device,
) -> ReferenceReplayBuffer:
    rng = np.random.default_rng(seed)
    obs0_l: list[np.ndarray] = []
    nxt_obs_flat: list[np.ndarray] = []
    acts_l: list[np.ndarray] = []

    for i in range(num_items):
        out0 = env.reset(seed=seed + 70_000 + i)
        obs0_l.append(out0.obs_rgb)
        act_seq: list[np.ndarray] = []
        for _ in range(horizon):
            if hasattr(env, "sample_interaction_action"):
                act = env.sample_interaction_action(rng)
            else:
                act = rng.uniform(-1.0, 1.0, size=(env.action_dim,)).astype(np.float32)
            step_out = env.step(act)
            act_seq.append(act)
            nxt_obs_flat.append(step_out.obs_rgb)
        acts_l.append(np.stack(act_seq, axis=0))

    z_0 = _encode_batched(world_model, obs0_l, device=device)
    z_next = _encode_batched(world_model, nxt_obs_flat, device=device).reshape(
        num_items, horizon, -1
    )
    return ReferenceReplayBuffer(
        z_0=z_0,
        actions=torch.from_numpy(np.stack(acts_l, axis=0)),
        z_next=z_next,
        metadata={
            "source": "simulator",
            "num_items": num_items,
            "horizon": horizon,
            "history_len": 0,
            "seed": seed,
            "unlabeled": True,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--env", choices=("pusht", "ogbench_cube", "tworoom", "libero", "dummy"), required=True
    )
    parser.add_argument("--source", choices=("manifest", "simulator"), default="manifest")
    parser.add_argument("--train-npz", type=Path, default=None)
    parser.add_argument("--scaler-json", type=Path, default=None)
    parser.add_argument("--lewm-hf-dir", type=str, default=None)
    parser.add_argument("--dinowm-ckpt-path", type=str, default=None)
    parser.add_argument("--out-path", type=Path, required=True)
    parser.add_argument("--num-items", type=int, default=128)
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--history-len", type=int, default=2)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    device = _resolve_device(args.device)
    env_cfg = OmegaConf.load(Path("configs/env") / f"{args.env}.yaml")
    if args.scaler_json is not None:
        env_cfg.action_scaler_path = str(args.scaler_json)
    cfg = OmegaConf.create(
        {
            "env": env_cfg,
            "model": OmegaConf.load(
                Path("configs/model") / ("tiny_debug.yaml" if args.env == "dummy" else "lewm.yaml")
            ),
        }
    )
    env = build_env(cfg)

    if args.dinowm_ckpt_path is not None:
        world_model = DINOWMWorldModel.from_checkpoint(
            args.dinowm_ckpt_path, map_location=device
        ).to(device)
    elif args.lewm_hf_dir is not None:
        world_model = JEPAWorldModel.from_hf_checkpoint(args.lewm_hf_dir, map_location=device).to(
            device
        )
    else:
        world_model = build_world_model(cfg, action_dim=env.action_dim).to(device)
    world_model.eval()

    if args.source == "manifest" and args.train_npz is not None:
        scaler = (
            ActionScaler.from_json(args.scaler_json)
            if args.scaler_json is not None
            else ActionScaler(env.action_mean, env.action_std)
        )
        buf = _build_from_train_manifest(
            env=env,
            world_model=world_model,
            train_npz=args.train_npz,
            scaler=scaler,
            num_items=args.num_items,
            horizon=args.horizon,
            action_block=int(env_cfg.get("action_block", 1)),
            history_len=args.history_len,
            seed=args.seed,
            device=device,
        )
    else:
        buf = _build_from_simulator(
            env=env,
            world_model=world_model,
            num_items=args.num_items,
            horizon=args.horizon,
            seed=args.seed,
            device=device,
        )

    buf.save(args.out_path)
    print(
        f"Saved unlabeled ReferenceReplayBuffer ({len(buf)} items, H={buf.actions.shape[1]}, "
        f"D={buf.z_0.shape[1]}) -> {args.out_path}"
    )


if __name__ == "__main__":
    main()
