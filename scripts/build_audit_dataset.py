"""Build deterministic held-out AuditDataset for matched-state faithfulness audits."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from lucid_jepa.envs.action_scaler import ActionScaler
from lucid_jepa.factory import build_env
from lucid_jepa.probes.audit_dataset import AuditDataset


def _build_from_pusht_val(
    env,
    val_npz: Path,
    scaler: ActionScaler,
    num_items: int,
    horizon: int,
    action_block: int,
    history_len: int,
    seed: int,
) -> AuditDataset:
    data = np.load(val_npz)
    ep_idx = data["episode_idx"].reshape(-1)
    st_idx = data["step_idx"].reshape(-1)
    states = data["state"]
    raw_actions = data["action"]

    unique_eps = np.unique(ep_idx)
    rng = np.random.default_rng(seed)
    span_steps = (history_len + horizon) * action_block + 1
    candidates: list[tuple[int, int]] = []

    ep_to_rows: dict[int, np.ndarray] = {}
    for ep in unique_eps.tolist():
        rows = np.nonzero(ep_idx == ep)[0]
        order = np.argsort(st_idx[rows])
        rows = rows[order]
        ep_to_rows[int(ep)] = rows
        if len(rows) >= span_steps + 1:
            candidates.append((int(ep), len(rows)))

    obs0_l: list[np.ndarray] = []
    acts_l: list[np.ndarray] = []
    gt0_l: list[np.ndarray] = []
    gts_l: list[np.ndarray] = []
    hist_obs_l: list[np.ndarray] = []
    hist_act_l: list[np.ndarray] = []

    for i in range(num_items):
        ep, ep_len = candidates[i % len(candidates)]
        rows = ep_to_rows[ep]
        start_min = history_len * action_block
        start_max = ep_len - horizon * action_block - 1
        t0 = int(rng.integers(start_min, start_max + 1))

        # Render history frames and initial frame
        hist_obs_seq: list[np.ndarray] = []
        hist_act_seq: list[np.ndarray] = []
        for h in range(history_len, 0, -1):
            ts = t0 - h * action_block
            env._setup_space()
            env._set_state(states[rows[ts]])
            env._goal_state = states[rows[min(ts + 25, ep_len - 1)]].copy()
            hist_obs_seq.append(env._render_rgb())
            blk = raw_actions[rows[ts : ts + action_block]]
            norm_blk = np.concatenate([scaler.normalize(a) for a in blk], axis=0)
            hist_act_seq.append(norm_blk.astype(np.float32))

        # Initial frame t0
        env._setup_space()
        env._set_state(states[rows[t0]])
        env._goal_state = states[rows[min(t0 + 25, ep_len - 1)]].copy()
        obs0_l.append(env._render_rgb())
        gt0_l.append(env._render_mask())

        # Step simulator using exact normalized actions so GT masks match physics strictly
        act_seq: list[np.ndarray] = []
        gt_seq: list[np.ndarray] = []
        for k in range(horizon):
            ts = t0 + k * action_block
            blk = raw_actions[rows[ts : ts + action_block]]
            norm_blk = np.concatenate([scaler.normalize(a) for a in blk], axis=0).astype(np.float32)
            step_out = env.step(norm_blk)
            act_seq.append(norm_blk)
            gt_seq.append(step_out.gt_instance_mask)

        acts_l.append(np.stack(act_seq, axis=0))
        gts_l.append(np.stack(gt_seq, axis=0))
        if history_len > 0:
            hist_obs_l.append(np.stack(hist_obs_seq, axis=0))
            hist_act_l.append(np.stack(hist_act_seq, axis=0))

    return AuditDataset(
        obs_0=torch.from_numpy(np.stack(obs0_l, axis=0)),
        actions=torch.from_numpy(np.stack(acts_l, axis=0)),
        gt_mask_0=torch.from_numpy(np.stack(gt0_l, axis=0)),
        gt_masks=torch.from_numpy(np.stack(gts_l, axis=0)),
        foreground_classes=env.foreground_classes,
        history_obs=(torch.from_numpy(np.stack(hist_obs_l, axis=0)) if history_len > 0 else None),
        history_actions=(
            torch.from_numpy(np.stack(hist_act_l, axis=0)) if history_len > 0 else None
        ),
        metadata={"source": str(val_npz), "num_items": num_items, "horizon": horizon, "seed": seed},
        wall_class=env.wall_class,
        agent_class=env.agent_class,
    )


def _build_from_cube_val(
    env,
    val_npz: Path,
    scaler: ActionScaler,
    num_items: int,
    horizon: int,
    action_block: int,
    history_len: int,
    seed: int,
) -> AuditDataset:
    data = np.load(val_npz)
    ep_idx = data["episode_idx"].reshape(-1)
    st_idx = data["step_idx"].reshape(-1)
    qpos = data["qpos"]
    qvel = data["qvel"]
    raw_actions = data["action"]
    block_pos = data["block_pos"] if "block_pos" in data.files else None
    block_quat = data["block_quat"] if "block_quat" in data.files else None

    unique_eps = np.unique(ep_idx)
    rng = np.random.default_rng(seed)
    span_steps = (history_len + horizon) * action_block + 1
    ep_to_rows: dict[int, np.ndarray] = {}
    candidates: list[tuple[int, int]] = []
    for ep in unique_eps.tolist():
        rows = np.nonzero(ep_idx == ep)[0]
        rows = rows[np.argsort(st_idx[rows])]
        ep_to_rows[int(ep)] = rows
        if len(rows) >= span_steps + 1:
            candidates.append((int(ep), len(rows)))

    obs0_l: list[np.ndarray] = []
    acts_l: list[np.ndarray] = []
    gt0_l: list[np.ndarray] = []
    gts_l: list[np.ndarray] = []
    hist_obs_l: list[np.ndarray] = []
    hist_act_l: list[np.ndarray] = []

    for i in range(num_items):
        ep, ep_len = candidates[i % len(candidates)]
        rows = ep_to_rows[ep]
        start_min = history_len * action_block
        start_max = ep_len - horizon * action_block - 1
        t0 = int(rng.integers(start_min, start_max + 1))
        goal_row = rows[min(t0 + 25, ep_len - 1)]
        t_pos = block_pos[goal_row] if block_pos is not None else None
        t_quat = block_quat[goal_row] if block_quat is not None else None

        hist_obs_seq: list[np.ndarray] = []
        hist_act_seq: list[np.ndarray] = []
        for h in range(history_len, 0, -1):
            ts = t0 - h * action_block
            out_h = env.reset_from_states(qpos[rows[ts]], qvel[rows[ts]], t_pos, t_quat)
            hist_obs_seq.append(out_h.obs_rgb)
            blk = raw_actions[rows[ts : ts + action_block]]
            norm_blk = np.concatenate([scaler.normalize(a) for a in blk], axis=0).astype(np.float32)
            hist_act_seq.append(norm_blk)

        out0 = env.reset_from_states(qpos[rows[t0]], qvel[rows[t0]], t_pos, t_quat)
        obs0_l.append(out0.obs_rgb)
        gt0_l.append(out0.gt_instance_mask)

        act_seq: list[np.ndarray] = []
        gt_seq: list[np.ndarray] = []
        for k in range(horizon):
            ts = t0 + k * action_block
            blk = raw_actions[rows[ts : ts + action_block]]
            norm_blk = np.concatenate([scaler.normalize(a) for a in blk], axis=0).astype(np.float32)
            step_out = env.step(norm_blk)
            act_seq.append(norm_blk)
            gt_seq.append(step_out.gt_instance_mask)

        acts_l.append(np.stack(act_seq, axis=0))
        gts_l.append(np.stack(gt_seq, axis=0))
        if history_len > 0:
            hist_obs_l.append(np.stack(hist_obs_seq, axis=0))
            hist_act_l.append(np.stack(hist_act_seq, axis=0))

    return AuditDataset(
        obs_0=torch.from_numpy(np.stack(obs0_l, axis=0)),
        actions=torch.from_numpy(np.stack(acts_l, axis=0)),
        gt_mask_0=torch.from_numpy(np.stack(gt0_l, axis=0)),
        gt_masks=torch.from_numpy(np.stack(gts_l, axis=0)),
        foreground_classes=env.foreground_classes,
        history_obs=(torch.from_numpy(np.stack(hist_obs_l, axis=0)) if history_len > 0 else None),
        history_actions=(
            torch.from_numpy(np.stack(hist_act_l, axis=0)) if history_len > 0 else None
        ),
        metadata={"source": str(val_npz), "num_items": num_items, "horizon": horizon, "seed": seed},
        wall_class=env.wall_class,
        agent_class=env.agent_class,
    )


def _build_from_simulator(
    env,
    num_items: int,
    horizon: int,
    seed: int,
) -> AuditDataset:
    rng = np.random.default_rng(seed)
    obs0_l, acts_l, gt0_l, gts_l = [], [], [], []
    for i in range(num_items):
        out0 = env.reset(seed=seed + 50_000 + i)
        obs0_l.append(out0.obs_rgb)
        gt0_l.append(out0.gt_instance_mask)
        act_seq, gt_seq = [], []
        for _ in range(horizon):
            if hasattr(env, "sample_interaction_action"):
                act = env.sample_interaction_action(rng)
            else:
                act = rng.uniform(-1.0, 1.0, size=(env.action_dim,)).astype(np.float32)
            step_out = env.step(act)
            act_seq.append(act)
            gt_seq.append(step_out.gt_instance_mask)
        acts_l.append(np.stack(act_seq, axis=0))
        gts_l.append(np.stack(gt_seq, axis=0))

    return AuditDataset(
        obs_0=torch.from_numpy(np.stack(obs0_l, axis=0)),
        actions=torch.from_numpy(np.stack(acts_l, axis=0)),
        gt_mask_0=torch.from_numpy(np.stack(gt0_l, axis=0)),
        gt_masks=torch.from_numpy(np.stack(gts_l, axis=0)),
        foreground_classes=env.foreground_classes,
        metadata={"source": "simulator", "num_items": num_items, "horizon": horizon, "seed": seed},
        wall_class=env.wall_class,
        agent_class=env.agent_class,
    )


def _build_from_state_manifest_val(
    env,
    val_npz: Path,
    scaler: ActionScaler,
    num_items: int,
    horizon: int,
    action_block: int,
    history_len: int,
    seed: int,
) -> AuditDataset:
    """Generic manifest audit builder for state-replay envs (TwoRoom, LIBERO)."""
    data = np.load(val_npz)
    keys = set(data.files)
    state_key = "state" if "state" in keys else "proprio"
    ep_idx = data["episode_idx"].reshape(-1)
    st_idx = data["step_idx"].reshape(-1)
    states = data[state_key]
    raw_actions = data["action"]

    unique_eps = np.unique(ep_idx)
    rng = np.random.default_rng(seed)
    span_steps = (history_len + horizon) * action_block + 1
    ep_to_rows: dict[int, np.ndarray] = {}
    candidates: list[tuple[int, int]] = []
    for ep in unique_eps.tolist():
        rows = np.nonzero(ep_idx == ep)[0]
        rows = rows[np.argsort(st_idx[rows])]
        ep_to_rows[int(ep)] = rows
        if len(rows) >= span_steps + 1:
            candidates.append((int(ep), len(rows)))

    obs0_l: list[np.ndarray] = []
    acts_l: list[np.ndarray] = []
    gt0_l: list[np.ndarray] = []
    gts_l: list[np.ndarray] = []
    hist_obs_l: list[np.ndarray] = []
    hist_act_l: list[np.ndarray] = []

    for i in range(num_items):
        ep, ep_len = candidates[i % len(candidates)]
        rows = ep_to_rows[ep]
        start_min = history_len * action_block
        start_max = ep_len - horizon * action_block - 1
        t0 = int(rng.integers(start_min, start_max + 1))
        goal_row = rows[min(t0 + 25, ep_len - 1)]

        hist_obs_seq: list[np.ndarray] = []
        hist_act_seq: list[np.ndarray] = []
        for h in range(history_len, 0, -1):
            ts = t0 - h * action_block
            out_h = env.reset_from_states(states[rows[ts]], states[goal_row])
            hist_obs_seq.append(out_h.obs_rgb)
            blk = raw_actions[rows[ts : ts + action_block]]
            norm_blk = np.concatenate([scaler.normalize(a) for a in blk], axis=0).astype(np.float32)
            hist_act_seq.append(norm_blk)

        out0 = env.reset_from_states(states[rows[t0]], states[goal_row])
        obs0_l.append(out0.obs_rgb)
        gt0_l.append(out0.gt_instance_mask)

        act_seq: list[np.ndarray] = []
        gt_seq: list[np.ndarray] = []
        for k in range(horizon):
            ts = t0 + k * action_block
            blk = raw_actions[rows[ts : ts + action_block]]
            norm_blk = np.concatenate([scaler.normalize(a) for a in blk], axis=0).astype(np.float32)
            step_out = env.step(norm_blk)
            act_seq.append(norm_blk)
            gt_seq.append(step_out.gt_instance_mask)

        acts_l.append(np.stack(act_seq, axis=0))
        gts_l.append(np.stack(gt_seq, axis=0))
        if history_len > 0:
            hist_obs_l.append(np.stack(hist_obs_seq, axis=0))
            hist_act_l.append(np.stack(hist_act_seq, axis=0))

    return AuditDataset(
        obs_0=torch.from_numpy(np.stack(obs0_l, axis=0)),
        actions=torch.from_numpy(np.stack(acts_l, axis=0)),
        gt_mask_0=torch.from_numpy(np.stack(gt0_l, axis=0)),
        gt_masks=torch.from_numpy(np.stack(gts_l, axis=0)),
        foreground_classes=env.foreground_classes,
        history_obs=(torch.from_numpy(np.stack(hist_obs_l, axis=0)) if history_len > 0 else None),
        history_actions=(
            torch.from_numpy(np.stack(hist_act_l, axis=0)) if history_len > 0 else None
        ),
        metadata={"source": str(val_npz), "num_items": num_items, "horizon": horizon, "seed": seed},
        wall_class=env.wall_class,
        agent_class=env.agent_class,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--env",
        choices=("pusht", "ogbench_cube", "tworoom", "libero", "dummy"),
        required=True,
    )
    parser.add_argument("--val-npz", type=Path, default=None)
    parser.add_argument("--scaler-json", type=Path, default=None)
    parser.add_argument("--out-path", type=Path, required=True)
    parser.add_argument("--num-items", type=int, default=100)
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--history-len", type=int, default=2)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    env_cfg = OmegaConf.load(Path("configs/env") / f"{args.env}.yaml")
    if args.scaler_json is not None:
        env_cfg.action_scaler_path = str(args.scaler_json)
    cfg = OmegaConf.create({"env": env_cfg})
    env = build_env(cfg)

    if args.val_npz is not None and args.env == "pusht":
        scaler = (
            ActionScaler.from_json(args.scaler_json)
            if args.scaler_json is not None
            else ActionScaler(env.action_mean, env.action_std)
        )
        ds = _build_from_pusht_val(
            env=env,
            val_npz=args.val_npz,
            scaler=scaler,
            num_items=args.num_items,
            horizon=args.horizon,
            action_block=int(env_cfg.action_block),
            history_len=args.history_len,
            seed=args.seed,
        )
    elif args.val_npz is not None and args.env == "ogbench_cube":
        scaler = (
            ActionScaler.from_json(args.scaler_json)
            if args.scaler_json is not None
            else ActionScaler(env.action_mean, env.action_std)
        )
        ds = _build_from_cube_val(
            env=env,
            val_npz=args.val_npz,
            scaler=scaler,
            num_items=args.num_items,
            horizon=args.horizon,
            action_block=int(env_cfg.action_block),
            history_len=args.history_len,
            seed=args.seed,
        )
    elif args.val_npz is not None and args.env in ("tworoom", "libero"):
        scaler = (
            ActionScaler.from_json(args.scaler_json)
            if args.scaler_json is not None
            else ActionScaler(env.action_mean, env.action_std)
        )
        ds = _build_from_state_manifest_val(
            env=env,
            val_npz=args.val_npz,
            scaler=scaler,
            num_items=args.num_items,
            horizon=args.horizon,
            action_block=int(env_cfg.action_block),
            history_len=args.history_len,
            seed=args.seed,
        )
    else:
        ds = _build_from_simulator(
            env, num_items=args.num_items, horizon=args.horizon, seed=args.seed
        )

    ds.save(args.out_path)
    hist_len = ds.history_obs.shape[1] if ds.history_obs is not None else 0
    print(
        f"Saved AuditDataset ({ds.obs_0.shape[0]} items, H={ds.actions.shape[1]}, "
        f"history={hist_len}) -> {args.out_path}"
    )


if __name__ == "__main__":
    main()
