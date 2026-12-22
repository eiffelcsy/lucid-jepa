"""Prepare strictly episode-disjoint Two-Room manifests from HDF5 or simulator.

Supports:
  - ``--source h5 --from-h5 <tworoom.h5>``: matches upstream ``quentinll/lewm-tworooms``.
  - ``--source simulator --backend auto|builtin|swm``: generates deterministic
    cross-room trajectories for wall-phasing stress tests and local CPU smoke runs.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from lucid_jepa.data.lewm_dataset import _save_manifests_from_columns, build_disjoint_manifests
from lucid_jepa.envs.tworoom_env import TwoRoomEnv


def _collect_simulator_columns(
    num_episodes: int,
    episode_length: int,
    backend: str,
    seed: int,
) -> dict[str, np.ndarray]:
    """Roll out deterministic cross-room trajectories covering doorway & wall collisions."""
    env = TwoRoomEnv(
        img_size=64,
        mask_size=32,
        action_block=1,
        max_steps=episode_length,
        backend=backend,  # type: ignore[arg-type]
    )
    rng = np.random.default_rng(seed)

    ep_idx_l: list[np.ndarray] = []
    step_idx_l: list[np.ndarray] = []
    state_l: list[np.ndarray] = []
    action_l: list[np.ndarray] = []

    for ep in range(num_episodes):
        # Alternate left->right and right->left starts so doorway & wall contact are both covered
        side = -1.0 if ep % 2 == 0 else 1.0
        start_x = side * float(rng.uniform(0.30, 0.78))
        start_y = float(rng.uniform(-0.72, 0.72))
        goal_x = -side * float(rng.uniform(0.30, 0.78))
        goal_y = float(rng.uniform(-0.72, 0.72))
        out = env.reset_from_states([start_x, start_y], [goal_x, goal_y])

        door_waypoint = np.array([0.0, float(rng.uniform(-0.15, 0.15))], dtype=np.float32)
        use_door = (ep % 3) != 0  # Mix doorway-crossing and wall-pushing episodes

        for t in range(episode_length):
            cur = out.proprio[:2]
            if use_door and float(cur[0] * side) > 0.0:
                target = door_waypoint
            else:
                target = np.array([goal_x, goal_y], dtype=np.float32)
            diff = target - cur
            norm = float(np.linalg.norm(diff))
            raw_dir = diff / max(norm, 1e-4)
            noise = rng.normal(0.0, 0.25, size=2).astype(np.float32)
            act = np.clip(raw_dir + noise, -1.0, 1.0).astype(np.float32)

            ep_idx_l.append(np.array([ep], dtype=np.int64))
            step_idx_l.append(np.array([t], dtype=np.int64))
            state_l.append(out.proprio.copy().reshape(1, -1))
            action_l.append(act.reshape(1, -1))
            out = env.step(act)

    proprio_arr = np.concatenate(state_l, axis=0).astype(np.float32)
    return {
        "episode_idx": np.concatenate(ep_idx_l, axis=0),
        "step_idx": np.concatenate(step_idx_l, axis=0),
        "action": np.concatenate(action_l, axis=0).astype(np.float32),
        "proprio": proprio_arr,
        "state": proprio_arr,
    }


def prepare_tworoom_dataset(
    out_dir: Path,
    source: str = "simulator",
    from_h5: Path | None = None,
    backend: str = "auto",
    eval_seeds: Sequence[int] = (42, 43, 44),
    num_episodes: int = 120,
    episode_length: int = 60,
    num_eval: int = 20,
    goal_offset_steps: int = 25,
    eval_budget: int = 50,
    val_fraction: float = 0.15,
    split_seed: int = 0,
    max_train_episodes: int | None = None,
    max_val_episodes: int | None = None,
) -> dict[str, Any]:
    """Build strictly episode-disjoint Two-Room manifests."""
    if source == "h5":
        if from_h5 is None:
            raise ValueError("--from-h5 is required when --source h5.")
        return build_disjoint_manifests(
            h5_path=from_h5,
            out_dir=out_dir,
            dataset_name="tworoom",
            eval_seeds=eval_seeds,
            num_eval=num_eval,
            goal_offset_steps=goal_offset_steps,
            eval_budget=eval_budget,
            val_fraction=val_fraction,
            split_seed=split_seed,
            state_key="proprio",
            max_train_episodes=max_train_episodes,
            max_val_episodes=max_val_episodes,
        )

    cols = _collect_simulator_columns(
        num_episodes=num_episodes,
        episode_length=episode_length,
        backend=backend,
        seed=split_seed,
    )
    meta = _save_manifests_from_columns(
        cols=cols,
        out_dir=out_dir,
        dataset_name=f"tworoom_{backend}",
        eval_seeds=eval_seeds,
        num_eval=num_eval,
        goal_offset_steps=goal_offset_steps,
        eval_budget=eval_budget,
        val_fraction=val_fraction,
        split_seed=split_seed,
        state_key="proprio",
        max_train_episodes=max_train_episodes,
        max_val_episodes=max_val_episodes,
    )
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=("h5", "simulator"), default="simulator")
    parser.add_argument("--from-h5", type=Path, default=None)
    parser.add_argument("--backend", choices=("auto", "builtin", "swm"), default="auto")
    parser.add_argument("--out-dir", type=Path, default=Path("data/tworoom_manifests"))
    parser.add_argument("--eval-seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--num-episodes", type=int, default=120)
    parser.add_argument("--episode-length", type=int, default=60)
    parser.add_argument("--num-eval", type=int, default=20)
    parser.add_argument("--goal-offset-steps", type=int, default=25)
    parser.add_argument("--eval-budget", type=int, default=50)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--split-seed", type=int, default=0)
    parser.add_argument("--max-train-episodes", type=int, default=None)
    parser.add_argument("--max-val-episodes", type=int, default=None)
    args = parser.parse_args()

    meta = prepare_tworoom_dataset(
        out_dir=args.out_dir,
        source=args.source,
        from_h5=args.from_h5,
        backend=args.backend,
        eval_seeds=args.eval_seeds,
        num_episodes=args.num_episodes,
        episode_length=args.episode_length,
        num_eval=args.num_eval,
        goal_offset_steps=args.goal_offset_steps,
        eval_budget=args.eval_budget,
        val_fraction=args.val_fraction,
        split_seed=args.split_seed,
        max_train_episodes=args.max_train_episodes,
        max_val_episodes=args.max_val_episodes,
    )
    print(f"[tworoom] Saved disjoint manifests to {args.out_dir}:")
    print(json.dumps({k: v for k, v in meta.items() if k != "action_scaler"}, indent=2))


if __name__ == "__main__":
    main()
