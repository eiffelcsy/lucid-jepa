"""Prepare disjoint LIBERO manifests (with subgoals) and optional LeWM HDF5 export.

Reads one or more LIBERO ``*_demo.hdf5`` files (``data/demo_i/{states, actions,
obs/agentview_rgb}``), builds strictly episode-disjoint ``train_episodes.npz``,
``val_episodes.npz``, and ``eval_seed_*.npz`` manifests (including evenly spaced
``subgoal_states`` for subgoal-segmented planning), and optionally writes a flat
LeWM-compatible HDF5 dataset for training on an L40S GPU.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from lucid_jepa.data.lewm_dataset import _save_manifests_from_columns


def _collect_libero_demos(
    hdf5_paths: Sequence[Path],
    include_pixels: bool = False,
) -> tuple[dict[str, np.ndarray], list[dict[str, Any]]]:
    """Flatten LIBERO ``data/demo_*`` groups into contiguous arrays."""
    ep_idx_l: list[np.ndarray] = []
    step_idx_l: list[np.ndarray] = []
    state_l: list[np.ndarray] = []
    action_l: list[np.ndarray] = []
    proprio_l: list[np.ndarray] = []
    pixel_l: list[np.ndarray] = []
    demo_meta: list[dict[str, Any]] = []
    global_ep = 0

    for h5_path in hdf5_paths:
        with h5py.File(h5_path, "r") as f:
            data_grp = f["data"] if "data" in f else f
            demo_keys = sorted(k for k in data_grp.keys() if k.startswith("demo_"))
            for dk in demo_keys:
                grp = data_grp[dk]
                actions = np.asarray(grp["actions"][:], dtype=np.float32)
                states = np.asarray(grp["states"][:], dtype=np.float32)
                t_len = min(actions.shape[0], states.shape[0])
                actions = actions[:t_len]
                states = states[:t_len]

                ep_idx_l.append(np.full(t_len, global_ep, dtype=np.int64))
                step_idx_l.append(np.arange(t_len, dtype=np.int64))
                action_l.append(actions)
                state_l.append(states)

                if "robot_states" in grp:
                    proprio_l.append(np.asarray(grp["robot_states"][:t_len], dtype=np.float32))
                elif "obs" in grp and "ee_pos" in grp["obs"]:
                    proprio_l.append(np.asarray(grp["obs"]["ee_pos"][:t_len], dtype=np.float32))
                else:
                    proprio_l.append(states)

                if include_pixels:
                    if "obs" in grp and "agentview_rgb" in grp["obs"]:
                        px = np.asarray(grp["obs"]["agentview_rgb"][:t_len], dtype=np.uint8)
                        pixel_l.append(px)
                    else:
                        raise ValueError(
                            f"Demo {h5_path}:{dk} missing obs/agentview_rgb for HDF5 export."
                        )

                demo_meta.append({"file": str(h5_path), "demo_key": dk, "ep_id": global_ep})
                global_ep += 1

    if global_ep == 0:
        raise ValueError(f"No demo_* groups found in {[str(p) for p in hdf5_paths]}.")

    cols: dict[str, np.ndarray] = {
        "episode_idx": np.concatenate(ep_idx_l, axis=0),
        "step_idx": np.concatenate(step_idx_l, axis=0),
        "action": np.concatenate(action_l, axis=0),
        "state": np.concatenate(state_l, axis=0),
        "proprio": np.concatenate(proprio_l, axis=0),
    }
    if include_pixels:
        cols["pixels"] = np.concatenate(pixel_l, axis=0)
    return cols, demo_meta


def _attach_subgoal_states(
    out_dir: Path,
    cols: dict[str, np.ndarray],
    eval_seeds: Sequence[int],
    num_subgoals: int,
) -> None:
    """Append ``subgoal_states`` ``(N_eval, K, D_state)`` to each ``eval_seed_*.npz``."""
    if num_subgoals <= 0:
        return
    ep_arr = cols["episode_idx"]
    st_arr = cols["step_idx"]
    states = cols["state"]
    row_map = {
        (int(e), int(s)): i
        for i, (e, s) in enumerate(zip(ep_arr.tolist(), st_arr.tolist(), strict=True))
    }

    for seed in eval_seeds:
        fp = out_dir / f"eval_seed_{int(seed)}.npz"
        if not fp.is_file():
            continue
        npz = np.load(fp)
        payload = {k: npz[k] for k in npz.files}
        eps = payload["episode_idx"]
        starts = payload["start_step"]
        goals = payload["goal_step"]
        n_eval = len(eps)
        subgoals = np.zeros((n_eval, num_subgoals, states.shape[-1]), dtype=states.dtype)
        for i in range(n_eval):
            e_id = int(eps[i])
            s0 = int(starts[i])
            sg = int(goals[i])
            # Evenly spaced intermediate milestones ending strictly at goal_step
            steps = np.linspace(s0, sg, num=num_subgoals + 1, dtype=np.int64)[1:]
            for k, step in enumerate(steps.tolist()):
                r = row_map.get((e_id, step), int(payload["goal_row_idx"][i]))
                subgoals[i, k] = states[r]
        payload["subgoal_states"] = subgoals
        np.savez_compressed(fp, **payload)


def _export_lewm_hdf5(cols: dict[str, np.ndarray], out_h5: Path) -> None:
    """Write flat LeWM-compatible HDF5 (``pixels``, ``action``, ``proprio``, indices)."""
    out_h5.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out_h5, "w") as f:
        f.create_dataset("episode_idx", data=cols["episode_idx"], compression="gzip")
        f.create_dataset("step_idx", data=cols["step_idx"], compression="gzip")
        f.create_dataset("action", data=cols["action"], compression="gzip")
        f.create_dataset("proprio", data=cols["proprio"], compression="gzip")
        f.create_dataset("state", data=cols["state"], compression="gzip")
        if "pixels" in cols:
            f.create_dataset("pixels", data=cols["pixels"], chunks=True, compression="gzip")


def prepare_libero_dataset(
    hdf5_paths: Sequence[Path],
    out_dir: Path,
    eval_seeds: Sequence[int] = (42, 43, 44),
    num_eval: int = 50,
    goal_offset_steps: int = 25,
    eval_budget: int = 50,
    val_fraction: float = 0.1,
    split_seed: int = 0,
    num_subgoals: int = 3,
    export_lewm_h5: Path | None = None,
    max_train_episodes: int | None = None,
    max_val_episodes: int | None = None,
) -> dict[str, Any]:
    """Build disjoint LIBERO manifests (with subgoals) and optional LeWM HDF5."""
    include_pixels = export_lewm_h5 is not None
    cols, _demo_meta = _collect_libero_demos(hdf5_paths, include_pixels=include_pixels)
    non_pixel_cols = {k: v for k, v in cols.items() if k != "pixels"}
    meta = _save_manifests_from_columns(
        cols=non_pixel_cols,
        out_dir=out_dir,
        dataset_name="libero",
        eval_seeds=eval_seeds,
        num_eval=num_eval,
        goal_offset_steps=goal_offset_steps,
        eval_budget=eval_budget,
        val_fraction=val_fraction,
        split_seed=split_seed,
        state_key="state",
        max_train_episodes=max_train_episodes,
        max_val_episodes=max_val_episodes,
    )
    _attach_subgoal_states(
        out_dir, non_pixel_cols, eval_seeds=eval_seeds, num_subgoals=num_subgoals
    )
    meta["num_subgoals"] = int(num_subgoals)
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")

    if export_lewm_h5 is not None:
        _export_lewm_hdf5(cols, export_lewm_h5)
        meta["exported_lewm_h5"] = str(export_lewm_h5)
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hdf5-paths", nargs="+", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("data/libero_manifests"))
    parser.add_argument("--eval-seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--num-eval", type=int, default=50)
    parser.add_argument("--goal-offset-steps", type=int, default=25)
    parser.add_argument("--eval-budget", type=int, default=50)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--num-subgoals", type=int, default=3)
    parser.add_argument("--max-train-episodes", type=int, default=None)
    parser.add_argument("--max-val-episodes", type=int, default=None)
    parser.add_argument("--export-lewm-h5", type=Path, default=None)
    args = parser.parse_args()

    resolved: list[Path] = []
    for p in args.hdf5_paths:
        if p.is_dir():
            resolved.extend(sorted(p.glob("*_demo.hdf5")))
        else:
            resolved.append(p)
    if not resolved:
        raise FileNotFoundError(f"No *_demo.hdf5 files found in {args.hdf5_paths}")

    meta = prepare_libero_dataset(
        hdf5_paths=resolved,
        out_dir=args.out_dir,
        eval_seeds=args.eval_seeds,
        num_eval=args.num_eval,
        goal_offset_steps=args.goal_offset_steps,
        eval_budget=args.eval_budget,
        val_fraction=args.val_fraction,
        num_subgoals=args.num_subgoals,
        export_lewm_h5=args.export_lewm_h5,
        max_train_episodes=args.max_train_episodes,
        max_val_episodes=args.max_val_episodes,
    )
    print(f"[libero] Saved disjoint manifests to {args.out_dir}:")
    print(json.dumps({k: v for k, v in meta.items() if k != "action_scaler"}, indent=2))


if __name__ == "__main__":
    main()
