"""HDF5 / OGBench-NPZ dataset loaders and disjoint manifest builders.

Matches upstream ``third_party/le-wm/eval.py`` episode sampling bit-for-bit while
producing strictly disjoint ``train_episodes``, ``val_episodes``, and
``eval_seed_*`` manifests (zero episode-ID overlap).
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from lucid_jepa.envs.action_scaler import ActionScaler


def get_episodes_length(
    episode_idx: np.ndarray,
    step_idx: np.ndarray,
    episodes: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(unique_ep_ids, lengths)`` matching ``third_party/le-wm/eval.py``."""
    ep_arr = np.asarray(episode_idx).reshape(-1)
    st_arr = np.asarray(step_idx).reshape(-1)
    if episodes is None:
        unique_eps = np.unique(ep_arr)
    else:
        unique_eps = np.asarray(episodes)
    lengths = np.zeros(len(unique_eps), dtype=np.int64)
    # Vectorized max step per episode using sort + reduceat for speed on large datasets
    order = np.argsort(ep_arr, kind="stable")
    ep_sorted = ep_arr[order]
    st_sorted = st_arr[order]
    ep_vals, start_idx = np.unique(ep_sorted, return_index=True)
    max_steps = np.maximum.reduceat(st_sorted, start_idx) + 1
    ep_to_len = dict(zip(ep_vals.tolist(), max_steps.tolist(), strict=True))
    for i, ep_id in enumerate(unique_eps.tolist()):
        lengths[i] = int(ep_to_len[ep_id])
    return unique_eps, lengths


def sample_upstream_eval_indices(
    episode_idx: np.ndarray,
    step_idx: np.ndarray,
    num_eval: int = 50,
    goal_offset_steps: int = 25,
    seed: int = 42,
    valid_row_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Replicate ``third_party/le-wm/eval.py`` lines 104–133 sampling bit-for-bit."""
    ep_arr = np.asarray(episode_idx).reshape(-1)
    st_arr = np.asarray(step_idx).reshape(-1)
    ep_indices, _ = np.unique(ep_arr, return_index=True)
    _, ep_lens = get_episodes_length(ep_arr, st_arr, episodes=ep_indices)

    max_start_idx = ep_lens - int(goal_offset_steps) - 1
    max_start_idx_dict = {
        ep_id: int(max_start_idx[i]) for i, ep_id in enumerate(ep_indices.tolist())
    }
    max_start_per_row = np.array([max_start_idx_dict[e] for e in ep_arr.tolist()], dtype=np.int64)
    valid_mask = st_arr <= max_start_per_row
    if valid_row_mask is not None:
        valid_mask = valid_mask & np.asarray(valid_row_mask, dtype=bool).reshape(-1)
    valid_indices = np.nonzero(valid_mask)[0]
    if len(valid_indices) - 1 < num_eval:
        raise ValueError(
            f"Not enough valid starting points ({len(valid_indices)}) for num_eval={num_eval}."
        )

    rng = np.random.default_rng(int(seed))
    chosen = rng.choice(len(valid_indices) - 1, size=int(num_eval), replace=False)
    return np.sort(valid_indices[chosen])


def _find_dataset(h5_obj: h5py.File | h5py.Group, candidates: Sequence[str]) -> str | None:
    for name in candidates:
        if name in h5_obj and isinstance(h5_obj[name], h5py.Dataset):
            return name
    return None


def _collect_all_dataset_keys(h5_file: h5py.File) -> list[str]:
    keys: list[str] = []

    def _visitor(name: str, obj: Any) -> None:
        if isinstance(obj, h5py.Dataset):
            keys.append(name)

    h5_file.visititems(_visitor)
    return keys


class LeWMHDF5Reader:
    """Lightweight reader for ``stable-worldmodel`` / ``le-wm`` HDF5 datasets.

    Handles both flat columnar layouts (``/action``, ``/state``, ``/ep_idx``,
    ``/step_idx``) and nested episode/group layouts without loading pixels.
    """

    def __init__(self, h5_path: str | Path) -> None:
        self.h5_path = Path(h5_path)
        if not self.h5_path.is_file():
            raise FileNotFoundError(f"HDF5 file not found: {self.h5_path}")
        with h5py.File(self.h5_path, "r") as f:
            self.keys = _collect_all_dataset_keys(f)
            self.ep_col = _find_dataset(f, ("episode_idx", "ep_idx"))
            self.step_col = _find_dataset(f, ("step_idx",))
            self.action_col = _find_dataset(f, ("action", "actions"))
            self.state_col = _find_dataset(f, ("state",))
            self.qpos_col = _find_dataset(f, ("qpos",))
            self.qvel_col = _find_dataset(f, ("qvel",))
            self.block_pos_col = _find_dataset(
                f, ("privileged_block_0_pos", "goal_privileged_block_0_pos", "block_0_pos")
            )
            self.block_quat_col = _find_dataset(
                f, ("privileged_block_0_quat", "goal_privileged_block_0_quat", "block_0_quat")
            )
            self.layout = "flat" if (self.ep_col and self.step_col) else "nested"

    def summary(self) -> dict[str, Any]:
        with h5py.File(self.h5_path, "r") as f:
            shapes = {k: tuple(int(d) for d in f[k].shape) for k in self.keys}
            dtypes = {k: str(f[k].dtype) for k in self.keys}
        return {
            "path": str(self.h5_path),
            "layout": self.layout,
            "keys": self.keys,
            "shapes": shapes,
            "dtypes": dtypes,
        }

    def read_columns(self, exclude_pixels: bool = True) -> dict[str, np.ndarray]:
        """Read non-pixel columns into memory as numpy arrays."""
        cols: dict[str, np.ndarray] = {}
        with h5py.File(self.h5_path, "r") as f:
            if self.layout == "flat":
                for key in self.keys:
                    if exclude_pixels and ("pixel" in key.lower() or "image" in key.lower()):
                        continue
                    cols[key] = np.asarray(f[key][:])
                if self.ep_col and self.ep_col != "episode_idx":
                    cols["episode_idx"] = cols.pop(self.ep_col)
                if self.action_col and self.action_col != "action":
                    cols["action"] = cols.pop(self.action_col)
                return cols

            # Fallback: handle episode-grouped HDF5 (`ep_000/action`, etc.)
            ep_groups = sorted(k for k in f.keys() if isinstance(f[k], h5py.Group))
            if not ep_groups:
                raise ValueError(f"Unrecognized HDF5 layout with keys: {self.keys}")

            ep_idx_list: list[np.ndarray] = []
            step_idx_list: list[np.ndarray] = []
            col_buffers: dict[str, list[np.ndarray]] = {}
            for ep_num, grp_name in enumerate(ep_groups):
                grp = f[grp_name]
                ep_len = None
                for k in grp.keys():
                    if exclude_pixels and ("pixel" in k.lower() or "image" in k.lower()):
                        continue
                    arr = np.asarray(grp[k][:])
                    col_buffers.setdefault(k, []).append(arr)
                    ep_len = arr.shape[0] if ep_len is None else ep_len
                if ep_len is None:
                    continue
                ep_idx_list.append(np.full(ep_len, ep_num, dtype=np.int64))
                step_idx_list.append(np.arange(ep_len, dtype=np.int64))

            cols["episode_idx"] = np.concatenate(ep_idx_list, axis=0)
            cols["step_idx"] = np.concatenate(step_idx_list, axis=0)
            for k, bufs in col_buffers.items():
                cols[k] = np.concatenate(bufs, axis=0)
            return cols


def _extract_flat_slice_map(
    episode_idx: np.ndarray,
    step_idx: np.ndarray,
) -> dict[tuple[int, int], int]:
    """Map ``(ep_id, step)`` -> flat row index for O(1) goal lookup."""
    mapping: dict[tuple[int, int], int] = {}
    for row_idx, (ep, st) in enumerate(zip(episode_idx.tolist(), step_idx.tolist(), strict=True)):
        mapping[(int(ep), int(st))] = row_idx
    return mapping


def _build_episode_subset_dict(
    cols: dict[str, np.ndarray],
    selected_eps: np.ndarray,
    state_keys: Sequence[str],
    max_episodes: int | None = None,
) -> dict[str, np.ndarray]:
    """Pack selected episodes into contiguous flat arrays sorted by ``(episode_idx, step_idx)``."""
    ep_arr = cols["episode_idx"].reshape(-1)
    st_arr = cols["step_idx"].reshape(-1)
    eps_use = np.sort(np.asarray(selected_eps))
    if max_episodes is not None and len(eps_use) > max_episodes:
        eps_use = eps_use[:max_episodes]
    mask = np.isin(ep_arr, eps_use)
    idx = np.nonzero(mask)[0]
    order = np.lexsort((st_arr[idx], ep_arr[idx]))
    idx = idx[order]
    out: dict[str, np.ndarray] = {
        "episode_idx": ep_arr[idx].astype(np.int64),
        "step_idx": st_arr[idx].astype(np.int64),
    }
    for k in state_keys:
        if k in cols:
            out[k] = np.asarray(cols[k][idx])
    return out


def _save_manifests_from_columns(
    cols: dict[str, np.ndarray],
    out_dir: str | Path,
    dataset_name: str,
    eval_seeds: Sequence[int] = (42, 43, 44),
    num_eval: int = 50,
    goal_offset_steps: int = 25,
    eval_budget: int = 50,
    val_fraction: float = 0.1,
    split_seed: int = 0,
    state_key: str = "state",
    extra_keys: Sequence[str] = (),
    max_train_episodes: int | None = None,
    max_val_episodes: int | None = None,
    action_scaler_override: ActionScaler | None = None,
    min_goal_state_dist: float = 0.0,
    goal_dist_key: str | None = None,
) -> dict[str, Any]:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    ep_arr = np.asarray(cols["episode_idx"]).reshape(-1).astype(np.int64)
    st_arr = np.asarray(cols["step_idx"]).reshape(-1).astype(np.int64)
    act_arr = np.asarray(cols["action"], dtype=np.float32)

    scaler = (
        action_scaler_override if action_scaler_override is not None else ActionScaler.fit(act_arr)
    )
    scaler.to_json(
        out_path / "action_scaler.json",
        extra_metadata={"dataset_name": dataset_name, "num_rows": int(len(ep_arr))},
    )

    row_map = _extract_flat_slice_map(ep_arr, st_arr)
    valid_row_mask: np.ndarray | None = None
    if min_goal_state_dist > 0.0 and goal_dist_key is not None and goal_dist_key in cols:
        dist_arr = np.asarray(cols[goal_dist_key], dtype=np.float64)
        valid_row_mask = np.zeros(len(ep_arr), dtype=bool)
        for row_idx, (e, s) in enumerate(zip(ep_arr.tolist(), st_arr.tolist(), strict=True)):
            g_row = row_map.get((int(e), int(s) + int(goal_offset_steps)))
            if g_row is None:
                continue
            disp = float(np.linalg.norm(dist_arr[g_row] - dist_arr[row_idx]))
            if disp >= float(min_goal_state_dist):
                valid_row_mask[row_idx] = True

    all_eval_ep_ids: set[int] = set()
    eval_seed_files: dict[str, str] = {}

    for seed in eval_seeds:
        chosen_rows = sample_upstream_eval_indices(
            episode_idx=ep_arr,
            step_idx=st_arr,
            num_eval=num_eval,
            goal_offset_steps=goal_offset_steps,
            seed=seed,
            valid_row_mask=valid_row_mask,
        )
        chosen_eps = ep_arr[chosen_rows]
        chosen_starts = st_arr[chosen_rows]
        goal_rows = np.array(
            [
                row_map[(int(e), int(s) + int(goal_offset_steps))]
                for e, s in zip(chosen_eps.tolist(), chosen_starts.tolist(), strict=True)
            ],
            dtype=np.int64,
        )
        all_eval_ep_ids.update(int(e) for e in chosen_eps.tolist())

        eval_payload: dict[str, np.ndarray] = {
            "row_idx": chosen_rows.astype(np.int64),
            "episode_idx": chosen_eps.astype(np.int64),
            "start_step": chosen_starts.astype(np.int64),
            "goal_step": (chosen_starts + int(goal_offset_steps)).astype(np.int64),
            "goal_row_idx": goal_rows.astype(np.int64),
        }
        if state_key in cols:
            st_data = np.asarray(cols[state_key])
            eval_payload["init_state"] = st_data[chosen_rows]
            eval_payload["goal_state"] = st_data[goal_rows]
        if "proprio" in cols:
            eval_payload["init_proprio"] = np.asarray(cols["proprio"])[chosen_rows]
        for k in extra_keys:
            if k in cols:
                data_k = np.asarray(cols[k])
                eval_payload[f"init_{k}"] = data_k[chosen_rows]
                eval_payload[f"goal_{k}"] = data_k[goal_rows]

        # Also store expert actions over [start_step, start_step + eval_budget) where available
        max_len = int(eval_budget)
        exp_acts = np.full((len(chosen_rows), max_len, act_arr.shape[-1]), np.nan, dtype=np.float32)
        for i, (e, s) in enumerate(zip(chosen_eps.tolist(), chosen_starts.tolist(), strict=True)):
            for t in range(max_len):
                r = row_map.get((int(e), int(s) + t))
                if r is not None:
                    exp_acts[i, t] = act_arr[r]
        eval_payload["expert_actions"] = exp_acts

        seed_file = out_path / f"eval_seed_{int(seed)}.npz"
        np.savez_compressed(seed_file, **eval_payload)
        eval_seed_files[str(int(seed))] = seed_file.name

    # Strict episode-level disjointness: exclude ALL episodes referenced by ANY eval seed
    unique_eps = np.unique(ep_arr)
    non_eval_eps = np.array(
        [e for e in unique_eps.tolist() if int(e) not in all_eval_ep_ids], dtype=np.int64
    )
    if len(non_eval_eps) < 2:
        raise ValueError(
            f"Need at least 2 non-eval episodes to split train/val, got {len(non_eval_eps)}."
        )

    rng = np.random.default_rng(int(split_seed))
    perm = rng.permutation(non_eval_eps)
    n_val = max(1, int(round(len(perm) * float(val_fraction))))
    n_val = min(n_val, len(perm) - 1)
    val_eps = np.sort(perm[:n_val])
    train_eps = np.sort(perm[n_val:])

    # Hard assertion: zero episode overlap across all three splits
    assert len(set(train_eps.tolist()) & all_eval_ep_ids) == 0
    assert len(set(val_eps.tolist()) & all_eval_ep_ids) == 0
    assert len(set(train_eps.tolist()) & set(val_eps.tolist())) == 0

    save_keys = tuple(dict.fromkeys(("action", state_key, "proprio", *extra_keys)))
    train_dict = _build_episode_subset_dict(cols, train_eps, save_keys, max_train_episodes)
    val_dict = _build_episode_subset_dict(cols, val_eps, save_keys, max_val_episodes)

    np.savez_compressed(out_path / "train_episodes.npz", **train_dict)
    np.savez_compressed(out_path / "val_episodes.npz", **val_dict)

    metadata: dict[str, Any] = {
        "dataset_name": dataset_name,
        "num_rows": int(len(ep_arr)),
        "num_total_episodes": int(len(unique_eps)),
        "num_eval_unique_episodes": len(all_eval_ep_ids),
        "num_train_episodes": int(len(np.unique(train_dict["episode_idx"]))),
        "num_val_episodes": int(len(np.unique(val_dict["episode_idx"]))),
        "num_train_rows": int(len(train_dict["episode_idx"])),
        "num_val_rows": int(len(val_dict["episode_idx"])),
        "eval_seeds": [int(s) for s in eval_seeds],
        "num_eval_per_seed": int(num_eval),
        "goal_offset_steps": int(goal_offset_steps),
        "eval_budget": int(eval_budget),
        "action_dim_raw": int(act_arr.shape[-1]),
        "action_scaler": scaler.to_dict(),
        "eval_seed_files": eval_seed_files,
        "train_file": "train_episodes.npz",
        "val_file": "val_episodes.npz",
        "columns": sorted(list(cols.keys())),
    }
    (out_path / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata


def build_disjoint_manifests(
    h5_path: str | Path,
    out_dir: str | Path,
    dataset_name: str = "pusht_expert_train",
    eval_seeds: Sequence[int] = (42, 43, 44),
    num_eval: int = 50,
    goal_offset_steps: int = 25,
    eval_budget: int = 50,
    val_fraction: float = 0.1,
    split_seed: int = 0,
    max_train_episodes: int | None = None,
    max_val_episodes: int | None = None,
    min_goal_state_dist: float = 0.0,
    goal_dist_key: str | None = None,
) -> dict[str, Any]:
    """Build disjoint ``train``/``val``/``eval`` manifests from an HDF5 file."""
    reader = LeWMHDF5Reader(h5_path)
    cols = reader.read_columns(exclude_pixels=True)
    if "episode_idx" not in cols or "step_idx" not in cols or "action" not in cols:
        raise ValueError(f"HDF5 missing required columns. Found: {sorted(cols.keys())}")
    if "state" in cols:
        state_key = "state"
    elif "qpos" in cols:
        state_key = "qpos"
    elif "proprio" in cols:
        state_key = "proprio"
    else:
        state_key = "state"
    extra_keys = tuple(
        k
        for k in (
            "qpos",
            "qvel",
            "privileged_block_0_pos",
            "privileged_block_0_quat",
            "block_pos",
            "block_quat",
        )
        if k in cols and k != state_key
    )
    resolved_dist_key = goal_dist_key
    if resolved_dist_key is None and min_goal_state_dist > 0.0:
        for cand in ("privileged_block_0_pos", "block_pos", state_key):
            if cand in cols:
                resolved_dist_key = cand
                break
    return _save_manifests_from_columns(
        cols=cols,
        out_dir=out_dir,
        dataset_name=dataset_name,
        eval_seeds=eval_seeds,
        num_eval=num_eval,
        goal_offset_steps=goal_offset_steps,
        eval_budget=eval_budget,
        val_fraction=val_fraction,
        split_seed=split_seed,
        state_key=state_key,
        extra_keys=extra_keys,
        max_train_episodes=max_train_episodes,
        max_val_episodes=max_val_episodes,
        min_goal_state_dist=min_goal_state_dist,
        goal_dist_key=resolved_dist_key,
    )


def _arrow_col_to_numpy(
    col: Any, dtype: np.dtype[Any] | type[np.floating[Any]] | type[np.integer[Any]]
) -> np.ndarray:
    """Convert a PyArrow Array/ChunkedArray (incl. fixed_size_list) to a dense ndarray."""
    import pyarrow as pa

    arr = col.combine_chunks() if isinstance(col, pa.ChunkedArray) else col
    if pa.types.is_fixed_size_list(arr.type):
        list_size = arr.type.list_size
        flat = arr.flatten().to_numpy(zero_copy_only=False)
        return np.asarray(flat, dtype=dtype).reshape(len(arr), list_size)
    if pa.types.is_list(arr.type) or pa.types.is_large_list(arr.type):
        return np.asarray(arr.to_pylist(), dtype=dtype)
    return np.asarray(arr.to_numpy(zero_copy_only=False), dtype=dtype)


def build_disjoint_manifests_from_lance(
    lance_path_or_uri: str | Path,
    out_dir: str | Path,
    dataset_name: str = "pusht_expert_train",
    eval_seeds: Sequence[int] = (42, 43, 44),
    num_eval: int = 50,
    goal_offset_steps: int = 25,
    eval_budget: int = 50,
    val_fraction: float = 0.1,
    split_seed: int = 0,
    max_train_episodes: int | None = 500,
    max_val_episodes: int | None = 80,
) -> dict[str, Any]:
    """Build disjoint ``train``/``val``/``eval`` manifests from a Lance dataset without pixels."""
    import lance

    ds = lance.dataset(str(lance_path_or_uri))
    available = set(ds.schema.names)
    ep_col = "episode_idx" if "episode_idx" in available else "ep_idx"
    wanted = [ep_col, "step_idx", "action"]
    for opt in ("proprio", "state", "qpos", "qvel"):
        if opt in available:
            wanted.append(opt)
    missing = [c for c in (ep_col, "step_idx", "action") if c not in available]
    if missing:
        raise ValueError(f"Lance dataset missing columns {missing}; found {sorted(available)}")

    table = ds.to_table(columns=wanted)
    cols: dict[str, np.ndarray] = {
        "episode_idx": _arrow_col_to_numpy(table[ep_col], np.int64).reshape(-1),
        "step_idx": _arrow_col_to_numpy(table["step_idx"], np.int64).reshape(-1),
        "action": _arrow_col_to_numpy(table["action"], np.float32),
    }
    for opt in ("proprio", "state", "qpos", "qvel"):
        if opt in wanted:
            cols[opt] = _arrow_col_to_numpy(table[opt], np.float32)

    state_key = "state" if "state" in cols else ("qpos" if "qpos" in cols else "state")
    extra_keys = tuple(k for k in ("qpos", "qvel") if k in cols and k != state_key)
    return _save_manifests_from_columns(
        cols=cols,
        out_dir=out_dir,
        dataset_name=dataset_name,
        eval_seeds=eval_seeds,
        num_eval=num_eval,
        goal_offset_steps=goal_offset_steps,
        eval_budget=eval_budget,
        val_fraction=val_fraction,
        split_seed=split_seed,
        state_key=state_key,
        extra_keys=extra_keys,
        max_train_episodes=max_train_episodes,
        max_val_episodes=max_val_episodes,
    )


def load_ogbench_npz_to_manifests(
    npz_path: str | Path,
    out_dir: str | Path,
    dataset_name: str = "cube-single-play-v0",
    eval_seeds: Sequence[int] = (42, 43, 44),
    num_eval: int = 50,
    goal_offset_steps: int = 25,
    eval_budget: int = 50,
    val_fraction: float = 0.1,
    split_seed: int = 0,
    max_train_episodes: int | None = 120,
    max_val_episodes: int | None = 20,
    cube_qpos_slice: slice = slice(14, 17),
    cube_quat_slice: slice = slice(17, 21),
    min_goal_state_dist: float = 0.0,
) -> dict[str, Any]:
    """Convert a lightweight OGBench state-only ``.npz`` dataset to disjoint manifests.

    Expects OGBench keys ``observations``, ``actions``, ``terminals``, and
    optionally ``qpos`` / ``qvel`` (or reconstructs qpos/qvel indices when present).
    """
    src = Path(npz_path)
    if not src.is_file():
        raise FileNotFoundError(f"OGBench NPZ file not found: {src}")
    data = np.load(src)
    keys = set(data.files)
    if "actions" not in keys:
        raise ValueError(f"Expected 'actions' in {src}, found keys: {sorted(keys)}")

    actions = np.asarray(data["actions"], dtype=np.float32)
    n_rows = actions.shape[0]
    terminals = (
        np.asarray(data["terminals"]).reshape(-1).astype(bool)
        if "terminals" in keys
        else np.zeros(n_rows, dtype=bool)
    )
    if "timeouts" in keys:
        dones = terminals | np.asarray(data["timeouts"]).reshape(-1).astype(bool)
    else:
        dones = terminals

    # Compute episode_idx and step_idx from trajectory boundaries
    ep_idx = np.zeros(n_rows, dtype=np.int64)
    step_idx = np.zeros(n_rows, dtype=np.int64)
    cur_ep = 0
    cur_st = 0
    for i in range(n_rows):
        ep_idx[i] = cur_ep
        step_idx[i] = cur_st
        if dones[i]:
            cur_ep += 1
            cur_st = 0
        else:
            cur_st += 1

    cols: dict[str, np.ndarray] = {
        "episode_idx": ep_idx,
        "step_idx": step_idx,
        "action": actions,
    }
    if "qpos" in keys:
        qpos = np.asarray(data["qpos"], dtype=np.float32)
        cols["qpos"] = qpos
        if qpos.shape[-1] >= cube_quat_slice.stop:
            cols["block_pos"] = qpos[:, cube_qpos_slice].copy()
            cols["block_quat"] = qpos[:, cube_quat_slice].copy()
    if "qvel" in keys:
        cols["qvel"] = np.asarray(data["qvel"], dtype=np.float32)
    if "observations" in keys:
        obs = np.asarray(data["observations"], dtype=np.float32)
        cols["proprio"] = obs
        if "qpos" not in cols:
            cols["state"] = obs
    if "qpos" in cols:
        state_key = "qpos"
        extra_keys = tuple(k for k in ("qvel", "block_pos", "block_quat") if k in cols)
    else:
        state_key = "state"
        extra_keys = ()

    return _save_manifests_from_columns(
        cols=cols,
        out_dir=out_dir,
        dataset_name=dataset_name,
        eval_seeds=eval_seeds,
        num_eval=num_eval,
        goal_offset_steps=goal_offset_steps,
        eval_budget=eval_budget,
        val_fraction=val_fraction,
        split_seed=split_seed,
        state_key=state_key,
        extra_keys=extra_keys,
        max_train_episodes=max_train_episodes,
        max_val_episodes=max_val_episodes,
        min_goal_state_dist=min_goal_state_dist,
        goal_dist_key="block_pos" if "block_pos" in cols else None,
    )
