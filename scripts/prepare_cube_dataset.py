"""Prepare disjoint OGBench-Cube manifests from lightweight state-only ``.npz``.

Downloads ``cube-single-play-v0.npz`` via ``ogbench`` (if not already present)
and writes compact disjoint manifests under ``data/cube_manifests/`` matching
the exact Push-T manifest schema.
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

from lucid_jepa.data.lewm_dataset import load_ogbench_npz_to_manifests

OGBENCH_CUBE_URLS = (
    "https://rail.eecs.berkeley.edu/datasets/ogbench/cube-single-play-v0.npz",
    "https://huggingface.co/datasets/seohongpark/ogbench/resolve/main/cube-single-play-v0.npz",
)


def _download_npz(dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    # Try ogbench's own dataset downloader first
    try:
        import ogbench

        res = ogbench.make_env_and_datasets(
            "cube-single-play-v0",
            env_only=False,
            dataset_dir=str(dest.parent),
            compact_dataset=True,
        )
        del res
        found = list(dest.parent.glob("cube-single-play*.npz"))
        if found:
            return found[0]
    except Exception as exc:
        print(f"[ogbench] make_env_and_datasets fallback ({type(exc).__name__}: {exc})")

    for url in OGBENCH_CUBE_URLS:
        try:
            print(f"[download] Trying {url} -> {dest} ...")
            urllib.request.urlretrieve(url, dest)
            if dest.is_file() and dest.stat().st_size > 1024:
                return dest
        except Exception as exc:
            print(f"[download] Failed {url}: {exc}")
    raise RuntimeError("Could not download OGBench cube-single-play-v0.npz.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--npz-path", type=Path, default=Path("data/_tmp_cube/cube-single-play-v0.npz")
    )
    parser.add_argument("--out-dir", type=Path, default=Path("data/cube_manifests"))
    parser.add_argument("--num-eval", type=int, default=50)
    parser.add_argument("--goal-offset-steps", type=int, default=25)
    parser.add_argument("--eval-budget", type=int, default=50)
    parser.add_argument("--max-train-episodes", type=int, default=120)
    parser.add_argument("--max-val-episodes", type=int, default=20)
    args = parser.parse_args()

    npz_path = args.npz_path
    if not npz_path.is_file():
        npz_path = _download_npz(npz_path)

    meta = load_ogbench_npz_to_manifests(
        npz_path=npz_path,
        out_dir=args.out_dir,
        dataset_name="cube-single-play-v0",
        eval_seeds=(42, 43, 44),
        num_eval=args.num_eval,
        goal_offset_steps=args.goal_offset_steps,
        eval_budget=args.eval_budget,
        max_train_episodes=args.max_train_episodes,
        max_val_episodes=args.max_val_episodes,
    )
    print(f"[manifests] Saved OGBench-Cube manifests to {args.out_dir}:")
    print(json.dumps({k: v for k, v in meta.items() if k != "action_scaler"}, indent=2))


if __name__ == "__main__":
    main()
