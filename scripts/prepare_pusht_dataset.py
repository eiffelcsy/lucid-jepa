"""Prepare disjoint Push-T manifests from ``librakevin/lewm-pusht`` (Lance) or HDF5.

Default ``--source lance`` reads only non-pixel columns (``episode_idx``,
``step_idx``, ``action``, ``proprio``, ``state``) from ``librakevin/lewm-pusht``
(exact conversion of ``quentinll/lewm-pusht``: 18,685 episodes, 2,336,736 steps).
If remote ``hf://`` columnar reads are unavailable, it downloads the repo to a
temporary directory (~14.3 GB), builds compact manifests under
``data/pusht_manifests/``, and deletes the temporary directory immediately.
"""

from __future__ import annotations

import argparse
import json
import shutil
import urllib.request
from pathlib import Path

import zstandard as zstd

from lucid_jepa.data.lewm_dataset import (
    build_disjoint_manifests,
    build_disjoint_manifests_from_lance,
)

PUSHT_LANCE_REPO = "librakevin/lewm-pusht"
PUSHT_HF_URL = (
    "https://huggingface.co/datasets/quentinll/lewm-pusht/resolve/main/pusht_expert_train.h5.zst"
)
DEFAULT_MAX_RAW_GIB = 22.0
MIN_FREE_GIB = 3.0


def _locate_lance_subdir(repo_id: str) -> str:
    from huggingface_hub import HfApi

    api = HfApi()
    entries = list(api.list_repo_tree(repo_id=repo_id, repo_type="dataset", recursive=False))
    for item in entries:
        path = getattr(item, "path", "")
        if path.endswith(".lance"):
            return path
    return "pusht_expert_train.lance"


def _download_and_extract_lance(
    repo_id: str,
    out_dir: Path,
    tmp_dir: Path,
    num_eval: int,
    goal_offset_steps: int,
    eval_budget: int,
    max_train_episodes: int | None,
    max_val_episodes: int | None,
    keep_raw: bool,
) -> dict:
    lance_subdir = _locate_lance_subdir(repo_id)
    remote_uri = f"hf://datasets/{repo_id}/{lance_subdir}"
    print(f"[lance] Detected Lance path: {lance_subdir}", flush=True)

    # First attempt direct remote columnar read (downloads zero pixel bytes)
    try:
        print(f"[lance] Trying remote columnar read from {remote_uri} ...", flush=True)
        return build_disjoint_manifests_from_lance(
            lance_path_or_uri=remote_uri,
            out_dir=out_dir,
            dataset_name="pusht_expert_train",
            eval_seeds=(42, 43, 44),
            num_eval=num_eval,
            goal_offset_steps=goal_offset_steps,
            eval_budget=eval_budget,
            max_train_episodes=max_train_episodes,
            max_val_episodes=max_val_episodes,
        )
    except Exception as exc:
        print(
            f"[lance] Remote read failed ({type(exc).__name__}: {exc}); "
            "falling back to local snapshot download.",
            flush=True,
        )

    from huggingface_hub import snapshot_download

    free_gib = shutil.disk_usage(Path(".")).free / (1024**3)
    print(f"[lance] Disk free before snapshot_download: {free_gib:.2f} GiB", flush=True)
    if free_gib < 18.0:
        raise RuntimeError(
            f"Need at least 18 GiB free to download {repo_id} (~14.3 GB), got {free_gib:.2f} GiB."
        )

    tmp_dir.mkdir(parents=True, exist_ok=True)
    try:
        # Try skipping only non-essential files; Lance requires manifest/versions/data
        snapshot_download(
            repo_id=repo_id,
            repo_type="dataset",
            local_dir=str(tmp_dir),
            allow_patterns=[f"{lance_subdir}/**", "README.md"],
        )
        local_lance = tmp_dir / lance_subdir
        if not local_lance.exists():
            # Fallback if repo root itself is a lance dataset
            candidates = list(tmp_dir.rglob("*.lance"))
            if not candidates:
                raise FileNotFoundError(f"No .lance directory found under {tmp_dir}")
            local_lance = candidates[0]
        print(f"[lance] Building disjoint manifests from {local_lance} ...", flush=True)
        return build_disjoint_manifests_from_lance(
            lance_path_or_uri=local_lance,
            out_dir=out_dir,
            dataset_name="pusht_expert_train",
            eval_seeds=(42, 43, 44),
            num_eval=num_eval,
            goal_offset_steps=goal_offset_steps,
            eval_budget=eval_budget,
            max_train_episodes=max_train_episodes,
            max_val_episodes=max_val_episodes,
        )
    finally:
        if not keep_raw and tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)
            print(f"[cleanup] Removed temporary Lance directory {tmp_dir}", flush=True)


def _probe_zstd_header(url: str) -> tuple[int | None, int | None]:
    req = urllib.request.Request(url, headers={"Range": "bytes=0-63"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        header = resp.read()
        content_range = resp.headers.get("Content-Range", "")
        total_comp = None
        if "/" in content_range:
            tail = content_range.rsplit("/", 1)[-1].strip()
            if tail.isdigit():
                total_comp = int(tail)
        elif resp.headers.get("Content-Length", "").isdigit():
            total_comp = int(resp.headers["Content-Length"])

    uncomp_size: int | None = None
    try:
        frame_params = zstd.get_frame_parameters(header)
        if frame_params.content_size not in (0, zstd.CONTENTSIZE_UNKNOWN):
            uncomp_size = int(frame_params.content_size)
    except zstd.ZstdError:
        uncomp_size = None
    return total_comp, uncomp_size


def _stream_download_decompress(
    url: str,
    dest_h5: Path,
    max_raw_bytes: int,
    min_free_bytes: int,
) -> int:
    dest_h5.parent.mkdir(parents=True, exist_ok=True)
    dctx = zstd.ZstdDecompressor()
    req = urllib.request.Request(url)
    written = 0
    chunk_size = 4 * 1024 * 1024
    last_report_gb = 0.0

    try:
        with urllib.request.urlopen(req, timeout=60) as resp, dest_h5.open("wb") as out_f:
            with dctx.stream_reader(resp, read_across_frames=True) as reader:
                while True:
                    chunk = reader.read(chunk_size)
                    if not chunk:
                        break
                    out_f.write(chunk)
                    written += len(chunk)

                    if written > max_raw_bytes:
                        raise RuntimeError(
                            f"Aborted: uncompressed .h5 exceeded limit "
                            f"({written / 1e9:.2f} GB > {max_raw_bytes / 1e9:.2f} GB)."
                        )
                    free_bytes = shutil.disk_usage(dest_h5.parent).free
                    if free_bytes < min_free_bytes:
                        raise RuntimeError(
                            f"Aborted: low disk space "
                            f"({free_bytes / (1024**3):.2f} GiB < "
                            f"{min_free_bytes / (1024**3):.2f} GiB)."
                        )
                    cur_gb = written / (1024**3)
                    if cur_gb - last_report_gb >= 1.0:
                        print(
                            f"[stream] wrote {cur_gb:.2f} GiB "
                            f"(free: {free_bytes / (1024**3):.2f} GiB)",
                            flush=True,
                        )
                        last_report_gb = cur_gb
    except Exception:
        if dest_h5.exists():
            dest_h5.unlink()
        raise
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=("lance", "h5"), default="lance")
    parser.add_argument("--lance-repo", default=PUSHT_LANCE_REPO)
    parser.add_argument("--from-lance", type=Path, default=None, help="Local .lance directory")
    parser.add_argument("--url", default=PUSHT_HF_URL)
    parser.add_argument("--from-h5", type=Path, default=None, help="Local .h5 file")
    parser.add_argument("--out-dir", type=Path, default=Path("data/pusht_manifests"))
    parser.add_argument("--tmp-dir", type=Path, default=Path("data/_tmp_pusht_lance"))
    parser.add_argument("--tmp-h5", type=Path, default=Path("data/_tmp_pusht_expert_train.h5"))
    parser.add_argument("--max-raw-gib", type=float, default=DEFAULT_MAX_RAW_GIB)
    parser.add_argument("--min-free-gib", type=float, default=MIN_FREE_GIB)
    parser.add_argument("--keep-raw", action="store_true")
    parser.add_argument("--probe-only", action="store_true")
    parser.add_argument("--num-eval", type=int, default=50)
    parser.add_argument("--goal-offset-steps", type=int, default=25)
    parser.add_argument("--eval-budget", type=int, default=50)
    parser.add_argument("--max-train-episodes", type=int, default=500)
    parser.add_argument("--max-val-episodes", type=int, default=80)
    args = parser.parse_args()

    if args.from_lance is not None:
        meta = build_disjoint_manifests_from_lance(
            lance_path_or_uri=args.from_lance,
            out_dir=args.out_dir,
            dataset_name="pusht_expert_train",
            eval_seeds=(42, 43, 44),
            num_eval=args.num_eval,
            goal_offset_steps=args.goal_offset_steps,
            eval_budget=args.eval_budget,
            max_train_episodes=args.max_train_episodes,
            max_val_episodes=args.max_val_episodes,
        )
    elif args.source == "lance" and args.from_h5 is None:
        if args.probe_only:
            subdir = _locate_lance_subdir(args.lance_repo)
            print(f"[probe] repo={args.lance_repo} lance_subdir={subdir}")
            return
        meta = _download_and_extract_lance(
            repo_id=args.lance_repo,
            out_dir=args.out_dir,
            tmp_dir=args.tmp_dir,
            num_eval=args.num_eval,
            goal_offset_steps=args.goal_offset_steps,
            eval_budget=args.eval_budget,
            max_train_episodes=args.max_train_episodes,
            max_val_episodes=args.max_val_episodes,
            keep_raw=args.keep_raw,
        )
    elif args.from_h5 is not None:
        meta = build_disjoint_manifests(
            h5_path=args.from_h5,
            out_dir=args.out_dir,
            dataset_name="pusht_expert_train",
            eval_seeds=(42, 43, 44),
            num_eval=args.num_eval,
            goal_offset_steps=args.goal_offset_steps,
            eval_budget=args.eval_budget,
            max_train_episodes=args.max_train_episodes,
            max_val_episodes=args.max_val_episodes,
        )
    else:
        comp_bytes, uncomp_bytes = _probe_zstd_header(args.url)
        free_bytes = shutil.disk_usage(Path(".")).free
        print(
            f"[probe] compressed={comp_bytes / (1024**3) if comp_bytes else None} GiB | "
            f"uncompressed={uncomp_bytes / (1024**3) if uncomp_bytes else 'unknown'} GiB | "
            f"disk_free={free_bytes / (1024**3):.2f} GiB"
        )
        if args.probe_only:
            return
        max_raw_bytes = int(args.max_raw_gib * (1024**3))
        min_free_bytes = int(args.min_free_gib * (1024**3))
        if uncomp_bytes is not None and uncomp_bytes > max_raw_bytes:
            raise RuntimeError(
                f"Uncompressed size {uncomp_bytes / (1024**3):.2f} GiB exceeds "
                f"--max-raw-gib={args.max_raw_gib:.1f}."
            )
        _stream_download_decompress(args.url, args.tmp_h5, max_raw_bytes, min_free_bytes)
        try:
            meta = build_disjoint_manifests(
                h5_path=args.tmp_h5,
                out_dir=args.out_dir,
                dataset_name="pusht_expert_train",
                eval_seeds=(42, 43, 44),
                num_eval=args.num_eval,
                goal_offset_steps=args.goal_offset_steps,
                eval_budget=args.eval_budget,
                max_train_episodes=args.max_train_episodes,
                max_val_episodes=args.max_val_episodes,
            )
        finally:
            if not args.keep_raw and args.tmp_h5.exists():
                args.tmp_h5.unlink()

    print(f"[manifests] Saved to {args.out_dir}:")
    print(json.dumps({k: v for k, v in meta.items() if k != "action_scaler"}, indent=2))


if __name__ == "__main__":
    main()
