"""Multi-seed ablation sweep orchestrator for Lucid-TTA v3 vs. official OpTTA."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from lucid_jepa.eval_stats import aggregate_condition_vs_baseline, load_episode_records_jsonl

ARM_ORDER: tuple[str, ...] = (
    "frozen",
    "adajepa",
    "optta_r1",
    "optta_r2",
    "optta_r5",
    "lucid_v3_gate",
    "lucid_v3_explore",
    "lucid_v3_multistep_uniform",
    "lucid_v3_replay_only",
    "lucid_v3_full",
)

ARM_COLORS: dict[str, str] = {
    "frozen": "#475569",
    "adajepa": "#64748b",
    "optta_r1": "#f59e0b",
    "optta_r2": "#ea580c",
    "optta_r5": "#dc2626",
    "lucid_v3_gate": "#0d9488",
    "lucid_v3_explore": "#2563eb",
    "lucid_v3_multistep_uniform": "#9333ea",
    "lucid_v3_replay_only": "#c026d3",
    "lucid_v3_full": "#16a34a",
}


def build_arm_args(arm: str, surprise_ref_loss: float) -> list[str]:
    """Return CLI flags for one standardized arm in the v3 vs. official OpTTA ladder."""
    if arm == "frozen":
        return ["--method", "optta", "--steps", "0", "--rho", "0.0"]
    if arm == "adajepa":
        return ["--method", "optta", "--steps", "1", "--rho", "0.0"]
    if arm == "optta_r1":
        return ["--method", "optta", "--steps", "1", "--rho", "1.0"]
    if arm == "optta_r2":
        return ["--method", "optta", "--steps", "1", "--rho", "2.0"]
    if arm == "optta_r5":
        return ["--method", "optta", "--steps", "1", "--rho", "5.0"]
    if arm == "lucid_v3_gate":
        return [
            "--method",
            "lucid_v3",
            "--steps",
            "1",
            "--rho",
            "2.0",
            "--use-surprise-gate",
            "--surprise-ref-loss",
            str(surprise_ref_loss),
            "--epistemic-weight",
            "0.0",
            "--no-use-multistep-replay",
        ]
    if arm == "lucid_v3_explore":
        return [
            "--method",
            "lucid_v3",
            "--steps",
            "1",
            "--rho",
            "2.0",
            "--use-surprise-gate",
            "--surprise-ref-loss",
            str(surprise_ref_loss),
            "--epistemic-weight",
            "0.15",
            "--epistemic-mc-samples",
            "4",
            "--epistemic-min-surprise",
            "0.5",
            "--epistemic-sign",
            "-1.0",
            "--no-use-multistep-replay",
        ]
    if arm == "lucid_v3_multistep_uniform":
        return [
            "--method",
            "lucid_v3",
            "--steps",
            "1",
            "--rho",
            "2.0",
            "--no-use-surprise-gate",
            "--epistemic-weight",
            "0.0",
            "--use-multistep-replay",
            "--replay-horizon",
            "3",
            "--replay-priority-gamma",
            "0.0",
        ]
    if arm == "lucid_v3_replay_only":
        return [
            "--method",
            "lucid_v3",
            "--steps",
            "1",
            "--rho",
            "2.0",
            "--no-use-surprise-gate",
            "--epistemic-weight",
            "0.0",
            "--use-multistep-replay",
            "--replay-horizon",
            "3",
            "--replay-priority-gamma",
            "1.0",
        ]
    if arm == "lucid_v3_full":
        return [
            "--method",
            "lucid_v3",
            "--steps",
            "1",
            "--rho",
            "2.0",
            "--use-surprise-gate",
            "--surprise-ref-loss",
            str(surprise_ref_loss),
            "--epistemic-weight",
            "0.15",
            "--epistemic-mc-samples",
            "4",
            "--epistemic-min-surprise",
            "0.5",
            "--epistemic-sign",
            "-1.0",
            "--use-multistep-replay",
            "--replay-horizon",
            "3",
            "--replay-priority-gamma",
            "1.0",
        ]
    raise ValueError(f"Unknown arm '{arm}'. Choose from {ARM_ORDER}.")


def build_suite_spec(suite: str) -> dict[str, Any]:
    """Return environment, asset, and shift settings for a named Lucid-TTA v3 suite."""
    pusht_common: dict[str, Any] = {
        "env": "pusht",
        "lewm_hf_dir": "checkpoints/lewm-pusht",
        "probe_ckpt": "checkpoints/pusht_probe_v2.pt",
        "scaler_path": "data/pusht_manifests/action_scaler.json",
        "audit_dataset": "outputs/audit_datasets/pusht_audit_100.pt",
        "manifest_template": "data/pusht_manifests/eval_seed_{seed}.npz",
        "surprise_ref_loss": 0.031,
        "extra_args": [],
    }
    if suite == "pusht_clean_v3":
        return {**pusht_common, "extra_args": ["--corruption", "none"]}
    if suite == "pusht_blur4_v3":
        return {
            **pusht_common,
            "extra_args": ["--corruption", "blur", "--corruption-level", "4.0"],
        }
    if suite == "pusht_dark_v3":
        return {
            **pusht_common,
            "extra_args": ["--corruption", "dark", "--corruption-level", "0.5"],
        }
    if suite == "pusht_snp_v3":
        return {
            **pusht_common,
            "extra_args": ["--corruption", "snp", "--corruption-level", "0.05"],
        }
    if suite == "pusht_dynshift_v3":
        return {
            **pusht_common,
            "extra_args": [
                "--corruption",
                "none",
                "--block-mass-scale",
                "1.5",
                "--action-gain-scale",
                "0.8",
            ],
        }
    if suite == "tworoom_v3":
        return {
            "env": "tworoom",
            "lewm_hf_dir": "checkpoints/lewm-tworooms",
            "probe_ckpt": "checkpoints/tworoom_probe_v2.pt",
            "scaler_path": "data/tworoom_manifests/action_scaler.json",
            "audit_dataset": "outputs/audit_datasets/tworoom_audit_100.pt",
            "manifest_template": "data/tworoom_manifests/eval_seed_{seed}.npz",
            "surprise_ref_loss": 0.0,  # auto-calibrated from first segment EMA
            "extra_args": ["--tworoom-backend", "swm", "--corruption", "none"],
        }
    if suite == "cube_dynshift_v3":
        return {
            "env": "ogbench_cube",
            "lewm_hf_dir": "checkpoints/lewm-cube",
            "probe_ckpt": "checkpoints/cube_expert_probe_v2.pt",
            "scaler_path": "data/cube_expert_manifests/action_scaler.json",
            "audit_dataset": "outputs/audit_datasets/cube_expert_audit_100.pt",
            "manifest_template": "data/cube_expert_manifests/eval_seed_{seed}.npz",
            "surprise_ref_loss": 0.0,  # auto-calibrated from first segment EMA
            "extra_args": [
                "--corruption",
                "none",
                "--cube-mass-scale",
                "2.0",
                "--cube-friction-scale",
                "0.5",
                "--action-gain-scale",
                "0.8",
            ],
        }
    raise ValueError(f"Unknown suite '{suite}'. Choose from {ALL_V3_SUITES}.")


ALL_V3_SUITES: tuple[str, ...] = (
    "pusht_clean_v3",
    "pusht_blur4_v3",
    "pusht_dark_v3",
    "pusht_snp_v3",
    "pusht_dynshift_v3",
    "tworoom_v3",
    "cube_dynshift_v3",
)


def _write_pareto_svg(
    out_path: Path, title: str, stats: dict[str, dict[str, Any]]
) -> None:
    pts: list[tuple[str, float, float]] = []
    for arm, st in stats.items():
        sr = float(st["success_ci"]["mean"])
        hds_key = "matched_hds_ci" if "matched_hds_ci" in st else "onpolicy_hds_ci"
        hds = float(st[hds_key]["mean"])
        pts.append((arm, hds, sr))
    if not pts:
        return

    w, h = 840, 440
    pad_l, pad_r, pad_t, pad_b = 70, 250, 50, 60
    xs = [p[1] for p in pts]
    ys = [p[2] for p in pts]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = max(0.0, min(ys) - 0.08), min(1.0, max(ys) + 0.08)
    dx = max(x_max - x_min, 0.01)
    x_min -= 0.15 * dx
    x_max += 0.15 * dx
    if y_max - y_min < 0.1:
        mid = 0.5 * (y_min + y_max)
        y_min, y_max = max(0.0, mid - 0.05), min(1.0, mid + 0.05)

    def sx(v: float) -> float:
        return pad_l + (v - x_min) / (x_max - x_min) * (w - pad_l - pad_r)

    def sy(v: float) -> float:
        return h - pad_b - (v - y_min) / (y_max - y_min) * (h - pad_t - pad_b)

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
        'style="font-family: -apple-system, sans-serif; background: #fff;">',
        f'<text x="{w / 2 - 40:.1f}" y="28" text-anchor="middle" font-size="15" '
        f'font-weight="600" fill="#0f172a">{title}</text>',
        f'<line x1="{pad_l}" y1="{h - pad_b}" x2="{w - pad_r}" y2="{h - pad_b}" '
        'stroke="#94a3b8" stroke-width="1"/>',
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{h - pad_b}" '
        'stroke="#94a3b8" stroke-width="1"/>',
        f'<text x="{(pad_l + w - pad_r) / 2:.1f}" y="{h - 18}" text-anchor="middle" '
        'font-size="12" fill="#334155">Matched HDS (lower is better)</text>',
        f'<text x="20" y="{(pad_t + h - pad_b) / 2:.1f}" text-anchor="middle" '
        f'font-size="12" fill="#334155" transform="rotate(-90 20 {(pad_t + h - pad_b) / 2:.1f})">'
        'Success Rate (higher is better)</text>',
    ]
    for i, (arm, hds, sr) in enumerate(pts):
        col = ARM_COLORS.get(arm, "#334155")
        cx, cy = sx(hds), sy(sr)
        lines.append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="7" fill="{col}" fill-opacity="0.9"/>'
        )
        lines.append(
            f'<text x="{cx + 10:.1f}" y="{cy + 4:.1f}" font-size="10.5" fill="#1e293b">{arm}</text>'
        )
        ly = pad_t + 16 + i * 20
        lines.append(f'<circle cx="{w - pad_r + 22}" cy="{ly}" r="5" fill="{col}"/>')
        lines.append(
            f'<text x="{w - pad_r + 34}" y="{ly + 4}" font-size="11" fill="#334155">'
            f'{arm} ({sr:.2f})</text>'
        )
    lines.append("</svg>")
    out_path.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=ALL_V3_SUITES, required=True)
    parser.add_argument("--seeds", default="42,43,44,45,46")
    parser.add_argument("--num-episodes", type=int, default=50)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--arms", default=None, help="Optional comma-separated arm subset.")
    parser.add_argument("--max-steps", type=int, default=30)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    arms = [a.strip() for a in args.arms.split(",") if a.strip()] if args.arms else list(ARM_ORDER)
    for a in arms:
        if a not in ARM_ORDER:
            raise ValueError(f"Unknown arm '{a}'. Choose from {ARM_ORDER}.")

    spec = build_suite_spec(args.suite)
    out_dir = args.out_dir or (Path("outputs/phase3/lucid_v3") / args.suite)
    runs_dir = out_dir / "runs"

    commands: list[tuple[str, int, Path, list[str]]] = []
    for arm in arms:
        for seed in seeds:
            manifest_path = spec["manifest_template"].format(seed=seed)
            out_json = runs_dir / f"{arm}_seed{seed}.json"
            out_jsonl = runs_dir / f"{arm}_seed{seed}.jsonl"
            cmd = [
                sys.executable,
                "scripts/audit_official_optta.py",
                "--env",
                spec["env"],
                "--lewm-hf-dir",
                spec["lewm_hf_dir"],
                "--probe-ckpt",
                spec["probe_ckpt"],
                "--scaler-path",
                spec["scaler_path"],
                "--audit-dataset",
                spec["audit_dataset"],
                "--manifest-path",
                manifest_path,
                "--device",
                args.device,
                "--seed",
                str(seed),
                "--num-episodes",
                str(args.num_episodes),
                "--max-steps",
                str(args.max_steps),
                *spec["extra_args"],
                *build_arm_args(arm, float(spec["surprise_ref_loss"])),
                "--output-json",
                str(out_json),
                "--episode-records-path",
                str(out_jsonl),
            ]
            commands.append((arm, seed, out_jsonl, cmd))

    if args.dry_run:
        print(f"[dry-run] suite={args.suite} env={spec['env']} arms={arms} seeds={seeds}")
        for key in ("lewm_hf_dir", "probe_ckpt", "scaler_path", "audit_dataset"):
            p = Path(spec[key])
            status = "EXISTS" if p.exists() else "MISSING"
            print(f"  asset {key}={p} [{status}]")
        for seed in seeds:
            mp = Path(spec["manifest_template"].format(seed=seed))
            print(f"  asset manifest(seed={seed})={mp} [{'EXISTS' if mp.exists() else 'MISSING'}]")
        for arm, seed, _, cmd in commands:
            print(f"  [{arm} s={seed}] {' '.join(cmd)}")
        return

    runs_dir.mkdir(parents=True, exist_ok=True)
    if not args.skip_eval:
        for arm, seed, out_jsonl, cmd in commands:
            if args.resume and out_jsonl.is_file():
                print(f"[skip] {arm} seed={seed} (exists: {out_jsonl})")
                continue
            print(f"[run] {arm} seed={seed}")
            subprocess.run(cmd, check=True)

    # Aggregate paired statistics vs. frozen, adajepa, and optta_r1
    arm_records: dict[str, list[dict[str, Any]]] = {}
    for arm in arms:
        recs: list[dict[str, Any]] = []
        for seed in seeds:
            p = runs_dir / f"{arm}_seed{seed}.jsonl"
            if p.is_file():
                recs.extend(load_episode_records_jsonl(p))
        if recs:
            arm_records[arm] = recs

    refs = {
        ref_name: arm_records[ref_name]
        for ref_name in ("frozen", "adajepa", "optta_r1", "optta_r2")
        if ref_name in arm_records
    }
    stats_vs_frozen: dict[str, dict[str, Any]] = {}
    stats_vs_adajepa: dict[str, dict[str, Any]] = {}
    stats_vs_optta_r1: dict[str, dict[str, Any]] = {}
    stats_vs_optta_r2: dict[str, dict[str, Any]] = {}

    for arm, recs in arm_records.items():
        if "frozen" in refs:
            stats_vs_frozen[arm] = aggregate_condition_vs_baseline(recs, refs["frozen"])
        if "adajepa" in refs:
            stats_vs_adajepa[arm] = aggregate_condition_vs_baseline(recs, refs["adajepa"])
        if "optta_r1" in refs:
            stats_vs_optta_r1[arm] = aggregate_condition_vs_baseline(recs, refs["optta_r1"])
        if "optta_r2" in refs:
            stats_vs_optta_r2[arm] = aggregate_condition_vs_baseline(recs, refs["optta_r2"])

    summary: dict[str, Any] = {
        "suite": args.suite,
        "seeds": seeds,
        "num_episodes_per_seed": args.num_episodes,
        "arms": list(arm_records.keys()),
        "vs_frozen": stats_vs_frozen,
        "vs_adajepa": stats_vs_adajepa,
        "vs_optta_r1": stats_vs_optta_r1,
        "vs_optta_r2": stats_vs_optta_r2,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    primary = stats_vs_frozen or stats_vs_optta_r1 or stats_vs_optta_r2 or stats_vs_adajepa
    csv_path = out_dir / "summary.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "arm",
                "n",
                "sr",
                "dsr_vs_frozen",
                "dsr_vs_optta_r1",
                "dsr_vs_optta_r2",
                "err",
                "sat",
                "onpolicy_hds",
                "matched_hds",
                "dmhds_vs_frozen",
                "wh_delta_ci",
                "surprise",
                "lr_eff",
                "rho_eff",
                "epistemic_u",
            ]
        )
        for arm in primary:
            st = primary[arm]
            dsr_f = (
                stats_vs_frozen[arm]["vs_baseline"].get("success", {}).get("mean_diff", "")
                if arm in stats_vs_frozen
                else ""
            )
            dsr_o = (
                stats_vs_optta_r1[arm]["vs_baseline"].get("success", {}).get("mean_diff", "")
                if arm in stats_vs_optta_r1
                else ""
            )
            dsr_o2 = (
                stats_vs_optta_r2[arm]["vs_baseline"].get("success", {}).get("mean_diff", "")
                if arm in stats_vs_optta_r2
                else ""
            )
            dmhds_f = (
                stats_vs_frozen[arm]["vs_baseline"].get("matched_hds", {}).get("mean_diff", "")
                if arm in stats_vs_frozen
                else ""
            )
            wh_dc = st.get("wireheading", {}).get("wh_delta_ci", "")
            writer.writerow(
                [
                    arm,
                    st["num_episodes"],
                    st["success_ci"]["mean"],
                    dsr_f,
                    dsr_o,
                    dsr_o2,
                    st.get("block_pos_err_ci", {}).get("mean", ""),
                    st.get("sat_ci", {}).get("mean", ""),
                    st.get("onpolicy_hds_ci", {}).get("mean", ""),
                    st.get("matched_hds_ci", {}).get("mean", ""),
                    dmhds_f,
                    wh_dc,
                    st.get("lucid_v3_surprise_ci", {}).get("mean", ""),
                    st.get("lucid_v3_lr_eff_ci", {}).get("mean", ""),
                    st.get("lucid_v3_rho_eff_ci", {}).get("mean", ""),
                    st.get("lucid_v3_epistemic_u_ci", {}).get("mean", ""),
                ]
            )

    _write_pareto_svg(out_dir / "pareto_frontier.svg", f"Lucid-TTA v3: {args.suite}", primary)
    print(f"Wrote {out_dir}/summary.json, summary.csv, pareto_frontier.svg")


if __name__ == "__main__":
    main()
