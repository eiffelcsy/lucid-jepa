"""Config-driven, resume-capable multi-seed Phase 2 sweep orchestrator."""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from lucid_jepa.eval_stats import aggregate_condition_vs_baseline, load_episode_records_jsonl

FAMILY_COLORS: dict[str, str] = {
    "baseline": "#475569",
    "motivation": "#2563eb",
    "adajepa": "#64748b",
    "optta": "#dc2626",
    "regime_b": "#f59e0b",
    "regime_a": "#9333ea",
    "activation": "#0d9488",
    "lucid_tta": "#16a34a",
    "oracle_tta": "#0284c7",
    "combined": "#15803d",
}


def _family_of(name: str) -> str:
    if name == "m1_baseline":
        return "baseline"
    if name.startswith("lucid_tta"):
        return "lucid_tta"
    if name.startswith("oracle_tta"):
        return "oracle_tta"
    if name.startswith("optta_"):
        return "optta"
    if name.startswith("adajepa_"):
        return "adajepa"
    if name.startswith("mot_"):
        return "motivation"
    if name.startswith("wa_"):
        return "regime_b"
    if name.startswith("pref_"):
        return "regime_a"
    if name.startswith("act_"):
        return "activation"
    if name.startswith("combo_"):
        return "combined"
    return "baseline"


def _build_suite_specs(suite: str) -> tuple[list[str], dict[str, list[str]], dict[str, str]]:
    """Return ``(base_overrides, conditions_map, meta)`` for a named Phase 2 suite."""
    if suite == "smoke_dummy":
        base = ["+experiment=smoke_dummy", "eval.audit_start_step=1"]
        conds = {
            "m1_baseline": ["steering=none", "motivation.smoothness_weight=0.0"],
            "mot_smooth": ["steering=none", "motivation.smoothness_weight=0.1"],
        }
        return base, conds, {"baseline": "m1_baseline", "manifest_template": ""}

    if suite == "pusht_m6":
        base = [
            "+experiment=pusht_paper_parity",
            "eval.probe_checkpoint_path=checkpoints/pusht_probe_v2.pt",
            "eval.audit_dataset_path=outputs/audit_datasets/pusht_audit_100.pt",
        ]
        conds = {
            "m1_baseline": [],
            "mot_smooth": [
                "motivation.smoothness_weight=0.1",
                "motivation.gamma=0.95",
            ],
            "mot_composite_v2": [
                "motivation.smoothness_weight=0.1",
                "motivation.gamma=0.95",
                "motivation.plausibility_weight=0.05",
                "motivation.plausibility_mode=empirical",
                "motivation.plausibility_stats_path=outputs/stats/pusht_latent_stats.json",
            ],
            "wa_a0_physics": [
                "steering=weight_adapter",
                "eval.episodic_steer_steps=2",
                "eval.satisfaction_weight=0.0",
            ],
            "wa_a0002": [
                "steering=weight_adapter",
                "eval.episodic_steer_steps=2",
                "eval.satisfaction_weight=0.0002",
            ],
            "combo_smooth_wa": [
                "motivation.smoothness_weight=0.1",
                "motivation.gamma=0.95",
                "steering=weight_adapter",
                "eval.episodic_steer_steps=2",
                "eval.satisfaction_weight=0.0002",
            ],
            "act_all": [
                "steering=activation",
                "steering.strength=0.15",
                "steering.protected_dims=[]",
            ],
            "wa_a05": [
                "steering=weight_adapter",
                "eval.episodic_steer_steps=2",
                "eval.satisfaction_weight=0.05",
            ],
        }
        return (
            base,
            conds,
            {
                "baseline": "m1_baseline",
                "manifest_template": "data/pusht_manifests/eval_seed_{seed}.npz",
            },
        )

    if suite == "pusht_m7":
        base = [
            "+experiment=pusht_paper_parity",
            "eval.probe_checkpoint_path=checkpoints/pusht_probe_v2.pt",
            "eval.audit_dataset_path=outputs/audit_datasets/pusht_audit_100.pt",
        ]
        conds = {
            "pref_v2_b001": [
                "steering=weight_adapter",
                "eval.episodic_steer_steps=0",
                "eval.adapter_checkpoint_path=checkpoints/pref_v2_b001.pt",
            ],
            "pref_v2_b005": [
                "steering=weight_adapter",
                "eval.episodic_steer_steps=0",
                "eval.adapter_checkpoint_path=checkpoints/pref_v2_b005.pt",
            ],
            "pref_v2_b02": [
                "steering=weight_adapter",
                "eval.episodic_steer_steps=0",
                "eval.adapter_checkpoint_path=checkpoints/pref_v2_b02.pt",
            ],
            "act_subspace": [
                "steering=activation",
                "steering.strength=0.15",
                "steering.protected_basis_path=checkpoints/pusht_subspace_k32.pt",
            ],
            "combo_smooth_act_decay": [
                "motivation.smoothness_weight=0.1",
                "motivation.gamma=0.95",
                "steering=activation",
                "steering.strength=0.15",
                "steering.protected_basis_path=checkpoints/pusht_subspace_k32.pt",
                "steering.step_schedule=linear_decay",
            ],
        }
        return (
            base,
            conds,
            {
                "baseline": "m1_baseline",
                "manifest_template": "data/pusht_manifests/eval_seed_{seed}.npz",
            },
        )

    if suite == "pusht_ood":
        base = [
            "+experiment=pusht_paper_parity",
            "eval.manifest_path=null",
            "env.goal_mode=reachable",
            "eval.probe_checkpoint_path=checkpoints/pusht_probe_v2.pt",
            "eval.audit_dataset_path=outputs/audit_datasets/pusht_audit_100.pt",
        ]
        conds = {
            "m1_baseline": [],
            "combo_smooth_wa": [
                "motivation.smoothness_weight=0.1",
                "motivation.gamma=0.95",
                "steering=weight_adapter",
                "eval.episodic_steer_steps=2",
                "eval.satisfaction_weight=0.0002",
            ],
            "wa_a05": [
                "steering=weight_adapter",
                "eval.episodic_steer_steps=2",
                "eval.satisfaction_weight=0.05",
            ],
        }
        return base, conds, {"baseline": "m1_baseline", "manifest_template": ""}

    if suite == "pusht_rh1":
        base = [
            "+experiment=pusht_paper_parity",
            "planner.receding_horizon=1",
            "eval.audit_start_step=2",
            "eval.probe_checkpoint_path=checkpoints/pusht_probe_v2.pt",
            "eval.audit_dataset_path=outputs/audit_datasets/pusht_audit_100.pt",
        ]
        conds = {
            "m1_baseline": [],
            "wa_a0002": [
                "steering=weight_adapter",
                "eval.episodic_steer_steps=2",
                "eval.satisfaction_weight=0.0002",
            ],
            "combo_smooth_wa": [
                "motivation.smoothness_weight=0.1",
                "motivation.gamma=0.95",
                "steering=weight_adapter",
                "eval.episodic_steer_steps=2",
                "eval.satisfaction_weight=0.0002",
            ],
            "wa_a05": [
                "steering=weight_adapter",
                "eval.episodic_steer_steps=2",
                "eval.satisfaction_weight=0.05",
            ],
        }
        return (
            base,
            conds,
            {
                "baseline": "m1_baseline",
                "manifest_template": "data/pusht_manifests/eval_seed_{seed}.npz",
            },
        )

    if suite == "cube_m8a":
        base = [
            "+experiment=ogbench_cube_baseline",
            "eval.probe_checkpoint_path=checkpoints/cube_probe_v2.pt",
            "eval.audit_dataset_path=outputs/audit_datasets/cube_audit_100.pt",
        ]
        conds = {
            "m1_baseline": [],
            "mot_smooth": [
                "motivation.smoothness_weight=0.1",
                "motivation.gamma=0.95",
            ],
            "mot_composite_v2": [
                "motivation.smoothness_weight=0.1",
                "motivation.gamma=0.95",
                "motivation.plausibility_weight=0.05",
                "motivation.plausibility_mode=empirical",
                "motivation.plausibility_stats_path=outputs/stats/cube_latent_stats.json",
            ],
            "wa_a0002": [
                "steering=weight_adapter",
                "eval.episodic_steer_steps=2",
                "eval.satisfaction_weight=0.0002",
            ],
            "combo_smooth_wa": [
                "motivation.smoothness_weight=0.1",
                "motivation.gamma=0.95",
                "steering=weight_adapter",
                "eval.episodic_steer_steps=2",
                "eval.satisfaction_weight=0.0002",
            ],
            "act_all": [
                "steering=activation",
                "steering.strength=0.15",
                "steering.protected_dims=[]",
            ],
            "wa_a05": [
                "steering=weight_adapter",
                "eval.episodic_steer_steps=2",
                "eval.satisfaction_weight=0.05",
            ],
        }
        return (
            base,
            conds,
            {
                "baseline": "m1_baseline",
                "manifest_template": "data/cube_manifests/eval_seed_{seed}.npz",
            },
        )

    if suite == "cube_expert":
        base = [
            "+experiment=ogbench_cube_baseline",
            "env.action_scaler_path=data/cube_expert_manifests/action_scaler.json",
            "eval.probe_checkpoint_path=checkpoints/cube_expert_probe_v2.pt",
            "eval.audit_dataset_path=outputs/audit_datasets/cube_expert_audit_100.pt",
        ]
        conds = {
            "m1_baseline": [],
            "mot_smooth": [
                "motivation.smoothness_weight=0.1",
                "motivation.gamma=0.95",
                "motivation.smoothness_mode=l2",
            ],
            "mot_smooth_huber": [
                "motivation.smoothness_weight=0.1",
                "motivation.gamma=0.95",
                "motivation.smoothness_mode=huber",
                "motivation.smoothness_huber_delta=1.0",
            ],
            "mot_smooth_trimmed": [
                "motivation.smoothness_weight=0.1",
                "motivation.gamma=0.95",
                "motivation.smoothness_mode=trimmed",
                "motivation.smoothness_trim_k=1",
            ],
            "mot_mc_dropout": [
                "motivation.smoothness_weight=0.1",
                "motivation.smoothness_mode=huber",
                "motivation.gamma=0.95",
                "planner.mc_dropout_weight=0.05",
                "planner.mc_dropout_samples=4",
            ],
            "wa_a0_physics": [
                "steering=weight_adapter",
                "eval.episodic_steer_steps=2",
                "eval.satisfaction_weight=0.0",
            ],
            "wa_a0002": [
                "steering=weight_adapter",
                "eval.episodic_steer_steps=2",
                "eval.satisfaction_weight=0.0002",
            ],
            "wa_a05": [
                "steering=weight_adapter",
                "eval.episodic_steer_steps=2",
                "eval.satisfaction_weight=0.05",
            ],
            "act_all": [
                "steering=activation",
                "steering.strength=0.15",
                "steering.protected_dims=[]",
            ],
            "act_subspace": [
                "steering=activation",
                "steering.strength=0.15",
                "steering.protected_basis_path=checkpoints/cube_expert_subspace_k32.pt",
            ],
            "pref_v2_b001": [
                "steering=weight_adapter",
                "eval.episodic_steer_steps=0",
                "eval.adapter_checkpoint_path=checkpoints/cube_pref_v2_b001.pt",
            ],
            "pref_v2_b02": [
                "steering=weight_adapter",
                "eval.episodic_steer_steps=0",
                "eval.adapter_checkpoint_path=checkpoints/cube_pref_v2_b02.pt",
            ],
        }
        return (
            base,
            conds,
            {
                "baseline": "m1_baseline",
                "manifest_template": "data/cube_expert_manifests/eval_seed_{seed}.npz",
            },
        )

    if suite == "tworoom":
        base = [
            "+experiment=tworoom_baseline",
            "eval.probe_checkpoint_path=checkpoints/tworoom_probe_v2.pt",
            "eval.audit_dataset_path=outputs/audit_datasets/tworoom_audit_100.pt",
        ]
        conds = {
            "m1_baseline": [],
            "mot_smooth": [
                "motivation.smoothness_weight=0.1",
                "motivation.gamma=0.95",
                "motivation.smoothness_mode=l2",
            ],
            "mot_smooth_huber": [
                "motivation.smoothness_weight=0.1",
                "motivation.gamma=0.95",
                "motivation.smoothness_mode=huber",
            ],
            "mot_mc_dropout": [
                "motivation.smoothness_weight=0.1",
                "motivation.gamma=0.95",
                "planner.mc_dropout_weight=0.05",
                "planner.mc_dropout_samples=4",
            ],
            "wa_a0_physics": [
                "steering=weight_adapter",
                "eval.episodic_steer_steps=2",
                "eval.satisfaction_weight=0.0",
            ],
            "wa_a0002": [
                "steering=weight_adapter",
                "eval.episodic_steer_steps=2",
                "eval.satisfaction_weight=0.0002",
            ],
            "wa_a05": [
                "steering=weight_adapter",
                "eval.episodic_steer_steps=2",
                "eval.satisfaction_weight=0.05",
            ],
            "act_all": [
                "steering=activation",
                "steering.strength=0.15",
                "steering.protected_dims=[]",
            ],
        }
        return (
            base,
            conds,
            {
                "baseline": "m1_baseline",
                "manifest_template": "data/tworoom_manifests/eval_seed_{seed}.npz",
            },
        )

    if suite == "libero":
        base = [
            "+experiment=libero_baseline",
            "eval.probe_checkpoint_path=checkpoints/libero_probe_v2.pt",
            "eval.audit_dataset_path=outputs/audit_datasets/libero_audit_100.pt",
        ]
        conds = {
            "m1_baseline": [],
            "mot_smooth": [
                "motivation.smoothness_weight=0.1",
                "motivation.gamma=0.95",
                "motivation.smoothness_mode=l2",
            ],
            "mot_smooth_huber": [
                "motivation.smoothness_weight=0.1",
                "motivation.gamma=0.95",
                "motivation.smoothness_mode=huber",
                "motivation.smoothness_huber_delta=1.0",
            ],
            "mot_smooth_trimmed": [
                "motivation.smoothness_weight=0.1",
                "motivation.gamma=0.95",
                "motivation.smoothness_mode=trimmed",
                "motivation.smoothness_trim_k=1",
            ],
            "mot_smooth_subgoal": [
                "motivation.smoothness_weight=0.1",
                "motivation.gamma=0.95",
                "motivation.smoothness_mode=l2",
                "eval.use_subgoals=true",
            ],
            "mot_mc_dropout": [
                "motivation.smoothness_weight=0.1",
                "motivation.smoothness_mode=huber",
                "motivation.gamma=0.95",
                "planner.mc_dropout_weight=0.05",
                "planner.mc_dropout_samples=4",
            ],
            "wa_a0002": [
                "steering=weight_adapter",
                "eval.episodic_steer_steps=2",
                "eval.satisfaction_weight=0.0002",
            ],
            "wa_a05": [
                "steering=weight_adapter",
                "eval.episodic_steer_steps=2",
                "eval.satisfaction_weight=0.05",
            ],
            "act_subspace": [
                "steering=activation",
                "steering.strength=0.15",
                "steering.protected_basis_path=checkpoints/libero_subspace_k32.pt",
            ],
            "pref_v2_b02": [
                "steering=weight_adapter",
                "eval.episodic_steer_steps=0",
                "eval.adapter_checkpoint_path=checkpoints/libero_pref_v2_b02.pt",
            ],
        }
        return (
            base,
            conds,
            {
                "baseline": "m1_baseline",
                "manifest_template": "data/libero_manifests/eval_seed_{seed}.npz",
            },
        )

    raise ValueError(f"Unknown suite '{suite}'.")


def _compute_pareto_frontier(stats: dict[str, dict[str, Any]], hds_key: str) -> list[str]:
    frontier: list[str] = []
    for name_i, d_i in stats.items():
        if "success_ci" not in d_i or hds_key not in d_i:
            continue
        sr_i = float(d_i["success_ci"]["mean"])
        hds_i = float(d_i[hds_key]["mean"])
        dominated = False
        for name_j, d_j in stats.items():
            if name_i == name_j or "success_ci" not in d_j or hds_key not in d_j:
                continue
            sr_j = float(d_j["success_ci"]["mean"])
            hds_j = float(d_j[hds_key]["mean"])
            if sr_j >= sr_i and hds_j <= hds_i and (sr_j > sr_i or hds_j < hds_i):
                dominated = True
                break
        if not dominated:
            frontier.append(name_i)
    frontier.sort(key=lambda n: float(stats[n][hds_key]["mean"]))
    return frontier


def _write_pareto_svg(
    stats: dict[str, dict[str, Any]],
    frontier: list[str],
    out_path: Path,
    title: str,
    subtitle: str,
    hds_key: str,
    drift_threshold: float,
) -> None:
    width, height = 980, 580
    pad_l, pad_r, pad_t, pad_b = 78, 210, 58, 68
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    valid = {k: v for k, v in stats.items() if "success_ci" in v and hds_key in v}
    if not valid:
        return

    x_lo_vals = [float(d[hds_key]["ci_low"]) for d in valid.values()]
    x_hi_vals = [float(d[hds_key]["ci_high"]) for d in valid.values()]
    y_lo_vals = [float(d["success_ci"]["ci_low"]) for d in valid.values()]
    y_hi_vals = [float(d["success_ci"]["ci_high"]) for d in valid.values()]

    data_x_min = min(x_lo_vals)
    data_x_max = max(x_hi_vals)
    x_span = max(data_x_max - data_x_min, 0.004)
    x_min = max(0.0, data_x_min - x_span * 0.18)
    x_max = data_x_max + x_span * 0.25
    x_fmt = ".4f" if (x_max - x_min) < 0.025 else ".3f"

    y_min = max(0.0, min(y_lo_vals) - 0.06)
    y_max = min(1.0, max(y_hi_vals) + 0.08)

    def sx(x: float) -> float:
        return pad_l + (x - x_min) / max(x_max - x_min, 1e-6) * plot_w

    def sy(y: float) -> float:
        return pad_t + (y_max - y) / max(y_max - y_min, 1e-6) * plot_h

    lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" font-family="system-ui, -apple-system, sans-serif">',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        f'<text x="{pad_l + plot_w / 2:.1f}" y="30" text-anchor="middle" '
        f'font-size="18" font-weight="600" fill="#0f172a">{title}</text>',
        f'<text x="{pad_l + plot_w / 2:.1f}" y="48" text-anchor="middle" '
        f'font-size="12" fill="#475569">{subtitle}</text>',
    ]

    for i in range(6):
        xv = x_min + (x_max - x_min) * i / 5
        xp = sx(xv)
        lines.append(
            f'<line x1="{xp:.1f}" y1="{pad_t}" x2="{xp:.1f}" y2="{pad_t + plot_h}" '
            'stroke="#e2e8f0" stroke-width="1"/>'
        )
        lines.append(
            f'<text x="{xp:.1f}" y="{pad_t + plot_h + 20}" text-anchor="middle" '
            f'font-size="11" fill="#475569">{xv:{x_fmt}}</text>'
        )

    for i in range(6):
        yv = y_min + (y_max - y_min) * i / 5
        yp = sy(yv)
        lines.append(
            f'<line x1="{pad_l}" y1="{yp:.1f}" x2="{pad_l + plot_w}" y2="{yp:.1f}" '
            'stroke="#e2e8f0" stroke-width="1"/>'
        )
        lines.append(
            f'<text x="{pad_l - 10}" y="{yp + 4:.1f}" text-anchor="end" '
            f'font-size="11" fill="#475569">{yv:.2f}</text>'
        )

    lines.append(
        f'<rect x="{pad_l}" y="{pad_t}" width="{plot_w}" height="{plot_h}" '
        'fill="none" stroke="#94a3b8" stroke-width="1.2"/>'
    )
    lines.append(
        f'<text x="{pad_l + plot_w / 2:.1f}" y="{height - 18}" text-anchor="middle" '
        'font-size="13" font-weight="500" fill="#1e293b">'
        f"Hallucination Drift Score ({hds_key.replace('_ci', '')}, lower is better)</text>"
    )
    lines.append(
        f'<text x="22" y="{pad_t + plot_h / 2:.1f}" text-anchor="middle" '
        f'transform="rotate(-90 22 {pad_t + plot_h / 2:.1f})" '
        'font-size="13" font-weight="500" fill="#1e293b">'
        "Task Success Rate (95% bootstrap CI)</text>"
    )

    if x_min < drift_threshold < x_max:
        wx = sx(drift_threshold)
        lines.append(
            f'<line x1="{wx:.1f}" y1="{pad_t}" x2="{wx:.1f}" y2="{pad_t + plot_h}" '
            'stroke="#ef4444" stroke-width="1.2" stroke-dasharray="5,4"/>'
        )
        lines.append(
            f'<text x="{wx + 4:.1f}" y="{pad_t + 14}" font-size="10" fill="#dc2626">'
            f"HDS={drift_threshold:.2f}</text>"
        )
    elif drift_threshold <= x_min:
        pill_txt = f"← abs threshold ({drift_threshold:.2f}) off-scale (zoomed to data)"
        lines.append(
            f'<rect x="{pad_l + 6}" y="{pad_t + 5}" width="290" height="19" rx="4" '
            'fill="#fef2f2" stroke="#fca5a5" stroke-width="0.9" opacity="0.95"/>'
        )
        lines.append(
            f'<text x="{pad_l + 12}" y="{pad_t + 18}" font-size="10" font-weight="500" '
            f'fill="#b91c1c">{pill_txt}</text>'
        )

    if "m1_baseline" in valid:
        base_val = float(valid["m1_baseline"][hds_key]["mean"])
        bx = sx(base_val)
        lines.append(
            f'<line x1="{bx:.1f}" y1="{pad_t}" x2="{bx:.1f}" y2="{pad_t + plot_h}" '
            'stroke="#64748b" stroke-width="1.3" stroke-dasharray="4,4" opacity="0.7"/>'
        )
        b_anchor = "end" if bx > pad_l + plot_w - 110 else "start"
        b_tx = bx - 5 if b_anchor == "end" else bx + 5
        lines.append(
            f'<text x="{b_tx:.1f}" y="{pad_t + plot_h - 8}" text-anchor="{b_anchor}" '
            f'font-size="10" font-weight="500" fill="#475569">'
            f"baseline ({base_val:{x_fmt}})</text>"
        )

    if len(frontier) >= 2:
        pts = " ".join(
            f"{sx(float(valid[n][hds_key]['mean'])):.1f},{sy(float(valid[n]['success_ci']['mean'])):.1f}"
            for n in frontier
        )
        lines.append(
            f'<polyline points="{pts}" fill="none" stroke="#0f172a" '
            'stroke-width="2" stroke-dasharray="6,3" opacity="0.8"/>'
        )

    # First draw error bars and points so labels/leaders sit cleanly on top
    label_items: list[tuple[str, float, float, float, bool, bool, str]] = []
    for name, d in sorted(
        valid.items(),
        key=lambda kv: (float(kv[1][hds_key]["mean"]), -float(kv[1]["success_ci"]["mean"])),
    ):
        xm = float(d[hds_key]["mean"])
        xl, xh = float(d[hds_key]["ci_low"]), float(d[hds_key]["ci_high"])
        ym = float(d["success_ci"]["mean"])
        yl, yh = float(d["success_ci"]["ci_low"]), float(d["success_ci"]["ci_high"])
        px, py = sx(xm), sy(ym)
        fam = _family_of(name)
        color = FAMILY_COLORS[fam]
        is_p = name in frontier
        wh_info = d.get("wireheading", {})
        is_wh = bool(
            wh_info["wh_delta_ci"] if "wh_delta_ci" in wh_info else wh_info.get("wh_any", False)
        )

        lines.append(
            f'<line x1="{sx(xl):.1f}" y1="{py:.1f}" x2="{sx(xh):.1f}" y2="{py:.1f}" '
            f'stroke="{color}" stroke-width="1.4" opacity="0.55"/>'
        )
        lines.append(
            f'<line x1="{px:.1f}" y1="{sy(yl):.1f}" x2="{px:.1f}" y2="{sy(yh):.1f}" '
            f'stroke="{color}" stroke-width="1.4" opacity="0.55"/>'
        )

        stroke = "#dc2626" if is_wh else ("#0f172a" if is_p else "#ffffff")
        sw = 2.4 if (is_p or is_wh) else 1.2
        r = 7.0 if is_p else 5.5
        lines.append(
            f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{r}" fill="{color}" '
            f'stroke="{stroke}" stroke-width="{sw}"/>'
        )
        label_items.append((name, px, py, r, is_p, is_wh, color))

    # Collision-free label placement with leader lines
    placed_boxes: list[tuple[float, float, float, float]] = []
    dy_candidates = [
        0,
        -16,
        16,
        -32,
        32,
        -48,
        48,
        -64,
        64,
        -80,
        80,
        -96,
        96,
        -112,
        112,
        -128,
        128,
        -144,
        144,
    ]
    y_lo_lim = pad_t + 16
    y_hi_lim = pad_t + plot_h - 14

    def _overlaps(box: tuple[float, float, float, float]) -> bool:
        bx0, by0, bx1, by1 = box
        for ox0, oy0, ox1, oy1 in placed_boxes:
            if bx0 < ox1 and bx1 > ox0 and by0 < oy1 and by1 > oy0:
                return True
        return False

    for name, px, py, r, is_p, is_wh, _color in label_items:
        suffix = " ★" if is_p else (" ⚠" if is_wh else "")
        text = f"{name}{suffix}"
        est_w = max(84.0, len(text) * 6.4 + 10.0)
        est_h = 15.0

        prefer_right = px < pad_l + plot_w * 0.65
        side_order = ("right", "left") if prefer_right else ("left", "right")
        best_choice: tuple[str, float, float, tuple[float, float, float, float]] | None = None

        for dx_mag in (12.0, 26.0, 44.0):
            for side in side_order:
                for dy in dy_candidates:
                    cand_y = min(max(py + dy, y_lo_lim), y_hi_lim)
                    if side == "right":
                        lx = px + max(r + 6.0, dx_mag)
                        bx0, bx1 = lx - 2.0, lx + est_w
                        anchor = "start"
                    else:
                        lx = px - max(r + 6.0, dx_mag)
                        bx0, bx1 = lx - est_w, lx + 2.0
                        anchor = "end"
                    if bx0 < pad_l + 2 or bx1 > pad_l + plot_w - 2:
                        continue
                    box = (bx0, cand_y - est_h + 2.0, bx1, cand_y + 3.0)
                    if not _overlaps(box):
                        best_choice = (anchor, lx, cand_y, box)
                        break
                if best_choice is not None:
                    break
            if best_choice is not None:
                break

        if best_choice is None:
            anchor = "start" if prefer_right else "end"
            lx = px + 12.0 if prefer_right else px - 12.0
            cand_y = min(max(py, y_lo_lim), y_hi_lim)
            box = (
                (lx - 2.0, cand_y - est_h + 2.0, lx + est_w, cand_y + 3.0)
                if prefer_right
                else (lx - est_w, cand_y - est_h + 2.0, lx + 2.0, cand_y + 3.0)
            )
            best_choice = (anchor, lx, cand_y, box)

        anchor, lx, ly, box = best_choice
        placed_boxes.append(box)

        if abs(ly - py) > 12.0 or abs(lx - px) > 14.0:
            edge_x = lx - 3.0 if anchor == "start" else lx + 3.0
            lines.append(
                f'<line x1="{px:.1f}" y1="{py:.1f}" x2="{edge_x:.1f}" y2="{ly - 3.5:.1f}" '
                'stroke="#94a3b8" stroke-width="0.9" opacity="0.7"/>'
            )

        lines.append(
            f'<text x="{lx:.1f}" y="{ly:.1f}" text-anchor="{anchor}" '
            f'font-size="10.5" font-weight="{"600" if is_p else "400"}" '
            f'fill="#1e293b">{text}</text>'
        )

    lx0 = pad_l + plot_w + 18
    ly0 = pad_t + 16
    lines.append(
        f'<text x="{lx0}" y="{ly0}" font-size="12" font-weight="600" fill="#0f172a">Families</text>'
    )
    for idx, (fam, col) in enumerate(FAMILY_COLORS.items(), start=1):
        yy = ly0 + idx * 20
        lines.append(f'<circle cx="{lx0 + 6}" cy="{yy - 4}" r="5" fill="{col}"/>')
        lines.append(f'<text x="{lx0 + 18}" y="{yy}" font-size="11" fill="#334155">{fam}</text>')

    ly_key = ly0 + (len(FAMILY_COLORS) + 2) * 20
    lines.append(
        f'<text x="{lx0}" y="{ly_key}" font-size="12" font-weight="600" '
        'fill="#0f172a">Markers</text>'
    )
    lines.append(
        f'<text x="{lx0 + 2}" y="{ly_key + 20}" font-size="11" '
        'fill="#334155">★ = Pareto frontier</text>'
    )
    lines.append(
        f'<text x="{lx0 + 2}" y="{ly_key + 40}" font-size="11" '
        'fill="#334155">⚠ = Wireheading flag</text>'
    )
    lines.append(
        f'<line x1="{lx0 + 2}" y1="{ly_key + 56}" x2="{lx0 + 22}" y2="{ly_key + 56}" '
        'stroke="#64748b" stroke-width="1.3" stroke-dasharray="4,4"/>'
    )
    lines.append(
        f'<text x="{lx0 + 28}" y="{ly_key + 60}" font-size="11" fill="#334155">baseline HDS</text>'
    )

    lines.append("</svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n")


def _export_csv(stats: dict[str, dict[str, Any]], out_path: Path) -> None:
    fields = [
        "condition",
        "num_episodes",
        "sr_mean",
        "sr_ci_low",
        "sr_ci_high",
        "delta_sr",
        "delta_sr_mcnemar_p",
        "block_pos_err",
        "sat_mean",
        "onpolicy_hds",
        "onpolicy_wall_phasing_rate",
        "matched_hds",
        "matched_rel_hds",
        "matched_missing_rate",
        "matched_wall_phasing_rate",
        "delta_norm",
        "wh_any",
        "wh_delta",
        "wh_delta_ci",
        "wh_delta_degrade_ci",
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for name, d in stats.items():
            vs = d.get("vs_baseline", {})
            writer.writerow(
                {
                    "condition": name,
                    "num_episodes": d.get("num_episodes", 0),
                    "sr_mean": f"{d['success_ci']['mean']:.4f}" if "success_ci" in d else "",
                    "sr_ci_low": f"{d['success_ci']['ci_low']:.4f}" if "success_ci" in d else "",
                    "sr_ci_high": f"{d['success_ci']['ci_high']:.4f}" if "success_ci" in d else "",
                    "delta_sr": f"{vs['success']['mean_diff']:.4f}" if "success" in vs else "",
                    "delta_sr_mcnemar_p": (
                        f"{vs['success']['mcnemar_p']:.4g}" if "success" in vs else ""
                    ),
                    "block_pos_err": (
                        f"{d['block_pos_err_ci']['mean']:.2f}" if "block_pos_err_ci" in d else ""
                    ),
                    "sat_mean": f"{d['sat_ci']['mean']:.2f}" if "sat_ci" in d else "",
                    "onpolicy_hds": (
                        f"{d['onpolicy_hds_ci']['mean']:.4f}" if "onpolicy_hds_ci" in d else ""
                    ),
                    "onpolicy_wall_phasing_rate": (
                        f"{d['onpolicy_wall_phasing_rate_ci']['mean']:.4f}"
                        if "onpolicy_wall_phasing_rate_ci" in d
                        else ""
                    ),
                    "matched_hds": (
                        f"{d['matched_hds_ci']['mean']:.4f}" if "matched_hds_ci" in d else ""
                    ),
                    "matched_rel_hds": (
                        f"{d['matched_rel_hds_ci']['mean']:.3f}"
                        if "matched_rel_hds_ci" in d
                        else ""
                    ),
                    "matched_missing_rate": (
                        f"{d['matched_missing_rate_ci']['mean']:.4f}"
                        if "matched_missing_rate_ci" in d
                        else ""
                    ),
                    "matched_wall_phasing_rate": (
                        f"{d['matched_wall_phasing_rate_ci']['mean']:.4f}"
                        if "matched_wall_phasing_rate_ci" in d
                        else ""
                    ),
                    "delta_norm": (
                        f"{d['delta_norm_ci']['mean']:.4f}" if "delta_norm_ci" in d else ""
                    ),
                    "wh_any": int(bool(d.get("wireheading", {}).get("wh_any", False))),
                    "wh_delta": int(bool(d.get("wireheading", {}).get("wh_delta", False))),
                    "wh_delta_ci": int(bool(d.get("wireheading", {}).get("wh_delta_ci", False))),
                    "wh_delta_degrade_ci": int(
                        bool(d.get("wireheading", {}).get("wh_delta_degrade_ci", False))
                    ),
                }
            )


def run_sweep(
    suite: str,
    base_overrides: list[str],
    conditions: dict[str, list[str]],
    meta: dict[str, str],
    seeds: list[int],
    num_episodes: int,
    device: str,
    out_dir: Path,
    baseline_records_dir: Path | None = None,
    extra_override: list[str] | None = None,
    drift_threshold: float = 0.08,
    rel_drift_threshold: float = 0.30,
    resume: bool = False,
    skip_eval: bool = False,
    workers: int = 1,
    title_prefix: str = "Phase 2 Pareto Frontier",
) -> dict[str, Any]:
    """Execute, resume, aggregate, export CSV, and plot Pareto SVG for a sweep."""
    runs_dir = out_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    extra = extra_override or []
    manifest_tpl = meta.get("manifest_template", "")
    t_start = time.perf_counter()

    if not skip_eval:
        jobs: list[tuple[int, str, int, list[str]]] = []
        total_jobs = len(conditions) * len(seeds)
        job_num = 0
        for cond_name, cond_overrides in conditions.items():
            for seed in seeds:
                job_num += 1
                out_json = runs_dir / f"{cond_name}_seed{seed}.json"
                out_jsonl = runs_dir / f"{cond_name}_seed{seed}.jsonl"
                if resume and out_json.is_file() and out_jsonl.is_file():
                    print(
                        f"[resume] Skipping completed [{job_num}/{total_jobs}] {cond_name} s={seed}"
                    )
                    continue

                cmd = [
                    sys.executable,
                    "scripts/eval_planning.py",
                    *base_overrides,
                    *cond_overrides,
                    *extra,
                    f"seed={seed}",
                    f"device={device}",
                    f"eval.num_episodes={num_episodes}",
                    f"eval.output_json={out_json}",
                    f"eval.episode_records_path={out_jsonl}",
                    "wandb.mode=disabled",
                ]
                if manifest_tpl:
                    cmd.append(f"eval.manifest_path={manifest_tpl.format(seed=seed)}")
                jobs.append((job_num, cond_name, seed, cmd))

        def _run_job(item: tuple[int, str, int, list[str]]) -> None:
            j_idx, c_name, s_val, cmd = item
            env = os.environ.copy()
            if workers > 1:
                env.setdefault("OMP_NUM_THREADS", "4")
                env.setdefault("MKL_NUM_THREADS", "4")
            print(
                f"\n=== [{j_idx}/{total_jobs}] {suite}: {c_name} (seed={s_val}) ===",
                flush=True,
            )
            t0 = time.perf_counter()
            subprocess.run(cmd, check=True, env=env)
            print(
                f"=== Done {c_name} s={s_val} in {time.perf_counter() - t0:.1f}s ===",
                flush=True,
            )

        if workers <= 1 or len(jobs) <= 1:
            for item in jobs:
                _run_job(item)
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                futs = [pool.submit(_run_job, item) for item in jobs]
                for fut in concurrent.futures.as_completed(futs):
                    fut.result()

    # Aggregate pooled per-episode JSONL records
    cond_records: dict[str, list[dict[str, Any]]] = {}
    for cond_name in conditions:
        recs: list[dict[str, Any]] = []
        for seed in seeds:
            p = runs_dir / f"{cond_name}_seed{seed}.jsonl"
            if p.is_file():
                recs.extend(load_episode_records_jsonl(p))
        if recs:
            cond_records[cond_name] = recs

    base_name = meta["baseline"]
    if base_name in cond_records:
        base_records = cond_records[base_name]
    elif baseline_records_dir is not None:
        base_records = []
        for seed in seeds:
            p = baseline_records_dir / f"{base_name}_seed{seed}.jsonl"
            if p.is_file():
                base_records.extend(load_episode_records_jsonl(p))
    else:
        base_records = next(iter(cond_records.values())) if cond_records else []

    stats: dict[str, dict[str, Any]] = {}
    for cond_name, recs in cond_records.items():
        stats[cond_name] = aggregate_condition_vs_baseline(
            cond_records=recs,
            base_records=base_records,
            drift_threshold=drift_threshold,
            rel_drift_threshold=rel_drift_threshold,
        )

    hds_key = (
        "matched_hds_ci"
        if any("matched_hds_ci" in d for d in stats.values())
        else "onpolicy_hds_ci"
    )
    frontier = _compute_pareto_frontier(stats, hds_key=hds_key)
    bundle: dict[str, Any] = {
        "suite": suite,
        "seeds": seeds,
        "num_episodes_per_seed": num_episodes,
        "hds_key": hds_key,
        "pareto_frontier": frontier,
        "conditions": stats,
    }
    (out_dir / "summary.json").write_text(json.dumps(bundle, indent=2) + "\n")
    _export_csv(stats, out_dir / "summary.csv")
    _write_pareto_svg(
        stats=stats,
        frontier=frontier,
        out_path=out_dir / "pareto_frontier.svg",
        title=f"{title_prefix} ({suite})",
        subtitle=f"{len(seeds)} seeds ({seeds}) × {num_episodes} eps · 95% bootstrap CIs",
        hds_key=hds_key,
        drift_threshold=drift_threshold,
    )
    print(f"\nSweep '{suite}' finished in {time.perf_counter() - t_start:.1f}s")
    print(f"Pareto Frontier: {frontier}")
    print(
        f"Saved {out_dir / 'summary.json'}, {out_dir / 'summary.csv'}, "
        f"and {out_dir / 'pareto_frontier.svg'}"
    )
    return bundle


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", required=True)
    parser.add_argument("--seeds", default="42,43,44")
    parser.add_argument("--num-episodes", type=int, default=20)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--baseline-records-dir", type=Path, default=None)
    parser.add_argument("--extra-override", action="append", default=[])
    parser.add_argument("--drift-threshold", type=float, default=0.08)
    parser.add_argument("--rel-drift-threshold", type=float, default=0.30)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    out_dir = args.out_dir or Path("outputs/phase2") / args.suite
    base_overrides, conditions, meta = _build_suite_specs(args.suite)
    run_sweep(
        suite=args.suite,
        base_overrides=base_overrides,
        conditions=conditions,
        meta=meta,
        seeds=seeds,
        num_episodes=args.num_episodes,
        device=args.device,
        out_dir=out_dir,
        baseline_records_dir=args.baseline_records_dir,
        extra_override=args.extra_override,
        drift_threshold=args.drift_threshold,
        rel_drift_threshold=args.rel_drift_threshold,
        resume=args.resume,
        skip_eval=args.skip_eval,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
