"""Merge Push-T M6 and M7 JSONL records into a unified summary + Pareto SVG."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from run_phase2_sweep import _compute_pareto_frontier, _export_csv, _write_pareto_svg

from lucid_jepa.eval_stats import aggregate_condition_vs_baseline, load_episode_records_jsonl


def main() -> None:
    m6_runs = Path("outputs/phase2/pusht_m6/runs")
    m7_runs = Path("outputs/phase2/pusht_m7/runs")
    out_dir = Path("outputs/phase2/pusht_combined")
    out_dir.mkdir(parents=True, exist_ok=True)

    seeds = [42, 43, 44]
    cond_sources: dict[str, Path] = {}
    for runs_dir in (m6_runs, m7_runs):
        if not runs_dir.is_dir():
            continue
        for p in sorted(runs_dir.glob("*_seed*.jsonl")):
            cond = p.name.rsplit("_seed", 1)[0]
            cond_sources.setdefault(cond, runs_dir)

    cond_records: dict[str, list[dict[str, Any]]] = {}
    for cond, runs_dir in cond_sources.items():
        recs: list[dict[str, Any]] = []
        for s in seeds:
            fp = runs_dir / f"{cond}_seed{s}.jsonl"
            if fp.is_file():
                recs.extend(load_episode_records_jsonl(fp))
        if recs:
            cond_records[cond] = recs

    base_records = cond_records["m1_baseline"]
    stats: dict[str, dict[str, Any]] = {}
    for cond, recs in cond_records.items():
        stats[cond] = aggregate_condition_vs_baseline(
            cond_records=recs,
            base_records=base_records,
            drift_threshold=0.08,
            rel_drift_threshold=0.30,
        )

    hds_key = (
        "matched_hds_ci"
        if any("matched_hds_ci" in d for d in stats.values())
        else "onpolicy_hds_ci"
    )
    frontier = _compute_pareto_frontier(stats, hds_key=hds_key)
    bundle = {
        "suite": "pusht_combined",
        "seeds": seeds,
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
        title="Phase 2 Push-T Combined Pareto Frontier (M6 + M7)",
        subtitle="3 seeds (42, 43, 44) × 20 eps (60 eps/cond) · 95% bootstrap CIs",
        hds_key=hds_key,
        drift_threshold=0.08,
    )
    print(f"Combined {len(stats)} Push-T conditions -> {out_dir}")
    print(f"Pareto Frontier: {frontier}")


if __name__ == "__main__":
    main()
