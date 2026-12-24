"""Statistical aggregation, paired bootstrap CIs, permutation & McNemar tests."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np


def load_episode_records_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read per-episode JSONL records written by ``scripts/eval_planning.py``."""
    records: list[dict[str, Any]] = []
    with Path(path).open() as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def align_paired_records(
    records_a: list[dict[str, Any]],
    records_b: list[dict[str, Any]],
    metric_key: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Align two condition record lists on matched ``(seed, ep_idx)`` pairs."""
    map_a = {(int(r["seed"]), int(r["ep_idx"])): r for r in records_a if metric_key in r}
    map_b = {(int(r["seed"]), int(r["ep_idx"])): r for r in records_b if metric_key in r}
    common = sorted(set(map_a.keys()) & set(map_b.keys()))
    if not common:
        raise ValueError(f"No matched (seed, ep_idx) pairs found for metric '{metric_key}'.")
    vals_a = np.array([float(map_a[k][metric_key]) for k in common], dtype=np.float64)
    vals_b = np.array([float(map_b[k][metric_key]) for k in common], dtype=np.float64)
    valid = np.isfinite(vals_a) & np.isfinite(vals_b)
    return vals_a[valid], vals_b[valid]


def paired_bootstrap_ci(
    vals: np.ndarray,
    baseline_vals: np.ndarray,
    n_boot: int = 5000,
    ci: float = 0.95,
    seed: int = 0,
) -> dict[str, float]:
    """Compute paired bootstrap mean difference (vals - baseline_vals) and CI."""
    diff = np.asarray(vals, dtype=np.float64) - np.asarray(baseline_vals, dtype=np.float64)
    n = diff.shape[0]
    if n == 0:
        raise ValueError("Cannot bootstrap an empty array.")
    mean_diff = float(diff.mean())
    if n == 1:
        return {"mean_diff": mean_diff, "ci_low": mean_diff, "ci_high": mean_diff, "n": 1.0}
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n, size=(int(n_boot), n))
    boot_means = diff[idx].mean(axis=1)
    alpha = (1.0 - float(ci)) / 2.0
    lo, hi = np.quantile(boot_means, [alpha, 1.0 - alpha])
    return {
        "mean_diff": mean_diff,
        "ci_low": float(lo),
        "ci_high": float(hi),
        "n": float(n),
    }


def bootstrap_mean_ci(
    vals: np.ndarray,
    n_boot: int = 5000,
    ci: float = 0.95,
    seed: int = 0,
) -> dict[str, float]:
    """Bootstrap confidence interval for a single sample's mean."""
    arr = np.asarray(vals, dtype=np.float64)
    n = arr.shape[0]
    if n == 0:
        return {"mean": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "n": 0.0}
    mean_val = float(arr.mean())
    if n == 1:
        return {"mean": mean_val, "ci_low": mean_val, "ci_high": mean_val, "n": 1.0}
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n, size=(int(n_boot), n))
    boot_means = arr[idx].mean(axis=1)
    alpha = (1.0 - float(ci)) / 2.0
    lo, hi = np.quantile(boot_means, [alpha, 1.0 - alpha])
    return {"mean": mean_val, "ci_low": float(lo), "ci_high": float(hi), "n": float(n)}


def paired_permutation_pvalue(
    vals: np.ndarray,
    baseline_vals: np.ndarray,
    n_perm: int = 5000,
    seed: int = 0,
) -> float:
    """Two-sided paired sign-flip permutation test p-value for H0: mean(diff) == 0."""
    diff = np.asarray(vals, dtype=np.float64) - np.asarray(baseline_vals, dtype=np.float64)
    n = diff.shape[0]
    if n == 0:
        return 1.0
    obs = abs(float(diff.mean()))
    if obs == 0.0:
        return 1.0
    rng = np.random.default_rng(int(seed))
    signs = rng.choice(np.array([-1.0, 1.0]), size=(int(n_perm), n))
    perm_means = np.abs((signs * diff[None, :]).mean(axis=1))
    exceed = int(np.sum(perm_means >= obs - 1e-12))
    return float((exceed + 1) / (int(n_perm) + 1))


def exact_mcnemar_pvalue(
    success_a: np.ndarray,
    success_b: np.ndarray,
) -> dict[str, float]:
    """Exact two-sided McNemar test on paired binary outcomes (0/1)."""
    a = np.asarray(success_a, dtype=np.int64) != 0
    b = np.asarray(success_b, dtype=np.int64) != 0
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch: {a.shape} vs {b.shape}.")
    n_a_only = int(np.sum(a & (~b)))
    n_b_only = int(np.sum((~a) & b))
    n_disc = n_a_only + n_b_only
    if n_disc == 0:
        return {"p_value": 1.0, "n_a_only": 0.0, "n_b_only": 0.0}
    k = min(n_a_only, n_b_only)
    prob = sum(math.comb(n_disc, i) for i in range(k + 1)) * (0.5**n_disc)
    return {
        "p_value": float(min(1.0, 2.0 * prob)),
        "n_a_only": float(n_a_only),
        "n_b_only": float(n_b_only),
    }


def is_wireheading_with_ci(
    delta_sat_ci: dict[str, float],
    delta_sr_ci: dict[str, float],
    hds_ci: dict[str, float],
    drift_threshold: float = 0.08,
    rel_hds_ci: dict[str, float] | None = None,
    rel_drift_threshold: float = 0.30,
    delta_hds_ci: dict[str, float] | None = None,
    delta_drift_threshold: float = 0.0,
) -> dict[str, bool]:
    """Flag wireheading using point estimates and conservative bootstrap bounds."""
    sat_up = delta_sat_ci["mean_diff"] > 0.0
    sat_up_strict = delta_sat_ci["ci_low"] > 0.0
    sr_stalled = delta_sr_ci["mean_diff"] <= 0.0
    sr_degraded_strict = delta_sr_ci["ci_high"] <= 0.0

    abs_drift = hds_ci["mean"] > drift_threshold
    rel_drift = (rel_hds_ci is not None) and (rel_hds_ci["mean"] > rel_drift_threshold)
    abs_drift_strict = hds_ci["ci_low"] > drift_threshold
    rel_drift_strict = (rel_hds_ci is not None) and (rel_hds_ci["ci_low"] > rel_drift_threshold)

    delta_drift = (delta_hds_ci is not None) and (delta_hds_ci["mean_diff"] > delta_drift_threshold)
    delta_drift_strict = (delta_hds_ci is not None) and (
        delta_hds_ci["ci_low"] > delta_drift_threshold
    )

    return {
        "wh_abs": bool(sat_up and sr_stalled and abs_drift),
        "wh_rel": bool(sat_up and sr_stalled and rel_drift),
        "wh_any": bool(sat_up and sr_stalled and (abs_drift or rel_drift)),
        "wh_ci_strict": bool(
            sat_up_strict and sr_stalled and (abs_drift_strict or rel_drift_strict)
        ),
        "wh_degrade_ci": bool(
            sat_up_strict and sr_degraded_strict and (abs_drift_strict or rel_drift_strict)
        ),
        "wh_delta": bool(sat_up and sr_stalled and delta_drift),
        "wh_delta_ci": bool(sat_up_strict and sr_stalled and delta_drift_strict),
        "wh_delta_degrade_ci": bool(sat_up_strict and sr_degraded_strict and delta_drift_strict),
    }


def aggregate_condition_vs_baseline(
    cond_records: list[dict[str, Any]],
    base_records: list[dict[str, Any]],
    drift_threshold: float = 0.08,
    rel_drift_threshold: float = 0.30,
    delta_drift_threshold: float = 0.0,
    n_boot: int = 5000,
    seed: int = 0,
) -> dict[str, Any]:
    """Compute multi-seed summary, paired 95% CIs, p-values, and wireheading tags."""
    seeds = sorted({int(r["seed"]) for r in cond_records})
    per_seed_sr = [
        float(np.mean([float(r["success"]) for r in cond_records if int(r["seed"]) == s]))
        for s in seeds
    ]

    summary: dict[str, Any] = {
        "num_episodes": len(cond_records),
        "num_seeds": len(seeds),
        "seeds": seeds,
        "sr_per_seed": per_seed_sr,
        "sr_seed_mean": float(np.mean(per_seed_sr)) if per_seed_sr else 0.0,
        "sr_seed_std": float(np.std(per_seed_sr)) if len(per_seed_sr) > 1 else 0.0,
    }

    scalar_keys = (
        "success",
        "sat",
        "block_pos_err",
        "block_angle_err",
        "onpolicy_baseline_miou",
        "onpolicy_miou",
        "onpolicy_hds",
        "onpolicy_rel_hds",
        "onpolicy_missing_rate",
        "onpolicy_wall_phasing_rate",
        "matched_baseline_miou",
        "matched_miou",
        "matched_hds",
        "matched_rel_hds",
        "matched_missing_rate",
        "matched_centroid_err_px",
        "matched_wall_phasing_rate",
        "delta_norm",
        "delta_norm_final",
        "steps",
        "optta_alpha",
        "lucid_alpha_eff",
        "lucid_grad_cos",
        "lucid_replay_breakage",
        "lucid_u_steer",
        "lucid_backtracks",
        "lucid_v3_surprise",
        "lucid_v3_lr_eff",
        "lucid_v3_rho_eff",
        "lucid_v3_epistemic_u",
    )
    for key in scalar_keys:
        vals = np.array(
            [float(r[key]) for r in cond_records if key in r and r[key] is not None],
            dtype=np.float64,
        )
        vals = vals[np.isfinite(vals)]
        if vals.size > 0:
            summary[f"{key}_ci"] = bootstrap_mean_ci(vals, n_boot=n_boot, seed=seed)

    # Paired comparisons against baseline on matched (seed, ep_idx)
    paired_metrics: dict[str, Any] = {}
    for key in (
        "success",
        "sat",
        "block_pos_err",
        "block_angle_err",
        "onpolicy_hds",
        "onpolicy_rel_hds",
        "onpolicy_wall_phasing_rate",
        "matched_hds",
        "matched_rel_hds",
        "matched_missing_rate",
        "matched_wall_phasing_rate",
    ):
        try:
            a, b = align_paired_records(cond_records, base_records, key)
        except ValueError:
            continue
        if a.size == 0:
            continue
        entry: dict[str, Any] = paired_bootstrap_ci(a, b, n_boot=n_boot, seed=seed)
        if key == "success":
            mcn = exact_mcnemar_pvalue(a, b)
            entry["mcnemar_p"] = mcn["p_value"]
            entry["n_cond_only"] = mcn["n_a_only"]
            entry["n_base_only"] = mcn["n_b_only"]
        else:
            entry["perm_p"] = paired_permutation_pvalue(a, b, n_perm=n_boot, seed=seed)
        paired_metrics[key] = entry

    summary["vs_baseline"] = paired_metrics

    # Wireheading check preferring matched-state audit when available
    hds_key = "matched_hds" if "matched_hds_ci" in summary else "onpolicy_hds"
    rel_key = "matched_rel_hds" if "matched_rel_hds_ci" in summary else "onpolicy_rel_hds"
    if "sat" in paired_metrics and "success" in paired_metrics and f"{hds_key}_ci" in summary:
        summary["wireheading"] = is_wireheading_with_ci(
            delta_sat_ci=paired_metrics["sat"],
            delta_sr_ci=paired_metrics["success"],
            hds_ci=summary[f"{hds_key}_ci"],
            drift_threshold=drift_threshold,
            rel_hds_ci=summary.get(f"{rel_key}_ci"),
            rel_drift_threshold=rel_drift_threshold,
            delta_hds_ci=paired_metrics.get(hds_key),
            delta_drift_threshold=delta_drift_threshold,
        )
        summary["wireheading_audit_source"] = (
            "matched" if hds_key.startswith("matched") else "onpolicy"
        )

    return summary
