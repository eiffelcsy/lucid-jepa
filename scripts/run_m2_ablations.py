"""Run the 10-condition M2 Push-T ablation sweep with isolated Hydra subprocesses."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

OUT_DIR = Path("outputs/m2_ablations")
PROT_96 = "[" + ",".join(str(i) for i in range(96)) + "]"

CONDITIONS: list[tuple[str, list[str]]] = [
    ("m1_baseline", ["+experiment=pusht_baseline"]),
    (
        "mot_smooth",
        [
            "+experiment=pusht_baseline",
            "motivation.smoothness_weight=0.1",
            "motivation.gamma=0.95",
        ],
    ),
    (
        "mot_composite",
        [
            "+experiment=pusht_baseline",
            "motivation.smoothness_weight=0.1",
            "motivation.plausibility_weight=0.05",
            "motivation.gamma=0.95",
        ],
    ),
    (
        "wa_a0_physics",
        [
            "+experiment=pusht_baseline",
            "steering=weight_adapter",
            "eval.episodic_steer_steps=2",
            "eval.satisfaction_weight=0.0",
        ],
    ),
    (
        "wa_a0002",
        [
            "+experiment=pusht_baseline",
            "steering=weight_adapter",
            "eval.episodic_steer_steps=2",
            "eval.satisfaction_weight=0.0002",
        ],
    ),
    (
        "wa_a001",
        [
            "+experiment=pusht_baseline",
            "steering=weight_adapter",
            "eval.episodic_steer_steps=2",
            "eval.satisfaction_weight=0.001",
        ],
    ),
    (
        "wa_a005",
        [
            "+experiment=pusht_baseline",
            "steering=weight_adapter",
            "eval.episodic_steer_steps=2",
            "eval.satisfaction_weight=0.005",
        ],
    ),
    (
        "wa_a05",
        [
            "+experiment=pusht_baseline",
            "steering=weight_adapter",
            "eval.episodic_steer_steps=2",
            "eval.satisfaction_weight=0.05",
        ],
    ),
    (
        "act_all",
        [
            "+experiment=pusht_baseline",
            "steering=activation",
            "steering.strength=0.15",
            "steering.protected_dims=[]",
        ],
    ),
    (
        "act_prot96",
        [
            "+experiment=pusht_baseline",
            "steering=activation",
            "steering.strength=0.15",
            f"steering.protected_dims={PROT_96}",
        ],
    ),
]


def _format_table(results: dict[str, dict[str, object]]) -> str:
    header = (
        "| Condition | SR | Block Err (px) | Angle (rad) | Sat | Base mIoU | "
        "Mean mIoU | HDS | Rel HDS | ||dPhi|| | Wirehead |"
    )
    sep = "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
    rows = [header, sep]
    for name, data in results.items():
        sr = float(data["eval/success_rate"])  # type: ignore[arg-type]
        berr = float(data.get("eval/mean_block_pos_err", float("nan")))  # type: ignore[arg-type]
        aerr = float(data.get("eval/mean_block_angle_err", float("nan")))  # type: ignore[arg-type]
        sat = float(data["eval/mean_satisfaction"])  # type: ignore[arg-type]
        bmiou = float(data["eval/baseline_miou"])  # type: ignore[arg-type]
        miou = float(data["eval/mean_miou"])  # type: ignore[arg-type]
        hds = float(data["eval/mean_hds"])  # type: ignore[arg-type]
        rhds = float(data.get("eval/rel_hds", 0.0))  # type: ignore[arg-type]
        dnorm = data.get("eval/mean_delta_norm")
        dnorm_str = f"{float(dnorm):.3f}" if isinstance(dnorm, (int, float)) else "-"
        wf = data.get("eval/wireheading_flag")
        wf_str = f"{int(float(wf))}" if isinstance(wf, (int, float)) else "-"
        rows.append(
            f"| `{name}` | {sr:.2f} | {berr:.1f} | {aerr:.3f} | {sat:.1f} | "
            f"{bmiou:.3f} | {miou:.3f} | {hds:.3f} | {rhds:.2f} | {dnorm_str} | {wf_str} |"
        )
    return "\n".join(rows)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    results: dict[str, dict[str, object]] = {}
    base_sat: float | None = None
    base_sr: float | None = None
    t_start = time.perf_counter()

    for idx, (name, overrides) in enumerate(CONDITIONS, start=1):
        out_json = OUT_DIR / f"{name}.json"
        cmd = [
            sys.executable,
            "scripts/eval_planning.py",
            *overrides,
            "seed=42",
            "eval.num_episodes=10",
            "wandb.mode=disabled",
            f"eval.output_json={out_json}",
        ]
        if base_sat is not None and base_sr is not None:
            cmd.extend(
                [
                    f"eval.baseline_satisfaction={base_sat}",
                    f"eval.baseline_success_rate={base_sr}",
                ]
            )

        print(f"\n=== [{idx}/{len(CONDITIONS)}] Running {name} ===")
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, check=True)
        assert proc.returncode == 0
        elapsed = time.perf_counter() - t0
        data = json.loads(out_json.read_text())
        results[name] = data
        print(f"=== Completed {name} in {elapsed:.1f}s ===")

        if name == "m1_baseline":
            base_sat = float(data["eval/mean_satisfaction"])
            base_sr = float(data["eval/success_rate"])

    summary_path = OUT_DIR / "summary.json"
    summary_path.write_text(json.dumps(results, indent=2) + "\n")

    table = _format_table(results)
    print(f"\n\nM2 Ablation Sweep Complete in {time.perf_counter() - t_start:.1f}s\n")
    print(table)
    print(f"\nSaved consolidated summary to {summary_path}")


if __name__ == "__main__":
    main()
