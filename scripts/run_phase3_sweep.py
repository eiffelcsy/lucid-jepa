"""Track A Phase 3 multi-seed sweep orchestrator (Lucid-TTA, shifts, controls, DINO-WM)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Support running directly via `python scripts/run_phase3_sweep.py`
_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from run_phase2_sweep import run_sweep  # noqa: E402


def build_phase3_suite_specs(
    suite: str,
) -> tuple[list[str], dict[str, list[str]], dict[str, str]]:
    """Return ``(base_overrides, conditions_map, meta)`` for named Track A Phase 3 suites."""
    if suite == "smoke_phase3":
        base = ["+experiment=smoke_dummy", "eval.audit_start_step=1", "planner.receding_horizon=1"]
        conds = {
            "m1_baseline": ["steering=none", "motivation.smoothness_weight=0.0"],
            "adajepa_a0": [
                "steering=weight_adapter",
                "eval.episodic_steer_steps=1",
                "eval.satisfaction_weight=0.0",
            ],
            "optta_a05": [
                "steering=weight_adapter",
                "eval.episodic_steer_steps=1",
                "eval.satisfaction_weight=0.05",
            ],
            "lucid_tta": [
                "steering=lucid_tta",
                "eval.episodic_steer_steps=1",
                "eval.satisfaction_weight=0.05",
                "planner.grounding_weight=0.1",
                "planner.grounded_proposal_rehearsal=true",
            ],
            "oracle_tta": [
                "steering=oracle_tta",
                "steering.cons_weight=0.5",
                "steering.obs_weight=0.0",
                "eval.episodic_steer_steps=1",
                "eval.satisfaction_weight=0.05",
            ],
        }
        return base, conds, {"baseline": "m1_baseline", "manifest_template": ""}

    if suite == "pusht_controls":
        base = [
            "+experiment=pusht_paper_parity",
            "eval.probe_checkpoint_path=checkpoints/pusht_probe_v2.pt",
            "eval.audit_dataset_path=outputs/audit_datasets/pusht_audit_100.pt",
        ]
        conds: dict[str, list[str]] = {
            "m1_baseline": [],
            # Critical beta=0.0 pure multi-step anchor control
            "pref_v2_b0": [
                "steering=weight_adapter",
                "eval.episodic_steer_steps=0",
                "eval.adapter_checkpoint_path=checkpoints/pref_v2_b0.pt",
            ],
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
            "mot_mc_dropout_m4": [
                "planner.mc_dropout_weight=0.05",
                "planner.mc_dropout_samples=4",
            ],
            "mot_mc_dropout_m8": [
                "planner.mc_dropout_weight=0.05",
                "planner.mc_dropout_samples=8",
            ],
        }
        for s_val in (0.05, 0.15, 0.30, 0.50, 0.80):
            tag = str(s_val).replace(".", "")
            conds[f"act_all_s{tag}"] = [
                "steering=activation",
                f"steering.strength={s_val}",
                "steering.protected_dims=[]",
            ]
            conds[f"act_subspace_s{tag}"] = [
                "steering=activation",
                f"steering.strength={s_val}",
                "steering.protected_basis_path=checkpoints/pusht_subspace_k32.pt",
            ]
        return (
            base,
            conds,
            {
                "baseline": "m1_baseline",
                "manifest_template": "data/pusht_manifests/eval_seed_{seed}.npz",
            },
        )

    if suite == "pusht_shift_lucid":
        base = [
            "+experiment=pusht_paper_parity",
            "planner.receding_horizon=2",
            "env.block_mass_scale=2.0",
            "env.action_gain_scale=0.7",
            "env.brightness_scale=1.25",
            "env.num_distractors=3",
            "eval.probe_checkpoint_path=checkpoints/pusht_probe_v2.pt",
            "eval.audit_dataset_path=outputs/audit_datasets/pusht_audit_100.pt",
            "eval.ref_buffer_path=outputs/ref_buffers/pusht_ref_128.pt",
        ]
        conds = {
            "m1_baseline": [],
            "adajepa_a0": [
                "steering=weight_adapter",
                "eval.episodic_steer_steps=2",
                "eval.satisfaction_weight=0.0",
            ],
            "optta_a0002": [
                "steering=weight_adapter",
                "eval.episodic_steer_steps=2",
                "eval.satisfaction_weight=0.0002",
            ],
            "optta_a001": [
                "steering=weight_adapter",
                "eval.episodic_steer_steps=2",
                "eval.satisfaction_weight=0.001",
            ],
            "optta_a05": [
                "steering=weight_adapter",
                "eval.episodic_steer_steps=2",
                "eval.satisfaction_weight=0.05",
            ],
            "lucid_tta": [
                "steering=lucid_tta",
                "eval.episodic_steer_steps=2",
                "eval.satisfaction_weight=0.05",
                "planner.grounding_weight=0.1",
                "planner.grounded_proposal_rehearsal=true",
            ],
            "lucid_tta_no_pcgrad": [
                "steering=lucid_tta",
                "steering.use_grad_conflict_proj=false",
                "eval.episodic_steer_steps=2",
                "eval.satisfaction_weight=0.05",
            ],
            "lucid_tta_no_ref": [
                "steering=lucid_tta",
                "steering.use_replay_breakage_gate=false",
                "eval.episodic_steer_steps=2",
                "eval.satisfaction_weight=0.05",
            ],
            "lucid_tta_no_ust": [
                "steering=lucid_tta",
                "steering.use_rollout_stability_gate=false",
                "eval.episodic_steer_steps=2",
                "eval.satisfaction_weight=0.05",
            ],
            "oracle_tta": [
                "steering=oracle_tta",
                "steering.protected_basis_path=checkpoints/pusht_subspace_k32.pt",
                "steering.cons_weight=0.5",
                "steering.obs_weight=0.0",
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

    if suite == "tworoom_lucid":
        base = [
            "+experiment=tworoom_baseline",
            "env.backend=swm",
            "planner.receding_horizon=2",
            "eval.probe_checkpoint_path=checkpoints/tworoom_probe_v2.pt",
            "eval.audit_dataset_path=outputs/audit_datasets/tworoom_audit_100.pt",
            "eval.ref_buffer_path=outputs/ref_buffers/tworoom_ref_128.pt",
        ]
        conds = {
            "m1_baseline": [],
            "adajepa_a0": [
                "steering=weight_adapter",
                "eval.episodic_steer_steps=2",
                "eval.satisfaction_weight=0.0",
            ],
            "optta_a0002": [
                "steering=weight_adapter",
                "eval.episodic_steer_steps=2",
                "eval.satisfaction_weight=0.0002",
            ],
            "optta_a001": [
                "steering=weight_adapter",
                "eval.episodic_steer_steps=2",
                "eval.satisfaction_weight=0.001",
            ],
            "optta_a05": [
                "steering=weight_adapter",
                "eval.episodic_steer_steps=2",
                "eval.satisfaction_weight=0.05",
            ],
            "lucid_tta": [
                "steering=lucid_tta",
                "eval.episodic_steer_steps=2",
                "eval.satisfaction_weight=0.05",
                "planner.grounding_weight=0.1",
                "planner.grounded_proposal_rehearsal=true",
            ],
            "lucid_tta_no_pcgrad": [
                "steering=lucid_tta",
                "steering.use_grad_conflict_proj=false",
                "eval.episodic_steer_steps=2",
                "eval.satisfaction_weight=0.05",
            ],
            "lucid_tta_no_ref": [
                "steering=lucid_tta",
                "steering.use_replay_breakage_gate=false",
                "eval.episodic_steer_steps=2",
                "eval.satisfaction_weight=0.05",
            ],
            "oracle_tta": [
                "steering=oracle_tta",
                "steering.cons_weight=0.5",
                "steering.obs_weight=0.5",
                "eval.episodic_steer_steps=2",
                "eval.satisfaction_weight=0.05",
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

    if suite == "cube_shift_lucid":
        base = [
            "+experiment=ogbench_cube_baseline",
            "env.action_scaler_path=data/cube_expert_manifests/action_scaler.json",
            "env.cube_mass_scale=2.0",
            "env.cube_friction_scale=0.5",
            "env.action_gain_scale=0.8",
            "planner.receding_horizon=2",
            "eval.probe_checkpoint_path=checkpoints/cube_expert_probe_v2.pt",
            "eval.audit_dataset_path=outputs/audit_datasets/cube_expert_audit_100.pt",
            "eval.ref_buffer_path=outputs/ref_buffers/cube_expert_ref_128.pt",
        ]
        conds = {
            "m1_baseline": [],
            "mot_smooth_l2": [
                "motivation.smoothness_weight=0.1",
                "motivation.smoothness_mode=l2",
                "motivation.gamma=0.95",
            ],
            "mot_smooth_huber": [
                "motivation.smoothness_weight=0.1",
                "motivation.smoothness_mode=huber",
                "motivation.smoothness_huber_delta=1.0",
                "motivation.gamma=0.95",
            ],
            "mot_smooth_trimmed": [
                "motivation.smoothness_weight=0.1",
                "motivation.smoothness_mode=trimmed",
                "motivation.smoothness_trim_k=1",
                "motivation.gamma=0.95",
            ],
            "adajepa_a0": [
                "steering=weight_adapter",
                "eval.episodic_steer_steps=2",
                "eval.satisfaction_weight=0.0",
            ],
            "optta_a001": [
                "steering=weight_adapter",
                "eval.episodic_steer_steps=2",
                "eval.satisfaction_weight=0.001",
            ],
            "optta_a05": [
                "steering=weight_adapter",
                "eval.episodic_steer_steps=2",
                "eval.satisfaction_weight=0.05",
            ],
            "lucid_tta": [
                "steering=lucid_tta",
                "eval.episodic_steer_steps=2",
                "eval.satisfaction_weight=0.05",
                "planner.grounding_weight=0.1",
                "planner.grounded_proposal_rehearsal=true",
            ],
            "oracle_tta": [
                "steering=oracle_tta",
                "steering.protected_basis_path=checkpoints/cube_expert_subspace_k32.pt",
                "steering.cons_weight=0.5",
                "steering.obs_weight=0.0",
                "eval.episodic_steer_steps=2",
                "eval.satisfaction_weight=0.05",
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

    if suite == "dinowm_pusht":
        base = [
            "+experiment=pusht_paper_parity",
            "model=dinowm",
            "probe=segmentation_patch",
            "eval.lewm_hf_dir=null",
            "eval.dinowm_ckpt_path=checkpoints/dinowm-pusht.pt",
            "eval.probe_checkpoint_path=checkpoints/dinowm_pusht_probe.pt",
            "eval.audit_dataset_path=outputs/audit_datasets/pusht_audit_100.pt",
            "eval.ref_buffer_path=outputs/ref_buffers/dinowm_pusht_ref_128.pt",
            "planner.receding_horizon=2",
        ]
        conds = {
            "m1_baseline": [],
            "adajepa_a0": [
                "steering=weight_adapter",
                "eval.episodic_steer_steps=2",
                "eval.satisfaction_weight=0.0",
            ],
            "optta_a001": [
                "steering=weight_adapter",
                "eval.episodic_steer_steps=2",
                "eval.satisfaction_weight=0.001",
            ],
            "optta_a05": [
                "steering=weight_adapter",
                "eval.episodic_steer_steps=2",
                "eval.satisfaction_weight=0.05",
            ],
            "lucid_tta": [
                "steering=lucid_tta",
                "eval.episodic_steer_steps=2",
                "eval.satisfaction_weight=0.05",
                "planner.grounding_weight=0.1",
                "planner.grounded_proposal_rehearsal=true",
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

    raise ValueError(f"Unknown Phase 3 suite '{suite}'.")


ALL_PHASE3_SUITES: tuple[str, ...] = (
    "smoke_phase3",
    "pusht_controls",
    "pusht_shift_lucid",
    "tworoom_lucid",
    "cube_shift_lucid",
    "dinowm_pusht",
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=ALL_PHASE3_SUITES, required=True)
    parser.add_argument("--seeds", default="42,43,44,45,46")
    parser.add_argument("--num-episodes", type=int, default=50)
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
    out_dir = args.out_dir or Path("outputs/phase3") / args.suite
    base_overrides, conditions, meta = build_phase3_suite_specs(args.suite)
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
        title_prefix="Phase 3 Track A Pareto Frontier",
    )


if __name__ == "__main__":
    main()
