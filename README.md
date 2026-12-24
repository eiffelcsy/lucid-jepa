# lucid-jepa

Research codebase built directly around the official **[LeWorldModel (`lucas-maes/le-wm`)](https://github.com/lucas-maes/le-wm)** baseline ([arXiv:2603.19312](https://arxiv.org/abs/2603.19312)), studying latent mental rehearsal and how to prevent **optimistic latent wireheading** during test-time adaptation using:

1. **Internal self-satisfaction & grounded proposal scoring** purely in latent space (`GoalEnergyScorer`, contact-aware `TrajectorySmoothnessScorer` with `l2`/`huber`/`trimmed` modes, `SIGReg`-calibrated `EmpiricalPlausibilityScorer`, and zero-training `MCDropoutUncertaintyScorer`).
2. **Selective episodic steering & mask-free physical grounding** (LoRA fast-weight adapters on LeWM's `action_encoder` / `adaLN_modulation` layers and `ActivationSteerer` with optional probe-Jacobian subspace projection, bit-for-bit episode resets). The target Phase 3 algorithm (`Lucid-TTA`) extracts physical grounding **mask-free from weight-steering dynamics** on unlabeled real transitions (physics-vs-goal gradient conflict projection, multi-step replay breakage, and weight-update rollout stability).
3. **Independent anti-hallucination audits** via a frozen, real-only `SegmentationProbe` v2 (`coord_res_unet`) evaluated prospectively and on matched-state held-out rollouts (`HDS`, baseline-relative `ΔHDS`, centroid error, missing-object rate).

## Quickstart

Clone with submodules (or initialize `third_party/le-wm` after cloning):

```bash
git submodule update --init --recursive
uv sync
uv run pytest -v
make lint
make smoke
```

To run the training and evaluation smoke pipelines directly:

```bash
uv run python scripts/train_jepa.py +experiment=smoke_dummy
uv run python scripts/eval_planning.py +experiment=smoke_dummy
```

Optional simulator dependencies (for Push-T / MuJoCo / OGBench next):

```bash
uv sync --extra envs
```

### Loading Official Pretrained LeWM Checkpoints

Download any official Hugging Face LeWM repo (e.g., `quentinll/lewm-pusht`) containing `config.json` and `weights.pt`, then pass `eval.lewm_hf_dir`:

```bash
hf download quentinll/lewm-pusht --local-dir checkpoints/lewm-pusht
uv run python scripts/eval_planning.py eval.lewm_hf_dir=checkpoints/lewm-pusht
```

Or in Python:

```python
from lucid_jepa.models import JEPAWorldModel

world_model = JEPAWorldModel.from_hf_checkpoint("checkpoints/lewm-pusht")
```

## Repository Map

```text
lucid-jepa/
├── third_party/
│   ├── le-wm/              # Official lucas-maes/le-wm git submodule (MIT)
│   └── optta/              # Official akshaymete/optta git submodule (MIT)
├── configs/                # Hydra YAML configs (model/lewm.yaml matches published LeWM)
├── docs/
│   ├── RESEARCH_SPEC.md        # Formal math: JEPA, grounded satisfaction, Lucid-TTA, independent audit
│   ├── ARCHITECTURE.md         # Dataflow diagram, frozen vs. steerable weights, tensor contracts
│   ├── NOVELTY_ANALYSIS.md     # Literature positioning (2011–2026), novelty audit & publication strategy
│   ├── L40S_RUNBOOK.md         # Single-L40S scaling commands (Push-T, Two-Room, Cube, LIBERO)
│   ├── PHASE1_ROADMAP.md       # Completed Phase 1 milestone checklist (M0–M3)
│   ├── PHASE1_REPORT.md        # Historical 16-condition Phase 1 results
│   ├── PHASE2_SPEC.md          # Phase 2 paper-parity public-dataset spec (M4–M8)
│   ├── PHASE2_REPORT.md        # Phase 2 results (1,380+ episodes, Probe v2, Cube 3D)
│   ├── PHASE3_PILOT_REPORT.md  # Mac MPS Lucid-TTA pilot results & root-cause diagnosis
│   ├── OFFICIAL_OPTTA_AUDIT.md # Verbatim OpTTA audit (blur4 & clean) + Lucid-TTA v3 design
│   ├── REGIME_C_EXPLAINER.md   # Plain-language Regime C (Lucid-TTA) explainer
│   └── EXPERIMENT_EXPLAINER.md # Plain-language Phase 1 component walkthrough
├── scripts/
│   ├── train_jepa.py                    # Official LeWM + frozen segmentation probe training loop
│   ├── train_probe.py                   # Frozen-backbone SegmentationProbe v1/v2/patch_conv trainer
│   ├── train_preference_adapter.py      # Regime A v1/v2 offline preference-aligned LoRA adapter trainer
│   ├── prepare_tworoom_dataset.py       # Disjoint Two-Room manifest builder (HDF5 / simulator)
│   ├── build_subspace_basis.py          # Probe-Jacobian SVD basis extractor (oracle / activation steering)
│   ├── build_audit_dataset.py           # Deterministic matched-state held-out audit dataset builder
│   ├── build_ref_buffer.py              # Strictly unlabeled read-only B_ref builder for mask-free Lucid-TTA
│   ├── diagnose_cls_bottleneck.py       # [CLS] vs. 16x16 patch-token k=0 ceiling diagnostic
│   ├── diagnose_nullspace_wireheading.py # Proposition 1 buffer-Jacobian rank & ker(J_B) diagnostic
│   ├── eval_planning.py                 # Closed-loop CEM planning + prospective & matched-state audits
│   ├── audit_official_optta.py          # Verbatim official OpTTA & Lucid-TTA v3 multi-env evaluator
│   ├── run_lucid_v3_sweep.py            # 7-arm Lucid-TTA v3 vs. official OpTTA sweep orchestrator
│   ├── run_phase3_sweep.py              # Track A Phase 3 orchestrator (Lucid-TTA, shifts, controls, DINO-WM)
│   ├── run_phase2_sweep.py              # Resume-capable multi-seed Phase 2/3 sweep engine
│   ├── run_m2_ablations.py              # Historical Phase 1 M2 ablation sweep
│   └── run_m3_pareto.py                 # Historical Phase 1 M3 Pareto analysis
├── src/lucid_jepa/
│   ├── envs/               # BaseEnv, Dummy, Push-T (+shifts), Two-Room, OGBench-Cube (+shifts), LIBERO
│   ├── data/               # Disjoint HDF5 / Lance dataset loaders & manifest builders
│   ├── models/             # Official LeWM wrapper (lewm.py, jepa.py) & DINO-WM patch-token model (dinowm.py)
│   ├── motivation/         # SelfSatisfactionScorer, contact-aware smoothness, empirical & MC-Dropout
│   ├── planning/           # CEMPlanner latent MPC planner (deterministic seeding, grounded rehearsal)
│   ├── probes/             # SegmentationProbe v1/v2/patch_conv, audit_dataset, wall-phasing & ΔHDS checks
│   ├── steering/           # LucidTTAv3Adapter, OfficialOpTTAAdapter, LucidTTAAdapter, ProbeGuidedOracleAdapter, ReferenceReplayBuffer, SelectiveWeightAdapter, ActivationSteerer, subspace.py
│   ├── eval_stats.py       # Paired bootstrap CIs, permutation & exact McNemar tests, wh_delta_ci
│   └── factory.py          # Shared Hydra component builders
└── tests/                  # Fast CPU unit and end-to-end smoke tests
```

## Documentation

- [docs/RESEARCH_SPEC.md](docs/RESEARCH_SPEC.md) — Formal math: JEPA, grounded self-satisfaction, `Lucid-TTA` mask-free grounding, and independent audit criteria.
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — System dataflow, frozen vs. episodically adapted weights, lifecycle guarantees, and tensor shapes.
- [docs/NOVELTY_ANALYSIS.md](docs/NOVELTY_ANALYSIS.md) — Competitive 2011–2026 literature survey, 3-tier novelty audit, and top-conference publication plan.
- [docs/PHASE2_REPORT.md](docs/PHASE2_REPORT.md) — Phase 2 paper-parity Push-T & OGBench-Cube results (`1,380+` episodes), Probe v2, and `[CLS]` bottleneck diagnostics.
- [docs/PHASE3_PILOT_REPORT.md](docs/PHASE3_PILOT_REPORT.md) — Mac MPS `Lucid-TTA` pilot comparison vs. Phase 2 (`OpTTA` / `AdaJEPA`), root-cause diagnosis, and pre-L40S decision gate.
- [docs/OFFICIAL_OPTTA_AUDIT.md](docs/OFFICIAL_OPTTA_AUDIT.md) — Verbatim `akshaymete/optta` audit (`blur4` & `clean` Push-T) and precision-weighted `Lucid-TTA v3` formulation.
- [docs/L40S_RUNBOOK.md](docs/L40S_RUNBOOK.md) — Single-L40S execution commands across Push-T, Two-Room, OGBench-Cube, LIBERO, and Track A ablations.
- [docs/PHASE2_SPEC.md](docs/PHASE2_SPEC.md) — Phase 2 paper-parity benchmark specification (M4–M8).
- [docs/PHASE1_REPORT.md](docs/PHASE1_REPORT.md) — Historical 16-condition Phase 1 results.
- [docs/PHASE1_ROADMAP.md](docs/PHASE1_ROADMAP.md) — Historical Phase 1 milestone checklist.
- [docs/REGIME_C_EXPLAINER.md](docs/REGIME_C_EXPLAINER.md) — Plain-language Regime C (`Lucid-TTA`) mask-free grounded steering explainer.
- [docs/EXPERIMENT_EXPLAINER.md](docs/EXPERIMENT_EXPLAINER.md) — Plain-language Phase 1 component walkthrough.
- [AGENTS.md](AGENTS.md) — Repository layout and common commands.
