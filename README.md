# lucid-jepa

Phase 1 research codebase built directly around the official **[LeWorldModel (`lucas-maes/le-wm`)](https://github.com/lucas-maes/le-wm)** baseline ([arXiv:2603.19312](https://arxiv.org/abs/2603.19312)), investigating latent "mental rehearsal" using:

1. **Internal self-satisfaction scoring** purely in latent space (goal energy, trajectory smoothness/straightness, manifold plausibility).
2. **Selective episodic steering** (LoRA-style fast-weight adapters on LeWM's `action_encoder` / `adaLN_modulation` layers and masked inference-time activation steering on `pred_proj`) with strict episode-boundary resets.
3. **Anti-hallucination rollout-faithfulness audits** via a frozen segmentation probe predicting simulator object masks from multi-step imagined latents $\hat{z}_{t+k}$.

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
├── third_party/le-wm/      # Official lucas-maes/le-wm git submodule (MIT)
├── configs/                # Hydra YAML configs (model/lewm.yaml matches published LeWM)
├── docs/
│   ├── RESEARCH_SPEC.md    # Formal math: JEPA, self-satisfaction, steering, wireheading criterion
│   ├── ARCHITECTURE.md     # Dataflow diagram, frozen vs. steerable weights, tensor contracts
│   ├── PHASE1_ROADMAP.md   # Milestone checklist (M0–M3)
│   ├── PHASE1_REPORT.md    # Complete 16-condition Phase 1 results & Phase 2 decision gate
│   └── PHASE2_SPEC.md      # Phase 2 paper-parity public-dataset spec & M4–M8 plan
├── scripts/
│   ├── train_jepa.py               # Official LeWM + frozen segmentation probe training loop
│   ├── train_probe.py              # Frozen-backbone SegmentationProbe trainer (CE + Soft Dice)
│   ├── train_preference_adapter.py # Regime A offline preference-aligned LoRA adapter trainer
│   ├── eval_planning.py            # Closed-loop CEM planning + out-of-sample faithfulness audit
│   ├── run_m2_ablations.py         # 10-condition M2 ablation sweep
│   └── run_m3_pareto.py            # M3 Regime A beta sweep, Pareto analysis & SVG plot
├── src/lucid_jepa/
│   ├── envs/               # BaseEnv interface, DummyMovingObjectEnv, and PushTEnv
│   ├── models/             # Direct lucas-maes/le-wm wrapper (lewm.py, jepa.py)
│   ├── motivation/         # SelfSatisfactionScorer & concrete latent energy scorers
│   ├── planning/           # CEMPlanner latent MPC planner
│   ├── probes/             # SegmentationProbe, compute_rollout_faithfulness, is_wireheading
│   ├── steering/           # LatentSteerer base, SelectiveWeightAdapter, ActivationSteerer
│   └── factory.py          # Shared Hydra component builders
└── tests/                  # Fast CPU unit and end-to-end smoke tests
```

## Documentation

- [docs/RESEARCH_SPEC.md](docs/RESEARCH_SPEC.md) — Hypothesis, objectives, steering update rules, and wireheading audit criteria.
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — System dataflow, frozen vs. episodically adapted weights, and tensor shapes.
- [docs/PHASE1_ROADMAP.md](docs/PHASE1_ROADMAP.md) — Phase 1 milestone checklist.
- [docs/PHASE1_REPORT.md](docs/PHASE1_REPORT.md) — Complete 16-condition Phase 1 results, Pareto frontier, and Phase 2 decision gate.
- [docs/PHASE2_SPEC.md](docs/PHASE2_SPEC.md) — Phase 2 specification prioritizing official public datasets (`pusht_expert_train`, `ogbench/cube_single_expert`), LeWM/DINO-WM/PLDM paper-parity benchmarking, and M4–M8 plan.
- [AGENTS.md](AGENTS.md) — Repository layout and common commands.
