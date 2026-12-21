# AGENTS.md — Repository Guide for Coding Agents

## Project Summary
`lucid-jepa` wraps the official **[`lucas-maes/le-wm`](https://github.com/lucas-maes/le-wm)** baseline (git submodule at `third_party/le-wm`) with:
1. Internal latent **self-satisfaction** scoring (`GoalEnergyScorer`, `TrajectorySmoothnessScorer`, `ManifoldPlausibilityScorer`, `CompositeSatisfactionScorer`).
2. Episodic **steering** (`SelectiveWeightAdapter`, `ActivationSteerer`) with strict reset semantics.
3. Anti-hallucination **rollout-faithfulness** audits via a frozen `SegmentationProbe` predicting object masks from imagined latents $\hat{z}_{t+k}$.

See [docs/RESEARCH_SPEC.md](docs/RESEARCH_SPEC.md) for the mathematical definitions.

## Repo Layout
- `third_party/le-wm/` — Official `lucas-maes/le-wm` git submodule (loaded via `importlib` in `src/lucid_jepa/models/lewm.py`; do not modify directly).
- `src/lucid_jepa/models/` — `lewm.py` (official LeWM loader, HF `ViTModel` builder matching `vit_hf`, `load_lewm_from_hf_dir`) and `jepa.py` (`JEPAWorldModel`).
- `src/lucid_jepa/motivation/` — `SelfSatisfactionScorer` interface and concrete scorers.
- `src/lucid_jepa/steering/` — `LatentSteerer` base, `SelectiveWeightAdapter`, `ActivationSteerer`.
- `src/lucid_jepa/planning/` — `CEMPlanner` latent MPC planner.
- `src/lucid_jepa/probes/` — `SegmentationProbe`, `compute_rollout_faithfulness`, `is_wireheading`.
- `src/lucid_jepa/envs/` — `BaseEnv` interface, `DummyMovingObjectEnv`, and `PushTEnv`.
- `src/lucid_jepa/factory.py` — Hydra config builders shared by scripts.
- `configs/` — Hydra YAML configs (`model/lewm.yaml` matches published LeWM; `model/tiny_debug.yaml` for CPU tests).
- `scripts/` — `train_jepa.py` and `eval_planning.py` (supports `eval.lewm_hf_dir`).
- `tests/` — Pytest suite.

## Commands
- Init submodule: `git submodule update --init --recursive`
- Install deps: `uv sync` (Python 3.12 pinned via `.python-version`, `requires-python >= 3.11`)
- Unit & e2e tests: `make test` (`uv run pytest`)
- Lint: `make lint` (`uv run ruff check src tests scripts`)
- Format: `make format` (`uv run ruff format src tests scripts`)
- Smoke test: `make smoke`
