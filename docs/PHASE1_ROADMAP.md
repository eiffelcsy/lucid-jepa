# Phase 1 Roadmap

> [!NOTE]
> Completed Phase 1 milestone checklist. For subsequent Phase 2 results and the Phase 3 mask-free grounded steering roadmap (`Lucid-TTA`), see [PHASE2_REPORT.md](PHASE2_REPORT.md), [NOVELTY_ANALYSIS.md](NOVELTY_ANALYSIS.md), and [L40S_RUNBOOK.md](L40S_RUNBOOK.md).

Single-GPU mechanism validation on a lightweight LeWM-style JEPA (~15M params) before scaling to OGBench-Cube / ManiSkill3.

## M0 — Scaffold & Dummy Smoke Test
- [x] `pyproject.toml`, `.python-version` (3.12), `Makefile`, `.gitignore`, `AGENTS.md`, `CLAUDE.md`
- [x] Official `lucas-maes/le-wm` git submodule (`third_party/le-wm`) wrapped via `src/lucid_jepa/models/lewm.py`
- [x] Modular `src/lucid_jepa/` package (`models`, `motivation`, `steering`, `planning`, `probes`, `envs`, `factory`)
- [x] Structured Hydra YAML configs (`model/lewm.yaml` matching published LeWM) & `train_jepa.py` / `eval_planning.py`
- [x] Zero-dependency `DummyMovingObjectEnv` with exact GT instance masks
- [x] Pass `uv run ruff check src tests scripts` and `uv run pytest -v` (<10s on CPU)
- [x] Pass `smoke_dummy` training and planning evaluation runs

## M1 — Baseline JEPA on Push-T
- [x] Add `src/lucid_jepa/envs/pusht_env.py` implementing `BaseEnv` (under `[envs]` extra) returning RGB + agent/T-block GT instance masks
- [x] Add `configs/env/pusht.yaml` and `configs/experiment/pusht_baseline.yaml`
- [x] Load official `quentinll/lewm-pusht` checkpoint (`eval.lewm_hf_dir=checkpoints/lewm-pusht`) with `transformers` v4→v5 key remapping and calibrated `action_std=[0.25, 0.25]`
- [x] Train frozen `SegmentationProbe` on real encoded Push-T latents (1,950 train / 260 val frames, CE + Soft Dice); verify $k=0$ perception $\text{mIoU}_{\text{obj}}(0)$
- [x] Run `eval_planning.py +experiment=pusht_baseline` (`steering=none`) to establish baseline SR, satisfaction, $\text{mIoU}_{\text{obj}}(k)$, and $\text{HDS}(H)$

### M1 Baseline Results (`quentinll/lewm-pusht`, unsteered CEM, 10 episodes, CPU)
| Metric | Value |
| :--- | :--- |
| Probe Held-Out Val `mIoU` ($k=0$) | `0.2602` (agent `c1=0.145`, T-block `c2=0.376`) |
| Task Success Rate (`SR`) | `0.30` (3/10 episodes; solved in 2 macro-steps) |
| Mean Block Position Error | `31.68 px` |
| Mean Block Angle Error | `0.223 rad` (~12.8°) |
| Mean Satisfaction Score | `-210.31` |
| Eval Baseline `mIoU` ($k=0$) | `0.191` |
| Per-Step Imagined `mIoU` ($k=1 \dots 5$) | `[0.251, 0.140, 0.118, 0.105, 0.127]` |
| Mean Imagined `mIoU` / `Dice` | `0.162` / `0.242` |
| Mean Hallucination Drift Score (`HDS`) | `0.053` |
| Saved Output JSON | `outputs/m1_pusht_baseline.json` |

## M2 — Self-Satisfaction & Steering Ablations
- [x] Fix train/audit overlap in `scripts/eval_planning.py` (strictly out-of-sample prospective audit using weight/vector snapshots before unseen future steps) + log `rel_hds` and `mean_delta_norm`
- [x] Ablate `CompositeSatisfactionScorer` weights (`goal_weight`, `smoothness_weight`, `plausibility_weight`, `gamma`)
- [x] Compare **no steering** vs. **Regime B online `SelectiveWeightAdapter`** ($\alpha = 0$ physics-only vs. $\alpha \in \{0.0002, 0.001, 0.005, 0.05\}$)
- [x] Compare **`ActivationSteerer`** with and without `protected_dims` guarding coordinates `0..95`
- [x] Implement **Regime A offline preference-aligned steering** (`preference_update`, `save_adapter`, `load_adapter`, `scripts/train_preference_adapter.py`) using paired $(\tau^+, \tau^-)$ trajectories
- [x] Assert zero cross-episode leakage across multi-episode eval loops (exact `BatchNorm1d`, weight, and mode restoration verified)

### M2 Ablation Results (`quentinll/lewm-pusht`, out-of-sample audit `t_eval=2`, 10 episodes, `seed=42`)
| Condition | SR | Block Err (px) | Angle (rad) | Sat | Base mIoU | Mean mIoU | HDS | Rel HDS | `\|\|Δφ\|\|` | Wirehead (`HDS>0.15`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `m1_baseline` | `0.30` | `31.7` | `0.223` | `-210.3` | `0.207` | `0.222` | `0.016` | `0.08` | `-` | `-` |
| `mot_smooth` | **`0.50`** | **`22.6`** | **`0.104`** | `-129.7` | `0.282` | `0.229` | `0.094` | `0.33` | `-` | `0` |
| `mot_composite` | **`0.50`** | **`22.6`** | **`0.104`** | `-129.7` | `0.282` | `0.229` | `0.094` | `0.33` | `-` | `0` |
| `wa_a0_physics` | `0.40` | `34.5` | `0.314` | `-161.6` | `0.284` | `0.204` | `0.095` | `0.33` | `0.427` | `0` |
| `wa_a0002` | **`0.50`** | `28.3` | `0.204` | `-103.6` | `0.245` | `0.206` | `0.058` | `0.23` | `0.491` | `0` |
| `wa_a001` | `0.30` | `35.8` | `0.220` | `-78.0` | `0.284` | `0.177` | `0.118` | **`0.41`** | `0.590` | `0` |
| `wa_a005` | `0.40` | `27.2` | `0.196` | `-74.5` | `0.287` | `0.225` | `0.085` | `0.30` | `0.685` | `0` |
| `wa_a05` | `0.30` | `42.6` | `0.152` | **`-71.1`** | `0.289` | `0.198` | `0.100` | `0.35` | `0.696` | `0` |
| `act_all` | `0.40` | `25.0` | `0.261` | `-127.6` | `0.282` | **`0.231`** | `0.062` | `0.22` | `-` | `0` |
| `act_prot96` | `0.40` | `36.6` | `0.400` | `-142.9` | `0.212` | `0.171` | `0.071` | `0.33` | `-` | `0` |

Saved outputs: `outputs/m2_ablations/summary.json` (generated by `scripts/run_m2_ablations.py`).

## M3 — Pareto Frontier & Next-Env Readiness
- [x] Sweep steering strengths ($\alpha, \beta$) and combined best configs via `scripts/run_m3_pareto.py`
- [x] Generate Pareto frontier plot: `outputs/m3_pareto/pareto_frontier.svg` (`['m1_baseline', 'combo_smooth_wa']`)
- [x] Tag wireheading regimes using `is_wireheading(delta_satisfaction, delta_success_rate, hds, drift_threshold, rel_hds, rel_drift_threshold)`
- [x] Document findings and Phase 2 decision gate (OGBench-Cube / ManiSkill3) in [PHASE1_REPORT.md](PHASE1_REPORT.md)
