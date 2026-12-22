# Phase 2 Specification & Sequential Implementation Plan

> [!NOTE]
> Phase 2 execution results are documented in [PHASE2_REPORT.md](PHASE2_REPORT.md). For the updated Phase 3 direction—mask-free weight-steering physical grounding (`Lucid-TTA`), independent external probe auditing, and publication experiments—see [RESEARCH_SPEC.md](RESEARCH_SPEC.md), [NOVELTY_ANALYSIS.md](NOVELTY_ANALYSIS.md), and [L40S_RUNBOOK.md](L40S_RUNBOOK.md).

This document specifies the Phase 2 experimental procedure, required code/config scaffolding, and step-by-step implementation plan (Milestones **M4–M8**). Each stage states what we build, **why it comes in that exact order**, how we verify it, and what exit criteria gate the next stage.

For Phase 1 background, architecture details, and limitations see [EXPERIMENT_EXPLAINER.md](EXPERIMENT_EXPLAINER.md) and [PHASE1_REPORT.md](PHASE1_REPORT.md).

---

## 1. Phase 2 Objectives & Scientific Questions

Phase 1 demonstrated proof-of-mechanism on Push-T (`combo_smooth_wa` doubled SR `0.30 → 0.60` while over-steering triggered wireheading), but left five gaps open: non-comparable synthetic evaluation splits, small scale (`10` episodes × `1` seed), a low-resolution probe (`val_miou=0.26`), an inactive plausibility term, and 2D-only evaluation. Phase 2 must answer:

1. **Direct paper-parity benchmarking on public datasets (Priority 0):** Align Push-T and OGBench-Cube evaluation with the exact upstream `lucas-maes/le-wm` (`arXiv:2603.19312`) / `stable-worldmodel` protocol using the official public Hugging Face datasets (`pusht_expert_train` from `quentinll/lewm-pusht` and `ogbench/cube_single_expert` from `quentinll/lewm-cube`) so reported numbers are directly comparable to LeWM, DINO-WM, PLDM, LeJEPA, and related world-model planning papers.
2. **Statistical validity:** Does `combo_smooth_wa` significantly beat `m1_baseline` (and single-mechanism ablations) across **50 episodes × 3 seeds** with upstream-matched action scaling and confound-free matched-state faithfulness audits? Does over-steering (`wa_a05`) trigger wireheading reliably across all seeds?
3. **Instrument quality:** Can an upgraded `[CLS]`-based `SegmentationProbe` v2 reach `val_miou >= 0.55–0.60` (and high dynamic range for `HDS`, centroid error, and missing-object rate), and does an *active* plausibility/uncertainty term (SIGReg-calibrated or MC-Dropout) improve the SR–HDS frontier?
4. **Fixing underperforming steering regimes:** Do multi-step rollout physics anchoring + larger datasets stop Regime A overfitting, and does probe-Jacobian semantic subspace projection fix `ActivationSteerer` in isotropic SIGReg latent space?
5. **3D generalization:** Do the winning mechanisms and wireheading audit transfer from 2D Push-T to 3D physics (`OGBenchCubeEnv` using official `quentinll/lewm-cube`, plus an optional `ManiSkillEnv` multi-object occlusion stress test)?

### Paper-Parity Gap Table (Phase 1 vs. Upstream LeWM / `stable-worldmodel`)

| Dimension | Phase 1 (Current) | Upstream LeWM / `stable-worldmodel` Parity Target | Source in `third_party/le-wm/` |
| :--- | :--- | :--- | :--- |
| **Eval episodes & goals** | Synthetic random starts + heuristic 25-step goals (`10` eps) | Replay `pusht_expert_train` / `ogbench/cube_single_expert` (`num_eval=50`, `goal_offset_steps=25`, `eval_budget=50`, upstream RNG sampling) | `eval.py`, `config/eval/pusht.yaml`, `config/eval/cube.yaml` |
| **Action normalization** | Hardcoded `[0.0, 0.0]` / `[0.25, 0.25]` | Exact `StandardScaler` fit on dataset `action` column | `eval.py` (`keys_to_cache: [action, ...]`) |
| **Goal cost objective** | Sum over all imagined steps `1..H` | Terminal-step MSE (`pred_emb[..., -1:, :]` vs `goal_emb[..., -1:, :]`) via `GoalEnergyScorer(terminal_only=True)` | `jepa.py:criterion` |
| **CEM planner & receding horizon** | `128` samples / `16` elites / `8` iters / `receding_horizon=1` | `300` samples / `30` elites / `30` iters / `var_scale=1.0` / `horizon=5` / `action_block=5` / `receding_horizon=5` (with `receding_horizon=1` also supported for closed-loop MPC comparison) | `config/eval/solver/cem.yaml`, `config/eval/pusht.yaml` |
| **History conditioning** | Single-frame `z_0` | Multi-frame latent/action history prefix up to `history_size=3` | `jepa.py:rollout` |
| **Dataset splits & leakage control** | Small synthetic splits with no probe/adapter/eval separation | Explicit episode-level disjoint manifests (`train_episodes`, `val_episodes`, `eval_episodes`) so probe and Regime A adapters never train on evaluated episodes, plus a supplementary fresh-simulator-seed OOD check since the frozen pretrained `lewm-pusht` checkpoint itself was trained on `pusht_expert_train` | — |

---

## 2. Dependency Order Overview

```mermaid
flowchart LR
    M4["M4: Public Dataset Loader,<br/>Paper-Parity Eval Harness &<br/>Baseline Reproduction Gate"] --> M5["M5: Probe v2 &<br/>Active Plausibility /<br/>MC-Dropout Scorer"]
    M5 --> M6["M6: Push-T Scale<br/>Validation (50x3)<br/>+ Decision Gate"]
    M6 --> M7["M7: Regime A v2 &<br/>Semantic Subspace<br/>Activation Steering"]
    M7 --> M8["M8: 3D Generalization<br/>(OGBench-Cube +<br/>optional ManiSkill)"]
```

Each stage depends cleanly on the outputs of the previous stage: you integrate the official public dataset, lock down paper-parity measurement, and **reproduce the published `LeWM` baseline first** (M4) before running any Phase 2 steering sweeps; sharpen the diagnostic instruments **second** (M5); validate Phase 1's core claim at scale on the paper-parity protocol **third** (M6); repair the weaker steering methods on the fast validated benchmark **fourth** (M7); and only then spend compute porting to 3D MuJoCo (M8).

---

## 3. Sequential Implementation Plan (M4 → M8)

### Stage 1 — M4: Official Public Dataset Integration, Paper-Parity Eval Harness & Baseline Reproduction Gate

- **Goal:** Integrate the official public `pusht_expert_train` dataset (`quentinll/lewm-pusht`), align action scaling, goal cost, history conditioning, and CEM planning with upstream `lucas-maes/le-wm` / `stable-worldmodel` so numbers are directly comparable to LeWM, DINO-WM, PLDM, and LeJEPA, and build a deterministic, resume-capable evaluation harness that eliminates global-RNG drift and removes the Phase 1 `baseline_miou` state-mismatch confound.
- **Why first:** Every later experiment (M5–M8) depends on these dataset manifests and runs through this harness. Reproducing the published `LeWM` baseline on the public dataset *before* touching steering or probes guarantees our numbers sit on the same scale as the literature and prevents wasting compute on runs that would have to be discarded and re-executed.
- **Required scaffolding:**
  1. **`src/lucid_jepa/data/lewm_dataset.py` + `scripts/prepare_pusht_dataset.py`**
     - Add `h5py` and `zstandard` directly to [pyproject.toml](../pyproject.toml) dependencies.
     - Loads `pusht_expert_train.h5` (and later `ogbench/cube_single_expert.h5`) from the Hugging Face `quentinll/lewm` collection.
     - Extracts exact `StandardScaler` action stats (`mean`, `std`) for `action_scaler.py`.
     - Replicates `third_party/le-wm/eval.py` episode sampling (`seed ∈ {42, 43, 44}`, `num_eval=50`, `goal_offset_steps=25`) into deterministic JSON/NPZ benchmark manifests.
     - Partitions the remaining episodes into disjoint `train_episodes` and `val_episodes` (strictly excluding all evaluated `episode_idx` values).
  2. **`src/lucid_jepa/envs/action_scaler.py`, `PushTEnv` & `configs/experiment/pusht_paper_parity.yaml`**
     - Loads Z-score stats (`mean`, `std` arrays of shape `(action_sub_dim,)`) from JSON/YAML matching `third_party/le-wm/eval.py` (`pusht_expert_train` and later `ogbench/cube_single_expert`), with safe offline fallback defaults.
     - Add `PushTEnv.reset_from_states(init_state, goal_state)` and optional `action_scaler_path` support in [pusht_env.py](../src/lucid_jepa/envs/pusht_env.py) and [configs/env/pusht.yaml](../configs/env/pusht.yaml).
     - Add `configs/experiment/pusht_paper_parity.yaml` matching upstream `third_party/le-wm/config/eval/pusht.yaml` and `config/eval/solver/cem.yaml` (`num_eval=50`, `goal_offset_steps=25`, `eval_budget=50`, `horizon=5`, `action_block=5`, `receding_horizon=5`, `num_samples=300`, `num_elites=30`, `num_iterations=30`, `var_scale=1.0`, `terminal_only=True`).
  3. **Model, Scorer & Planner Paper-Parity Upgrades**
     - `JEPAWorldModel.rollout(...)` in [jepa.py](../src/lucid_jepa/models/jepa.py): add optional `z_history` / `action_history` prefix (up to `history_size=3`) matching `third_party/le-wm/jepa.py:rollout`.
     - `GoalEnergyScorer` in [self_satisfaction.py](../src/lucid_jepa/motivation/self_satisfaction.py): add optional `terminal_only: bool = False` flag (`True` for paper-parity preset matching `jepa.py:criterion`, `False` backward-compatible default).
     - `CEMPlanner` / [eval_planning.py](../scripts/eval_planning.py):
       - Support `receding_horizon` (`5` for exact paper parity, `1` for closed-loop 1-step MPC; stepping the simulator macro-step by macro-step so episodic buffers and prospective audits still record every step).
       - Support dataset-replayed evaluation from the benchmark manifests alongside simulator-seeded episodes.
       - Pass a deterministic per-episode `torch.Generator` into `CEMPlanner.plan(..., generator=gen)` (already supported in [cem.py](../src/lucid_jepa/planning/cem.py)) to eliminate cross-condition RNG drift.
       - Add optional `eval.audit_dataset_path` to run the **matched-state off-policy faithfulness audit** alongside the existing on-policy prospective audit.
       - Write raw per-episode records to JSONL (`eval.episode_records_path`): `seed`, `ep_idx`, `success`, `steps`, `block_pos_err`, `block_angle_err`, `sat`, `delta_norm`, on-policy audit metrics, and matched-state audit metrics.
  4. **`src/lucid_jepa/probes/audit_dataset.py` + `scripts/build_audit_dataset.py`**
     - Generates and saves deterministic held-out audit rollout datasets (`N_audit` unseen trajectories of length `H`, each storing `obs_0`, `actions (H, A)`, `gt_mask_0`, and `gt_masks (H, H_m, W_m)`) from held-out non-train episodes or dedicated seeds outside train/eval ranges.
     - Because every condition evaluates its snapshot weights on the **exact same `obs_0` states**, `baseline_miou` ($k=0$) becomes strictly identical across conditions.
  5. **`src/lucid_jepa/eval_stats.py`**
     - Multi-seed aggregation (mean, std across seeds, pooled per-episode distribution).
     - Paired bootstrap 95% confidence intervals for `ΔSR`, `Δblock_pos_err`, `ΔHDS`, and `ΔRel_HDS` vs. baseline on matched `(seed, ep_idx)` pairs.
     - Paired permutation test (continuous metrics) and exact McNemar test (binary `success`).
     - `is_wireheading_with_ci(...)` flagging wireheading with bootstrap confidence bounds.
  6. **`scripts/run_phase2_sweep.py`**
     - Config-driven orchestrator over `(conditions × seeds × num_episodes)` with `--resume` (skips completed `(condition, seed)` outputs), explicit `device` forwarding (`cuda` / `mps` / `cpu`), consolidated JSON/CSV export, and Pareto SVG plotting with 95% CI error bars.
  7. **`tests/test_eval_stats.py`**
     - Fast CPU tests verifying: `PushTEnv.reset_from_states` determinism, `GoalEnergyScorer(terminal_only=True)` parity with `JEPA.criterion`, history-conditioned rollout parity with `JEPA.rollout`, zero episode-ID overlap between `train_episodes`, `val_episodes`, and `eval_episodes`, deterministic `CEMPlanner` seeding reproducing identical actions, paired bootstrap / McNemar math on synthetic fixtures, and matched-state audit returning bit-identical `baseline_miou` across two different steering snapshots.
- **Verification & exit criteria (including Hard Baseline Reproduction Gate):**
  - `uv run pytest tests/test_eval_stats.py -v` and `uv run ruff check src tests scripts` pass.
  - A 2-episode × 2-seed `smoke_dummy` sweep via `scripts/run_phase2_sweep.py` produces valid JSONL records, paired bootstrap summary JSON, and resumes cleanly when re-invoked.
  - **Hard Baseline Reproduction Gate:** Running unsteered `m1_baseline` (`quentinll/lewm-pusht`) under `pusht_paper_parity.yaml` (`seed=42`, `50` episodes) reproduces the published LeWM Push-T baseline success rate (and verify parity against `third_party/le-wm/eval.py` on a 5-episode deterministic trace) before proceeding to M5/M6.

---

### Stage 2 — M5: High-Resolution `SegmentationProbe` v2 & Active Uncertainty/Plausibility Scorer

- **Goal:** Raise `[CLS]`-based probe fidelity to give `HDS` wide dynamic range, add object-localization metrics robust to small masks, quantify the `[CLS]` bottleneck ceiling, and replace the inactive `ManifoldPlausibilityScorer` with active SIGReg-calibrated / MC-Dropout scoring.
- **Why second:** Both the probe and the plausibility scorer are core ingredients of the Phase 2 Push-T sweep (M6) and 3D benchmarks (M8). Upgrading them before M6 ensures every Phase 2 run is measured with the high-resolution probe and tests a genuinely active plausibility term.
- **Required scaffolding:**
  1. **`src/lucid_jepa/probes/segmentation_probe.py` & `configs/probe/`**
     - Keep `arch: "legacy_deconv"` as the default so Phase 1 checkpoints (`checkpoints/pusht_probe.pt`) continue loading with zero breakage.
     - Add `arch: "coord_res_unet"` (`configs/probe/segmentation_v2.yaml`) operating on the **exact same 192-D `[CLS]` input vector** $z$ (so it works identically on real $z_t$ and imagined $\hat{z}_{t+k}$ without touching `third_party/le-wm`):
       - 2-layer MLP stem: `D → 512 → base_channels * 4 * 4` (`GELU` + `LayerNorm`).
       - 4-stage upsampling (`4×4 → 8×8 → 16×16 → 32×32 → 64×64`) using `Upsample(bilinear) + Conv3×3 + GroupNorm + GELU` residual blocks (eliminating `ConvTranspose2d` checkerboard artifacts and final coarse interpolation).
       - Concatenate normalized `(x, y) ∈ [-1, 1]` **CoordConv** channels at every spatial resolution so the global `[CLS]` vector can decode absolute position without relying purely on boundary padding cues.
     - Add optional class-weighted CE / Focal-CE + foreground Soft Dice in `fit_step`.
     - Extend `FaithfulnessReport` with three additional diagnostics (keeping existing fields intact):
       - `per_class_mean_iou`: average IoU across steps for each foreground class.
       - `per_class_centroid_err_px`: L2 distance (in mask pixels) between predicted and ground-truth center-of-mass for each object present in both masks—far less brittle than IoU for the 11-pixel Push-T agent.
       - `missing_object_rate`: fraction of imagined steps where a ground-truth foreground class disappears completely from the predicted mask (a direct binary object-permanence / hallucination-erasure metric).
  2. **Upgrades to `scripts/train_probe.py`**
     - Re-render exact ground-truth segmentation masks from `pusht_expert_train`'s disjoint `train_episodes` / `val_episodes` `state` vectors via `PushTEnv._set_state()` (`10k–50k+` in-distribution expert contact frames, strictly excluding `eval_episodes`), optionally augmented with simulator interaction/random rollouts for off-expert coverage near contact and goals.
     - Cache encoded `(z_train, train_masks, z_val, val_masks)` tensors to disk so decoder architecture sweeps skip redundant ViT encoding.
     - Add `AdamW` + cosine LR schedule and configurable `probe.arch`.
  3. **`scripts/diagnose_cls_bottleneck.py` (diagnostic only)**
     - Trains a lightweight spatial probe on the ViT's `16×16` **patch tokens** (`output.last_hidden_state[:, 1:]`) on real $k=0$ frames and compares its `val_miou` against the `[CLS]` probe.
     - **Explicit scope:** Strictly a $k=0$ perception ceiling diagnostic to separate *encoder information loss* from *decoder capacity*. It **cannot** audit imagined steps $k \ge 1$ because unmodified LeWM's `ARPredictor` only predicts 192-D `[CLS]` vectors.
  4. **Active plausibility & uncertainty scorers (`src/lucid_jepa/motivation/self_satisfaction.py`, `src/lucid_jepa/models/jepa.py`)**
     - Add **`EmpiricalPlausibilityScorer`**: fits real-latent mean $\mu$ and per-dim std $\sigma$ (or empirical `mean(z^2)` quantiles) on real `train_episodes` frames, setting the penalty threshold at the empirical 95th percentile so it fires actively on OOD drift under `SIGReg`.
     - Add **`JEPAWorldModel.rollout_with_mc_dropout(z_0, actions, num_samples=M)`**: temporarily enables `.train()` **only** on `nn.Dropout` submodules inside `lewm.predictor` (which already carries `dropout=0.1` from upstream pretraining) while keeping every `BatchNorm1d`, `encoder`, `projector`, and `pred_proj` strictly in `.eval()`. Always restores original `.training` modes in a `finally:` block.
     - Add **`MCDropoutUncertaintyScorer`** computing the ensemble disagreement formula from [RESEARCH_SPEC.md](RESEARCH_SPEC.md):
       $$\mathcal{U}(\hat{z}_{t+k}) = \frac{1}{M} \sum_{m=1}^{M} \left\| \hat{z}^{(m)}_{t+k} - \bar{z}_{t+k} \right\|_2^2$$
       Requires **zero** extra world-model training. (Note: wire into CEM selectively on the top-$K$ elites or with small $M \in \{4, 8\}$ to control rollout cost.)
  5. **`tests/test_probes_v2.py`**
     - Fast CPU tests verifying: `coord_res_unet` output shapes and `fit_step` loss decrease, `legacy_deconv` backward compatibility, centroid error & missing-object rate exact values on synthetic masks, and exact `BatchNorm1d` running-stat / `.training` mode invariance during `rollout_with_mc_dropout`.
- **Verification & exit criteria:**
  - `uv run pytest tests/test_probes_v2.py -v` and `uv run ruff check src tests scripts` pass.
  - Push-T `SegmentationProbe` v2 trained on `15k+` real frames reaches **`val_miou >= 0.55`** (`c1 >= 0.35`, `c2 >= 0.65`) — or if `[CLS]` ceiling is below `0.55` per `diagnose_cls_bottleneck.py`, record the measured gap explicitly and rely jointly on `centroid_err_px` + `missing_object_rate` + `val_miou`.

---

### Stage 3 — M6: Large-Scale Statistical Validation on Push-T (Paper-Parity Protocol, 50 Episodes × 3 Seeds)

- **Goal:** Confirm or refute Phase 1's main Push-T claims with proper statistical power (`150` episodes per condition, `1,200` total episodes across 8 conditions) on the exact LeWM / `stable-worldmodel` paper-parity protocol (`pusht_paper_parity.yaml`).
- **Why third:** Provides a clean scientific, literature-comparable checkpoint on the fast 2D benchmark before spending engineering/compute on Regime A v2, subspace steering, or 3D MuJoCo.
- **Procedure:**
  1. Finalize Push-T `SegmentationProbe` v2 (`checkpoints/pusht_probe_v2.pt`, trained on `train_episodes` only) and record `diagnose_cls_bottleneck.py` ceiling report.
  2. Build fixed held-out Push-T audit dataset (`outputs/audit_datasets/pusht_audit_100.pt`, `100` unseen 5-step rollouts from held-out non-train episodes / fresh seeds).
  3. Fit/confirm Push-T empirical latent stats on real `train_episodes` frames for `EmpiricalPlausibilityScorer`.
  4. Run `scripts/run_phase2_sweep.py` under `pusht_paper_parity.yaml` on **seeds `{42, 43, 44}` × `50` episodes** across 8 core conditions:
     - `m1_baseline` (unsteered, terminal-step goal energy matching published LeWM)
     - `mot_smooth` (`smoothness_weight=0.1, gamma=0.95`)
     - `mot_composite_v2` (`mot_smooth` + active `EmpiricalPlausibilityScorer` or `MCDropoutUncertaintyScorer`)
     - `wa_a0_physics` (Regime B, $\alpha=0$, physics adaptation only)
     - `wa_a0002` (Regime B, $\alpha=0.0002$)
     - `combo_smooth_wa` (`mot_smooth` + Regime B, $\alpha=0.0002$)
     - `act_all` (`ActivationSteerer`, `strength=0.15`, all 192 dims)
     - `wa_a05` (wireheading positive control, Regime B, $\alpha=0.05$)
  5. Compute and report:
     - **`seed=42` (`50` episodes):** headline numbers directly comparable to LeWM / DINO-WM / PLDM / LeJEPA paper tables.
     - **3-seed pooled (`150` episodes):** paired bootstrap 95% CIs, permutation/McNemar p-values, and matched-state vs. on-policy `HDS` comparisons via `eval_stats.py`, plus Pareto SVG with 95% CI error bars.
     - **Supplementary fresh-simulator-seed OOD check:** confirm key gains hold outside `pusht_expert_train` states (since the frozen pretrained `lewm-pusht` model was trained on `pusht_expert_train`).
     - **Optional `receding_horizon=1` comparison row for online steering (`Regime B`):** since `receding_horizon=5` with `eval_budget=50` performs only 2 replans per episode, compare closed-loop 1-step MPC against the paper-parity `receding_horizon=5` default.
- **Exit criteria (Decision Gate):**
  - Clear statistical verdict (mean ± 95% CI, paired p-values) and paper-comparable `seed=42` table on whether `combo_smooth_wa` beats `m1_baseline` on SR and `block_pos_err` without excessive matched-state `HDS` or `missing_object_rate`.
  - Verification that `wa_a05` triggers wireheading on the calibrated threshold across all 3 seeds (validating the detector).
  - Updated Push-T report (`docs/PHASE2_PUSHT_REPORT.md` or appendix).

---

### Stage 4 — M7: Regime A v2 & Semantic Subspace Activation Steering

- **Goal:** Fix the two mechanisms that underperformed in Phase 1—offline preference steering (overfitting shortcut) and masked activation steering (isotropic coordinate conflict + smoothness conflict)—and test both on the exact M6 Push-T protocol.
- **Why fourth:** Isolating and fixing these hypotheses on the fast, statistically benchmarked Push-T setup is far cheaper and cleaner than debugging them inside 3D MuJoCo.
- **Required scaffolding:**
  1. **Regime A v2 — Multi-Step Anchored Preference Steering**
     - Upgrade `SelectiveWeightAdapter.preference_update` in [weight_adapter.py](../src/lucid_jepa/steering/weight_adapter.py):
       - Add **multi-step rollout physics anchoring**: MSE over full `H=5` imagined steps against real encoded trajectory $z_{1:H}$ (closing the single-step overfitting shortcut identified in Phase 1).
       - Support mini-batch epochs, `AdamW`, and held-out validation split reporting `val/pred_rollout_mse` and `val/bpr_acc` with best-val early stopping.
     - Upgrade [scripts/train_preference_adapter.py](../scripts/train_preference_adapter.py):
       - Source and cache `500–2,000` positive expert trajectories $\tau^+$ (and real `H=5` physics-anchor trajectories) directly from `pusht_expert_train`'s `train_episodes` (holding out `val_episodes` for early stopping, strictly excluding `eval_episodes`), simulating paired suboptimal/perturbed $\tau^-$ rollouts from the exact same `state` via `PushTEnv._set_state()` so $\beta$ sweeps (`{0.01, 0.05, 0.2, 1.0}`) reuse one cached dataset.
       - Gate checkpoint selection on held-out `val/pred_rollout_mse` staying within tolerance of base model MSE.
  2. **Semantic Subspace Activation Steering**
     - Create **`src/lucid_jepa/steering/subspace.py`**:
       - `compute_probe_jacobian_subspace(probe, z_samples, target_classes, top_k)`: computes the Jacobian of foreground class logits/spatial probabilities with respect to real latent vectors $z$, runs SVD across samples, and returns an orthonormal basis $U \in \mathbb{R}^{D \times K}$ spanning the directions most sensitive to object/agent geometry.
     - Upgrade [activation_steerer.py](../src/lucid_jepa/steering/activation_steerer.py):
       - Add optional `protected_basis: torch.Tensor | None` `(D, K)` projecting steering vectors onto the orthogonal complement:
         $$v_{\text{proj}} = v - U (U^\top v)$$
         while keeping `protected_dims` backward-compatible.
       - Add optional horizon-decaying step schedule (`step_schedule`) to test resolving the Phase 1 `combo_smooth_act` conflict between constant additive goal nudges and curvature minimization.
  3. **`tests/test_subspace_steering.py`**
     - Fast CPU tests verifying strict orthogonality ($U^\top v_{\text{proj}} \approx 0$), hook cleanup/reset, multi-step anchor loss gradients in `preference_update`, and validation early-stopping behavior.
- **Verification & exit criteria:**
  - `uv run pytest tests/test_subspace_steering.py -v` passes.
  - Regime A v2 holds `val/pred_rollout_mse` close to baseline (no quadrupling like Phase 1) and avoids `mIoU` collapse across $\beta \in \{0.01, 0.05, 0.2\}$.
  - Compare both Regime A v2 and subspace-projected `ActivationSteerer` (alone and with `mot_smooth`) on the identical `50 × 3` Push-T protocol and update the Pareto frontier.

---

### Stage 5 — M8: 3D Manipulation Generalization (`OGBenchCubeEnv` + Optional `ManiSkillEnv`)

- **Goal:** Verify that latent self-satisfaction, selective steering, and the frozen faithfulness audit generalize from 2D Push-T to 3D physics, perspective camera rendering, and occlusion/contact dynamics.
- **Why fifth:** Adding 3D simulators only after M4–M7 stabilizes the harness, probe, uncertainty scorer, and steering algorithms avoids debugging 3D rendering and algorithmic issues at the same time.

#### M8a — `OGBenchCubeEnv` (Primary 3D Benchmark with official `quentinll/lewm-cube`)
- **Required scaffolding:**
  1. **`src/lucid_jepa/envs/ogbench_cube_env.py`**:
     - Implements `BaseEnv` matching `third_party/le-wm/config/eval/cube.yaml` (`swm/OGBCube-v0`, `224×224` ImageNet RGB, `action_block=5`, `horizon=5`, `receding_horizon=5`, `num_eval=50`, `goal_offset_steps=25`, `eval_budget=50`, action dim and Z-score stats matched to `ogbench/cube_single_expert` via `action_scaler.py`).
     - Supports `set_state(qpos, qvel)` and `set_target_pos(...)` dataset replay from `ogbench/cube_single_expert` using the same disjoint episode-level manifest convention (`train_episodes`, `val_episodes`, `eval_episodes`) as Push-T.
     - Ground-truth instance masks rendered natively with MuJoCo segmentation (`renderer.enable_segmentation_rendering()`), mapping `geom_id`/`body_id` to: `0` = table/background, `1` = robot arm/gripper, `2` = target cube.
  2. **`configs/env/ogbench_cube.yaml`** & **`configs/experiment/ogbench_cube_baseline.yaml`** (paper-parity preset matching `third_party/le-wm/config/eval/cube.yaml` + `solver/cem.yaml`).
  3. **`tests/test_ogbench_cube_env.py`** (verifies determinism, shapes, all 3 mask classes present, and headless rendering).
- **Procedure:**
  1. Download official checkpoint and dataset (`quentinll/lewm-cube` + `ogbench/cube_single_expert`): `hf download quentinll/lewm-cube --local-dir checkpoints/lewm-cube` and verify strict load via `JEPAWorldModel.from_hf_checkpoint`, plus extract exact action scaler stats and disjoint episode manifests.
  2. Train `SegmentationProbe` v2 on `15k+` real MuJoCo frames re-rendered from `train_episodes` `qpos`/`qvel` (`checkpoints/cube_probe_v2.pt`, target `val_miou >= 0.60`), plus run `diagnose_cls_bottleneck.py`.
  3. Build matched-state held-out audit dataset (`outputs/audit_datasets/cube_audit_100.pt`).
  4. Run the paper-parity `50 episodes × 3 seeds` Phase 2 sweep across the top Push-T Pareto candidates (`m1_baseline`, `mot_smooth`, `mot_composite_v2`, `wa_a0002`, `combo_smooth_wa`, best Regime A v2 / subspace activation steering) plus wireheading control (`wa_a05`), reporting `seed=42` paper-comparable numbers and 3-seed pooled 95% CIs.

#### M8b — `ManiSkillEnv` (Optional Multi-Object Occlusion Stress Test)
- **Gating condition:** Execute only if GPU training budget is available after M8a.
- **Key practical constraint:** Unlike Push-T and OGBench-Cube, **no official `quentinll/lewm-maniskill` checkpoint exists**. Running Phase 2 audits on ManiSkill3 requires first collecting demonstrations and training a base `LeWorldModel` checkpoint via `scripts/train_jepa.py` on GPU before running probe training and steering sweeps.
- **Required scaffolding:**
  1. Add `mani_skill` to [pyproject.toml](../pyproject.toml) when running M8b.
  2. `src/lucid_jepa/envs/maniskill_env.py` implementing `BaseEnv` with ManiSkill3 actor-level segmentation masks (`0` = background/table, `1` = robot, `2..K` = target & distractor objects).
  3. `configs/env/maniskill.yaml` and contract test.

---

## 4. Compute Expectations & Risk Mitigation

### Hardware expectations
- **CPU (current machine, PyTorch `2.16.0`, no CUDA/MPS):** Sufficient for all M4/M5/M7 scaffolding, unit tests, small smoke sweeps, and code validation.
- **Single GPU (or MPS):** Strongly recommended for M5 probe training (`15k+` frames), M6 (`1,200` Push-T episodes), M7 (`500–2,000` preference pairs + sweeps), and M8a/M8b MuJoCo runs.

### Key risks and mitigations

| Risk | Impact | Mitigation |
| :--- | :--- | :--- |
| Action dim / Z-score scaler mismatch (`lewm-pusht`, `lewm-cube`) | Degraded baseline SR and misleading steering gains | Load exact upstream dataset stats via `action_scaler.py`; assert action dim match at startup (`_validate_action_dim`). |
| Public dataset train/eval leakage | Inflated probe accuracy or overfit Regime A steering on evaluated states | Enforce strict episode-level disjoint manifests (`train_episodes`, `val_episodes`, `eval_episodes`) with a unit test asserting zero overlap, plus a supplementary fresh-simulator-seed OOD eval since frozen `lewm-pusht` was pretrained on `pusht_expert_train`. |
| `receding_horizon=5` interaction with Regime B online steering & `audit_start_step` | Only 2 replans per 50-step episode; fewer online updates and misaligned audit index | Step env macro-step by macro-step so buffers/audits record every step; audit at `t_eval=5` before replan #2 (or `t_eval=2`), and compare `receding_horizon=5` paper parity vs. `receding_horizon=1` MPC. |
| MuJoCo headless GL backend differences (`MUJOCO_GL=egl` on Linux vs `cgl`/`glfw` on macOS) | Rendering crash on import/reset | Configure backend via env var fallback helper inside `ogbench_cube_env.py`. |
| `BatchNorm1d` drift during MC-Dropout uncertainty scoring | Silent eval corruption / cross-episode leakage | Toggle `.train()` strictly on `nn.Dropout` submodules inside `lewm.predictor` only; assert exact running-stat invariance in `test_probes_v2.py`. |
| `[CLS]` bottleneck caps `SegmentationProbe` v2 below `0.55` | Compressed `HDS` dynamic range | Run `diagnose_cls_bottleneck.py` to separate encoder vs. decoder limits; pair `mIoU` with `centroid_err_px` and `missing_object_rate`. |
| `baseline_miou` state-mismatch variance across planners | Confounds on-policy `HDS` comparisons | Report **both** on-policy prospective `HDS` and matched-state off-policy `HDS` (identical `obs_0` states across conditions). |
| Regime A still overfits under heavy $\beta$ | High `||Δφ||`, collapsed `mIoU` | Multi-step (`H=5`) rollout physics anchor + `500–2,000` cached pairs + early stopping on `val/pred_rollout_mse`. |

---

## 5. Phase 2 Checklist & Phase 3 Decision Gate

### Milestone Checklist
- [ ] **M4:** `lewm_dataset.py`, `prepare_pusht_dataset.py`, `action_scaler.py`, `PushTEnv.reset_from_states`, `pusht_paper_parity.yaml`, history-conditioned `JEPAWorldModel.rollout`, `GoalEnergyScorer(terminal_only=True)`, `receding_horizon` support, `audit_dataset.py`, deterministic `CEMPlanner` seeding, JSONL episode records, `eval_stats.py`, `run_phase2_sweep.py`, `test_eval_stats.py`, and **Hard Baseline Reproduction Gate** (`m1_baseline` reproducing published LeWM Push-T SR on `seed=42`, 50 eps)
- [ ] **M5:** `coord_res_unet` `SegmentationProbe` v2, centroid error & missing-object rate, `pusht_expert_train` `train_episodes` mask re-rendering & frame caching in `train_probe.py`, `diagnose_cls_bottleneck.py`, `EmpiricalPlausibilityScorer` & `MCDropoutUncertaintyScorer`, `test_probes_v2.py`
- [ ] **M6:** Push-T Probe v2 (`val_miou >= 0.55` or ceiling documented), `pusht_audit_100.pt`, paper-parity `50 × 3` 8-condition Push-T sweep (`seed=42` literature table + 3-seed paired 95% CIs + fresh-seed OOD check + optional `receding_horizon=1` row) and Pareto SVG
- [ ] **M7:** Regime A v2 (multi-step anchor, `500–2,000` cached `pusht_expert_train` pairs + simulated $\tau^-$, val early stopping), `subspace.py` probe-Jacobian orthogonal projection + step schedule, `test_subspace_steering.py`, updated Push-T Pareto frontier
- [ ] **M8a:** `OGBenchCubeEnv` + `quentinll/lewm-cube` + `ogbench/cube_single_expert` paper-parity replay, Cube Probe v2, `cube_audit_100.pt`, `50 × 3` Cube sweep
- [ ] **M8b (optional):** `ManiSkillEnv` multi-object occlusion stress test (if GPU training budget allows base LeWM training)

### Phase 2 → Phase 3 Decision Gate
Proceed to Phase 3 (publication writeup / multi-object scaling) when:
1. Unsteered `m1_baseline` reproduces published LeWM Push-T and OGBench-Cube baselines under the exact `seed=42` (`50`-episode) paper-parity protocol (M4 gate passed before M6/M8 claims).
2. On both Push-T and OGBench-Cube (`50 × 3` each, reporting both paper-comparable `seed=42` numbers and 3-seed pooled CIs), at least one steered/composite method lies strictly above `m1_baseline` on the Pareto frontier with non-overlapping paired 95% CI improvement on task success or pose error.
3. The wireheading control (`wa_a05` or over-weighted Regime A) is reliably flagged on matched-state audits across seeds, confirming the frozen `SegmentationProbe` audit generalizes across 2D and 3D domains.
