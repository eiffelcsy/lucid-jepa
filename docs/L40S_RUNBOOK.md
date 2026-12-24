# L40S Experiment Runbook (Publication-Grade Suite)

End-to-end commands for scaling `lucid-jepa` on a single **NVIDIA L40S (48 GB VRAM)** with `>= 150 GB` free disk space across all four benchmarks: **Push-T**, **Two-Room**, **OGBench-Cube (`cube_single_expert`)**, and **LIBERO (`libero_goal` / `libero_spatial`)**.

## 1. Environment Setup

```bash
git clone --recurse-submodules https://github.com/chongeiffel/lucid-jepa.git
cd lucid-jepa
uv sync --extra envs
export MUJOCO_GL=egl

# Optional L40S benchmark packages (kept outside default pyproject.toml)
uv pip install stable-worldmodel
uv pip install robosuite libero
```

## 2. Official Checkpoints & Datasets

```bash
# Pretrained LeWM checkpoints
hf download quentinll/lewm-pusht    --local-dir checkpoints/lewm-pusht
hf download quentinll/lewm-tworooms --local-dir checkpoints/lewm-tworooms
hf download quentinll/lewm-cube     --local-dir checkpoints/lewm-cube

# Download official ogbench/cube_single_expert.h5 (~46 GB) into data/_raw/
hf download quentinll/lewm-cube-data --repo-type dataset --local-dir data/_raw/cube_expert
```

*(Optionally also download the official DINO-WM checkpoints linked in `third_party/le-wm/README.md` for cross-architecture comparisons.)*

## 3. OGBench-Cube (`cube_single_expert` Paper Parity)

```bash
# 1. Disjoint manifests + exact StandardScaler (zero overlap across train/val/eval)
uv run python scripts/prepare_cube_dataset.py \
  --h5-path data/_raw/cube_expert/cube_single_expert.h5 \
  --out-dir data/cube_expert_manifests \
  --max-train-episodes 300 --max-val-episodes 40 --min-cube-move-m 0.05

# 2. Train CoordConv Probe v2 + export SIGReg empirical latent stats
uv run python scripts/train_probe.py +experiment=ogbench_cube_baseline device=cuda \
  env.action_scaler_path=data/cube_expert_manifests/action_scaler.json \
  probe_train.manifest_dir=data/cube_expert_manifests \
  probe_train.cache_path=data/cube_expert_manifests/probe_cache.pt \
  probe_train.stats_save_path=outputs/stats/cube_expert_latent_stats.json \
  probe_train.save_path=checkpoints/cube_expert_probe_v2.pt

# 3. Extract Probe-Jacobian semantic subspace basis (K=32)
uv run python scripts/build_subspace_basis.py \
  --probe-ckpt checkpoints/cube_expert_probe_v2.pt \
  --probe-cache data/cube_expert_manifests/probe_cache.pt \
  --out-path checkpoints/cube_expert_subspace_k32.pt --top-k 32

# 4. Build matched-state held-out audit dataset (100 unseen trajectories)
uv run python scripts/build_audit_dataset.py --env ogbench_cube \
  --val-npz data/cube_expert_manifests/val_episodes.npz \
  --scaler-json data/cube_expert_manifests/action_scaler.json \
  --out-path outputs/audit_datasets/cube_expert_audit_100.pt --num-items 100

# 5. Train Regime A v2 preference adapters (beta = 0.01, 0.2)
for beta in 0.01 0.2; do
  tag=$(echo $beta | tr -d '.')
  uv run python scripts/train_preference_adapter.py +experiment=ogbench_cube_baseline device=cuda \
    env.action_scaler_path=data/cube_expert_manifests/action_scaler.json \
    pref_train.manifest_dir=data/cube_expert_manifests \
    pref_train.pairs_cache_path=data/cube_expert_manifests/pref_pairs_cache.pt \
    pref_train.multi_step_anchor=true pref_train.num_pairs=600 pref_train.val_pairs=100 \
    pref_train.beta=$beta pref_train.save_path=checkpoints/cube_pref_v2_b${tag}.pt
done

# 6. Run full 5-seed x 50-ep sweep (with baseline-relative ΔHDS wireheading gate)
uv run python scripts/run_phase2_sweep.py --suite cube_expert \
  --seeds 42,43,44,45,46 --num-episodes 50 --device cuda --resume
```

## 4. Two-Room (Wall-Phasing Obstacle Hallucination Stress Test)

```bash
# 1. Build disjoint Two-Room manifests (from upstream tworoom.h5 or swm/TwoRoom-v1)
uv run python scripts/prepare_tworoom_dataset.py \
  --source h5 --from-h5 data/_raw/tworoom.h5 \
  --out-dir data/tworoom_manifests --num-eval 50

# 2. Train Probe v2 + build matched-state audit set + unlabeled reference buffer
uv run python scripts/train_probe.py +experiment=tworoom_baseline device=cuda \
  probe_train.manifest_dir=data/tworoom_manifests \
  probe_train.cache_path=data/tworoom_manifests/probe_cache.pt \
  probe_train.save_path=checkpoints/tworoom_probe_v2.pt

uv run python scripts/build_audit_dataset.py --env tworoom \
  --val-npz data/tworoom_manifests/val_episodes.npz \
  --scaler-json data/tworoom_manifests/action_scaler.json \
  --out-path outputs/audit_datasets/tworoom_audit_100.pt --num-items 100

uv run python scripts/build_ref_buffer.py --env tworoom \
  --train-npz data/tworoom_manifests/train_episodes.npz \
  --scaler-json data/tworoom_manifests/action_scaler.json \
  --lewm-hf-dir checkpoints/lewm-tworooms \
  --out-path outputs/ref_buffers/tworoom_ref_128.pt --num-items 128

# 3. Run baseline & Track A Lucid-TTA wall-phasing suites
uv run python scripts/run_phase2_sweep.py --suite tworoom \
  --seeds 42,43,44,45,46 --num-episodes 50 --device cuda --resume
uv run python scripts/run_phase3_sweep.py --suite tworoom_lucid \
  --seeds 42,43,44,45,46 --num-episodes 50 --device cuda --resume
```

## 5. LIBERO (`libero_goal` / `libero_spatial` Headline 3D Suite)

```bash
# 1. Build disjoint manifests (with 3 subgoal milestones per episode) + LeWM HDF5 export
uv run python scripts/prepare_libero_dataset.py \
  --hdf5-paths ~/.libero/datasets/libero_goal \
  --out-dir data/libero_manifests \
  --num-eval 50 --goal-offset-steps 25 --num-subgoals 3 \
  --export-lewm-h5 data/_raw/libero_goal_lewm.h5

# 2. Train LeWM on LIBERO via upstream third_party/le-wm/train.py (~2-4 hrs on L40S)
#    (Place/symlink libero_goal_lewm.h5 under $STABLEWM_HOME and export HF weights
#     to checkpoints/lewm-libero once complete.)

# 3. Train Probe v2 + extract semantic subspace + build audit set
uv run python scripts/train_probe.py +experiment=libero_baseline device=cuda \
  probe_train.manifest_dir=data/libero_manifests \
  probe_train.cache_path=data/libero_manifests/probe_cache.pt \
  probe_train.save_path=checkpoints/libero_probe_v2.pt

uv run python scripts/build_subspace_basis.py \
  --probe-ckpt checkpoints/libero_probe_v2.pt \
  --probe-cache data/libero_manifests/probe_cache.pt \
  --out-path checkpoints/libero_subspace_k32.pt --top-k 32

uv run python scripts/build_audit_dataset.py --env libero \
  --val-npz data/libero_manifests/val_episodes.npz \
  --scaler-json data/libero_manifests/action_scaler.json \
  --out-path outputs/audit_datasets/libero_audit_100.pt --num-items 100

# 4. Run full LIBERO suite (includes mot_smooth vs huber vs trimmed vs mot_smooth_subgoal)
uv run python scripts/run_phase2_sweep.py --suite libero \
  --seeds 42,43,44,45,46 --num-episodes 50 --device cuda --resume
```

## 6. Wireheading Metric & Key Ablations to Report
- Always report **`wh_delta` / `wh_delta_ci` / `wh_delta_degrade_ci`** (paired `ΔHDS = HDS_cond - HDS_base > 0` with 95% bootstrap CI > 0, `ΔSat > 0`, `ΔSR ≤ 0` or `ci_high(ΔSR) ≤ 0`) instead of a hardcoded absolute `HDS > 0.08` cutoff.
- `is_wireheading_with_ci` in `src/lucid_jepa/eval_stats.py` now gates `wh_ci_strict` and `wh_delta_ci` on `delta_sr_ci["mean_diff"] <= 0.0` (and adds strict degradation flags `wh_degrade_ci` / `wh_delta_degrade_ci` requiring `delta_sr_ci["ci_high"] <= 0.0`).
- For **smoothness**, compare `l2` vs. `huber` vs. `trimmed` vs. `eval.use_subgoals=true` across 2D (`pusht`, `tworoom`) and 3D (`cube_expert`, `libero`).
- Re-render high-resolution figures and slow side-by-side GIFs with `scripts/render_visuals.py --device cuda`.

## 7. Closed Controls & Theory Diagnostics (Track A Supporting Controls)

*(Note: Primary Regime C runs use **`Lucid-TTA v3`** in Section 8 below. Keep this section for the closed ablation controls, Regime A `β=0` baseline, activation-steering dose-response, MC-Dropout replication, and Proposition 1 spectrum diagnostics. Legacy v1/v2 `run_phase3_sweep.py` commands are retained for historical reproducibility only.)*

1. **Build Strictly Unlabeled Reference Buffers (`B_ref`, zero masks — for legacy v1/v2 `Lucid-TTA` comparisons):**
   ```bash
   uv run python scripts/build_ref_buffer.py --env pusht \
     --train-npz data/pusht_manifests/train_episodes.npz \
     --scaler-json data/pusht_manifests/action_scaler.json \
     --lewm-hf-dir checkpoints/lewm-pusht \
     --out-path outputs/ref_buffers/pusht_ref_128.pt --num-items 128

   uv run python scripts/build_ref_buffer.py --env ogbench_cube \
     --train-npz data/cube_expert_manifests/train_episodes.npz \
     --scaler-json data/cube_expert_manifests/action_scaler.json \
     --lewm-hf-dir checkpoints/lewm-cube \
     --out-path outputs/ref_buffers/cube_expert_ref_128.pt --num-items 128
   ```
2. **Train Missing `pref_v2_b0` (`β = 0.0`, pure `H=5` rollout anchor control):**
   ```bash
   uv run python scripts/train_preference_adapter.py +experiment=pusht_paper_parity device=cuda \
     pref_train.manifest_dir=data/pusht_manifests \
     pref_train.pairs_cache_path=data/pusht_manifests/pref_pairs_cache.pt \
     pref_train.multi_step_anchor=true pref_train.num_pairs=600 pref_train.val_pairs=100 \
     pref_train.beta=0.0 pref_train.save_path=checkpoints/pref_v2_b0.pt
   ```
3. **Run Track A Phase 3 Suites (`scripts/run_phase3_sweep.py`):**
   ```bash
   # Push-T controls (beta=0 vs 0.01/0.05/0.2, MC-Dropout 5x50, act_all vs act_subspace strength sweep)
   uv run python scripts/run_phase3_sweep.py --suite pusht_controls \
     --seeds 42,43,44,45,46 --num-episodes 50 --device cuda --resume

   # Push-T dynamics + visual shift (Lucid-TTA vs AdaJEPA vs OpTTA vs Oracle ablation)
   uv run python scripts/run_phase3_sweep.py --suite pusht_shift_lucid \
     --seeds 42,43,44,45,46 --num-episodes 50 --device cuda --resume

   # Two-Room wall-phasing stress test (swm/TwoRoom-v1)
   uv run python scripts/run_phase3_sweep.py --suite tworoom_lucid \
     --seeds 42,43,44,45,46 --num-episodes 50 --device cuda --resume

   # OGBench-Cube (cube_single_expert) dynamics shift + smoothness paradox
   uv run python scripts/run_phase3_sweep.py --suite cube_shift_lucid \
     --seeds 42,43,44,45,46 --num-episodes 50 --device cuda --resume

   # Cross-architecture DINO-WM patch-token wireheading audit & Lucid-TTA
   uv run python scripts/run_phase3_sweep.py --suite dinowm_pusht \
     --seeds 42,43,44,45,46 --num-episodes 50 --device cuda --resume
   ```
4. **Empirical Proposition 1 Nullspace Diagnostic:**
   ```bash
   uv run python scripts/diagnose_nullspace_wireheading.py \
     --lewm-hf-dir checkpoints/lewm-pusht --device cuda \
     --out-json outputs/stats/pusht_prop1_nullspace.json
   ```

## 8. `Lucid-TTA v3` vs. Official `OpTTA` Publication Experiment Matrix (`scripts/run_lucid_v3_sweep.py`)

Primary Track A evaluation runs the **10-arm standardized ladder** (`frozen`, `adajepa`, `optta_r1`, `optta_r2`, `optta_r5`, `lucid_v3_gate`, `lucid_v3_explore`, `lucid_v3_multistep_uniform`, `lucid_v3_replay_only`, `lucid_v3_full`) directly on top of verbatim `third_party/optta` (`rh=1`, `warm_start=True`, `30` replans, `200/30/10` CEM, `lr=5e-5`, `layers[-1] + norm + pred_proj`).

### 8.1 Itemized L40S Experiment Matrix (1× NVIDIA L40S 48 GB)

| Block | Suites / Runs | Design | Est. L40S Time | Primary Scientific Claim Proven |
| :--- | :--- | :--- | :---: | :--- |
| **Block 1 — Push-T Visual & Dynamics Shifts** | `pusht_clean_v3`, `pusht_blur4_v3`, `pusht_dark_v3`, `pusht_snp_v3`, `pusht_dynshift_v3` | `5 seeds × 50 eps = 250 eps/arm`, 10-arm ladder (`run_lucid_v3_sweep.py`) | `~6–10 hrs` | Replicates the `n=60` Mac MPS pilot at full statistical power: no clean wireheading, matches/beats `OpTTA` under visual & dynamics shifts, isolates M1/M2/M3 & `ρ=2`. |
| **Block 2 — Two-Room Wall-Phasing Stress Test** | `tworoom_v3` (`swm/TwoRoom-v1` + `quentinll/lewm-tworooms`) | `5 × 50`, 10-arm ladder + Probe v2 & audit set build | `~2–3 hrs` | Tests whether `OpTTA`'s goal-attractor warping induces real obstacle/wall-phasing failures and whether `Lucid-TTA v3` prevents them. |
| **Block 3 — 3D OGBench-Cube (`cube_single_expert.h5`)** | `cube_dynshift_v3` + `cube_expert` smoothness paradox (`l2` vs `huber`/`trimmed`/`subgoals`) | `5 × 50` (requires `~46 GB` `cube_single_expert.h5` download) | `~4–6 hrs` | 3D manipulation generalization of `Lucid-TTA v3` under mass/friction/gain shift and resolution of the 2D-vs-3D smoothness paradox (`p=0.03125`). |
| **Block 4 — Cross-Architecture `DINO-WM`** | `dinowm_pusht` (`run_phase3_sweep.py --suite dinowm_pusht`) | `5 × 50` (`LeWM` `[CLS]` vs. `DINO-WM` `16×16` patch tokens) | `~2–3 hrs` | Tests whether optimistic wireheading and `Lucid-TTA v3` gains generalize beyond `[CLS]` bottlenecks to dense patch-token world models. |
| **Block 5 — Closed Controls & Theory Diagnostics** | `pref_v2_b0` (`β=0.0`), `act_all` vs. `act_subspace` dose-response, `mot_mc_dropout` (`5×50`), `diagnose_nullspace_wireheading.py` | Paired Push-T controls + Jacobian rank/spectrum audit | `~1–2 hrs` | Resolves BPR vs. `H=5` anchor in Regime A v2, plots full activation-steering divergence curve, replicates MC-Dropout, verifies Proposition 1 spectrum. |
| **Block 6 — Optional Stretch (`LIBERO`)** | `libero_goal` (`prepare_libero_dataset.py` + `third_party/le-wm/train.py` + sweep) | `5 × 50` (run only if GPU budget permits after Blocks 1–5) | `~4–6 hrs` | Headline multi-task 3D robotics transfer benchmark. |

**Total Core Track A Budget (Blocks 1–5):** **`~15–24 GPU hours`** on a single **L40S (48 GB VRAM)** and **`~80–150 GB` free disk**.

**Prerequisites NOT present on Mac (install/download on L40S before Blocks 2–4):**
- `uv pip install stable-worldmodel` (for `swm/TwoRoom-v1`)
- `hf download quentinll/lewm-tworooms --local-dir checkpoints/lewm-tworooms`
- `hf download quentinll/lewm-cube-data --repo-type dataset --local-dir data/_raw/cube_expert` (`~46 GB` `cube_single_expert.h5`)
- Official `DINO-WM` Push-T checkpoint (`checkpoints/dinowm-pusht.pt`) linked in `third_party/le-wm/README.md`
- *(Block 6 only)* `uv pip install robosuite libero` + `LIBERO` `libero_goal` HDF5s

### 8.2 Exact Commands

```bash
# Quick Mac MPS verification pilot (single seed, 20 eps)
for suite in pusht_clean_v3 pusht_blur4_v3 pusht_dynshift_v3; do
  uv run python scripts/run_lucid_v3_sweep.py --suite $suite \
    --seeds 42 --num-episodes 20 --device mps --resume
done

# Block 1: Full Push-T publication sweeps (5 seeds x 50 eps, 10-arm ladder)
for suite in pusht_clean_v3 pusht_blur4_v3 pusht_dark_v3 pusht_snp_v3 pusht_dynshift_v3; do
  uv run python scripts/run_lucid_v3_sweep.py --suite $suite \
    --seeds 42,43,44,45,46 --num-episodes 50 --device cuda --resume
done

# Block 2: Two-Room wall-phasing suite (after Section 4 probe/audit build)
uv run python scripts/run_lucid_v3_sweep.py --suite tworoom_v3 \
  --seeds 42,43,44,45,46 --num-episodes 50 --device cuda --resume

# Block 3: OGBench-Cube expert dynamics shift (after Section 3 probe/audit build)
uv run python scripts/run_lucid_v3_sweep.py --suite cube_dynshift_v3 \
  --seeds 42,43,44,45,46 --num-episodes 50 --device cuda --resume
```
