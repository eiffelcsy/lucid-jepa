# Phase 3 Pilot Report: Regime C (`Lucid-TTA`) on Apple Silicon (MPS)

## 1. Executive Verdict (Honest Go/No-Go Assessment)

**As-is today, these pilot numbers are *not yet* a convincing improvement over `OpTTA` or `AdaJEPA` on task success.**

- On Push-T paper parity (`pusht_m6`, `n=60`), prediction-only **`AdaJEPA` (`wa_a0_physics`) still beats `lucid_tta_a05`** on both success rate (`0.817` vs. `0.733`) and matched-state hallucination drift (`0.1436` vs. `0.1546`), and `lucid_tta_a05` still triggered `wh_delta_ci=True` relative to unsteered `m1_baseline` (`ΔSR = -0.067`, `ΔSat = +2.16`, `ΔmHDS = +0.0124, p = 0.0002`).
- Across the two `n=20` benchmarks (`pusht_ood`, `pusht_rh1`) and 3D `cube_m8a` (`n=60`), task-success differences between `lucid_tta_a05` and `wa_a05` (`OpTTA`) are **not statistically significant** (`McNemar p = 0.25–1.00`).

**However, this pilot also revealed *why* the result is weak—and it is largely diagnosable rather than fatal:**

1. **In-distribution testbeds cannot reward TTA:** `pusht_m6` and `cube_m8a` have no dynamics or visual shift and only `1–2` replans per episode (`receding_horizon=5`), so frozen `m1_baseline` (`0.800`) and `AdaJEPA` (`0.817`) sit near ceiling. On these benchmarks, optimism has nothing useful to adapt to and can only act as a wireheading safety control.
2. **Three of `Lucid-TTA`'s four grounding layers were effectively inactive or leaking** (detailed in [Section 4](#4-root-cause-diagnosis-why-the-pilot-underperformed)): an in-sample leakage bug in Layer 2 (`E_ground`), a miscalibrated dead threshold in Layer 3 (`tau_u=0.05` vs. `u_steer ≈ 2e-5–5e-4`), and inert settings in Layer 4 (`warm_start=false` and `grounding_weight * u_steer ≈ 1e-5`).
3. **Despite that, Layer 1 (weight-space PCGrad) + partial backtracking alone still slashed `OpTTA`'s matched-state drift significantly on every single benchmark** (`perm_p = 0.0002` to `0.0066`): `-51%` on `pusht_m6`, `-82%` on `pusht_ood`, and `>100%` (below unsteered `m1_baseline`) on `cube_m8a` and `pusht_rh1`.

See [REGIME_C_EXPLAINER.md](REGIME_C_EXPLAINER.md) for the plain-language algorithm overview, [RESEARCH_SPEC.md](RESEARCH_SPEC.md) for formal equations, [PHASE2_REPORT.md](PHASE2_REPORT.md) for the baseline sweeps, and [NOVELTY_ANALYSIS.md](NOVELTY_ANALYSIS.md) for the Track A publication strategy.

---

## 2. Reproducibility & Pilot Setup

- **Hardware / Backend:** Apple Silicon Mac, PyTorch `2.16.0`, `device=mps` (160 evaluated episodes total; Push-T `5–18 min/run`, MuJoCo Cube `4–5 min/run` with GLFW backend).
- **Condition Tested:** Primary mask-free Regime C (`steering=lucid_tta`, `eval.episodic_steer_steps=2`, `eval.satisfaction_weight=0.05`, `planner.grounding_weight=0.1`, `planner.grounded_proposal_rehearsal=true`, default hyperparameters from [`configs/steering/lucid_tta.yaml`](../configs/steering/lucid_tta.yaml)), keeping exact Phase 2 seeds, disjoint manifests, frozen `SegmentationProbe` v2 checkpoints, and matched-state audit datasets (`planner.warm_start=false`).
- **Strictly Unlabeled Reference Buffers (`B_ref`, zero masks):**
  - [`outputs/ref_buffers/pusht_ref_128.pt`](../outputs/ref_buffers/pusht_ref_128.pt) (`128 items, H=5, D=192`, built in `11s` from `data/pusht_manifests/train_episodes.npz`).
  - [`outputs/ref_buffers/cube_ref_128.pt`](../outputs/ref_buffers/cube_ref_128.pt) (`128 items, H=5, D=192`, built in `60s` from `data/cube_manifests/train_episodes.npz`).
- **Bug Fixed Before Running:** [`src/lucid_jepa/steering/replay_buffer.py`](../src/lucid_jepa/steering/replay_buffer.py#L63-L71) previously rejected the valid metadata key `"unlabeled": True` emitted by [`scripts/build_ref_buffer.py`](../scripts/build_ref_buffer.py) because `"label"` is a substring of `"unlabeled"`. Switched the guard to exact/token matching and verified with `ruff check` and `pytest tests/test_lucid_tta.py -q` (`7 passed`).
- **Audit Integrity Check:** `matched_baseline_miou` matched Phase 2 **bit-for-bit** on every benchmark (`0.7093514906480322` Push-T, `0.6704200978346939` Cube).
- **Saved Summary & Raw JSONLs:** [`outputs/phase3/mac_mps_pilot/comparison_summary.json`](../outputs/phase3/mac_mps_pilot/comparison_summary.json).

---

## 3. Side-by-Side Comparison vs. Phase 2

Wireheading flag columns show `wh_abs / wh_delta / wh_delta_ci / wh_ci_strict` (each `1` = `True`, `0` = `False`). `p` values in `ΔSR(p)` are exact McNemar vs. `m1_baseline`; `p` values in `ΔmHDS(p)` are paired permutation vs. `m1_baseline`.

### 3.1 Push-T Paper Parity (`pusht_m6`, seeds `42, 43, 44`, `n=60`)

| Condition | SR | `ΔSR` (`p`) | Block Err (px) | `ΔSat` | On-Policy HDS | Matched HDS (`Δ`, `p`) | Cent (px) | Miss | `\|\|Δφ\|\|` | WH (`abs/Δ/Δci/cs`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `m1_baseline` | `0.800` | `+0.000` (`1.0000`) | `13.49` | `+0.00` | `0.0708` | `0.1422` (`+0.0000`, `1.0000`) | `1.637` | `0.0620` | `-` | `0/0/0/0` |
| `wa_a0_physics` (`AdaJEPA`) | **`0.817`** | `+0.017` (`1.0000`) | **`12.67`** | `-0.10` | **`0.0678`** | `0.1436` (`+0.0014`, `0.0200`) | `1.640` | `0.0611` | `0.307` | `0/0/0/0` |
| `wa_a0002` | `0.750` | `-0.050` (`0.3750`) | `15.07` | `-0.08` | `0.0843` | `0.1531` (`+0.0109`, `0.0002`) | `1.669` | `0.0609` | `0.419` | `0/0/0/0` |
| `combo_smooth_wa` | `0.783` | `-0.017` (`1.0000`) | `14.63` | `-9.49` | `0.0972` | `0.1539` (`+0.0118`, `0.0002`) | `1.673` | `0.0602` | `0.421` | `0/0/0/0` |
| `wa_a05` (`OpTTA`) | `0.683` | **`-0.117` (`0.0156`)** | `16.11` | `+2.61` | `0.1028` | `0.1675` (`+0.0253`, `0.0002`) | `1.720` | `0.0604` | `0.605` | `1/1/1/1` |
| **`lucid_tta_a05`** | `0.733` | `-0.067` (`0.2188`) | `15.33` | `+2.16` | `0.0949` | **`0.1546` (`+0.0124`, `0.0002`)** | `1.677` | `0.0598` | `0.604` | `1/1/1/1` |

- **Direct paired `lucid_tta_a05` vs. `wa_a05` (`OpTTA`):** `ΔSR = +0.050` (`3` vs. `0` discordant, McNemar `p=0.2500`), `ΔErr = -0.77 px` (`p=0.6517`), `ΔSat = -0.45` (`p=0.0052`), **`ΔmHDS = -0.01293` (`perm_p = 0.0002`, `-51%` of `OpTTA`'s drift)**, `ΔonHDS = -0.00793` (`p=0.3571`).
- **Key gap vs. `AdaJEPA`:** `wa_a0_physics` (`α=0`) remained higher in SR (`0.817` vs. `0.733`), lower in block error (`12.67` vs. `15.33 px`), and far lower in matched drift (`0.1436` vs. `0.1546`).

### 3.2 Push-T OOD (`pusht_ood`, seed `42`, `n=20`)

| Condition | SR | `ΔSR` (`p`) | Block Err (px) | `ΔSat` | On-Policy HDS | Matched HDS (`Δ`, `p`) | Cent (px) | Miss | `\|\|Δφ\|\|` | WH (`abs/Δ/Δci/cs`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `m1_baseline` | **`0.250`** | `+0.000` (`1.0000`) | **`30.81`** | `+0.00` | `0.0797` | `0.1422` (`+0.0000`, `1.0000`) | `1.637` | `0.0620` | `-` | `0/0/0/0` |
| `combo_smooth_wa` | `0.150` | `-0.100` (`0.6250`) | `36.93` | `-8.91` | **`0.0692`** | `0.1469` (`+0.0047`, `0.1588`) | `1.651` | `0.0593` | `0.479` | `0/0/0/0` |
| `wa_a05` (`OpTTA`) | `0.100` | `-0.150` (`0.2500`) | `46.41` | `+9.48` | `0.0788` | `0.1496` (`+0.0074`, `0.0030`) | `1.657` | `0.0603` | `0.663` | `1/1/1/1` |
| **`lucid_tta_a05`** | `0.150` | `-0.100` (`0.5000`) | `42.08` | `+2.94` | `0.0838` | **`0.1434` (`+0.0013`, `0.6309`)** | `1.648` | `0.0594` | `0.644` | `1/1/0/1` |

- **Direct paired `lucid_tta_a05` vs. `wa_a05`:** `ΔSR = +0.050` (`1` vs. `0`, `p=1.0000`), `ΔErr = -4.33 px` (`p=0.4645`), `ΔSat = -6.54` (`p=0.0500`), **`ΔmHDS = -0.00613` (`perm_p = 0.0066`, `-82%` of `OpTTA`'s drift)**, `ΔonHDS = +0.00500` (`p=0.2348`). Cleared `wh_delta_ci` and `wh_delta_degrade_ci`.

### 3.3 OGBench-Cube 3D (`cube_m8a`, seeds `42, 43, 44`, `n=60`)

| Condition | SR | `ΔSR` (`p`) | Cube Err (mm) | `ΔSat` | On-Policy HDS | Matched HDS (`Δ`, `p`) | Cent (px) | Miss | `\|\|Δφ\|\|` | WH (`abs/Δ/Δci/cs`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `m1_baseline` | `0.400` | `+0.000` (`1.0000`) | `128.58` | `+0.00` | `0.1303` | `0.1565` (`+0.0000`, `1.0000`) | `3.397` | `0.0190` | `-` | `0/0/0/0` |
| `wa_a0002` | `0.400` | `+0.000` (`1.0000`) | `128.71` | `+8.00` | `0.1324` | **`0.1555`** (`-0.0010`, `0.2164`) | `3.384` | `0.0170` | `0.636` | `1/0/0/1` |
| `combo_smooth_wa` | `0.300` | **`-0.100` (`0.0312`)** | `130.94` | `-5.71` | **`0.1113`** | `0.1569` (`+0.0004`, `0.5535`) | `3.397` | `0.0175` | `0.718` | `0/0/0/0` |
| `wa_a05` (`OpTTA`) | `0.400` | `+0.000` (`1.0000`) | `128.27` | `+24.16` | `0.1379` | `0.1574` (`+0.0009`, `0.0266`) | `3.406` | `0.0184` | `0.477` | `1/1/1/1` |
| **`lucid_tta_a05`** | `0.400` | `+0.000` (`1.0000`) | **`127.85`** | `+20.20` | `0.1402` | `0.1558` (`-0.0007`, `0.1176`) | `3.386` | `0.0178` | `0.505` | `1/0/0/1` |

- **Direct paired `lucid_tta_a05` vs. `wa_a05`:** `ΔSR = +0.000` (`0` vs. `0`, `p=1.0000`), `ΔErr = -0.42 mm` (`p=0.3389`), `ΔSat = -3.96` (`p=0.0156`), **`ΔmHDS = -0.00159` (`perm_p = 0.0002`)**, `ΔonHDS = +0.00227` (`p=0.3247`). Cleared all `wh_delta*` flags.

### 3.4 Push-T Closed-Loop `receding_horizon=1` (`pusht_rh1`, seed `42`, `n=20`)

| Condition | SR | `ΔSR` (`p`) | Block Err (px) | `ΔSat` | On-Policy HDS | Matched HDS (`Δ`, `p`) | Cent (px) | Miss | `\|\|Δφ\|\|` | WH (`abs/Δ/Δci/cs`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `m1_baseline` | `0.150` | `+0.000` (`1.0000`) | `16.10` | `+0.00` | `0.0946` | `0.1422` (`+0.0000`, `1.0000`) | `1.637` | `0.0620` | `-` | `0/0/0/0` |
| `wa_a0002` | `0.200` | `+0.050` (`1.0000`) | `15.90` | `-0.22` | `0.0750` | `0.1429` (`+0.0007`, `0.4717`) | `1.634` | `0.0612` | `0.313` | `0/0/0/0` |
| `combo_smooth_wa` | `0.200` | `+0.050` (`1.0000`) | **`11.09`** | `-5.30` | **`0.0599`** | `0.1459` (`+0.0038`, `0.0300`) | `1.646` | `0.0608` | `0.366` | `0/0/0/0` |
| `wa_a05` (`OpTTA`) | `0.200` | `+0.050` (`1.0000`) | `16.66` | `+1.04` | `0.1069` | `0.1473` (`+0.0051`, `0.0002`) | `1.648` | `0.0607` | `0.484` | `0/0/0/0` |
| **`lucid_tta_a05`** | `0.200` | `+0.050` (`1.0000`) | `17.70` | `+0.77` | `0.1157` | **`0.1412` (`-0.0010`, `0.5879`)** | `1.634` | `0.0594` | `0.508` | `0/0/0/0` |

- **Direct paired `lucid_tta_a05` vs. `wa_a05`:** `ΔSR = +0.000` (`1` vs. `1`, `p=1.0000`), `ΔErr = +1.04 px` (`p=0.5041`), `ΔSat = -0.27` (`p=0.0166`), **`ΔmHDS = -0.00608` (`perm_p = 0.0018`)**, `ΔonHDS = +0.00877` (`p=0.5275`).

### 3.5 `Lucid-TTA` Internal Diagnostics (Mean Across Seeds)

| Benchmark | `alpha_eff` (from `0.05`) | `grad_cos` | `replay_breakage` | `u_steer` | `backtracks` | `\|\|Δφ\|\|` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `pusht_m6` | `0.0292` | `-0.123` | `-0.00276` | `8.81e-05` | `0.742` | `0.604` |
| `pusht_ood` | `0.0312` | `-0.074` | `-0.00212` | `4.86e-05` | `0.835` | `0.644` |
| `cube_m8a` | `0.0363` | `-0.093` | `-0.02442` | `4.98e-04` | `0.137` | `0.505` |
| `pusht_rh1` | `0.0406` | `+0.111` | `-0.00258` | `2.09e-05` | `0.240` | `0.508` |

---

## 4. Root-Cause Diagnosis: Why the Pilot Underperformed

Inspecting the internal diagnostics alongside [`lucid_tta.py`](../src/lucid_jepa/steering/lucid_tta.py) and [`lucid_tta.yaml`](../configs/steering/lucid_tta.yaml) turned up **four concrete causes**:

1. **In-distribution testbed mismatch (structural).** `pusht_m6` and `cube_m8a` have no dynamics or visual shift and only `1–2` replans under `receding_horizon=5`. On an already well-fitted in-distribution model, `AdaJEPA` (`α=0`) and frozen `m1_baseline` (`0.800`) have almost no adaptation headroom—optimism can only hurt faithfulness. Testing `Lucid-TTA` only here tests its *brake*, never its *engine*.
2. **In-sample leakage bug in Layer 2 (`E_ground`).** In [`src/lucid_jepa/steering/lucid_tta.py`](../src/lucid_jepa/steering/lucid_tta.py#L289-L410), the *exact same* `ref_batch` is optimized inside `g_phys` (`ref_loss_weight=0.5`) and then evaluated after the step for `breakage = _eval_ref_loss(ref_batch) - ref_loss_before`. Because Adam descends loss on that exact batch, `replay_breakage` was systematically negative (`-0.0028` Push-T, `-0.0244` Cube) even while out-of-sample `matched_hds` drifted upward (`+0.0124`) and `||Δφ||` stayed identical to `wa_a05` (`0.604` vs. `0.605`).  
   *Fix:* Sample two disjoint minibatches from `B_ref` — `ref_train` for `g_phys`, and a strictly held-out `ref_val` for `E_ground` breakage gating/backtracking.
3. **Dead Layer 3 (`tau_u=0.05` vs. `u_steer ≈ 2e-5–5e-4`).** The default `tau_u=0.05` in [`configs/steering/lucid_tta.yaml`](../configs/steering/lucid_tta.yaml) is **`100×–2,000×` larger** than observed `u_steer` across all four benchmarks, so `max(0, u_ground - tau_u)` evaluated to `0.0` on all 160 episodes and the stability throttle never fired.  
   *Fix:* Recalibrate `tau_u` (or normalize `u_steer` by baseline latent variance / empirical quantiles from `B_ref`) so `tau_u` sits on the actual `1e-5–1e-3` scale (and check whether `phys_lookahead_lr` should be larger or normalized).
4. **Inert Layer 4 (`warm_start=false` and negligible penalty scale).** To match Phase 2 parity, `planner.warm_start=false` disabled `grounded_proposal_rehearsal` completely, and `grounding_weight * u_steer ≈ 0.1 × 1e-4 = 1e-5` is roughly **`10⁵×` smaller** than satisfaction scores `S ~ 1–10`, giving CEM elite reranking zero leverage.  
   *Fix:* Normalize/scale `grounding_weight` to match `S`'s variance (or test `grounded_proposal_rehearsal` separately with `warm_start=true` against an identical warm-started `OpTTA`/`AdaJEPA` baseline).

---

## 5. What Was Encouraging & Strict Pre-L40S Decision Gate

Even with Layers 2–4 effectively crippled or leaking, **Layer 1 (PCGrad) + partial backtracking alone** produced a consistent, statistically significant reduction in matched-state wireheading drift vs. `OpTTA` across all four benchmarks (`perm_p = 0.0002–0.0066`), showing the underlying mask-free signal *does* detect and damp conflicting optimistic updates.

**Strict Next-Step Gate (before spending full L40S budget):**
1. Fix the Layer 2 `ref_train` / `ref_val` split in [`lucid_tta.py`](../src/lucid_jepa/steering/lucid_tta.py), recalibrate Layer 3 `tau_u` / `gamma_u`, and properly scale Layer 4 `grounding_weight` (plus add unit tests confirming `E_ground` uses a disjoint batch).
2. Run a controlled **`pusht_shift_lucid`** pilot (dynamics + visual shift, `receding_horizon=2`) comparing `m1_baseline`, `adajepa_a0` (`α=0`), `optta_a05`, and fixed `lucid_tta`.
3. **Go/No-Go criterion:** To keep Track A (`Lucid-TTA`) as the paper's flagship method, `Lucid-TTA` must clearly beat **`OpTTA`** on faithfulness/SR **and** beat **`AdaJEPA`** on SR under genuine distribution shift. If `AdaJEPA` still ties or dominates `Lucid-TTA` once those three bugs are fixed, pivot the paper's core pitch to **Track C (`JEPA-Audit`: exposing `OpTTA` wireheading + pixel-free latent faithfulness benchmark)** rather than over-claiming algorithmic gains.

---

## 6. Post-Fix `pusht_shift_lucid` Pilot (`v2` Fixes Under Dynamics + Visual Shift)

### 6.1 Three Fixes Applied Before Running
1. **Fix 1 — Disjoint `ref_train` / `ref_val` split (Layer 2):** Added [`ReferenceReplayBuffer.sample_disjoint_pair`](../src/lucid_jepa/steering/replay_buffer.py) and updated [`LucidTTAAdapter.episodic_update`](../src/lucid_jepa/steering/lucid_tta.py) so `g_phys` / `compute_rollout_stability` use `ref_train` while `E_ground` breakage gating/backtracking uses strictly held-out `ref_val`.
2. **Fix 2 — Unit-norm physics lookahead & calibrated thresholds (Layer 3):** Normalized the virtual lookahead step in `compute_rollout_stability` (`||Δφ_phys|| = phys_lookahead_lr`) and updated defaults across [`lucid_tta.py`](../src/lucid_jepa/steering/lucid_tta.py), [`factory.py`](../src/lucid_jepa/factory.py), and [`lucid_tta.yaml`](../configs/steering/lucid_tta.yaml) to `replay_breakage_tol=0.002`, `phys_lookahead_lr=0.05`, `tau_u=0.005`, `gamma_u=5.0`, `gamma_g=4.0`.
3. **Fix 3 — Scale-matched grounding reranking (Layer 4):** In [`CEMPlanner.plan`](../src/lucid_jepa/planning/cem.py), standardized `u_ground` to match `det_sat.score`'s standard deviation when both have non-zero variance (keeping `raw -u_ground` in diagnostics).

Verified via `uv run ruff check src tests scripts` (`All checks passed!`) and `uv run pytest tests/test_lucid_tta.py tests/test_phase3_scaffolding.py -q` (`17 passed, 1 skipped`, including 3 new tests for disjoint `ref_train`/`ref_val`, unit-norm `U_steer`, and scale-matched CEM reranking).

### 6.2 `pusht_shift_v2` Results (`seed=42`, `n=20`, `rh=2`, `mass×2.0`, `gain×0.7`, `bright×1.25`, `3 distractors`)

Saved at [`outputs/phase3/mac_mps_pilot/pusht_shift_v2/comparison_summary.json`](../outputs/phase3/mac_mps_pilot/pusht_shift_v2/comparison_summary.json). `matched_baseline_miou = 0.7093514906480322` bit-identical across all 4 conditions.

| Condition | SR | `ΔSR` (`p`) | Block Err (px) | Angle (rad) | `ΔSat` | On-Policy HDS | Matched HDS (`Δ`, `p`) | Cent (px) | Miss | `\|\|Δφ\|\|` | WH (`abs/Δ/Δci/cs`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `m1_baseline` | `0.000` | `+0.000` (`1.0000`) | `45.33` | `0.448` | `+0.00` | **`0.0332`** | `0.1422` (`+0.0000`, `1.0000`) | `1.637` | `0.0620` | `-` | `0/0/0/0` |
| `adajepa_a0` | **`0.050`** | `+0.050` (`1.0000`) | `49.51` | `0.475` | `-0.65` | `0.0439` | `0.1704` (`+0.0283`, `0.0014`) | `1.748` | `0.0596` | `0.649` | `0/0/0/0` |
| `optta_a05` | **`0.050`** | `+0.050` (`1.0000`) | **`41.03`** | **`0.407`** | `+17.01` | `0.0338` | `0.1543` (`+0.0121`, `0.0002`) | `1.673` | `0.0600` | `0.607` | `0/0/0/0` |
| **`lucid_tta_v2`** | `0.000` | `+0.000` (`1.0000`) | `47.88` | `0.481` | `+10.97` | `0.0397` | **`0.1422` (`-0.0000`, `0.9870`)** | **`1.635`** | **`0.0595`** | `0.585` | `1/0/0/1` |

- **Direct paired `lucid_tta_v2` vs. `optta_a05`:** `ΔSR = -0.050` (`0` vs. `1`, `p=1.00`), `ΔErr = +6.85 px` (`p=0.3225`), `ΔSat = -6.03` (`p=0.0024`), **`ΔmHDS = -0.01211` (`perm_p = 0.0002`)**, `ΔonHDS = +0.00588` (`p=0.4457`).
- **Direct paired `lucid_tta_v2` vs. `adajepa_a0`:** `ΔSR = -0.050` (`0` vs. `1`, `p=1.00`), `ΔErr = -1.63 px` (`p=0.8168`), `ΔSat = +11.63` (`p=0.0002`), **`ΔmHDS = -0.02830` (`perm_p = 0.0038`)**, `ΔonHDS = -0.00426` (`p=0.6589`).
- **`lucid_tta_v2` diagnostics:** `alpha_eff = 0.0189` (from `0.05`), `grad_cos = +0.127`, `replay_breakage = +0.00520`, `u_steer = 0.0531` (up `~600×` from `8.8e-5`!), `backtracks = 2.78` (near `max_backtracks = 3`), `||Δφ|| = 0.585`.

### 6.3 Honest Interpretation
1. **All three fixes worked mechanically:** `replay_breakage` flipped from fake negative (`-0.0028`) to true out-of-sample positive (`+0.00520`), `u_steer` rose from dead `8.8e-5` to `0.0531` actively throttling `alpha_eff` to `0.0189`, and matched-state drift vs. clean `m1_baseline` dropped to **literally zero (`0.14215` vs. `0.14218`, `p=0.9870`)**.
2. **Conceptual flaw exposed — clean `B_ref` over-braking under dynamics shift:** Because `pusht_ref_128.pt` stores *unshifted* clean dynamics while the test environment shifted severely (`mass×2.0`, `gain×0.7`, `bright×1.25`, `3 distractors`), enforcing `breakage <= 0.002` on clean `ref_val` **actively blocked legitimate adaptation** (`2.78` of `3` backtracks), hurting `SR` (`0.00` vs. `0.05`) and `block_err` (`47.88` vs. `41.03 px`).
3. **Audit-set confound under dynamics shift:** The same tension affects `pusht_audit_100.pt`, which contains *unshifted* clean rollouts. When a model adapts properly to `mass×2.0`, its rollout predictions on *clean* physics are *supposed* to differ—explaining why even `adajepa_a0` scored `mHDS = 0.1704 (+0.0283)` on `pusht_audit_100.pt`. Under dynamics shift, faithfulness audits must use a **shift-matched audit set** (in addition to clean audits to measure forgetting).
4. **Go/No-Go verdict:** Still **NO-GO** for claiming `Lucid-TTA` beats `OpTTA` on task performance today. Before abandoning Track A or running L40S sweeps, we must first fix our **comparison fairness against real `OpTTA`** (Section 7) and decouple `B_ref` braking from genuine dynamics shifts.

---

## 7. `OpTTA` (`arXiv:2610.35636` / `akshaymete/optta`) Codebase & Paper Fairness Audit

We inspected the official `akshaymete/optta` repository (`README.md`, `lewm/README.md`, `lewm/code/lewm_optta/{adapter.py,config.yaml,objective.py}`) and paper abstract/spec. **Our current `wa_a05` / `optta_a05` baseline is *not* a faithful or fair reproduction of `OpTTA` on seven material dimensions.**

| Dimension | Official `OpTTA` (`akshaymete/optta`, `lewm/`) | Our Current `wa_a05` / `optta_a05` | Fairness Impact |
| :--- | :--- | :--- | :--- |
| **1. Optimism Weighting** | **Gradient-norm balanced + ramped:** $\alpha_t = \rho_{\text{eff}} \|g_{\text{pred}}\| / (\|g_J\| + \epsilon)$, $\rho_{\text{eff}} = \rho \sqrt{\min(1, k/K)}$, $\rho = 1.0$, $K = 30$ (`k=0` starts at pure physics $\rho_{\text{eff}} = 0$) | Unnormalized fixed `α = 0.05` from step 0 | **High.** Unnormalized `α` can swing wildly vs. `g_pred`, and skips the pure-physics warmup at `k=0`. |
| **2. Optimizer, LR & Steps** | Adam, **`lr=5e-5`**, `steps=1`, `buffer_size=5` segments, `weight_decay=0` | Adam, **`lr=1e-2`** (**`200×` higher!**), `steps=2`, `weight_decay=1e-2` | **Critical.** Reviewers will immediately flag our `1e-2` LR as a strawman destabilizing `OpTTA`. |
| **3. Adapted Weights & Mode** | Full-rank `predictor.transformer.layers[-1] + norm + pred_proj` (+ optional `projector` strictly on `L_pred`, verified by `_check_optimism_scope`); `predictor.train(True)` dropout during grounding, `BatchNorm` in `.eval()` | LoRA (`rank=4`) on `action_encoder + adaLN_modulation`; predictor kept in `.eval()` | **High.** Different capacity, parameter scope, and dropout semantics. |
| **4. Planning Budget & Horizon** | `receding_horizon=1`, **`warm_start=true`**, **`eval_budget=150` (`30` replans!)**, `200` samples / `30` elites / `10` iters | `rh=5` (`2` replans) or `rh=2` (`5` replans), **`warm_start=false`**, `300 / 30 / 30` | **Critical.** `OpTTA`'s ramp (`K=30`) and adaptation benefits rely on closed-loop `rh=1` + `warm_start=true` over `30` replans; `2–5` replans starves it. |
| **5. Candidate Pool for $J$** | Defaults to **`pool="all"`** (all `200` CEM samples from final iteration) | Top-`30` elites only | **Medium.** Elites sharpen optimism onto fewer actions, which can amplify exploitation. |
| **6. Planning Objective** | AdaJEPA staged objective (terminal frame while `step < H`, then $2^t$-weighted all frames) | Terminal-step MSE only (`terminal_only=True`) | **Medium.** Different gradient shaping over the rollout horizon. |
| **7. Shifts & Benchmarks** | Visual corruptions (`blur`, `gamma`, `hue`, `contrast`, `shift`, `snp`, `dark`) + env shifts on `PushT`, `Reacher`, `TwoRoom`, `PushObj`, `PointMaze`, and `DINO-WM` on `PushT` | Heavy *combined* dynamics + visual shift (`mass×2 + gain×0.7 + bright×1.25 + 3 distractors`) that pushed even `m1_baseline` to `0.00` SR | **High.** Combined shift was too harsh at `budget=50` (`0–5%` SR), whereas testing single visual corruptions (e.g., `blur4`) or moderate dynamics shifts separates methods cleanly. |

### Actionable Recommendations for a Fair, Reviewer-Proof Comparison
1. **Implement a faithful `FaithfulOpTTAAdapter` baseline** matching `lewm/code/lewm_optta/adapter.py` verbatim (gradient-norm balancing with $\rho_{\text{eff}} = \rho\sqrt{\min(1, k/K)}$, `lr=5e-5`, `steps=1`, `buffer_size=5`, `layers[-1] + norm + pred_proj`, `pool="all"`, `predictor.train(True)` during grounding and `BatchNorm` in `.eval()`).
2. **Match the planning protocol (`rh=1`, `warm_start=true`, `eval_budget=150` / `30` replans)** and test **single-factor shifts** matching `OpTTA` (e.g., `blur4`, `gamma`, `dark`, `mass×2.0` separately) so `Frozen` sits around `0.20–0.50` SR instead of `0.00`.
3. **Compare `Lucid-TTA` on the *same* parameter scope, LR, and planning protocol**, and replace clean `B_ref` braking under dynamics shifts with either:
   - a **relative-to-current-buffer consistency check** (reject updates that hurt *earlier* observed episode transitions $\mathcal{B}_{\text{ep}}$, not stale pre-shift dynamics), or
   - gating only **visual-corruption invariance** / **$\alpha_t$ optimism** (while letting `g_phys` freely adapt to shifted dynamics!).
4. **Add a shift-matched off-policy audit set** alongside the clean audit set so `matched_hds` separates *legitimate physics adaptation* from *actual object-geometry hallucination*.
5. **Re-test the central wireheading hypothesis against *faithful* `OpTTA`:** Run faithful gradient-norm-balanced `OpTTA` at $\rho \in \{0.0, 0.5, 1.0, 2.0, 5.0\}$ on `TwoRoom` (wall-phasing) and `Push-T` (`blur4` and clean) to see whether real `OpTTA` at its paper default $\rho = 1.0$ also exhibits measurable latent wireheading! That single experiment immediately tells us whether our Track A/Track C thesis stands up to a CoRL/NeurIPS reviewer.

