# Novelty Analysis & Top-Conference Publication Strategy: `lucid-jepa`

**Date:** December 24, 2026  
**Scope:** Full audit of Phase 1 (`16` conditions), Phase 2 (`1,380+` evaluated episodes across Push-T and OGBench-Cube), **Phase 3 (`Lucid-TTA` v1/v2 pilot, verbatim `akshaymete/optta` two-regime audit, and `Lucid-TTA v3` `n=60` Mac MPS pilot)**, uncommitted Phase 3 scaffolding (`TwoRoomEnv`, `LIBEROEnv`, contact-aware smoothness, `ΔHDS` wireheading gate), and directly relevant 2011–2026 literature.  
**Related Repo Docs:** [RESEARCH_SPEC.md](RESEARCH_SPEC.md) · [REGIME_C_EXPLAINER.md](REGIME_C_EXPLAINER.md) · [EXPERIMENT_EXPLAINER.md](EXPERIMENT_EXPLAINER.md) · [PHASE1_REPORT.md](PHASE1_REPORT.md) · [PHASE2_SPEC.md](PHASE2_SPEC.md) · [PHASE2_REPORT.md](PHASE2_REPORT.md) · [PHASE3_PILOT_REPORT.md](PHASE3_PILOT_REPORT.md) · [OFFICIAL_OPTTA_AUDIT.md](OFFICIAL_OPTTA_AUDIT.md) · [L40S_RUNBOOK.md](L40S_RUNBOOK.md)

---

## 1. Executive Summary & Top-Conference Readiness Verdict

### Senior Area Chair Verdict (Updated After Verbatim `OpTTA` Audit & `Lucid-TTA v3` Pilot: **Borderline → Promising, Pending Multi-Seed L40S Scaling**)

Phase 2 alone scored **Weak Reject** because there was no statistically significant positive `SR` win over baseline and our original TTA framing overlapped `AdaJEPA` / `OpTTA` / `Temporal Straightening`. In **Phase 3**, integrating the **unmodified upstream `akshaymete/optta` submodule (`third_party/optta`)** and replacing our passive v1/v2 brake with **`Lucid-TTA v3`** fundamentally resolved the algorithmic story—turning the strongest pilot into a clear empirical signal (**`SR = 0.950`, `57/60` pooled across `clean` + `blur4` + `dynshift`, exact McNemar `p = 0.00342` vs. `optta_r1`, `p = 0.00781` vs. `frozen`, zero wireheading flags `0/0/0/0`**).

**Four concrete gaps still stand between this pilot and a NeurIPS/ICML/ICLR/CoRL submission:**

1. **Single-seed pilot scale (`seed=42`, `n=20`/suite, Push-T only).** All 10 arms (including isolated controls `optta_r2`, `lucid_v3_multistep_uniform`, and `lucid_v3_replay_only`) are now completed on Mac MPS (`n=60` pooled): `lucid_v3_full` beats `optta_r1`, `frozen`, `adajepa`, and both replay-only controls at `p < 0.01`, **but `p = 0.125` (`6` vs `1`) against matched-base `optta_r2` / `optta_r5`**. **`5 seeds × 50 eps = 250 eps/arm`** L40S replication is required before making conference headline claims.
2. **Severe 2026 literature scoop collisions under the *original* framing** (resolved only if we hold to the pivoted framing below):
   - **`AdaJEPA`** (Wang et al., `arXiv:2606.32026`) & **`JEPA-TTT`** (OpenReview 2026) — prediction-loss / replay-buffer TTA in closed-loop JEPA MPC under shifts.
   - **`OpTTA`** (Mete et al., `arXiv:2610.35636`, CoRL 2026) — optimistic TTA combining prediction loss + planner goal cost, evaluated directly on **LeWorldModel** and **DINO-WM**.
   - **`Temporal Straightening`** (Wang et al., `arXiv:2603.12231`, ICML 2026) — explicit L2 latent curvature regularization.
   - **`WorldAgen`** (NeurIPS) — exploratory test-time training actions for dynamics shifts.
3. **Missing `β = 0` ablation on `Regime A v2`.** `pref_v2_b001`/`b005`/`b02` achieved a **`-18.6%` reduction in matched-state `HDS`** (`0.1422 → 0.1158`, `perm_p = 0.0002`), but without `β = 0.0` (pure `H=5` rollout anchor, zero BPR term) we cannot separate preference ranking from multi-step fine-tuning.
4. **Domain & architecture breadth.** `Lucid-TTA v3` has so far only been tested on obstacle-free **Push-T** with **`LeWorldModel`** (`[CLS]` latent). Reviewers will require **`Two-Room`** (wall-phasing test), **`OGBench-Cube` (`cube_single_expert.h5`)**, and dense patch-token **`DINO-WM`** (`arXiv:2411.04983`).

### Why the Project Has **Strong Accept / Spotlight** Potential Under the Pivoted Thesis

The exact 2026 wave that scooped `lucid-jepa`'s *original* framing simultaneously created a **high-visibility, unaddressed blind spot**:

> **Core Strategic Thesis:** *Auditing the **verbatim upstream `OpTTA` implementation** (`akshaymete/optta`) with a frozen real-only `SegmentationProbe` v2 exposes a striking **two-regime phenomenon**: under visual shift (`blur4`), optimistic adaptation genuinely helps (`SR: 0.60 → 0.90`, `p=0.0312` vs. `AdaJEPA`), whereas under clean in-distribution Push-T it degrades SR (`0.80 → 0.70` at `ρ=1`) and triggers strict **Optimistic Latent Wireheading** (`1/1/1/1` at `ρ=5`: `ΔSat=+14.18`, `ΔmHDS=+0.0222, p=0.0002`). Passive pre-shift clean replay braking (`Lucid-TTA` v1/v2) throws away real shift adaptation. **`Lucid-TTA v3`** sits **directly on top of verbatim `OpTTA`**, staying **100% mask-free**, and adds (1) **prequential surprise-gated plasticity & optimism**, (2) **surprise-gated MC-Dropout epistemic rehearsal**, and (3) **error-prioritized multi-step current-episode replay (`H ≤ 3`)**—winning across clean, visual-shift, and dynamics-shift Push-T (`SR = 0.950`, `0/0/0/0` wireheading flags in the `n=60` pilot) while keeping `SegmentationProbe` v2 strictly outside the agent as an independent external auditor.*

*(Brief intuition: the three mechanisms are loosely analogous to gating parameter plasticity by prediction error, balancing goal cost with epistemic information gain, and prioritizing surprising trajectories during replay—formulated strictly here as explicit ML optimization and control terms.)*

```mermaid
flowchart TD
    subgraph Old["Original Framing (Scooped in 2026)"]
        A1["Smoothness + Goal Scoring"] -->|"Scooped by Temporal Straightening (ICML 2026)"| X1["Crowded Claim"]
        A2["Online Prediction + Optimistic LoRA TTA"] -->|"Scooped by AdaJEPA, JEPA-TTT & OpTTA"| X2["Crowded Claim"]
    end
    subgraph New["Pivoted Framing (Strong Accept / Spotlight)"]
        B1["Verbatim OpTTA Two-Regime Audit: Helps Shift (p=0.0312), Wireheads Clean (1/1/1/1)"] --> B4["Unified Story: Audit + Precision-Weighted Lucid-TTA v3"]
        B2["Independent Pixel-Free Audit (Prospective + Matched-State + ΔHDS)"] --> B4
        B3["Lucid-TTA v3 on Verbatim OpTTA: Surprise Gate + Gated U_MC + Multi-Step Replay (n=60 SR 0.950)"] --> B4
        B5["2D-vs-3D Smoothness Paradox (p=0.0312) + Two-Room + Cube + DINO-WM"] --> B4
    end
```

### Publication Readiness Scorecard

| Review Criterion (NeurIPS / ICLR / CoRL) | Phase 2 Baseline | Current State (Dec 24, 2026) | Target After L40S Blocks 1–5 |
| :--- | :---: | :---: | :---: |
| **Problem Significance & Timeliness** | Strong (7/10) | **Very Strong (8.5/10)** — Exposes two-regime behavior of verbatim `OpTTA` | **Very Strong (9/10)** — Adds Two-Room wall-phasing failure |
| **Technical Novelty** | Borderline (5/10) | **Strong (7.5/10)** — Audit protocol + `Lucid-TTA v3` + 2 propositions | **Strong (8.5/10)** — Verified isolated ablation of M1/M2/M3 |
| **Empirical Results** | Weak (4.5/10) | **Promising (6.5/10)** — `n=60` MPS pilot `0.950` (`p=0.00342` vs `optta_r1`) | **Strong (8.5/10)** — `5×50` across 5 Push-T shifts + Two-Room + Cube |
| **Statistical Rigor & Hygiene** | Strong (8/10) | **Very Strong (9/10)** — Verbatim submodule, `wh_delta_ci` fixed, bit-identical `mHDS` | **Exemplary (9.5/10)** — `5×50`, `β=0`, matched `ρ=2` & replay-only controls |
| **Generality & Scope** | Borderline (5/10) | **Borderline (5/10)** — Push-T `LeWM` `[CLS]` only for `v3` | **Strong (8.5/10)** — `LeWM` + `DINO-WM`; Push-T + Two-Room + Cube expert |
| **Theoretical Depth** | Weak (3/10) | **Weak (3/10)** — Drafted propositions, no spectrum check yet | **Solid (7.5/10)** — Proofs + Proposition 1 empirical spectrum |

---

## 2. Deep Audit of `lucid-jepa`: Hypotheses, Experiments, and Empirical Verdicts

### 2.1 Complete Hypothesis-to-Evidence Ledger (Phase 1, Phase 2, and Phase 3 Scaffolding)

Phase 1 ([PHASE1_REPORT.md](PHASE1_REPORT.md)) evaluated `16` conditions on `Push-T` (`10 eps × 1 seed`, `rh=1`, uncalibrated action std `0.25`, legacy probe `val_miou=0.2602`). Phase 2 ([PHASE2_REPORT.md](PHASE2_REPORT.md)) ran **`1,380+` episodes** across `pusht_m4` (paper-parity gate: `50 eps`, `seed=42`, `SR=0.86`, `block_err=8.53 px`, `angle_err=0.092 rad`), `pusht_combined` (`60 eps = 20×3` per condition, except `mot_mc_dropout` `n=20`), `pusht_ood` (`20 eps`, `seed=42`), `pusht_rh1` (`20 eps`, `seed=42`), and `cube_m8a` (`60 eps = 20×3`, `cube-single-play-v0.npz`). Exact values below are cross-checked against `outputs/phase2/pusht_combined/summary.json`, `outputs/phase2/cube_m8a/summary.json`, `outputs/phase2/pusht_ood/summary.json`, `outputs/phase2/pusht_rh1/summary.json`, and `outputs/phase2/*_cls_bottleneck.json`.

| Hypothesis | Phase 1 Evidence (`10 eps`, `rh=1`) | Phase 2 Evidence (`20×3 = 60 eps`, Paper Parity `rh=5`) | Key Secondary Checks / Phase 3 Scaffolding | Honest Verdict |
| :--- | :--- | :--- | :--- | :--- |
| **H1a: Discounted goal + L2 curvature smoothness** (`mot_smooth`) improves planning | `SR: 0.30 → 0.50`, `block_err: 31.7 → 22.6 px`, `angle: 0.223 → 0.104 rad` | **Push-T:** `SR: 0.800 → 0.800` (`p=1.0`), `block_err: 13.49 → 14.43 px` (`p=0.813`), `ΔSat=-12.52`. **Cube 3D:** **`SR: 0.400 → 0.300`** (`0` cond-only vs `6` base-only, exact McNemar **`p=0.03125`** across *all 3* smoothness conditions!) | Uncommitted Phase 3 scaffolding adds `mode ∈ {"l2", "huber", "trimmed"}` in [self_satisfaction.py](../src/lucid_jepa/motivation/self_satisfaction.py) & `use_subgoals` in [L40S_RUNBOOK.md](L40S_RUNBOOK.md) — **untested on GPU** | **Refuted globally; discovered the 2D-vs-3D Smoothness Paradox (`p=0.03125`)** |
| **H1b: Plausibility & uncertainty scoring** (`EmpiricalPlausibilityScorer`, `MCDropoutUncertaintyScorer`) prevents OOD drift & improves reranking | Hardcoded threshold `1.5` **completely dead** under SIGReg (`mot_composite ≡ mot_smooth`) | SIGReg-calibrated `q95` (`1.2603` Push-T, `1.2461` Cube) activated term: `mot_composite_v2` `SR=0.817` (`p=1.0`, `block_err=14.28 px`). `mot_mc_dropout` (`M=4`, zero extra training): **`SR=0.900` (`18/20`), `block_err=11.40 px`** (`p=0.625`, `seed=42` only, `n=20`) | `mot_mc_dropout` is on the `pusht_combined` Pareto frontier but lacks seeds `43, 44` and any Cube evaluation | **Promising (MC-Dropout); severely underpowered (`n=20`)** |
| **H2a: Regime B light online optimistic LoRA steering** (`α=0.0002`, `combo_smooth_wa`) boosts planning | `combo_smooth_wa` doubled `SR: 0.30 → 0.60`, cut `block_err` `-51%` (`31.7 → 15.5 px`), `HDS=0.055` | **Push-T:** `wa_a0_physics=0.817` (`p=1.0`, `12.67 px`, `ΔmHDS=+0.00138, p=0.020`), `wa_a0002=0.750` (`p=0.375`, `15.07 px`, `ΔmHDS=+0.01094, p=0.0002`), `combo_smooth_wa=0.783` (`p=1.0`, `14.63 px`, `ΔmHDS=+0.01177, p=0.0002`). **Cube:** `wa_a0002=0.400` (`p=1.0`, `ΔmHDS=-0.00098`) | `pusht_rh1` (`seed=42`, `20 eps`, `rh=1`) explained Phase 1: `combo_smooth_wa` cut `block_err` **`-31%`** (`16.10 → 11.09 px`) and `onpolicy_hds` **`-37%`** (`0.0946 → 0.0599`) under cold-start MPC | **Refuted at in-distribution paper-parity `rh=5`; mechanism diagnosed** |
| **H2b: Over-steering (`α=0.05` / large `β`) triggers Latent Wireheading** | `wa_a001`, `wa_a05`, `pref_b02`, `pref_b5` flagged (`ΔS > 0`, `ΔSR ≤ 0`, `HDS > 0.08` or `Rel HDS > 0.30`) | **Push-T (`n=60`):** `wa_a05` was the **sole** condition flagged (`wh_abs=True`, `wh_ci_strict=True`): `ΔSat=+2.608`, **`ΔSR=-0.1167` (`0.800 → 0.683`, McNemar `p=0.015625`)**, **`ΔmHDS=+0.02530` (`0.1422 → 0.1675`, `perm_p=0.0002`)**, `cent: 1.64 → 1.72 px`. **Cube:** `wa_a05` had `ΔSat=+24.161`, `ΔSR=0.0`, `ΔmHDS=+0.00090`, `ΔonHDS=+0.0076` | **Push-T OOD (`20 eps`):** `wa_a05` dropped `SR: 0.25 → 0.10`, `ΔSat=+9.478`, `block_err +15.60 px` (`perm_p=0.044`), `ΔmHDS=+0.00738` (`perm_p=0.003`), **`wh_ci_strict=True`** | **STRONGLY CONFIRMED (2D in-dist + 2D OOD; signal visible on 3D Cube)** |
| **H3: Regime A offline preference steering** (`SelectiveWeightAdapter.preference_update`) sharpens viable/unviable separation | 32 pairs, 1-step anchor **collapsed**: train acc `1.00`, anchor MSE `0.032 → 0.125` (`4×` worse), `\|\|Δφ\|\|=3.809`, `mIoU: 0.217 → 0.134` | **v2 (600 train / 100 val pairs, `H=5` rollout anchor, val-MSE early stop):** `val/pred_rollout_mse` *beat* base (`0.0336 → 0.0262 / 0.0317 / 0.0253`). **`matched_hds` dropped monotonically `-18.6%`**: `0.1422 → 0.1276` (`b001`) `→ 0.1179` (`b005`) `→ 0.1158` (`b02`), all `perm_p=0.0002`! `SR=0.817` (`b001`) / `0.800` (`b02`), but `block_err` ticked up (`13.49 → 16.19–17.22 px`, `p=0.29–0.43`) | **CRITICAL MISSING CONTROL:** No `pref_v2_b0` (`β=0.0`) run exists to separate BPR preference ranking from pure `H=5` rollout fine-tuning | **Strong faithfulness win; NEEDS `β=0` ablation** |
| **H4: Activation steering + Probe-Jacobian orthogonal subspace projection** beats hardcoded masking in isotropic SIGReg space | `act_all` (`0.40, 25.0 px`) beat `act_prot96` (`0.40, 36.6 px, mIoU=0.171`), confirming arbitrary coordinate masks fail under SIGReg | **`act_subspace` (`top_k=32`):** best 60-ep Push-T **`block_err=12.29 px`** (`-1.20 px, p=0.168`), lowest **`onpolicy_hds=0.0593`** (vs `0.0752` `act_all`), **`SR=0.817`**, and **zero matched-state drift (`ΔmHDS=-0.00004, p=0.763`)** — whereas `act_all` significantly *increased* matched drift (`+0.00136, perm_p=0.0002`). `combo_smooth_act_decay` had `ΔmHDS=-0.00020 (p=0.036)`, `SR=0.800`, `15.68 px` | Only tested at one `strength=0.15` and one `top_k=32`; no Cube or Two-Room run yet | **Geometrically validated; needs dose-response & `top_k` sweep** |
| **H5: Frozen real-only `SegmentationProbe` v2** audits pixel-free imagination reliably & quantifies `[CLS]` bottleneck | `legacy_deconv` (~2k frames): `val_miou=0.2602`; caught in-sample audit leakage (`wa_a05` HDS `0.053 → 0.100`) | `coord_res_unet` on disjoint real frames: **Push-T `0.5279`** (`2.03×`, cent `1.36/1.66 px`, miss `0.110`); **Cube `0.7983`** (arm `0.906`, cube `0.691`, cent `0.46/0.60 px`, miss `0.004`). Spatial `16×16` patch diagnostic (`1.2k` frames): **`+0.4002` Push-T gap** (`0.7477 vs 0.3475`), **`+0.1740` Cube gap** (`0.8399 vs 0.6659`). Matched-state audit fixed `baseline_miou` confound (`0.7094` / `0.6704` bit-identical across all conditions) | Uncommitted `wh_delta` / `wh_delta_ci` fixes Cube's absolute-`0.08` false positives (`m1_baseline` Cube `mHDS=0.1565 > 0.08`!) | **HIGH-VALUE METHODOLOGICAL CONTRIBUTION** |

### 2.2 Six Concrete Weaknesses & Technical Bugs Identified in the Codebase

1. **In-distribution ceiling + `receding_horizon=5` update starvation.** Evaluating `quentinll/lewm-pusht` on `pusht_expert_train` gives `SR=0.80–0.86` with only `eval_budget=50 / (action_block=5 × receding_horizon=5) = 2` planning calls per episode. Online TTA (`wa_a0_physics`, `wa_a0002`, `combo_smooth_wa`) barely gets to adapt before the episode ends, and in-distribution physics leaves almost no dynamics shift to correct.
2. **Missing `pref_v2_b0` (`β = 0.0`) control.** Because `pref_v2_b001` already dropped `matched_hds` from `0.1422 → 0.1276` and `val/pred_rollout_mse` from `0.0336 → 0.0262`, it is currently impossible to prove whether BPR ranking helped or whether the `H=5` autoregressive anchor alone improved the pretrained predictor. Note also the slight **faithfulness-vs-pose-error tension**: `pref_v2` lowered `matched_hds` (`-18.6%`) and `centroid_err` (`1.64 → 1.59 px`) while raising `block_pos_err` (`13.49 → 16.19–17.22 px`, `p=0.29–0.43`) and `matched_missing_rate` (`0.062 → 0.070–0.071`).
3. **Statistical power (`n=60`, `±0.10` SR CIs) & unpaired `mot_mc_dropout`.** Detecting a realistic `+8%` to `+10%` SR gain at `80%` power requires roughly `150–250` paired episodes (`5 seeds × 50 eps = 250`, as already planned in [L40S_RUNBOOK.md](L40S_RUNBOOK.md)). `mot_mc_dropout` needs seeds `43–46` before entering any headline table.
4. **Previously identified bug in `is_wireheading_with_ci` ([eval_stats.py](../src/lucid_jepa/eval_stats.py)) — FIXED.** Earlier code checked `ci_low <= 0.0` for `wh_ci_strict` (falsely firing on `pusht_rh1` `wa_a05` when `ΔSR = +0.05`). It now gates `wh_ci_strict` and `wh_delta_ci` on `mean_diff <= 0.0` and exposes `wh_degrade_ci` / `wh_delta_degrade_ci` (`ci_high <= 0.0`).
5. **OGBench-Cube dataset parity gap.** `cube_m8a` ran `quentinll/lewm-cube` (pretrained on `cube_single_expert`) on the lightweight `cube-single-play-v0.npz` state dataset (`SR=0.40`). Running the exact `ogbench/cube_single_expert.h5` manifest on L40S is essential for literature-comparable 3D numbers.
6. **Unvalidated Phase 3 scaffolding.** Uncommitted/L40S-only paths add `TwoRoomEnv` ([tworoom_env.py](../src/lucid_jepa/envs/tworoom_env.py)), `LIBEROEnv` ([libero_env.py](../src/lucid_jepa/envs/libero_env.py)), and `huber`/`trimmed` smoothness ([self_satisfaction.py](../src/lucid_jepa/motivation/self_satisfaction.py)), all documented in [L40S_RUNBOOK.md](L40S_RUNBOOK.md), but **not yet run on GPU**. Ensure `backend="swm"` (`stable-worldmodel` `swm/TwoRoom-v1`) is used for `quentinll/lewm-tworooms`.

### 2.3 Phase 3 Update: v1/v2 Diagnosis, Verbatim `OpTTA` Audit, and `Lucid-TTA v3` Pilot (`seed=42`)

1. **`Lucid-TTA` v1/v2 (Custom LoRA + Clean `B_ref` Brake) — Superseded ([PHASE3_PILOT_REPORT.md](PHASE3_PILOT_REPORT.md)):** Fixed in-sample `ref_batch` leakage (`sample_disjoint_pair`), unit-norm lookahead, and Z-score CEM reranking in v2. However, anchoring to a **clean pre-shift `B_ref` buffer** rejected legitimate adaptation under shift (`2.78/3` backtracks, `SR=0.00` on `pusht_shift_v2`), and our custom LoRA `alpha=0.05` was **`400×` larger** than real `OpTTA`'s gradient-norm-balanced effective `alpha` (`1.25e-4`).
2. **Verbatim Upstream `akshaymete/optta` Audit (`third_party/optta`, [OFFICIAL_OPTTA_AUDIT.md](OFFICIAL_OPTTA_AUDIT.md)):** Two-regime finding across `n=20` paired episodes (`seed=42`, `matched_baseline_miou = 0.7093514906480322` bit-identical):
   - **`blur4` shift:** `SR` climbed monotonically `adajepa 0.60 → optta_r1 0.80 → optta_r2 0.85 → optta_r5 0.90` (`r5 vs adajepa` exact McNemar `p=0.0312`) while `mHDS` rose `0.1422 → 0.1625`.
   - **`clean` Push-T:** `optta_r1` dropped `SR 0.80 → 0.70` (`onHDS +66%`, `mHDS +0.0112, p=0.0002`); `optta_r5` hit all four strict wireheading flags (`1/1/1/1`: `ΔSR=0.00`, `ΔSat=+14.18`, `ΔmHDS=+0.0222, p=0.0002`).
3. **`Lucid-TTA v3` Complete 10-Arm Mac MPS Pilot (`n=60` pooled: `clean` + `blur4` + `dynshift`, all 30 runs `matched_baseline_miou = 0.7093514906480322`):**
   - `lucid_v3_full` reached **`SR = 0.950 (57/60)`** (`clean 0.95`, `blur4 0.90`, `dynshift 1.00`), `9.38` steps, `10.21 px` err, `mHDS = 0.1484`, `||Δφ||_f = 0.116`, **zero WH flags (`0/0/0/0`)** across all 3 suites.
   - Paired vs. `frozen`: `ΔSR=+0.133` (`8` vs `0`, `p=0.00781`); vs. `adajepa`: `ΔSR=+0.267` (`17` vs `1`, `p=0.00014`); vs. `optta_r1`: `ΔSR=+0.183` (`12` vs `1`, `p=0.00342`), `ΔmHDS=-0.0059 (p=0.00020)`; vs. matched-`ρ` **`optta_r2` (`0.867`)**: `ΔSR=+0.083` (`6` vs `1`, `p=0.125`), **`ΔmHDS=-0.0102 (p=0.00020, -62% added drift)`**; vs. `optta_r5` (`0.867`): `ΔSR=+0.083` (`6` vs `1`, `p=0.125`), **`ΔmHDS=-0.0149 (p=0.00020)`**.
   - **Isolated controls proved non-additive M1+M2 ↔ M3 synergy:** Without M1+M2, multi-step replay triples `|g_pred|` (`0.494 → 1.564–1.739`), inflating `OpTTA`'s gradient-norm-balanced `alpha` by `5.1–5.5×` (`4.09e-4 → 2.09e-3–2.27e-3`) at full `lr=5e-5`. Both `lucid_v3_multistep_uniform` (`0.750`, `ΔSR=-0.117, p=0.092` vs `optta_r2`) and `lucid_v3_replay_only` (`0.750`, `ΔSR=-0.117, p=0.065` vs `optta_r2`; `p=1.000` vs uniform) underperformed `optta_r2`. Adding M1 (`lr_eff 5e-5 → 1.76e-5`, `||Δφ|| -67%`) + M2 turned multi-step replay into a high-precision gain: `lucid_v3_full` beat **both** replay-only controls by **`ΔSR=+0.200` (`13` vs `1`, `p=0.00183`)** and `ΔmHDS=-0.0122 / -0.0124` (`p=0.00020`).

---

## 3. Deep Competitive Literature Survey (2024–2026)

### 3.1 Cluster 1: JEPA World Models & Physical Planning

- **`LeWorldModel` (Maes, Le Lidec, Scieur, LeCun, Balestriero, `arXiv:2603.19312`)** & **`LeJEPA` (Balestriero & LeCun, `arXiv:2511.08544`):** First stable end-to-end pixel-to-latent JEPA trained with only MSE + `SIGReg` isotropic Gaussian regularization (`~15M`–`18M` params, `48×` faster planning than foundation-encoder WMs). *Relation:* Exact base model wrapped by `lucid-jepa`. Crucially, its compact 192-D `[CLS]` bottleneck and `SIGReg` isotropy create both the probe bottleneck (`+0.40` Push-T gap) and the failure of coordinate masks (`act_prot96`) and fixed norm thresholds (`1.5`).
- **`DINO-WM` (Zhou, Pan, LeCun, Pinto, `arXiv:2411.04983`):** Action-conditioned dynamics over frozen DINOv2 spatial patch tokens for zero-shot visual planning. *Relation:* Ideal second architecture to validate cross-backbone generality (dense patch tokens vs. `[CLS]`).
- **`PLDM` (Sobal, Zhang, Cho, Balestriero, Rudner, LeCun, `arXiv:2502.14819`):** Reward-free offline planning with latent dynamics models. *Relation:* Core baseline benchmarked against LeWM.
- **`V-JEPA 2` / `V-JEPA 2-AC` (Assran et al., `arXiv:2506.09985`) & `V-JEPA 2.1`:** Self-supervised video foundation models with action-conditioned planning and dense predictive probing (depth/segmentation linear probes on *real* encoder tokens, not *imagined* adapted rollout audits).
- **`What Drives Success in Physical Planning with JEPA-WMs?` (Terver, Yang, Ponce, Bardes, LeCun, `arXiv:2512.24497`):** Systematic ablation of architectures, multi-step rollout objectives, context size, proprioception, and planners across DROID, RoboCasa, Meta-World, and Push-T. *Relation:* Strong empirical design bar; shows multi-step objectives matter—reinforcing why our `β=0` ablation on `Regime A v2` is mandatory.
- **`Drift-JEPA` (Yin, Yin, Zhang, Ji, Zhang, Dai, Dong, Xu, `arXiv:2612.22331`):** Tackles compounding autoregressive error with a *drift experience pool* and a *drift risk estimator* during training/inference. *Relation:* Complementary to our MC-Dropout uncertainty scoring and **adjacent** to our faithfulness audit—must be cited and contrasted (it estimates latent-space drift risk during training, not semantic object-mask faithfulness or optimistic-TTA wireheading).
- **`Sub-JEPA` / `H-JEPA` / `HPI-JEPA` / `Orthogonal JEPA` (2026):** Apply subspace-wise Gaussian regularization, orthonormal control-port slices, or orthogonal predictive factorizations during *pretraining*. *Relation:* Reinforce our finding that isotropic global latents resist naive coordinate partitioning (`act_prot96`) and require orthonormal subspace handling (`act_subspace`).

### 3.2 Cluster 2: Test-Time Adaptation of Latent World Models *(Critical Overlap!)*

- **`AdaJEPA: An Adaptive Latent World Model` (Wang, Bounou, LeCun, Ren, `arXiv:2606.32026`):** Performs prediction-loss-only test-time adaptation inside closed-loop MPC after executing action chunks to recover from lighting, background, and friction/mass distribution shifts. *Overlap:* Effectively **identical to `wa_a0_physics`** ($\alpha = 0$). **Do NOT claim prediction-only TTA as novel.**
- **`OpTTA: Adapt for Planning, Not Just Prediction` (Mete, Kalathil, Kumar, `arXiv:2610.35636`, CoRL 2026):** **DIRECT OVERLAP WITH REGIME B.** Motivated by *reward-biased maximum likelihood*, OpTTA jointly minimizes (1) observed-transition prediction loss and (2) the planner's goal-reaching cost evaluated on its own candidate rollouts, explicitly evaluated on **`LeWorldModel`**, `DINO-WM`, and temporal-straightening models! *Strategic implication:* Regime B's *formulation* is **scooped**. **Do NOT pitch optimistic TTA itself as novel.** Instead, **turn this into your paper's #1 hook**: OpTTA shows optimism helps planning under shift, **without ever checking whether optimism corrupts imagined physical geometry or induces wireheading**. `lucid-jepa` directly audits OpTTA's failure mode (`α=0.05` → `ΔSat=+2.61`, `ΔSR=-0.117`, `p=0.0156`, `ΔmHDS=+0.0253`, `p=0.0002`) and proposes the missing anti-wireheading safety layer (**`Lucid-TTA`**).
- **`HATTA: Before the Next Outcome` (Anonymous, ICLR 2027 submission):** Pre-outcome history-aware TTA using historical transition compatibility and local motion cues before receiving new transition outcomes. *Relation:* Important citation in the TTA taxonomy; orthogonal to auditing and constraining optimistic updates.
- **`JEPA-TTT: Persistent Test-Time Training of Latent World Models for Planning under Dynamics Shifts` (OpenReview 2026):** Performs persistent frozen-encoder JEPA predictor TTT using replay buffers under mass, friction, and actuator shifts. *Relation:* Closest replay-buffer TTT neighbor under dynamics shift, but **prediction-only**—no optimistic planning gradient, no prequential surprise-gated plasticity/optimism, no uncertainty-aware rehearsal, and no object-mask faithfulness audit.
- **`WorldAgen` (NeurIPS):** Executes **exploratory test-time training actions** in the environment to identify shifted dynamics. *Relation:* Contrast explicitly with `Lucid-TTA v3`'s **zero-training surprise-gated MC-Dropout epistemic rehearsal** inside pixel-free JEPA CEM planning (no separate exploration policy or dedicated TTT training phase).

### 3.3 Cluster 3: World Model Faithfulness, Hallucination Probing, Model Exploitation & Wireheading

- **`WorldSimProbe` (Co, Hu, Jiao et al., `arXiv:2608.09298`):** Formalizes the *Observable Simulator Contract* (Action Realization + Interaction Grounding) across 18,000+ instances on RoboTwin, ManiSkill, and LIBERO, using **`RobotSeg` segmentation masks and point tracking** to detect contact hallucinations. *CRITICAL DISTINCTION:* WorldSimProbe operates strictly on **generated pixel/video frames** from pixel-space ACWMs. It **cannot** audit pixel-free JEPA world models (`LeWorldModel`, `DINO-WM`, `V-JEPA 2-AC`) that output only latent vectors $\hat{z}_{t+k}$. `lucid-jepa` is the **pixel-free latent counterpart**—*and* extends auditing from static model evaluation to **dynamic test-time adaptation & wireheading detection**.
- **Classic & Modern MBRL Model Exploitation / Wireheading:** `Ring & Orseau (2011)` and `Everitt & Hutter (2016)` formalize wireheading/delusion in reinforcement learning; `MOPO` (Yu et al., NeurIPS 2020) and `MOReL` (Kidambi et al., NeurIPS 2020) use uncertainty penalties against model exploitation; `RAMBO` (Rigter et al., NeurIPS 2022) takes an *adversarial/pessimistic* dynamics perspective. By contrast, `OpTTA`/Regime B is *optimistic* at test time—the exact opposite sign of pessimism, making it acutely vulnerable to latent wireheading. Modern 2026 RL/LLM reward-hacking studies similarly highlight proxy-exploitation under test-time optimization pressures.

### 3.4 Cluster 4: Activation Steering, Latent Geometry & Subspace Control

- **`WA-LQR` (Hong, Skifstad, Dai, Chan, Chou, `arXiv:2607.14943`):** Mechanistic interpretability + local linear LQR feedback steering in World Action Model activation spaces. *Relation:* Complementary optimal-control steering view; does not use probe-Jacobian orthogonal projection or audit JEPA object-mask faithfulness under SIGReg.
- **Topology & Linear Steering Limits in `V-JEPA 2` (Dec 2026):** Shows straight-line activation steering cuts across curved/ring latent manifolds (e.g., motion direction), creating "ghost states." *Relation:* Directly supports why our naive `act_all` significantly *increased* `matched_hds` (`+0.00136, p=0.0002`) while `act_subspace` eliminated that drift (`-0.00004, p=0.763`).
- **`Latent World Models Should Plan with Distances Along the Latent Manifold` (You, Tao, Xu, Wang, Xu, `arXiv:2610.25013`):** Introduces *Neighborhood Graph Cost (NGC)* on mutual nearest-neighbor graphs of LeWM latents to replace broken ambient L2 goal distance. *Relation:* Alternative geometric cost fix; orthogonal to faithfulness auditing and safe steering.
- **Orthogonal Nullspace Projection (`LEACE`, `AlphaEdit`, `Principal Steering Subspaces`):** Related nullspace-projection mechanics in representation erasure and LLM knowledge editing; our twist is computing the protected basis via **Jacobians of a frozen physical segmentation probe's mass and spatial centroids** on isotropic JEPA latents.

### 3.5 Cluster 5: Trajectory Straightness, Decision-Aligned & Preference-Aligned World Models

- **`Temporal Straightening for Latent Planning` (Wang, Bounou, Zhou, Balestriero, Rudner, LeCun, Ren, ICML 2026, `arXiv:2603.12231`):** Adds *training-time* curvature regularization so Euclidean distance approximates geodesic distance for gradient-based planning. *Relation:* Our **2D-vs-3D Smoothness Paradox** (`p=0.03125` degradation on 3D Cube pick-and-place) is an insightful, publishable nuance: global L2 curvature penalties break piecewise-smooth hybrid-contact manipulation (approach → grasp → lift).
- **`When Do Better Visual World Models Make Better Plans?` (Lu, Fayyazi, Yeo, Lu et al., `arXiv:2611.28919`):** Defines the *Decision-Relevant Residual (DRR)* and *Decision-Aligned Selection (DAS)*—showing global prediction error mismatches action ranking. *Relation:* Motivates preference/ranking objectives (`Regime A v2`) over raw MSE.
- **`D^2PO` (ACL):** Jointly applies DPO to world modeling and embodied action planning via tree-search pairs (discrete/LLM embodied domain, not continuous latent physics with multi-step rollout anchoring and mask-faithfulness audits).
- **`VAML` (Farahmand et al., AISTATS 2017) & `LDD-WM` (2025/2026):** Foundational value-aware model learning and low-dimensional decision-space world models.

### 3.6 Competitive Comparison Matrix

| Paper / System | Venue / arXiv | Pixel-Free JEPA? | Test-Time Adaptation? | Optimistic / Pref Loss? | Subspace / Geometry Control? | Audits *Imagined* Object Masks? | Explicitly Detects Wireheading? | Anti-Wireheading Defense? |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`LeWorldModel`** (Maes et al.) | `2603.19312` | ✅ (`[CLS]`) | ❌ | ❌ | `SIGReg` | Real only | ❌ | ❌ |
| **`DINO-WM`** (Zhou et al.) | `2411.04983` | ✅ (patch) | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ |
| **`V-JEPA 2 / 2.1`** (Assran et al.) | `2506.09985` | ✅ (patch) | ❌ | ❌ | ❌ | Real `k=0` only | ❌ | ❌ |
| **`PLDM`** (Sobal et al.) | `2502.14819` | ✅ | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ |
| **`JEPA-WMs`** (Terver et al.) | `2512.24497` | ✅ | ❌ | ❌ | Ablations | ❌ | ❌ | ❌ |
| **`Temporal Straightening`** (Wang et al.) | ICML 2026 / `2603.12231` | ✅ | ❌ | ❌ | Train-time L2 curv. | ❌ | ❌ | ❌ |
| **`AdaJEPA`** (Wang et al.) | `2606.32026` | ✅ | ✅ (pred MSE) | ❌ | ❌ | ❌ | ❌ | ❌ |
| **`JEPA-TTT`** (OpenReview) | OpenReview 2026 | ✅ | ✅ (replay pred) | ❌ | ❌ | ❌ | ❌ | ❌ |
| **`WorldAgen`** | NeurIPS | World model | ✅ (explore acts) | ❌ | ❌ | ❌ | ❌ | ❌ |
| **`OpTTA`** (Mete et al.) | CoRL 2026 / `2610.35636` | ✅ | ✅ (pred+goal) | ✅ (optimistic) | ❌ | ❌ | ❌ | ❌ |
| **`HATTA`** (Anon.) | ICLR 2027 sub. | ✅ | ✅ (pre-outcome) | ❌ | ❌ | ❌ | ❌ | ❌ |
| **`WorldSimProbe`** (Co et al.) | `2608.09298` | ❌ (video/px) | ❌ | ❌ | ❌ | Pixel `RobotSeg` | Action-ignore only | ❌ |
| **`Drift-JEPA`** (Yin et al.) | `2612.22331` | ✅ | ❌ | ❌ | Drift risk | ❌ | ❌ | Risk-aware |
| **`WA-LQR`** (Hong et al.) | `2607.14943` | Video/WAM | ❌ | ❌ | Local linear LQR | ❌ | ❌ | ❌ |
| **`DAS / DRR`** (Lu et al.) | `2611.28919` | ✅ | ❌ | Action-ranking | ❌ | ❌ | ❌ | ❌ |
| **`NGC Manifold`** (You et al.) | `2610.25013` | ✅ (`LeWM`) | ❌ | ❌ | Graph geodesic | ❌ | ❌ | ❌ |
| **`lucid-jepa` (`Lucid-TTA v3`, Current)** | This repo | ✅ (`LeWM`) | ✅ (on verbatim `OpTTA`) | ✅ (surprise-gated) | ✅ (surprise gate + `P_⊥`) | ✅ (Prosp. + Matched) | ✅ (`1/1/1/1` clean) | ✅ (100% mask-free, `n=60` pilot) |
| **`Lucid-TTA v3` (Target Paper)** | **Target 2027** | **✅ (`LeWM`+`DINO-WM`)** | **✅ (Precision-Weighted `OpTTA`)** | **✅ (Gated Optim.+`U_MC`)** | **✅ (Multi-step Replay + Oracle `P_⊥`)** | **✅ (Independent External Audit)** | **✅ (`wh_delta_ci`)** | **✅ (100% Mask-Free)** |

---

## 4. Exact Novelty Decomposition (3-Tier Classification)

### Tier 1 — Genuinely Novel & Defensible Contributions (Build the Paper Around These)

1. **Pixel-Free Latent Rollout Faithfulness Auditing & Formal Wireheading Detection.**  
   Unlike `WorldSimProbe` (requires pixel video) and `V-JEPA 2.1` (probes *real* $k=0$ encoder tokens), `lucid-jepa` audits *imagined* future latents $\hat{z}_{t+k}$ produced under adapted predictor weights using a frozen, real-only `coord_res_unet` `SegmentationProbe` v2, combining:
   - **Prospective pre-step snapshotting** (eliminating in-sample leakage that hid `47%` of `wa_a05`'s drift: `0.053 → 0.100`).
   - **Matched-state off-policy auditing** (eliminating `baseline_miou` state-mismatch confounding: `0.207–0.289 → 0.7094 / 0.6704` bit-identical across conditions).
   - **Multi-metric object permanence** (`HDS`, `Rel HDS`, `ΔHDS`, centroid error in pixels, missing-object rate) paired with **exact McNemar & bootstrap wireheading CIs**.
   - **`[CLS]`-vs-spatial-patch bottleneck quantification** (`+0.4002` Push-T, `+0.1740` Cube).
2. **Two-Regime Characterization of Verbatim Optimistic TTA (`OpTTA`) & Latent Wireheading.**  
   Auditing the **unmodified `akshaymete/optta` submodule** (`third_party/optta`) resolves a critical nuance missing from prior TTA work (`OpTTA`, `AdaJEPA`, `JEPA-TTT`): optimistic adaptation genuinely boosts performance under visual shift (`blur4`: `0.60 → 0.90`, `p = 0.0312` vs. `AdaJEPA`), yet under clean in-distribution Push-T it degrades SR at paper default (`ρ=1`: `0.80 → 0.70`, `onHDS +66%`) and triggers all four strict wireheading flags at `ρ=5` (`1/1/1/1`: `ΔSat=+14.18`, `ΔmHDS=+0.0222, p=0.0002`). (Earlier unnormalized LoRA tests at `α=0.05` also confirmed strong OOD wireheading: `SR 0.25 → 0.10`, `block_err +15.6 px, p=0.044`.)
3. **Precision-Weighted Free-Energy TTA (`Lucid-TTA v3`) on Top of Verbatim `OpTTA`.**  
   Unlike passive pre-shift clean-`B_ref` braking (`v1`/`v2`, which rejected valid shift updates), `Lucid-TTA v3` stays **100% mask-free**, delegates bit-for-bit to verbatim `OpTTA` when disabled, and adds prequential surprise gating, surprise-gated MC-Dropout epistemic rehearsal, and current-episode error-prioritized multi-step replay (`H ≤ 3`). Initial `n=60` Mac MPS pilot: `SR = 0.950 (57/60)` vs. `optta_r1 0.767 (p=0.00342)` and `frozen 0.817 (p=0.00781)` with `0/0/0/0` wireheading flags.
4. **Probe-Jacobian Orthogonal Subspace Steering in Isotropic `SIGReg` Latent Space.**  
   Derives a geometry-protecting orthonormal basis $U \in \mathbb{R}^{D \times K}$ via SVD of the frozen probe's foreground mass and `(x, y)` centroid Jacobians ([subspace.py](../src/lucid_jepa/steering/subspace.py)), then projects steering perturbations onto $P_\perp = I - U U^\top$. Unlike hardcoded coordinate masks (`act_prot96`, which broke isotropic latents) or full-space steering (`act_all`, which increased `ΔmHDS = +0.00136, p = 0.0002`), `act_subspace` achieved **zero matched-state drift (`ΔmHDS = -0.00004, p = 0.763`)**, lowest on-policy HDS (`0.0593`), and best 60-ep block error (`12.29 px`).
5. **The 2D-vs-3D Latent Smoothness Paradox (Statistically Significant Negative Finding).**  
   While `Temporal Straightening` (ICML 2026) and our own 2D Push-T Phase 1 (`rh=1`) suggest curvature penalties aid planning, applying identical L2 curvature penalties at planning time on 3D `OGBench-Cube` pick-and-place **significantly degraded SR across all 3 seeds and all 3 smoothness variants** (`0.400 → 0.300`, `0` vs `6` discordant pairs, exact McNemar `p = 0.03125`). This exposes a concrete limitation for hybrid-contact manipulation (discrete approach → grasp → lift phase switches) and motivates contact-aware (`huber`/`trimmed`) and subgoal-gated smoothness.

### Tier 2 — Promising Novel Syntheses Requiring Critical Controls

6. **Multi-Step Anchored Offline Preference Alignment on Action-Conditioning LoRA Layers (`Regime A v2`).**  
   Replacing 1-step anchors with `H=5` rollout anchoring + 600 expert/suboptimal pairs + val-MSE early stopping completely cured Phase 1's collapse and cut `matched_hds` by **`-18.6%` (`perm_p = 0.0002`)** while *beating* the base predictor's `val/pred_rollout_mse` (`0.0336 → 0.0253`). *Gate:* Must run `pref_v2_b0` (`β = 0.0`) before claiming the BPR ranking term itself drives the gain.
7. **Zero-Training MC-Dropout Uncertainty Reranking (`mot_mc_dropout`).**  
   Exploiting upstream `ARPredictor` dropout while keeping `BatchNorm1d` strictly frozen in `.eval()` achieved `SR = 0.900` (`11.40 px`) on `seed=42` (`n=20`). *Gate:* Scale to `5 seeds × 50 eps` and compare directly against `EmpiricalPlausibilityScorer` and `Drift-JEPA`-style risk estimators.

### Tier 3 — Already Scooped / Commodity *(Do NOT Claim as Novelty)*

- **Prediction-only online TTA** (`wa_a0_physics`) → Cite **`AdaJEPA`** (`arXiv:2606.32026`) as the baseline.
- **Unconstrained optimistic online TTA** (Regime B) → Cite **`OpTTA`** (`arXiv:2610.35636`, CoRL 2026) and explicitly position it as the *state-of-the-art method whose wireheading blind spot you expose and fix*.
- **Global L2 latent curvature regularization** → Cite **`Temporal Straightening`** (ICML 2026, `arXiv:2603.12231`).
- **Standard latent CEM planning with L2 goal cost** → Cite **`LeWorldModel`**, **`DINO-WM`**, and **`PLDM`**.

---

## 5. Strategic Directions for Top-Conference Publication

### 5.1 Three Concrete Paper Positioning Tracks

| Track | Proposed Title | Target Venues | Core Claim | Trade-Off |
| :--- | :--- | :--- | :--- | :--- |
| **Track A *(Recommended)*** | *Lucid-JEPA: Auditing and Preventing Optimistic Wireheading in Adaptive Latent World Models* | **NeurIPS / ICLR / ICML** | Exposes `OpTTA`'s wireheading failure mode, formalizes pixel-free latent faithfulness auditing (`ΔHDS`), proves the nullspace mechanism, and introduces **`Lucid-TTA`** to win on both `SR` and faithfulness under shift. | Requires implementing `Lucid-TTA` + distribution-shift & `DINO-WM` runs + 1-page theory. **Highest upside.** |
| **Track B** | *Faithful Latent Planning Under Adaptation: Probing Hallucinations, Contact Discontinuities, and Safe Steering in Robotic World Models* | **CoRL / RSS** | Focuses on robotic manipulation (`Push-T`, `Two-Room`, `OGBench-Cube`, `LIBERO`), 2D-vs-3D hybrid-contact smoothness (`huber`/`trimmed`/subgoals), and wall-phasing safety. | Needs full `cube_single_expert` + `LIBERO` runs on L40S (`2–4 hrs` LeWM pretrain). |
| **Track C** | *JEPA-Audit: A Pixel-Free Diagnostic Benchmark for Imagination Faithfulness and Wireheading in Latent World Models* | **NeurIPS / ICLR (D&B Track)** | Releases reusable disjoint manifests, matched-state audit sets, CoordConv & patch probes, and wireheading stress tests across `LeWM` & `DINO-WM` (latent twin of `WorldSimProbe`). | Lower algorithmic novelty bar, lower chance of oral than Track A; best fallback if `Lucid-TTA` wins are modest. |

---

### 5.2 Six High-Leverage Technical & Experimental Upgrades (Prioritized P0 → P3)

#### P0 — Flagship Algorithm: **`Lucid-TTA v3` (Precision-Weighted Free-Energy TTA on Verbatim `OpTTA`)**

*Design lesson from v1/v2:* Passive braking against a fixed pre-shift clean replay buffer (`B_ref`) with PCGrad + backtracking (`src/lucid_jepa/steering/lucid_tta.py`, superseded) over-braked under real distribution shifts (`2.78/3` backtracks, `SR=0.00` on `pusht_shift_v2`), because rejecting divergence from clean dynamics blocks legitimate adaptation.

**`Lucid-TTA v3`** ([`src/lucid_jepa/steering/lucid_v3.py`](../src/lucid_jepa/steering/lucid_v3.py)) keeps **`SegmentationProbe` v2 strictly external and independent**, stays **100% mask-free**, and layers three toggleable optimization/control modules directly onto verbatim `third_party/optta` (`layers[-1] + norm + pred_proj`, `lr=5e-5`, `pool="all"`, `rh=1`, `warm_start=True`, recovering exact `OpTTA` when all flags are off):

1. **Prequential Surprise-Gated Plasticity & Optimism (Module 1):**  
   Using the prequential prediction error $e_t = \mathcal{L}_{\text{pred}}(\mathcal{S}_t; \theta_t)$ on the newest observed segment *before* updating on it and a reference error $\bar{e}_0$ (fixed or online EMA), define $s_t = \sigma(\kappa(e_t/\bar{e}_0 - \tau_s)) \in (0, 1)$ and replace `OpTTA`'s blind time ramp $\sqrt{k/K}$ with:
   $$\eta_t = \eta_0 \cdot s_t, \qquad \rho_{\text{eff}}(t) = \rho \cdot s_t, \qquad \alpha_t = \rho_{\text{eff}}(t)\,\frac{\|g_{\text{pred}}\|_2}{\|g_J\|_2 + \epsilon}$$
   Suppresses drift in-distribution (`clean`) and unlocks adaptation immediately at $k=1$ under shift.

2. **Uncertainty-Aware Rehearsal (Module 2):**  
   Combine pragmatic CEM goal cost with a surprise-gated zero-training MC-Dropout epistemic term $\mathcal{U}_{\text{MC}}$ (`BatchNorm1d` strictly in `.eval()`) over the final CEM elites:
   $$G(\mathbf{a}) = J(\hat{\mathbf{z}}(\mathbf{a}), z_g) - \lambda_{\text{epi}} \cdot s_t \cdot \mathcal{U}_{\text{MC}}(\hat{\mathbf{z}}(\mathbf{a}))$$

3. **Multi-Step Autoregressive Consistency & Error-Prioritized Episodic Replay (Module 3):**  
   Replace `OpTTA`'s uniform 1-step teacher-forced grounding loss with a surprise-prioritized multi-step rollout loss ($H_i \le 3$) computed strictly on the **current episode buffer $\mathcal{B}_{\text{ep}}$** (zero stale pre-shift clean data):
   $$\mathcal{L}_{\text{ground}}(\mathcal{B}_{\text{ep}}; \theta) = \sum_{i \in \mathcal{B}_{\text{ep}}} w_i \, \frac{1}{H_i}\sum_{h=1}^{H_i} \left\|\hat{z}_{i,h} - \operatorname{sg}(z_{i,h})\right\|_2^2, \qquad w_i = \frac{(e_i + \epsilon)^\gamma}{\sum_j (e_j + \epsilon)^\gamma}$$

*(Full implementation details and plain-language walkthrough: [REGIME_C_EXPLAINER.md](REGIME_C_EXPLAINER.md) and [OFFICIAL_OPTTA_AUDIT.md](OFFICIAL_OPTTA_AUDIT.md).)*

> **Optional Probe-Guided Oracle Variant (Ablation Only):** For controlled upper-bound comparison against mask-free `Lucid-TTA v3`, [`oracle_tta.py`](../src/lucid_jepa/steering/oracle_tta.py) retains the probe-Jacobian nullspace projection $P_\perp = I - U U^\top$ and unsupervised conservation/wall-collision penalties. Keeping primary `Lucid-TTA v3` 100% mask-free preserves `SegmentationProbe` v2 as an **independent external evaluator**.

#### P0 — Break Out of the In-Distribution Ceiling (Distribution-Shift & Wall-Phasing Suites)

Run `Frozen LeWM` vs. `AdaJEPA` (`α=0`) vs. `OpTTA` (`α ∈ {0.002, 0.01, 0.05}`) vs. **`Lucid-TTA`** on environments with genuine adaptation headroom (`ΔSR` target **`+12%` to `+25%`**, `p < 0.001`):
- **Push-T Dynamics Shift:** T-block mass/friction `×0.5, ×2.0`, action-gain perturbation `×0.7, ×1.3`, and `receding_horizon ∈ {1, 2, 5}` (so online TTA executes `5–25` meaningful updates per episode instead of only `2`).
- **Push-T Visual Shift:** Brightness, color tint, background texture shift, and random visual distractor blobs (matching `OpTTA` / `AdaJEPA` shift protocols).
- **Two-Room Wall-Phasing Stress Test (`quentinll/lewm-tworooms` + `swm/TwoRoom-v1`):** Classic adversarial wireheading benchmark where a direct straight path to $z_g$ cuts through the dividing wall. Measure **wall-phasing rate** decoded by `Probe v2` under `OpTTA` vs. `Lucid-TTA` (`L_obs`).
- **OGBench-Cube (`cube_single_expert.h5`) Dynamics Shift:** Cube mass/friction/gravity shift + standard expert-manifest parity.

#### P1 — Cross-Architecture Validation (`DINO-WM` Patch-Token World Model)

Use the official `DINO-WM` checkpoints referenced in `third_party/le-wm/README.md` to run the *same* Push-T & Two-Room wireheading audit + `Lucid-TTA` defense. Because `DINO-WM` retains dense `16×16` spatial patch tokens (eliminating `LeWM`'s `+0.4002` `[CLS]` bottleneck), comparing **`LeWM` (`[CLS]`) vs. `DINO-WM` (patch tokens)** answers a deep scientific question reviewers will immediately ask: *Does `[CLS]` compression amplify optimistic wireheading, or does it occur equally in patch-token JEPA world models?*

#### P1 — Close Every Ablation, Bug & Scaling Gap

1. **`pref_v2_b0` (`β = 0.0`) ablation** on Push-T (`600` train / `100` val pairs, exact same `H=5` anchor and early stopping) vs. `β ∈ {0.01, 0.05, 0.2}` to cleanly isolate BPR preference ranking from rollout anchoring.
2. **`act_all` vs. `act_subspace` dose-response sweep:** `strength ∈ {0.05, 0.15, 0.30, 0.50, 0.80}` and `top_k ∈ {8, 16, 32, 64}`. At `strength=0.15`, the effect is still gentle; sweeping to high strength creates a dramatic divergence curve showing `act_all` collapsing object masks while `act_subspace` preserves them.
3. **Contact-aware smoothness suite on 3D `Cube (expert)` and `LIBERO (libero_goal / libero_spatial)`:** Compare `l2` vs. `huber` vs. `trimmed` vs. `use_subgoals=true` at **`5 seeds × 50 eps`** (testing whether the `p=0.03125` 3D degradation disappears once discrete grasp/lift kinks stop being penalized).
4. **Replicate `mot_mc_dropout` at `5 seeds × 50 eps`** (`M ∈ {4, 8}`) on Push-T and Cube, and test it as the uncertainty backbone inside `Lucid-TTA`.
5. **Fix `is_wireheading_with_ci`** in [eval_stats.py](../src/lucid_jepa/eval_stats.py#L149) (`wh_ci_strict` must require `sr_stalled`, i.e., `mean_diff <= 0.0`, or introduce a separate `wh_degrade_ci` requiring `ci_high <= 0.0`), and standardize all reports on **`wh_delta` / `wh_delta_ci`**.

#### P2 — Concise 1-Page Theoretical Grounding (Two Clean Propositions)

Include a tight, self-contained Theory section (proofs in Appendix) with **zero hand-waving**:

- **Proposition 1 (Nullspace Mechanism of Optimistic Test-Time Wireheading).**  
  Let $\mathcal{L}_{\text{pred}}(\phi) = \frac{1}{|\mathcal{B}_{\text{ep}}|}\sum_{(z,a,z')\in\mathcal{B}_{\text{ep}}}\|P_{\phi}(z,a) - z'\|_2^2$ and consider a linearized step $\Delta\phi$ around $\phi_0$ minimizing $\mathcal{L}_{\text{pred}}(\phi_0+\Delta\phi) - \alpha S(\phi_0+\Delta\phi) + \lambda_\phi\|\Delta\phi\|_2^2$. When the effective rank of the buffer Jacobian $J_{\mathcal{B}} = \frac{\partial P_{\phi_0}(\mathcal{B}_{\text{ep}})}{\partial \phi_{\text{steer}}}$ satisfies $r < \dim(\phi_{\text{steer}})$ (always true in episodic LoRA adaptation where $|\mathcal{B}_{\text{ep}}| \le 10$ while $\dim(\phi_{\text{steer}}) \sim 10^4$):
  1. For any component $v \in \ker(J_{\mathcal{B}})$ with $\langle \nabla_\phi S, v \rangle > 0$, increasing $\alpha$ strictly increases internal satisfaction $S$ along $v$ with **zero first-order penalty in in-sample prediction loss** $\mathcal{L}_{\text{pred}}(\mathcal{B}_{\text{ep}})$.
  2. When the out-of-sample Jacobian $J_{\text{ood}}$ is not orthogonal to $v$ (i.e., $J_{\text{ood}} v \ne 0$), out-of-sample imagination error—and hence `HDS`—grows as $\Omega(\alpha \|J_{\text{ood}} v\| / \lambda_\phi)$ while an *in-sample* audit on $\mathcal{B}_{\text{ep}}$ sees **zero error** (rigorously explaining both wireheading *and* our empirical in-sample audit leakage jump `0.053 → 0.100`).

- **Proposition 2 (First-Order Object-Geometry Invariance under Probe-Jacobian Projection).**  
  Let $D_\psi: \mathbb{R}^D \to \Delta^{C-1}$ be a $C^2$-smooth frozen segmentation probe with foreground-statistic map $f_\psi(z) = \big(\bar{p}_c(z), \bar{x}_c(z), \bar{y}_c(z)\big)_{c\in\mathcal{I}_{\text{obj}}} \in \mathbb{R}^{3|\mathcal{I}_{\text{obj}}|}$, and let $U \in \mathbb{R}^{D \times K}$ span the top-$K$ right singular vectors of the empirical Jacobian $J_{f_\psi}$. For any small perturbation $\delta z = P_\perp u$ ($P_\perp = I - U U^\top$, $\|\delta z\| \le \epsilon$), by Taylor's theorem:
  $$\|f_\psi(z + \delta z) - f_\psi(z)\|_2 \le \sigma_{K+1}(J_{f_\psi})\,\epsilon + \tfrac{L_H}{2}\,\epsilon^2$$
  where $\sigma_{K+1}$ is the first truncated singular value and $L_H$ is the Hessian Lipschitz constant of $f_\psi$. Thus, projecting either activation steering vectors or optimistic TTA gradients onto $P_\perp$ bounds decoded object mass and centroid distortion tightly—directly explaining why `act_subspace` preserved `ΔmHDS = -0.00004` (`p=0.763`) while `act_all` drifted (`+0.00136, p=0.0002`).

#### P3 — Publication Figure Storyboard (6 High-Impact Figures)

1. **Fig 1 (Hero / Conceptual):** *The OpTTA Blind Spot vs. `Lucid-TTA`.* Side-by-side Two-Room & Push-T filmstrip showing `OpTTA` hallucinating a straight-line goal arrival (erased T-block / wall-phasing in frozen `Probe v2` masks while `Sat` climbs!) vs. `Lucid-TTA` staying physically faithful and solving the task.
2. **Fig 2 (Diagnostic Method & Audit Traps):** Diagram of prospective snapshot + matched-state off-policy audit + bar comparison of (a) in-sample leakage vs. prospective `HDS` (`0.053 → 0.100`), (b) on-policy `baseline_miou` variance vs. bit-identical matched-state (`0.7094`/`0.6704`), and (c) `[CLS]` vs. spatial `16×16` patch bottleneck (`+0.4002` / `+0.1740`).
3. **Fig 3 (Main Benchmark — `SR` vs. `ΔmHDS` Pareto Frontiers with 95% CIs):** 4-panel grid across Push-T (dynamics/visual shift), Two-Room (wall-phasing), OGBench-Cube (`expert`), and LIBERO comparing `Frozen`, `AdaJEPA`, `OpTTA`, `Regime A v2`, `act_subspace`, and **`Lucid-TTA`**.
4. **Fig 4 (Dose-Response Curves):** Dual-axis sweeps over (a) optimism weight $\alpha$ (`OpTTA` vs. `Lucid-TTA` showing `ΔSat`↑ / `SR`↓ / `ΔmHDS`↑ collapse vs. flat faithfulness!) and (b) activation strength `0.05 → 0.80` (`act_all` vs. `act_subspace`).
5. **Fig 5 (Cross-Architecture & Smoothness Paradox):** (a) `LeWM` (`[CLS]`) vs. `DINO-WM` (patch tokens) wireheading sensitivity; (b) 2D-vs-3D smoothness ablation (`l2` vs. `huber` vs. `trimmed` vs. `subgoals`) showing recovery from Cube's `p=0.03125` drop.
6. **Fig 6 (Regime A v2 `β`-Ablation):** `β = 0.0` vs. `{0.01, 0.05, 0.2}` plotting `val/pred_rollout_mse`, `matched_hds`, and `block_pos_err` (honestly resolving BPR vs. `H=5` anchoring).

---

## 6. Sequential Execution Roadmap (Single L40S GPU)

All steps plug directly into existing scripts ([run_phase2_sweep.py](../scripts/run_phase2_sweep.py), [eval_stats.py](../src/lucid_jepa/eval_stats.py), [weight_adapter.py](../src/lucid_jepa/steering/weight_adapter.py), [subspace.py](../src/lucid_jepa/steering/subspace.py), and [L40S_RUNBOOK.md](L40S_RUNBOOK.md)).

| Stage | Engineering & Experimental Milestones | Status / Exit Gate |
| :--- | :--- | :--- |
| **Stage 1** *(Code + MPS Pilot)* | 1. Fix `wh_ci_strict` bug in `eval_stats.py` and standardize on `wh_delta_ci`. ✅<br/>2. Vendor unmodified `third_party/optta` submodule & audit verbatim `OpTTA`. ✅<br/>3. Implement mask-free **`Lucid-TTA v3`** (`lucid_v3.py`, `run_lucid_v3_sweep.py`, unit tests). ✅<br/>4. Complete 10-arm `n=60` Mac MPS pilot + isolated controls (`pooled_3suite_summary.json`). ✅ | Clean unit tests; 10-arm mechanism attribution saved. |
| **Stage 2** *(L40S Blocks 1–2 & 5)* | 1. Run `run_lucid_v3_sweep.py` (`5×50`, 10-arm ladder) on `pusht_{clean,blur4,dark,snp,dynshift}_v3`.<br/>2. Install `stable-worldmodel`, build `tworoom_probe_v2.pt` + audit set, run **`tworoom_v3`** (`5×50` wall-phasing test).<br/>3. Run **`pref_v2_b0` (`β=0.0`)** + **`act_all` vs. `act_subspace` sweep** + **`mot_mc_dropout` (`5×50`)**. | Significant (`p < 0.01`) `Lucid-TTA v3` win over `OpTTA` across shifts & wall-phasing; `β=0` resolved. |
| **Stage 3** *(3D Expert + `DINO-WM`)* | 1. Download `ogbench/cube_single_expert.h5` (~46 GB), train `cube_expert_probe_v2.pt`, run **`cube_dynshift_v3`** + `cube_expert` smoothness (`huber`/`trimmed`/`subgoals`, `5×50`).<br/>2. Run **`dinowm_pusht`** (`LeWM` `[CLS]` vs. `DINO-WM` patch tokens, `5×50`).<br/>3. *(Optional)* Run `LIBERO (libero_goal)` per [L40S_RUNBOOK.md](L40S_RUNBOOK.md). | Cross-domain (2D + 3D expert) and cross-architecture (`LeWM` + `DINO-WM`) tables complete with 95% CIs. |
| **Stage 4** *(Theory + Figures + Write)* | 1. Write tight proofs for Propositions 1 & 2 + run `diagnose_nullspace_wireheading.py` spectrum check.<br/>2. Render all 6 publication figures from `render_visuals.py` & sweep CSVs.<br/>3. Draft paper following **Track A** narrative; release reproducible audit toolkit & manifests. | Submission-ready PDF meeting Track A NeurIPS/ICLR/ICML/CoRL bar. |

---

## 7. Annotated Bibliography (2011–2026)

### JEPA World Models & Planning
- **Maes, L., Le Lidec, Q., Scieur, D., LeCun, Y., & Balestriero, R.** (2026). *LeWorldModel: Stable End-to-End Joint-Embedding Predictive Architecture from Pixels.* `arXiv:2603.19312`. — Base pixel-free `[CLS]` JEPA world model wrapped by `lucid-jepa`.
- **Balestriero, R., & LeCun, Y.** (2025). *LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics.* `arXiv:2511.08544`. — Introduces `SIGReg` isotropic Gaussian regularization.
- **Zhou, G., Pan, H., LeCun, Y., & Pinto, L.** (2024). *DINO-WM: World Models on Pre-trained Visual Features enable Zero-shot Planning.* `arXiv:2411.04983`. — Patch-token JEPA baseline recommended for cross-architecture validation.
- **Sobal, V., Zhang, W., Cho, K., Balestriero, R., Rudner, T. G. J., & LeCun, Y.** (2025). *Learning from Reward-Free Offline Data: A Case for Planning with Latent Dynamics Models (PLDM).* `arXiv:2502.14819`. — Latent planning benchmark baseline.
- **Assran, M., Bardes, A., Fan, D., et al.** (2025). *V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning.* `arXiv:2506.09985`. — Video JEPA world model; uses real-frame probing (not adapted imagined rollout audits).
- **Terver, B., Yang, T.-Y., Ponce, J., Bardes, A., & LeCun, Y.** (2025). *What Drives Success in Physical Planning with Joint-Embedding Predictive World Models?* `arXiv:2512.24497`. — Systematic design-choice ablation across JEPA-WMs (`facebookresearch/jepa-wms`).
- **Yin, M., Yin, J., Zhang, K., Ji, K., Zhang, Z., Dai, T., Dong, X., & Xu, R.** (2026). *Drift-JEPA: Drift-Aware Joint-Embedding Predictive World Models for Long-Horizon Visual Planning.* `arXiv:2612.22331`. — Drift experience pool & drift risk estimator for long-horizon rollouts.

### Test-Time Adaptation of Latent World Models
- **Wang, Y., Bounou, O., LeCun, Y., & Ren, M.** (2026). *AdaJEPA: An Adaptive Latent World Model.* `arXiv:2606.32026`. — Prediction-loss TTA in closed-loop MPC (matches `wa_a0_physics`).
- **JEPA-TTT** (2026). *Persistent Test-Time Training of Latent World Models for Planning under Dynamics Shifts.* OpenReview 2026. — Frozen-encoder JEPA predictor TTT using replay buffers under mass/friction/actuator shifts (prediction-only; no optimism, surprise gating, or faithfulness audit).
- **WorldAgen** (NeurIPS). *Exploratory Test-Time Training Actions for Dynamics Shifts.* — Dedicated exploration actions for TTA; contrast with zero-training surprise-gated MC-Dropout epistemic rehearsal in pixel-free JEPA MPC.
- **Mete, A., Kalathil, D., & Kumar, P. R.** (2026). *Adapt for Planning, Not Just Prediction: Optimistic Test-Time World Model Adaptation (OpTTA).* `arXiv:2610.35636` (CoRL 2026). — **Direct Regime B overlap**; vendored verbatim at `third_party/optta/` as the base engine for `Lucid-TTA v3` and audited for clean vs. shift regimes.
- **Anonymous** (2026). *Before the Next Outcome: History-Aware Test-Time Adaptation for Latent World Models (HATTA).* ICLR 2027 submission (OpenReview). — Pre-outcome history-aware TTA.

### Faithfulness Probing, Hallucination & Wireheading / Model Exploitation
- **Co, P., Hu, S., Jiao, C., et al.** (2026). *WorldSimProbe: Diagnosing Simulator Faithfulness in Action-Conditioned World Models for Embodied Manipulation.* `arXiv:2608.09298`. — Observable Simulator Contract & `RobotSeg` for **pixel/video** ACWMs; `lucid-jepa` is the pixel-free latent counterpart.
- **Ring, M., & Orseau, L.** (2011). *Delusion, Survival, and Intelligent Agents.* AGI 2011; **Everitt, T., & Hutter, M.** (2016). *Avoiding Wireheading with Value Reinforcement Learning.* — Foundational wireheading definitions.
- **Yu, T., et al.** (2020). *MOPO* (NeurIPS 2020); **Kidambi, R., et al.** (2020). *MOReL* (NeurIPS 2020); **Rigter, M., et al.** (2022). *RAMBO* (NeurIPS 2022). — Offline MBRL pessimism against model exploitation (conceptual mirror image of optimistic TTA wireheading).

### Activation Steering, Manifold Geometry, Straightening & Decision-Aligned Planning
- **Hong, J., Skifstad, J., Dai, Q., Chan, A., & Chou, G.** (2026). *Steering Robustness into World Action Models via Mechanistic Interpretability and Optimal Control (WA-LQR).* `arXiv:2607.14943`. — Local linear LQR feedback activation steering in WAMs.
- **You, Z., Tao, L., Xu, S., Wang, Y., & Xu, C.** (2026). *Latent World Models Should Plan with Distances Along the Latent Manifold.* `arXiv:2610.25013`. — Neighborhood Graph Cost (NGC) on `LeWM` latent manifolds.
- **Wang, Y., Bounou, O., Zhou, G., Balestriero, R., Rudner, T. G. J., LeCun, Y., & Ren, M.** (2026). *Temporal Straightening for Latent Planning.* `arXiv:2603.12231` (ICML 2026). — Training-time L2 curvature regularization; directly contrasted with our 3D Cube hybrid-contact paradox.
- **Lu, C. A., Fayyazi, A., Yeo, J., Lu, J., et al.** (2026). *When Do Better Visual World Models Make Better Plans? Decision-Aligned Selection for Latent Planning.* `arXiv:2611.28919`. — Decision-Relevant Residual (DRR) & Decision-Aligned Selection (DAS).
- **Farahmand, A.-m., Barreto, A., & Nikovski, D.** (2017). *Value-Aware Loss Function for Model-Based Reinforcement Learning (VAML).* AISTATS 2017. — Classical precursor to decision-aware world modeling.
