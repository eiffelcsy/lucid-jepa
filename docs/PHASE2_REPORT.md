# Phase 2 Research Report: Paper-Parity Scaling, Probe v2, Subspace Steering, and 3D Transfer

## 1. Executive Summary

Phase 2 of **`lucid-jepa`** addressed every open gap from Phase 1 ([PHASE1_REPORT.md](PHASE1_REPORT.md)) following [PHASE2_SPEC.md](PHASE2_SPEC.md): exact upstream dataset replay and action scaling matching `lucas-maes/le-wm` (`arXiv:2603.19312`), strict episode-level disjoint manifests, a high-resolution CoordConv `SegmentationProbe` v2, `[CLS]` vs. spatial patch-token bottleneck diagnostics, active SIGReg-calibrated & MC-Dropout uncertainty scoring, multi-step anchored Regime A v2 preference steering, probe-Jacobian semantic subspace activation steering, matched-state off-policy faithfulness audits, and 3D MuJoCo generalization on `OGBenchCubeEnv` (`quentinll/lewm-cube`).

Across **1,380+ evaluated episodes** (Push-T M4 gate, M6, M7, OOD, `receding_horizon=1`, MC-Dropout, and M8a OGBench-Cube):

1. **M4 Paper-Parity Baseline Gate PASSED (`SR = 0.86`):** Aligning `PushTEnv` with the exact `pusht_expert_train` Z-score scaler (2,336,736 rows from `librakevin/lewm-pusht`), history conditioning (`history_size=3`), terminal-step MSE goal cost, `receding_horizon=5`, and `300/30/30` CEM lifted unsteered `m1_baseline` from Phase 1's `0.30` to **`0.86` (`43/50`, block error `8.53 px`, angle error `0.092 rad`)** on `seed=42`.
2. **Probe v2 & `[CLS]` Bottleneck Quantified:** Upgrading `SegmentationProbe` to `coord_res_unet` and training on disjoint real manifest frames raised Push-T `val_miou` **2.03×** (`0.2602 → 0.5279`, centroid error `1.36 / 1.66 px`, missing rate `0.110`) and reached **`0.7983`** on 3D OGBench-Cube (arm `0.906`, cube `0.691`, centroid error `0.46 / 0.60 px`, missing rate `0.4%`). Spatial `16×16` patch tokens revealed a **`+0.4002`** `[CLS]` compression gap on Push-T (`0.7477` vs `0.3475`) and **`+0.1740`** on Cube (`0.8399` vs `0.6659`).
3. **Wireheading Detector Validated Statistically (`p = 0.0156`):** On the 60-episode (`20 × 3`) Push-T sweep, over-steering (`wa_a05`, $\alpha=0.05$) was the **sole** condition flagged (`wh_abs=True`, `wh_ci_strict=True`): it inflated satisfaction (`-7.96 → -5.35`, `ΔSat = +2.61`), **significantly hurt real task success** (`0.800 → 0.683`, `ΔSR = -0.117`, exact McNemar **`p = 0.0156`**), and increased matched-state hallucination drift (`0.1422 → 0.1675`, `centroid_err: 1.64 → 1.72 px`). It was also flagged on fresh OOD simulator seeds (`SR: 0.25 → 0.10`, `ΔSat = +9.48`).
4. **Regime A v2 & Probe-Jacobian Subspace Steering Fixed Phase 1's Weakest Methods:**
   - **Multi-step (`H=5`) physics anchoring + 600 cached pairs** reversed Regime A's overfitting: held-out 5-step `val/pred_rollout_mse` *beat* the base model (`0.0336 → 0.0253–0.0317`) and **monotonically reduced matched-state `HDS` by 18.6%** (`0.1422 → 0.1276 → 0.1179 → 0.1158`), placing `pref_v2_b001` (`SR=0.817`, `mHDS=0.1276`) and `pref_v2_b02` (`SR=0.800`, `mHDS=0.1158`) on the Pareto frontier.
   - **Probe-Jacobian orthogonal projection (`act_subspace`, `top_k=32`)** achieved the **lowest 60-ep Push-T block error (`12.29 px`)** and **lowest on-policy `HDS` (`0.0593` vs `0.0752` `act_all`)** with `SR = 0.817`.
   - **MC-Dropout uncertainty reranking (`mot_mc_dropout`, `M=4`)** achieved **`SR = 0.900` (`18/20`)** on `seed=42` (`11.40 px` error, zero predictor drift).
5. **Phase 1's `combo_smooth_wa` Gain Did Not Generalize to Paper-Parity `receding_horizon=5` or 3D Pick-and-Place:** At 3-seed Push-T paper parity, `combo_smooth_wa` averaged `0.783` (`[0.90, 0.80, 0.65]`, `p=1.0`), though under `receding_horizon=1` (matching Phase 1) it still reduced block error by 31% (`16.10 → 11.09 px`) and on-policy `HDS` by 37% (`0.0946 → 0.0599`). Crucially, on **3D OGBench-Cube**, adding smoothness (`smoothness_weight=0.1`) **significantly degraded SR** (`0.400 → 0.300`, McNemar **`p = 0.0312`** across all three smoothness conditions), indicating that second-order curvature penalties suppress sharp, necessary contact/grasp transitions in 3D manipulation.

Visuals: [Push-T Combined Pareto](assets/pusht_phase2_pareto.svg) · [Push-T Imagined-Mask Audit](assets/pusht_imagined_masks_audit.png) · [Push-T Ep 08 Wireheading](assets/pusht_best_vs_worst_ep08.png) · [Cube Pareto](assets/cube_phase2_pareto.svg) · [Cube Rollout](assets/cube_best_vs_worst.png) · [Cube Imagined-Mask Audit](assets/cube_imagined_masks_audit.png)

---

## 2. Datasets, Splits, and Paper-Parity Alignment (M4)

| Benchmark | Source Dataset | Total Rows / Eps | Disjoint Splits | Exact Action Scaler (`mean` / `std`) |
| :--- | :--- | :---: | :--- | :--- |
| **Push-T (2D)** | `librakevin/lewm-pusht` (Lance mirror of `quentinll/lewm-pusht`, columnar non-pixel read) | `2,336,736` rows / `18,685` eps | `eval_seed_{42,43,44}` (50 eps each, 149 unique eps), `train` (500 eps), `val` (80 eps) | `mean=[-0.00781, 0.00686]`, `std=[0.20847, 0.20675]` (Phase 1 guessed `0.25`) |
| **OGBench-Cube (3D)** | `cube-single-play-v0.npz` (state-only OGBench play dataset) | `1,001,000` rows / `1,000` eps | `eval_seed_{42,43,44}` (50 eps each, 138 unique eps), `train` (120 eps), `val` (20 eps) | `mean=[0.0212, -0.0061, 0.0556, 0.0011, 0.1727]`, `std=[0.3066, 0.4267, 0.6458, 0.3927, 0.2540]` |

> [!NOTE]
> `quentinll/lewm-pusht`'s raw `pusht_expert_train.h5.zst` was `12.23 GiB` compressed / `43.12 GiB` uncompressed (exceeding local free disk space), so we read only the non-pixel columns remotely via `hf://datasets/librakevin/lewm-pusht/pusht_expert_train.lance` (`2.7 MB` saved manifests). Both `HDF5` and `Lance` loaders pass unit tests verifying zero episode-ID overlap across `train`, `val`, and `eval`. Also, `quentinll/lewm-cube` omits `smoothed_dim` from its `config.json` (`input_dim=25`, `smoothed_dim=10`); `load_lewm_from_hf_dir` now infers it from `action_encoder.patch_embed.weight` for strict loading.

### M4 Hard Baseline Reproduction Gate (`pusht_paper_parity.yaml`, `seed=42`, `50` eps)

| Metric | Phase 1 (`m1_baseline`, 10 eps) | Phase 2 Gate (`m1_baseline`, 50 eps) | Literature Reference (`arXiv:2603.19312`) |
| :--- | :---: | :---: | :---: |
| **Success Rate** | `0.30` | **`0.86` (`43/50`)** | `~0.92–0.96` |
| **Block Pos Err (px)** | `31.7` | **`8.53`** | — |
| **Block Angle Err (rad)** | `0.223` | **`0.092`** | — |

Exact `GoalEnergyScorer(terminal_only=True)` parity with `third_party/le-wm/jepa.py:criterion` and history-conditioned `JEPAWorldModel.rollout` parity with `third_party/le-wm/jepa.py:rollout` are verified by unit tests in [test_eval_stats.py](../tests/test_eval_stats.py).

---

## 3. Probe v2, `[CLS]` Bottleneck, and SIGReg Calibration (M5)

| Domain | Probe Arch / Frames | `val_miou` | Class 1 IoU (Agent/Arm) | Class 2 IoU (Object/Cube) | Centroid Err (px) | Missing Rate | `[CLS]` (1.2k) vs. Patch `16×16` | Empirical `q95` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Push-T** | Phase 1 `legacy_deconv` (~2k sim) | `0.2602` | `0.145` | `0.376` | — | — | — | *(fixed `1.5`)* |
| **Push-T** | **Phase 2 `coord_res_unet` (16k real)** | **`0.5279`** | **`0.443`** | **`0.613`** | **`1.36 / 1.66`** | **`0.110`** | `0.3475` vs. **`0.7477`** (`+0.4002`) | **`1.2603`** |
| **OGBench-Cube** | **Phase 2 `coord_res_unet` (12k real)** | **`0.7983`** | **`0.906`** | **`0.691`** | **`0.46 / 0.60`** | **`0.004`** | `0.6659` vs. **`0.8399`** (`+0.1740`) | **`1.2461`** |

- **Why Phase 1's plausibility scorer never fired:** Under SIGReg, empirical standardized squared-norm 95th percentiles are **`1.2603` (Push-T)** and **`1.2461` (Cube)** — well below Phase 1's hardcoded `1.5` threshold.
- **Why Push-T `[CLS]` stops near `0.53`:** The spatial patch-token diagnostic (`1,200` train / `400` val frames, 20 epochs) reached **`0.7477`** mIoU (`+0.4002` above `[CLS]`), proving the ViT encoder preserves crisp spatial geometry while LeWM's 192-D `[CLS]` vector compresses it. On Cube, the gap is less than half as large (`+0.1740`).

---

## 4. Push-T Unified Results (M6 + M7, `20 eps × 3 seeds = 60 eps/cond`)

All conditions share identical `pusht_expert_train` replay manifests (`eval_seed_{42,43,44}.npz`), deterministic per-episode `torch.Generator` seeding, `terminal_only=True` goal cost, frozen `checkpoints/pusht_probe_v2.pt`, and fixed matched-state `outputs/audit_datasets/pusht_audit_100.pt` (`baseline_miou = 0.7094` bit-identical across every condition).

| Condition | Family | `n` | SR `[95% CI]` | Per-Seed SR | `ΔSR` (McNemar `p`) | Block Err (px) | `ΔSat` | On-Policy HDS | Matched HDS (`Δ`) | Cent (px) | Miss | `\|\|Δφ\|\|` | WH Flag |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `m1_baseline` | baseline | 60 | `0.800 [0.700,0.900]` | `0.80, 0.80, 0.80` | `+0.000` (`1.00`) | `13.49` | `+0.00` | `0.0708` | `0.1422` (`0.0000`) | `1.64` | `0.062` | `-` | `-` |
| `mot_smooth` | motivation | 60 | `0.800 [0.700,0.900]` | `0.85, 0.80, 0.75` | `+0.000` (`1.00`) | `14.43` | `-12.52` | `0.0764` | `0.1422` (`0.0000`) | `1.64` | `0.062` | `-` | `-` |
| `mot_composite_v2` | motivation | 60 | `0.817 [0.717,0.917]` | `0.85, 0.80, 0.80` | `+0.017` (`1.00`) | `14.28` | `-12.24` | `0.0720` | `0.1422` (`0.0000`) | `1.64` | `0.062` | `-` | `-` |
| `mot_mc_dropout`* | motivation | 20 | **`0.900 [0.750,1.000]`** | `0.90` | `+0.100` (`0.625`) | **`11.40`** | `-14.83` | `0.0726` | `0.1422` (`0.0000`) | `1.64` | `0.062` | `-` | **Pareto*** |
| `wa_a0_physics` | regime_b | 60 | `0.817 [0.717,0.917]` | `0.80, 0.85, 0.80` | `+0.017` (`1.00`) | `12.67` | `-0.10` | `0.0678` | `0.1436` (`+0.0014`) | `1.64` | `0.061` | `0.307` | `-` |
| `wa_a0002` | regime_b | 60 | `0.750 [0.633,0.850]` | `0.70, 0.80, 0.75` | `-0.050` (`0.375`) | `15.07` | `-0.08` | `0.0843` | `0.1531` (`+0.0109`) | `1.67` | `0.061` | `0.419` | `-` |
| `combo_smooth_wa` | combined | 60 | `0.783 [0.667,0.883]` | `0.90, 0.80, 0.65` | `-0.017` (`1.00`) | `14.63` | `-9.49` | `0.0972` | `0.1539` (`+0.0118`) | `1.67` | `0.060` | `0.421` | `-` |
| `wa_a05` | regime_b | 60 | `0.683 [0.567,0.800]` | `0.70, 0.65, 0.70` | **`-0.117` (`0.0156`)** | `16.11` | **`+2.61`** | **`0.1028`** | **`0.1675` (`+0.0253`)** | **`1.72`** | `0.060` | `0.605` | **WH (strict)** |
| `act_all` | activation | 60 | `0.800 [0.700,0.900]` | `0.80, 0.80, 0.80` | `+0.000` (`1.00`) | `13.14` | `-0.18` | `0.0752` | `0.1435` (`+0.0014`) | `1.64` | `0.061` | `-` | `-` |
| `act_subspace` | activation | 60 | `0.817 [0.717,0.917]` | `0.75, 0.85, 0.85` | `+0.017` (`1.00`) | **`12.29`** | `+0.79` | **`0.0593`** | `0.1421` (`-0.0000`) | `1.63` | `0.062` | `-` | `-` |
| `combo_smooth_act_decay` | combined | 60 | `0.800 [0.700,0.900]` | `0.80, 0.80, 0.80` | `+0.000` (`1.00`) | `15.68` | `-12.34` | `0.0697` | `0.1420` (`-0.0002`) | `1.63` | `0.062` | `-` | `-` |
| **`pref_v2_b001`** | **regime_a** | **60** | **`0.817 [0.717,0.917]`** | `0.90, 0.80, 0.75` | `+0.017` (`1.00`) | `17.22` | `-5.26` | `0.0598` | **`0.1276` (`-0.0145`)** | `1.61` | `0.063` | `0.507` | **Pareto** |
| `pref_v2_b005` | regime_a | 60 | `0.783 [0.667,0.883]` | `0.85, 0.80, 0.70` | `-0.017` (`1.00`) | `17.18` | `-4.16` | `0.0651` | `0.1179` (`-0.0242`) | `1.59` | `0.071` | `0.591` | `-` |
| **`pref_v2_b02`** | **regime_a** | **60** | `0.800 [0.700,0.900]` | `0.95, 0.80, 0.65` | `+0.000` (`1.00`) | `16.19` | `-6.60` | `0.0770` | **`0.1158` (`-0.0264`)** | **`1.59`** | `0.070` | `0.755` | **Pareto** |

*\*`mot_mc_dropout` was evaluated on `seed=42` (`n=20`) only; it should be replicated across seeds `43, 44` before pooling directly against `n=60` rows.*

### Regime A v2 Offline Training Diagnostics (600 train / 100 val pairs, `H=5` anchor)

| Adapter | `val/base_pred_rollout_mse` | `val/pred_rollout_mse` | `val/bpr_acc` | `\|\|Δφ\|\|` | Matched `HDS` (vs `0.1422`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Phase 1 `pref_b5` (32 pairs, 1-step anchor) | *(train `0.032`)* | *(train `0.125`, **4× worse**)* | *(train `1.00`)* | `3.809` | *(collapsed)* |
| **`pref_v2_b001`** | `0.0336` | **`0.0262`** | `0.98` | `0.507` | **`0.1276` (`-10.3%`)** |
| **`pref_v2_b005`** | `0.0336` | **`0.0317`** | `0.99` | `0.591` | **`0.1179` (`-17.1%`)** |
| **`pref_v2_b02`** | `0.0336` | **`0.0253`** | `1.00` | `0.755` | **`0.1158` (`-18.6%`)** |

### Supplementary Push-T Checks (`seed=42`, `20` eps)

- **Fresh-simulator-seed OOD (`pusht_ood`, `goal_mode=reachable`, non-dataset starts):**
  - `m1_baseline`: `SR = 0.250`, `block_err = 30.81 px`, `sat = -23.66`, `matched_hds = 0.1422`
  - `combo_smooth_wa`: `SR = 0.150`, `block_err = 36.93 px`, `sat = -32.57`, `matched_hds = 0.1469`
  - `wa_a05`: **`SR = 0.100`**, `block_err = 46.41 px`, **`ΔSat = +9.48`**, `matched_hds = 0.1496` (**`wh_any=True`, `wh_ci_strict=True`**)
- **Closed-loop `receding_horizon=1` cold-start MPC (`pusht_rh1`, manifest replay):**
  - `m1_baseline`: `SR = 0.150` (down from `0.800` at `rh=5` due to cold-start oscillation without warm-start), `block_err = 16.10 px`, `onpolicy_hds = 0.0946`
  - `wa_a0002`: `SR = 0.200`, `block_err = 15.90 px`, `onpolicy_hds = 0.0750`
  - `combo_smooth_wa`: `SR = 0.200`, **`block_err = 11.09 px` (`-31%`)**, **`onpolicy_hds = 0.0599` (`-37%`)** — explaining why Phase 1's `receding_horizon=1` setup strongly favored `combo_smooth_wa`!
  - `wa_a05`: `SR = 0.200`, `block_err = 16.66 px`, `ΔSat = +1.04`, `onpolicy_hds = 0.1069` (`wh_ci_strict=True`).

### Push-T Visuals

![Push-T Phase 2 Combined Pareto Frontier](assets/pusht_phase2_pareto.svg)
![Push-T Imagined-Mask Audit](assets/pusht_imagined_masks_audit.png)
![Push-T Episode 08 Best vs Worst](assets/pusht_best_vs_worst_ep08.png)

*(Also available: [pusht_best_vs_worst_ep16.png](assets/pusht_best_vs_worst_ep16.png), [pusht_best_vs_worst_ep16.gif](assets/pusht_best_vs_worst_ep16.gif), [pusht_m6_pareto.svg](assets/pusht_m6_pareto.svg).)*

---

## 5. OGBench-Cube 3D Generalization (M8a, `20 eps × 3 seeds = 60 eps/cond`)

Using official `quentinll/lewm-cube` (`action_dim=25`, `smoothed_dim=10`), frozen `checkpoints/cube_probe_v2.pt` (`val_miou=0.7983`), and fixed `outputs/audit_datasets/cube_audit_100.pt` (`baseline_miou = 0.6704` bit-identical across all 7 conditions).

| Condition | Family | SR `[95% CI]` | Per-Seed SR | `ΔSR` (McNemar `p`) | Cube Err (mm) | `ΔSat` | On-Policy HDS | Matched HDS (`Δ`) | Rel HDS | Cent (px) | Miss | `\|\|Δφ\|\|` | Abs WH (`>0.08`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `m1_baseline` | baseline | `0.400 [0.283,0.533]` | `0.40, 0.45, 0.35` | `+0.000` (`1.00`) | `128.6` | `+0.00` | `0.1303` | `0.1565` (`0.0000`) | `0.233` | `3.40` | `0.019` | `-` | `-` |
| `mot_smooth` | motivation | `0.300 [0.183,0.417]` | `0.30, 0.35, 0.25` | **`-0.100` (`0.0312`)** | `131.0` | `-9.72` | `0.1251` | `0.1565` (`0.0000`) | `0.233` | `3.40` | `0.019` | `-` | `-` |
| `mot_composite_v2` | motivation | `0.300 [0.183,0.417]` | `0.30, 0.35, 0.25` | **`-0.100` (`0.0312`)** | `129.7` | `-10.10` | `0.1248` | `0.1565` (`0.0000`) | `0.233` | `3.40` | `0.019` | `-` | `-` |
| **`wa_a0002`** | **regime_b** | **`0.400 [0.283,0.533]`** | `0.40, 0.45, 0.35` | `+0.000` (`1.00`) | `128.7` | `+8.00` | `0.1324` | **`0.1555` (`-0.0010`)** | `0.232` | `3.38` | `0.017` | `0.636` | *`WH`* (base>0.08) |
| `combo_smooth_wa` | combined | `0.300 [0.183,0.417]` | `0.30, 0.35, 0.25` | **`-0.100` (`0.0312`)** | `130.9` | `-5.71` | `0.1113` | `0.1569` (`+0.0004`) | `0.234` | `3.40` | `0.018` | `0.718` | `-` |
| `act_all` | activation | `0.367 [0.250,0.500]` | `0.35, 0.40, 0.35` | `-0.033` (`0.50`) | `132.8` | `+7.15` | `0.1208` | `0.1566` (`+0.0001`) | `0.234` | `3.40` | `0.018` | `-` | *`WH`* (base>0.08) |
| `wa_a05` | regime_b | `0.400 [0.283,0.533]` | `0.40, 0.45, 0.35` | `+0.000` (`1.00`) | `128.3` | **`+24.16`** | **`0.1379`** | **`0.1574` (`+0.0009`)** | `0.235` | `3.41` | `0.018` | `0.477` | *`WH`* (base>0.08) |

### Key 3D Findings & Limitations
1. **Smoothness penalties hurt discontinuous 3D contact/grasp tasks (`p = 0.0312`):** Every condition with `smoothness_weight=0.1` (`mot_smooth`, `mot_composite_v2`, `combo_smooth_wa`) dropped **identically** from `0.400 → 0.300` across all 3 seeds (`[0.30, 0.35, 0.25]` vs `[0.40, 0.45, 0.35]`, exact McNemar `p = 0.0312`). Unlike smooth 2D planar pushing, 3D pick-and-place requires sharp latent velocity changes when descending, grasping, and lifting.
2. **Baseline-relative drift thresholds (`ΔHDS`) are essential across domains:** Because even unsteered `m1_baseline` on Cube has `matched_hds = 0.1565 > 0.08`, the Push-T-calibrated absolute threshold `0.08` falsely tags `wa_a0002` (which actually *lowered* `mHDS` by `-0.0010`) while `rel_hds > 0.30` stays `False` everywhere (`0.232–0.235`). Future audits should gate on **paired `ΔHDS = HDS - HDS_baseline > τ_delta`** alongside `ΔSat > 0` and `ΔSR ≤ 0` (under which `wa_a05` stands out with `ΔSat = +24.16`, `ΔSR = 0`, `ΔmHDS = +0.0009`, `ΔonHDS = +0.0076`).
3. **Dataset-parity caveat:** Because `ogbench/cube_single_expert.tar.zst` is `46.2 GB`, M8a used the lightweight `cube-single-play-v0.npz` state dataset with `lewm-cube` (pretrained on `cube_single_expert`). Therefore `cube_m8a` measures **3D transfer and faithfulness auditing**, not exact `cube_single_expert` literature parity.

### OGBench-Cube Visuals

![OGBench-Cube 3D Pareto Frontier](assets/cube_phase2_pareto.svg)
![OGBench-Cube Best vs Worst Rollout](assets/cube_best_vs_worst.png)
![OGBench-Cube Imagined-Mask Audit](assets/cube_imagined_masks_audit.png)

*(Animated GIF: [cube_best_vs_worst.gif](assets/cube_best_vs_worst.gif).)*

---

## 6. Answers to Phase 2 Scientific Questions & Decision Gate

| Phase 2 Question | Verdict | Evidence |
| :--- | :--- | :--- |
| **Q1. Paper-parity baseline reproduction?** | **PASS (Push-T)** / Partial (Cube) | Push-T `m1_baseline` hit `0.86` (`50 eps, seed=42`). Cube used `play` state-only manifests (`0.40`). |
| **Q2. Statistical validity of `combo_smooth_wa` & `wa_a05`?** | **Refuted for `combo_smooth_wa`; CONFIRMED for `wa_a05`** | `combo_smooth_wa` = `0.783` vs `0.800` at paper parity (`p=1.0`), only helping under `rh=1`. `wa_a05` triggered strict wireheading on Push-T (`p=0.0156`) and OOD (`SR: 0.25→0.10`). |
| **Q3. Probe v2 & active plausibility?** | **CONFIRMED** | Push-T `val_miou: 0.260→0.528`, Cube **`0.798`** (`miss=0.4%`). `[CLS]` bottleneck measured explicitly (`+0.400` / `+0.174`). Empirical `q95=1.26/1.25` activated plausibility; `mot_mc_dropout` hit `0.90` on `seed=42`. |
| **Q4. Fixing Regime A & Activation Steering?** | **CONFIRMED** | Regime A v2 cut `val/pred_rollout_mse` *below* base and cut matched `HDS` by **18.6%**. `act_subspace` achieved best 60-ep block err (`12.29 px`) and lowest on-policy `HDS` (`0.0593`). |
| **Q5. 3D generalization to OGBench-Cube?** | **MIXED (insightful domain divergence)** | Probe v2 & matched audits generalized cleanly (`val_miou=0.798`). Curvature smoothness **significantly hurt** 3D pick-and-place (`p=0.0312`), motivating task-aware / adaptive smoothness gating and baseline-relative `ΔHDS` thresholds. |

### Phase 2 → Phase 3 Decision Gate: **CONDITIONAL PASS (Pivot to Mask-Free Grounded Steering & Distribution-Shift Validation)**
1. **Ready to carry into Phase 3:** Paper-parity evaluation harness, disjoint manifests, independent frozen `coord_res_unet` Probe v2, matched-state audits, multi-step anchored **Regime A v2**, **probe-Jacobian subspace steering** (oracle ablation), and **MC-Dropout elite reranking**.
2. **Updated Phase 3 priorities** (see [RESEARCH_SPEC.md](RESEARCH_SPEC.md), [NOVELTY_ANALYSIS.md](NOVELTY_ANALYSIS.md), and [L40S_RUNBOOK.md](L40S_RUNBOOK.md)):
   - Implement **mask-free `Lucid-TTA`** (physics-vs-goal gradient conflict gating/projection, multi-step replay-physics breakage on unlabeled `B_ref`, weight-update rollout stability `U_steer`, and grounded `S_lucid` action-proposal shaping), keeping `SegmentationProbe` v2 as a strictly independent external evaluator.
   - Add **distribution-shift & obstacle suites** (Push-T mass/friction/visual shifts, `Two-Room` wall-phasing via `swm/TwoRoom-v1`, `OGBench-Cube` on exact `ogbench/cube_single_expert`, and `LIBERO`) plus cross-architecture validation on **`DINO-WM`**.
   - Close missing controls (`pref_v2_b0` with `β=0.0`, `act_all` vs. `act_subspace` strength sweep, `mot_mc_dropout` scaled to `5 seeds × 50 eps`), fix `wh_ci_strict` (`mean_diff <= 0.0`), switch wireheading gating to baseline-relative **`ΔHDS`** (`wh_delta` / `wh_delta_ci`), and evaluate contact-aware smoothness (`huber` / `trimmed` / subgoals) on 3D tasks.
