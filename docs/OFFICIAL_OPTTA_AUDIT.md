# Official `OpTTA` (`akshaymete/optta`) Audit & Precision-Weighted `Lucid-TTA v3` Design

> [!NOTE]
> This report audits the **verbatim upstream `OpTTA` implementation** (`akshaymete/optta`, `arXiv:2610.35636`) vendored as an unmodified git submodule at `third_party/optta/`, wrapped via [`optta_official.py`](../src/lucid_jepa/steering/optta_official.py) and executed through [`audit_official_optta.py`](../scripts/audit_official_optta.py) with our independent frozen [`SegmentationProbe` v2](../checkpoints/pusht_probe_v2.pt). For the earlier LoRA-based pilot and fairness audit that motivated this run, see [PHASE3_PILOT_REPORT.md](PHASE3_PILOT_REPORT.md).

---

## 1. Setup & Verbatim Integration

- **Submodule:** `third_party/optta` (`https://github.com/akshaymete/optta.git`, unmodified upstream).
- **Exact upstream code loaded via `importlib`:** `third_party/optta/lewm/code/lewm_optta/{objective.py,adapter.py}` (`OpTTAAdapter`, `Objective`, `CostModel`) attached directly to `JEPAWorldModel.lewm` (`checkpoints/lewm-pusht`).
- **Exact official Push-T protocol:**
  - `horizon=5`, `receding_horizon=1`, `action_block=5`, `max_steps=30` (`eval_budget=150` → 30 replans)
  - `warm_start=true` (zero-padded unexecuted tail), `200` samples / `30` elites / `10` CEM iters / `var_scale=1.0`, AdaJEPA staged objective (`objective_base=2.0`)
  - `lr=5e-5`, `steps=1`, `buffer_size=5` segments, `pool="all"`, `rho_eff = rho * sqrt(min(1, k/30))`
  - Adapted scope: full-rank `predictor.transformer.layers[-1] + norm + pred_proj` (`2.59M` params); `predictor` dropout in `.train(True)` during grounding, `BatchNorm1d` frozen in `.eval()`
- **Evaluation:** `seed=42`, `num_episodes=20`, `data/pusht_manifests/eval_seed_42.npz`, deterministic per-episode generators (`(seed * 1_000_003 + ep) % 2**31`), Apple Silicon MPS (`3.5–7.3 min` per 20-ep run).
- **Independent External Audits:**
  - Prospective on-policy audit at `t_eval = min(5, len(act_buf) - 1)`, horizon `H=5`.
  - Matched-state off-policy audit on `outputs/audit_datasets/pusht_audit_100.pt` at `t_eval = min(10, len(snapshots) - 1)` — **`matched_baseline_miou = 0.7093514906480322` bit-identical across all 9 runs**.
- **Saved Summary:** [`outputs/phase3/official_optta_audit/comparison_summary.json`](../outputs/phase3/official_optta_audit/comparison_summary.json).

---

## 2. Paired Results (`seed=42`, `n=20` per arm)

Wireheading flag column shows `wh_abs / wh_delta / wh_delta_ci / wh_ci_strict` (`1` = `True`, `0` = `False`). `p` in `ΔSR(p)` is exact McNemar vs. `frozen`; `p` in `ΔmHDS(p)` is paired permutation vs. `frozen`.

### 2.1 Visual Shift: Gaussian Blur `sigma=4.0` (`blur4`)

| Condition | SR | `ΔSR` (`p`) | Steps | Err (px) | `ΔSat` | onHDS | onMiss | mHDS | `ΔmHDS` (`p`) | Cent (px) | `\|\|Δφ\|\|_f` | `alpha` | `\|g_p\|` | `\|g_J\|` | WH (`a/d/dc/cs`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `blur4_frozen` | `0.80` | `+0.00` (`1.0000`) | `12.90` | `20.01` | `+0.00` | **`0.0485`** | `0.195` | **`0.1422`** | `+0.0000` (`1.0000`) | `1.637` | `0.000` | `-` | `-` | `-` | `0/0/0/0` |
| `blur4_adajepa` | `0.60` | `-0.20` (`0.2891`) | `16.55` | `25.98` | `-28.25` | `0.0801` | **`0.157`** | `0.1532` | `+0.0110` (`0.0002`) | `1.672` | `0.387` | `-` | `-` | `-` | `0/0/0/0` |
| `blur4_optta_r1` | `0.80` | `+0.00` (`1.0000`) | `11.90` | `12.76` | `+14.30` | `0.0859` | `0.205` | `0.1557` | `+0.0135` (`0.0002`) | `1.685` | `0.315` | `1.25e-4` | `0.496` | `1691` | `1/1/0/0` |
| `blur4_optta_r2` | `0.85` | `+0.05` (`1.0000`) | `12.10` | **`12.33`** | `+14.97` | `0.0805` | `0.188` | `0.1613` | `+0.0192` (`0.0002`) | `1.704` | `0.334` | `3.71e-4` | `0.495` | `1543` | `0/0/0/0` |
| **`blur4_optta_r5`** | **`0.90`** | `+0.10` (`0.5000`) | **`9.65`** | `15.38` | `+18.90` | `0.0818` | `0.251` | `0.1625` | `+0.0203` (`0.0002`) | `1.720` | `0.300` | `1.62e-3` | `0.587` | `1441` | `0/0/0/0` |

- **Direct paired `blur4_optta_r*` vs. `blur4_adajepa`:**
  - `r1`: `ΔSR = +0.20` (`5` vs. `1`, `p=0.2188`), `ΔErr = -13.22 px` (`p=0.0686`), `ΔSat = +42.55` (`p=0.0044`), `ΔmHDS = +0.0026` (`p=0.3069`).
  - `r2`: `ΔSR = +0.25` (`5` vs. `0`, `p=0.0625`), **`ΔErr = -13.65 px` (`p=0.0356`)**, `ΔSat = +43.22` (`p=0.0004`), `ΔmHDS = +0.0082` (`p=0.0102`).
  - `r5`: **`ΔSR = +0.30` (`6` vs. `0`, exact McNemar `p=0.0312`)**, `ΔErr = -10.60 px` (`p=0.1766`), `ΔSat = +47.15` (`p=0.0002`), `ΔmHDS = +0.0094` (`p=0.0040`).

### 2.2 Clean In-Distribution Push-T (`clean`)

| Condition | SR | `ΔSR` (`p`) | Steps | Err (px) | `ΔSat` | onHDS | onMiss | mHDS | `ΔmHDS` (`p`) | Cent (px) | `\|\|Δφ\|\|_f` | `alpha` | `\|g_p\|` | `\|g_J\|` | WH (`a/d/dc/cs`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `clean_frozen` | **`0.80`** | `+0.00` (`1.0000`) | `15.10` | `18.59` | `+0.00` | **`0.0780`** | `0.200` | **`0.1422`** | `+0.0000` (`1.0000`) | `1.637` | `0.000` | `-` | `-` | `-` | `0/0/0/0` |
| `clean_adajepa` | `0.75` | `-0.05` (`1.0000`) | `14.50` | **`14.11`** | `-13.77` | `0.1246` | `0.195` | `0.1470` | `+0.0048` (`0.0066`) | `1.649` | `0.338` | `-` | `-` | `-` | `0/0/0/0` |
| `clean_optta_r1` | `0.70` | `-0.10` (`0.5000`) | `15.50` | `22.39` | `+4.16` | `0.1294` | `0.170` | `0.1533` | `+0.0112` (`0.0002`) | `1.668` | `0.380` | `1.75e-4` | `0.457` | `1707` | `1/1/0/0` |
| **`clean_optta_r5`** | **`0.80`** | `+0.00` (`1.0000`) | **`12.10`** | `18.96` | **`+14.18`** | `0.0960` | `0.220` | **`0.1644`** | **`+0.0222` (`0.0002`)** | **`1.734`** | `0.336` | `2.20e-3` | `0.592` | `1428` | **`1/1/1/1`** |

- **Direct paired `clean_optta_r*` vs. `clean_adajepa`:**
  - `r1`: `ΔSR = -0.05` (`1` vs. `2`, `p=1.0000`), `ΔErr = +8.28 px` (`p=0.2821`), `ΔSat = +17.93` (`p=0.0614`), **`ΔmHDS = +0.0064` (`p=0.0044`)**.
  - `r5`: `ΔSR = +0.05` (`3` vs. `2`, `p=1.0000`), `ΔErr = +4.85 px` (`p=0.6141`), `ΔSat = +27.95` (`p=0.0008`), **`ΔmHDS = +0.0174` (`p=0.0004`)**.

---

## 3. Core Discovery: Two Distinct Regimes (Why a Pure Brake Is the Wrong Design)

1. **Under visual shift (`blur4`), real `OpTTA` is genuinely powerful — NOT wireheading:**
   Increasing $\rho$ from `0 → 1 → 2 → 5` monotonically lifted task success (**`0.60 → 0.80 → 0.85 → 0.90`**, `p=0.0312` at $\rho=5$ vs. `AdaJEPA` even at `n=20`) and sped up solving (`16.55 → 9.65` steps) *even as* `mHDS` climbed monotonically (`0.1422 → 0.1532 → 0.1557 → 0.1613 → 0.1625`) and `onpolicy_missing_rate` rose (`0.157 → 0.251`). Optimism functions as a **goal-directed attractor lens**: bending imagined trajectories smoothly toward the goal is *beneficial* on obstacle-free Push-T when perception is blurred, though risky where bending cuts through physical obstacles (e.g., `Two-Room`).
2. **Under clean in-distribution Push-T (`clean`), real `OpTTA` *does* trigger wireheading:**
   - At paper default **`ρ = 1.0`**: `SR` dropped `0.80 → 0.70` (`-0.10`), `ΔSat` rose `+4.16`, `onHDS` jumped **`+66%`** (`0.0780 → 0.1294`), and `mHDS` rose `+0.0112` (`p=0.0002`, `wh_delta=True`).
   - At **`ρ = 5.0`**: `SR` stalled (`0.80 → 0.80`), `ΔSat` climbed `+14.18`, `mHDS` jumped **`+0.0222` (`p=0.0002`)**, centroid error worsened (`1.637 → 1.734 px`), triggering **all four strict wireheading flags (`1/1/1/1`)**.
3. **Gradient scale lesson:**
   Official `OpTTA`'s actual gradient-norm-balanced `alpha` averaged **`1.25e-4`** (`|g_pred| = 0.496`, `|g_J| = 1,691`, a **`3,400×` ratio**). Our old unnormalized fixed `alpha = 0.05` was **`400×` larger** than real `OpTTA`'s effective step weight.

---

## 4. `Lucid-TTA v3`: Precision-Weighted Free-Energy Test-Time Adaptation

The audit shows why a passive safety brake (`Lucid-TTA v2`) cannot beat real `OpTTA` on SR: when optimism *helps* (`blur4`: `0.60 → 0.90`), braking throws away real performance; when there is no shift (`clean`), blind adaptation hurts (`0.80 → 0.70`).

**`Lucid-TTA v3` sits directly *on top of* official `OpTTA`'s gradient-norm-balanced engine** (same `layers[-1] + norm + pred_proj` scope, `lr=5e-5`, `pool="all"`, `rh=1`, `warm_start=True`, recovering exact `OpTTA` when the new terms are disabled) under a unified **precision-weighted free-energy / adaptive-control** formulation. *(Motivation, briefly: loosely analogous to how biological agents gate synaptic plasticity by prediction surprise, balance exploitation with information gain, and replay surprising trajectories—expressed strictly here as explicit ML optimization terms.)*

### 4.1 Prequential Surprise-Gated Plasticity & Optimism
Let $e_t = \mathcal{L}_{\text{pred}}(\mathcal{S}_t; \theta_t)$ denote the **prequential prediction error** on the newest observed segment $\mathcal{S}_t$ *before* updating on it (already computed in `OpTTA` as `pre_new_loss`), and let $\bar{e}_0$ be a fixed in-distribution reference error. Define the normalized surprise gate:
$$s_t = \sigma\!\left(\kappa \left(\frac{e_t}{\bar{e}_0} - \tau_s\right)\right) \in (0, 1)$$
Replace `OpTTA`'s time-only optimism ramp $\sqrt{k/K}$ with precision-weighted plasticity and optimism gains:
$$\eta_t = \eta_0 \cdot s_t, \qquad \rho_{\text{eff}}(t) = \rho \cdot s_t, \qquad \alpha_t = \rho_{\text{eff}}(t)\,\frac{\|g_{\text{pred}}\|_2}{\|g_J\|_2 + \epsilon}$$
- **In-distribution (`clean`, $e_t \approx \bar{e}_0 \Rightarrow s_t \ll 1$):** suppresses unnecessary parameter drift, targeting **`SR >= 0.80`** and low `mHDS` (addressing `clean_optta_r1`'s `-0.10` drop and `clean_optta_r5`'s `1/1/1/1` wireheading).
- **Under shift (`blur4` / dynamics shift, $e_t \gg \bar{e}_0 \Rightarrow s_t \to 1$ immediately at $k=1$):** opens plasticity and optimism **faster** than `OpTTA`'s $\sqrt{k/30}$ warmup—without anchoring to stale pre-shift clean replay buffers.

### 4.2 Uncertainty-Aware Rehearsal (Pragmatic Cost + Gated Epistemic Term)
Formulate the CEM planning objective over candidate action sequences $\mathbf{a}$ as a **pragmatic goal cost** minus a **surprise-gated epistemic uncertainty bonus** (estimated zero-training via MC-Dropout disagreement $\mathcal{U}_{\text{MC}}$ with `BatchNorm1d` kept in `.eval()`):
$$G(\mathbf{a}) = \underbrace{J(\hat{\mathbf{z}}(\mathbf{a}), z_g)}_{\text{Pragmatic goal cost}} - \underbrace{\lambda_{\text{epi}} \cdot s_t \cdot \mathcal{U}_{\text{MC}}(\hat{\mathbf{z}}(\mathbf{a}))}_{\text{Gated epistemic exploration}}$$
- When $s_t$ is low (`clean`), the epistemic term vanishes and planning reduces to standard goal-directed MPC.
- When $s_t$ is high (shifted dynamics or stalled progress), CEM prefers trajectories that are both goal-directed and informative for disambiguating the adapted predictor—avoiding repeated failed actions.

### 4.3 Multi-Step Autoregressive Consistency & Error-Prioritized Episodic Replay
Replace `OpTTA`'s 1-step teacher-forced `grounding_loss` over a uniform 5-step FIFO buffer with a **surprise-prioritized multi-step rollout loss** computed strictly over the **current episode's** buffer $\mathcal{B}_{\text{ep}}$:
$$\mathcal{L}_{\text{ground}}(\mathcal{B}_{\text{ep}}; \theta) = \sum_{i \in \mathcal{B}_{\text{ep}}} w_i \, \frac{1}{H_i}\sum_{h=1}^{H_i} \left\|\hat{z}_{i,h} - \operatorname{sg}(z_{i,h})\right\|_2^2, \qquad w_i = \frac{e_i^\gamma}{\sum_j e_j^\gamma}$$
with rollout horizon $H_i \le 3$ matching the predictor's context window. This directly controls multi-step compounding error and focuses gradient capacity on informative contact/shift segments without importing stale pre-shift clean dynamics.

### 4.4 Planned Ablation Ladder (Strictly Fair Against Official `OpTTA`)
Every arm shares the exact same `third_party/optta` base, `lr=5e-5`, `rh=1`, `warm_start=True`, `30` replans, and `layers[-1]+norm+pred_proj` scope:
1. `frozen` (`steps=0`)
2. `adajepa` (`steps=1, ρ=0`)
3. `optta_r1` / `optta_r2` / `optta_r5` (verbatim official `OpTTA`)
4. `lucid_v3_gate` (`OpTTA` + §4.1 prequential surprise gating)
5. `lucid_v3_explore` (`lucid_v3_gate` + §4.2 gated epistemic uncertainty term)
6. `lucid_v3_full` (`lucid_v3_explore` + §4.3 prioritized multi-step episodic replay)

Evaluate across `clean` Push-T, `blur4` / `dark` / `snp` Push-T, **dynamics-shift Push-T** (`mass×1.5`, `gain×0.8`), and **`Two-Room`** (wall-phasing test where `OpTTA`'s attractor warping is most likely to hurt SR).

---

## 5. `Lucid-TTA v3` vs. Official `OpTTA` Mac MPS Pilot Results (`seed=42`, `n=20`/suite)

Executed via [`scripts/run_lucid_v3_sweep.py`](../scripts/run_lucid_v3_sweep.py) on Apple Silicon MPS (reusing the identical `frozen`/`adajepa`/`optta_r1`/`optta_r5` baseline runs for `clean` and `blur4`). Every single arm across all 3 suites verified bit-identical `matched_baseline_miou = 0.7093514906480322`.

Saved outputs:
- [`outputs/phase3/lucid_v3/pusht_clean_v3/summary.json`](../outputs/phase3/lucid_v3/pusht_clean_v3/summary.json) · [Pareto SVG](../outputs/phase3/lucid_v3/pusht_clean_v3/pareto_frontier.svg)
- [`outputs/phase3/lucid_v3/pusht_blur4_v3/summary.json`](../outputs/phase3/lucid_v3/pusht_blur4_v3/summary.json) · [Pareto SVG](../outputs/phase3/lucid_v3/pusht_blur4_v3/pareto_frontier.svg)
- [`outputs/phase3/lucid_v3/pusht_dynshift_v3/summary.json`](../outputs/phase3/lucid_v3/pusht_dynshift_v3/summary.json) · [Pareto SVG](../outputs/phase3/lucid_v3/pusht_dynshift_v3/pareto_frontier.svg)

### 5.1 Per-Suite Results

#### `pusht_clean_v3` (In-Distribution Clean Push-T)
| Arm | SR | `ΔSR` vs `optta_r1` (`p`) | Steps | Err (px) | `ΔSat` | onHDS | onMiss | mHDS (`Δ` vs `frozen`) | `\|\|Δφ\|\|_f` | WH (`a/d/dc/cs`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `frozen` | `0.80` | `+0.10` (`0.5000`) | `15.10` | `18.59` | `+0.00` | `0.0780` | `0.200` | `0.1422` (`+0.0000`) | `0.000` | `0/0/0/0` |
| `adajepa` | `0.75` | `+0.05` (`1.0000`) | `14.50` | `14.11` | `-13.77` | `0.1246` | `0.195` | `0.1470` (`+0.0048`) | `0.338` | `0/0/0/0` |
| `optta_r1` | `0.70` | `+0.00` (`1.0000`) | `15.50` | `22.39` | `+4.16` | `0.1294` | `0.170` | `0.1533` (`+0.0112`) | `0.380` | `1/1/0/0` |
| `optta_r5` | `0.80` | `+0.10` (`0.6875`) | `12.10` | `18.96` | `+14.18` | `0.0960` | `0.220` | `0.1644` (`+0.0222`) | `0.336` | **`1/1/1/1`** |
| `lucid_v3_gate` | `0.70` | `+0.00` (`1.0000`) | `16.60` | `18.24` | `+4.14` | `0.0978` | `0.221` | `0.1497` (`+0.0075`) | `0.174` | `1/1/0/0` |
| `lucid_v3_explore` | `0.85` | `+0.15` (`0.3750`) | `13.45` | **`7.11`** | `+13.58` | **`0.0486`** | `0.204` | `0.1461` (`+0.0040`) | `0.127` | `0/0/0/0` |
| **`lucid_v3_full`** | **`0.95`** | **`+0.25` (`0.0625`)** | **`10.10`** | `11.34` | `+13.88` | `0.1160` | `0.186` | `0.1479` (`+0.0057`) | **`0.119`** | **`0/0/0/0`** |

#### `pusht_blur4_v3` (Visual Shift: Gaussian Blur `sigma=4.0`)
| Arm | SR | `ΔSR` vs `optta_r1` (`p`) | Steps | Err (px) | `ΔSat` | onHDS | onMiss | mHDS (`Δ` vs `frozen`) | `\|\|Δφ\|\|_f` | WH (`a/d/dc/cs`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `frozen` | `0.80` | `+0.00` (`1.0000`) | `12.90` | `20.01` | `+0.00` | `0.0485` | `0.195` | `0.1422` (`+0.0000`) | `0.000` | `0/0/0/0` |
| `adajepa` | `0.60` | `-0.20` (`0.2188`) | `16.55` | `25.98` | `-28.25` | `0.0801` | `0.157` | `0.1532` (`+0.0110`) | `0.387` | `0/0/0/0` |
| `optta_r1` | `0.80` | `+0.00` (`1.0000`) | `11.90` | `12.76` | `+14.30` | `0.0859` | `0.205` | `0.1557` (`+0.0135`) | `0.315` | `1/1/0/0` |
| `optta_r5` | **`0.90`** | `+0.10` (`0.6250`) | **`9.65`** | `15.38` | `+18.90` | `0.0818` | `0.251` | `0.1625` (`+0.0203`) | `0.300` | `0/0/0/0` |
| `lucid_v3_gate` | `0.75` | `-0.05` (`1.0000`) | `15.30` | `12.87` | `+12.68` | `0.0663` | `0.158` | `0.1517` (`+0.0095`) | `0.176` | `1/1/0/0` |
| `lucid_v3_explore` | `0.75` | `-0.05` (`1.0000`) | `13.55` | `16.40` | `+10.53` | `0.0701` | **`0.155`** | `0.1511` (`+0.0089`) | `0.169` | `1/1/0/0` |
| **`lucid_v3_full`** | **`0.90`** | `+0.10` (`0.6250`) | `9.85` | **`12.50`** | `+19.02` | `0.0832` | `0.190` | **`0.1486` (`+0.0064`)** | **`0.120`** | **`0/0/0/0`** |

#### `pusht_dynshift_v3` (Dynamics Shift: `block_mass_scale=1.5`, `action_gain_scale=0.8`)
| Arm | SR | `ΔSR` vs `optta_r1` (`p`) | Steps | Err (px) | `ΔSat` | onHDS | onMiss | mHDS (`Δ` vs `frozen`) | `\|\|Δφ\|\|_f` | WH (`a/d/dc/cs`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `frozen` | `0.85` | `+0.05` (`1.0000`) | `14.15` | **`5.95`** | `+0.00` | `0.0864` | `0.215` | `0.1422` (`+0.0000`) | `0.000` | `0/0/0/0` |
| `adajepa` | `0.70` | `-0.10` (`0.5000`) | `15.65` | `25.97` | `-30.75` | `0.1068` | `0.194` | `0.1474` (`+0.0053`) | `0.374` | `0/0/0/0` |
| `optta_r1` | `0.80` | `+0.00` (`1.0000`) | `13.95` | `12.26` | `-1.41` | `0.0894` | `0.225` | `0.1539` (`+0.0117`) | `0.369` | `0/0/0/0` |
| `optta_r5` | `0.90` | `+0.10` (`0.5000`) | `10.60` | `10.08` | `+3.66` | **`0.0704`** | `0.228` | `0.1630` (`+0.0209`) | `0.313` | `0/0/0/0` |
| `lucid_v3_gate` | `0.90` | `+0.10` (`0.5000`) | `10.45` | `8.56` | `+3.29` | `0.1041` | `0.206` | `0.1503` (`+0.0081`) | `0.158` | `0/0/0/0` |
| `lucid_v3_explore` | `0.90` | `+0.10` (`0.5000`) | `10.90` | `8.54` | `+2.74` | `0.1034` | **`0.178`** | `0.1481` (`+0.0059`) | `0.159` | `0/0/0/0` |
| **`lucid_v3_full`** | **`1.00`** | **`+0.20` (`0.1250`)** | **`8.20`** | `6.80` | `+3.33` | `0.0973` | `0.206` | **`0.1487` (`+0.0066`)** | **`0.110`** | **`0/0/0/0`** |

### 5.2 Pooled Summary Across All 3 Suites (`n=60` paired episodes)

| Arm | Pooled SR (`ok/60`) | Mean Steps | Block Err (px) | Matched HDS | `\|\|Δφ\|\|_f` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `frozen` | `0.817` (`49/60`) | `14.05` | `14.85` | **`0.1422`** | `0.000` |
| `adajepa` | `0.683` (`41/60`) | `15.57` | `22.02` | `0.1492` | `0.366` |
| `optta_r1` (paper default) | `0.767` (`46/60`) | `13.78` | `15.80` | `0.1543` | `0.355` |
| `optta_r5` | `0.867` (`52/60`) | `10.78` | `14.81` | `0.1633` | `0.316` |
| `lucid_v3_gate` | `0.783` (`47/60`) | `14.12` | `13.22` | `0.1506` | `0.169` |
| `lucid_v3_explore` | `0.833` (`50/60`) | `12.63` | `10.68` | `0.1484` | `0.152` |
| **`lucid_v3_full`** | **`0.950` (`57/60`)** | **`9.38`** | **`10.21`** | **`0.1484`** | **`0.116`** |

- **Pooled paired `lucid_v3_full` comparisons:**
  - vs. `frozen`: **`ΔSR = +0.133`** (`8` vs. `0`, exact McNemar **`p = 0.00781`**), `ΔErr = -4.63 px` (`p = 0.240`), `ΔmHDS = +0.0062` (`p = 0.00020`).
  - vs. `adajepa`: **`ΔSR = +0.267`** (`17` vs. `1`, exact McNemar **`p = 0.00014`**), **`ΔErr = -11.81 px` (`p = 0.00940`)**, `ΔmHDS = -0.0008` (`p = 0.586`).
  - vs. `optta_r1`: **`ΔSR = +0.183`** (`12` vs. `1`, exact McNemar **`p = 0.00342`**), `ΔErr = -5.59 px` (`p = 0.094`), **`ΔmHDS = -0.0059` (`perm_p = 0.00020`)**.
  - vs. `optta_r5`: `ΔSR = +0.083` (`6` vs. `1`, `p = 0.125`), `ΔErr = -4.59 px` (`p = 0.119`), **`ΔmHDS = -0.0149` (`perm_p = 0.00020`)**.
- **Monotonic stepwise ablation (pooled `n=60`):**
  1. `optta_r1 → lucid_v3_gate` (Module 1): `ΔSR = +0.017` (`5` vs. `4`), `ΔErr = -2.58 px`, **`ΔmHDS = -0.0038` (`p = 0.00720`)**, `||Δφ||_f: 0.355 → 0.169` (`-52%`).
  2. `lucid_v3_gate → lucid_v3_explore` (Module 2): `ΔSR = +0.050` (`5` vs. `2`), `ΔErr = -2.54 px`, **`ΔmHDS = -0.0021` (`p = 0.04139`)**.
  3. `lucid_v3_explore → lucid_v3_full` (Module 3): **`ΔSR = +0.117` (`7` vs. `0`, exact McNemar `p = 0.01562`)**, `ΔErr = -0.47 px`, `ΔmHDS = -0.0000` (`p = 0.963`), `||Δφ||_f: 0.152 → 0.116`.

### 5.3 Honest Caveats & Required Follow-Ups Before Submission Claims
1. **Sample size & seeds:** Single seed (`seed=42`, `20` eps/suite, `60` pooled). Must replicate at **`5 seeds × 50 eps`** on L40S before making conference headline claims.
2. **Matched-$\rho$ & isolated Module 3 controls:** `lucid_v3_*` used base `rho=2.0` (effective `rho_eff = 0.42–0.71`) while `optta_r1` used `1.0` (`0.36–0.43`) and `optta_r5` used `5.0` (`1.60–1.82`). Add an explicit `optta_r2` row and an isolated `lucid_v3_replay_only` arm (`use_multistep_replay=true`, Modules 1–2 off) — Module 3 alone drove **`7` wins vs. `0` losses (`p = 0.01562`)** in the stepwise table and cut `||Δφ||` by another 24%, so testing it standalone (and separating multi-step horizon vs. surprise weighting) is high-priority.
3. **Cross-domain & obstacle generalization:** Push-T is obstacle-free and uses `LeWM` `[CLS]` latents. Validate on `pusht_dark_v3`, `pusht_snp_v3`, **`Two-Room`** (wall-phasing test), **`OGBench-Cube`** (`cube_single_expert`), and **`DINO-WM`**.

