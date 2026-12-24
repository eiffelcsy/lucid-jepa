# Regime C Explainer: Precision-Weighted Free-Energy Test-Time Adaptation (`Lucid-TTA v3`)

> [!NOTE]
> This document explains **Regime C (`Lucid-TTA v3`)**—the main direction of `lucid-jepa`—in plain, direct language. For the verbatim upstream `OpTTA` audit and `Lucid-TTA v3` pilot tables see [OFFICIAL_OPTTA_AUDIT.md](OFFICIAL_OPTTA_AUDIT.md), for the earlier v1/v2 LoRA pilot and fairness audit see [PHASE3_PILOT_REPORT.md](PHASE3_PILOT_REPORT.md), for literature positioning see [NOVELTY_ANALYSIS.md](NOVELTY_ANALYSIS.md), and for L40S commands see [L40S_RUNBOOK.md](L40S_RUNBOOK.md).

---

## 1. The Problem Regime C Solves

When a robot plans inside a pixel-free JEPA world model (such as `LeWorldModel`), test-time conditions can drift away from training—for example, blurred camera observations, lighting noise, heavier objects, or altered actuator gains.

- **Pure prediction-only TTA (`AdaJEPA`, $\rho = 0$)** updates the predictor solely to fit recent observed transitions. It tracks local dynamics errors, but ignores planning performance.
- **Ungrounded optimistic TTA (`OpTTA`, $\rho > 0$)** updates the predictor to *both* fit recent observed transitions *and* lower the planner's goal cost across candidate rollouts, using gradient-norm balancing $\alpha_t = \rho_{\text{eff}}(t)\,\|g_{\text{pred}}\|_2 / (\|g_J\|_2 + \epsilon)$ and a blind time-based ramp $\rho_{\text{eff}}(t) = \rho\sqrt{\min(1, k/K)}$.

### What the verbatim `OpTTA` audit revealed: two distinct regimes
Running the unmodified upstream `akshaymete/optta` implementation (`third_party/optta`) against our independent frozen `SegmentationProbe` v2 exposed a sharp split:

1. **Under visual shift (`blur4`), optimism genuinely helps—it is not just wireheading.** Raising $\rho$ from `0 → 1 → 2 → 5` lifted success rate monotonically from **`0.60 → 0.80 → 0.85 → 0.90`** (`p = 0.0312` at $\rho=5$ vs. `AdaJEPA`), even though matched-state `HDS` also rose (`0.1422 → 0.1625`).
2. **Under clean in-distribution Push-T (`clean`), blind adaptation hurts and wireheads.** At paper default $\rho = 1$, success dropped from **`0.80 → 0.70`** while `onHDS` jumped `+66%` (`0.0780 → 0.1294`) and `mHDS` rose `+0.0112` (`p = 0.0002`). At $\rho = 5$, `SR` stalled at `0.80` while internal satisfaction climbed `+14.18` and `mHDS` jumped `+0.0222` (`p = 0.0002`), triggering all four strict wireheading flags (`1/1/1/1`).

### Why a passive brake (and simulator masks) are the wrong fix
- **A passive brake against clean replay data (`Lucid-TTA` v1/v2) throws away legitimate adaptation.** Under real dynamics or visual shift, penalizing divergence from pre-shift clean trajectories rejects the exact updates the model needs.
- **Using segmentation masks inside the agent breaks realism and scientific hygiene.** Real robots do not have simulator masks at test time, and optimizing against the same `SegmentationProbe` used to audit the model makes the evaluation circular.

**Regime C's goal:** Build **directly on top of verbatim official `OpTTA`**, staying **100% mask-free**, and replace blind time-ramped 1-step adaptation with precision-weighted control over *when* to adapt, *what* to rehearse, and *which* multi-step transitions to fit—while keeping `SegmentationProbe` v2 strictly outside the agent as an independent auditor.

---

## 2. How `Lucid-TTA v3` Works (Three Modules on Verbatim `OpTTA`)

`Lucid-TTA v3` keeps upstream `OpTTA`'s exact parameter scope (`predictor.transformer.layers[-1] + norm + pred_proj`, full-rank Adam, `lr = 5e-5`, `pool = "all"`, `receding_horizon = 1`, `warm_start = True`, `BatchNorm1d` frozen in `.eval()`). When all three modules are disabled, it delegates bit-for-bit to `OfficialOpTTAAdapter`.

*(Brief motivation: the design is loosely analogous to gating parameter plasticity by prediction error, combining goal cost with epistemic information gain, and prioritizing surprising transitions during replay—formulated here strictly as explicit optimization and control terms.)*

```mermaid
flowchart LR
    Obs["o_t, o_{t+1} (Real)"] --> Enc["Frozen Encoder<br/>z_t, z_{t+1}"]
    Enc -->|"prequential e_t"| M1["Module 1: Surprise Gate<br/>s_t = sigmoid(kappa * (e_t/e_ref - tau))"]
    Enc -->|"current episode B_ep"| M3["Module 3: Multi-Step<br/>Error-Prioritized Replay (H <= 3)"]
    M1 -->|"lr_eff = lr * s_t<br/>rho_eff = rho * s_t"| Opt["Official OpTTA Engine<br/>(layers[-1] + norm + pred_proj)"]
    M3 -->|"weighted L_ground"| Opt
    Opt -->|"updated predictor"| CEM["CEM Planner"]
    M1 -->|"s_t >= min_surprise"| M2["Module 2: Gated Epistemic Term<br/>G(a) = J(z_hat, z_g) - lam * s_t * U_MC"]
    M2 -->|"elite rerank"| CEM
    CEM -->|"a_t*"| Env["Environment"]
    Opt -.->|"prospective / matched z_hat"| Probe["External Frozen Probe v2<br/>(Independent Auditor Only)"]
```

### Module 1: Prequential Surprise-Gated Plasticity & Optimism (`use_surprise_gate`)
Before updating on the newest observed action-outcome segment $\mathcal{S}_t$, `OpTTA` already measures its **prequential prediction error** $e_t = \mathcal{L}_{\text{pred}}(\mathcal{S}_t; \theta_t)$. Comparing $e_t$ against a reference in-distribution error $\bar{e}_0$ produces a normalized **surprise gate**:
$$s_t = \sigma\!\left(\kappa \left(\frac{e_t}{\bar{e}_0} - \tau_s\right)\right) \in (0, 1)$$
Instead of `OpTTA`'s blind time ramp $\sqrt{k/30}$, Module 1 scales both learning rate and optimism weight directly by $s_t$:
$$\eta_t = \eta_0 \cdot s_t, \qquad \rho_{\text{eff}}(t) = \rho \cdot s_t, \qquad \alpha_t = \rho_{\text{eff}}(t)\,\frac{\|g_{\text{pred}}\|_2}{\|g_J\|_2 + \epsilon}$$

- **In-distribution (`clean`, $e_t \approx \bar{e}_0 \Rightarrow s_t$ small):** dampens unnecessary weight updates and optimism, preventing the model from drifting away from already-accurate physics.
- **Under shift (`blur4` / dynamics shift, $e_t \gg \bar{e}_0 \Rightarrow s_t \to 1$ immediately at $k = 1$):** opens plasticity and optimism right away without waiting for a 30-step time ramp and without anchoring to stale pre-shift data.
- If no fixed $\bar{e}_0$ is known for a new environment (e.g., `Two-Room` or `Cube`), it auto-calibrates online using an exponential moving average of initial segment errors.

### Module 2: Uncertainty-Aware Rehearsal (`epistemic_weight`)
During planning, `CEMPlanner` scores candidate action sequences $\mathbf{a}$ by a pragmatic goal cost $J(\hat{\mathbf{z}}(\mathbf{a}), z_g)$. On top of the final CEM elites, Module 2 estimates **epistemic disagreement** $\mathcal{U}_{\text{MC}}$ via predictor-only MC-Dropout rollouts (`M = 4` samples, keeping `BatchNorm1d` strictly in `.eval()`—zero extra training or parameters):
$$G(\mathbf{a}) = \underbrace{J(\hat{\mathbf{z}}(\mathbf{a}), z_g)}_{\text{Pragmatic goal cost}} - \underbrace{\lambda_{\text{epi}} \cdot s_t \cdot \mathcal{U}_{\text{MC}}(\hat{\mathbf{z}}(\mathbf{a}))}_{\text{Gated epistemic bonus}}$$

- **When surprise is low** ($s_t <$ `epistemic_min_surprise`, e.g., `0.5`): the epistemic term is completely inactive, so planning stays pure goal-directed MPC.
- **When surprise is high**: the planner slightly favors trajectories that are both goal-directed and informative under the current predictor's uncertainty, reducing repeated stalled attempts when dynamics have shifted. (`epistemic_sign` defaults to `-1.0` for exploration bonus and can be flipped to `+1.0` for a conservative risk penalty.)

### Module 3: Multi-Step Autoregressive Consistency & Error-Prioritized Replay (`use_multistep_replay`)
Upstream `OpTTA` minimizes a **1-step teacher-forced** prediction loss averaged uniformly over a 5-segment FIFO buffer. That leaves multi-step compounding error unpenalized and treats easy, redundant segments identically to high-error transition events.

Module 3 replaces that grounding loss—using **only the current episode's buffer $\mathcal{B}_{\text{ep}}$** (no stale pre-shift clean buffer)—with a **surprise-prioritized multi-step rollout loss** ($H_i \le 3$):
$$\mathcal{L}_{\text{ground}}(\mathcal{B}_{\text{ep}}; \theta) = \sum_{i \in \mathcal{B}_{\text{ep}}} w_i \, \frac{1}{H_i}\sum_{h=1}^{H_i} \left\|\hat{z}_{i,h} - \operatorname{sg}(z_{i,h})\right\|_2^2, \qquad w_i = \frac{(e_i + \epsilon)^\gamma}{\sum_j (e_j + \epsilon)^\gamma}$$

- **Multi-step consistency ($H_i \le 3$):** forces weight updates to preserve autoregressive rollouts matching the predictor's context window, directly limiting trajectory divergence during planning.
- **Error-prioritized weighting ($\gamma = 1.0$; set $\gamma = 0.0$ for uniform ablation):** concentrates gradient capacity on segments where the predictor was actually surprised (such as new contacts or shifted dynamics).

---

## 3. One Episode Step, End-to-End

During an episode in [`scripts/audit_official_optta.py`](../scripts/audit_official_optta.py):

1. **Observe & Plan (`_solve_cem_optta`):** Run `CEMPlanner` (`200` samples, `30` elites, `10` iters, `warm_start = True`, AdaJEPA staged $2^t$ objective) through the current predictor. If `epistemic_weight > 0` and `current_surprise >= epistemic_min_surprise`, compute $\mathcal{U}_{\text{MC}}$ on the 30 elites and rerank them with $G(\mathbf{a})$.
2. **Snapshot for Prospective Audit:** Record pre-update predictor weights so the prospective on-policy faithfulness audit evaluates strictly unseen future actions.
3. **Execute & Buffer:** Apply the first action block (`rh = 1`), observe real frames $o_{t+1}$, and call `LucidTTAv3Adapter.add_segment`, which measures the new segment's prequential loss $e_t$ and stores it alongside the buffer segment.
4. **Precision-Weighted Update (`LucidTTAv3Adapter.step`):**
   - Compute $s_t$, `lr_eff`, and `rho_eff` (Module 1).
   - Compute the multi-step error-prioritized grounding loss $\mathcal{L}_{\text{ground}}$ on $\mathcal{B}_{\text{ep}}$ (Module 3) and the upstream optimistic cost gradient $g_J$ on the cached CEM population.
   - Combine gradients with upstream `OpTTA`'s exact gradient-norm balancing ($\alpha_t = \rho_{\text{eff}}\,\|g_{\text{pred}}\|_2 / (\|g_J\|_2 + \epsilon)$) and take `steps = 1` Adam update.
   - Log `lucid_v3_surprise`, `lucid_v3_lr_eff`, `lucid_v3_rho_eff`, and `lucid_v3_epistemic_u`.
5. **Episode End — Clean Reset & Independent Audit:** Evaluate the **external frozen `SegmentationProbe` v2** on both prospective on-policy rollouts and the fixed matched-state held-out audit set (`matched_baseline_miou` identical across every arm). Reset predictor weights, optimizer state, and surprise buffers bit-for-bit before the next episode.

---

## 4. Evolution from v1/v2 → v3

Earlier prototypes (`Lucid-TTA` v1 and v2, preserved in [`lucid_tta.py`](../src/lucid_jepa/steering/lucid_tta.py) and documented in [PHASE3_PILOT_REPORT.md](PHASE3_PILOT_REPORT.md)) tested a **passive safety brake** on top of a custom LoRA `OpTTA` re-implementation. Audits revealed three concrete reasons to replace that design with **v3**:

| Aspect | `Lucid-TTA` v1 / v2 *(Superseded)* | `Lucid-TTA v3` *(Current Primary)* |
| :--- | :--- | :--- |
| **Underlying `OpTTA` base** | Custom LoRA (`action_encoder` + `adaLN`), fixed unnormalized `α = 0.05` (`400×` too large) | Verbatim `third_party/optta` (`layers[-1] + norm + pred_proj`, `lr = 5e-5`, gradient-norm-balanced `α_t`) |
| **Primary anti-drift mechanism** | PCGrad + backtracking against a **clean pre-shift `B_ref` buffer** (rejected valid shift updates: `2.78/3` backtracks, `SR = 0.00` on `pusht_shift_v2`) | **Prequential surprise gating** ($s_t$) + **current-episode multi-step replay** ($\mathcal{B}_{\text{ep}}$, $H \le 3$) — zero stale pre-shift anchor |
| **Planning-side coupling** | Virtual physics lookahead $U_{\text{steer}}$ (`2×` extra rollouts) + Z-score reranking | Zero-training **surprise-gated MC-Dropout** $\mathcal{U}_{\text{MC}}$ on final CEM elites (`BatchNorm1d` frozen) |
| **Exact parity with `OpTTA`** | No (different scope, LR, `rh`, and scaling) | **Yes** — bit-for-bit identical when v3 flags are disabled (`test_lucid_v3_disabled_matches_official_optta_bit_for_bit`) |

---

## 5. Where This Lives in the Repo

- **`Lucid-TTA v3` adapter:** [`src/lucid_jepa/steering/lucid_v3.py`](../src/lucid_jepa/steering/lucid_v3.py)
- **Verbatim upstream `OpTTA` wrapper:** [`src/lucid_jepa/steering/optta_official.py`](../src/lucid_jepa/steering/optta_official.py) (loads unmodified `third_party/optta/`)
- **Default config:** [`configs/steering/lucid_tta_v3.yaml`](../configs/steering/lucid_tta_v3.yaml)
- **Audit runner & multi-seed sweep orchestrator:** [`scripts/audit_official_optta.py`](../scripts/audit_official_optta.py) and [`scripts/run_lucid_v3_sweep.py`](../scripts/run_lucid_v3_sweep.py)
- **Unit tests:** [`tests/test_lucid_v3.py`](../tests/test_lucid_v3.py) and [`tests/test_optta_official.py`](../tests/test_optta_official.py)
- **Legacy v1/v2 & oracle ablation (kept for reproducibility):** [`src/lucid_jepa/steering/lucid_tta.py`](../src/lucid_jepa/steering/lucid_tta.py), [`src/lucid_jepa/steering/replay_buffer.py`](../src/lucid_jepa/steering/replay_buffer.py), [`src/lucid_jepa/steering/oracle_tta.py`](../src/lucid_jepa/steering/oracle_tta.py)
- **Related docs:** [OFFICIAL_OPTTA_AUDIT.md](OFFICIAL_OPTTA_AUDIT.md) · [NOVELTY_ANALYSIS.md](NOVELTY_ANALYSIS.md) · [L40S_RUNBOOK.md](L40S_RUNBOOK.md) · [RESEARCH_SPEC.md](RESEARCH_SPEC.md)
