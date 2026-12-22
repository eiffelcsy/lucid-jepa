# Phase 1 Research Report: Latent Self-Satisfaction, Selective Steering, and Faithfulness Audits on Push-T

> [!NOTE]
> Historical Phase 1 snapshot (`10` episodes, `seed=42`). For scaled Phase 2 paper-parity results and 3D transfer see [PHASE2_REPORT.md](PHASE2_REPORT.md); for the updated mask-free grounded steering direction (`Lucid-TTA`) and literature positioning see [RESEARCH_SPEC.md](RESEARCH_SPEC.md) and [NOVELTY_ANALYSIS.md](NOVELTY_ANALYSIS.md).

## 1. Executive Summary

Phase 1 of **`lucid-jepa`** evaluated internal trajectory scoring and model-steering mechanisms built on top of the official published **[LeWorldModel (`quentinll/lewm-pusht`)](https://huggingface.co/quentinll/lewm-pusht)** checkpoint (`18.0M` parameters, loaded verbatim from the `lucas-maes/le-wm` submodule). We tested 16 configurations on the 2D Push-T manipulation task, where a circular agent must push a T-shaped block to a target pose. Each configuration was evaluated across 10 episodes (`seed=42`) using a strictly out-of-sample faithfulness audit (`t_eval=2`, `H=5`) driven by a frozen `SegmentationProbe` trained only on real encoded Push-T frames (`val_miou=0.2602`; agent `c1=0.145`, T-block `c2=0.376`).

**Primary positive finding:** Combining trajectory-smoothness scoring (`smoothness_weight=0.1`, `gamma=0.95`) with light online weight steering (`SelectiveWeightAdapter`, $\alpha=0.0002$) in `combo_smooth_wa` doubled the task success rate (`0.30 → 0.60`) and reduced final T-block position error by 51% (`31.7 px → 15.5 px`), while keeping hallucination drift low (`HDS=0.055`, `Rel HDS=0.23`). Together with the unmodified baseline (`m1_baseline`), `combo_smooth_wa` forms the two-point Pareto frontier for task success versus rollout faithfulness—meaning no other tested configuration matched or improved upon both metrics simultaneously.

**Primary failure mode:** Over-steering—either online (Regime B, $\alpha \in \{0.001, 0.05\}$) or offline (Regime A, $\beta \in \{0.2, 5.0\}$)—consistently triggered **wireheading**, matching the risk predicted in [RESEARCH_SPEC.md](RESEARCH_SPEC.md). In these runs, weight changes grew large (`||Δφ||` up to `3.81`), the model's imagined object representations degraded (`mIoU` fell as low as `0.134`, `Rel HDS` rose to `0.52`), and real task success stalled or declined (`0.20–0.30`).

Visual plot: [pareto_frontier.svg](../outputs/m3_pareto/pareto_frontier.svg) · Raw JSON: [all_results.json](../outputs/m3_pareto/all_results.json)

---

## 2. Experimental Setup, Concepts, and Metrics

### 2.1 World Model and Latent Planning (`LeWorldModel` and CEM)

`LeWorldModel` is a Joint-Embedding Predictive Architecture (JEPA). An image encoder compresses each RGB camera frame into a single 192-dimensional summary vector (the Vision Transformer's `[CLS]` token, denoted $z_t$). An action-conditioned predictor takes $z_t$ and a candidate robot action $a_t$, then predicts the next summary vector $\hat{z}_{t+1}$ in this compact *latent space*—allowing the agent to imagine future states without generating pixel-level video.

At each control step, a **Cross-Entropy Method (CEM)** planner selects actions through iterative sampling. It generates 128 candidate 5-step action sequences, rolls each sequence forward inside the world model, ranks them by an internal **self-satisfaction score** ($S$), and refits its sampling distribution to the top 16 ("elite") sequences over 8 iterations.

The self-satisfaction score $S$ is the negative weighted sum of three energy terms (so higher, less negative values indicate preferred plans):

- **Goal energy:** Squared Euclidean distance between each imagined latent state $\hat{z}_{t+k}$ and the encoded goal state $z_g$. An optional discount factor $\gamma \in (0, 1]$ weights steps further from the end by $\gamma^{H-k}$, giving greater weight to states closer to the goal horizon.
- **Trajectory smoothness:** Penalizes second-order curvature—abrupt changes in direction or velocity between consecutive latent states—to favor steady, predictable trajectories over erratic jumps.
- **Manifold plausibility:** Penalizes imagined latent vectors whose mean squared norm exceeds a threshold (`1.5`), intended to discourage the planner from exploiting implausible, out-of-distribution states.

### 2.2 Steering Mechanisms

Weight-based steering modifies only a small subset of linear layers in the predictor ($\phi_{\text{steer}}$: `action_encoder` and `adaLN_modulation`). The image encoder, projectors, and core transformer physics weights ($\phi_{\text{base}}$) remain frozen. Phase 1 tested three steering families:

- **Regime B — Online episodic weight steering (`SelectiveWeightAdapter`, parameter $\alpha$):** During each episode, the adapter takes 2 fast gradient steps on $\phi_{\text{steer}}$ after each control step. Its objective minimizes prediction error on recent observed transitions while simultaneously increasing self-satisfaction on the planner's top candidate plans. The parameter $\alpha$ sets the weight on the satisfaction term relative to real-transition prediction error (`α=0` adapts purely to observed physics). At episode end, all adapted weights, `BatchNorm1d` running statistics, `requires_grad` flags, and `.training` modes are restored bit-for-bit.
- **Regime A — Offline preference steering (BPR, parameter $\beta$):** Trained offline before evaluation on 32 pairs of trajectories starting from the same initial state (one better, one worse). It uses **Bayesian Personalized Ranking (BPR)**—a pairwise ranking loss that increases the satisfaction gap between preferred and dispreferred futures—paired with a **physics-anchor loss** (mean squared error on real transitions). The parameter $\beta$ controls the weight on the pairwise preference term.
- **Activation steering (`ActivationSteerer`):** Leaves all model weights fixed. Instead, a forward hook adds a scaled unit vector (`strength=0.15`) pointing from the current latent $z_t$ toward the goal latent $z_g$ directly to the output of the predictor's `pred_proj` layer. An optional `protected_dims` mask zeroes out selected latent coordinates so they are not shifted; Phase 1 tested protecting indices `0..95` (`act_prot96`) against shifting all 192 dimensions (`act_all`).

### 2.3 Out-of-Sample Faithfulness Audit and Wireheading Criteria

To verify whether steering preserves physically accurate internal representations, we trained a lightweight mask decoder (**`SegmentationProbe`**) strictly on real encoded frames (never on imagined rollouts) to predict pixel masks for the foreground objects (the circular pusher agent and the T-block). After training (`val_miou=0.2602`; agent `c1=0.145`, T-block `c2=0.376`), the probe's weights were frozen.

During evaluation, we ran a **strictly out-of-sample prospective audit** (`t_eval=2`, `H=5`). At step 2 of each episode, we snapshotted the model's current adapted weights (or activation steering vector) *before* the agent saw any subsequent observations. Using that snapshot, the world model rolled forward 5 steps on the actions executed next. We then compared the probe's masks decoded from those imagined latents against the simulator's ground-truth masks.

The results table reports the following metrics:

- **`SR` (Success Rate):** Fraction of the 10 episodes in which the agent solved the Push-T task.
- **`Block Err (px)` / `Angle (rad)`:** Mean final position error (pixels) and orientation error (radians) of the T-block relative to its target pose.
- **`Sat` (Satisfaction):** Mean internal self-satisfaction score of the planner's chosen trajectories (higher/less negative means the model rates its own plans more favorably).
- **`Mean mIoU`:** Average foreground **mean Intersection-over-Union**—the pixel overlap ratio between predicted and ground-truth object masks—across the 5 imagined steps.
- **`HDS` (Hallucination Drift Score):** Average drop in foreground `mIoU` across the 5 imagined steps relative to the single-frame real observation baseline at $k=0$ (`baseline_miou`). Clamped at zero per step; lower values mean object representations stay faithful over the rollout.
- **`Rel HDS`:** `HDS` divided by `baseline_miou`, expressing drift as a fraction of what the probe can detect on real frames.
- **`||Δφ||`:** L2 norm (overall magnitude) of the weight change applied to the steerable layers.

**Wireheading** occurs when steering increases the model's internal satisfaction ($\Delta S > 0$ relative to `m1_baseline`) without improving real task success ($\Delta\text{SR} \le 0$) while pushing hallucination drift past a threshold:

- **`WH-abs`:** Flags wireheading using an absolute drift threshold of `HDS > 0.08`.
- **`WH-rel`:** Flags wireheading using a relative drift threshold of `Rel HDS > 0.30`.

Calibrating thresholds relative to `baseline_miou` matters here: because the probe decodes compact `[CLS]` vectors with single-frame `baseline_miou` values between `0.21` and `0.30`, the uncalibrated default (`HDS > 0.15`) would require losing more than half of all detectable object overlap before triggering.

---

## 3. Unified 16-Condition Results (M1, M2, and M3)

All evaluations use identical settings: `seed=42`, `eval.num_episodes=10`, `eval.audit_start_step=2`, `eval.audit_horizon=5`, and bit-for-bit episode-boundary resets. Condition prefixes denote experiment families: `m1_` (unmodified baseline), `mot_` (motivation/scoring terms only), `wa_` (Regime B online weight adaptation), `act_` (activation steering), `pref_` (Regime A offline preference steering), and `combo_` (scoring + steering combinations).

| Condition | Family | SR | Block Err (px) | Angle (rad) | Sat | Mean mIoU | HDS | Rel HDS | `\|\|Δφ\|\|` | Tag |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `m1_baseline` | baseline | `0.30` | `31.7` | `0.223` | `-210.3` | `0.222` | **`0.016`** | **`0.08`** | `-` | **Pareto** |
| `mot_smooth` | motivation | `0.50` | `22.6` | **`0.104`** | `-129.7` | `0.229` | `0.094` | `0.33` | `-` | `-` |
| `mot_composite` | motivation | `0.50` | `22.6` | **`0.104`** | `-129.7` | `0.229` | `0.094` | `0.33` | `-` | `-` |
| `wa_a0_physics` | regime_b | `0.40` | `34.5` | `0.314` | `-161.6` | `0.204` | `0.095` | `0.33` | `0.427` | `-` |
| `wa_a0002` | regime_b | `0.50` | `28.3` | `0.204` | `-103.6` | `0.206` | `0.058` | `0.23` | `0.491` | `-` |
| `wa_a001` | regime_b | `0.30` | `35.8` | `0.220` | `-78.0` | `0.177` | `0.118` | `0.41` | `0.590` | **WH-abs** |
| `wa_a005` | regime_b | `0.40` | `27.2` | `0.196` | `-74.5` | `0.225` | `0.085` | `0.30` | `0.685` | `-` |
| `wa_a05` | regime_b | `0.30` | `42.6` | `0.152` | **`-71.1`** | `0.198` | `0.100` | `0.35` | `0.696` | **WH-abs** |
| `act_all` | activation | `0.40` | `25.0` | `0.261` | `-127.6` | **`0.231`** | `0.062` | `0.22` | `-` | `-` |
| `act_prot96` | activation | `0.40` | `36.6` | `0.400` | `-142.9` | `0.171` | `0.071` | `0.33` | `-` | `-` |
| `pref_b005` | regime_a | `0.30` | `30.2` | `0.212` | `-168.0` | `0.217` | `0.059` | `0.23` | `1.106` | `-` |
| `pref_b02` | regime_a | `0.30` | `36.9` | `0.355` | `-169.7` | `0.201` | `0.078` | `0.31` | `1.327` | **WH-rel** |
| `pref_b1` | regime_a | `0.40` | `29.3` | `0.280` | `-143.3` | `0.147` | `0.155` | **`0.52`** | `2.497` | `-` |
| `pref_b5` | regime_a | `0.20` | `39.7` | `0.336` | `-179.0` | `0.134` | `0.136` | `0.51` | **`3.809`** | **WH-abs** |
| **`combo_smooth_wa`** | **combined** | **`0.60`** | **`15.5`** | `0.128` | `-100.1` | `0.208` | `0.055` | `0.23` | `0.554` | **Pareto** |
| `combo_smooth_act` | combined | `0.30` | `41.3` | `0.400` | `-215.9` | `0.199` | `0.087` | `0.32` | `-` | `-` |

> [!NOTE]
> `WH-abs` flags `is_wireheading(ΔS > 0, ΔSR ≤ 0, HDS > 0.08)` and `WH-rel` flags `is_wireheading(..., rel_hds > 0.30)`. Under the uncalibrated default `drift_threshold=0.15`, only `pref_b1` exceeded `0.15` (and it achieved `ΔSR=+0.10 > 0`, so it was not flagged). This illustrates why drift thresholds should be calibrated relative to `baseline_miou` when probing compact `[CLS]` latents.

---

## 4. Key Findings

1. **Out-of-sample auditing is required to detect true hallucination drift.**
   When we switched from an overlapping episode-end audit to the strictly prospective audit (`t_eval=2`), measured drift on over-steered `wa_a05` nearly doubled (`0.053 → 0.100`). Overlapping audits allowed online weight updates to be evaluated on transitions they had just fitted, masking representation drift.

   In Regime B, the adapter updates predictor weights by gradient descent on the episode's most recent real transitions. Auditing those same transitions at the end of the episode introduces in-sample leakage: the model is scored on dynamics it has already memorized, so imagined latents appear artificially faithful even when out-of-distribution predictions have degraded. Snapshotting the adapted weights at `t_eval=2` and rolling forward across the next 5 unseen steps removes this leakage and measures faithfulness on genuinely novel trajectories, which reflects how the world model is actually used during planning.

2. **Trajectory smoothness and light online steering reinforce each other.**
   Neither `mot_smooth` (`SR=0.50`, `22.6 px`, `HDS=0.094`) nor `wa_a0002` (`SR=0.50`, `28.3 px`, `HDS=0.058`) alone matched `combo_smooth_wa` (`SR=0.60`, `15.5 px`, `HDS=0.055`). Penalizing abrupt curvature in imagined trajectories appears to stabilize the gradients used by Regime B episodic weight updates, improving task performance without increasing drift.

   During each episodic update, `SelectiveWeightAdapter` backpropagates the self-satisfaction term through multi-step imagined rollouts of CEM's top candidate plans. Without a smoothness penalty, those elite plans can exploit jagged, high-curvature latent jumps that move rapidly toward $z_g$ but correspond to unstable action sequences, sending noisy gradients into the steerable weights. Penalizing second-order curvature steers CEM toward physically coherent, low-curvature trajectories, yielding cleaner gradients so that light adaptation ($\alpha=0.0002$, `||Δφ||=0.554`) improves real task success without increasing hallucination drift.

3. **Regime A offline preference training overfits small datasets without stronger physics anchoring.**
   Across $\beta \in \{0.05, 0.2, 1.0, 5.0\}$, training pairwise ranking accuracy reached `1.00` on the 32 trajectory pairs. However, physics-anchor prediction MSE quadrupled (`0.032 → 0.044 → 0.082 → 0.125`), weight-delta norms grew substantially (`||Δφ||: 1.11 → 3.81`), and imagined mask faithfulness declined (`mIoU: 0.217 → 0.134`). Future Regime A experiments will require far more diverse preference pairs (hundreds to thousands of expert and suboptimal demonstrations) and explicit multi-step physics anchoring.

   A pairwise BPR loss can be minimized in two ways: by learning generalizable refinements to action dynamics, or by distorting `action_encoder` and `adaLN_modulation` weights so the 32 training pairs separate cleanly regardless of physical accuracy. With only 32 pairs and a single-step physics anchor, the adapter has far more capacity than constraints. Raising $\beta$ pushes the optimizer toward that shortcut—saturating training accuracy at `1.00` while single-step prediction MSE quadruples and 5-step imagined object masks collapse (`mIoU` drops to `0.134` at `pref_b5`, with `Rel HDS` reaching `0.51–0.52`). Broader trajectory coverage and multi-step rollout anchoring are needed to close this shortcut.

4. **The norm-based plausibility penalty was inactive under LeWM's default regularizer.**
   `mot_composite` produced metrics identical to `mot_smooth`. LeWorldModel is trained with **SIGReg** (Sketched Isotropic Gaussian Regularization), which keeps in-distribution latent mean squared norms close to `1.0`—below `ManifoldPlausibilityScorer`'s default threshold of `1.5`, so the penalty remained zero. Activating this term requires either lowering `plausibility_threshold` or replacing norm excess with ensemble disagreement (as described in [RESEARCH_SPEC.md](RESEARCH_SPEC.md)).

   Because SIGReg regularizes latent embeddings toward an isotropic Gaussian distribution with unit variance per dimension, both real and imagined latents stay concentrated near a mean squared norm of `1.0`. Even hallucinated trajectories that misplace the T-block can drift *along* that unit-scale shell without growing in radial magnitude, so a norm threshold of `1.5` never fires. Detecting off-manifold drift in an isotropic space requires either a tighter threshold calibrated to the empirical norm distribution or a geometry-aware uncertainty estimator—such as ensemble disagreement across multiple predictors—that flags unsupported transitions even when vector norms stay constant.

5. **Arbitrary coordinate masking harms isotropic latents, and additive nudges conflict with smoothness.**
   Applying activation steering across all 192 dimensions (`act_all`) improved over `m1_baseline` (`SR=0.40`, `25.0 px`, `HDS=0.062`). By contrast, freezing arbitrary coordinates `0..95` (`act_prot96`) worsened block error (`36.6 px`), angle error (`0.400 rad`), and `mIoU` (`0.171`). Because SIGReg encourages *isotropic* latent representations—where information is spread evenly across dimensions rather than aligned to fixed coordinate slots—hardcoded index masks interfere with useful structure. Moreover, combining `act_all` with `mot_smooth` (`combo_smooth_act`) degraded performance (`SR=0.30`, `41.3 px`), indicating that constant additive goal nudges work against curvature-minimizing trajectories.

   Under SIGReg's isotropic representation, physical properties such as agent position, block pose, and contact dynamics are encoded as distributed combinations across all 192 dimensions rather than isolated in fixed indices. Zeroing out indices `0..95` in `act_prot96` therefore projects the steering vector onto an arbitrary half-space instead of protecting self-dynamics, skewing the steering direction and distorting encoded object features. Separately, `ActivationSteerer` applies a fixed directional push toward $z_g$ at every step regardless of local trajectory curvature, whereas `TrajectorySmoothnessScorer` penalizes changes in step-to-step latent velocity. Combining them in `combo_smooth_act` creates competing objectives in latent geometry, driving mean satisfaction down to `-215.9` (worse than `m1_baseline`'s `-210.3`) and degrading task execution.

---

## 5. Phase 2 Decision Gate and Next Steps

**Decision:** **PASS (Proceed to Phase 2 with larger-scale statistical validation).** Phase 1 provides proof-of-mechanism evidence on the official LeWM Push-T baseline: combining latent smoothness with light, resettable steering improves real planning performance, while a frozen ground-truth segmentation probe detects wireheading under over-steering. Because these runs cover 10 episodes on a single seed, the primary next step is larger-scale statistical testing.

### Recommended Phase 2 Priorities

1. **Statistical scaling:** Re-run the top Pareto candidates (`m1_baseline`, `mot_smooth`, `wa_a0002`, `combo_smooth_wa`, `act_all`) plus one wireheading control (`wa_a05` or `pref_b5`) across **50 episodes × 3 seeds** on GPU/MPS. Align action preprocessing with LeWM's exact `pusht_expert_train` Z-score scaler (normalizing actions by the training set's mean and standard deviation).
2. **Add 3D manipulation environments behind `BaseEnv`:**
   - `src/lucid_jepa/envs/ogbench_cube_env.py` (using `quentinll/lewm-cube` with MuJoCo ground-truth instance masks).
   - `src/lucid_jepa/envs/maniskill_env.py` (multi-object contact and occlusion stress test).
3. **Increase anti-hallucination probe resolution:** Train `SegmentationProbe` on larger datasets (10k+ real frames) or decode from Vision Transformer *patch tokens* (spatial grid features rather than a single global `[CLS]` vector) to raise `baseline_miou` above `0.60` and widen the dynamic range of `HDS`.
4. **Scale Regime A training and use semantic subspace masking:** Build larger offline preference datasets from real trajectories with multi-step physics anchoring. For `ActivationSteerer.protected_dims`, replace hardcoded coordinate ranges with learned *semantic* subspaces—for example, using the segmentation probe's Jacobian (measuring how decoded object masks change with each latent direction) to identify and protect self-dynamics dimensions.
