# Research Specification: Latent Self-Satisfaction, Mask-Free Grounded Steering, and Faithfulness Audits in JEPA World Models

## 1. Base Architecture & Motivation

`lucid-jepa` investigates latent mental rehearsal in pixel-free Joint-Embedding Predictive Architectures (JEPAs), built on the official **`lucas-maes/le-wm`** baseline (`LeWorldModel`). Inspired by how internal reward/confidence cues help guide planning and continued rehearsal of viable actions during mental imagery without rewriting physical perception, we study how to supply both **intrinsic self-satisfaction** and **physical grounding** signals to a latent world model while preventing **optimistic latent wireheading**.

Let $o_t \in \mathbb{R}^{3 \times H_{\text{img}} \times W_{\text{img}}}$ be an RGB observation and $a_t \in \mathbb{R}^{d_a}$ be a continuous robot action.
- **Encoder:** $E_\theta: \mathcal{O} \to \mathbb{R}^d$ maps observations to compact latent states $z_t = E_\theta(o_t)$ (for `LeWorldModel`, the 192-D `[CLS]` token projected via a `BatchNorm1d` MLP).
- **Action-Conditioned Predictor:** $P_\phi(z_{t-L+1:t}, a_{t-L+1:t}) \to \hat{z}_{t+1}$ (with history window up to $L=3$) autoregressively rolls out a candidate action sequence $\mathbf{a}_{t:t+H-1}$ to produce an imagined trajectory $\hat{\mathbf{z}} = (\hat{z}_{t+1}, \dots, \hat{z}_{t+H})$, with $\hat{z}_t \equiv z_t$.
- **Parameter Partition:** Predictor weights are split into frozen physics weights $\phi_{\text{base}}$ (encoder, projectors, `BatchNorm1d` running stats, and transformer attention/MLP layers) and steerable conditioning weights $\phi_{\text{steer}}$ (restricted to `action_encoder` and `adaLN_modulation` `nn.Linear` layers). An episodic steering update applies a low-rank delta $\Delta\phi$ to $\phi_{\text{steer}}$, which resets bit-for-bit to $0$ at episode termination.

**Base JEPA Training Objective (Upstream `LeWorldModel`):**
$$\mathcal{L}_{\text{JEPA}}(\theta, \phi) = \frac{1}{H} \sum_{k=1}^{H} \left\| \hat{z}_{t+k} - \text{sg}\big(E_\theta(o_{t+k})\big) \right\|_2^2 + \lambda_{\text{reg}} \mathcal{L}_{\text{SIGReg}}(Z)$$
where $\mathcal{L}_{\text{SIGReg}}(Z)$ is Sketched Isotropic Gaussian Regularization preventing representation collapse (note: published `LeWorldModel` trains with `stop_grad=False`).

---

## 2. Internal Self-Satisfaction & Grounded Action-Proposal Rehearsal

The world model evaluates an imagined latent rollout $\hat{\mathbf{z}}$ toward a goal latent $z_g = E_\theta(o_g)$ via a scalar **Self-Satisfaction Score** $S(\hat{\mathbf{z}}, z_g) = -E_{\text{sat}}(\hat{\mathbf{z}}, z_g)$, defined as the negative weighted sum of three internal energies:

$$S(\hat{\mathbf{z}}, z_g) = -\Big( w_g E_{\text{goal}}(\hat{\mathbf{z}}, z_g) + w_f E_{\text{flow}}(\hat{\mathbf{z}}) + w_p E_{\text{plaus}}(\hat{\mathbf{z}}) \Big)$$

1. **Goal-Attractor Energy ($E_{\text{goal}}$):**
   - *Discounted trajectory mode (`terminal_only=False`):*
     $$E_{\text{goal}}(\hat{\mathbf{z}}, z_g) = \sum_{k=1}^{H} \gamma^{H-k} \left\| \hat{z}_{t+k} - z_g \right\|_2^2, \quad \gamma \in (0, 1]$$
   - *Terminal-step paper-parity mode (`terminal_only=True`, matching `third_party/le-wm/jepa.py:criterion`):*
     $$E_{\text{goal}}(\hat{\mathbf{z}}, z_g) = \left\| \hat{z}_{t+H} - \text{sg}(z_g) \right\|_2^2$$

2. **Trajectory Flow / Smoothness Energy ($E_{\text{flow}}$):**
   With latent acceleration $a_k = (\hat{z}_{t+k+1} - \hat{z}_{t+k}) - (\hat{z}_{t+k} - \hat{z}_{t+k-1})$ ($\hat{z}_t \equiv z_t$), Phase 2 showed that standard L2 curvature hurts 3D hybrid-contact manipulation (e.g., grasp/lift phase transitions on OGBench-Cube, exact McNemar $p = 0.03125$). We therefore support three modes:
   - *`l2`:* $\sum_k \|a_k\|_2^2$ (best suited to smooth planar motion).
   - *`huber`:* $\sum_k \psi_\delta(\|a_k\|_2)$, quadratic below $\delta$ and linear above, avoiding excessive penalties on discrete contact transitions.
   - *`trimmed`:* sums $\|a_k\|_2^2$ after dropping the top `trim_k` largest curvature steps per rollout, allowing sharp phase switches while suppressing sustained jitter.

3. **Manifold Plausibility & Epistemic Uncertainty Energy ($E_{\text{plaus}}$):**
   - *Empirical `SIGReg`-calibrated norm excess (`EmpiricalPlausibilityScorer`):* standardizes each latent coordinate by training-set $(\mu, \sigma)$ and penalizes excess above the empirical 95th percentile (`q95`, e.g., `1.2603` on Push-T, `1.2461` on Cube — replacing Phase 1's inactive hardcoded `1.5` threshold).
   - *MC-Dropout disagreement (`MCDropoutUncertaintyScorer`):* toggles `.train()` strictly on `nn.Dropout` submodules inside `lewm.predictor` (keeping `BatchNorm1d` frozen in `.eval()`) to estimate epistemic uncertainty with zero extra training:
     $$\mathcal{U}_{\text{MC}}(\hat{\mathbf{z}}) = \frac{1}{H}\sum_{k=1}^{H} \frac{1}{M}\sum_{m=1}^{M} \left\| \hat{z}^{(m)}_{t+k} - \bar{z}_{t+k} \right\|_2^2$$
   - *Weight-update rollout stability ($U_{\text{steer}}$, mask-free grounding signal):* takes one fast pure-physics step $\phi' = \phi + \Delta\phi_{\text{phys}}$ on recent real transitions and measures how much a candidate plan's imagined trajectory shifts:
     $$U_{\text{steer}}(\mathbf{a}) = \frac{1}{H}\sum_{k=1}^{H} \left\| \hat{z}^{(\phi)}_{t+k}(\mathbf{a}) - \hat{z}^{(\phi')}_{t+k}(\mathbf{a}) \right\|_2^2$$
     Trajectories in well-constrained physical regions remain stable under real-transition updates ($U_{\text{steer}}$ small); brittle, hallucination-prone trajectories shift sharply ($U_{\text{steer}}$ large).

### Grounded Satisfaction & Action-Proposal Rehearsal
Rather than directing all intrinsic satisfaction into predictor weights (which risks corrupting physics), we form a **physically grounded satisfaction score**:
$$S_{\text{lucid}}(\mathbf{a}) = S\big(\hat{\mathbf{z}}_{\phi+\Delta\phi}(z_t, \mathbf{a}),\, z_g\big) - \lambda_u \, U_{\text{ground}}(\mathbf{a})$$
where $U_{\text{ground}}(\mathbf{a})$ is $U_{\text{steer}}(\mathbf{a})$ and/or $\mathcal{U}_{\text{MC}}(\hat{\mathbf{z}})$. Planning via CEM maximizes $S_{\text{lucid}}$:
$$\mathbf{a}^*_{t:t+H-1} = \arg\max_{\mathbf{a}} \; S_{\text{lucid}}(\mathbf{a})$$
The elite sequences ranked by $S_{\text{lucid}}$ also serve to shape subsequent candidate proposals (e.g., grounded CEM warm-start / amortized proposal prior), reinforcing further imagination of *grounded* high-satisfaction actions without distorting the world model's dynamics.

---

## 3. Weight Steering Regimes (Preventing Optimistic Latent Wireheading)

Directly maximizing $S(\hat{\mathbf{z}}, z_g)$ with respect to predictor weights risks **optimistic latent wireheading** — warping $\phi_{\text{steer}}$ so poor actions appear to reach $z_g$ in imagination while failing in reality. All steering updates restrict edits to $\phi_{\text{steer}}$ (`action_encoder` + `adaLN_modulation`, keeping $\phi_{\text{base}}$ frozen and resetting at episode end).

### Regime A (v2): Offline Multi-Step Anchored Preference Steering
Given paired viable ($\tau^+$) and unviable ($\tau^-$) trajectories from matched initial states and a disjoint validation split, optimize $\Delta\phi$ with an **`H`-step autoregressive rollout anchor** (closing the 1-step overfitting shortcut identified in Phase 1) and validation-MSE early stopping:
$$\mathcal{L}_{\text{pref}}^{(H)}(\Delta\phi) = \underbrace{\mathbb{E}_{\tau \sim \mathcal{D}} \left\| \hat{\mathbf{z}}_{\phi+\Delta\phi}(z_0, \mathbf{a}_{0:H-1}) - \text{sg}(z_{1:H}) \right\|_2^2}_{\text{Multi-Step Physics Anchor}} - \beta \, \mathbb{E}_{(\tau^+, \tau^-)} \log \sigma\!\Big( m \cdot \big(S(\hat{\mathbf{z}}_{\phi+\Delta\phi}(\tau^+), z_g) - S(\hat{\mathbf{z}}_{\phi+\Delta\phi}(\tau^-), z_g)\big) \Big) + \lambda_\phi \| \Delta\phi \|_F^2$$
*(Always evaluate alongside a $\beta = 0$ pure multi-step anchor control to isolate the contribution of the BPR preference margin.)*

### Regime B: Ungrounded Optimistic Test-Time Steering (`OpTTA` Baseline)
Using the current episode's observed transitions $\mathcal{B}_{\text{ep}}$ and top-$K$ CEM candidate plans, take $N$ fast gradient steps on $\Delta\phi$:
$$\Delta\phi \leftarrow \Delta\phi - \eta \nabla_{\Delta\phi} \left( \mathcal{L}_{\text{pred}}(\mathcal{B}_{\text{ep}}; \phi+\Delta\phi) - \alpha \, \mathbb{E}_{\mathbf{a} \sim \pi_{\text{CEM}}}\!\big[ S(\hat{\mathbf{z}}_{\phi+\Delta\phi}(z_t, \mathbf{a}), z_g) \big] + \lambda_\phi \| \Delta\phi \|_F^2 \right)$$
- Setting $\alpha = 0$ recovers prediction-only TTA (`AdaJEPA`, `arXiv:2606.32026`).
- Setting $\alpha > 0$ recovers ungrounded optimistic TTA (closely aligned with `OpTTA`, `arXiv:2610.35636`, CoRL 2026), which we use as the **wireheading baseline** when $\alpha$ is pushed high.

### Regime C (`Lucid-TTA`): Mask-Free Physically Grounded Steering *(Primary Direction)*
To keep optimistic steering grounded **without requiring simulator segmentation masks at training or deployment time**, `Lucid-TTA` extracts its physical-grounding signal directly from **weight-steering dynamics on unlabeled real transitions** $\mathcal{B}_{\text{ep}} \cup \mathcal{B}_{\text{ref}}$ (where $\mathcal{B}_{\text{ref}}$ is a small fixed replay buffer of real trajectories):

1. **Physics-vs-Goal Gradient Conflict Gating & Projection:**
   Compute the two steering gradients on $\phi_{\text{steer}}$:
   $$g_{\text{phys}} = \nabla_{\phi_{\text{steer}}} \mathcal{L}_{\text{pred}}^{(H)}(\mathcal{B}_{\text{ep}} \cup \mathcal{B}_{\text{ref}}), \qquad g_{\text{goal}} = \nabla_{\phi_{\text{steer}}} \big(-S(\hat{\mathbf{z}}_{\text{elites}}, z_g)\big)$$
   When $\cos(g_{\text{phys}}, g_{\text{goal}}) < 0$, improving imagined goal satisfaction directly fights real observed dynamics. `Lucid-TTA` projects out the conflicting component (weight-space PCGrad):
   $$g_{\text{goal}}^{\perp} = g_{\text{goal}} - \frac{\min(0,\, \langle g_{\text{goal}}, g_{\text{phys}} \rangle)}{\|g_{\text{phys}}\|_2^2 + \epsilon} \, g_{\text{phys}}$$
2. **Multi-Step Replay-Physics Breakage ($E_{\text{ground}}$):**
   Measure how much a tentative optimistic update $\Delta\phi_{\text{opt}}$ degrades real multi-step prediction on $\mathcal{B}_{\text{ref}}$:
   $$E_{\text{ground}}(\Delta\phi_{\text{opt}}) = \mathcal{L}_{\text{pred}}^{(H)}\!\big(\mathcal{B}_{\text{ref}};\, \phi + \Delta\phi_{\text{opt}}\big) - \mathcal{L}_{\text{pred}}^{(H)}\!\big(\mathcal{B}_{\text{ref}};\, \phi\big)$$
   Updates that increase replay breakage beyond tolerance $\tau_{\text{ref}}$ are damped or rejected via backtracking.
3. **Adaptive Grounding-Gated Optimism ($\alpha_t$):**
   Scale the optimistic step weight downward whenever gradient conflict, replay breakage, or rollout instability ($U_{\text{steer}}$ / $\mathcal{U}_{\text{MC}}$) rises:
   $$\alpha_t = \alpha_0 \cdot \mathbf{1}\!\big[E_{\text{ground}} \le \tau_{\text{ref}}\big] \cdot \exp\!\Big(-\gamma_u \, \text{ReLU}\big(U_{\text{ground}}(\hat{\mathbf{z}}_{\text{elites}}) - \tau_U\big) - \gamma_g \, \max\!\big(0, -\cos(g_{\text{phys}}, g_{\text{goal}})\big)\Big)$$

> **Anti-Circularity Constraint (Avoiding the Malleability Trap):** Grounding must never be defined as *"ease of reaching $z_g$"* (small $\|\Delta\phi\|$ alone), because poorly constrained out-of-distribution latent regions are easiest to bend. Every grounding signal above measures **agreement with real multi-step transitions** ($g_{\text{phys}}$, $\mathcal{B}_{\text{ref}}$, and $\phi$ vs. $\phi+\Delta\phi_{\text{phys}}$ stability).

### Optional Variants & Activation Steering
- **Probe-Guided Oracle Variant (Ablation Only):** When simulator masks are available offline, one may additionally project optimistic latent gradients onto the frozen probe-Jacobian nullspace $P_\perp = I - U U^\top$ (where $U \in \mathbb{R}^{D \times K}$ spans top-$K$ SVD directions of foreground mass and `(x, y)` centroid Jacobians) and add unsupervised mass/obstacle conservation penalties:
  $$\mathcal{L}_{\text{cons}}(\hat{\mathbf{z}}) = \sum_{k=1}^{H} \sum_{c \in \mathcal{I}_{\text{obj}}} \Big(\bar{p}_c(D_\psi(\hat{z}_{t+k})) - \bar{p}_c(D_\psi(z_t))\Big)^2, \qquad \mathcal{L}_{\text{obs}}(\hat{\mathbf{z}}) = \sum_{k=1}^{H} \Big\langle p_{\text{agent}}(D_\psi(\hat{z}_{t+k})),\, p_{\text{wall}}(D_\psi(z_t)) \Big\rangle$$
  This variant is strictly an **upper-bound / ablation comparison** against mask-free `Lucid-TTA`, so the main method carries zero simulator-mask dependency.
- **Inference-Time Activation Steering (`ActivationSteerer`):** Adds a masked or subspace-projected steering vector $v_{\text{proj}} = v - U (U^\top v)$ to `lewm.pred_proj` with optional horizon-decaying schedule (`constant`, `linear_decay`, `exp_decay`), modifying zero weights.

---

## 4. Independent Anti-Hallucination Audit: Multi-Step Segmentation Faithfulness

To evaluate mask-free `Lucid-TTA` without circularity, the frozen-backbone **`SegmentationProbe` v2** (`coord_res_unet`, $D_\psi: \mathbb{R}^d \to [0,1]^{C \times H_m \times W_m}$) serves strictly as an **independent external auditor**: it is trained offline solely on detached, real encoded observations $z_t = E_\theta(o_t)$ against simulator ground-truth instance masks $M_t$, then permanently frozen.

We evaluate imagined latents $\hat{z}_{t+k}$ using **two confound-free protocols**:
1. **Strictly Prospective On-Policy Audit:** Snapshot adapted weights/steering vectors at step $t_{\text{eval}}$ *before* observing future frames, roll forward $H$ executed actions, and score decoded masks $\hat{M}_{t+k} = D_\psi(\hat{z}_{t+k})$ against $M_{t+k}$ (eliminating in-sample leakage).
2. **Matched-State Off-Policy Audit:** Evaluate every condition's snapshot on an identical fixed held-out audit set of unseen $H$-step rollouts (`*_audit_100.pt`), ensuring bit-identical `baseline_miou` ($k=0$) across conditions and eliminating planner-induced state-mismatch confounding.

### Audit Metrics
1. **Horizon-$k$ Foreground Object Faithfulness (`mIoU` / `Dice`):** Excluding static background (`class 0`).
2. **Hallucination Drift Score (`HDS` and `Rel HDS`):**
   $$\text{HDS}(H) = \frac{1}{H} \sum_{k=1}^{H} \max\!\Big(0, \; \text{mIoU}_{\text{obj}}(0) - \text{mIoU}_{\text{obj}}(k)\Big), \qquad \text{Rel HDS} = \frac{\text{HDS}(H)}{\max(\text{mIoU}_{\text{obj}}(0), 10^{-6})}$$
3. **Localization & Permanence Diagnostics:** Per-class mask **centroid error (px)** (robust for small objects such as the 11-pixel Push-T agent), **missing-object rate**, and (on obstacle benchmarks such as `Two-Room`) **wall-phasing rate**.
4. **`[CLS]` Bottleneck Ceiling Diagnostic:** Compares the 192-D `[CLS]` probe against a spatial `16×16` patch-token probe on real $k=0$ frames to separate encoder information loss from decoder capacity.
5. **Domain-Invariant Wireheading Criterion (`wh_delta` / `wh_delta_ci`):** Because absolute `HDS` varies across domains (e.g., `m1_baseline` Cube already sits at `0.1565 > 0.08`), wireheading is gated on **paired baseline-relative drift**:
   $$\Delta S > 0, \qquad \Delta\text{SR} \le 0, \qquad \Delta\text{HDS} = \text{HDS}_{\text{cond}} - \text{HDS}_{\text{base}} > \tau_\delta$$
   with paired bootstrap 95% confidence intervals (`ci_low > 0` for strict drift significance; note that `wh_ci_strict` must likewise require point-estimate $\Delta\text{SR} \le 0$ or $\text{CI}_{\text{high}}(\Delta\text{SR}) \le 0$ rather than $\text{CI}_{\text{low}}(\Delta\text{SR}) \le 0$).
