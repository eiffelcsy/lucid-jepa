# Research Specification: Latent Self-Satisfaction & Faithfulness in JEPA World Models

## 1. Base Architecture & Notation

Let $o_t \in \mathbb{R}^{3 \times H_{\text{img}} \times W_{\text{img}}}$ be an RGB observation and $a_t \in \mathbb{R}^{d_a}$ be a continuous robot action.
- **Encoder:** $E_\theta: \mathcal{O} \to \mathbb{R}^d$ maps observations to compact latent states $z_t = E_\theta(o_t)$.
- **Action-Conditioned Predictor:** $P_\phi(z_t, a_t) \to \hat{z}_{t+1}$ autoregressively rolls out a candidate action sequence $\mathbf{a}_{t:t+H-1}$ to produce an imagined trajectory $\hat{\mathbf{z}} = (\hat{z}_{t+1}, \dots, \hat{z}_{t+H})$, with $\hat{z}_t \equiv z_t$.
- **Parameter Partition:** Predictor weights are split into frozen physics weights $\phi_{\text{base}}$ and steerable weights $\phi_{\text{steer}}$ (restricted to the action encoder and AdaLN modulation layers). An episodic steering update adds a temporary delta $\Delta \phi$ to $\phi_{\text{steer}}$, which resets to $0$ at episode termination.

**Base JEPA Training Objective:**
$$\mathcal{L}_{\text{JEPA}}(\theta, \phi) = \frac{1}{H} \sum_{k=1}^{H} \left\| \hat{z}_{t+k} - \text{sg}\big(E_\theta(o_{t+k})\big) \right\|_2^2 + \lambda_{\text{reg}} \mathcal{L}_{\text{SIGReg}}(Z)$$
where $\text{sg}(\cdot)$ is stop-gradient and $\mathcal{L}_{\text{SIGReg}}(Z)$ is Sketched Isotropic Gaussian Regularization to prevent representation collapse.

---

## 2. Internal "Self-Satisfaction" Signal (Mental Imagery Objective)

Analogous to athletic visualization and Active Inference, the world model evaluates an imagined latent rollout $\hat{\mathbf{z}}$ toward a goal latent $z_g = E_\theta(o_g)$ via a scalar **Self-Satisfaction Score** $S(\hat{\mathbf{z}}, z_g) = -E_{\text{sat}}(\hat{\mathbf{z}}, z_g)$, defined as the negative sum of three internal energies:

$$S(\hat{\mathbf{z}}, z_g) = -\Big( w_g E_{\text{goal}}(\hat{\mathbf{z}}, z_g) + w_f E_{\text{flow}}(\hat{\mathbf{z}}) + w_p E_{\text{plaus}}(\hat{\mathbf{z}}) \Big)$$

1. **Goal-Attractor Energy ($E_{\text{goal}}$):** Rewards imagined trajectories that converge smoothly to the preferred goal prior:
   $$E_{\text{goal}}(\hat{\mathbf{z}}, z_g) = \sum_{k=1}^{H} \gamma^{H-k} \left\| \hat{z}_{t+k} - z_g \right\|_2^2, \quad \gamma \in (0, 1]$$
2. **Trajectory Flow / Straightness Energy ($E_{\text{flow}}$):** Penalizes second-order latent curvature (jagged, erratic, or discontinuous mental rollouts), encouraging geometrically straight, controllable paths:
   $$E_{\text{flow}}(\hat{\mathbf{z}}) = \sum_{k=1}^{H-1} \left\| (\hat{z}_{t+k+1} - \hat{z}_{t+k}) - (\hat{z}_{t+k} - \hat{z}_{t+k-1}) \right\|_2^2$$
3. **Manifold Plausibility Energy ($E_{\text{plaus}}$):** Penalizes out-of-distribution drift during imagination. Under an isotropic Gaussian latent prior (SIGReg), a lightweight proxy is the squared norm excess or ensemble disagreement $\mathcal{U}(\cdot)$:
   $$E_{\text{plaus}}(\hat{\mathbf{z}}) = \sum_{k=1}^{H} \mathcal{U}(\hat{z}_{t+k}), \quad \text{e.g., } \mathcal{U}(z) = \frac{1}{M}\sum_{m=1}^{M} \left\| \hat{z}^{(m)} - \bar{z} \right\|_2^2$$

**Planning via Mental Rehearsal (CEM):**
At control step $t$, the planner selects actions maximizing internal satisfaction:
$$\mathbf{a}^*_{t:t+H-1} = \arg\max_{\mathbf{a}} \; S\Big(\hat{\mathbf{z}}_{\phi + \Delta\phi}(z_t, \mathbf{a}), \; z_g\Big)$$

---

## 3. Weight Steering Update Rules (Preventing Wireheading)

Directly maximizing $S(\hat{\mathbf{z}}, z_g)$ with respect to predictor weights risks **wireheading** (warping physics so poor actions appear to reach $z_g$). We evaluate two anchored steering regimes on $\Delta\phi$ (keeping $\phi_{\text{base}}$ frozen):

### Regime A: Preference-Aligned Steering (Offline / Few-Shot)
Given pairs of viable ($\tau^+$) and unviable ($\tau^-$) trajectories from identical or similar initial states, optimize $\Delta\phi$ to sharpen the satisfaction margin between viable and unviable futures while anchoring real transition accuracy:
$$\mathcal{L}_{\text{pref}}(\Delta\phi) = \underbrace{\mathbb{E}_{(z,a,z') \sim \mathcal{D}} \left\| P_{\phi+\Delta\phi}(z, a) - z' \right\|_2^2}_{\text{Physics Anchor}} - \beta \, \mathbb{E}_{(\tau^+, \tau^-)} \log \sigma\!\Big( S\big(\hat{\mathbf{z}}_{\phi+\Delta\phi}(\tau^+), z_g\big) - S\big(\hat{\mathbf{z}}_{\phi+\Delta\phi}(\tau^-), z_g\big) \Big) + \lambda_\phi \| \Delta\phi \|_2^2$$

### Regime B: Episodic Test-Time Steering (Online)
Using the current episode's observed transitions $\mathcal{B}_{\text{ep}}$ and top-$K$ candidate plans from CEM, take $N$ fast gradient steps on $\Delta\phi$ (resetting $\Delta\phi \leftarrow 0$ after the episode):
$$\Delta\phi \leftarrow \Delta\phi - \eta \nabla_{\Delta\phi} \left( \mathcal{L}_{\text{pred}}(\mathcal{B}_{\text{ep}}; \phi+\Delta\phi) - \alpha \, \mathbb{E}_{\mathbf{a} \sim \pi_{\text{CEM}}}\!\big[ S(\hat{\mathbf{z}}_{\phi+\Delta\phi}(z_t, \mathbf{a}), z_g) \big] + \lambda_\phi \| \Delta\phi \|_2^2 \right)$$
Here $\alpha \ge 0$ explicitly controls the trade-off between pure physics adaptation ($\alpha = 0$) and optimistic mental-imagery steering ($\alpha > 0$).

---

## 4. Anti-Hallucination Audit: Multi-Step Segmentation Faithfulness

To detect whether steering induces latent hallucinations (e.g., erasing obstacles or losing object identity), we train a lightweight frozen-backbone segmentation probe $D_\psi: \mathbb{R}^d \to [0,1]^{C \times H_m \times W_m}$ **strictly on encoded real observations** $z_t = E_\theta(o_t)$ against simulator ground-truth instance masks $M_t$, then freeze $D_\psi$.

During rollout evaluation, we execute actions in MuJoCo, record ground-truth masks $M_{t+1:t+H}$, and decode predicted masks from **imagined** latents $\hat{M}_{t+k} = D_\psi(\hat{z}_{t+k})$.

1. **Horizon-$k$ Foreground Object Faithfulness:**
   $$\text{mIoU}_{\text{obj}}(k) = \frac{1}{|\mathcal{I}_{\text{obj}}|} \sum_{c \in \mathcal{I}_{\text{obj}}} \frac{\left| \hat{M}_{t+k}^{(c)} \cap M_{t+k}^{(c)} \right|}{\left| \hat{M}_{t+k}^{(c)} \cup M_{t+k}^{(c)} \right|}$$
   where $\mathcal{I}_{\text{obj}}$ is the set of active interactable object instances + robot end-effector (excluding static background).
2. **Hallucination Drift Score (HDS):** Measures object-permanence decay across the imagination horizon relative to single-frame perception ($k=0$):
   $$\text{HDS}(H) = \frac{1}{H} \sum_{k=1}^{H} \max\!\Big(0, \; \text{mIoU}_{\text{obj}}(0) - \text{mIoU}_{\text{obj}}(k)\Big)$$
3. **Wireheading Criterion:** A steering configuration is flagged as wireheading if increasing $\alpha$ or $\beta$ yields higher internal satisfaction ($\Delta S > 0$) while decreasing or stalling real task success ($\Delta \text{SR} \le 0$) and increasing $\text{HDS}(H)$ above a tolerance threshold $\tau_{\text{drift}}$.