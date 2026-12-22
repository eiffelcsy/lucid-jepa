# Architecture Overview

## 1. Dataflow

The system wraps the official **`lucas-maes/le-wm`** submodule (`third_party/le-wm`) verbatim via `importlib` so upstream `JEPA`, `ARPredictor`, `Embedder`, `MLP` (`BatchNorm1d`), and `SIGReg` execute unchanged.

In the **deployable inner loop (mask-free)**, internal self-satisfaction ($S$) and weight-steering grounding signals ($g_{\text{phys}}$, replay breakage $E_{\text{ground}}$ on unlabeled $\mathcal{B}_{\text{ref}}$, and rollout stability $U_{\text{steer}}$ / $\mathcal{U}_{\text{MC}}$) operate purely on latent vectors and real transitions — **requiring zero segmentation masks**. Outside the agent, a frozen real-only **`SegmentationProbe` v2** acts as an **independent external auditor** running prospective and matched-state off-policy evaluations against simulator ground-truth masks.

```mermaid
flowchart LR
    Obs["o_t, o_g (RGB)"] --> Enc["HF ViTModel + BatchNorm MLP Projector"]
    Enc -->|"z_t, z_g (192-D)"| Pred["LeWM ARPredictor + pred_proj (phi_base frozen, phi_steer LoRA)"]
    Pred -->|"z_hat_{t+1:t+H}"| Sat["Grounded Satisfaction S_lucid (Goal + Smooth + Plaus/U_ground)"]
    Sat -->|"S_lucid(a)"| CEM["CEM Planner & Grounded Action Proposal"]
    CEM -->|"candidate actions"| Pred
    CEM -->|"a_t*"| Env["Env (Dummy / Push-T / Two-Room / Cube / LIBERO)"]
    Env -->|"o_{t+1}, B_ep transitions"| Ground["Mask-Free Weight-Steering Grounding (Lucid-TTA: g_phys, B_ref, U_steer)"]
    Ground -->|"grounded delta_phi, alpha_t"| Pred
    Ground -.->|"U_steer / MC-Dropout"| Sat
    Env -.->|"GT M_{t+1}"| Audit["Independent Faithfulness Audit (mIoU, HDS, ΔHDS, Centroid, Miss)"]
    Pred -.->|"prospective / matched z_hat"| Probe["External Frozen SegmentationProbe v2 (coord_res_unet)"]
    Probe -.->|"M_hat_{t+k}"| Audit
```

*(An optional probe-guided oracle variant feeds `SegmentationProbe`'s Jacobian basis `U` from `subspace.py` into `ActivationSteerer` or optimistic gradient projection for controlled ablations only.)*

## 2. Frozen vs. Adapted Weights & Components

| Module / Component | Submodule / Implementation | Base Pretraining | Episodic Steering (`Lucid-TTA` / Regime B) | Audit / Eval |
| :--- | :--- | :--- | :--- | :--- |
| `lewm.encoder` | HF `ViTModel` (`tiny`, patch 14, 224×224) | Trained (upstream LeWM) | **Frozen** | **Frozen** |
| `lewm.projector` | `MLP` (`BatchNorm1d`) | Trained | **Frozen** (`eval()` mode) | **Frozen** |
| `lewm.pred_proj` | `MLP` (`BatchNorm1d`) | Trained | **Frozen** (`eval()` mode) | **Frozen** |
| `lewm.predictor` | `transformer.layers.*.attn`, `.mlp`, `pos_embedding` | Trained | **Frozen** ($\phi_{\text{base}}$) | **Frozen** |
| `lewm.action_encoder` | `Embedder` (`patch_embed` + `embed` MLP) | Trained | **Episodically adapted** ($\Delta\phi$ via LoRA on `nn.Linear`) | Reset bit-for-bit to $\phi_{\text{base}}$ |
| `lewm.predictor` | `transformer.layers.*.adaLN_modulation` | Trained (AdaLN-Zero init) | **Episodically adapted** ($\Delta\phi$ via LoRA on `nn.Linear`) | Reset bit-for-bit to $\phi_{\text{base}}$ |
| `MC-Dropout` | `nn.Dropout` submodules inside `lewm.predictor` | Upstream `dropout=0.1` | Toggled `.train()` **only** during $\mathcal{U}_{\text{MC}}$ sampling | Restored to `.eval()` immediately |
| `Lucid-TTA` grounding | `g_phys` vs `g_goal` projection, $\mathcal{B}_{\text{ref}}$ breakage, $U_{\text{steer}}$ stability | Uses unlabeled real transitions only | Active during episodic updates (mask-free) | Read-only $\mathcal{B}_{\text{ref}}$; reset at episode end |
| `ActivationSteerer` | Forward hook on `lewm.<target_layer>` (default `pred_proj`) | N/A | Masked or `P_⊥`-projected vector + optional decay schedule | Hook removed on `reset()` |
| `subspace.py` | SVD of frozen probe mass + `(x, y)` centroid Jacobians | Computed offline (oracle / ablation) | Optional `P_⊥ = I - U U^T` projection | Frozen basis tensor |
| `SegmentationProbe` v2 | `coord_res_unet` (or legacy `legacy_deconv`) $D_\psi$ | Trained offline on **detached real** $z_t$ | **Not used** by mask-free `Lucid-TTA` | **Independent frozen auditor** |

### Supported Environments (`src/lucid_jepa/envs/`)
- `DummyMovingObjectEnv` — zero-dependency 2D CPU smoke-test environment.
- `PushTEnv` (`pusht_env.py`) — 2D planar pushing with Pymunk physics, exact `pusht_expert_train` Z-score scaler, and `reset_from_states(...)` manifest replay.
- `TwoRoomEnv` (`tworoom_env.py`) — 2D navigation with dividing wall obstacle (`swm/TwoRoom-v1` or dependency-free builtin backend) for wall-phasing hallucination audits.
- `OGBenchCubeEnv` (`ogbench_cube_env.py`) — 3D MuJoCo manipulation matching `quentinll/lewm-cube` with native MuJoCo segmentation masks.
- `LIBEROEnv` (`libero_env.py`) — 3D multi-object manipulation (`libero_goal` / `libero_spatial`, lazy imports for L40S execution).

> [!IMPORTANT]
> Official LeWM uses `nn.BatchNorm1d` in `projector` / `pred_proj` and `dropout=0.1` in `ARPredictor`. `SelectiveWeightAdapter.apply()` switches the model to `.eval()` and saves every submodule's original `.training` flag so test-time steering never mutates running statistics and works safely with batch size 1. `rollout_with_mc_dropout` toggles `.train()` strictly on `nn.Dropout` submodules inside `lewm.predictor` and restores original modes inside a `finally:` block.

## 3. Tensor Shape Contracts

| Stage | Tensor | Shape | Dtype |
| :--- | :--- | :---: | :--- |
| Environment obs | `obs_rgb` | `(3, H, W)` | `float32` (ImageNet-normalized) |
| Environment mask | `gt_instance_mask` | `(H_m, W_m)` | `int64` (`0` = background) |
| Encoded latent | `z_t` / `z_seq` | `(B, D)` / `(B, T, D)` | `float32` |
| Actions | `actions` | `(B, H, A)` | `float32` |
| Rollout output | `z_hat_seq` | `(B, H, D)` | `float32` |
| MC-Dropout trajectories | `mc_trajs` | `(M, B, H, D)` | `float32` |
| Satisfaction score | `SatisfactionOutput.score` | `(B,)` | `float32` |
| Probe logits | `probe(z)` | `(..., C, H_m, W_m)` | `float32` |
| Probe masks | `probe.predict_masks(z)` | `(..., H_m, W_m)` | `int64` |
| Subspace basis | `protected_basis` ($U$) | `(D, K)` | `float32` (orthonormal columns) |

## 4. Reset & Lifecycle Guarantees

- `SelectiveWeightAdapter.apply(model)` snapshots exact `base_weights`, `requires_grad` flags, and `.training` modes before freezing the model in `eval()` mode and allocating low-rank `lora_A` / `lora_B` pairs.
- `SelectiveWeightAdapter.episodic_update(...)` / `preference_update(...)` attach temporary forward hooks during gradient updates, then remove hooks and call `sync_weights()` for zero-overhead rollouts.
- `SelectiveWeightAdapter.reset()` restores bit-for-bit original weights (`torch.equal`), original `requires_grad` flags, and original `.training` modes.
- **MC-Dropout safety:** `JEPAWorldModel.rollout_with_mc_dropout(...)` never enables `.train()` on `BatchNorm1d`, `encoder`, `projector`, or `pred_proj`, guaranteeing zero running-stat drift across episodes.
- **Replay buffer isolation:** The reference buffer $\mathcal{B}_{\text{ref}}$ used by mask-free `Lucid-TTA` is strictly read-only, sourced from unlabeled non-eval real trajectories (disjoint from `eval_episodes`).
- `ActivationSteerer.reset()` removes the registered forward hook handle and clears the horizon step counter.
- `CEMPlanner.reset()` clears warm-start action means at episode boundaries.
