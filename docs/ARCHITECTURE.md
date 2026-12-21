# Architecture Overview

## 1. Dataflow

The baseline wraps the official **[`lucas-maes/le-wm`](https://github.com/lucas-maes/le-wm)** submodule (`third_party/le-wm`) directly via `importlib` so upstream `JEPA`, `ARPredictor`, `Embedder`, `MLP` (`BatchNorm1d`), and `SIGReg` run verbatim. The planning loop operates purely in latent space while `SegmentationProbe` audits imagined trajectories in parallel against simulator ground-truth instance masks:

```mermaid
flowchart LR
    Obs["o_t, o_g (RGB)"] --> Enc["HF ViTModel + BatchNorm MLP Projector"]
    Enc -->|"z_t, z_g"| Pred["Official LeWM ARPredictor + pred_proj + Steering"]
    Pred -->|"z_hat_{t+1:t+H}"| Sat["SelfSatisfactionScorer"]
    Sat -->|"S(z_hat, z_g)"| CEM["CEMPlanner"]
    CEM -->|"candidate actions"| Pred
    CEM -->|"a_t*"| Env["Env (Dummy / Push-T / MuJoCo)"]
    Env -->|"o_{t+1}, M_{t+1}"| Audit["Faithfulness Audit (mIoU, Dice, HDS)"]
    Pred -.->|"z_hat_{t+k}"| Probe["Frozen SegmentationProbe D_psi"]
    Probe -.->|"M_hat_{t+k}"| Audit
```

## 2. Frozen vs. Adapted Weights

| Module (`lewm.*`) | Component / Submodule | Base Training | Episodic Steering | Audit / Eval |
| :--- | :--- | :--- | :--- | :--- |
| `lewm.encoder` | HF `ViTModel` (`tiny`, patch 14, 224×224) | Trained (official LeWM loss, `stop_grad=False`) | **Frozen** | **Frozen** |
| `lewm.projector` | `MLP` (`BatchNorm1d`) | Trained (running stats updated) | **Frozen** (`eval()` mode) | **Frozen** |
| `lewm.pred_proj` | `MLP` (`BatchNorm1d`) | Trained (running stats updated) | **Frozen** (`eval()` mode) | **Frozen** |
| `lewm.predictor` | `transformer.layers.*.attn`, `.mlp`, `pos_embedding` | Trained | **Frozen** ($\phi_{\text{base}}$) | **Frozen** |
| `lewm.action_encoder` | `Embedder` (`patch_embed` + `embed` MLP) | Trained | **Episodically adapted** ($\Delta\phi$ via LoRA on `nn.Linear`) | Reset to exact $\phi_{\text{base}}$ |
| `lewm.predictor` | `transformer.layers.*.adaLN_modulation` | Trained (AdaLN-Zero init) | **Episodically adapted** ($\Delta\phi$ via LoRA on `nn.Linear`) | Reset to exact $\phi_{\text{base}}$ |
| `ActivationSteerer` | Forward hook on `lewm.<target_layer>` (default `pred_proj`) | N/A | Masked vector added (`protected_dims` zeroed) | Hook removed on `reset()` |
| `SegmentationProbe` | ConvTranspose mask decoder $D_\psi$ | Trained separately on **detached real** $z_t$ | **Frozen** | **Frozen** |

> [!IMPORTANT]
> Official LeWM uses `nn.BatchNorm1d` in `projector` / `pred_proj` and `dropout=0.1` in `ARPredictor`. `SelectiveWeightAdapter.apply()` switches the model to `.eval()` and saves every submodule's original `.training` flag so test-time steering never mutates running statistics and works safely with batch size 1.

> [!NOTE]
> Published LeWM trains end-to-end **without stop-gradient** (`stop_grad: false` in `configs/model/lewm.yaml`). You can toggle `model.stop_grad=true` for ablations against the stop-gradient formulation in [RESEARCH_SPEC.md](RESEARCH_SPEC.md).

## 3. Tensor Shape Contracts

| Stage | Tensor | Shape | Dtype |
| :--- | :--- | :--- | :--- |
| Environment obs | `obs_rgb` | `(3, H, W)` | `float32` in `[0, 1]` |
| Environment mask | `gt_instance_mask` | `(H_m, W_m)` | `int64` (`0` = background) |
| Encoded latent | `z_t` / `z_seq` | `(B, D)` / `(B, T, D)` | `float32` |
| Actions | `actions` | `(B, H, A)` | `float32` |
| Rollout output | `z_hat_seq` | `(B, H, D)` | `float32` |
| Satisfaction score | `SatisfactionOutput.score` | `(B,)` | `float32` |
| Probe logits | `probe(z)` | `(..., C, H_m, W_m)` | `float32` |
| Probe masks | `probe.predict_masks(z)` | `(..., H_m, W_m)` | `int64` |

## 4. Reset & Lifecycle Guarantees

- `SelectiveWeightAdapter.apply(model)` snapshots exact `base_weights`, `requires_grad` flags, and `.training` modes before freezing the model in `eval()` mode and allocating low-rank `lora_A` / `lora_B` pairs.
- `SelectiveWeightAdapter.episodic_update(...)` attaches temporary forward hooks during gradient updates, then removes hooks and calls `sync_weights()` for zero-overhead rollouts.
- `SelectiveWeightAdapter.reset()` restores bit-for-bit original weights (`torch.equal`), original `requires_grad` flags, and original `.training` modes.
- `ActivationSteerer.reset()` removes the registered forward hook handle.
- `CEMPlanner.reset()` clears warm-start action means at episode boundaries.
