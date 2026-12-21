"""Tests for M7 semantic subspace projection, step schedules, and Regime A v2."""

from __future__ import annotations

import torch

from lucid_jepa.models import JEPAWorldModel, build_official_lewm
from lucid_jepa.motivation import CompositeSatisfactionScorer
from lucid_jepa.probes import SegmentationProbe
from lucid_jepa.steering import ActivationSteerer, SelectiveWeightAdapter
from lucid_jepa.steering.subspace import compute_probe_jacobian_subspace


def _make_tiny_lewm() -> JEPAWorldModel:
    lewm = build_official_lewm(
        action_dim=2,
        history_size=3,
        embed_dim=16,
        encoder_cfg={
            "size": "tiny",
            "patch_size": 8,
            "image_size": 32,
            "pretrained": False,
            "use_mask_token": False,
            "hidden_size": 16,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "intermediate_size": 32,
        },
        predictor_cfg={
            "depth": 2,
            "heads": 2,
            "mlp_dim": 32,
            "dim_head": 16,
            "dropout": 0.0,
            "emb_dropout": 0.0,
        },
        action_encoder_cfg={"input_dim": 2, "smoothed_dim": 2, "emb_dim": 16, "mlp_scale": 2},
        projector_cfg={"hidden_dim": 32, "use_batch_norm": True},
        pred_proj_cfg={"hidden_dim": 32, "use_batch_norm": True},
    )
    return JEPAWorldModel(lewm=lewm, latent_dim=16, history_size=3)


def test_subspace_orthogonality_and_schedule() -> None:
    torch.manual_seed(0)
    probe = SegmentationProbe(
        latent_dim=16, num_classes=3, mask_size=16, base_channels=16, arch="legacy_deconv"
    )
    z_samples = torch.randn(10, 16)
    basis, s_vals = compute_probe_jacobian_subspace(
        probe, z_samples, target_classes=(1, 2), top_k=4, max_samples=6
    )
    assert basis.shape == (16, 4)
    assert s_vals.shape == (4,)
    assert torch.allclose(basis.T @ basis, torch.eye(4), atol=1e-5)

    steerer = ActivationSteerer(
        steering_vector=torch.randn(16),
        strength=1.0,
        protected_basis=basis,
        step_schedule="linear_decay",
        horizon_scale=4,
    )
    ref = torch.zeros(1, 16)
    d0 = steerer._masked_delta(ref)
    d1 = steerer._masked_delta(ref)
    assert d0 is not None and d1 is not None
    # Strictly orthogonal to protected semantic subspace
    assert torch.allclose(basis.T @ d0, torch.zeros(4), atol=1e-5)
    # Linear decay shrinks magnitude on subsequent step
    assert d1.norm() < d0.norm()
    # Reset clears counter
    steerer.reset()
    assert steerer._horizon_step == 0


def test_regime_a_v2_multistep_anchor_and_early_stopping() -> None:
    torch.manual_seed(42)
    model = _make_tiny_lewm()
    scorer = CompositeSatisfactionScorer.from_weights()
    adapter = SelectiveWeightAdapter(rank=4, alpha=1.0, lr=2e-2, weight_decay=1e-3)

    val_data = {
        "z_anchor_obs": torch.randn(6, 5, 16),
        "anchor_actions": torch.randn(6, 5, 2),
        "z_anchor_next": torch.randn(6, 5, 16),
        "z_0_pairs": torch.randn(6, 16),
        "pos_actions": torch.randn(6, 5, 2),
        "neg_actions": torch.randn(6, 5, 2),
        "z_goal_pairs": torch.randn(6, 16),
    }

    with adapter:
        adapter.apply(model)
        metrics = adapter.preference_update(
            z_anchor_obs=torch.randn(12, 5, 16),
            anchor_actions=torch.randn(12, 5, 2),
            z_anchor_next=torch.randn(12, 5, 16),
            z_0_pairs=torch.randn(12, 16),
            pos_actions=torch.randn(12, 5, 2),
            neg_actions=torch.randn(12, 5, 2),
            z_goal_pairs=torch.randn(12, 16),
            scorer=scorer,
            beta=0.1,
            multi_step_anchor=True,
            batch_size=4,
            epochs=3,
            val_data=val_data,
            anchor_mse_tolerance=1.5,
            use_adamw=True,
        )
        assert "val/pred_rollout_mse" in metrics
        assert "val/base_pred_rollout_mse" in metrics
        assert "val/bpr_acc" in metrics
        # Early stopping gate guarantees accepted val MSE stays within tolerance
        assert metrics["val/pred_rollout_mse"] <= metrics["val/base_pred_rollout_mse"] * 1.5 + 1e-6
