"""Unit tests for the verbatim official ``akshaymete/optta`` wrapper."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from lucid_jepa.models import JEPAWorldModel, build_official_lewm
from lucid_jepa.steering.optta_official import OfficialOpTTAAdapter, apply_optta_corruption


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
            "dropout": 0.1,
            "emb_dropout": 0.0,
        },
        action_encoder_cfg={
            "input_dim": 2,
            "smoothed_dim": 2,
            "emb_dim": 16,
            "mlp_scale": 2,
        },
        projector_cfg={"hidden_dim": 32, "use_batch_norm": True},
        pred_proj_cfg={"hidden_dim": 32, "use_batch_norm": True},
    )
    return JEPAWorldModel(lewm=lewm, latent_dim=16, history_size=3)


@pytest.mark.parametrize("schedule", ["const", "increasing"])
def test_official_optta_adapter_step_and_exact_reset(schedule: str) -> None:
    torch.manual_seed(0)
    wm = _make_tiny_lewm()
    wm.eval()
    wm.requires_grad_(False)
    orig_state = {k: v.detach().clone() for k, v in wm.state_dict().items()}
    orig_modes = {k: m.training for k, m in wm.named_modules()}

    adapter = OfficialOpTTAAdapter(
        wm,
        lr=1e-3,
        steps=1,
        buffer_size=5,
        rho=1.0,
        schedule=schedule,
        schedule_steps=10,
        pool="all",
        elites=4,
    )
    tr = wm.lewm.predictor.transformer
    expected_n = (
        len(list(tr.layers[-1].parameters()))
        + len(list(tr.norm.parameters()))
        + len(list(wm.lewm.pred_proj.parameters()))
    )
    assert len(adapter.pred_params) == expected_n

    # Capture real PlanContext through CostModel.get_cost
    obs = torch.randn(1, 8, 1, 3, 32, 32)
    goal = torch.randn(1, 8, 1, 3, 32, 32)
    cands = torch.randn(1, 8, 4, 2)
    costs = adapter.cost_model.get_cost({"pixels": obs, "goal": goal}, cands)
    assert costs.shape == (1, 8)
    ctx = adapter.cost_model.last
    assert ctx is not None

    frames = torch.randn(1, 2, 3, 32, 32)
    acts = torch.randn(1, 1, 2)
    adapter.add_segment(frames, acts)
    recs0 = adapter.step(ctx, episode=0, replan=0)
    assert len(recs0) == 1
    if schedule == "increasing":
        assert recs0[0]["rho_eff"] == 0.0
        assert recs0[0]["alpha"] == 0.0
    else:
        assert recs0[0]["rho_eff"] == 1.0
        assert recs0[0]["alpha"] > 0.0

    # Second step ensures increasing schedule ramps above zero
    adapter.add_segment(torch.randn(1, 2, 3, 32, 32), torch.randn(1, 1, 2))
    recs1 = adapter.step(ctx, episode=0, replan=1)
    assert recs1[0]["alpha"] > 0.0
    assert adapter.delta_l2_norm() > 0.0

    # Snapshot / restore roundtrip
    snap = adapter.snapshot_adapted_weights()
    delta_before = adapter.delta_l2_norm()
    adapter.reset()
    assert adapter.delta_l2_norm() == 0.0
    for k, orig_t in orig_state.items():
        assert torch.equal(wm.state_dict()[k], orig_t), f"Mismatch after reset: {k}"
    for k, orig_m in orig_modes.items():
        assert dict(wm.named_modules())[k].training == orig_m

    adapter.load_adapted_weights(snap)
    assert abs(adapter.delta_l2_norm() - delta_before) < 1e-6
    adapter.reset()


def test_apply_optta_corruption_shapes_and_bounds() -> None:
    rng = np.random.default_rng(42)
    img = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
    for name, level in (("none", None), ("blur", 4.0), ("dark", 0.5), ("snp", 0.05)):
        out = apply_optta_corruption(img, name, level, rng=np.random.default_rng(0))
        assert out.shape == img.shape
        assert out.dtype == np.uint8
    assert np.array_equal(apply_optta_corruption(img, "none", None), img)
    assert apply_optta_corruption(img, "dark", 0.5).mean() < img.mean()
