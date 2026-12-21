"""Tests for M5 Probe v2 (CoordConv ResUNet), diagnostics, empirical & MC-Dropout scorers."""

from __future__ import annotations

import torch
import torch.nn as nn

from lucid_jepa.models import JEPAWorldModel, build_official_lewm
from lucid_jepa.motivation import EmpiricalPlausibilityScorer, MCDropoutUncertaintyScorer
from lucid_jepa.probes import SegmentationProbe, compute_rollout_faithfulness


def _make_tiny_lewm_with_dropout() -> JEPAWorldModel:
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
            "dropout": 0.2,
            "emb_dropout": 0.1,
        },
        action_encoder_cfg={"input_dim": 2, "smoothed_dim": 2, "emb_dim": 16, "mlp_scale": 2},
        projector_cfg={"hidden_dim": 32, "use_batch_norm": True},
        pred_proj_cfg={"hidden_dim": 32, "use_batch_norm": True},
    )
    return JEPAWorldModel(lewm=lewm, latent_dim=16, history_size=3)


def test_probe_v2_coord_res_unet_and_legacy_compat() -> None:
    torch.manual_seed(0)
    z = torch.randn(4, 16)
    gt = torch.zeros(4, 64, 64, dtype=torch.long)
    gt[:, 20:30, 20:30] = 1
    gt[:, 40:56, 36:52] = 2

    probe_v2 = SegmentationProbe(
        latent_dim=16, num_classes=3, mask_size=64, base_channels=32, arch="coord_res_unet"
    )
    logits = probe_v2(z)
    assert logits.shape == (4, 3, 64, 64)

    opt = torch.optim.AdamW(probe_v2.parameters(), lr=5e-3)
    loss_1 = probe_v2.fit_step(z, gt, opt, dice_weight=1.0, focal_gamma=1.0)
    for _ in range(5):
        loss_last = probe_v2.fit_step(z, gt, opt, dice_weight=1.0, focal_gamma=1.0)
    assert loss_last < loss_1

    # Legacy deconv default remains intact
    probe_v1 = SegmentationProbe(latent_dim=16, num_classes=3, mask_size=64, base_channels=32)
    assert probe_v1.arch == "legacy_deconv"
    assert probe_v1(z).shape == (4, 3, 64, 64)


def test_centroid_error_and_missing_object_rate_exact() -> None:
    # Deterministic stub probe returning controlled masks via predict_masks override
    class _StubProbe(SegmentationProbe):
        def __init__(self, pred_seq: torch.Tensor) -> None:
            super().__init__(latent_dim=4, num_classes=3, mask_size=16, base_channels=16)
            self._pred = pred_seq

        def predict_masks(self, z: torch.Tensor) -> torch.Tensor:
            return self._pred

    gt = torch.zeros(2, 16, 16, dtype=torch.long)
    gt[0, 4, 4] = 1
    gt[0, 10, 10] = 2
    gt[1, 4, 4] = 1
    gt[1, 10, 10] = 2

    pred = torch.zeros(1, 2, 16, 16, dtype=torch.long)
    # Step 0: class 1 shifted by (+3, +4) -> err=5.0 px; class 2 exact -> err=0.0
    pred[0, 0, 8, 7] = 1
    pred[0, 0, 10, 10] = 2
    # Step 1: class 1 missing completely; class 2 exact
    pred[0, 1, 10, 10] = 2

    rep = compute_rollout_faithfulness(
        probe=_StubProbe(pred),
        z_hat_seq=torch.zeros(2, 4),
        gt_masks_seq=gt,
        foreground_classes=(1, 2),
    )
    assert abs(rep.per_class_centroid_err_px[1] - 5.0) < 1e-5
    assert abs(rep.per_class_centroid_err_px[2] - 0.0) < 1e-5
    assert (
        abs(rep.missing_object_rate - 0.25) < 1e-5
    )  # 1 missing out of 4 present (2 steps x 2 cls)


def test_empirical_plausibility_and_mc_dropout_bn_safety(tmp_path) -> None:
    torch.manual_seed(1)
    z_real = torch.randn(500, 16)
    scorer = EmpiricalPlausibilityScorer.fit(z_real, quantile=0.95)
    stats_path = tmp_path / "stats.json"
    scorer.to_json(str(stats_path))
    reloaded = EmpiricalPlausibilityScorer.from_json(str(stats_path))

    in_dist = torch.zeros(1, 4, 16)
    ood = torch.full((1, 4, 16), 3.0)
    assert reloaded.score(in_dist).score.item() == 0.0
    assert reloaded.score(ood).score.item() < 0.0

    model = _make_tiny_lewm_with_dropout()
    model.eval()
    bn_before = {
        k: v.detach().clone()
        for k, v in model.state_dict().items()
        if "running_mean" in k or "running_var" in k or "num_batches_tracked" in k
    }
    modes_before = {name: mod.training for name, mod in model.named_modules()}

    z_0 = torch.randn(2, 16)
    actions = torch.randn(2, 3, 2)
    mc = model.rollout_with_mc_dropout(z_0, actions, num_samples=4)
    assert mc.shape == (4, 2, 3, 16)
    # Dropout is active so samples differ
    assert not torch.allclose(mc[0], mc[1])

    # BatchNorm stats and ALL module training modes must be strictly preserved
    for k, orig in bn_before.items():
        assert torch.equal(model.state_dict()[k], orig), f"BatchNorm stat mutated: {k}"
    for name, mod in model.named_modules():
        assert mod.training == modes_before[name], f"Mode mutated: {name}"
    assert any(isinstance(m, nn.Dropout) for m in model.lewm.predictor.modules())

    mc_scorer = MCDropoutUncertaintyScorer()
    out = mc_scorer.score_mc_samples(mc)
    assert out.score.shape == (2,)
    assert (out.score < 0.0).all()
