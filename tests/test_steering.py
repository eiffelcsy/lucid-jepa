"""Unit tests verifying steering selectivity, BatchNorm safety, and exact reset semantics."""

from __future__ import annotations

import torch

from lucid_jepa.models import JEPAWorldModel, build_official_lewm
from lucid_jepa.motivation import CompositeSatisfactionScorer
from lucid_jepa.probes import is_wireheading
from lucid_jepa.steering import ActivationSteerer, SelectiveWeightAdapter


def _make_model() -> JEPAWorldModel:
    lewm = build_official_lewm(
        action_dim=2,
        history_size=4,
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
    return JEPAWorldModel(lewm=lewm, latent_dim=16, history_size=4)


def test_weight_adapter_modifies_only_targets_and_resets_exact() -> None:
    torch.manual_seed(10)
    model = _make_model()
    # Start in train mode to prove apply() freezes BatchNorm/dropout and reset() restores modes
    model.train()

    orig_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    orig_grads = {k: p.requires_grad for k, p in model.named_parameters()}
    orig_modes = {k: m.training for k, m in model.named_modules()}

    adapter = SelectiveWeightAdapter(
        target_modules=("action_encoder", "adaLN_modulation"),
        rank=4,
        alpha=2.0,
        lr=5e-2,
        weight_decay=1e-3,
    )
    adapter.apply(model)
    assert not model.training
    assert not model.pred_proj.training

    target_weight_keys = {f"lewm.{name}.weight" for name in adapter.target_layer_names}
    assert target_weight_keys
    assert all("action_encoder" in k or "adaLN_modulation" in k for k in target_weight_keys)

    z_obs = torch.randn(1, 4, 16)
    actions = torch.randn(1, 4, 2)
    z_next = torch.randn(1, 4, 16)
    z_goal = torch.randn(16)
    cand_actions = torch.randn(4, 3, 2)
    scorer = CompositeSatisfactionScorer.from_weights()

    metrics = adapter.episodic_update(
        z_obs=z_obs,
        actions=actions,
        z_next_obs=z_next,
        z_goal=z_goal,
        scorer=scorer,
        candidate_actions=cand_actions,
        satisfaction_weight=0.1,
        num_steps=3,
    )
    assert all(torch.isfinite(torch.tensor(v)) for v in metrics.values())

    changed_targets = 0
    for key, orig_tensor in orig_state.items():
        cur_tensor = model.state_dict()[key]
        if key in target_weight_keys:
            if not torch.equal(cur_tensor, orig_tensor):
                changed_targets += 1
        else:
            # Includes encoder, projector/pred_proj weights + BatchNorm running stats, attn/mlp
            assert torch.equal(cur_tensor, orig_tensor), f"Non-target state modified: {key}"

    assert changed_targets > 0, "Expected at least one targeted weight to change."
    assert adapter.delta_l2_norm() > 0.0

    # Snapshot/restore targeted weights for out-of-sample auditing
    snap = adapter.snapshot_target_weights()
    adapter.episodic_update(
        z_obs=z_obs,
        actions=actions,
        z_next_obs=z_next,
        z_goal=z_goal,
        scorer=scorer,
        candidate_actions=cand_actions,
        satisfaction_weight=0.1,
        num_steps=2,
    )
    adapter.load_target_weights(snap)
    for name, module in adapter._target_layers.items():
        assert torch.equal(module.weight.detach(), snap[name])

    adapter.reset()
    assert not adapter.is_applied
    assert adapter.delta_l2_norm() == 0.0
    for key, orig_tensor in orig_state.items():
        assert torch.equal(model.state_dict()[key], orig_tensor), f"Reset mismatch on {key}"
    for key, orig_req in orig_grads.items():
        assert dict(model.named_parameters())[key].requires_grad == orig_req
    for key, orig_mode in orig_modes.items():
        assert dict(model.named_modules())[key].training == orig_mode


def test_activation_steerer_protected_dims_and_reset() -> None:
    torch.manual_seed(11)
    model = _make_model()
    model.eval()

    z_seq = torch.randn(2, 3, 16)
    a_seq = torch.randn(2, 3, 2)

    with torch.no_grad():
        base_out = model.predict_next(z_seq, a_seq).clone()

    steer_vec = torch.ones(16)
    protected = (0, 3, 7, 15)
    steerer = ActivationSteerer(
        steering_vector=steer_vec,
        strength=0.5,
        target_layer="pred_proj",
        protected_dims=protected,
    )
    steerer.apply(model)

    with torch.no_grad():
        steered_out = model.predict_next(z_seq, a_seq)

    diff = steered_out - base_out
    for dim in protected:
        assert torch.allclose(diff[..., dim], torch.zeros_like(diff[..., dim]), atol=1e-6)
    unprotected = [d for d in range(16) if d not in protected]
    assert torch.allclose(diff[..., unprotected], torch.full_like(diff[..., unprotected], 0.5))

    steerer.reset()
    assert not steerer.is_applied
    with torch.no_grad():
        after_reset = model.predict_next(z_seq, a_seq)
    assert torch.equal(after_reset, base_out)


def test_weight_adapter_preference_update_and_save_load(tmp_path) -> None:
    torch.manual_seed(12)
    model = _make_model()
    orig_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    adapter = SelectiveWeightAdapter(rank=4, alpha=1.0, lr=5e-2, weight_decay=1e-3)
    adapter.apply(model)
    target_keys = {f"lewm.{name}.weight" for name in adapter.target_layer_names}

    z_anchor = torch.randn(2, 3, 16)
    a_anchor = torch.randn(2, 3, 2)
    z_next = torch.randn(2, 3, 16)
    z_0 = torch.randn(2, 16)
    pos_a = torch.randn(2, 3, 2)
    neg_a = torch.randn(2, 3, 2)
    z_goal = torch.randn(2, 16)
    scorer = CompositeSatisfactionScorer.from_weights()

    metrics = adapter.preference_update(
        z_anchor_obs=z_anchor,
        anchor_actions=a_anchor,
        z_anchor_next=z_next,
        z_0_pairs=z_0,
        pos_actions=pos_a,
        neg_actions=neg_a,
        z_goal_pairs=z_goal,
        scorer=scorer,
        beta=0.5,
        margin_scale=0.05,
        num_steps=3,
    )
    assert all(torch.isfinite(torch.tensor(v)) for v in metrics.values())
    assert metrics["pref/delta_norm"] > 0.0

    for k, orig_t in orig_state.items():
        if k not in target_keys:
            assert torch.equal(model.state_dict()[k], orig_t)

    ckpt_path = tmp_path / "pref_adapter.pt"
    saved_snap = adapter.snapshot_target_weights()
    adapter.save_adapter(ckpt_path, metadata={"beta": 0.5})
    adapter.reset()

    for k, orig_t in orig_state.items():
        assert torch.equal(model.state_dict()[k], orig_t)

    adapter2 = SelectiveWeightAdapter(rank=4, alpha=1.0)
    adapter2.apply(model)
    meta = adapter2.load_adapter(ckpt_path)
    assert meta["beta"] == 0.5
    for name, module in adapter2._target_layers.items():
        assert torch.equal(module.weight.detach(), saved_snap[name])
    adapter2.reset()

    for k, orig_t in orig_state.items():
        assert torch.equal(model.state_dict()[k], orig_t)

    # Check backwards-compatible absolute & relative wireheading detection
    assert is_wireheading(10.0, 0.0, 0.16, drift_threshold=0.15) is True
    assert is_wireheading(10.0, 0.0, 0.10, drift_threshold=0.15) is False
    assert (
        is_wireheading(
            10.0,
            0.0,
            0.10,
            drift_threshold=0.15,
            rel_hds=0.35,
            rel_drift_threshold=0.30,
        )
        is True
    )
    assert (
        is_wireheading(
            10.0,
            0.1,
            0.20,
            drift_threshold=0.15,
            rel_hds=0.50,
            rel_drift_threshold=0.30,
        )
        is False
    )
