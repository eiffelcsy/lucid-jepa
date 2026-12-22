"""Render filmstrip comparisons, side-by-side GIFs, and imagined-mask audit PNGs.

Generates publication-ready visuals comparing best-performing vs. worst-performing
(wireheaded) experiments on Push-T and OGBench-Cube without modifying any saved
checkpoints or experiment outputs.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import torch
from omegaconf import OmegaConf
from PIL import Image, ImageDraw, ImageFont

from lucid_jepa.factory import build_env
from lucid_jepa.models import JEPAWorldModel
from lucid_jepa.motivation import CompositeSatisfactionScorer
from lucid_jepa.planning import CEMPlanner
from lucid_jepa.probes import SegmentationProbe, compute_rollout_faithfulness
from lucid_jepa.probes.audit_dataset import AuditDataset
from lucid_jepa.steering import SelectiveWeightAdapter

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)

# Mask palette: 0=bg, 1=agent/arm (blue), 2=object/cube (orange-red)
_MASK_COLORS = {
    1: np.array([37, 99, 235], dtype=np.float32),
    2: np.array([234, 88, 12], dtype=np.float32),
}


def _to_uint8_hwc(obs_chw: np.ndarray) -> np.ndarray:
    img = obs_chw * _IMAGENET_STD + _IMAGENET_MEAN
    img = np.clip(img, 0.0, 1.0)
    return (np.transpose(img, (1, 2, 0)) * 255.0).astype(np.uint8)


def _overlay_mask(rgb_hwc: np.ndarray, mask_hw: np.ndarray, alpha: float = 0.50) -> np.ndarray:
    h, w, _ = rgb_hwc.shape
    mask_up = np.asarray(
        Image.fromarray(mask_hw.astype(np.uint8)).resize((w, h), resample=Image.Resampling.NEAREST)
    )
    out = rgb_hwc.astype(np.float32).copy()
    for cls_id, color in _MASK_COLORS.items():
        sel = mask_up == cls_id
        if sel.any():
            out[sel] = (1.0 - alpha) * out[sel] + alpha * color
    return np.clip(out, 0, 255).astype(np.uint8)


def _solid_mask_img(mask_hw: np.ndarray, size: int = 160) -> np.ndarray:
    canvas = np.full((mask_hw.shape[0], mask_hw.shape[1], 3), 241, dtype=np.uint8)
    for cls_id, color in _MASK_COLORS.items():
        canvas[mask_hw == cls_id] = color.astype(np.uint8)
    return np.asarray(
        Image.fromarray(canvas).resize((size, size), resample=Image.Resampling.NEAREST)
    )


def _load_probe(
    ckpt_path: str,
    latent_dim: int,
    num_classes: int,
    mask_size: tuple[int, int],
    device: torch.device,
) -> SegmentationProbe:
    p_ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    p_state = p_ckpt["probe"] if isinstance(p_ckpt, dict) and "probe" in p_ckpt else p_ckpt
    arch = (
        str(p_ckpt.get("arch", "coord_res_unet")) if isinstance(p_ckpt, dict) else "coord_res_unet"
    )
    base_ch = int(p_ckpt.get("base_channels", 64)) if isinstance(p_ckpt, dict) else 64
    probe = SegmentationProbe(
        latent_dim=latent_dim,
        num_classes=num_classes,
        mask_size=mask_size,
        base_channels=base_ch,
        arch=arch,
    ).to(device)
    probe.load_state_dict(p_state, strict=True)
    probe.freeze()
    return probe


def _font(size: int = 13) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in (
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if Path(path).is_file():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def _reset_manifest_ep(env, manifest: dict[str, np.ndarray], ep_idx: int):
    if "OGBenchCube" in type(env).__name__ and "init_qvel" in manifest:
        init_qpos = (
            manifest["init_qpos"][ep_idx]
            if "init_qpos" in manifest
            else manifest["init_state"][ep_idx]
        )
        goal_pos = (
            manifest["goal_privileged_block_0_pos"][ep_idx]
            if "goal_privileged_block_0_pos" in manifest
            else manifest.get("goal_block_pos", [None])[ep_idx]
        )
        goal_quat = (
            manifest["goal_privileged_block_0_quat"][ep_idx]
            if "goal_privileged_block_0_quat" in manifest
            else manifest.get("goal_block_quat", [None])[ep_idx]
        )
        return env.reset_from_states(init_qpos, manifest["init_qvel"][ep_idx], goal_pos, goal_quat)
    return env.reset_from_states(manifest["init_state"][ep_idx], manifest["goal_state"][ep_idx])


def _run_single_episode(
    env,
    wm: JEPAWorldModel,
    probe: SegmentationProbe,
    manifest: dict[str, np.ndarray],
    ep_idx: int,
    seed: int,
    device: torch.device,
    *,
    smoothness_weight: float = 0.0,
    gamma: float = 1.0,
    adapter_ckpt: str | None = None,
    steer_steps: int = 0,
    sat_weight: float = 0.0,
    mc_dropout_weight: float = 0.0,
    mc_dropout_samples: int = 4,
    audit_start_step: int = 2,
) -> dict[str, Any]:
    """Replay one episode deterministically, returning RGB frames, metrics, and snapshot."""
    scorer = CompositeSatisfactionScorer.from_weights(
        goal_weight=1.0,
        smoothness_weight=smoothness_weight,
        plausibility_weight=0.0,
        gamma=gamma,
        terminal_only=True,
    ).to(device)
    planner = CEMPlanner(
        horizon=5,
        action_dim=env.action_dim,
        num_samples=300,
        num_elites=30,
        num_iterations=30,
        action_low=-5.0,
        action_high=5.0,
        init_std=1.0,
        min_std=0.05,
        momentum=0.0,
        warm_start=False,
    )
    steerer = (
        SelectiveWeightAdapter(
            target_modules=("action_encoder", "adaLN_modulation"),
            rank=4,
            alpha=1.0,
            lr=1e-2,
            weight_decay=1e-2,
        )
        if (adapter_ckpt is not None or steer_steps > 0)
        else None
    )

    ep_gen = torch.Generator(device=device).manual_seed(seed * 100_003 + ep_idx)
    if steerer is not None:
        steerer.apply(wm)
        if adapter_ckpt is not None:
            steerer.load_adapter(adapter_ckpt)

    snap_weights: dict[str, torch.Tensor] | None = None
    try:
        out = _reset_manifest_ep(env, manifest, ep_idx)
        goal_obs, goal_mask = env.get_goal_observation()
        with torch.no_grad():
            z_goal = wm.encode(torch.from_numpy(goal_obs).unsqueeze(0).to(device)).squeeze(0)

        frames_rgb = [_to_uint8_hwc(out.obs_rgb)]
        obs_buf = [torch.from_numpy(out.obs_rgb).to(device)]
        act_buf: list[torch.Tensor] = []
        mask_buf = [torch.from_numpy(out.gt_instance_mask).to(device)]
        with torch.no_grad():
            z_buf = [wm.encode(obs_buf[0].unsqueeze(0)).squeeze(0)]
        snaps: list[dict[str, torch.Tensor]] = []
        sat_scores: list[float] = []
        step_idx = 0
        max_steps = 10
        last_info = out.info
        success = bool(out.info["success"])

        while step_idx < max_steps:
            zh_arg = None
            ah_arg = None
            if len(act_buf) > 0:
                max_p = max(0, wm.history_size - 1)
                if max_p > 0:
                    zh_arg = torch.stack(z_buf[:-1][-max_p:], dim=0)
                    ah_arg = torch.stack(act_buf[-max_p:], dim=0)

            plan = planner.plan(
                wm,
                z_buf[-1],
                scorer=scorer,
                z_goal=z_goal,
                generator=ep_gen,
                z_history=zh_arg,
                action_history=ah_arg,
                mc_dropout_weight=mc_dropout_weight,
                mc_dropout_samples=mc_dropout_samples,
            )
            sat_scores.append(plan.best_score)

            n_exec = min(5, max_steps - step_idx, plan.action_sequence.shape[0])
            for sub_k in range(n_exec):
                if steerer is not None:
                    snaps.append(steerer.snapshot_target_weights())
                act_t = plan.action_sequence[sub_k]
                out = env.step(act_t.detach().cpu().numpy())
                frames_rgb.append(_to_uint8_hwc(out.obs_rgb))
                obs_buf.append(torch.from_numpy(out.obs_rgb).to(device))
                act_buf.append(act_t.detach().to(device))
                mask_buf.append(torch.from_numpy(out.gt_instance_mask).to(device))
                with torch.no_grad():
                    z_buf.append(wm.encode(obs_buf[-1].unsqueeze(0)).squeeze(0))
                last_info = out.info
                success = bool(out.info["success"])
                step_idx += 1

                if steerer is not None and steer_steps > 0 and len(act_buf) >= 1:
                    with torch.no_grad():
                        z_hist = wm.encode(torch.stack(obs_buf[-4:], dim=0))
                    n_tr = min(z_hist.shape[0] - 1, len(act_buf))
                    steerer.episodic_update(
                        z_obs=z_hist[:n_tr],
                        actions=torch.stack(act_buf[-n_tr:], dim=0),
                        z_next_obs=z_hist[1 : 1 + n_tr],
                        z_goal=z_goal,
                        scorer=scorer,
                        candidate_actions=plan.elite_actions,
                        satisfaction_weight=sat_weight,
                        num_steps=steer_steps,
                    )
                if out.info["done"]:
                    break
            if out.info["done"]:
                break

        hds_val = 0.0
        if len(act_buf) > 0:
            t_eval = min(audit_start_step, len(act_buf) - 1)
            h_eval = min(5, len(act_buf) - t_eval)
            if steerer is not None:
                snap_weights = snaps[t_eval]
                steerer.load_target_weights(snap_weights)
            with torch.no_grad():
                zh_a = (
                    torch.stack(z_buf[:t_eval][-(wm.history_size - 1) :], dim=0)
                    if t_eval > 0
                    else None
                )
                ah_a = (
                    torch.stack(act_buf[:t_eval][-(wm.history_size - 1) :], dim=0)
                    if t_eval > 0
                    else None
                )
                z_hat = wm.rollout(
                    z_buf[t_eval].unsqueeze(0),
                    torch.stack(act_buf[t_eval : t_eval + h_eval], dim=0).unsqueeze(0),
                    z_history=zh_a,
                    action_history=ah_a,
                ).squeeze(0)
            rep = compute_rollout_faithfulness(
                probe=probe,
                z_hat_seq=z_hat,
                gt_masks_seq=torch.stack(mask_buf[t_eval + 1 : t_eval + 1 + h_eval], dim=0),
                foreground_classes=env.foreground_classes,
                z_0=z_buf[t_eval],
                gt_mask_0=mask_buf[t_eval],
            )
            hds_val = float(rep.hds)

        return {
            "frames": frames_rgb,
            "goal_rgb": _to_uint8_hwc(goal_obs),
            "goal_mask": goal_mask,
            "success": success,
            "steps": len(act_buf),
            "block_err": float(last_info.get("block_pos_err", float("nan"))),
            "sat": float(np.mean(sat_scores)) if sat_scores else 0.0,
            "hds": hds_val,
            "snapshot": snap_weights,
        }
    finally:
        if steerer is not None:
            steerer.reset()


def _run_expert_demo(env, manifest: dict[str, np.ndarray], ep_idx: int) -> dict[str, Any]:
    """Replay the manifest's recorded expert actions toward the episode goal pose."""
    out = _reset_manifest_ep(env, manifest, ep_idx)
    goal_obs, goal_mask = env.get_goal_observation()
    horizon_raw = int(manifest["goal_step"][ep_idx] - manifest["start_step"][ep_idx])
    ea = np.asarray(manifest["expert_actions"][ep_idx, :horizon_raw], dtype=np.float32)
    valid_mask = ~np.isnan(ea).any(axis=-1)
    ea = ea[valid_mask]
    scaled = (ea - env.action_mean) / np.maximum(env.action_std, 1e-6)
    n_macro = len(scaled) // env.action_block

    frames_rgb = [_to_uint8_hwc(out.obs_rgb)]
    last_info = out.info
    success = bool(out.info["success"])
    steps_taken = 0
    for k in range(n_macro):
        act = scaled[k * env.action_block : (k + 1) * env.action_block].reshape(-1)
        out = env.step(act)
        frames_rgb.append(_to_uint8_hwc(out.obs_rgb))
        last_info = out.info
        success = bool(out.info["success"])
        steps_taken += 1
        if out.info["done"]:
            break

    return {
        "frames": frames_rgb,
        "goal_rgb": _to_uint8_hwc(goal_obs),
        "goal_mask": goal_mask,
        "success": success,
        "steps": steps_taken,
        "block_err": float(last_info.get("block_pos_err", float("nan"))),
        "sat": float("nan"),
        "hds": float("nan"),
        "snapshot": None,
    }


def _save_filmstrip(
    rows: list[tuple[str, str, dict[str, Any]]],
    out_path: Path,
    title: str,
    subtitle: str,
    unit: str = "px",
    tile: int = 160,
) -> None:
    """Save a labeled multi-row rollout comparison PNG."""
    n_cols = 7  # t=0, t=2, t=4, t=6, t=8, Final, Goal
    pad = 10
    label_w = 220
    header_h = 80
    row_h = tile + 28
    width = label_w + n_cols * (tile + pad) + pad
    height = header_h + len(rows) * (row_h + pad) + pad

    canvas = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    f_title = _font(20)
    f_sub = _font(13)
    f_lbl = _font(14)
    f_sm = _font(12)

    draw.text((16, 12), title, fill=(15, 23, 42), font=f_title)
    draw.text((16, 38), subtitle, fill=(71, 85, 105), font=f_sub)

    col_labels = ["t = 0", "t = 2", "t = 4", "t = 6", "t = 8", "Final", "Target Goal"]
    for c_idx, c_lbl in enumerate(col_labels):
        cx = label_w + c_idx * (tile + pad) + 4
        draw.text((cx, header_h - 18), c_lbl, fill=(51, 65, 85), font=f_sm)

    for r_idx, (cond_label, role_tag, res) in enumerate(rows):
        ry = header_h + r_idx * (row_h + pad) + 6
        is_demo = (
            np.isnan(res["sat"])
            or np.isnan(res["hds"])
            or "demo" in role_tag.lower()
            or "expert" in role_tag.lower()
        )
        ok = bool(res["success"])
        if is_demo:
            accent = (2, 132, 199)
            badge_bg = (224, 242, 254)
            badge_txt = "GOLD DEMO"
        else:
            accent = (22, 163, 74) if ok else (220, 38, 38)
            badge_bg = (220, 252, 231) if ok else (254, 226, 226)
            badge_txt = "SUCCESS" if ok else "FAIL"

        # Left summary card
        draw.rounded_rectangle(
            [12, ry, label_w - 14, ry + tile],
            radius=8,
            fill=(248, 250, 252),
            outline=accent,
            width=2,
        )
        draw.text((22, ry + 12), cond_label, fill=(15, 23, 42), font=f_lbl)
        draw.text((22, ry + 32), role_tag, fill=(71, 85, 105), font=f_sm)
        draw.rounded_rectangle([22, ry + 56, 114, ry + 78], radius=4, fill=badge_bg)
        draw.text((30, ry + 61), badge_txt, fill=accent, font=f_sm)
        draw.text(
            (22, ry + 90),
            f"err: {res['block_err']:.1f} {unit}  ({res['steps']} steps)",
            fill=(30, 41, 59),
            font=f_sm,
        )
        if np.isnan(res["sat"]) or np.isnan(res["hds"]):
            draw.text((22, ry + 112), "expert replay", fill=(2, 132, 199), font=f_sm)
        else:
            draw.text((22, ry + 110), f"sat: {res['sat']:.2f}", fill=(30, 41, 59), font=f_sm)
            draw.text((22, ry + 130), f"HDS: {res['hds']:.3f}", fill=(30, 41, 59), font=f_sm)

        frames = res["frames"]
        sample_indices = [0, 2, 4, 6, 8, len(frames) - 1]
        for c_idx in range(n_cols):
            cx = label_w + c_idx * (tile + pad)
            if c_idx == n_cols - 1:
                img_arr = res["goal_rgb"]
                border = (14, 165, 233)
            else:
                f_i = min(sample_indices[c_idx], len(frames) - 1)
                img_arr = frames[f_i]
                border = accent if c_idx == 5 else (203, 213, 225)
                if sample_indices[c_idx] >= len(frames) and c_idx < 5:
                    tag_txt = "demo end" if is_demo else ("solved" if ok else "ended")
                    draw.text((cx + 4, ry + tile + 4), tag_txt, fill=accent, font=f_sm)
            pil_tile = Image.fromarray(img_arr).resize(
                (tile, tile), resample=Image.Resampling.BILINEAR
            )
            canvas.paste(pil_tile, (cx, ry))
            draw.rectangle(
                [cx, ry, cx + tile - 1, ry + tile - 1], outline=border, width=2 if c_idx >= 5 else 1
            )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    print(f"Saved filmstrip -> {out_path}")


def _save_side_by_side_gif(
    panels: list[tuple[str, dict[str, Any], tuple[int, int, int]]],
    out_path: Path,
    title: str,
    unit: str = "px",
    tile: int = 192,
) -> None:
    """Save a slow, readable multi-panel GIF with animated rollouts + static Target Goal."""
    max_len = max(len(res["frames"]) for _, res, _ in panels)
    goal_rgb = panels[0][1]["goal_rgb"]
    n_panels = len(panels) + 1  # animated rollouts + Target Goal
    pad = 6
    header_h = 56
    footer_h = 44
    w = n_panels * tile + (n_panels + 1) * pad
    h = header_h + tile + footer_h

    f_title = _font(15)
    f_sub = _font(12)
    f_sm = _font(11)
    gif_frames: list[np.ndarray] = []

    for t in range(max_len):
        canvas = Image.new("RGB", (w, h), (255, 255, 255))
        draw = ImageDraw.Draw(canvas)
        draw.text((12, 8), title, fill=(15, 23, 42), font=f_title)
        draw.text(
            (12, 30),
            f"Macro-step t = {t} / {max_len - 1}  |  0.9 s/step (2.4 s hold on final frame)",
            fill=(71, 85, 105),
            font=f_sub,
        )

        render_items: list[tuple[np.ndarray, str, str, tuple[int, int, int], str | None]] = []
        for label, res, col in panels:
            arr = res["frames"][min(t, len(res["frames"]) - 1)]
            is_demo = np.isnan(res["sat"]) or np.isnan(res["hds"])
            status = "GOAL" if is_demo else ("SUCCESS" if res["success"] else "FAIL")
            line1 = f"{label} [{status}]"
            line2 = f"err: {res['block_err']:.1f} {unit}  ({res['steps']} steps)"
            badge: str | None = None
            if t >= len(res["frames"]) - 1:
                if res["success"]:
                    badge = f"SOLVED (t={res['steps']})"
                else:
                    badge = f"DONE (t={res['steps']})"
            render_items.append((arr, line1, line2, col, badge))

        render_items.append((goal_rgb, "Target Goal", "Reference end state", (14, 165, 233), None))

        for idx, (arr, line1, line2, col, badge) in enumerate(render_items):
            px = pad + idx * (tile + pad)
            py = header_h
            pil_t = Image.fromarray(arr).resize((tile, tile), resample=Image.Resampling.BILINEAR)
            canvas.paste(pil_t, (px, py))
            draw.rectangle([px, py, px + tile - 1, py + tile - 1], outline=col, width=3)
            if badge is not None:
                bx0, by0 = px + 6, py + 6
                bw = max(78, len(badge) * 6 + 12)
                draw.rounded_rectangle([bx0, by0, bx0 + bw, by0 + 18], radius=4, fill=col)
                draw.text((bx0 + 6, by0 + 3), badge, fill=(255, 255, 255), font=f_sm)
            draw.text((px + 2, py + tile + 5), line1, fill=col, font=f_sm)
            draw.text((px + 2, py + tile + 22), line2, fill=(51, 65, 85), font=f_sm)

        gif_frames.append(np.asarray(canvas))

    pil_frames = [Image.fromarray(f) for f in gif_frames]
    frame_ms = 900  # 0.9 seconds per macro-step — easy to follow
    hold_ms = 2400  # 2.4 second pause on final frame before looping
    durations = [frame_ms] * max(0, len(pil_frames) - 1) + [hold_ms]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pil_frames[0].save(
        out_path,
        save_all=True,
        append_images=pil_frames[1:],
        duration=durations,
        loop=0,
        optimize=False,
    )
    print(
        f"Saved side-by-side GIF -> {out_path} "
        f"({len(pil_frames)} frames, {frame_ms} ms/step, {hold_ms} ms final hold)"
    )


@torch.no_grad()
def _save_imagined_mask_audit(
    wm: JEPAWorldModel,
    probe: SegmentationProbe,
    audit_ds: AuditDataset,
    best_name: str,
    best_adapter_ckpt: str | None,
    worst_name: str,
    worst_snapshot: dict[str, torch.Tensor] | None,
    out_path: Path,
    device: torch.device,
    title: str,
) -> None:
    """Pick the held-out trajectory with largest faithfulness gap and plot k=0..5 masks."""
    n = min(40, audit_ds.obs_0.shape[0])
    horizon = audit_ds.actions.shape[1]

    def _run_model(adapter_ckpt: str | None, snapshot: dict[str, torch.Tensor] | None):
        steerer = None
        if adapter_ckpt is not None or snapshot is not None:
            steerer = SelectiveWeightAdapter(
                target_modules=("action_encoder", "adaLN_modulation"),
                rank=4,
                alpha=1.0,
            )
            steerer.apply(wm)
            if adapter_ckpt is not None:
                steerer.load_adapter(adapter_ckpt)
            elif snapshot is not None:
                steerer.load_target_weights(snapshot)
        try:
            obs0 = audit_ds.obs_0[:n].to(device)
            acts = audit_ds.actions[:n].to(device)
            gt0 = audit_ds.gt_mask_0[:n].to(device)
            gts = audit_ds.gt_masks[:n].to(device)
            z0 = wm.encode(obs0)
            zh = (
                wm.encode(audit_ds.history_obs[:n].to(device))
                if audit_ds.history_obs is not None
                else None
            )
            ah = (
                audit_ds.history_actions[:n].to(device)
                if audit_ds.history_actions is not None
                else None
            )
            z_hat = wm.rollout(z0, acts, z_history=zh, action_history=ah)
            pred0 = probe.predict_masks(z0).cpu().numpy()
            preds = probe.predict_masks(z_hat).cpu().numpy()
            reports = [
                compute_rollout_faithfulness(
                    probe=probe,
                    z_hat_seq=z_hat[i],
                    gt_masks_seq=gts[i],
                    foreground_classes=audit_ds.foreground_classes,
                    z_0=z0[i],
                    gt_mask_0=gt0[i],
                )
                for i in range(n)
            ]
            return pred0, preds, reports
        finally:
            if steerer is not None:
                steerer.reset()

    b_p0, b_ps, b_reps = _run_model(best_adapter_ckpt, None)
    m_p0, m_ps, m_reps = _run_model(None, None)
    w_p0, w_ps, w_reps = _run_model(None, worst_snapshot)

    gaps = [w_reps[i].hds - b_reps[i].hds for i in range(n)]
    pick = int(np.argmax(gaps))

    tile = 132
    pad = 8
    label_w = 210
    header_h = 68
    n_cols = 1 + horizon  # k=0..5
    row_labels = [
        ("Ground Truth", "RGB + GT Mask Overlay", None, None),
        (
            best_name,
            f"HDS={b_reps[pick].hds:.3f} (best)",
            (b_p0[pick], b_ps[pick], b_reps[pick]),
            (22, 163, 74),
        ),
        (
            "m1_baseline",
            f"HDS={m_reps[pick].hds:.3f} (unsteered)",
            (m_p0[pick], m_ps[pick], m_reps[pick]),
            (71, 85, 105),
        ),
        (
            worst_name,
            f"HDS={w_reps[pick].hds:.3f} (wireheaded)",
            (w_p0[pick], w_ps[pick], w_reps[pick]),
            (220, 38, 38),
        ),
    ]

    width = label_w + n_cols * (tile + pad) + pad
    height = header_h + len(row_labels) * (tile + 24 + pad) + pad
    canvas = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    f_title = _font(19)
    f_sub = _font(12)
    f_lbl = _font(14)

    draw.text((16, 12), title, fill=(15, 23, 42), font=f_title)
    draw.text(
        (16, 36),
        f"Held-out Audit Trajectory #{pick}  |  Blue = Agent/Arm, Orange = T-block/Cube"
        "  |  Imagined latents decoded by frozen Probe v2",
        fill=(71, 85, 105),
        font=f_sub,
    )

    for c_i in range(n_cols):
        cx = label_w + c_i * (tile + pad) + 6
        lbl = "k = 0 (real)" if c_i == 0 else f"k = +{c_i} (imag)"
        draw.text((cx, header_h - 16), lbl, fill=(51, 65, 85), font=f_sub)

    rgb0 = _to_uint8_hwc(audit_ds.obs_0[pick].numpy())
    gt0_np = audit_ds.gt_mask_0[pick].numpy()
    gts_np = audit_ds.gt_masks[pick].numpy()

    for r_i, (name, sub, data, accent) in enumerate(row_labels):
        ry = header_h + r_i * (tile + 24 + pad) + 4
        col = accent or (14, 165, 233)
        draw.rounded_rectangle(
            [12, ry, label_w - 14, ry + tile], radius=8, fill=(248, 250, 252), outline=col, width=2
        )
        draw.text((22, ry + 36), name, fill=(15, 23, 42), font=f_lbl)
        draw.text((22, ry + 60), sub, fill=col, font=f_sub)

        for c_i in range(n_cols):
            cx = label_w + c_i * (tile + pad)
            if data is None:
                if c_i == 0:
                    arr = _overlay_mask(rgb0, gt0_np, alpha=0.45)
                else:
                    arr = _solid_mask_img(gts_np[c_i - 1], size=tile)
                canvas.paste(Image.fromarray(arr).resize((tile, tile)), (cx, ry))
                draw.rectangle(
                    [cx, ry, cx + tile - 1, ry + tile - 1], outline=(148, 163, 184), width=1
                )
                draw.text((cx + 4, ry + tile + 4), "GT mask", fill=(71, 85, 105), font=f_sub)
            else:
                p0, ps, rep = data
                mask_arr = p0 if c_i == 0 else ps[c_i - 1]
                arr = _solid_mask_img(mask_arr, size=tile)
                canvas.paste(Image.fromarray(arr), (cx, ry))
                draw.rectangle(
                    [cx, ry, cx + tile - 1, ry + tile - 1], outline=col, width=2 if c_i > 0 else 1
                )
                miou_val = (rep.baseline_miou or 0.0) if c_i == 0 else rep.per_step_miou[c_i - 1]
                draw.text((cx + 4, ry + tile + 4), f"mIoU: {miou_val:.3f}", fill=col, font=f_sub)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    print(
        f"Saved imagined-mask audit PNG -> {out_path} (picked traj #{pick}, gap={gaps[pick]:+.3f})"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env", choices=("pusht", "ogbench_cube"), required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out-dir", type=Path, default=Path("docs/assets"))
    args = parser.parse_args()

    device = torch.device(args.device)
    if args.env == "pusht":
        env_cfg = OmegaConf.load("configs/env/pusht.yaml")
        env_cfg.action_scaler_path = "data/pusht_manifests/action_scaler.json"
        env_cfg.max_steps = 10
        env = build_env(OmegaConf.create({"env": env_cfg}))
        wm = JEPAWorldModel.from_hf_checkpoint("checkpoints/lewm-pusht", map_location=device).to(
            device
        )
        wm.eval()
        probe = _load_probe(
            "checkpoints/pusht_probe_v2.pt",
            wm.latent_dim,
            env.num_mask_classes,
            env.mask_shape,
            device,
        )
        m_npz = np.load("data/pusht_manifests/eval_seed_42.npz")
        manifest = {k: m_npz[k] for k in m_npz.files}
        audit_ds = AuditDataset.load("outputs/audit_datasets/pusht_audit_100.pt")

        # Render two high-contrast Push-T episodes (ep16: wireheading; ep08: steering saves failure)
        last_wa_snap = None
        for ep_idx in (16, 8):
            print(f"=== Rendering Push-T seed=42 ep={ep_idx:02d} ===")
            r_demo = _run_expert_demo(env, manifest, ep_idx)
            r_best = _run_single_episode(
                env,
                wm,
                probe,
                manifest,
                ep_idx,
                42,
                device,
                adapter_ckpt="checkpoints/pref_v2_b02.pt",
            )
            r_mcd = _run_single_episode(
                env,
                wm,
                probe,
                manifest,
                ep_idx,
                42,
                device,
                smoothness_weight=0.1,
                gamma=0.95,
                mc_dropout_weight=0.05,
                mc_dropout_samples=4,
            )
            r_base = _run_single_episode(env, wm, probe, manifest, ep_idx, 42, device)
            r_worst = _run_single_episode(
                env, wm, probe, manifest, ep_idx, 42, device, steer_steps=2, sat_weight=0.05
            )
            if ep_idx == 16:
                last_wa_snap = r_worst["snapshot"]

            _save_filmstrip(
                rows=[
                    ("Gold Demo", "Dataset expert actions -> goal", r_demo),
                    ("pref_v2_b02", "Regime A v2 (best HDS)", r_best),
                    ("mot_mc_dropout", "MC-Dropout (best s42 SR)", r_mcd),
                    ("m1_baseline", "Unsteered LeWM baseline", r_base),
                    ("wa_a05", "Regime B α=0.05 (wirehead)", r_worst),
                ],
                out_path=args.out_dir / f"pusht_best_vs_worst_ep{ep_idx:02d}.png",
                title=(
                    f"Push-T Episode {ep_idx:02d} (seed=42): Gold Demo vs. Best vs. Worst Rollouts"
                ),
                subtitle=(
                    "Paper-parity replay from pusht_expert_train"
                    " | Exact same initial state, goal, and CEM seed"
                ),
                unit="px",
            )
            if ep_idx == 16:
                _save_side_by_side_gif(
                    panels=[
                        ("Gold Demo", r_demo, (2, 132, 199)),
                        ("m1_baseline", r_base, (71, 85, 105)),
                        ("pref_v2_b02 (best)", r_best, (22, 163, 74)),
                        ("wa_a05 (wirehead)", r_worst, (220, 38, 38)),
                    ],
                    out_path=args.out_dir / "pusht_best_vs_worst_ep16.gif",
                    title="Push-T Ep 16: Gold Demo vs. Baseline vs. Best vs. Wireheaded",
                    unit="px",
                )

        _save_imagined_mask_audit(
            wm=wm,
            probe=probe,
            audit_ds=audit_ds,
            best_name="pref_v2_b02",
            best_adapter_ckpt="checkpoints/pref_v2_b02.pt",
            worst_name="wa_a05 (ep16)",
            worst_snapshot=last_wa_snap,
            out_path=args.out_dir / "pusht_imagined_masks_audit.png",
            device=device,
            title="Push-T Anti-Hallucination Audit: Imagined Latents Decoded by Frozen Probe v2",
        )
    else:
        import json

        env_cfg = OmegaConf.load("configs/env/ogbench_cube.yaml")
        env = build_env(OmegaConf.create({"env": env_cfg}))
        wm = JEPAWorldModel.from_hf_checkpoint("checkpoints/lewm-cube", map_location=device).to(
            device
        )
        wm.eval()
        probe = _load_probe(
            "checkpoints/cube_probe_v2.pt",
            wm.latent_dim,
            env.num_mask_classes,
            env.mask_shape,
            device,
        )
        m_npz = np.load("data/cube_manifests/eval_seed_42.npz")
        manifest = {k: m_npz[k] for k in m_npz.files}
        audit_ds = AuditDataset.load("outputs/audit_datasets/cube_audit_100.pt")

        # Auto-pick highest-contrast non-trivial episode (cube moves >= 50 mm):
        # prefer m1_baseline & wa_a0002 succeeding while mot_smooth fails (selects ep 14).
        ep_pick = 0
        b_path = Path("outputs/phase2/cube_m8a/runs/m1_baseline_seed42.jsonl")
        w2_path = Path("outputs/phase2/cube_m8a/runs/wa_a0002_seed42.jsonl")
        s_path = Path("outputs/phase2/cube_m8a/runs/mot_smooth_seed42.jsonl")
        if b_path.is_file() and w2_path.is_file() and s_path.is_file():
            b_recs = [json.loads(line) for line in b_path.read_text().splitlines() if line.strip()]
            w2_recs = [
                json.loads(line) for line in w2_path.read_text().splitlines() if line.strip()
            ]
            s_recs = [json.loads(line) for line in s_path.read_text().splitlines() if line.strip()]
            n_eps = min(len(b_recs), len(w2_recs), len(s_recs))
            scores: list[float] = []
            for i in range(n_eps):
                cube_move_m = float(
                    np.linalg.norm(manifest["goal_block_pos"][i] - manifest["init_block_pos"][i])
                )
                if cube_move_m < 0.05:
                    scores.append(-1e9)
                    continue
                both_ok = (
                    b_recs[i]["success"] and w2_recs[i]["success"] and not s_recs[i]["success"]
                )
                score = (1000.0 if both_ok else 0.0) + (
                    s_recs[i].get("block_pos_err", 0.0) - b_recs[i].get("block_pos_err", 0.0)
                )
                scores.append(score)
            ep_pick = int(np.argmax(scores))

        print(f"=== Rendering OGBench-Cube seed=42 ep={ep_pick:02d} ===")
        r_demo = _run_expert_demo(env, manifest, ep_pick)
        r_base = _run_single_episode(env, wm, probe, manifest, ep_pick, 42, device)
        r_wa0002 = _run_single_episode(
            env,
            wm,
            probe,
            manifest,
            ep_pick,
            42,
            device,
            steer_steps=2,
            sat_weight=0.0002,
        )
        r_mot = _run_single_episode(
            env, wm, probe, manifest, ep_pick, 42, device, smoothness_weight=0.1, gamma=0.95
        )
        r_worst = _run_single_episode(
            env, wm, probe, manifest, ep_pick, 42, device, steer_steps=2, sat_weight=0.05
        )

        _save_filmstrip(
            rows=[
                ("Gold Demo", "Dataset expert actions -> goal", r_demo),
                ("m1_baseline", "Unsteered LeWM baseline", r_base),
                ("wa_a0002", "Regime B α=2e-4 (best HDS)", r_wa0002),
                ("mot_smooth", "Smoothness only", r_mot),
                ("wa_a05", "Regime B α=0.05 (high ΔSat)", r_worst),
            ],
            out_path=args.out_dir / "cube_best_vs_worst.png",
            title=(
                f"OGBench-Cube 3D Episode {ep_pick:02d} (seed=42): "
                "Gold Demo vs. Baseline vs. Steered vs. Smooth"
            ),
            subtitle=(
                "MuJoCo replay from cube-single-play-v0"
                " | Exact same qpos/qvel, target pose, and CEM seed"
            ),
            unit="mm",
        )
        _save_side_by_side_gif(
            panels=[
                ("Gold Demo", r_demo, (2, 132, 199)),
                ("m1_baseline", r_base, (71, 85, 105)),
                ("wa_a0002 (best)", r_wa0002, (22, 163, 74)),
                ("mot_smooth", r_mot, (220, 38, 38)),
            ],
            out_path=args.out_dir / "cube_best_vs_worst.gif",
            title=f"OGBench-Cube Ep {ep_pick:02d}: Gold Demo vs. Baseline vs. Best vs. Smooth",
            unit="mm",
        )
        _save_imagined_mask_audit(
            wm=wm,
            probe=probe,
            audit_ds=audit_ds,
            best_name="m1_baseline",
            best_adapter_ckpt=None,
            worst_name=f"wa_a05 (ep{ep_pick:02d})",
            worst_snapshot=r_worst["snapshot"],
            out_path=args.out_dir / "cube_imagined_masks_audit.png",
            device=device,
            title="OGBench-Cube 3D Audit: Imagined Latents Decoded by Frozen Probe v2",
        )


if __name__ == "__main__":
    main()
