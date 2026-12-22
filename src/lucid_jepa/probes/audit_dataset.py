"""Matched-state held-out rollout audit datasets to eliminate baseline_miou confounds."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

if TYPE_CHECKING:
    from lucid_jepa.models.jepa import JEPAWorldModel
    from lucid_jepa.probes.segmentation_probe import SegmentationProbe


@dataclass
class AuditDataset:
    """Fixed unseen rollouts shared across all steering conditions for matched audits."""

    obs_0: torch.Tensor  # float32 (N, 3, H_img, W_img)
    actions: torch.Tensor  # float32 (N, H, A)
    gt_mask_0: torch.Tensor  # int64 (N, H_m, W_m)
    gt_masks: torch.Tensor  # int64 (N, H, H_m, W_m)
    foreground_classes: tuple[int, ...]
    history_obs: torch.Tensor | None = None  # float32 (N, L, 3, H_img, W_img)
    history_actions: torch.Tensor | None = None  # float32 (N, L, A)
    metadata: dict[str, Any] | None = None
    wall_class: int | None = None
    agent_class: int = 1

    def save(self, path: str | Path) -> None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "obs_0": self.obs_0.cpu(),
            "actions": self.actions.cpu(),
            "gt_mask_0": self.gt_mask_0.cpu(),
            "gt_masks": self.gt_masks.cpu(),
            "foreground_classes": list(self.foreground_classes),
            "history_obs": self.history_obs.cpu() if self.history_obs is not None else None,
            "history_actions": (
                self.history_actions.cpu() if self.history_actions is not None else None
            ),
            "metadata": self.metadata or {},
            "wall_class": self.wall_class,
            "agent_class": int(self.agent_class),
        }
        torch.save(payload, out_path)

    @classmethod
    def load(cls, path: str | Path) -> AuditDataset:
        payload = torch.load(Path(path), map_location="cpu", weights_only=False)
        wc = payload.get("wall_class", None)
        return cls(
            obs_0=payload["obs_0"],
            actions=payload["actions"],
            gt_mask_0=payload["gt_mask_0"],
            gt_masks=payload["gt_masks"],
            foreground_classes=tuple(int(c) for c in payload["foreground_classes"]),
            history_obs=payload.get("history_obs"),
            history_actions=payload.get("history_actions"),
            metadata=dict(payload.get("metadata") or {}),
            wall_class=int(wc) if wc is not None else None,
            agent_class=int(payload.get("agent_class", 1)),
        )


def _mean_finite(vals: Sequence[float]) -> float:
    finite = [float(v) for v in vals if np.isfinite(v)]
    return float(np.mean(finite)) if finite else float("nan")


@torch.no_grad()
def evaluate_audit_dataset(
    world_model: JEPAWorldModel,
    probe: SegmentationProbe,
    audit_ds: AuditDataset,
    batch_size: int = 16,
    use_history: bool = False,
) -> dict[str, Any]:
    """Evaluate a world-model snapshot on every trajectory in ``audit_ds``.

    Because every condition runs its encoder (frozen) + predictor snapshot on the
    exact same ``obs_0`` states, ``baseline_miou`` (k=0) is strictly identical
    across conditions.
    """
    from lucid_jepa.probes.segmentation_probe import compute_rollout_faithfulness

    device = next(world_model.parameters()).device
    n_items = audit_ds.obs_0.shape[0]
    horizon = audit_ds.actions.shape[1]

    b_mious: list[float] = []
    mean_mious: list[float] = []
    mean_dices: list[float] = []
    hds_list: list[float] = []
    rel_hds_list: list[float] = []
    missing_rates: list[float] = []
    centroid_errs: list[float] = []
    wall_phasing_rates: list[float] = []
    wall_overlaps: list[float] = []
    per_step_all: list[list[float]] = []

    for start in range(0, n_items, batch_size):
        end = min(n_items, start + batch_size)
        obs0_b = audit_ds.obs_0[start:end].to(device)
        act_b = audit_ds.actions[start:end].to(device)
        gt0_b = audit_ds.gt_mask_0[start:end].to(device)
        gt_b = audit_ds.gt_masks[start:end].to(device)

        z0_b = world_model.encode(obs0_b)
        zh_b = None
        ah_b = None
        if (
            use_history
            and audit_ds.history_obs is not None
            and audit_ds.history_actions is not None
        ):
            ho_b = audit_ds.history_obs[start:end].to(device)
            zh_b = world_model.encode(ho_b)
            ah_b = audit_ds.history_actions[start:end].to(device)

        z_hat_b = world_model.rollout(z0_b, act_b, z_history=zh_b, action_history=ah_b)

        for i in range(end - start):
            rep = compute_rollout_faithfulness(
                probe=probe,
                z_hat_seq=z_hat_b[i],
                gt_masks_seq=gt_b[i],
                foreground_classes=audit_ds.foreground_classes,
                z_0=z0_b[i],
                gt_mask_0=gt0_b[i],
                wall_class=audit_ds.wall_class,
                agent_class=audit_ds.agent_class,
            )
            b_miou = float(rep.baseline_miou) if rep.baseline_miou is not None else 0.0
            b_mious.append(b_miou)
            mean_mious.append(rep.mean_miou)
            mean_dices.append(rep.mean_dice)
            hds_list.append(rep.hds)
            rel_hds_list.append(rep.hds / max(b_miou, 1e-6))
            per_step_all.append(rep.per_step_miou)

            miss_rate = getattr(rep, "missing_object_rate", float("nan"))
            missing_rates.append(float(miss_rate))
            wall_phasing_rates.append(float(getattr(rep, "wall_phasing_rate", float("nan"))))
            wall_overlaps.append(float(getattr(rep, "wall_overlap_mean", float("nan"))))
            c_err_dict = getattr(rep, "per_class_centroid_err_px", None)
            if isinstance(c_err_dict, dict) and c_err_dict:
                centroid_errs.append(_mean_finite(list(c_err_dict.values())))
            else:
                centroid_errs.append(float("nan"))

    per_step_avg = [float(np.mean([seq[k] for seq in per_step_all])) for k in range(horizon)]
    mean_b = float(np.mean(b_mious)) if b_mious else 0.0
    mean_h = float(np.mean(hds_list)) if hds_list else 0.0

    return {
        "matched_baseline_miou": mean_b,
        "matched_miou": float(np.mean(mean_mious)) if mean_mious else 0.0,
        "matched_dice": float(np.mean(mean_dices)) if mean_dices else 0.0,
        "matched_hds": mean_h,
        "matched_rel_hds": float(mean_h / max(mean_b, 1e-6)),
        "matched_per_step_miou": per_step_avg,
        "matched_missing_rate": _mean_finite(missing_rates),
        "matched_centroid_err_px": _mean_finite(centroid_errs),
        "matched_wall_phasing_rate": _mean_finite(wall_phasing_rates),
        "matched_wall_overlap_mean": _mean_finite(wall_overlaps),
    }
