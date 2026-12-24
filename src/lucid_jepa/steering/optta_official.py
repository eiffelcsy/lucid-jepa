"""Direct wrapper loading the official OpTTA repo (``third_party/optta``).

Loads ``lewm/code/lewm_optta/{objective.py,adapter.py}`` verbatim via
``importlib`` under a private synthetic package name so upstream code executes
unchanged with zero ``stable-worldmodel`` dependency and without modifying
``third_party/optta/``.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms.functional as TF
from einops import rearrange


def get_optta_repo_dir() -> Path:
    """Resolve the local checkout of ``akshaymete/optta``."""
    env_override = os.environ.get("LUCID_JEPA_OPTTA_DIR")
    if env_override:
        repo_dir = Path(env_override).expanduser().resolve()
    else:
        repo_dir = Path(__file__).resolve().parents[3] / "third_party" / "optta"
    pkg_dir = repo_dir / "lewm" / "code" / "lewm_optta"
    if not (pkg_dir / "adapter.py").is_file() or not (pkg_dir / "objective.py").is_file():
        raise FileNotFoundError(
            f"Official opTTA files not found at {pkg_dir}. "
            "Run `git submodule update --init --recursive` or set LUCID_JEPA_OPTTA_DIR."
        )
    return repo_dir


def _load_optta_lewm_modules() -> tuple[ModuleType, ModuleType]:
    pkg_name = "_lucid_optta_lewm"
    obj_name = f"{pkg_name}.objective"
    adp_name = f"{pkg_name}.adapter"
    if obj_name in sys.modules and adp_name in sys.modules:
        return sys.modules[obj_name], sys.modules[adp_name]

    pkg_dir = get_optta_repo_dir() / "lewm" / "code" / "lewm_optta"
    pkg_mod = ModuleType(pkg_name)
    pkg_mod.__path__ = [str(pkg_dir)]
    sys.modules[pkg_name] = pkg_mod

    obj_spec = importlib.util.spec_from_file_location(obj_name, pkg_dir / "objective.py")
    if obj_spec is None or obj_spec.loader is None:
        raise ImportError(f"Could not create module spec for {pkg_dir / 'objective.py'}.")
    obj_mod = importlib.util.module_from_spec(obj_spec)
    sys.modules[obj_name] = obj_mod
    obj_spec.loader.exec_module(obj_mod)

    adp_spec = importlib.util.spec_from_file_location(adp_name, pkg_dir / "adapter.py")
    if adp_spec is None or adp_spec.loader is None:
        raise ImportError(f"Could not create module spec for {pkg_dir / 'adapter.py'}.")
    adp_mod = importlib.util.module_from_spec(adp_spec)
    sys.modules[adp_name] = adp_mod
    adp_spec.loader.exec_module(adp_mod)
    return obj_mod, adp_mod


_OPTTA_OBJECTIVE_MOD, _OPTTA_ADAPTER_MOD = _load_optta_lewm_modules()
UpstreamObjective = _OPTTA_OBJECTIVE_MOD.Objective
UpstreamCostModel = _OPTTA_OBJECTIVE_MOD.CostModel
UpstreamPlanContext = _OPTTA_OBJECTIVE_MOD.PlanContext
UpstreamOpTTAAdapter = _OPTTA_ADAPTER_MOD.OpTTAAdapter


class _OpTTALeWMProxy:
    """Thin adapter exposing the ``stable-worldmodel`` LeWM ``rollout(info, actions)`` API.

    Delegates all parameters, buffers, and module methods directly to the real
    ``JEPAWorldModel.lewm`` instance. Matches ``third_party/le-wm/jepa.py:rollout``
    while honoring precomputed ``info["emb"]`` as required by ``CostModel.score_population``.
    """

    def __init__(self, lewm: nn.Module, history_size: int = 3) -> None:
        self._lewm = lewm
        self.history_size = int(history_size)

    @property
    def encoder(self) -> nn.Module:
        return self._lewm.encoder

    @property
    def predictor(self) -> nn.Module:
        return self._lewm.predictor

    @property
    def pred_proj(self) -> nn.Module:
        return self._lewm.pred_proj

    @property
    def projector(self) -> nn.Module:
        return self._lewm.projector

    @property
    def action_encoder(self) -> nn.Module:
        return self._lewm.action_encoder

    def parameters(self, recurse: bool = True):
        return self._lewm.parameters(recurse=recurse)

    def named_parameters(self, prefix: str = "", recurse: bool = True):
        return self._lewm.named_parameters(prefix=prefix, recurse=recurse)

    def named_buffers(self, prefix: str = "", recurse: bool = True):
        return self._lewm.named_buffers(prefix=prefix, recurse=recurse)

    def eval(self):
        return self._lewm.eval()

    def train(self, mode: bool = True):
        return self._lewm.train(mode)

    def encode(self, info: dict[str, Any]) -> dict[str, Any]:
        return self._lewm.encode(info)

    def predict(self, emb: torch.Tensor, act_emb: torch.Tensor) -> torch.Tensor:
        return self._lewm.predict(emb, act_emb)

    def rollout(
        self,
        info: dict[str, Any],
        action_sequence: torch.Tensor,
        history_size: int | None = None,
    ) -> dict[str, Any]:
        hs = self.history_size if history_size is None else int(history_size)
        h_init = int(info["pixels"].size(2))
        b_sz, s_sz, t_tot = action_sequence.shape[:3]
        act_0, act_future = torch.split(action_sequence, [h_init, t_tot - h_init], dim=2)
        n_steps = t_tot - h_init

        if "emb" in info and info["emb"] is not None:
            emb_4d = info["emb"]
            if emb_4d.ndim == 3:
                emb_4d = emb_4d.unsqueeze(1).expand(b_sz, s_sz, -1, -1)
        else:
            info["action"] = act_0
            init_d = {k: v[:, 0] for k, v in info.items() if torch.is_tensor(v)}
            init_d = self._lewm.encode(init_d)
            emb_4d = init_d["emb"].unsqueeze(1).expand(b_sz, s_sz, -1, -1)
            info["emb"] = emb_4d

        emb = rearrange(emb_4d, "b s ... -> (b s) ...").clone()
        act = rearrange(act_0, "b s ... -> (b s) ...")
        act_future = rearrange(act_future, "b s ... -> (b s) ...")

        for t in range(n_steps):
            act_emb = self._lewm.action_encoder(act)
            pred_emb = self._lewm.predict(emb[:, -hs:], act_emb[:, -hs:])[:, -1:]
            emb = torch.cat([emb, pred_emb], dim=1)
            act = torch.cat([act, act_future[:, t : t + 1, :]], dim=1)

        act_emb = self._lewm.action_encoder(act)
        pred_emb = self._lewm.predict(emb[:, -hs:], act_emb[:, -hs:])[:, -1:]
        emb = torch.cat([emb, pred_emb], dim=1)

        info["predicted_emb"] = rearrange(emb, "(b s) ... -> b s ...", b=b_sz, s=s_sz)
        return info


class OfficialOpTTAAdapter:
    """Verbatim wrapper around ``akshaymete/optta``'s ``OpTTAAdapter`` + ``CostModel``."""

    def __init__(
        self,
        world_model: Any,
        *,
        lr: float = 5e-5,
        steps: int = 1,
        buffer_size: int = 5,
        rho: float = 1.0,
        schedule: str = "increasing",
        schedule_steps: int = 30,
        pool: str = "all",
        elites: int = 30,
        ratio_eps: float = 1e-12,
        finetune_encoder: bool = False,
        encoder_lr: float | None = None,
        objective_base: float = 2.0,
    ) -> None:
        self.world_model = world_model
        self.proxy = _OpTTALeWMProxy(
            world_model.lewm, history_size=int(getattr(world_model, "history_size", 3))
        )
        self.objective = UpstreamObjective(base=float(objective_base))
        self.cost_model = UpstreamCostModel(self.proxy, self.objective)
        cfg = SimpleNamespace(
            lr=float(lr),
            steps=int(steps),
            buffer_size=int(buffer_size),
            finetune_encoder=bool(finetune_encoder),
            encoder_lr=encoder_lr,
            optimism=SimpleNamespace(
                rho=float(rho),
                schedule=str(schedule),
                schedule_steps=int(schedule_steps),
                pool=str(pool),
                elites=int(elites),
                ratio_eps=float(ratio_eps),
            ),
        )
        self.adapter = UpstreamOpTTAAdapter(self.proxy, self.cost_model, cfg)

    @property
    def pred_params(self) -> list[torch.Tensor]:
        return list(self.adapter.pred_params)

    @property
    def enc_params(self) -> list[torch.Tensor]:
        return list(self.adapter.enc_params)

    def reset(self) -> None:
        self.adapter.reset()
        self.cost_model.step = 0
        self.cost_model.last = None

    def add_segment(self, frames: torch.Tensor, actions: torch.Tensor) -> None:
        self.adapter.add_segment(frames, actions)

    def step(
        self, plan_ctx: Any | None, *, episode: int, replan: int
    ) -> list[dict[str, Any]]:
        return self.adapter.step(plan_ctx, episode=episode, replan=replan)

    @torch.no_grad()
    def snapshot_adapted_weights(self) -> list[torch.Tensor]:
        return [t.detach().clone() for t, _ in self.adapter._snapshot]

    @torch.no_grad()
    def load_adapted_weights(self, snapshot: list[torch.Tensor]) -> None:
        for (tensor, _), saved in zip(self.adapter._snapshot, snapshot, strict=True):
            tensor.copy_(saved)

    @torch.no_grad()
    def delta_l2_norm(self) -> float:
        sq = 0.0
        for p, (_, saved) in zip(
            self.adapter.pred_params + self.adapter.enc_params,
            self.adapter._snapshot[: len(self.adapter.pred_params) + len(self.adapter.enc_params)],
            strict=True,
        ):
            sq += float((p.detach() - saved).square().sum().item())
        return sq**0.5


def apply_optta_corruption(
    rgb_uint8: np.ndarray,
    name: str | None,
    level: float | None,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Apply official OpTTA online image corruptions (``blur``, ``dark``, ``snp``)."""
    if not name or name.lower() == "none":
        return rgb_uint8
    kind = name.lower()
    if kind == "blur":
        sigma = 2.0 if level is None else float(level)
        if sigma <= 0.0:
            return rgb_uint8
        k = max(3, int(2 * round(3.0 * sigma) + 1))
        t = torch.from_numpy(rgb_uint8).permute(2, 0, 1).to(torch.float32)
        blurred = TF.gaussian_blur(t, kernel_size=[k, k], sigma=[sigma, sigma])
        return np.clip(blurred.permute(1, 2, 0).numpy().round(), 0, 255).astype(np.uint8)
    if kind == "dark":
        factor = 0.5 if level is None else float(level)
        out = rgb_uint8.astype(np.float32) * factor
        return np.clip(out, 0, 255).astype(np.uint8)
    if kind == "snp":
        density = 0.05 if level is None else float(level)
        if rng is None:
            rng = np.random.default_rng(0)
        h, w = rgb_uint8.shape[:2]
        out = rgb_uint8.copy()
        n = int(density * h * w)
        ys = rng.integers(0, h, size=n)
        xs = rng.integers(0, w, size=n)
        out[ys, xs] = 255
        ys = rng.integers(0, h, size=n)
        xs = rng.integers(0, w, size=n)
        out[ys, xs] = 0
        return out
    raise ValueError(f"Unknown OpTTA corruption '{name}'. Use 'none', 'blur', 'dark', or 'snp'.")
