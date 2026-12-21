"""Direct wrapper loading the official LeWorldModel repo (third_party/le-wm).

Loads ``jepa.py`` and ``module.py`` via ``importlib`` under private module
names so upstream code runs verbatim without mutating ``sys.path`` or colliding
with a top-level ``module`` package.
"""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
from types import ModuleType
from typing import Any

import torch
import torch.nn as nn
from transformers import ViTConfig, ViTModel

_VIT_SIZE_CONFIGS: dict[str, dict[str, int]] = {
    "tiny": {"hidden_size": 192, "num_hidden_layers": 12, "num_attention_heads": 3},
    "small": {"hidden_size": 384, "num_hidden_layers": 12, "num_attention_heads": 6},
    "base": {"hidden_size": 768, "num_hidden_layers": 12, "num_attention_heads": 12},
    "large": {"hidden_size": 1024, "num_hidden_layers": 24, "num_attention_heads": 16},
    "huge": {"hidden_size": 1280, "num_hidden_layers": 32, "num_attention_heads": 16},
}


def get_lewm_repo_dir() -> Path:
    """Resolve the local checkout of ``lucas-maes/le-wm``."""
    env_override = os.environ.get("LUCID_JEPA_LEWM_DIR")
    if env_override:
        repo_dir = Path(env_override).expanduser().resolve()
    else:
        repo_dir = Path(__file__).resolve().parents[3] / "third_party" / "le-wm"
    if not (repo_dir / "jepa.py").is_file() or not (repo_dir / "module.py").is_file():
        raise FileNotFoundError(
            f"Official le-wm files not found at {repo_dir}. "
            "Run `git submodule update --init --recursive` or set LUCID_JEPA_LEWM_DIR."
        )
    return repo_dir


def _load_python_file(module_name: str, file_path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create module spec for {file_path}.")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_REPO_DIR = get_lewm_repo_dir()
_LEWM_MODULE = _load_python_file("_lucid_lewm_module", _REPO_DIR / "module.py")
_LEWM_JEPA = _load_python_file("_lucid_lewm_jepa", _REPO_DIR / "jepa.py")

UpstreamJEPA = _LEWM_JEPA.JEPA
ARPredictor = _LEWM_MODULE.ARPredictor
ConditionalBlock = _LEWM_MODULE.ConditionalBlock
Embedder = _LEWM_MODULE.Embedder
MLP = _LEWM_MODULE.MLP
SIGReg = _LEWM_MODULE.SIGReg


def build_lewm_vit_encoder(
    size: str = "tiny",
    patch_size: int = 14,
    image_size: int = 224,
    pretrained: bool = False,
    use_mask_token: bool = False,
    **kwargs: Any,
) -> ViTModel:
    """Build HuggingFace ``ViTModel`` matching ``stable_pretraining.backbone.utils.vit_hf``."""
    if size not in _VIT_SIZE_CONFIGS:
        raise ValueError(f"Invalid size '{size}'. Choose from {list(_VIT_SIZE_CONFIGS.keys())}.")

    config_params = dict(_VIT_SIZE_CONFIGS[size])
    config_params["intermediate_size"] = config_params["hidden_size"] * 4
    config_params["image_size"] = image_size
    config_params["patch_size"] = patch_size
    config_params.update(kwargs)

    if pretrained:
        model_name = f"google/vit-{size}-patch{patch_size}-{image_size}"
        model = ViTModel.from_pretrained(
            model_name,
            add_pooling_layer=False,
            use_mask_token=use_mask_token,
        )
    else:
        config = ViTConfig(**config_params)
        model = ViTModel(config, add_pooling_layer=False, use_mask_token=use_mask_token)

    model.config.interpolate_pos_encoding = True
    return model


def build_official_lewm(
    *,
    action_dim: int,
    history_size: int = 3,
    embed_dim: int = 192,
    encoder_cfg: dict[str, Any] | None = None,
    predictor_cfg: dict[str, Any] | None = None,
    action_encoder_cfg: dict[str, Any] | None = None,
    projector_cfg: dict[str, Any] | None = None,
    pred_proj_cfg: dict[str, Any] | None = None,
) -> UpstreamJEPA:
    """Construct an official ``lucas-maes/le-wm`` ``JEPA`` model."""
    enc_params = {
        "size": "tiny",
        "patch_size": 14,
        "image_size": 224,
        "pretrained": False,
        "use_mask_token": False,
    }
    if encoder_cfg:
        enc_params.update(encoder_cfg)
    encoder = build_lewm_vit_encoder(**enc_params)

    pred_params = {
        "num_frames": history_size,
        "input_dim": embed_dim,
        "hidden_dim": embed_dim,
        "output_dim": embed_dim,
        "depth": 6,
        "heads": 16,
        "mlp_dim": 2048,
        "dim_head": 64,
        "dropout": 0.1,
        "emb_dropout": 0.0,
    }
    if predictor_cfg:
        pred_params.update(predictor_cfg)
    predictor = ARPredictor(**pred_params)

    act_params = {
        "input_dim": action_dim,
        "smoothed_dim": action_dim,
        "emb_dim": embed_dim,
        "mlp_scale": 4,
    }
    if action_encoder_cfg:
        act_params.update(action_encoder_cfg)
    action_encoder = Embedder(**act_params)

    def _build_mlp(overrides: dict[str, Any] | None) -> MLP:
        params: dict[str, Any] = {
            "input_dim": embed_dim,
            "hidden_dim": 2048,
            "output_dim": embed_dim,
            "use_batch_norm": True,
        }
        if overrides:
            params.update(overrides)
        use_bn = bool(params.pop("use_batch_norm", True))
        norm_fn = nn.BatchNorm1d if use_bn else nn.Identity
        return MLP(**params, norm_fn=norm_fn)

    projector = _build_mlp(projector_cfg)
    pred_proj = _build_mlp(pred_proj_cfg)

    return UpstreamJEPA(
        encoder=encoder,
        predictor=predictor,
        action_encoder=action_encoder,
        projector=projector,
        pred_proj=pred_proj,
    )


_VIT_V4_TO_V5_SUBMODULES: tuple[tuple[str, str], ...] = (
    (".attention.attention.query.", ".attention.q_proj."),
    (".attention.attention.key.", ".attention.k_proj."),
    (".attention.attention.value.", ".attention.v_proj."),
    (".attention.output.dense.", ".attention.o_proj."),
    (".intermediate.dense.", ".mlp.fc1."),
    (".output.dense.", ".mlp.fc2."),
)


def _remap_vit_state_dict(
    state_dict: dict[str, torch.Tensor],
    model_keys: set[str],
) -> dict[str, torch.Tensor]:
    """Remap transformers v4 ViTModel layer keys to v5 when needed."""
    needs_v5 = any(k.startswith("encoder.layers.") for k in model_keys)
    has_v4 = any(k.startswith("encoder.encoder.layer.") for k in state_dict)
    if not (needs_v5 and has_v4):
        return state_dict

    remapped: dict[str, torch.Tensor] = {}
    for key, value in state_dict.items():
        if key.startswith("encoder.encoder.layer."):
            new_key = "encoder.layers." + key[len("encoder.encoder.layer.") :]
            for old_sub, new_sub in _VIT_V4_TO_V5_SUBMODULES:
                if old_sub in new_key:
                    new_key = new_key.replace(old_sub, new_sub, 1)
                    break
            remapped[new_key] = value
        else:
            remapped[key] = value
    return remapped


def load_lewm_from_hf_dir(
    model_dir: str | Path,
    map_location: str | torch.device = "cpu",
) -> tuple[UpstreamJEPA, dict[str, Any]]:
    """Load an official Hugging Face LeWM checkpoint directory (config.json + weights.pt)."""
    src = Path(model_dir)
    cfg_path = src / "config.json"
    weights_path = src / "weights.pt"
    if not cfg_path.is_file() or not weights_path.is_file():
        raise FileNotFoundError(
            f"Expected config.json and weights.pt inside {src} (e.g., from quentinll/lewm-pusht)."
        )

    cfg = json.loads(cfg_path.read_text())
    enc_cfg = {
        k: v
        for k, v in cfg["encoder"].items()
        if k in {"size", "patch_size", "image_size", "pretrained", "use_mask_token"}
    }
    pred_cfg = {k: v for k, v in cfg["predictor"].items() if k != "_target_"}
    act_cfg = {k: v for k, v in cfg["action_encoder"].items() if k != "_target_"}
    proj_cfg = {
        "input_dim": cfg["projector"]["input_dim"],
        "hidden_dim": cfg["projector"]["hidden_dim"],
        "output_dim": cfg["projector"]["output_dim"],
        "use_batch_norm": True,
    }
    pred_proj_cfg = {
        "input_dim": cfg["pred_proj"]["input_dim"],
        "hidden_dim": cfg["pred_proj"]["hidden_dim"],
        "output_dim": cfg["pred_proj"]["output_dim"],
        "use_batch_norm": True,
    }

    state_dict = torch.load(weights_path, map_location=map_location, weights_only=False)
    # Upstream Embedder defaults smoothed_dim=10; some HF config.json files omit it
    # (e.g., quentinll/lewm-cube has input_dim=25, smoothed_dim=10).
    if "smoothed_dim" not in act_cfg and "action_encoder.patch_embed.weight" in state_dict:
        act_cfg["smoothed_dim"] = int(state_dict["action_encoder.patch_embed.weight"].shape[0])

    model = build_official_lewm(
        action_dim=int(act_cfg["input_dim"]),
        history_size=int(pred_cfg["num_frames"]),
        embed_dim=int(pred_cfg["output_dim"]),
        encoder_cfg=enc_cfg,
        predictor_cfg=pred_cfg,
        action_encoder_cfg=act_cfg,
        projector_cfg=proj_cfg,
        pred_proj_cfg=pred_proj_cfg,
    )
    state_dict = _remap_vit_state_dict(state_dict, set(model.state_dict().keys()))
    model.load_state_dict(state_dict, strict=True)
    return model, cfg
