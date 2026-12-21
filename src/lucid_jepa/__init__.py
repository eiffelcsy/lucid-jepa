"""lucid-jepa: latent self-satisfaction, steering, and faithfulness audits for JEPA."""

from lucid_jepa.models.jepa import JEPAWorldModel
from lucid_jepa.models.lewm import (
    SIGReg,
    UpstreamJEPA,
    build_official_lewm,
    load_lewm_from_hf_dir,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "JEPAWorldModel",
    "SIGReg",
    "UpstreamJEPA",
    "build_official_lewm",
    "load_lewm_from_hf_dir",
]
