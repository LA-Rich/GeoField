"""GeoField-Torch: PyTorch + Fused Triton CUDA Pretraining Stack for GeoField-H.

Ready for single-GPU or multi-GPU (torchrun DDP) from-scratch pretraining on
NVIDIA H100 / B200 / A100 GPUs, with exact CPU/MPS fallback and full parity tests.
"""

from .kernels import householder_delta_recurrence, TRITON_AVAILABLE
from .muon import MuonAdamW, newton_schulz_5
from .model import (
    GeoFieldConfig,
    GeoFieldLM,
    geofield_125m,
    geofield_350m,
    geofield_760m,
    geofield_1b5,
    PRESETS,
)

__all__ = [
    "GeoFieldConfig",
    "GeoFieldLM",
    "householder_delta_recurrence",
    "TRITON_AVAILABLE",
    "geofield_125m",
    "geofield_350m",
    "geofield_760m",
    "geofield_1b5",
    "PRESETS",
]
