"""GeoField: Multi-Head O(d) Orthogonal-Delta Geometric Sequence Model.

A general-purpose, stackable sequence architecture combining:
  - Non-abelian O(d) Householder-product orthogonal state transport (Cartan-Dieudonne)
  - Exact zero-blur localized Delta erasure & write on continuous key poles
  - O(T * H * d * K) linear-time sequential / streaming execution with O(1) state memory
  - Exact O(log T) associative parallel-prefix scan
  - Built-in causal depthwise Conv1d token mixer and SwiGLU FFN
"""

from .model import (
    GeoFieldConfig,
    GeoFieldLM,
    count_params,
    load_checkpoint,
    save_checkpoint,
    train_geofield,
)

__all__ = [
    "GeoFieldConfig",
    "GeoFieldLM",
    "count_params",
    "save_checkpoint",
    "load_checkpoint",
    "train_geofield",
]
