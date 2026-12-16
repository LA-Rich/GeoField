"""GeoField-MLX: Apple Silicon Metal GPU implementation of GeoField & GeoField-H.

Scales Exact-O(d) Householder-Delta + Constant-Memory Relative-Bias SWA to
50M-500M+ parameters on Apple Silicon GPUs via custom fused Metal register kernels.
"""

from .model import GeoFieldMLXConfig, GeoFieldMLX, count_mlx_params

__all__ = ["GeoFieldMLXConfig", "GeoFieldMLX", "count_mlx_params"]
