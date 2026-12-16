"""GeoField-Distill: Surgical Transformer -> GeoField-H Architecture Distillation on Apple Silicon MLX.

Converts pretrained Qwen2.5 Instruct models (0.5B / 1.5B / 3B) into constant-memory
GeoField-H models by keeping Embeddings, SwiGLU FFNs, and 1-in-4 Sliding-Window Attention
layers while replacing 75% of quadratic attention layers with Exact-O(d) Householder-Delta
layers via 3-stage MOHAWK/RADLADS distillation.
"""
