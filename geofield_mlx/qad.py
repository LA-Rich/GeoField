"""Hyper-Compression: Mixed 2-bit/3-bit Quantization-Aware Distillation (QAD) for GeoField.

Compresses GeoField models 4.5x - 6.4x smaller than bf16 (e.g. 4B -> ~1.35 GB, 0.5B -> ~165 MB,
83M -> ~31 MB) with ZERO extra inference parameters or latency by:
  1. Mixed-Precision Sensitivity Allocation:
       - `q3_mixed`: FFN 3-bit (g64), GeoField Routing / Attention / Embed 4-bit (g64)
       - `q2_mixed`: FFN 2-bit (g32), GeoField Routing / Attention / Embed 4-bit (g64)
       - `q2_ultra`: FFN 2-bit (g64), GeoField Routing / Attention 3-bit (g64), Embed 4-bit (g64)
  2. Straight-Through Quantization-Aware Distillation (QAD):
       - Wraps targeted Linear & Embedding layers with exact MLX affine `mx.quantize` ->
         `mx.dequantize` STE in the forward pass, so training matches exported packed weights
         BIT-FOR-BIT!
       - Minimizes KL divergence (T=2.0) + CE anchoring against the frozen bf16 teacher so
         the 2-bit/3-bit weights, RMSNorms, and GeoField routing co-adapt to heal quantization
         error before exporting straight to native MLX packed `QuantizedLinear`!

Usage:
  uv run --no-project -p 3.12 --with mlx --with numpy python -B -u -m geofield_mlx.qad \
    --src results/geofield_distill/qwen05b_geofield_h_chat \
    --dst results/geofield_distill/qwen05b_geofield_h_q2_mixed_qad \
    --recipe q2_mixed --steps 400 --lr 2e-4
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten, tree_map

from geofield_mlx.fast_infer import load_geofield_any, make_quant_predicate


def _fake_quant_ste(w: mx.array, bits: int, group_size: int) -> mx.array:
    qw, sc, bi = mx.quantize(w, group_size=group_size, bits=bits)
    wq = mx.dequantize(qw, sc, bi, group_size=group_size, bits=bits)
    return w + mx.stop_gradient(wq - w)


class QADLinear(nn.Module):
    """Exact MLX affine STE drop-in replacement for nn.Linear during QAD healing."""

    def __init__(self, lin: nn.Linear, bits: int, group_size: int):
        super().__init__()
        self.bits = int(bits)
        self.group_size = int(group_size)
        self.weight = lin.weight
        if "bias" in lin:
            self.bias = lin.bias

    def __call__(self, x: mx.array) -> mx.array:
        wq = _fake_quant_ste(self.weight, self.bits, self.group_size)
        y = x @ wq.T
        if "bias" in self:
            y = y + self.bias
        return y

    def to_linear(self) -> nn.Linear:
        out_dim, in_dim = self.weight.shape
        lin = nn.Linear(in_dim, out_dim, bias=("bias" in self))
        lin.weight = self.weight
        if "bias" in self:
            lin.bias = self.bias
        return lin


class QADEmbedding(nn.Module):
    """Exact MLX affine STE drop-in replacement for nn.Embedding (including tied as_linear)."""

    def __init__(self, emb: nn.Embedding, bits: int, group_size: int):
        super().__init__()
        self.bits = int(bits)
        self.group_size = int(group_size)
        self.weight = emb.weight

    def __call__(self, x: mx.array) -> mx.array:
        wq = _fake_quant_ste(self.weight, self.bits, self.group_size)
        return wq[x]

    def as_linear(self, x: mx.array) -> mx.array:
        wq = _fake_quant_ste(self.weight, self.bits, self.group_size)
        return x @ wq.T

    def to_embedding(self) -> nn.Embedding:
        v, d = self.weight.shape
        emb = nn.Embedding(v, d)
        emb.weight = self.weight
        return emb


def _replace_modules(root: nn.Module, predicate, wrap: bool = True, prefix: str = ""):
    for name, child in list(root.children().items()):
        path = f"{prefix}.{name}" if prefix else name
        if isinstance(child, list):
            new_list = []
            changed = False
            for idx, item in enumerate(child):
                sub_path = f"{path}.{idx}"
                if isinstance(item, nn.Module):
                    _replace_modules(item, predicate, wrap=wrap, prefix=sub_path)
                new_list.append(item)
            if changed:
                setattr(root, name, new_list)
        elif isinstance(child, nn.Module):
            if wrap:
                spec = predicate(path, child)
                if isinstance(spec, dict):
                    if isinstance(child, nn.Linear):
                        setattr(root, name, QADLinear(child, spec["bits"], spec["group_size"]))
                        continue
                    if isinstance(child, nn.Embedding):
                        setattr(root, name, QADEmbedding(child, spec["bits"], spec["group_size"]))
                        continue
            else:
                if isinstance(child, QADLinear):
                    setattr(root, name, child.to_linear())
                    continue
                if isinstance(child, QADEmbedding):
                    setattr(root, name, child.to_embedding())
                    continue
            _replace_modules(child, predicate, wrap=wrap, prefix=path)


def _kl_temp_loss(student_lg: mx.array, teacher_lg: mx.array, temp: float = 2.0) -> mx.array:
    """Memory-efficient temperature-scaled KL(P_teacher || P_student) in float32."""
    inv_t = 1.0 / temp
    s_lse = mx.logsumexp(student_lg.astype(mx.float32) * inv_t, axis=-1, keepdims=True)
    t_lse = mx.logsumexp(teacher_lg.astype(mx.float32) * inv_t, axis=-1, keepdims=True)
    log_ps = student_lg.astype(mx.float32) * inv_t - s_lse
    log_pt = teacher_lg.astype(mx.float32) * inv_t - t_lse
    pt = mx.exp(log_pt)
    kl = mx.sum(pt * (log_pt - log_ps), axis=-1)
    return mx.mean(kl) * (temp * temp)


def _clip_grads(grads, max_norm: float = 1.0):
    flat = [v for _, v in tree_flatten(grads)]
    sq = sum(mx.sum(v.astype(mx.float32) ** 2) for v in flat)
    gn = mx.sqrt(sq + 1e-12)
    scale = mx.minimum(1.0, max_norm / (gn + 1e-6))
    return tree_map(lambda g: (g * scale).astype(g.dtype), grads), gn


def _eval_wt2(model, val_ids: np.ndarray, val_bytes: int, seq_len: int = 512, max_chunks: int = 32) -> tuple[float, float]:
    n_win = min(max_chunks, (len(val_ids) - 1) // seq_len)
    tot_nll = 0.0
    tot_tok = 0
    for i in range(0, n_win, 4):
        bs = min(4, n_win - i)
        xs = np.stack([val_ids[(i + j) * seq_len : (i + j + 1) * seq_len] for j in range(bs)])
        ys = np.stack([val_ids[(i + j) * seq_len + 1 : (i + j + 1) * seq_len + 1] for j in range(bs)])
        lg = model(mx.array(xs, dtype=mx.int32)).astype(mx.float32)
        ce = nn.losses.cross_entropy(lg, mx.array(ys, dtype=mx.int32), reduction="sum")
        mx.eval(ce)
        tot_nll += float(ce.item())
        tot_tok += bs * seq_len
    ppl = math.exp(min(20.0, tot_nll / max(1, tot_tok)))
    cov_b = val_bytes * (tot_tok / max(1, len(val_ids)))
    bpb = (tot_nll / math.log(2.0)) / max(1.0, cov_b)
    return bpb, ppl


def run_qad(
    src_dir: str | Path,
    dst_dir: str | Path,
    recipe: str = "q2_mixed",
    steps: int = 300,
    batch_size: int = 4,
    seq_len: int = 256,
    lr: float = 1.5e-4,
    temp: float = 2.0,
    ce_weight: float = 0.15,
    log_every: int = 50,
    seed: int = 42,
    drop_mtp: bool = True,
) -> dict:
    src = Path(src_dir)
    dst = Path(dst_dir)
    dst.mkdir(parents=True, exist_ok=True)

    teacher, kind, extra, meta, q_exist = load_geofield_any(src)
    if q_exist is not None:
        raise ValueError(f"QAD source {src} must be unquantized bf16 (got {q_exist})")

    student, _, _, _, _ = load_geofield_any(src)
    if drop_mtp and kind == "v4" and hasattr(student, "mtp_heads"):
        delattr(student, "mtp_heads")
        student.cfg.mtp_k = 1
        delattr(teacher, "mtp_heads")
        teacher.cfg.mtp_k = 1
        extra = dict(extra)
        extra["mtp_k"] = 1

    # Load matching tokenized calibration/distillation corpus + WikiText-2 val
    root = Path(__file__).resolve().parent.parent
    if kind == "distill":
        d_dir = root / "data" / "geofield_distill" / "qwen05b"
        dmeta = json.loads((d_dir / "meta.json").read_text())
        tr_path = d_dir / "train_mix.bin"
        if not tr_path.exists():
            tr_path = d_dir / "train_tokens.bin"
        tr_ids = np.fromfile(tr_path, dtype=np.uint32)
        va_ids = np.fromfile(d_dir / "val_wikitext2.bin", dtype=np.uint32)
        va_bytes = int(dmeta["val_wikitext2_bytes"])
    else:
        d_dir = root / "data" / "geofield_mlx"
        tr_ids = np.fromfile(d_dir / "train_fineweb.bin", dtype=np.uint16)
        va_ids = np.fromfile(d_dir / "val_wikitext2.bin", dtype=np.uint16)
        wt_bpt = json.loads((d_dir / "val_wikitext2.json").read_text())["bytes_per_tok"]
        va_bytes = int(round(len(va_ids) * wt_bpt))

    qcfg = {
        "recipe": recipe,
        "source": str(src),
        "drop_mtp": drop_mtp,
        "qad_steps": steps,
    }
    pred = make_quant_predicate(qcfg)

    # 1. Measure bf16 baseline
    bf16_bpb, bf16_ppl = _eval_wt2(teacher, va_ids, va_bytes, seq_len=512, max_chunks=32)
    print(f"=== QAD HYPER-COMPRESSION [{kind}] {src.name} -> {dst.name} ({recipe}) ===", flush=True)
    print(f"  [bf16 Teacher]     WT2 BPB={bf16_bpb:.4f} | PPL={bf16_ppl:.2f}", flush=True)

    # 2. Wrap student in exact MLX affine STE modules & measure naive (step 0) quantized loss
    _replace_modules(student, pred, wrap=True)
    mx.eval(student.parameters())
    naive_bpb, naive_ppl = _eval_wt2(student, va_ids, va_bytes, seq_len=512, max_chunks=32)
    print(f"  [Naive {recipe:8s}]  WT2 BPB={naive_bpb:.4f} | PPL={naive_ppl:.2f}", flush=True)

    # 3. Run QAD healing (only if steps > 0)
    if steps > 0:
        opt = optim.AdamW(learning_rate=lr, weight_decay=0.0)
        rng = np.random.default_rng(seed)
        max_start = len(tr_ids) - seq_len - 2

        def loss_fn(m, xb, yb, t_lg):
            s_lg = m(xb)
            kl = _kl_temp_loss(s_lg, t_lg, temp=temp)
            ce = mx.mean(nn.losses.cross_entropy(s_lg.astype(mx.float32), yb))
            return (1.0 - ce_weight) * kl + ce_weight * ce, kl

        vg = nn.value_and_grad(student, loss_fn)
        t0 = time.time()
        warmup = max(10, steps // 10)
        for step in range(steps):
            if step < warmup:
                cur_lr = lr * float(step + 1) / float(warmup)
            else:
                prog = float(step - warmup) / float(max(1, steps - warmup))
                cur_lr = lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            opt.learning_rate = cur_lr

            starts = rng.integers(0, max_start, size=batch_size)
            batch = np.stack([tr_ids[s : s + seq_len + 1] for s in starts]).astype(np.int32)
            xb = mx.array(batch[:, :-1])
            yb = mx.array(batch[:, 1:])

            t_lg = mx.stop_gradient(teacher(xb))
            mx.eval(t_lg)

            (tot_l, kl_l), grads = vg(student, xb, yb, t_lg)
            grads, gn = _clip_grads(grads, max_norm=1.0)
            opt.update(student, grads)
            mx.eval(student.parameters(), tot_l, kl_l, gn)

            if (step + 1) % log_every == 0 or (step + 1) == steps:
                cur_bpb, cur_ppl = _eval_wt2(student, va_ids, va_bytes, seq_len=512, max_chunks=32)
                dt = time.time() - t0
                print(
                    f"  [QAD {step+1:4d}/{steps}] kl={float(kl_l.item()):.4f} | lr={cur_lr:.2e} | "
                    f"WT2 BPB={cur_bpb:.4f} (PPL={cur_ppl:.2f}) [{dt:.0f}s]",
                    flush=True,
                )

    # 4. Unwrap STE -> native MLX packed quantization (BIT-FOR-BIT identical to QAD forward!)
    _replace_modules(student, pred, wrap=False)
    nn.quantize(student, class_predicate=pred)
    mx.eval(student.parameters())

    final_bpb, final_ppl = _eval_wt2(student, va_ids, va_bytes, seq_len=512, max_chunks=32)
    print(f"  [Exported Packed]  WT2 BPB={final_bpb:.4f} | PPL={final_ppl:.2f}", flush=True)

    weights = dict(tree_flatten(student.parameters()))
    out_sf = dst / "model.safetensors"
    mx.save_safetensors(str(out_sf), weights)
    if kind == "distill":
        (dst / "geofield_cfg.json").write_text(json.dumps(extra, indent=2))
    else:
        (dst / "config.json").write_text(json.dumps(extra, indent=2))
    (dst / "quant_config.json").write_text(json.dumps(qcfg, indent=2))
    if meta:
        (dst / "meta.json").write_text(json.dumps(meta, indent=2))

    src_mb = (src / "model.safetensors").stat().st_size / (1024 * 1024)
    dst_mb = out_sf.stat().st_size / (1024 * 1024)
    summary = {
        "src": str(src),
        "dst": str(dst),
        "kind": kind,
        "recipe": recipe,
        "steps": steps,
        "src_mb": round(src_mb, 2),
        "dst_mb": round(dst_mb, 2),
        "ratio": round(src_mb / max(dst_mb, 1e-6), 2),
        "bf16_wt2_ppl": round(bf16_ppl, 2),
        "naive_wt2_ppl": round(naive_ppl, 2),
        "qad_wt2_ppl": round(final_ppl, 2),
        "bf16_wt2_bpb": round(bf16_bpb, 4),
        "naive_wt2_bpb": round(naive_bpb, 4),
        "qad_wt2_bpb": round(final_bpb, 4),
    }
    (dst / "qad_report.json").write_text(json.dumps(summary, indent=2))
    print(
        f"  DONE! SSD: {src_mb:.1f} MB -> {dst_mb:.1f} MB ({summary['ratio']:.2f}x smaller!) | "
        f"WT2 PPL: {bf16_ppl:.2f} (bf16) -> {naive_ppl:.2f} (naive) -> {final_ppl:.2f} (QAD healed!)",
        flush=True,
    )
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--recipe", default="q2_mixed", choices=["q3_mixed", "q2_mixed", "q2_ultra"])
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--temp", type=float, default=2.0)
    ap.add_argument("--ce-weight", type=float, default=0.15)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    run_qad(
        args.src,
        args.dst,
        recipe=args.recipe,
        steps=args.steps,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        lr=args.lr,
        temp=args.temp,
        ce_weight=args.ce_weight,
        log_every=args.log_every,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
