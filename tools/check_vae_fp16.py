#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""check_vae_fp16.py —— 视频/音频 VAE 的 fp16 权重 数值 闸门.

背景 (2026-12-05):
    上游 的 视频 VAE 权重 是 **float32** (10.4 GB) —— 但 H3 只 在 768 短边 发布,
    fp16 的 精度 绰绰 有余, 而且 省 下 5.1 GB 常驻.
    ⚠ 坑: MLX 会 把 混合 dtype 的 运算 **提升** 到 float32 ——
        conv3d(f16 权重, f32 输入) → float32.  所以 光 换 权重 不够,
        latent 也 必须 跟着 权重 的 dtype 走 (见 pipeline.py 的 `_vae_dtype`).

本脚本:
    同一 个 latent → fp32 权重 解码 vs fp16 权重 解码 → 比 PSNR.
    判据:
        PSNR >= 40 dB → 通过 (肉眼 无差)
        PSNR >= 32 dB → 勉强
        更低          → 别 用

用法:
    source ~/.ours/mlx_server/env.sh
    python tools/check_vae_fp16.py
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=33, help="解码 多少 帧 (latent 帧数 = frames//4+1)")
    ap.add_argument("--height", type=int, default=96)
    ap.add_argument("--width", type=int, default=160)
    ap.add_argument("--fp16-dir", default="", help="fp16 权重 目录 (默认 <H3M_MLX_ROOT>/../FL2VA_fp16/video_vae)")
    ap.add_argument("--fp32-dir", default="", help="fp32 权重 目录 (默认 <H3M_MLX_ROOT>/video_vae)")
    args = ap.parse_args()

    import mlx.core as mx
    import numpy as np

    import engine as ENG
    from pathlib import Path
    from minimax_h3_mlx.load import load_video_vae

    root = Path(ENG.MLX_ROOT)
    fp32_dir = Path(args.fp32_dir) if args.fp32_dir else root / "video_vae"
    fp16_dir = Path(args.fp16_dir) if args.fp16_dir else root.parent / "FL2VA_fp16" / "video_vae"
    if fp32_dir.resolve() == fp16_dir.resolve():
        print("[check-vae] H3M_MLX_ROOT 已经 指向 fp16 目录 —— 拿 原版 对比 需要 --fp32-dir")
        return 1
    print("[check-vae] fp32: %s" % fp32_dir, flush=True)
    print("[check-vae] fp16: %s" % fp16_dir, flush=True)

    t0 = time.time()
    vae32 = load_video_vae(fp32_dir)
    print("[check-vae] fp32 装好 (%.0f 秒)" % (time.time() - t0), flush=True)
    t0 = time.time()
    vae16 = load_video_vae(fp16_dir)
    print("[check-vae] fp16 装好 (%.0f 秒)" % (time.time() - t0), flush=True)

    from mlx.utils import tree_flatten
    dtypes = {str(v.dtype) for _, v in tree_flatten(vae32.parameters())}
    dtypes16 = {str(v.dtype) for _, v in tree_flatten(vae16.parameters())}
    print("[check-vae] 权重 dtype: fp32=%s  fp16=%s" % (sorted(dtypes), sorted(dtypes16)), flush=True)

    mx.random.seed(0)
    cfg = vae32.config
    n_latent = max(1, args.frames // 4)
    latent = mx.random.normal((1, cfg.latent_channels, n_latent, args.height // 8, args.width // 8))

    def decode(vae, dtype):
        t = time.time()
        out = np.array(vae.decode(latent.astype(dtype)))
        return out, time.time() - t

    a, ta = decode(vae32, mx.float32)
    b, tb = decode(vae16, mx.float16)
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    mse = float(np.mean((a - b) ** 2))
    peak = float(max(a.max() - a.min(), 1e-9))
    psnr = float("inf") if mse <= 0 else 10.0 * np.log10(peak * peak / mse)
    verdict = "通过" if psnr >= 40 else ("勉强" if psnr >= 32 else "别 用")
    print("[check-vae] 解码 fp32 %.1f 秒 / fp16 %.1f 秒 | 输出 %s" % (ta, tb, a.shape), flush=True)
    print("[check-vae] PSNR = %.2f dB (mse %.3e) -> %s" % (psnr, mse, verdict), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
