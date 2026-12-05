#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""check_h3_e2e.py —— 端到端 跑 一 条 H3 出片, 量 内存/步时, 并 可 与 另 一 份 权重 比 PSNR.

用途:
    重新 量化 之后, 要 证明 两 件事:
      1) **还 能 出片** (没 崩, 画面 对) —— 看 内存 / 步时 / 输出 尺寸;
      2) **画面 没 变** —— 同 一个 seed, 新 权重 vs 老 权重, 解码 出来 的 帧 比 PSNR.

用法:
    # 新 权重
    python tools/check_h3_e2e.py --quant-dir ~/.ours/quant/h3-mlx-4bit-v2 \
        --mlx-root .../FL2VA_fp16 --image 首帧.png --save /tmp/new.npy
    # 老 权重 (基线)
    python tools/check_h3_e2e.py --quant-dir ~/.ours/quant/h3-mlx-4bit \
        --mlx-root .../FL2VA --image 首帧.png --save /tmp/old.npy
    # 比 对
    python tools/check_h3_e2e.py --compare /tmp/old.npy /tmp/new.npy
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quant-dir", default="", help="DiT 量化 目录")
    ap.add_argument("--mlx-root", default="", help="FL2VA 目录 (VAE 在 这 下面)")
    ap.add_argument("--te-dir", default="", help="文字塔 量化 目录")
    ap.add_argument("--image", default="", help="首帧 图")
    ap.add_argument("--prompt", default="a cinematic shot of a rainy street at night, neon lights")
    ap.add_argument("--seconds", type=float, default=2.0)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--width", type=int, default=1344)
    ap.add_argument("--height", type=int, default=768)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save", default="", help="把 解码 出来 的 帧 存 成 .npy")
    ap.add_argument("--compare", nargs=2, default=None, metavar=("OLD", "NEW"))
    args = ap.parse_args()

    if args.compare:
        import numpy as np
        a = np.load(args.compare[0])
        b = np.load(args.compare[1])
        n = min(a.shape[0], b.shape[0])
        a = a[:n].astype(np.float64)
        b = b[:n].astype(np.float64)
        mse = float(np.mean((a - b) ** 2))
        peak = 255.0
        psnr = float("inf") if mse <= 0 else 10.0 * np.log10(peak * peak / mse)
        verdict = "通过" if psnr >= 35 else ("勉强" if psnr >= 28 else "别 用")
        print("[e2e] 帧数 %d | PSNR = %.2f dB (mse %.3e) -> %s" % (n, psnr, mse, verdict))
        return 0

    if args.quant_dir:
        os.environ["H3M_QUANT_DIR"] = os.path.abspath(os.path.expanduser(args.quant_dir))
    if args.mlx_root:
        os.environ["H3M_MLX_ROOT"] = os.path.abspath(os.path.expanduser(args.mlx_root))
    if args.te_dir:
        os.environ["H3M_TE_QUANT_DIR"] = os.path.abspath(os.path.expanduser(args.te_dir))

    import mlx.core as mx
    import numpy as np
    import engine as ENG

    print("[e2e] DiT  %s" % ENG.QUANT_DIR, flush=True)
    print("[e2e] 根   %s" % ENG.MLX_ROOT, flush=True)
    print("[e2e] 塔   %s" % ENG.TE_QUANT_DIR, flush=True)

    eng = ENG.Engine()
    t0 = time.time()
    eng.load()
    print("[e2e] 装 好 (%.0f 秒) | 活跃 %.1f GB | 缓存 %.1f GB"
          % (time.time() - t0, mx.get_active_memory() / 2**30, mx.get_cache_memory() / 2**30), flush=True)

    def _watch(i, dt):
        print("  步 %d/%d  %5.1fs | 活跃 %.1fG | 缓存 %.1fG"
              % (i + 1, args.steps, dt, mx.get_active_memory() / 2**30,
                 mx.get_cache_memory() / 2**30), flush=True)

    eng.on_step_done = _watch

    images = []
    if args.image:
        from PIL import Image
        images = [Image.open(args.image).convert("RGB")]

    res = eng.generate(args.prompt, seconds=args.seconds, steps=args.steps, seed=args.seed,
                        height=args.height, width=args.width,
                        images=images, keyframe_anchors=("first",) if images else ())
    print("[e2e] 出片: %d 帧 %dx%d | 每步 %.1f 秒 | 总 %.0f 秒 | 打包 %d 行"
          % (res.num_frames, res.width, res.height, res.seconds_per_step,
             res.total_seconds, res.sequence_length), flush=True)
    print("[e2e] 活跃 %.1f GB | 缓存 %.1f GB"
          % (mx.get_active_memory() / 2**30, mx.get_cache_memory() / 2**30), flush=True)

    if args.save:
        np.save(os.path.abspath(os.path.expanduser(args.save)), res.video)
        print("[e2e] 已存 %s" % args.save, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
