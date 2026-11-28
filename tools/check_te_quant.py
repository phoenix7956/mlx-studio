#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""check_te_quant.py —— 文字塔 量化 的 质量 闸门.

量化 文字塔 (48.7G → 28.4G) 是 为了 给 激活 留 出 几十 G 余量. 但 量化 会 改 条件 向量,
改 太多 就 会 让 出片 变 味 —— 所以 必须 拿 同一 个 提示词 + 同一 张 图, 比 对 量化 前 后
的 hidden states 差 多少.

判据 (跟 port 量化 DiT 的 口径 一致):
    rel-L2 < 0.02  → 通过 (条件 几乎 没 变)
    rel-L2 < 0.05  → 勉强 (能 出片, 但 要 盯 着 看)
    更大          → 别 用

用法:
    source ~/.ours/mlx_server/env.sh
    python tools/check_te_quant.py --image "图片.png"
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def encode_with(te, prompt, images):
    import mlx.core as mx
    t0 = time.time()
    hidden, tags = te.encode(prompt, images)
    mx.eval(hidden)
    dt = time.time() - t0
    return hidden, tags, dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default="", help="首帧 图 (可 选)")
    ap.add_argument("--prompt", default="a cinematic shot of a rainy street at night, neon lights")
    ap.add_argument("--bits", type=int, default=8)
    args = ap.parse_args()

    import mlx.core as mx
    from PIL import Image
    import engine as ENG
    from pathlib import Path
    from minimax_h3_mlx.text_encoder import MiniMaxH3TextEncoder

    src = Path(ENG.MLX_ROOT) / "text_encoder"
    qdir = Path(ENG.QUANT_DIR).parent / ("h3-te-%dbit" % args.bits)
    images = []
    if args.image:
        images = [Image.open(args.image).convert("RGB")]

    out = {}
    for tag, kwargs in (("bf16", {"load_vision": bool(images)}),
                        ("quant", {"load_vision": bool(images)})):
        if tag == "quant":
            if not qdir.exists():
                print("[check] 没有 %s —— 先 跑 tools/quantize_te.py" % qdir)
                return
            te = MiniMaxH3TextEncoder(qdir, source_dir=src, **kwargs)
        else:
            te = MiniMaxH3TextEncoder(src, **kwargs)
        active = mx.get_active_memory() / 1073741824.0
        hidden, tags, dt = encode_with(te, args.prompt, images)
        out[tag] = hidden
        print("[check] %-5s 活跃 %.1fG | 编码 %.2f 秒 | 行数 %s"
              % (tag, active, dt, hidden.shape), flush=True)
        del te
        import gc
        gc.collect()
        mx.clear_cache()

    a = out["bf16"]
    b = out["quant"]
    if a.shape != b.shape:
        print("[check] 形状 不一样: %s vs %s" % (a.shape, b.shape))
        return
    diff = (a.astype(mx.float32) - b.astype(mx.float32))
    num = mx.sqrt(mx.sum(diff * diff))
    den = mx.sqrt(mx.sum(a.astype(mx.float32) * a.astype(mx.float32)))
    rel = float((num / den).item())
    worst = float(mx.max(mx.abs(diff)).item())
    scale = float(mx.max(mx.abs(a)).item())
    verdict = "通过" if rel < 0.02 else ("勉强" if rel < 0.05 else "别 用")
    print("[check] 条件 向量 rel-L2 = %.5f | 最大 偏差 %.4f (量程 %.2f) → %s"
          % (rel, worst, scale, verdict), flush=True)


if __name__ == "__main__":
    main()
