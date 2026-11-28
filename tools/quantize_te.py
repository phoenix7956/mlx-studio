#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""quantize_te.py —— 把 H3 的 文字塔 (Qwen3-VL 50 层) 量化, 让 常驻 内存 降 下来.

为什么 必须 做 这件事:
    出片 机 96G. DiT 4bit 24G + 文字塔 bf16 **48.7G** + 视频 VAE 9.7G = **82G 常驻**.
    剩下 十几 G 给 激活 —— 一 条 长一点 的 片 子 (打包 6 万多 行) 一次 就 把 激活 顶 出 去,
    macOS 只能 压缩 → 压缩器 63G → 每 步 从 28 秒 变 120 秒, 而且 **系统 回 不 来**.

    量化 后 文字塔: 8bit ≈ 24G / 4bit ≈ 14G. 常驻 降 到 58G / 48G, 激活 有 几十 G 余量.

用法:
    source ~/.ours/mlx_server/env.sh
    python tools/quantize_te.py --bits 8 --out ~/.ours/quant/h3-te-8bit
"""
import argparse
import gc
import json
import os
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="", help="原始 text_encoder 目录 (默认 用 env 里的 FL2VA)")
    ap.add_argument("--out", default="", help="量化 输出 目录")
    ap.add_argument("--bits", type=int, default=8, choices=(4, 8))
    ap.add_argument("--group-size", type=int, default=64)
    ap.add_argument("--no-vision", action="store_true")
    ap.add_argument("--quantize-vision", action="store_true",
                    help="也 量化 视觉塔 (默认 不 —— 误差 会 通过 deepstack 放大)")
    ap.add_argument("--shard-gb", type=float, default=4.0)
    args = ap.parse_args()

    import mlx.core as mx
    from mlx.utils import tree_flatten

    import engine as ENG
    from minimax_h3_mlx.quantize import apply_te_quantization_structure
    from minimax_h3_mlx.text_encoder import MiniMaxH3TextEncoder

    src = Path(args.src) if args.src else (Path(ENG.MLX_ROOT) / "text_encoder")
    out = Path(args.out) if args.out else (Path(ENG.QUANT_DIR).parent / ("h3-te-%dbit" % args.bits))

    print("[quant-te] 源: %s" % src, flush=True)
    print("[quant-te] 出: %s" % out, flush=True)
    t0 = time.time()
    te = MiniMaxH3TextEncoder(src, load_vision=not args.no_vision, dtype=mx.bfloat16)
    print("[quant-te] bf16 装好 (%.0f 秒)" % (time.time() - t0), flush=True)

    def foot(m):
        return sum(v.nbytes for _, v in tree_flatten(m.parameters())) / 1e9

    before = foot(te.language) + (foot(te.vision) if te.vision is not None else 0.0)
    print("[quant-te] 量化 前: %.1f GB" % before, flush=True)

    t0 = time.time()
    # 分 层 量化 —— 一次 量化 整棵 树 会 让 旧 的 bf16 权重 (48.7G) 和 新 的 量化 权重 (24G)
    # 同时 在 内存 里, 峰值 75G, 96G 的 机 顶 不住 (加载 时 已经 在 压缩 了).
    # 一 层 一 层 来: 量化 完 一 层 就 把 它 的 旧 权重 还 给 系统, 峰值 只 ~50G.
    from mlx.nn import quantize as _quantize
    from minimax_h3_mlx.quantize import te_predicate

    pred = te_predicate(args.bits, args.group_size)
    layers = list(getattr(te.language, "layers", []) or [])
    for i, layer in enumerate(layers):
        _quantize(layer, group_size=args.group_size, bits=args.bits, class_predicate=pred)
        gc.collect()
        mx.clear_cache()
        if i % 10 == 0:
            print("[quant-te]   量化 到 第 %d/%d 层" % (i + 1, len(layers)), flush=True)
    if te.vision is not None and args.quantize_vision:
        _quantize(te.vision, group_size=args.group_size, bits=args.bits, class_predicate=pred)
    mx.eval(te.language.parameters())
    if te.vision is not None:
        mx.eval(te.vision.parameters())
    gc.collect()
    mx.clear_cache()
    gc.collect()
    after = foot(te.language) + (foot(te.vision) if te.vision is not None else 0.0)
    print("[quant-te] 量化 后: %.1f GB (%.2fx, %.0f 秒)"
          % (after, before / after, time.time() - t0), flush=True)

    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)

    # 键 名 沿 用 原 checkpoint 的 前缀 —— 加载 时 直接 复用 端口 的 映射 逻辑.
    tensors = {}
    for path, value in tree_flatten(te.language.parameters()):
        tensors["model.language_model." + path] = value
    if te.vision is not None:
        for path, value in tree_flatten(te.vision.parameters()):
            tensors["model.visual." + path] = value

    limit = int(args.shard_gb * 1e9)
    shard, size, index, total = {}, 0, 0, 0
    for key in sorted(tensors):
        value = tensors[key]
        nbytes = value.nbytes
        if shard and size + nbytes > limit:
            index += 1
            total = index
            name = "model-%05d-of-%05d.safetensors" % (index, 0)
            print("[quant-te] 写 %s (%.1f GB)" % (name, size / 1e9), flush=True)
            mx.save_safetensors(str(out / name), dict(shard))
            shard, size = {}, 0
        shard[key] = value
        size += nbytes
    total = index + 1
    name = "model-%05d-of-%05d.safetensors" % (total, total)
    print("[quant-te] 写 %s (%.1f GB)" % (name, size / 1e9), flush=True)
    mx.save_safetensors(str(out / name), dict(shard))

    # 之前 写 的 分片 名字 里 的 总数 是 猜 的 —— 重命名 成 正确 的.
    for i in range(1, total + 1):
        old = out / ("model-%05d-of-%05d.safetensors" % (i, 0))
        new = out / ("model-%05d-of-%05d.safetensors" % (i, total))
        if old.exists() and old != new:
            os.rename(old, new)

    with open(out / "quant_config.json", "w") as fh:
        json.dump({"bits": args.bits, "group_size": args.group_size,
                   "quantize_vision_bits": args.bits if args.quantize_vision else None,
                   "source": str(src), "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                   "gb_before": round(before, 2), "gb_after": round(after, 2),
                   "load_vision": not args.no_vision}, fh, indent=2)
    print("[quant-te] 完 事 —— %s (%.1f GB → %.1f GB)" % (out, before, after), flush=True)


if __name__ == "__main__":
    main()
