#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""debug_te_quant.py —— 查 量化 文字塔 的 权重 到底 有 没有 装 对.

对 同一 个 线性层 (比如 layers.0.self_attn.q_proj):
    · 从 原 checkpoint 直接 读 原始 权重
    · 从 量化 目录 读 打包 权重, 反量化 回 来
    · 比 对 两者
顺便 打印 量化 目录 里 实际 有 的 键 (前 20 个) —— 键 对不上 是 最 常见 的 毛病.
"""
import glob
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    import mlx.core as mx
    import engine as ENG
    from minimax_h3_mlx.text_encoder import MiniMaxH3TextEncoder

    src = Path(ENG.MLX_ROOT) / "text_encoder"
    qdir = Path(ENG.QUANT_DIR).parent / "h3-te-8bit"
    recipe = json.load(open(qdir / "quant_config.json"))
    print("[dbg] 配方:", recipe)

    files = sorted(glob.glob(str(qdir / "*.safetensors")))
    print("[dbg] 量化 分片 %d 个" % len(files))
    w = mx.load(files[0])
    keys = sorted(w.keys())
    print("[dbg] 第一个 分片 %d 个 张量, 键 前 12 个:" % len(keys))
    for k in keys[:12]:
        print("      %-58s %s %s" % (k, w[k].shape, w[k].dtype))

    # 装 量化 版 的 文字塔, 看 模块树 里 的 参数名 和 形状
    te = MiniMaxH3TextEncoder(qdir, source_dir=src, load_vision=False)
    from mlx.utils import tree_flatten
    params = dict(tree_flatten(te.language.parameters()))
    sample = [k for k in sorted(params) if "layers.0.self_attn.q_proj" in k]
    print("[dbg] 模块树 里 q_proj 的 参数:", sample)
    for k in sample:
        print("      %-58s %s %s" % (k, params[k].shape, params[k].dtype))

    # 原 checkpoint 里 同 一个 层 的 权重
    orig = None
    for shard in sorted(glob.glob(str(src / "*.safetensors"))):
        t = mx.load(shard)
        key = "model.language_model.layers.0.self_attn.q_proj.weight"
        if key in t:
            orig = t[key]
            break
    print("[dbg] 原始 q_proj:", None if orig is None else (orig.shape, orig.dtype))
    if orig is None:
        print("[dbg] 没 找到 原始 权重 —— 键 名 可能 不一样")
        return

    # 反量化 对比
    try:
        deq = mx.dequantize(params["layers.0.self_attn.q_proj.weight"],
                            params["layers.0.self_attn.q_proj.scales"],
                            params["layers.0.self_attn.q_proj.biases"],
                            group_size=recipe["group_size"], bits=recipe["bits"])
        a = deq.astype(mx.float32)
        b = orig.astype(mx.float32)
        num = float(mx.sqrt(mx.sum((a - b) ** 2)).item())
        den = float(mx.sqrt(mx.sum(b * b)).item())
        print("[dbg] 反量化 后 rel-L2 = %.5f (0 就 是 完全 一致)" % (num / max(den, 1e-9)))
        print("[dbg] 原始  前 4 个: %s" % b.flatten()[:4].tolist())
        print("[dbg] 反量化 前 4 个: %s" % a.flatten()[:4].tolist())
    except Exception as e:
        print("[dbg] 反量化 失败: %s" % e)


if __name__ == "__main__":
    main()
