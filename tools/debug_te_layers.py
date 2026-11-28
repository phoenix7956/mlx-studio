#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""debug_te_layers.py —— 逐层 比对 量化 前 后 的 文字塔 输出, 找 出 坏 在 哪 一 层."""
import glob
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def rel_l2(a, b):
    import mlx.core as mx
    a = a.astype(mx.float32)
    b = b.astype(mx.float32)
    num = mx.sqrt(mx.sum((a - b) ** 2))
    den = mx.sqrt(mx.sum(b * b))
    return float((num / den).item()) if float(den.item()) > 0 else -1.0


def main():
    import mlx.core as mx
    from mlx.utils import tree_flatten
    import engine as ENG
    from minimax_h3_mlx.text_encoder import MiniMaxH3TextEncoder

    src = Path(ENG.MLX_ROOT) / "text_encoder"
    qdir = Path(ENG.QUANT_DIR).parent / "h3-te-8bit"
    prompt = "a cinematic shot of a rainy street at night, neon lights"

    out = {}
    for tag, mk in (("bf16", lambda: MiniMaxH3TextEncoder(src, load_vision=False)),
                    ("quant", lambda: MiniMaxH3TextEncoder(qdir, source_dir=src, load_vision=False))):
        te = mk()
        hidden, _ = te.encode(prompt, None)
        mx.eval(hidden)
        out[tag] = hidden
        print("[dbg] %-5s hidden norm=%.3f shape=%s" % (tag, float(mx.sqrt(mx.sum(hidden.astype(mx.float32) ** 2)).item()), hidden.shape), flush=True)
        # 留 住 前 3 层 的 中间 结果 —— 逐层 看 误差 是不是 从 某 一 层 开始 爆
        te._probe = {}
        out[tag + "_te"] = te
        import gc
        gc.collect()
        mx.clear_cache()

    print("[dbg] 纯文本 rel-L2 = %.5f" % rel_l2(out["bf16"], out["quant"]))


if __name__ == "__main__":
    main()
