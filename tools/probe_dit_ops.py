#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""probe_dit_ops.py —— **把 一 个 步 的 时间 拆 开**: 哪 个 算子 吃 了 多少.

要 回答 的 问题 (249, 2026-11-28):
    一 条 5 秒 片 (14,854 行) 的 **11 步 花了 1,443 秒** (131 秒/步).
    按 FLOPs 算 (50 层 x 5376 hidden x 14336 ffn x 14,854 行) 一个 前向 大约
    600 TFLOPs —— 131 秒 就 意味着 **只有 4.6 TFLOPS** 有效 吞吐.
    但 同 一 台 机 上 的 裸 GEMM 探针 打 出 过 98 TFLOPS (冷) / 23 TFLOPS (稳态).
    差 5~20 倍 → **不 是 机器 不够 快, 是 DiT 前向 里 有 个 算子 走 了 慢 路径**.

做法: 在 真 的 前向 里 给 每个 block / attention / FFN 套 一 层 计时,
    顺便 在 同一 次 运行 里 打 一 个 裸 GEMM 基线 (同 一 时刻 的 机器 状态).
    全部 用 mx.eval 强制 求值 —— MLX 是 惰性 的, 不 eval 量 到 的 是 图 构造 时间.
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sec", type=float, default=5.0)
    ap.add_argument("--width", type=int, default=832)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--steps", type=int, default=1)
    ap.add_argument("--mem-limit", type=float, default=60)
    ap.add_argument("--cache-limit", type=float, default=4)
    ap.add_argument("--gemm", type=int, default=8192)
    args = ap.parse_args()

    import mlx.core as mx
    import mlx_mem
    mlx_mem.apply_limits(mem_gib=args.mem_limit or None,
                         cache_gib=args.cache_limit or None)

    # ---- 裸 GEMM 基线: 同一 时刻 的 机器 状态 --------------------------------
    a = mx.random.normal((args.gemm, args.gemm)).astype(mx.bfloat16)
    b = mx.random.normal((args.gemm, args.gemm)).astype(mx.bfloat16)
    mx.eval(a, b)
    t0 = time.perf_counter()
    c = a @ b
    mx.eval(c)
    dt = time.perf_counter() - t0
    flops = 2.0 * args.gemm ** 3
    print("[gemm] n=%d  %.2f 秒  -> %.1f TFLOPS (bf16)"
          % (args.gemm, dt, flops / dt / 1e12), flush=True)
    del a, b, c
    mx.clear_cache()

    import engine as ENG
    import minimax_h3_mlx.dit as DIT

    # ---- 套 计时 -----------------------------------------------------------
    stats = {"block": [], "attn": [], "ffn": []}

    _orig_block = DIT.TransformerBlock.__call__
    _orig_attn = DIT.Attention.__call__
    _orig_ffn = DIT.FeedForward.__call__

    def timed_block(self, x, *a, **kw):
        t0 = time.perf_counter()
        out = _orig_block(self, x, *a, **kw)
        mx.eval(out)
        stats["block"].append(time.perf_counter() - t0)
        return out

    def timed_attn(self, x, *a, **kw):
        t0 = time.perf_counter()
        out = _orig_attn(self, x, *a, **kw)
        mx.eval(out)
        stats["attn"].append(time.perf_counter() - t0)
        return out

    def timed_ffn(self, x, *a, **kw):
        t0 = time.perf_counter()
        out = _orig_ffn(self, x, *a, **kw)
        mx.eval(out)
        stats["ffn"].append(time.perf_counter() - t0)
        return out

    DIT.TransformerBlock.__call__ = timed_block
    DIT.Attention.__call__ = timed_attn
    DIT.FeedForward.__call__ = timed_ffn

    eng = ENG.Engine()
    eng.load()

    t0 = time.perf_counter()
    res = eng.generate("a cinematic shot of a rainy street at night",
                       seconds=args.sec, steps=args.steps, seed=7,
                       width=args.width, height=args.height)
    total = time.perf_counter() - t0

    DIT.TransformerBlock.__call__ = _orig_block
    DIT.Attention.__call__ = _orig_attn
    DIT.FeedForward.__call__ = _orig_ffn

    n = len(stats["block"])
    if not n:
        print("[probe] 没 采 到 block 计时", flush=True)
        return
    blk = sorted(stats["block"])
    att = sum(stats["attn"])
    ffn = sum(stats["ffn"])
    tot = sum(stats["block"])
    print("", flush=True)
    print("=" * 62, flush=True)
    print("[probe] 行数 %d | block 数 %d | 前向 合计 %.1f 秒 | 全程 %.1f 秒"
          % (getattr(res, "sequence_length", 0), n, tot, total), flush=True)
    print("[probe] 每 block: 中位 %.3f 秒 | 最慢 %.3f | 最快 %.3f"
          % (blk[n // 2], blk[-1], blk[0]), flush=True)
    print("[probe] attention 合计 %.1f 秒 (%.0f%%) | FFN 合计 %.1f 秒 (%.0f%%) | 其余 %.1f 秒"
          % (att, 100 * att / max(tot, 1e-9), ffn, 100 * ffn / max(tot, 1e-9),
             tot - att - ffn), flush=True)
    print("[probe] 前 5 个 block: %s"
          % ", ".join("%.2f" % v for v in stats["block"][:5]), flush=True)
    print("[probe] 后 5 个 block: %s"
          % ", ".join("%.2f" % v for v in stats["block"][-5:]), flush=True)
    print("=" * 62, flush=True)


if __name__ == "__main__":
    main()
