"""probe_dit_layers.py —— 逐 层 计时: DiT 前向 的 时间 到底 花 在 哪.

用法:
    python3 tools/probe_dit_layers.py --sec 3 --steps 1

做法: 给 TransformerBlock / Attention / FeedForward 的 __call__ 套 计时器,
      每 块 结束 就 mx.eval 一次 (逼 GPU 真的 算完), 打印 每 块 的 耗时.
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sec", type=float, default=3.0)
    ap.add_argument("--width", type=int, default=1344)
    ap.add_argument("--height", type=int, default=768)
    ap.add_argument("--steps", type=int, default=1)
    ap.add_argument("--mem-limit", type=float, default=96)
    ap.add_argument("--cache-limit", type=float, default=64)
    ap.add_argument("--no-limits", action="store_true",
                    help="完全不 设 MLX 上限 (用 MLX 默认 = GPU 建议 工作集)")
    args = ap.parse_args()

    import mlx.core as mx
    import mlx_mem
    if not args.no_limits:
        mlx_mem.apply_limits(mem_gib=args.mem_limit or None,
                             cache_gib=args.cache_limit or None)
    else:
        print("[probe] 不 设 上限 (MLX 默认)", flush=True)

    import engine as ENG
    from minimax_h3_mlx.dit import TransformerBlock, Attention, FeedForward

    stats = {"attn": 0.0, "mlp": 0.0, "block": 0.0}

    orig_attn = Attention.__call__
    orig_mlp = FeedForward.__call__
    orig_block = TransformerBlock.__call__

    def attn(self, *a, **kw):
        t0 = time.perf_counter()
        r = orig_attn(self, *a, **kw)
        mx.eval(r)
        stats["attn"] += time.perf_counter() - t0
        return r

    def mlp(self, *a, **kw):
        t0 = time.perf_counter()
        r = orig_mlp(self, *a, **kw)
        mx.eval(r)
        stats["mlp"] += time.perf_counter() - t0
        return r

    def block(self, *a, **kw):
        t0 = time.perf_counter()
        r = orig_block(self, *a, **kw)
        mx.eval(r)
        dt = time.perf_counter() - t0
        stats["block"] += dt
        print("  block %2d: %6.2fs  (attn %6.2fs / mlp %6.2fs)"
              % (getattr(self, "_probe_idx", -1), dt, stats["attn"], stats["mlp"]),
              flush=True)
        stats["attn"] = 0.0
        stats["mlp"] = 0.0
        return r

    Attention.__call__ = attn
    FeedForward.__call__ = mlp
    TransformerBlock.__call__ = block

    eng = ENG.Engine()
    eng.load()
    for i, b in enumerate(eng.pipe.dit.blocks):
        try:
            b._probe_idx = i
        except Exception:
            pass

    t0 = time.time()
    print("[probe] 开始 生成 (秒=%.1f) ..." % args.sec, flush=True)
    res = eng.generate("a cinematic shot of a rainy street at night",
                       seconds=args.sec, steps=args.steps, seed=7,
                       width=args.width, height=args.height)
    print("[probe] 跑 通 了! 用时 %.1f 秒" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
