#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""probe_dit_cache.py —— **MLX buffer cache 限额 扫描** (一次 装载, 多个 限额).

要 回答 的 问题 (249, 2026-11-28):
    DiT 前向 的 50 个 block 里, **前 5 个 0.3 秒, 后 5 个 3.4 秒** ——
    每 个 block 的 边际 成本 在 涨. 裸 GEMM 同 一 时刻 能 打 73.5 TFLOPS,
    但 DiT 只 有 ~7 TFLOPS. 逐 block 累积 的 只有 **MLX 的 buffer cache**:
    越 靠 后, cache 越 满 -> MLX 越 频繁 地 把 Metal buffer 还 给 驱动 ->
    dealloc 在 IOGPU 里 会 停 一 下 (就 是 以前 "死等" 的 那 条 路).

做法: 同 一 次 装载 里, 每 个 步 换 一个 cache 限额 (2/4/8/16/32/64 GiB),
    同时 用 一个 采样 线程 记录 压缩器 / 可用内存 —— 看 **慢 的 那 步** 是不是
    正好 是 **压缩器 开始 涨** 的 那 步.
"""
import argparse
import os
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

_samples = []
_marks = []


def _mem_snapshot():
    """MLX 活跃/缓存 + macOS 压缩器 + 可用内存."""
    import mlx.core as mx
    import subprocess
    act = cac = 0.0
    try:
        act = mx.get_active_memory() / 1073741824.0
        cac = mx.get_cache_memory() / 1073741824.0
    except Exception:
        pass
    comp = avail = 0.0
    try:
        out = subprocess.run(["vm_stat"], capture_output=True, text=True,
                             timeout=4).stdout
        page = 16384
        for line in out.splitlines():
            if line.startswith("Pages free"):
                avail = float(line.split(":")[1].strip().rstrip(".")) * page / 2**30
            if "Pages occupied by compressor" in line:
                comp = float(line.split(":")[1].strip().rstrip(".")) * page / 2**30
    except Exception:
        pass
    return act, cac, comp, avail


def _sampler(stop):
    while not stop.is_set():
        _samples.append((time.time(),) + _mem_snapshot())
        stop.wait(2.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sec", type=float, default=5.0)
    ap.add_argument("--width", type=int, default=832)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--mem-limit", type=float, default=60)
    ap.add_argument("--limits", default="2,4,8,16,32,64")
    ap.add_argument("--gemm", type=int, default=0)
    ap.add_argument("--block-eval", type=int, default=1,
                    help="1 = 每 个 block 之后 mx.eval (立刻 释放 中间 量); "
                         "0 = 不 求值 (整 个 前向 一次性 求值, 靠 pipeline 末尾 那 次)")
    args = ap.parse_args()

    limits = [float(x) for x in args.limits.split(",")]

    import mlx.core as mx
    import mlx_mem
    mlx_mem.apply_limits(mem_gib=args.mem_limit or None)

    if args.gemm:
        a = mx.random.normal((args.gemm, args.gemm)).astype(mx.bfloat16)
        b = mx.random.normal((args.gemm, args.gemm)).astype(mx.bfloat16)
        mx.eval(a, b)
        t0 = time.perf_counter()
        c = a @ b
        mx.eval(c)
        dt = time.perf_counter() - t0
        print("[gemm] n=%d  %.3f 秒  -> %.1f TFLOPS"
              % (args.gemm, dt, 2.0 * args.gemm ** 3 / dt / 1e12), flush=True)
        del a, b, c
        mx.clear_cache()

    import engine as ENG
    import minimax_h3_mlx.dit as DIT

    _orig_dit = DIT.MiniMaxH3DiT.__call__
    _orig_block = DIT.TransformerBlock.__call__
    state = {"i": 0}
    cur = []             # 当前 这 一个 前向 的 block 时间
    per_step = []        # 每 步 的 block 时间 列表

    def timed_dit(self, *a, **kw):
        # 前向 **开始** 之前 把 cache 限额 换掉 —— 这 一 步 就 用 这个 限额.
        i = state["i"]
        lim = limits[i] if i < len(limits) else limits[-1]
        mx.set_cache_limit(int(lim * 2 ** 30))
        _marks.append((time.time(), i + 1, lim))
        print("[probe] 步 %d 用 cache 限额 %g GiB" % (i + 1, lim), flush=True)
        state["i"] += 1
        out = _orig_dit(self, *a, **kw)
        per_step.append(list(cur))
        del cur[:]
        return out

    def timed_block(self, x, *a, **kw):
        t0 = time.perf_counter()
        out = _orig_block(self, x, *a, **kw)
        if args.block_eval:
            mx.eval(out)
        cur.append(time.perf_counter() - t0)
        return out

    DIT.MiniMaxH3DiT.__call__ = timed_dit
    DIT.TransformerBlock.__call__ = timed_block

    stop = threading.Event()
    th = threading.Thread(target=_sampler, args=(stop,), daemon=True)
    th.start()

    eng = ENG.Engine()
    eng.load()

    kw = dict(seconds=args.sec, steps=args.steps, seed=7,
              width=args.width, height=args.height)
    t0 = time.perf_counter()
    res = eng.generate("a cinematic shot of a rainy street at night", **kw)
    total = time.perf_counter() - t0

    DIT.MiniMaxH3DiT.__call__ = _orig_dit
    DIT.TransformerBlock.__call__ = _orig_block
    stop.set()

    print("", flush=True)
    print("=" * 70, flush=True)
    print("[probe] 行数 %d | 全程 %.1f 秒 | 步数 %d"
          % (getattr(res, "sequence_length", 0), total, args.steps), flush=True)
    print("-" * 70, flush=True)
    print("%-6s %-10s %-10s %-10s %-10s" % ("步", "限额GiB", "压缩器G", "可用G", "活跃G"),
          flush=True)
    for idx, (t, step_no, lim) in enumerate(_marks):
        nxt = _marks[idx + 1][0] if idx + 1 < len(_marks) else time.time()
        win = [s for s in _samples if t <= s[0] <= nxt]
        comp = max((s[3] for s in win), default=0.0)
        avail = min((s[4] for s in win), default=0.0)
        act = max((s[1] for s in win), default=0.0)
        print("%-6d %-10g %-10.1f %-10.1f %-10.1f"
              % (step_no, lim, comp, avail, act), flush=True)
    if per_step:
        print("-" * 70, flush=True)
        for i, bl in enumerate(per_step):
            if not bl:
                continue
            print("步 %d: block 中位 %.2f 秒 | 首 %.2f | 末 %.2f | 合计 %.1f"
                  % (i + 1, sorted(bl)[len(bl) // 2], bl[0], bl[-1], sum(bl)),
                  flush=True)
    print("=" * 70, flush=True)


if __name__ == "__main__":
    main()
