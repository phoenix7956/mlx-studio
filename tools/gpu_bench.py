"""gpu_bench.py —— 裸 算力 体检 (不 碰 任何 模型).

用途: 分清 "机器/驱动 降级" 和 "DiT 那 条 路 慢".
    1. bf16 matmul 8192³      -> TFLOPS (M5 Ultra 应该 15~25)
    2. 4bit 量化 matmul       -> TFLOPS (DiT 走 的 是 这 条)
    3. 大 数组 拷贝 带宽       -> GB/s (看 显存 被 压缩 时 会 掉)
    4. attention (24000 seq)  -> 秒 (DiT 的 attention 规模)

用法:  python3 tools/gpu_bench.py
"""
import argparse
import time

import mlx.core as mx
import mlx.nn as nn


def gib(x):
    return x / 1073741824.0


def bench_matmul(n=8192, dtype=mx.bfloat16, reps=3):
    a = mx.random.normal((n, n)).astype(dtype)
    b = mx.random.normal((n, n)).astype(dtype)
    mx.eval(a, b)
    best = 0.0
    for _ in range(reps):
        t0 = time.perf_counter()
        c = a @ b
        mx.eval(c)
        dt = time.perf_counter() - t0
        best = max(best, 2.0 * n ** 3 / dt / 1e12)
        del c
    return best


def bench_qmatmul(n=8192, bits=4, group=64, reps=3):
    lin = nn.Linear(n, n, bias=False)
    lin.update({"weight": mx.random.normal((n, n)).astype(mx.bfloat16)})
    out = nn.quantize(lin, group_size=group, bits=bits)
    lin = out[0] if isinstance(out, tuple) else lin
    m = 1024
    x = mx.random.normal((m, n)).astype(mx.bfloat16)
    mx.eval(lin, x)
    best = 0.0
    for _ in range(reps):
        t0 = time.perf_counter()
        y = lin(x)
        mx.eval(y)
        dt = time.perf_counter() - t0
        best = max(best, 2.0 * m * n ** 2 / dt / 1e12)
        del y
    return best


def bench_copy(gib=8):
    n = min(int(gib * 1073741824 / 2), 2 ** 30)
    a = mx.zeros((n,), dtype=mx.bfloat16)
    mx.eval(a)
    t0 = time.perf_counter()
    b = a + 1
    mx.eval(b)
    dt = time.perf_counter() - t0
    gb = 2 * a.nbytes / 1e9
    del a, b
    return gb / dt


def bench_attention(seq=24000, heads=32, dim=64, reps=2):
    q = mx.random.normal((1, heads, seq, dim)).astype(mx.bfloat16)
    mx.eval(q)
    best = 1e9
    for _ in range(reps):
        t0 = time.perf_counter()
        o = mx.fast.scaled_dot_product_attention(q, q, q, scale=dim ** -0.5)
        mx.eval(o)
        best = min(best, time.perf_counter() - t0)
        del o
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8192)
    ap.add_argument("--seq", type=int, default=24000)
    args = ap.parse_args()

    info = mx.device_info()
    print("[device] %s" % info.get("device_name", "?"), flush=True)
    print("[device] max_recommended_working_set = %.1f GiB"
          % gib(info.get("max_recommended_working_set_size", 0)), flush=True)

    tf = bench_matmul(args.n)
    print("[bench] bf16 matmul %d³: %.2f TFLOPS" % (args.n, tf), flush=True)

    tfq = bench_qmatmul(args.n)
    print("[bench] 4bit qmatmul %d³: %.2f TFLOPS" % (args.n, tfq), flush=True)

    bw = bench_copy()
    print("[bench] 显存 拷贝 带宽: %.1f GB/s" % bw, flush=True)

    t = bench_attention(args.seq)
    print("[bench] attention seq=%d heads=32: %.2f s" % (args.seq, t), flush=True)

    print("[bench] MLX 活跃 %.1f GiB | 缓存 %.1f GiB | 上限 %.1f GiB"
          % (gib(mx.get_active_memory()), gib(mx.get_cache_memory()),
             gib(mx.get_memory_limit())), flush=True)


if __name__ == "__main__":
    main()
