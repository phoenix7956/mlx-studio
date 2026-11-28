"""Can this machine sustain peak compute, or does it fall off a cliff?

The DiT's per-block time ramps from 0.47s to 5.5s inside a single forward. That is an
11x drop, far more than ordinary thermal throttling (the GPU usually still holds
50-80% of peak). So before blaming the DiT code, measure a plain bf16 GEMM loop: if
sustained GEMM throughput also collapses, the machine is the problem, not the model.

Usage:
  python tools/probe_sustained_gemm.py --n 8192 --iters 30
"""

import argparse
import time

import mlx.core as mx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8192)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--dtype", default="bf16")
    ap.add_argument("--sleep", type=float, default=0.0,
                    help="每次 迭代 之后 睡 几 秒 (测 占空比: 睡 够 久 GPU 会不会 回到 快 状态)")
    ap.add_argument("--every", type=int, default=1, help="每 几次 打 一次 进度")
    args = ap.parse_args()

    dtype = {"bf16": mx.bfloat16, "fp16": mx.float16, "fp32": mx.float32}[args.dtype]
    n = args.n
    a = mx.random.normal(shape=(n, n)).astype(dtype)
    b = mx.random.normal(shape=(n, n)).astype(dtype)
    mx.eval(a, b)
    flops = 2.0 * n * n * n

    print("bf16 GEMM %dx%dx%d, %d 次" % (n, n, n, args.iters), flush=True)
    peak = 0.0
    tf = 0.0
    for i in range(args.iters):
        t0 = time.perf_counter()
        c = a @ b
        mx.eval(c)
        dt = time.perf_counter() - t0
        del c
        tf = flops / dt / 1e12
        peak = max(peak, tf)
        if args.sleep:
            time.sleep(args.sleep)
        if (i + 1) % max(1, args.every) == 0 or i == 0:
            print("  iter %2d  %6.3fs  %6.1f TFLOPS" % (i, dt, tf), flush=True)
    print("峰值 %.1f TFLOPS, 末次 %.1f TFLOPS" % (peak, tf), flush=True)


if __name__ == "__main__":
    main()
