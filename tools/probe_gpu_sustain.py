"""Does the GPU keep its speed under sustained load, or does it throttle?

The 11-27 logs show 24,866-row clips finishing a step in 28s; today the same clip
takes ~150s. Standalone attention benchmarks swing between 0.26s and 1.9s for the
same shape, so the machine's throughput is not constant.

This probe runs a fixed workload repeatedly and prints every iteration, then repeats
after a cooldown. It runs a plain GEMM alongside the attention kernel so we can tell a
global clock/power throttle apart from an attention-specific one.

Usage:
  python tools/probe_gpu_sustain.py --seq 24866 --iters 12 --cooldown 30
"""

import argparse
import time

import mlx.core as mx


def attention_iteration(b, h, s, d, dtype):
    qkv = mx.random.normal(shape=(b, s, h, 3 * d)).astype(dtype)
    qkv = qkv.reshape(b, s, h, 3, d)
    q = qkv[:, :, :, 0].transpose(0, 2, 1, 3)
    k = qkv[:, :, :, 1].transpose(0, 2, 1, 3)
    v = qkv[:, :, :, 2].transpose(0, 2, 1, 3)
    out = mx.fast.scaled_dot_product_attention(q, k, v, scale=d**-0.5)
    mx.eval(out)
    del qkv, q, k, v, out


def gemm_iteration(n):
    a = mx.random.normal(shape=(n, n)).astype(mx.bfloat16)
    b = mx.random.normal(shape=(n, n)).astype(mx.bfloat16)
    out = a @ b
    mx.eval(out)
    del a, b, out


def report(tag, seconds, flops):
    tf = flops / seconds / 1e12
    print(f"  {tag:<28} {seconds:>8.3f}s  {tf:>7.1f} TFLOPS", flush=True)


def main(args):
    dtypes = {"bf16": mx.bfloat16, "fp16": mx.float16}
    dtype = dtypes[args.dtype]

    attn_flops = 4.0 * 1 * args.heads * args.seq * args.seq * args.head_dim
    gemm_flops = 2.0 * args.gemm_n**3

    for round_no in range(args.rounds):
        if round_no:
            print(f"\n-- cooldown {args.cooldown}s --", flush=True)
            time.sleep(args.cooldown)

        print(f"\n== round {round_no + 1}: attention S={args.seq} ==", flush=True)
        for i in range(args.iters):
            t0 = time.perf_counter()
            attention_iteration(1, args.heads, args.seq, args.head_dim, dtype)
            report(f"attention iter {i}", time.perf_counter() - t0, attn_flops)

        print(f"== round {round_no + 1}: gemm {args.gemm_n}^3 ==", flush=True)
        for i in range(max(2, args.iters // 3)):
            t0 = time.perf_counter()
            gemm_iteration(args.gemm_n)
            report(f"gemm iter {i}", time.perf_counter() - t0, gemm_flops)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seq", type=int, default=24866)
    p.add_argument("--heads", type=int, default=56)
    p.add_argument("--head-dim", type=int, default=128)
    p.add_argument("--dtype", default="bf16")
    p.add_argument("--iters", type=int, default=8)
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--cooldown", type=int, default=30)
    p.add_argument("--gemm-n", type=int, default=4096)
    main(p.parse_args())
