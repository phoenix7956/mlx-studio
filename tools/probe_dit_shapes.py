"""probe_dit_shapes.py —— 用 DiT 真实 的 形状, 测 机器 到底 能 出 多少 TFLOPS.

DiT 每 层 的 两个 大头:
    · MLP    : (24452, 5376) @ (5376, 28672)   4bit
    · attn   : SDPA (1, 56, 24452, 128)
如果 这 两个 都 只 跑 出 ~10 TFLOPS (而 大 GEMM 有 94), 那 机器 就是 被 限住了.
"""
import time

import mlx.core as mx
import mlx.nn as nn


def gib(x):
    return x / 1073741824.0


def bench(fn, flops, secs=2.0):
    fn()
    t0 = time.perf_counter()
    reps = 0
    while time.perf_counter() - t0 < secs:
        fn()
        reps += 1
    dt = time.perf_counter() - t0
    return reps * flops / dt / 1e12, dt / reps


def main():
    M, K, N = 24452, 5376, 28672
    lin = nn.Linear(K, N, bias=False)
    lin.update({"weight": mx.random.normal((N, K)).astype(mx.bfloat16)})
    out = nn.quantize(lin, group_size=64, bits=4)
    q = out[0] if isinstance(out, tuple) else lin
    x = mx.random.normal((M, K)).astype(mx.bfloat16)
    mx.eval(q, x)
    tf, dt = bench(lambda: mx.eval(q(x)), 2.0 * M * K * N)
    print("[shape] MLP  (%d,%d)@(%d,%d) 4bit : %6.1f TFLOPS  (%.3f 秒/次)"
          % (M, K, K, N, tf, dt), flush=True)

    S, H, D = 24452, 56, 128
    qq = mx.zeros((1, H, S, D), dtype=mx.bfloat16)
    mx.eval(qq)
    tf, dt = bench(
        lambda: mx.eval(mx.fast.scaled_dot_product_attention(qq, qq, qq, scale=D ** -0.5)),
        4.0 * S * S * H * D)
    print("[shape] SDPA  (1,%d,%d,%d) bf16  : %6.1f TFLOPS  (%.3f 秒/次)"
          % (H, S, D, tf, dt), flush=True)

    n = 8192
    lin2 = nn.Linear(n, n, bias=False)
    lin2.update({"weight": mx.random.normal((n, n)).astype(mx.bfloat16)})
    a = mx.random.normal((n, n)).astype(mx.bfloat16)
    b = mx.random.normal((n, n)).astype(mx.bfloat16)
    mx.eval(lin2, a, b)
    tf, dt = bench(lambda: mx.eval(a @ b), 2.0 * n ** 3)
    print("[shape] GEMM  %d³ bf16          : %6.1f TFLOPS  (%.3f 秒/次)"
          % (n, tf, dt), flush=True)
    print("[mem] 活跃 %.1fG" % gib(mx.get_active_memory()), flush=True)


if __name__ == "__main__":
    main()
