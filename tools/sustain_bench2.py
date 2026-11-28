"""sustain_bench2.py —— 干净 的 持续 压测 (不 乱 分配 大 内存).

区分 两 种 坏:
    · 机器 本身 降频/降带宽  → 持续 压 几 秒 后 掉 下来
    · MLX 缓存 thrash      → 只 在 分配 大 内存 时 掉
这里 只 做 小 分配 的 持续 matmul, 看 60 秒 内 掉 不掉.
"""
import time

import mlx.core as mx
import mlx.nn as nn


def gib(x):
    return x / 1073741824.0


def main():
    n = 4096
    lin = nn.Linear(n, n, bias=False)
    lin.update({"weight": mx.random.normal((n, n)).astype(mx.bfloat16)})
    out = nn.quantize(lin, group_size=64, bits=4)
    q = out[0] if isinstance(out, tuple) else lin
    x = mx.random.normal((2048, n)).astype(mx.bfloat16)
    mx.eval(q, x)
    flops = 2.0 * 2048 * n * n

    # 小 的 读写 带宽 探针 (64 MiB)
    buf = mx.zeros((2 ** 25,), dtype=mx.bfloat16)
    mx.eval(buf)

    print("%6s %10s %10s %10s" % ("t(s)", "4bitTFLOPS", "copyGB/s", "MLX缓存G"), flush=True)
    t0 = time.perf_counter()
    while True:
        tstart = time.perf_counter()
        ops = 0
        while time.perf_counter() - tstart < 1.0:
            y = q(x)
            mx.eval(y)
            del y
            ops += 1
        tf = ops * flops / (time.perf_counter() - tstart) / 1e12

        tstart = time.perf_counter()
        reps = 0
        while time.perf_counter() - tstart < 0.3:
            b = buf + 1
            mx.eval(b)
            del b
            reps += 1
        cw = reps * 2 * buf.nbytes / (time.perf_counter() - tstart) / 1e9

        el = time.perf_counter() - t0
        print("%6.1f %10.1f %10.1f %10.1f"
              % (el, tf, cw, gib(mx.get_cache_memory())), flush=True)
        if el > 90:
            break


if __name__ == "__main__":
    main()
