"""sustain_bench.py —— 持续 压 一 分钟, 看 算力/带宽 会 不 会 掉 下去.

为什么: DiT 每 层 要 36 TFLOP, 整 个 前向 ~1.8 PFLOP. 短 促 的 benchmark
    (几十 毫秒) 会 让 GPU 处于 "boost" 状态, 报 出 漂亮 的 数字; 真 出片 是
    持续 几百 秒 —— 如果 那 期间 GPU 掉 到 低功耗/降频, 就 会 慢 5-10 倍.

输出: 每 秒 一 行 —— TFLOPS / GB/s / 温度 感觉.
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

    big = mx.zeros((2 ** 28,), dtype=mx.bfloat16)   # 512 MiB
    mx.eval(big)

    flops = 2.0 * 2048 * n * n
    print("%6s %10s %10s %10s" % ("t(s)", "4bitTFLOPS", "copyGB/s", "readGB/s"), flush=True)
    t0 = time.perf_counter()
    while True:
        # 1) 4bit matmul, 持续 1 秒
        tstart = time.perf_counter()
        ops = 0
        while time.perf_counter() - tstart < 1.0:
            y = q(x)
            mx.eval(y)
            del y
            ops += 1
        dt = time.perf_counter() - tstart
        tf = ops * flops / dt / 1e12

        # 2) 拷贝 带宽 (读 + 写)
        tstart = time.perf_counter()
        reps = 0
        while time.perf_counter() - tstart < 0.5:
            b = big + 1
            mx.eval(b)
            del b
            reps += 1
        dt = time.perf_counter() - tstart
        cw = reps * 2 * big.nbytes / dt / 1e9

        # 3) 只读 带宽 (reduce)
        tstart = time.perf_counter()
        reps = 0
        while time.perf_counter() - tstart < 0.5:
            s = mx.sum(big)
            mx.eval(s)
            reps += 1
        dt = time.perf_counter() - tstart
        ro = reps * big.nbytes / dt / 1e9

        el = time.perf_counter() - t0
        print("%6.1f %10.1f %10.1f %10.1f" % (el, tf, cw, ro), flush=True)
        if el > 60:
            break
    print("[done] MLX 活跃 %.1f GiB" % gib(mx.get_active_memory()), flush=True)


if __name__ == "__main__":
    main()
