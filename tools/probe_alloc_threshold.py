"""probe_alloc_threshold.py —— 显存 占 多 少 之后, 吞吐 就 崩.

现象: 空闲 burst benchmark = 94 TFLOPS; 持续 跑 = 2.7 TFLOPS.
要 分清:
    · "算力 被 限频" (跟 占用 无关)
    · "工作集 超过 某 条 线 之后, macOS 开始 压缩 显存" (跟 占用 有关)

做法: 逐 级 增大 Metal 里 的 常驻 分配, 每 级 测 一次 4bit matmul 吞吐.
"""
import re
import subprocess
import time

import mlx.core as mx
import mlx.nn as nn


def gib(x):
    return x / 1073741824.0


def gpu_util():
    try:
        out = subprocess.check_output(
            ["ioreg", "-r", "-c", "AGXAccelerator", "-l"], text=True)
        for ln in out.splitlines():
            if "PerformanceStatistics" in ln:
                m = re.search(r'"Device Utilization %"=(\d+)', ln)
                a = re.search(r'"Alloc system memory"=(\d+)', ln)
                u = re.search(r'"In use system memory"=(\d+)', ln)
                return (m.group(1) if m else "?",
                        gib(int(a.group(1))) if a else 0,
                        gib(int(u.group(1))) if u else 0)
    except Exception:
        pass
    return ("?", 0, 0)


def main():
    n = 4096
    lin = nn.Linear(n, n, bias=False)
    lin.update({"weight": mx.random.normal((n, n)).astype(mx.bfloat16)})
    out = nn.quantize(lin, group_size=64, bits=4)
    q = out[0] if isinstance(out, tuple) else lin
    x = mx.random.normal((2048, n)).astype(mx.bfloat16)
    mx.eval(q, x)
    flops = 2.0 * 2048 * n * n

    print("%8s %10s %10s %12s %12s" % ("占用G", "TFLOPS", "秒/次", "驱动分配G", "驱动在用G"),
          flush=True)
    hold = []
    for g in [0, 4, 8, 12, 16, 20, 24, 32, 40, 48, 56, 64]:
        if g:
            # 一 次 只 加 2G (bf16 → 1G 元素), 分 两 次 加 满 4G
            for _ in range(2):
                a = mx.zeros((2 ** 30,), dtype=mx.bfloat16)
                mx.eval(a)
                hold.append(a)
        y = q(x)
        mx.eval(y)
        del y
        t0 = time.perf_counter()
        reps = 0
        while time.perf_counter() - t0 < 1.5:
            y = q(x)
            mx.eval(y)
            del y
            reps += 1
        dt = time.perf_counter() - t0
        u = gpu_util()
        print("%8d %10.1f %10.3f %12.1f %12.1f"
              % (g, reps * flops / dt / 1e12, dt / reps, u[1], u[2]), flush=True)


if __name__ == "__main__":
    main()
