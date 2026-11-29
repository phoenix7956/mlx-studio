#!/usr/bin/env python3
"""驱动 健康 探针 —— 问 驱动 "你 还 能 不能 干活".

为什么 要 **另开 一个 进程**:
    服务 自己 的 MLX context 可能 已经 半 死 (卡 在 eval 里 等 信号), 但 底层
    的 AGX 驱动 是 全机 共享 的. 用 一个 **干净 进程** 去 试 "大 分配 + 大
    matmul", 才 知道 驱动 本身 还 能不能 干活 —— 这 跟 服务 里 那个 context
    的 状态 是 两 件事.

⚠ 2026-11-29 的 重要 修正 (249):
    之前 认定 "服务 被 kill 完 → IOGPU 驱动 挂死 → 必须 静置 十几 分钟",
    那 是 **误判**. 实测: kill 完 **立刻** 跑 这个 探针 ——
    4 / 8 / 12 / 16 / 20G 分配 全 过, matmul 21~28 TFLOPS, 一次 都 没 卡.
    真正 的 命门 是 **单个 窗口 的 行数 爆表** (见 server.py 的 _video_window_plan),
    不是 "杀完 要 等".
    所以 现在 用 这个 探针 代替 盲等: 驱动 好 了 就 立刻 开工.
"""
import os
import sys
import time

import mlx.core as mx


def main():
    mx.set_default_device(mx.gpu)
    t0 = time.time()
    # —— 大 分配 (8G) —— 逼近 出片 时 激活 的 形状
    cols = 1 << 16
    rows = (8 * 1024 ** 3 // 2) // cols
    buf = mx.zeros((rows, cols), dtype=mx.float16)
    mx.eval(buf)
    # —— 大 matmul —— 看 算力 有 没有 掉
    k = 4096
    a = mx.random.normal((k, k), dtype=mx.float16)
    c = a @ a
    mx.eval(c)
    t = time.time()
    for _ in range(5):
        c = a @ a
        mx.eval(c)
    dt = (time.time() - t) / 5
    tf = 2 * k ** 3 / dt / 1e12
    del buf, a, c
    try:
        mx.clear_cache()
    except Exception:
        pass
    print("probe: 8G 分配 OK, matmul %.1f TFLOPS (%.1f 秒)"
          % (tf, time.time() - t0), flush=True)
    if tf < 2.0:
        print("PROBE_SLOW", flush=True)
        return 2
    print("PROBE_OK", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
