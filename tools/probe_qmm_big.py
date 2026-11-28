"""probe_qmm_big.py —— 4bit 量化 matmul 在 **大 M** (行数) 下 会 不 会 卡 死.

背景 (249, 2026-11-28):
    出片 死 等 在 IOGPU 里 (GPU 0%, mx.eval() 永远 等 不 到):
        QuantizedMatmul::eval_gpu -> qmm_splitk -> qmm_nax
          -> CommandEncoder::get_command_encoder -> beginComputePass
          -> newCommand -> IOGPUMetalCommandBufferStorageBeginSegment  <- 卡 在 这
    而 DiT 只 装 自己 的 时候, 24,452 行 跑 得 好好 的 (78 秒/前向),
    37,720 行 (5 秒 片) 就 卡 死 —— 所以 触发 条件 是 **行数**, 不 是 内存 占用.

这个 探针 直接 复现 那 一 个 算子, 把 阈值 找 出来.
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ms", default="24452,28000,32000,37720", help="要 试 的 行数 (逗号 分隔)")
    ap.add_argument("--k", type=int, default=5120, help="hidden")
    ap.add_argument("--n", type=int, default=21504, help="3 * inner_dim")
    ap.add_argument("--bits", type=int, default=4)
    ap.add_argument("--group", type=int, default=64)
    args = ap.parse_args()

    import mlx.core as mx
    import mlx_mem
    mlx_mem.apply_limits(mem_gib=68, cache_gib=8)

    K, N, G = args.k, args.n, args.group
    # 4bit 量化 权重 (packed uint32) —— 两种 布局 都 试, 看 MLX 收 哪 一种
    layouts = [
        ("transpose=False", (K, N * args.bits // 32), (K // G, N), False),
        ("transpose=True", (N, K * args.bits // 32), (N, K // G), True),
    ]
    packed = scales = biases = None
    trans = False
    for _tag, wshape, sshape, tr in layouts:
        try:
            p = mx.zeros(wshape, dtype=mx.uint32)
            s = mx.zeros(sshape, dtype=mx.bfloat16)
            b = mx.zeros(sshape, dtype=mx.bfloat16)
            mx.eval(p, s, b)
            mx.quantized_matmul(mx.zeros((1, 8, K), dtype=mx.bfloat16), p, s, b,
                                transpose=tr, group_size=G, bits=args.bits)
            packed, scales, biases, trans = p, s, b, tr
            print("[qmm] 布局: %s  w=%s scales=%s" % (_tag, wshape, sshape), flush=True)
            break
        except Exception as e:
            print("[qmm] 布局 %s 不 行: %s" % (_tag, str(e)[:120]), flush=True)
    if packed is None:
        print("[qmm] 没 一种 布局 能 用")
        return

    for m in [int(x) for x in args.ms.split(",")]:
        x = mx.zeros((1, m, K), dtype=mx.bfloat16)
        mx.eval(x)
        t0 = time.perf_counter()
        try:
            y = mx.quantized_matmul(x, packed, scales, biases, transpose=trans,
                                    group_size=G, bits=args.bits)
            mx.eval(y)
            dt = time.perf_counter() - t0
            print("[qmm] M=%-7d %.2f 秒  (正常)" % (m, dt), flush=True)
            del y
        except Exception as e:
            print("[qmm] M=%-7d 失败: %r" % (m, e), flush=True)
        mx.clear_cache()


if __name__ == "__main__":
    main()
