"""probe_dit_only.py —— 只 装 DiT, 跑 一 次 前向.

对照 实验:
    A. 装 全套 (DiT + 文字塔 + VAE) 再 跑   → 每 块 ~4.6 秒 (慢)
    B. 只 装 DiT 再 跑                     → 每 块 多少?

如果 B 快 → 拖慢 的是 "加载 文字塔/VAE 时 撑起来 的 文件页缓存 + 显存 合计 超 96G",
    macOS 只好 压缩 显存 → GPU 每 读 一 次 权重 都 要 CPU 解压 → 慢 5-10 倍.
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def gib(x):
    return x / 1073741824.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=24452)
    ap.add_argument("--mem-limit", type=float, default=96)
    ap.add_argument("--cache-limit", type=float, default=64)
    ap.add_argument("--quant-dir", default=os.path.expanduser("~/.ours/quant/h3-mlx-4bit"))
    ap.add_argument("--no-limits", action="store_true")
    ap.add_argument("--repeat", type=int, default=1,
                    help="run the forward N times in one process; a fast second "
                         "run means the first one paid a one-off cost (disk read "
                         "or kernel compile), an equally slow one means the "
                         "slowdown is steady state")
    args = ap.parse_args()

    import mlx.core as mx
    import mlx_mem
    if not args.no_limits:
        mlx_mem.apply_limits(mem_gib=args.mem_limit or None,
                             cache_gib=args.cache_limit or None)
    else:
        print("[probe] 不 设 上限 (MLX 默认)", flush=True)

    from minimax_h3_mlx.load import load_dit
    t0 = time.perf_counter()
    dit = load_dit(args.quant_dir, verbose=True)
    print("[probe] DiT 装 好: %.1f 秒 | 活跃 %.1fG"
          % (time.perf_counter() - t0, gib(mx.get_active_memory())), flush=True)

    cfg = dit.config
    # Time every block: a first block that is much slower than the rest means
    # the layer's weights had to be faulted in from disk; uniformly slow blocks
    # mean the slowdown is steady state.
    block_times = []
    try:
        from minimax_h3_mlx.dit import TransformerBlock
        orig_block = TransformerBlock.__call__

        def timed_block(self, *a, **kw):
            t0 = time.perf_counter()
            r = orig_block(self, *a, **kw)
            mx.eval(r)
            block_times.append(time.perf_counter() - t0)
            return r

        TransformerBlock.__call__ = timed_block
    except Exception as exc:  # noqa: BLE001
        print("[probe] 逐层 计时 装不上: %s" % exc, flush=True)

    rows = args.rows
    n_video = ((rows - 1200) // 1008) * 1008
    n_text = 1000
    n_audio = max(1, rows - n_video - n_text)
    seq = n_video + n_text + n_audio
    B = 1
    video = mx.zeros((B, n_video, cfg.video_patch_dim), dtype=mx.bfloat16)
    audio = mx.zeros((B, n_audio, cfg.audio_latents_dim), dtype=mx.bfloat16)
    text = mx.zeros((B, n_text, cfg.text_dim), dtype=mx.bfloat16)
    timestep = mx.array([1.0], dtype=mx.float32)
    tidx = mx.zeros((seq,), dtype=mx.int32)
    tags = mx.array([0] * n_video + [1] * n_text + [2] * n_audio, dtype=mx.int32)
    pos = mx.zeros((seq, 3), dtype=mx.int32)
    vidx = mx.array(list(range(n_video)), dtype=mx.int32)
    aidx = mx.array(list(range(n_video, n_video + n_audio)), dtype=mx.int32)
    tix = mx.array(list(range(n_video, n_video + n_text)), dtype=mx.int32)
    mx.eval(video, audio, text)
    for run in range(args.repeat):
        mx.reset_peak_memory()
        t0 = time.perf_counter()
        vo, ao = dit(video, audio, text, timestep, tidx, tags, pos, vidx, aidx, tix)
        mx.eval(vo, ao)
        dt = time.perf_counter() - t0
        print("[probe] run %d/%d rows=%d  前向 %.1f 秒 (%.2f 秒/块) | 峰值 %.1fG | 活跃 %.1fG | 缓存 %.1fG"
              % (run + 1, args.repeat, seq, dt, dt / cfg.num_layers,
                 gib(mx.get_peak_memory()), gib(mx.get_active_memory()),
                 gib(mx.get_cache_memory())), flush=True)
        del vo, ao
        if block_times:
            n = len(block_times)
            print("       逐层: 前3 %s | 后3 %s | 中位 %.2fs | 最快 %.2fs 最慢 %.2fs"
                  % (" ".join("%.2f" % t for t in block_times[:3]),
                     " ".join("%.2f" % t for t in block_times[-3:]),
                     sorted(block_times)[n // 2], min(block_times), max(block_times)),
                  flush=True)
            block_times.clear()


if __name__ == "__main__":
    main()
