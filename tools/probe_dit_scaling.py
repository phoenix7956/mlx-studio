"""probe_dit_scaling.py —— 序列 长度 → (耗时, 内存) 的 曲线.

要 回答 的 是 用户 的 核心 问题:
    "20 分钟 的 长片 (240 条 5 秒), 对 内存 的 压力 怎么 解决"

做法: 只 装 DiT, 用 随机 的 打包 序列 (行数 = latent 帧 × 1008 + 文本 + 音频)
    跑 前向, 记 每 个 行数 的 耗时 / 峰值 内存.

关键 看 两 点:
    · 耗时 是不是 超线性 (O(rows²) = attention 在 显式 物化 分数 矩阵)
    · 峰值 内存 是不是 也 超线性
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
    ap.add_argument("--rows", type=int, nargs="*",
                    default=[6000, 12000, 24900, 35000, 50000, 65600])
    ap.add_argument("--mem-limit", type=float, default=96)
    ap.add_argument("--cache-limit", type=float, default=64)
    args = ap.parse_args()

    import mlx.core as mx
    import mlx_mem
    mlx_mem.apply_limits(mem_gib=args.mem_limit or None,
                         cache_gib=args.cache_limit or None)

    import engine as ENG

    eng = ENG.Engine()
    eng.load()
    dit = eng.pipe.dit
    cfg = dit.config
    hidden = cfg.hidden_size
    vdim = cfg.video_patch_dim
    adim = cfg.audio_latents_dim
    tdim = cfg.text_dim
    print("[probe] hidden=%d heads=%d head_dim=%d ffn=%d layers=%d"
          % (hidden, cfg.num_attention_heads, cfg.attention_head_dim,
             cfg.ffn_hidden_size, cfg.num_layers), flush=True)
    print("%8s %10s %10s %10s %10s" % ("rows", "秒/步", "峰值G", "活跃G", "缓存G"), flush=True)

    for rows in args.rows:
        n_video = max(1008, ((rows - 1200) // 1008) * 1008)
        n_text = 1000
        n_audio = max(1, rows - n_video - n_text)
        seq = n_video + n_text + n_audio
        B = 1

        video = mx.zeros((B, n_video, vdim), dtype=mx.bfloat16)
        audio = mx.zeros((B, n_audio, adim), dtype=mx.bfloat16)
        text = mx.zeros((B, n_text, tdim), dtype=mx.bfloat16)
        timestep = mx.array([1.0], dtype=mx.float32)
        tidx = mx.zeros((seq,), dtype=mx.int32)
        tags = mx.array([0] * n_video + [1] * n_text + [2] * n_audio, dtype=mx.int32)
        pos = mx.zeros((seq, 3), dtype=mx.int32)
        vidx = mx.array(list(range(n_video)), dtype=mx.int32)
        aidx = mx.array(list(range(n_video, n_video + n_audio)), dtype=mx.int32)
        tix = mx.array(list(range(n_video, n_video + n_text)), dtype=mx.int32)

        mx.eval(video, audio, text)
        mx.reset_peak_memory()
        t0 = time.perf_counter()
        vo, ao = dit(video, audio, text, timestep, tidx, tags, pos,
                     vidx, aidx, tix)
        mx.eval(vo, ao)
        dt = time.perf_counter() - t0
        print("%8d %10.1f %10.1f %10.1f %10.1f"
              % (seq, dt, gib(mx.get_peak_memory()), gib(mx.get_active_memory()),
                 gib(mx.get_cache_memory())), flush=True)
        del vo, ao, video, audio, text


if __name__ == "__main__":
    main()
