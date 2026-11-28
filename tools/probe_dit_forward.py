#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""probe_dit_forward.py —— **绕开 文字塔**, 用 随机 embedding 直接 跑 DiT 前向.

要 回答 的 问题 (249, 2026-11-28):
    出片 卡 在 mx.eval() 不 返回 (GPU 0% / CPU 0% / 驱动 ioctl 不 回).
    到底 是 **DiT + MLX** 这 条 路 本身 有 问题, 还是 **文字塔 的 输出** 有 问题?

做法: 把 文字塔 的 encode() 换 成 返回 随机 embedding —— 于是 DiT 收到 的 是
    随机 条件, 但 形状 / 行数 / 分块 都 和 真 出片 一 样.
    · DiT 前向 挂 → 问题 在 DiT / MLX / 显存
    · DiT 前向 跑 通 → 问题 在 文字塔 的 输出 (量化 / 布局 / scatter)
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sec", type=float, default=3.0)
    ap.add_argument("--width", type=int, default=1344)
    ap.add_argument("--height", type=int, default=768)
    ap.add_argument("--steps", type=int, default=1)
    ap.add_argument("--mem-limit", type=float, default=76)
    ap.add_argument("--cache-limit", type=float, default=8)
    args = ap.parse_args()

    import mlx.core as mx
    import mlx_mem
    mlx_mem.apply_limits(mem_gib=args.mem_limit or None,
                         cache_gib=args.cache_limit or None)

    import engine as ENG
    from minimax_h3_mlx.config import TAG_TEXT

    eng = ENG.Engine()
    eng.load()

    # ---- 把 文字塔 换成 "随机 embedding" 版本 --------------------------------
    te = eng.pipe.text_encoder
    hidden_size = te.text_config.hidden_size
    state = {"n": 0}

    def fake_encode(prompt, images=None, **kw):
        # 形状 要 跟 真 的 一样: (1, seq, hidden), seq = 文本 token 数 + 图 token 数
        n_text, n_img = 1024, 1008
        hidden = mx.random.normal((1, n_text + n_img, hidden_size))
        hidden = hidden.astype(mx.bfloat16)
        tags = [TAG_TEXT] * (n_text + n_img)
        state["n"] += 1
        print("[probe] 假 encode: seq=%d hidden=%s" % (hidden.shape[1], hidden.shape[2]),
              flush=True)
        return hidden, tags

    te.encode = fake_encode
    eng.pipe.text_encoder = te
    # ⚠ **别 在 这里 持有 te** —— 否则 文字塔 永远 不 会 被 放掉,
    #   DiT 循环 期间 就 还 背着 27G (历史 上 跑通 的 那 次 是 **只 留 DiT 23.6G**).
    del te

    t0 = time.time()
    print("[probe] 开始 生成 (秒=%.1f) ..." % args.sec, flush=True)
    res = eng.generate("a cinematic shot of a rainy street at night",
                       seconds=args.sec, steps=args.steps, seed=7,
                       width=args.width, height=args.height)
    print("[probe] 跑 通 了! 用时 %.1f 秒 | 秒/步 %.1f | 行数 %d | 帧 %d"
          % (time.time() - t0, getattr(res, "seconds_per_step", 0.0),
             getattr(res, "sequence_length", 0), getattr(res, "num_frames", 0)),
          flush=True)


if __name__ == "__main__":
    main()
