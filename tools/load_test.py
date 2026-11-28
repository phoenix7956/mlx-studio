#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""load_test.py —— 只 测 "装 模型" 这 一 步, 找 死等 的 根因.

现象 (249, 2026-11-28): 服务 第一次 出片 时 卡 死 在
    mlx::core::eval -> condition_variable::wait
而 所有 Metal 流 线程 都 在 空转 —— GPU 没有 活 干, 就 是 在 等 一个 永远 不来 的 回调.

本 脚本 把 "装 DiT / 装 文字塔 / 装 VAE" 拆 开, 一步 一 步 测, 每 步 报 内存:
    --mem-limit 0    = 不 设 MLX 内存 上限 (默认)
    --cache-limit 0  = 不 设 缓存 上限
可以 组合 出 不同 情形, 定位 到底 是 哪 个 旋钮 招 的 死等.
"""
import argparse
import faulthandler
import gc
import os
import signal
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

KEYS = ("mlx::core::eval", "semwait", "Thread_", "condition_variable")


def _gib(b):
    return b / 1073741824.0


def mark(mx, tag):
    try:
        a = _gib(mx.get_active_memory())
        c = _gib(mx.get_cache_memory())
        p = _gib(mx.get_peak_memory())
    except Exception:
        a = c = p = 0.0
    print("[load] %-30s 活跃 %.1fG | 缓存 %.1fG | 峰值 %.1fG" % (tag, a, c, p), flush=True)


def watchdog(sec):
    def _boom(signum, frame):
        print("[load] 卡 了 %d 秒, 打印 现场" % sec, flush=True)
        out = subprocess.run(["sample", str(os.getpid()), "1", "-mayDie"],
                             capture_output=True, text=True).stdout
        for ln in out.splitlines():
            if any(k in ln for k in KEYS):
                print(ln, flush=True)
        os._exit(3)
    signal.signal(signal.SIGALRM, _boom)
    signal.alarm(sec)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mem-limit", type=float, default=0, help="GB, 0=不设")
    ap.add_argument("--cache-limit", type=float, default=0, help="GB, 0=不设")
    ap.add_argument("--te-bits", default="8", help="文字塔 量化 位数 (0=用 原始 bf16)")
    ap.add_argument("--watchdog", type=int, default=900)
    ap.add_argument("--load-vae", action="store_true")
    ap.add_argument("--eval-prompt", action="store_true", help="装 完 跑 一次 文字 编码")
    ap.add_argument("--clear-cache-first", action="store_true",
                    help="装 模型 **之前** 先 clear_cache (server 的 trim() 就 是 这么 干 的)")
    args = ap.parse_args()

    faulthandler.enable()
    import mlx.core as mx

    if args.mem_limit > 0:
        mx.set_memory_limit(int(args.mem_limit * 1073741824))
    if args.cache_limit > 0:
        mx.set_cache_limit(int(args.cache_limit * 1073741824))
    print("[load] 内存上限 %.1fG | 缓存上限 %.1fG"
          % (_gib(mx.get_memory_limit()), _gib(mx.get_cache_memory())), flush=True)
    watchdog(args.watchdog)

    import engine as ENG
    from pathlib import Path
    from minimax_h3_mlx.text_encoder import MiniMaxH3TextEncoder
    root = Path(ENG.MLX_ROOT)

    t = time.time()
    if args.clear_cache_first:
        gc.collect()
        mx.clear_cache()
        print("[load] clear_cache 过了", flush=True)
    from minimax_h3_mlx.load import load_dit
    dit = load_dit(Path(ENG.QUANT_DIR), verbose=False)
    mx.eval(dit.parameters())
    mark(mx, "DiT 装好 (%.0f 秒)" % (time.time() - t))

    t = time.time()
    if args.te_bits and args.te_bits != "0":
        q = Path(os.path.expanduser("~/.ours/quant/h3-te-%sbit" % args.te_bits))
        te = MiniMaxH3TextEncoder(q, load_vision=True, source_dir=root / "text_encoder")
    else:
        te = MiniMaxH3TextEncoder(root / "text_encoder", load_vision=True)
    mark(mx, "文字塔 装好 (%.0f 秒)" % (time.time() - t))

    if args.load_vae:
        t = time.time()
        from minimax_h3_mlx.load import load_audio_vae, load_video_vae
        load_video_vae(root / "video_vae")
        load_audio_vae(root / "audio_vae")
        mark(mx, "VAE 装好 (%.0f 秒)" % (time.time() - t))

    if args.eval_prompt:
        t = time.time()
        out = te.encode("a cinematic shot of a rainy neon street at dusk", [])
        emb = out[0] if isinstance(out, tuple) else out
        mx.eval(emb)
        mark(mx, "文字 编码 跑通 (%.0f 秒)" % (time.time() - t))

    gc.collect()
    mark(mx, "gc 之后")
    print("[load] 完 事", flush=True)


if __name__ == "__main__":
    main()
