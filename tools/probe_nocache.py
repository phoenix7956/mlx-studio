#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""probe_nocache.py —— 验证 F_NOCACHE 是否 真的 挡住 了 "权重 留 一 份 在 文件页缓存".

要回答 的 问题:
    MLX 装 权重 是 把 数据 **拷贝** 进 Metal buffer 的. 拷贝 完, 权重 文件 还 赖 在
    文件页缓存 里 —— 于是 内存 里 有 **两份** 权重 (显存 一 份 + 文件缓存 一 份).
    249 是 96G, GPU 建议 工作集 只 77.8G, 两 份 一 起 就 越 线, macOS 开始 压缩 显存
    → 每 步 从 28 秒 变 120 秒, 压 狠 了 直接 死等.

这个 探针: 装 完 权重 就 看 两 个 数:
    File-backed pages  —— 权重 文件 还 留 在 文件页缓存 里 多少
    Compressor        —— macOS 压缩器 吃 了 多少 (应该 保持 0)
带 --nocache 0 可以 跑 旧 行为 做 对照.
"""
import argparse
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _gib(b):
    return b / 1073741824.0


def vm_stat():
    out = {}
    try:
        o = subprocess.check_output(["vm_stat"], text=True)
        for ln in o.splitlines():
            if ":" in ln:
                k, v = ln.split(":", 1)
                try:
                    out[k.strip()] = int(v.strip().rstrip(".")) * 16384
                except Exception:
                    pass
    except Exception:
        pass
    return out


def show(tag, mx=None):
    v = vm_stat()
    fb = _gib(v.get("File-backed pages", 0))
    comp = _gib(v.get("Pages occupied by compressor", 0))
    act = cache = 0.0
    if mx is not None:
        try:
            act = _gib(mx.get_active_memory())
            cache = _gib(mx.get_cache_memory())
        except Exception:
            pass
    print("[probe] %-18s 文件缓存 %6.1fG | 压缩器 %6.1fG | MLX 活跃 %6.1fG | MLX 缓存 %5.1fG"
          % (tag, fb, comp, act, cache), flush=True)
    print("         └ 空闲 %6.1fG | 活跃 %6.1fG | 非活跃 %6.1fG | 联动 %6.1fG | 可回收 %6.1fG"
          % (_gib(v.get("Pages free", 0)), _gib(v.get("Pages active", 0)),
             _gib(v.get("Pages inactive", 0)), _gib(v.get("Pages wired down", 0)),
             _gib(v.get("Pages inactive", 0)) + _gib(v.get("Pages purgeable", 0))), flush=True)
    return {"filebacked": fb, "compressor": comp, "active": act, "cache": cache}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nocache", type=int, default=1, help="1=F_NOCACHE 读权重, 0=普通读")
    ap.add_argument("--what", default="dit", choices=["dit", "te", "vae", "all"])
    ap.add_argument("--wired", type=float, default=0,
                    help="GiB —— 把 权重 钉 住 (wired): macOS 就 不 能 压缩 它们, "
                         "只 能 去 丢 文件页缓存")
    args = ap.parse_args()

    os.environ["H3M_NOCACHE"] = str(args.nocache)
    if args.wired:
        os.environ["MLX_WIRED_LIMIT_GIB"] = str(args.wired)

    import mlx.core as mx
    import mlx_mem
    mlx_mem.apply_limits()
    if args.wired:
        try:
            mx.set_wired_limit(int(args.wired * 1073741824))
            print("[probe] wired limit = %.0fG" % args.wired, flush=True)
        except Exception as e:
            print("[probe] set_wired_limit 失败: %r" % (e,), flush=True)
    show("起点", mx)

    # 跟 engine.py 用 同一 套 路径 (引擎 里 的 常量)
    from pathlib import Path
    import engine as ENG
    from minimax_h3_mlx.load import load_dit, load_video_vae

    if args.what in ("dit", "all"):
        t0 = time.time()
        dit = load_dit(Path(ENG.QUANT_DIR), verbose=False)
        mx.eval(dit.parameters())
        print("[probe] DiT 装 好: %.1f 秒" % (time.time() - t0), flush=True)
        show("装完 DiT", mx)

    if args.what in ("te", "all"):
        t0 = time.time()
        te = ENG._new_text_encoder(load_vision=True)
        print("[probe] 文字塔 装 好: %.1f 秒" % (time.time() - t0), flush=True)
        show("装完 文字塔", mx)

    if args.what in ("vae", "all"):
        t0 = time.time()
        vae = load_video_vae(Path(ENG.MLX_ROOT) / "video_vae")
        print("[probe] VAE 装 好: %.1f 秒" % (time.time() - t0), flush=True)
        show("装完 VAE", mx)

    print("[probe] 结束 (F_NOCACHE=%s)" % args.nocache, flush=True)


if __name__ == "__main__":
    main()
