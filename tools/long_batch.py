#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""long_batch.py —— 长批次 出片 的 内存 压力 实测 (走 server 的 同一条 代码路径).

要回答 的 问题 (用户 问 的 原话):
    "单片 从 226 秒 涨 到 1050 秒 ... m5u 的 上限 也就是 5s, 出片 也是 5s 批量 出,
     所以 关键 不是 一共 多长, 是 这么 长 对 内存 的 压力 怎么 解决"

也就是: **连续 出 N 条 5 秒 片, 每 条 的 耗时 / 内存 会不会 越 跑 越 差**.
真 长片 (20 分钟 = 240 条) 跑 不完, 所以 这里 用 N 条 代表性 批次 证明:
    · 每 条 的 打包 行数 / 激活 是 **常数** (5 秒 就是 5 秒)
    · 每 条 结束 后 trim → 内存 回 到 同 一 条 水平 (不 累积)
    · 压缩器 不 随 条数 增长 (macOS 没有 被 逼 到 压缩)
    → 于是 第 240 条 的 耗时 == 第 1 条 的 耗时.

用法 (出片 机):
    source ~/.ours/mlx_server/env.sh
    python tools/long_batch.py --clips 8 --sec 5 --steps 6 --width 1344 --height 768 \
        --first "~/Documents/MLX Studio 输出/图片/xxx.png" --out /tmp/long.json
"""
import argparse
import faulthandler
import gc
import json
import os
import signal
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


def snap(mx):
    v = vm_stat()
    try:
        active = mx.get_active_memory()
        cache = mx.get_cache_memory()
        peak = mx.get_peak_memory()
    except Exception:
        active = cache = peak = 0
    return {
        "active": _gib(active),
        "cache": _gib(cache),
        "peak": _gib(peak),
        "compressor": _gib(v.get("Pages occupied by compressor", 0)),
        "free": _gib(v.get("Pages free", 0)),
        "inactive": _gib(v.get("Pages inactive", 0)),
        # 文件页缓存 —— MLX 装 权重 时 会 把 几十 G 的 权重 文件 留 在 这 里
        # (显存 里 已经 有 一 份), 双 份 就 把 机器 顶 过 77.8G 的 线 → macOS 压缩 显存.
        # F_NOCACHE 之后 这 个 数 应该 不 涨.
        "filebacked": _gib(v.get("File-backed pages", 0)),
    }


def rss_gib():
    try:
        o = subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())], text=True).strip()
        return int(o) * 1024 / 1073741824.0
    except Exception:
        return 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", type=int, default=8)
    ap.add_argument("--sec", type=float, default=5.0)
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--width", type=int, default=1344)
    ap.add_argument("--height", type=int, default=768)
    ap.add_argument("--first", default="")
    ap.add_argument("--last", default="")
    ap.add_argument("--prompt", default="a cinematic shot of a rainy neon street at dusk")
    ap.add_argument("--out", default="")
    ap.add_argument("--no-trim", action="store_true")
    ap.add_argument("--no-limit", action="store_true",
                    help="不 设 MLX 内存 上限 (用 物理内存 当 上限)")
    ap.add_argument("--mem-limit", type=float, default=0, help="GB, 0=按 物理-12G 自动")
    ap.add_argument("--cache-limit", type=float, default=0,
                    help="GB, 0=用 默认 (2G)")
    ap.add_argument("--wired", type=float, default=0,
                    help="GB, 把 权重 钉 住 (wired), 不 让 macOS 压缩. 0=不 钉")
    ap.add_argument("--out-dir", default="", help="每 条 片 子 的 mp4 落 这里")
    args = ap.parse_args()

    # 卡 死 时 用 kill -USR1 <pid> 直接 打 Python 栈 (哪 一 行 卡 的)
    faulthandler.enable()
    try:
        faulthandler.register(signal.SIGUSR1, all_threads=True)
    except Exception:
        pass

    import mlx.core as mx
    import mlx_mem

    if args.wired:
        os.environ["MLX_WIRED_LIMIT_GIB"] = str(args.wired)
    mem_gib = args.mem_limit
    cache_gib = args.cache_limit
    if args.no_limit:
        mem_gib = mlx_mem.physical_gib()
        cache_gib = 0.0
    kw = {}
    if mem_gib:
        kw["mem_gib"] = mem_gib
    if cache_gib:
        kw["cache_gib"] = cache_gib
    mlx_mem.apply_limits(**kw)
    print("[long] 物理 %.0fG | GPU 建议工作集 %.0fG | MLX 上限 %.0fG"
          % (mlx_mem.physical_gib(), mlx_mem.gpu_working_set_gib(),
             mlx_mem.mlx_mem()["limit"]), flush=True)

    # 心跳: 每 5 秒 报 一次 内存 —— 卡 死 的 时候 能 看出 内存 停 在 哪
    import threading
    stop_hb = threading.Event()

    def _hb():
        import mlx.core as mx
        while not stop_hb.is_set():
            try:
                s = snap(mx)
                print("[hb] 活跃 %.1fG | 缓存 %.1fG | 峰值 %.1fG | 压缩器 %.1fG | 可用 %.1fG | 文件缓存 %.1fG"
                      % (s["active"], s["cache"], s["peak"], s["compressor"],
                         s["free"] + s["inactive"], s["filebacked"]), flush=True)
            except Exception:
                pass
            stop_hb.wait(5.0)

    hb = threading.Thread(target=_hb, daemon=True)
    hb.start()

    import engine as ENG
    from PIL import Image

    out_dir = os.path.expanduser(args.out_dir) if args.out_dir else ""
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    rows = []
    # —— 跨进程 GPU 锁: 一次 只 跑 一个 —— (server + 探针 撞车 就 是 "两个 python3.11")
    with mlx_mem.gpu_lock("long_batch", timeout=600):
        eng = ENG.Engine()
        first = last = None
        if args.first:
            first = Image.open(os.path.expanduser(args.first)).convert("RGB")
        if args.last:
            last = Image.open(os.path.expanduser(args.last)).convert("RGB")

        for i in range(args.clips):
            if not args.no_trim:
                mlx_mem.trim("第 %d 条 前" % (i + 1))
            pre = snap(mx)
            imgs = [x for x in (first, last) if x is not None]
            anchors = tuple(a for a, x in zip(("first", "last"), (first, last)) if x is not None)
            t0 = time.time()
            kw = {}
            if imgs:
                kw["images"] = imgs
                kw["keyframe_anchors"] = anchors
            res = eng.generate(args.prompt, seconds=args.sec, steps=args.steps, seed=1000 + i,
                               width=args.width, height=args.height, **kw)
            dt = time.time() - t0
            post = snap(mx)
            r = {
                "idx": i + 1,
                "sec": round(dt, 1),
                "sec_per_step": round(float(getattr(res, "seconds_per_step", 0.0)), 2),
                "rows": int(getattr(res, "sequence_length", 0)),
                "frames": int(getattr(res, "num_frames", 0)),
                "pre_active": round(pre["active"], 2),
                "post_active": round(post["active"], 2),
                "cache": round(post["cache"], 2),
                "peak": round(post["peak"], 2),
                "compressor": round(post["compressor"], 2),
                "free": round(post["free"], 2),
                "rss": round(rss_gib(), 2),
                "filebacked": round(post["filebacked"], 2),
            }
            if out_dir:
                try:
                    from minimax_h3_mlx.media import save_mp4
                    p = save_mp4(os.path.join(out_dir, "clip_%03d.mp4" % (i + 1)),
                                 res.video, res.fps, res.audio, res.sample_rate)
                    r["file"] = str(p)
                except Exception as e:
                    r["file"] = "失败: %s" % e
            rows.append(r)
            print("[long] 第 %d/%d 条: %.1f 秒 (%.1f 秒/步) | %s 帧 %s 行 | "
                  "活跃 %.1f→%.1fG | 缓存 %.1fG | 峰值 %.1fG | 压缩器 %.1fG | 可用 %.1fG | RSS %.1fG"
                  % (i + 1, args.clips, r["sec"], r["sec_per_step"], r["frames"], r["rows"],
                     r["pre_active"], r["post_active"], r["cache"], r["peak"],
                     r["compressor"], r["free"], r["rss"]), flush=True)
            del res
            gc.collect()

    # —— 汇总 表: 每 条 的 耗时 / 峰值 / 压缩器 —— 答案 就 在 这 张 表 里 ——
    if rows:
        t = [r["sec"] for r in rows]
        print("\n===== 长批次 汇总 (%d 条 × %.1f 秒) =====" % (len(rows), args.sec), flush=True)
        print("条次    耗时    秒/步     行数   峰值G   压缩器G    RSS G", flush=True)
        for r in rows:
            print("%4d  %6.1f  %7.1f  %7d  %6.1f  %8.1f  %7.1f"
                  % (r["idx"], r["sec"], r["sec_per_step"], r["rows"], r["peak"],
                     r["compressor"], r["rss"]), flush=True)
        print("第一条 %.1f 秒 / 最后 一条 %.1f 秒 (比值 %.2f) | 压缩器 从 %.1fG 到 %.1fG"
              % (t[0], t[-1], t[-1] / max(t[0], 1e-9),
                 rows[0]["compressor"], rows[-1]["compressor"]), flush=True)

    if args.out:
        with open(os.path.expanduser(args.out), "w") as fh:
            json.dump(rows, fh, ensure_ascii=False, indent=1)
        print("[long] 写 到 %s" % args.out, flush=True)
    print("[long] 完 事", flush=True)
    stop_hb.set()


if __name__ == "__main__":
    main()
