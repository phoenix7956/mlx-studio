#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""probe_mem.py —— 出片 内存 探针 (M5U 长批次 的 内存 压力 治理 用).

回答 三 个 问题:
  1. 模型 各 部分 到底 占 多少 内存 (DiT / 文字塔 / VAE) —— 决定 还能 不能 塞 下 激活.
  2. 出片 过程 的 内存 曲线 —— 峰值 在 哪 一 步 (加载 / 编码 / DiT 步 / VAE 解码).
  3. 连续 出 片 会不会 越 跑 越 胖 (批次 累积) —— 第 N 条 比 第 1 条 慢 多少.

用法 (在 出片 机 上):
    source ~/.ours/mlx_server/env.sh
    python tools/probe_mem.py --clips 3 --sec 5 --steps 7 --width 1344 --height 768 \
        --first "~/Documents/MLX Studio 输出/图片/xxx.png"
输出: 每 秒 一 行 的 采样 (rss / mlx active / mlx cache / 压缩器) + 每 条 一 行 的 汇总.
"""
import argparse
import gc
import json
import os
import subprocess
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _gib(b):
    return b / 1073741824.0


def vm_stat():
    """压缩器 / 空闲 / 可回收 —— 系统 层 的 内存 压力."""
    out = {}
    try:
        o = subprocess.check_output(["vm_stat"], text=True)
        for ln in o.splitlines():
            if ":" not in ln:
                continue
            k, v = ln.split(":", 1)
            try:
                out[k.strip()] = int(v.strip().rstrip(".")) * 16384
            except Exception:
                pass
    except Exception:
        pass
    return out


def rss_gib():
    try:
        out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())], text=True).strip()
        return int(out) * 1024 / 1073741824.0
    except Exception:
        return 0.0


def mem_snapshot(mx):
    v = vm_stat()
    comp = v.get("Pages occupied by compressor", 0)
    free = v.get("Pages free", 0)
    inactive = v.get("Pages inactive", 0)
    try:
        active = mx.get_active_memory()
        cache = mx.get_cache_memory()
        peak = mx.get_peak_memory()
    except Exception:
        active = cache = peak = 0
    return {
        "rss": rss_gib(),
        "active": _gib(active),
        "cache": _gib(cache),
        "peak": _gib(peak),
        "compressor": _gib(comp),
        "free": _gib(free),
        "inactive": _gib(inactive),
    }


class Sampler(threading.Thread):
    """后台 每 秒 采 一次 内存 —— 出片 过程 的 曲线."""

    def __init__(self, mx, interval=1.0):
        super().__init__(daemon=True)
        self.mx = mx
        self.interval = interval
        self.stop_flag = False
        self.rows = []
        self.t0 = time.time()

    def run(self):
        while not self.stop_flag:
            self.rows.append(mem_snapshot(self.mx))
            time.sleep(self.interval)

    def stop(self):
        self.stop_flag = True
        time.sleep(0.2)


def _mark(mx, tag):
    s = mem_snapshot(mx)
    print("[probe] %-28s rss=%.1fG active=%.1fG cache=%.1fG peak=%.1fG 压缩器=%.1fG"
          % (tag, s["rss"], s["active"], s["cache"], s["peak"], s["compressor"]), flush=True)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", type=int, default=3)
    ap.add_argument("--sec", type=float, default=5.0)
    ap.add_argument("--steps", type=int, default=7)
    ap.add_argument("--width", type=int, default=1344)
    ap.add_argument("--height", type=int, default=768)
    ap.add_argument("--first", default="", help="首帧 图 路径")
    ap.add_argument("--last", default="", help="尾帧 图 路径")
    ap.add_argument("--prompt", default="a cinematic shot of a street at dusk")
    ap.add_argument("--no-vision", action="store_true", help="不 装 视觉塔 (纯 文本)")
    ap.add_argument("--trim", action="store_true", help="每 条 结束 后 trim (gc + clear_cache)")
    ap.add_argument("--mem-limit", type=float, default=0, help="GB, 0=不 设")
    ap.add_argument("--cache-limit", type=float, default=0, help="GB, 0=不 设")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    import mlx.core as mx

    if args.mem_limit > 0:
        mx.set_memory_limit(int(args.mem_limit * 1073741824))
    if args.cache_limit > 0:
        mx.set_cache_limit(int(args.cache_limit * 1073741824))

    phys = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip())
    print("[probe] 物理内存 %.0fG | MLX 内存上限 %.0fG"
          % (_gib(phys), _gib(mx.get_memory_limit())), flush=True)
    _mark(mx, "起点")

    import engine as ENG
    from pathlib import Path
    from PIL import Image
    from minimax_h3_mlx.pipeline import MiniMaxH3Pipeline
    from minimax_h3_mlx.load import load_dit, load_video_vae, load_audio_vae
    from minimax_h3_mlx.text_encoder import MiniMaxH3TextEncoder
    from minimax_h3_mlx.config import PipelineConfig

    root = Path(ENG.MLX_ROOT)
    t = time.time()
    dit = load_dit(Path(ENG.QUANT_DIR), verbose=False)
    _mark(mx, "DiT 装好 (%.0f 秒)" % (time.time() - t))
    t = time.time()
    te = MiniMaxH3TextEncoder(root / "text_encoder", load_vision=not args.no_vision)
    _mark(mx, "文字塔 装好 (%.0f 秒)" % (time.time() - t))
    t = time.time()
    vv = load_video_vae(root / "video_vae")
    av = load_audio_vae(root / "audio_vae")
    _mark(mx, "VAE 装好 (%.0f 秒)" % (time.time() - t))
    cfg = PipelineConfig.from_model_index(root / "model_index.json")
    pipe = MiniMaxH3Pipeline(dit, te, vv, av, cfg)
    _mark(mx, "全 部 就 位")

    first = last = None
    if args.first:
        first = Image.open(args.first).convert("RGB")
    if args.last:
        last = Image.open(args.last).convert("RGB")

    report = {"clips": [], "samples": []}
    for i in range(args.clips):
        imgs = [x for x in (first, last) if x is not None]
        anchors = tuple(a for a, x in zip(("first", "last"), (first, last)) if x is not None)
        sampler = Sampler(mx)
        sampler.start()
        t0 = time.time()
        kw = {}
        if imgs:
            kw["images"] = imgs
            kw["keyframe_anchors"] = anchors
        try:
            res = pipe(args.prompt, duration_seconds=args.sec,
                       num_inference_steps=args.steps, seed=1000 + i,
                       width=args.width, height=args.height, drop_adaln=False, **kw)
        finally:
            sampler.stop()
        dt = time.time() - t0
        s = mem_snapshot(mx)
        print("[probe] 第 %d 条: %.1f 秒 | %.1f 秒/步 | %s 帧 | %s 行 | rss=%.1fG "
              "active=%.1fG cache=%.1fG peak=%.1fG 压缩器=%.1fG"
              % (i + 1, dt, res.seconds_per_step, res.num_frames,
                 res.sequence_length, s["rss"], s["active"], s["cache"],
                 s["peak"], s["compressor"]), flush=True)
        report["clips"].append({"idx": i, "sec": round(dt, 1),
                                 "sec_per_step": round(res.seconds_per_step, 2),
                                 "frames": res.num_frames, "rows": res.sequence_length,
                                 "mem": {k: round(v, 2) for k, v in s.items()}})
        report["samples"].extend(sampler.rows)
        if args.trim:
            gc.collect()
            mx.clear_cache()
            _mark(mx, "第 %d 条 后 trim" % (i + 1))
        del res
        gc.collect()

    if args.out:
        with open(args.out, "w") as fh:
            json.dump(report, fh)
        print("[probe] 采样 写 到 %s" % args.out, flush=True)
    print("[probe] 完 事", flush=True)


if __name__ == "__main__":
    main()
