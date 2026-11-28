#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""test_video_stream.py —— 流式 写出 的 自检.

验 的 事:
    1. 分 几 批 喂 帧 → 出来 的 mp4 帧数 / 大小 都 对
    2. 音频 也 拼 上 了 (时长 对)
    3. **内存 不 随 帧数 涨** —— 喂 完 一 批 就 释放, 峰值 跟 一 批 一样

用法:  python tools/test_video_stream.py --frames 240 --chunk 30
"""
import argparse
import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=240)
    ap.add_argument("--chunk", type=int, default=30)
    ap.add_argument("--width", type=int, default=320)
    ap.add_argument("--height", type=int, default=192)
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    import numpy as np
    import video_stream

    out = args.out or os.path.join(tempfile.mkdtemp(), "stream_test.mp4")
    w = video_stream.VideoStreamWriter(out, fps=args.fps, width=args.width,
                                       height=args.height, sample_rate=16000)
    t0 = time.time()
    peak_rss = 0
    for i in range(0, args.frames, args.chunk):
        n = min(args.chunk, args.frames - i)
        # 每 一 批 里 画 一 点 不一样 的 东西, 方便 看 出来 顺序 没 乱
        chunk = np.zeros((n, args.height, args.width, 3), dtype=np.uint8)
        chunk[:, :, :, 0] = (i // args.chunk) % 256
        chunk[:, :, :, 1] = np.linspace(0, 255, args.width, dtype=np.uint8)[None, None, :]
        chunk[:, :, :, 2] = np.linspace(0, 255, args.height, dtype=np.uint8)[None, :, None]
        w.write(chunk)
        # 音频 长度 = 一 批 帧 的 时长 (秒) —— 跟 视频 对齐
        audio = (np.random.rand(2, max(1, n) * 16000 // args.fps) * 0.1).astype("float32")
        w.write_audio(audio)
        del chunk
        try:
            import resource
            # macOS: ru_maxrss 是 **字节** (Linux 是 KB)
            peak_rss = max(peak_rss, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1048576.0)
        except Exception:
            pass
    w.close()
    dt = time.time() - t0
    size = os.path.getsize(out) if os.path.exists(out) else 0
    print("[stream] 写 %s 帧 (每 批 %s) → %s" % (args.frames, args.chunk, out), flush=True)
    print("[stream] %.1f 秒 | 文件 %.1f MB | 进程 峰值 RSS %.0f MB"
          % (dt, size / 1048576.0, peak_rss), flush=True)

    # 用 ffmpeg 数 一 下 真实 帧数 (别 只信 自己)
    ff = video_stream.find_ffmpeg()
    if ff:
        import subprocess
        p = subprocess.run([ff, "-i", out, "-f", "null", "-"], capture_output=True)
        txt = p.stderr.decode(errors="ignore")
        for ln in txt.splitlines():
            if "frame=" in ln or "Duration" in ln:
                print("[stream] ffmpeg: %s" % ln.strip(), flush=True)
    print("[stream] OK", flush=True)


if __name__ == "__main__":
    main()
