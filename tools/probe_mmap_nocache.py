#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""probe_mmap_nocache.py —— 验证 macOS 上 **读 权重 而 不 留 文件页缓存** 的 手段.

背景 (249 = M5 Ultra 96G, 2026-11-28):
    MLX 装 权重 是 把 数据 拷贝 进 Metal buffer 的. 拷贝 完, 权重 文件 还 赖 在
    文件页缓存 里 —— 内存 里 于是 有 **两份** 权重:
        Metal buffer (GPU 用)   ~60G
        文件页缓存 (纯 浪费)     ~61G
    96G 的 机器 装 不 下 129G → macOS 开始 **压缩 显存** → 每 步 从 28 秒 变 120 秒,
    压 狠 了 直接 死等 (GPU 命令 永远 回不来).

试 过 的 手段 (macOS):
    fcntl(F_RDADVISE, DONTNEED)  → EINVAL (macOS 的 F_RDADVISE 是 "异步预读", 不是 那个)
    posix_fadvise(DONTNEED)      → macOS libc 里 根本 没有 这个 符号
    mmap + madvise(MADV_DONTNEED) → 对 文件页 无效
    fcntl(F_NOCACHE)             → 只 影响 写, 读 无效
    /usr/sbin/purge              → 要 root
    **mmap + MAP_NOCACHE**       → ✅ 文件页缓存 增量 = 0
"""
import mmap
import os
import subprocess
import sys
import time

MAP_NOCACHE = 0x00002000


def fb_gib():
    o = subprocess.check_output(["vm_stat"], text=True)
    for ln in o.splitlines():
        if ln.startswith("File-backed pages"):
            return int(ln.split(":")[1].strip().rstrip(".")) * 16384 / 1073741824.0
    return 0.0


def main():
    d = sys.argv[1] if len(sys.argv) > 1 else \
        os.path.expanduser("~/.ours/models/MiniMax/MiniMax-H3/FL2VA/text_encoder")
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else (1024 << 20)
    fs = sorted([f for f in os.listdir(d) if f.endswith(".safetensors")])
    print("目录 %s (%d 个 分片)" % (d, len(fs)), flush=True)

    def go(label, path, off, mode):
        b0 = fb_gib()
        t0 = time.time()
        n = 0
        if mode == "read":
            with open(path, "rb", buffering=0) as fh:
                fh.seek(off)
                while n < limit:
                    b = fh.read(min(8 << 20, limit - n))
                    if not b:
                        break
                    n += len(b)
        else:
            fd = os.open(path, os.O_RDONLY)
            base = off & ~0xFFF
            flags = mmap.MAP_SHARED | (MAP_NOCACHE if mode == "nocache" else 0)
            m = mmap.mmap(fd, limit, flags=flags, prot=mmap.PROT_READ, offset=base)
            o2 = off - base
            while n < limit:
                c = min(8 << 20, limit - n)
                chunk = m[o2 + n:o2 + n + c]
                n += len(chunk)
            m.close()
            os.close(fd)
        dt = max(1e-6, time.time() - t0)
        print("  %-14s %-22s @%4.1fG: %6.0fMB %6.2fs (%6.0f MB/s) | 文件缓存 %+.3fG"
              % (label, os.path.basename(path)[:20], off / 1073741824.0,
                 n / 1048576, dt, n / 1048576 / dt, fb_gib() - b0), flush=True)

    def p(i):
        return os.path.join(d, fs[i % len(fs)])

    # 三 段 互 不 重叠 的 区域, 避免 缓存 污染
    go("普通 read", p(11), 0, "read")
    go("普通 mmap", p(12), 0, "map")
    go("MAP_NOCACHE", p(13), 0, "nocache")
    go("MAP_NOCACHE", p(11), 3 << 30, "nocache")
    go("普通 read", p(12), 3 << 30, "read")


if __name__ == "__main__":
    main()
