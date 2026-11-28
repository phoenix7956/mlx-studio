#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""drop_page_cache.py —— 把 **模型权重 的 页缓存** 真正 丢 掉 (macOS).

为什么 必须 有 这个 (249 = M5 Ultra 96G, 实测 2026-11-28):
    MLX 装 权重 是 把 数据 **拷贝** 进 Metal buffer 的 —— 拷贝 完, 那 几十 G 的
    权重文件 还 赖 在 **文件页缓存** 里. 于是 内存 里 有 **两份**:
        Metal buffer (GPU 用)   ~58G
        文件页缓存 (纯 浪费)     ~34G
    合计 92G > 机器 的 96G, 留给 系统 的 那 几 G 就 被 挤 没了.
    然后 GPU 要 给 新 的 command buffer / 激活 分配 页 → 驱动 **等 不 到 页**
    → IOGPU 里 死等:
        IOGPUMetalCommandBufferStorageBeginSegment   <- 卡 在 这
        IOGPUMetalResource dealloc -> iokit_user_client_trap  <- 也 卡 在 这
    症状: GPU 利用率 0%, CPU 也 不 忙, mx.eval() 永远 等 不 到 完成 信号.

    注意 之前 用 的 fcntl(F_RDADVISE, POSIX_FADV_DONTNEED) 在 macOS 上 **一直 EINVAL**
    (完全 没 效果) —— 见 mlx_mem.drop_file_cache 的 注释.
    能 用 的 手段: mmap + madvise(MADV_DONTNEED) —— 把 那 些 页 从 cache 里 踢掉.
    (本机 实测: 2G 的 文件, madvise 之后 文件页缓存 立刻 掉 2G.)

用法:
    python tools/drop_page_cache.py ~/.ours/quant ~/.ours/models/MiniMax
    python tools/drop_page_cache.py --all        # 机器 上 所有 大 文件
"""
import argparse
import mmap
import os
import subprocess
import sys
import time


def gib(b):
    return b / 1073741824.0


def filebacked_gib():
    try:
        o = subprocess.check_output(["vm_stat"]).decode(errors="ignore")
        for ln in o.splitlines():
            if "File-backed pages" in ln:
                return gib(int(ln.split(":")[1].strip().rstrip(".")) * 16384)
    except Exception:
        pass
    return 0.0


def drop_file(path):
    """把 一个 文件 的 页缓存 踢掉 —— madvise(MADV_DONTNEED)."""
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return False
    try:
        size = os.fstat(fd).st_size
        if size <= 0:
            return False
        mm = mmap.mmap(fd, 0, mmap.MAP_SHARED, mmap.PROT_READ)
        try:
            mm.madvise(mmap.MADV_DONTNEED)
            return True
        finally:
            mm.close()
    except (OSError, ValueError):
        return False
    finally:
        os.close(fd)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="*", help="文件 / 目录")
    ap.add_argument("--min-mb", type=int, default=64, help="只 处理 大于 这 个 大小 的 文件")
    ap.add_argument("--all", action="store_true", help="扫 全 盘 的 大 文件")
    args = ap.parse_args()

    targets = []
    roots = []
    if args.all:
        roots = ["/Users", "/private/var/folders"]
    else:
        roots = [os.path.expanduser(p) for p in args.paths]
    for root in roots:
        if os.path.isdir(root):
            for dirpath, _dirs, names in os.walk(root):
                for n in names:
                    fp = os.path.join(dirpath, n)
                    try:
                        if os.path.getsize(fp) >= args.min_mb * 1048576:
                            targets.append(fp)
                    except OSError:
                        pass
        elif os.path.isfile(root):
            targets.append(root)

    before = filebacked_gib()
    n = 0
    for p in targets:
        if drop_file(p):
            n += 1
    time.sleep(1.0)
    after = filebacked_gib()
    print("[purge] 处理 %d/%d 个 文件 | 文件页缓存 %.1fG -> %.1fG (省 %.1fG)"
          % (n, len(targets), before, after, max(0.0, before - after)), flush=True)


if __name__ == "__main__":
    main()
