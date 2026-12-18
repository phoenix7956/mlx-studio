#!/usr/bin/env python3
"""port_minimax_h3_mlx/ 必须 跟 vendor/minimax-h3_mlx_src/minimax_h3_mlx 一致.

install.sh 的 overlay_h3_patch() 会 用 port 的 .py 覆盖 vendor 的 同名 文件 ——
两边 一旦 不同步 (比如 只 改 了 vendor), 装完 就 把 新 的 改动 冲 回 老 版本.
2026-12-15 就 这样: vendor 加了 audio_enabled (H3-Image), port 还是 老 快照 →
overlay 一 覆盖, H3-Image 加载 就 挂.

用法: python3 tools/check_port_sync.py   (退出码 0 = 一致, 1 = 有 差异)
"""
import filecmp
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VENDOR = os.path.join(ROOT, "vendor", "minimax-h3_mlx_src", "minimax_h3_mlx")
PORT = os.path.join(ROOT, "port_minimax_h3_mlx")


def main():
    bad = 0
    vendor_py = {f for f in os.listdir(VENDOR) if f.endswith(".py")}
    port_py = {f for f in os.listdir(PORT) if f.endswith(".py")}
    for f in sorted(port_py - vendor_py):
        print("❌ port 有 vendor 没有: %s" % f)
        bad += 1
    for f in sorted(vendor_py - port_py):
        print("❌ vendor 有 port 没有: %s" % f)
        bad += 1
    for f in sorted(vendor_py & port_py):
        if not filecmp.cmp(os.path.join(VENDOR, f), os.path.join(PORT, f), shallow=False):
            print("❌ 不同步: %s" % f)
            bad += 1
    if bad:
        print("%d 处 不同步 —— port_minimax_h3_mlx 是 overlay, 两 边 必须 一样" % bad)
        sys.exit(1)
    print("✅ port_minimax_h3_mlx == vendor/minimax-h3_mlx_src/minimax_h3_mlx")


if __name__ == "__main__":
    main()
