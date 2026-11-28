"""mlx_io.py —— 读 权重 的 时候 **不 让 数据 进 文件页缓存**.

为什么 (249 = Apple M5 Ultra 96G, 实测 2026-11-28):
    MLX 装 权重 是 把 数据 **拷贝** 进 Metal buffer 的. 拷贝 完, 那 几十 G 的 权重文件
    还 赖 在 **文件页缓存** 里 —— 于是 内存 里 有 **两份** 权重:
        Metal buffer (GPU 用)   ~66G
        文件页缓存 (纯 浪费)     ~32G
    加起来 98G > 机器 的 96G, macOS 只 好 把 **显存** 压缩 掉 (vmmap: IOAccelerator
    swapped_out 一路 涨), 于是:
        · GPU 每 读 一次 权重 都 要 CPU 解压 → 每 步 从 28 秒 变 120 秒
        · 压得 再 狠 一点, GPU 命令 永远 回不来 → **死等**

    解法: 读 权重 文件 时 给 fd 设 F_NOCACHE —— 数据 直接 从 磁盘 读 进 Metal buffer,
    **不 留下 第二 份** 在 文件页缓存 里.
    (macOS 的 fcntl(F_RDADVISE, POSIX_FADV_DONTNEED) 已经 没 用 了, 一直 EINVAL;
     F_NOCACHE 是 唯一 还能 用 的 手段.)

    代价: 第一次 读 权重 要 真 从 磁盘 读 (几十 G), 慢 一点 —— 但 只 一次, 而且
    换来 的 是 后面 每 一 步 都 稳.
"""
import fcntl
import os


def _enabled():
    return os.environ.get("H3M_NOCACHE", "1").strip() != "0"


def load_file(path, format=None):
    """读 一个 权重 文件 (safetensors) —— 不 留 文件页缓存."""
    p = str(path)
    if not _enabled():
        import mlx.core as mx
        return mx.load(p, format=format)
    fh = None
    try:
        fh = open(p, "rb", buffering=0)
        try:
            fcntl.fcntl(fh.fileno(), fcntl.F_NOCACHE, 1)
        except OSError:
            pass
        import mlx.core as mx
        return mx.load(fh, format=format)
    except Exception:
        if fh is not None:
            try:
                fh.close()
            except Exception:
                pass
            fh = None
        import mlx.core as mx
        return mx.load(p, format=format)
    finally:
        if fh is not None:
            try:
                fh.close()
            except Exception:
                pass


def load_safetensors(path):
    """读 一个 safetensors 文件 -> dict[str, mx.array] (不走 文件页缓存)."""
    return load_file(path, format="safetensors")
