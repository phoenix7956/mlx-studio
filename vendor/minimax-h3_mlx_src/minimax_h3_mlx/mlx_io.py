"""mlx_io.py —— 读 权重 的 时候 **不 让 数据 进 文件页缓存**.

为什么 (249 = Apple M5 Ultra 96G, 实测 2026-11-28 ~ 2026-12-02):
    MLX 装 权重 是 把 数据 **拷贝** 进 自己 的 buffer. 拷贝 完, 那 几十 G 的 权重文件
    还 赖 在 **文件页缓存** 里 —— 于是 内存 里 有 **两份** 权重:
        mlx 宿主内存 (~48G)     +   文件页缓存 (纯 浪费, ~39G)
    加起来 ~96G = 机器 的 全部, macOS 只 好 把 **mlx 的 内存** 压缩掉 (压缩器 0 -> 29.2G,
    **不可逆**) —— 于是:
        · GPU 每 读 一次 权重 都 要 CPU 解压 → 每 步 从 28 秒 变 120 秒
        · 压得 再 狠 一点, GPU 命令 永远 回不来 → **死等** (GPU 0%, 栈卡在
          IOSurfaceSharedEvent waitUntilSignaledValue)

    ⚠ 量化 本身 没有 问题 (4bit 已经 把 文字塔 从 48.7G 压 到 15G); 触发条件 是 **副本**.

两种 读法 (H3M_NOCACHE_MODE):
    "fd"  (默认): 直接 把 fd 给 mlx, fd 上 设 F_NOCACHE.
    "ram" (新)  : 自己 **顺序** 读 进 内存 (F_NOCACHE), 再 当 文件 喂 给 mlx.

为什么 必须 自己 读 (2026-12-01/02 在 249 上 三个 对照, 每个 读 一个 4.1G 分片):
    macOS 的 F_NOCACHE **只 对 顺序读 有效** —— 一 旦 seek 跳跃, 内核 就 把 页 收进
    文件页缓存:
        顺序 分块 readinto + F_NOCACHE  -> 文件页缓存 **+0.00 GB** ✅
        跳跃 seek  + readinto + F_NOCACHE -> **+4.61 GB** ❌
        一次性 read() 整文件 + F_NOCACHE  -> **+5.35 GB** ❌
    而 mlx 读 safetensors 恰恰 是 **跳跃读** (先 读 header, 再 按 每个 tensor 的 偏移 跳着 读)
    —— 所以 原来 那个 F_NOCACHE **从 11-28 写进去 那天 起 就 是 空转**.
    旁证: 引擎 自己 打印 "[engine] 文件缓存 已 清 0 个 权重文件" (F_RDADVISE 是 EINVAL).

"ram" 这条 路 为什么 能 成 (2026-12-02 实测, 249):
    mlx 读 完 会 **拷贝 一份** 到 自己 的 buffer —— 实测 一个 4.11G 分片:
        顺序读 进 内存      RSS +3.83 G, 文件页缓存 **+0.00 G** ✅
        mlx 装 完           RSS **再 +3.83 G** (它 自己 那 一份), 数组 指针 与 我们 的
                            缓冲 **不同** (0x7012f30… vs 0x7d26804…), 数据 校验 完好
    所以 我们 的 缓冲 是 **临时** 的, 喂 完 **立刻 放**:
        内存里 权重 只有 **一份** (39G, 在 mlx 那边), 文件页缓存 **全程 不涨**
        ⇒ 峰值 = 39G (mlx) + 一个 分片 (最大 10.4G, VAE) ≈ 50G, 96G 绰绰有余
        ⇒ 内核 **不需要 压缩 任何东西** -> 每步 稳定.

    ⚠⚠ 上一轮 试 这 条 路 **失败** (anon 峰值 92.8G / 压缩器 61G -> GPU 死等):
        原因 是 **缓冲 留住 没放** —— 变成 两份 权重, 机器 撑爆, 内核 把 mlx 内存 压掉.
        这次 是 **喂 完 立刻 放** (每个 分片 一个 临时 缓冲).
"""
import fcntl
import io
import os


def _enabled():
    return os.environ.get("H3M_NOCACHE", "1").strip() != "0"


def _mode():
    return os.environ.get("H3M_NOCACHE_MODE", "fd").strip().lower()


class _RamFile(io.RawIOBase):
    """把 一个 权重 文件 **顺序** 读 进 内存 (F_NOCACHE) —— 文件页缓存 **不涨** —— 再 喂 给 mlx.

    read() 返回 的是 **view** (不拷贝): mlx 反正 要 拷贝 一份, 没必要 再 多 一份.
    """

    def __init__(self, path):
        self.path = path
        self.size = os.path.getsize(path)
        self.buf = bytearray(self.size)
        self.mv = memoryview(self.buf)
        self.pos = 0
        f = open(path, "rb", buffering=0)
        try:
            fcntl.fcntl(f.fileno(), fcntl.F_NOCACHE, 1)
        except OSError:
            pass
        try:
            off = 0
            CH = 8 << 20
            while True:
                n = f.readinto(self.mv[off:off + CH])
                if not n:
                    break
                off += n
        finally:
            f.close()

    # —— file-like 接口 ——
    def readable(self):
        return True

    def seekable(self):
        return True

    def seek(self, offset, whence=os.SEEK_SET):
        if whence == os.SEEK_SET:
            self.pos = offset
        elif whence == os.SEEK_CUR:
            self.pos += offset
        else:
            self.pos = self.size + offset
        return self.pos

    def tell(self):
        return self.pos

    def read(self, size=-1):
        if size is None or size < 0:
            size = self.size - self.pos
        size = max(0, min(size, self.size - self.pos))
        out = self.mv[self.pos:self.pos + size]
        self.pos += size
        return out

    def readinto(self, b):
        size = max(0, min(len(b), self.size - self.pos))
        b[:size] = self.mv[self.pos:self.pos + size]
        self.pos += size
        return size

    def release(self):
        """放掉 缓冲 —— mlx 已经 拷贝 了 一份, 我们 这 一份 是 临时 的."""
        try:
            self.mv.release()
        except Exception:
            pass
        self.mv = None
        self.buf = None


def load_file(path, format=None):
    """读 一个 权重 文件 (safetensors) —— 不 留 文件页缓存."""
    p = str(path)
    if not _enabled():
        import mlx.core as mx
        return mx.load(p, format=format)
    import mlx.core as mx
    if _mode() == "ram":
        rf = _RamFile(p)
        try:
            out = mx.load(rf, format=format)
        finally:
            # **关键**: 喂 完 立刻 放 —— mlx 已经 拷贝 了 一份 (实测 指针 不同),
            # 留住 就 变成 两份 -> 96G 打满 -> 内核 压 mlx 内存 -> 每步 越跑越慢.
            rf.release()
            del rf
        return out
    fh = None
    try:
        fh = open(p, "rb", buffering=0)
        try:
            fcntl.fcntl(fh.fileno(), fcntl.F_NOCACHE, 1)
        except OSError:
            pass
        return mx.load(fh, format=format)
    except Exception:
        if fh is not None:
            try:
                fh.close()
            except Exception:
                pass
            fh = None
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
