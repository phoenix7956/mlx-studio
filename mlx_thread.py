"""MLX 专属 线程 —— 修 「There is no Stream(cpu, N) in current thread」.

背景 (2026-12-07 实测):
  MLX 的 scheduler 是 **线程本地** 的 —— 每个 线程 有 自己 的 stream 表.
  模型 加载 时 mx.eval() 出来 的 权重, 绑 在 **加载那个线程** 的 stream 上.
  换 一个 线程 去 用 这个 模型, 新 线程 的 stream 表 里 找不到 那 条 stream
  → mlx::core 直接 抛:

        RuntimeError: There is no Stream(cpu, 27) in current thread.

  我们 的 服务 是 ThreadingHTTPServer —— **每个 请求 一个 新 线程**:
    · 第 一次 出图: 加载 + 生成 都 在 同一个 请求线程 → 同 线程 → 正常.
    · 第 二次 出图: 模型 已经 加载 好 (load 直接 return), 只 有 生成 在 新 线程
                   → 跨 线程 用 权重 → 必挂.
  所以 表现 就是 「第 一次 能 出, 第 第二次 报这个错」, 跟 用户 看到 的 一模一样.

  顺带 说明: 光 把 生成 换 到 新 线程 并 不 够 —— **加载 也 必须 在 同 一个 线程**
  (实测: 主线程 load + 专属线程 generate, 一样 挂; 而 load 和 generate
  都在 专属线程, 连着 出 好几 张, 全 都 正常).

解法: 所有 MLX 的活 (加载 / 生成 / 卸载) 都 丢 到 **同一个 专属 线程** 上 跑.
  调用 方 (HTTP 请求线程) 只是 阻塞 等 结果 —— 对 它 来说 跟 以前 一样 是 同步 的.
"""
import queue
import threading
import functools


class _MLXWorker:
    """一个 常驻 线程, 串行 跑 所有 MLX 任务."""

    def __init__(self, name="mlx-gpu"):
        self._q = queue.Queue()
        self._tid = None
        self._ready = threading.Event()
        self._t = threading.Thread(target=self._loop, name=name, daemon=True)
        self._t.start()
        self._ready.wait(10)

    def _loop(self):
        self._tid = threading.get_ident()
        self._ready.set()
        while True:
            fn, box = self._q.get()
            if box.get("cancel"):
                box["done"].set()
                continue
            try:
                box["r"] = fn()
            except BaseException as e:      # noqa: BLE001 —— 原样 交回 给 调用方
                box["e"] = e
            finally:
                box["done"].set()

    def here(self):
        """当前 线程 就是 专属 线程 吗?"""
        return threading.get_ident() == self._tid

    def run(self, fn, timeout=None):
        # 可重入: 专属 线程 自己 再 调 自己 → 直接 跑, 不然 会 自己 等 自己.
        if self.here():
            return fn()
        box = {"done": threading.Event()}
        self._q.put((fn, box))
        if not box["done"].wait(timeout):
            # 超时 = 调用方 不再 等 这个 任务 了 —— 若 它 还 在 队列 里 排队, 打 上
            # cancel, 轮到 它 时 直接 跳过 (已经 在 跑 的 没办法 中断)。
            box["cancel"] = True
            raise TimeoutError("MLX 专属 线程 超时 (%ss)" % timeout)
        if "e" in box:
            raise box["e"]
        return box.get("r")


_WORKER = None
_LOCK = threading.Lock()


def worker():
    """全局 单例 的 MLX 专属 线程 (懒建)."""
    global _WORKER
    if _WORKER is None:
        with _LOCK:
            if _WORKER is None:
                _WORKER = _MLXWorker()
    return _WORKER


def run(fn, timeout=None):
    """把 fn 丢 到 MLX 专属 线程 上 跑, 阻塞 等 结果 (异常 原样 抛回 调用方).

    timeout=None → 一直 等 (出图 可能 要 好几 分钟, 别 设 短 超时).
    """
    return worker().run(fn, timeout=timeout)


def on_mlx_thread(fn):
    """装饰器: 把 方法 丢 到 MLX 专属 线程 上 跑.

    给 「会 碰 MLX 数组」 的 引擎 方法 用 —— load / generate / unload 这 类.
    可重入 (专属 线程 自己 调 自己 → 直接 跑), 所以 嵌套 调用 不会 死等.
    """
    @functools.wraps(fn)
    def wrapper(*a, **kw):
        return run(lambda: fn(*a, **kw))
    return wrapper
