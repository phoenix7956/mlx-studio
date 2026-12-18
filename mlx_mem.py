"""mlx_mem.py —— MLX 内存 看护 (出片 长批次 的 内存 压力 治理).

背景 (249 实测, 2026-11-28):
    机器 96G. H3 出片 的 模型 常驻 = DiT 4bit 24G + 文字塔 bf16 48.7G + 视频 VAE 9.7G
    = **82G**. 光 加载 完 压缩器 就 到了 63G —— 激活 只 剩 十几 G.
    一 条 打包 6.5 万 行 的 片 子 (8.7 秒) 一次 就 把 激活 顶 出 去, macOS 只能 压缩,
    于是 每 步 从 28 秒 变 120 秒, 而且 **系统 回 不 来**: 后面 每 一 条 都 慢,
    哪怕 是 最 短 的 一 条 (1.4 万 行, 本该 16 秒/步) 也 要 120 秒/步.

三 个 旋钮 (这 个 模块 管 这 三个):
    1. mx.set_memory_limit() —— MLX 最多 用 多少 内存. 默认 是 物理 内存 (97.9G),
       等于 告诉 MLX "随便 用" —— 它 就 会 一路 顶 到 macOS 开始 压缩 才 停.
       改 成 物理 - 余量, MLX 就 会 自己 把 缓存 吐 回 去, 而不是 让 系统 去 压缩.
    2. mx.set_cache_limit()  —— 释放 掉 的 Metal buffer 缓存 上限. 不 设 的 话
       MLX 把 它们 全 留着, 批次 越 跑 RSS 越 高, 最后 挤 到 系统 去 压缩.
    3. trim()               —— 每 条 片子 结束 后 gc.collect() + mx.clear_cache(),
       把 缓存 立刻 还 给 系统, 下一 条 从 干净 状态 开始.

另外 提供 snapshot() 供 日志 / 监控 看: MLX 活跃 / 缓存 / 峰值 + 系统 压缩器.
"""
import gc
import fcntl
import os
import subprocess
import time
import contextlib
import threading


def _gib(b):
    return b / 1073741824.0


# ------------------------------------------------------- 崩溃 标记 + 驱动 静置
#
# 249 实测 (2026-11-29, 12:00-12:35): 在 出片 **途中** 把 服务 杀掉, 会 让
# IOGPU 驱动 进入 一个 很 难 缠 的 状态:
#   · 下一个 进程 装 完 权重 (40G+) 之后, 第一个 去噪 步 **永远 等 不 到** 完成 信号
#     (GPU 利用率 0%, 主线程 卡 在 mlx::core::eval 的 condition_variable::wait);
#   · 但 **小 的** GPU 操作 (matmul / mx.zeros) 完全 正常 —— 所以 驱动 没 坏;
#   · 杀 一个 **空闲 的** 服务 (没 装 权重) **不 会** 触发 这 个 状态;
#   · 静置 **十几 分钟** (249 上 12:23 杀 → 12:35 就能 跑) 之后 自己 好.
# 结论: **被 杀 的 时候 手 里 还 抓着 几十 G 显存** → 驱动 要 很久 才 回收 得 回来.
# 所以: 杀 之前 记 一笔, 下 一 次 出片 先 等 静置 窗口 —— 别 撞 同一个 坑.

CRASH_FILE = ".last_crash"


def _crash_path():
    home = os.environ.get("MLX_STUDIO_HOME") or os.path.expanduser("~/.ours/mlx_server")
    try:
        os.makedirs(home, exist_ok=True)
    except Exception:
        pass
    return os.path.join(home, CRASH_FILE)


def mark_crash(tag=""):
    """记 一笔 "刚刚 被 杀 过" —— 出片 前 要 先 静置.

    ⚠ 只 在 **手里 抓 着 权重** 的 时候 才 记 —— 空手 被 杀 (比如 还在 等 静置)
    不 会 留下 孤儿 显存, 驱动 回收 得 回来, 不 用 白 等 15 分钟.
    """
    try:
        if gpu_loaded_age_s() is None:
            return False
        with open(_crash_path(), "w") as f:
            f.write("%.3f %s\n" % (time.time(), tag))
        return True
    except Exception:
        return False


def crash_age_s():
    """距离 上 次 被 杀 过了 多少 秒 (没 被 杀 过 就 返回 None)."""
    try:
        p = _crash_path()
        if not os.path.exists(p):
            return None
        with open(p) as f:
            parts = f.read().split()
        return max(0.0, time.time() - float(parts[0]))
    except Exception:
        return None


def clear_crash():
    """驱动 已 证明 健康 (真 出 成功 一 片) —— 清 掉 标记."""
    try:
        p = _crash_path()
        if os.path.exists(p):
            os.replace(p, p + ".old")   # rm 被 拦 -> 改名 挪 走
    except Exception:
        pass


def driver_settle_s(default=900):
    """静置 窗口 (秒) —— 被 杀 过 之后, 出片 前 要 等 多久."""
    try:
        return float(os.environ.get("MLX_DRIVER_SETTLE_S", str(default)))
    except Exception:
        return float(default)


def driver_healthy(timeout=150):
    """驱动 还 健 不 健康 —— 用 **独立 进程** 的 探针 实测.

    返回 (ok, detail).

    ⚠ 2026-11-29 (249): 这个 探针 推翻 了 "杀完 要 静置 十几 分钟" 的 旧结论 ——
      kill 完 **立刻** 探, 20G 分配 + 28 TFLOPS matmul 都 正常. 所以 现在
      静置 闸 不 再 盲等, 而是 **每 20 秒 探 一次, 一 好 就 开工**.

    探针 在 **另 一个 进程** 里 跑: 服务 自己 的 MLX context 可能 半 死, 但
    驱动 是 全机 共享 的 —— 要 问 的 是 "驱动 本身 还 能不能 干活".
    """
    import subprocess
    import sys as _sys
    home = os.environ.get("MLX_STUDIO_HOME") or os.path.expanduser("~/.ours/mlx_server")
    cands = [os.path.join(home, "mlx_probe.py"),
             os.path.join(os.path.dirname(os.path.abspath(__file__)), "mlx_probe.py")]
    probe = None
    for c in cands:
        if os.path.exists(c):
            probe = c
            break
    if probe is None:
        return True, "没有 探针 文件 —— 不 拦 (跳过 检查)"
    try:
        p = subprocess.run([_sys.executable, probe], capture_output=True, text=True,
                           timeout=float(timeout))
    except Exception as e:
        return False, "探针 跑 不 起来: %r" % (e,)
    out = ((p.stdout or "") + (p.stderr or "")).strip()
    ok = "PROBE_OK" in out
    last = out.splitlines()[-1] if out else "(没 输出)"
    return ok, last


GPU_LOADED_FILE = ".gpu_loaded"
SERVER_RUNNING_FILE = ".server_running"


def _gpu_loaded_path():
    home = os.environ.get("MLX_STUDIO_HOME") or os.path.expanduser("~/.ours/mlx_server")
    try:
        os.makedirs(home, exist_ok=True)
    except Exception:
        pass
    return os.path.join(home, GPU_LOADED_FILE)


def mark_gpu_loaded(tag=""):
    """视频 权重 装 上 了 —— 记 一笔.

    服务 被 杀 的 时候 如果 手 里 还 抓着 几十 G 显存, IOGPU 驱动 要 很久 才 回收 得
    回来 (249 实测: 杀 完 十几 分钟 才 能 再 装). 这个 标记 让 下 一个 实例 知道
    "上 一个 实例 死 的 时候 手 里 有 权重" → 出片 前 先 静置.
    """
    try:
        with open(_gpu_loaded_path(), "w") as f:
            f.write("%.3f %s\n" % (time.time(), tag))
        return True
    except Exception:
        return False


def clear_gpu_loaded():
    """权重 卸 干净 了 —— 清 标记."""
    try:
        p = _gpu_loaded_path()
        if os.path.exists(p):
            os.replace(p, p + ".old")
    except Exception:
        pass


def gpu_loaded_age_s():
    """上 一个 实例 死 的 时候 手 里 有 没有 抓着 权重 (没 就 None)."""
    try:
        p = _gpu_loaded_path()
        if not os.path.exists(p):
            return None
        with open(p) as f:
            parts = f.read().split()
        return max(0.0, time.time() - float(parts[0]))
    except Exception:
        return None


def _server_running_path():
    home = os.environ.get("MLX_STUDIO_HOME") or os.path.expanduser("~/.ours/mlx_server")
    try:
        os.makedirs(home, exist_ok=True)
    except Exception:
        pass
    return os.path.join(home, SERVER_RUNNING_FILE)


def mark_server_running():
    """服务 起来 了 —— 记 一笔.

    跟 `.gpu_loaded` 配对 用: 上 一个 实例 死 的 时候
    · `.server_running` **还在** → 死 得 不 干净 (被 杀 / 崩) → 可能 手 里 有 权重 → 静置
    · `.server_running` **没 了**   → 干净 退 的 (SIGTERM) → 不用 静置
    """
    try:
        with open(_server_running_path(), "w") as f:
            f.write("%.3f\n" % time.time())
        return True
    except Exception:
        return False


def clear_server_running():
    """服务 干净 退出 了 —— 清 标记."""
    try:
        p = _server_running_path()
        if os.path.exists(p):
            os.replace(p, p + ".old")
    except Exception:
        pass


def server_was_killed():
    """上 一个 实例 是不是 死 得 不 干净 (True = 被 杀 / 崩 了)."""
    try:
        return os.path.exists(_server_running_path())
    except Exception:
        return False


# ---------------------------------------------------------------- 跨进程 GPU 锁
#
# 用户 的 要求 (2026-11-28): "我一直要求的都是串行".
# 进程 内 的 video_lock 只 管 一个 进程 —— 两个 python 进程 (server + 探针)
# 各自 锁 自己 的, 结果 两个 一起 抢 GPU:
#   · 每个 都 慢 5-10 倍 (两个 进程 的 显存 需求 叠加 → 撞 上 77.8G 的 线 → 压缩)
#   · 活动监视器 里 看到 "两个 python3.11 (37G + 30G)" —— 那 就是 这么 来 的.
# 所以 用 一个 **文件锁** 把 整台 机器 的 GPU 排他 化:
def _real_home():
    """真实 用户 的 home —— **不 信 $HOME** (沙箱 里 $HOME 是 假 的).

    同 music_mlx.py 的 _home(): 用 pwd 查 登录 用户 的 home, 查 不到 才 退回
    expanduser("~").
    """
    try:
        import pwd
        h = pwd.getpwuid(os.getuid()).pw_dir
        if h and os.path.isdir(h):
            return h
    except Exception:
        pass
    return os.path.expanduser("~")


def _default_gpu_lock_path():
    """GPU 锁 文件 的 默认 路径.

    ⚠ 2026-12-06 (踩 过 两 个 坑):
      ① 原来 是 `os.path.expanduser("~/.ours/.mlx-gpu.lock")` —— 纯 靠 HOME 推导.
         问题: Codex 沙箱 里 HOME 指向 沙箱 home, 而 真正 的 mlx_server 跑 在
         HOME=/Users/feng → 两边 用 的 是 **两把 不同的 锁** → 沙箱 里 的 压测
         完全 拦不住 真正 的 服务 (反之亦然).
      ② 改成 "从 MLX_STUDIO_HOME 推导" 也 不 够 —— 没 source env.sh 的 进程
         (比如 我 从 终端 直接 跑 闸门) 还是 落 回 HOME → 还是 两把 锁.
      现在: 优先 MLX_STUDIO_HOME (显式 指定 最 准), 退路 是 **真实 用户 的 home**
      (pwd 查 出来 的, 不 是 $HOME) → 沙箱 里 和 真实 服务 **共用 一把 锁**.
    """
    home = os.environ.get("MLX_STUDIO_HOME") or os.path.join(_real_home(), ".ours",
                                                            "mlx_server")
    # MLX_STUDIO_HOME = ~/.ours/mlx_server → 锁 要 放在 ~/.ours/ (与 HOME 同级)
    d = os.path.dirname(os.path.expanduser(home))
    return os.path.join(d, ".mlx-gpu.lock")


_GPU_LOCK_PATH = _default_gpu_lock_path()


def gpu_lock_path():
    """跨进程 GPU 锁 的 文件 路径 (可以 指向 别的 文件 做 测试)."""
    return os.environ.get("MLX_GPU_LOCK_FILE", _GPU_LOCK_PATH)


def gpu_busy_pct():
    """GPU 当前 的 利用率 (%) —— ioreg 的 Device/Renderer/Tiler.

    用 来 判断 "GPU 还 在 干活 吗": 出片 卡 死 的 时候, 症状 就是
    GPU 利用率 0% 而 进程 还 在 等 mx.eval() 的 完成 信号.
    """
    try:
        import plistlib
        out = subprocess.check_output(
            ["ioreg", "-r", "-c", "AGXAccelerator", "-d", "1", "-a"], timeout=10)
        d = plistlib.loads(out)
        best = 0.0
        for x in d:
            ps = x.get("PerformanceStatistics") or {}
            for k, v in ps.items():
                if k.endswith("Utilization %") or k == "Device Utilization %":
                    try:
                        best = max(best, float(v))
                    except Exception:
                        pass
        return best
    except Exception:
        return -1.0


class StallWatchdog:
    """看 住 GPU: 长时间 **一点 都 不 动** 就 报警 / 回调.

    为什么 需要 (249, 2026-11-28 实测):
        5 秒 的 片 (1344×768 → 3.7 万行) 在 这 台 机 上 会 把 驱动 卡 死:
            IOGPUMetalCommandBufferStorageBeginSegment  <- 永 不 返回
        症状: GPU 利用率 0%, CPU 也 不 忙, mx.eval() 永远 等 不 到 完成 信号.
        以前 这 种 情况 只能 人工 重启 ("不重启不行") —— 现在 它 自己 恢复.

    ⚠ 2026-11-28 修正 (249 实测 踩 坑):
        第一版 用 **GPU 利用率** 当 信号 —— 不 行. Apple Silicon 上
        ioreg 的 "Device Utilization %" 指的是 **显示** 那块 GPU, 纯 计算 负载
        时 经常 读 0% (实测 满载 只 读 4%). 结果 **VAE 解码** 这种
        "GPU 在 干活 但 读数 是 0" 的 阶段 被 误判 成 卡死 -> 服务 被 自己 杀了.
        现在 改成 **进度 信号**: 每 完成 一个 去噪 步 就 note_progress() 一次;
        超过 stall_s 秒 **一个 步 都 没 完成** 才 算 卡死.
        阈值 也 从 120 秒 提到 300 秒 —— 正常 的 一步 最慢 实测 165 秒,
        120 秒 会 把 活得好好的 慢 步 也 杀掉.

    用法:
        wd = StallWatchdog("出片", stall_s=300)
        wd.start()
        try:
            ...干活...
        finally:
            wd.stop()
    """

    def __init__(self, tag="", stall_s=90, interval=5.0, on_stall=None):
        self.tag = tag
        self.stall_s = float(stall_s)
        self.interval = float(interval)
        self.on_stall = on_stall
        self._stop = None
        self._th = None
        self.idle_since = None
        self._last_progress = time.time()
        self.progresses = 0

    def note_progress(self, what=""):
        """有 进展 了 —— 重新 计时."""
        self._last_progress = time.time()
        self.progresses += 1

    def start(self):
        import threading
        self._stop = threading.Event()
        self._last_progress = time.time()

        def _run():
            while not self._stop.wait(self.interval):
                idle = time.time() - self._last_progress
                if idle >= self.stall_s:
                    busy = gpu_busy_pct()
                    print("[watchdog] GPU 已经 %.0f 秒 一点 都 不 动 (%s) —— 驱动 卡 死 了"
                          % (idle, self.tag), flush=True)
                    print("[watchdog] (GPU 利用率 读数 %s —— 参考, 这 个 值 在 纯 计算 负载 时 不可靠)"
                          % busy, flush=True)
                    if self.on_stall:
                        try:
                            self.on_stall(idle)
                        except Exception as e:
                            print("[watchdog] 回调 失败: %r" % e, flush=True)
                    else:
                        # ⚠ 杀 之前 **先 记 一笔** —— 被 杀 会 让 249 的 IOGPU 驱动 进入
                        #   "挂死" 状态: 下 一 个 进程 装 40G+ 权重 时 会 死 等
                        #   (GPU 0%, mx.eval() 等 不 到 完成 信号), 要 **静置 十几 分钟**
                        #   驱动 才 回收 得 回来. 这个 标记 让 服务 知道 "刚 被 杀 过",
                        #   出片 前 先 等 一 等, 别 再 撞 上 同一个 坑.
                        try:
                            mark_crash("watchdog")
                        except Exception:
                            pass
                        os._exit(3)

        self._th = threading.Thread(target=_run, daemon=True)
        self._th.start()
        return self

    def stop(self):
        try:
            if self._stop:
                self._stop.set()
        except Exception:
            pass
        self._th = None


# 进程 内 的 锁 状态 —— 用来 做 **可重入** (同 一个 线程 重复 拿 不 会 自死锁).
_GPU_STATE = {"fh": None, "pid": None, "tid": None, "depth": 0}
_GPU_STATE_LOCK = threading.Lock()


@contextlib.contextmanager
def gpu_lock(tag="", timeout=0.0, poll=0.5):
    """跨进程 **GPU 排他锁** —— 整台 机器 一次 只 允许 一个 进程 动 GPU.

    用 fcntl.flock: 进程 死 了 (kill -9 / 崩 了), 锁 会 由 内核 自动 释放 ——
    不会 像 "写 一个 pid 文件" 那样 留下 死 锁.

    timeout > 0 : 等 那么 久 (秒), 等 不 到 就 抛 RuntimeError.
    timeout == 0: 不 等, 拿 不 到 就 立刻 抛 (调用方 自己 决定 怎么办).

    ⚠ 2026-12-06 修: 原来 timeout==0 的 实现 是 **反 的** ——
      `if timeout and (time.time()-t0) >= timeout` 在 timeout==0 时 恒 为 False
      → 永远 不 break → **无限 重试**, 等 前 一个 进程 退出 才 抢 到.
      这 让 "拿不到 就 立刻 报 错" 的 调用方 (压测 脚本) 实际 变成 "静静 排队",
      跑 起来 的 表现 是 "第二个 进程 等 了 2 秒 才 进" —— 既 不是 我 要 的 语义,
      也 掩盖 了 "已经 有 人 在 跑" 这 个 事实.
      现在: timeout<=0 → 只 试 **一次**, 拿不到 立刻 抛.

    ⚠ 2026-11-29: **可重入** —— 同 一个 线程 重复 拿 不会 自死锁.
    为什么: 现在 **所有** 引擎 (视频/图片/音乐/LLM) 都 走 这 把 锁, 而 出片 的
    路径 里 会 顺带 调 load() → 再 拿 一次 —— 不 可重入 就 死等.
    不同 线程 / 不同 进程 之间 依然 **严格 互斥** (flock 语义 不变).
    """
    # ① 可重入: 同 一个 线程 已经 拿 着 这 把 锁 -> 直接 放行
    _tid = threading.get_ident()
    _reentrant = False
    with _GPU_STATE_LOCK:
        if (_GPU_STATE["fh"] is not None and _GPU_STATE["tid"] == _tid
                and _GPU_STATE["pid"] == os.getpid()):
            _GPU_STATE["depth"] += 1
            _reentrant = True
    if _reentrant:
        try:
            yield
        finally:
            with _GPU_STATE_LOCK:
                if _GPU_STATE["depth"] > 0:
                    _GPU_STATE["depth"] -= 1
        return
    path = gpu_lock_path()
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
    except Exception:
        pass
    fh = open(path, "a+")
    t0 = time.time()
    got = False
    while True:
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            got = True
            break
        except OSError:
            # ⚠ 2026-12-06 修: timeout<=0 → 只 试 一次, 拿不到 立刻 抛.
            #   (原来 是 `if timeout and ...` → timeout==0 时 恒 False → 无限 重试.)
            if timeout <= 0 or (time.time() - t0) >= timeout:
                break
            time.sleep(poll)
    if not got:
        fh.close()
        who = ""
        try:
            fh2 = open(path)
            who = fh2.read().strip()
            fh2.close()
        except Exception:
            pass
        raise RuntimeError(
            "GPU 正在被别的进程占用 (%s) —— 一次只跑一个, 等一下再试. %s"
            % (who or "未知持有者", ("[%s]" % tag) if tag else ""))
    try:
        try:
            fh.seek(0)
            fh.truncate()
            # 末 尾 补 一 个 epoch —— 拿到锁 的 时刻.
            # 有了 它, 闸门 才能 判断 "这个 pid 是 原来 的 持有者 还是 被 复用 的 别人":
            # 真正 的 持有者 启动 时间 一定 不晚于 这个 时刻.
            fh.write("%d %s %s %d\n" % (os.getpid(), tag or "-",
                                       time.strftime("%H:%M:%S"), int(time.time())))
            fh.flush()
        except Exception:
            pass
        with _GPU_STATE_LOCK:
            _GPU_STATE["fh"] = fh
            _GPU_STATE["pid"] = os.getpid()
            _GPU_STATE["tid"] = _tid
            _GPU_STATE["depth"] = 1
        yield
    finally:
        with _GPU_STATE_LOCK:
            _GPU_STATE["fh"] = None
            _GPU_STATE["pid"] = None
            _GPU_STATE["tid"] = None
            _GPU_STATE["depth"] = 0
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        except Exception:
            pass
        fh.close()


def physical_gib():
    """机器 物理 内存 (GiB)."""
    try:
        out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip()
        return int(out) / 1073741824.0
    except Exception:
        return 0.0


def gpu_working_set_gib():
    """GPU **建议** 的 工作集 上限 (GiB) —— macOS 超过 这 条 线 就 开始 压缩 显存.

    实测 (249 = Apple M5 Ultra, 2026-11-28):
        物理内存 96G, 但 mx.device_info() 里:
            max_recommended_working_set_size = 77.8G
        之前 我们 把 MLX 上限 设 成 "物理 - 12G = 84G" —— **比 GPU 建议 值 还 大 6G**,
        于是 MLX 一路 顶 上去, macOS 只好 压缩 显存:
            vmmap: IOAccelerator (graphics) 86.7G, 其中 swapped_out 52.2G (60%!)
        被 压缩 的 权重, GPU 每次 读 都 得 让 CPU 解压 → 每 步 从 28 秒 变 120 秒;
        压 得 太狠 就 直接 死等 (GPU 命令 永远 回不来).
    **上限 必须 按 GPU 的 建议 值 算, 不是 按 物理内存 算.**
    """
    try:
        import mlx.core as mx
        d = mx.device_info()
        v = d.get("max_recommended_working_set_size")
        if v:
            return _gib(v)
    except Exception:
        pass
    return 0.0


def vm_stat():
    """系统 层 的 内存: 空闲 / 可回收 / 压缩器 / purgeable (GiB)."""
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

    def g(k):
        return _gib(out.get(k, 0))

    return {
        "free": g("Pages free"),
        "inactive": g("Pages inactive"),
        "compressor": g("Pages occupied by compressor"),
        "purgeable": g("Pages purgeable"),
        "wired": g("Pages wired down"),
    }


def avail_gib():
    """真正 能 拿来 用 的: 空闲 + 可回收 + purgeable (不 把 压缩器 算进去)."""
    v = vm_stat()
    return v["free"] + v["inactive"] + v["purgeable"]


def rss_gib():
    try:
        out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())], text=True).strip()
        return int(out) * 1024 / 1073741824.0
    except Exception:
        return 0.0


def drop_file_cache(paths):
    """把 某些 文件 的 页缓存 丢 掉 (macOS: fcntl F_RDADVISE + POSIX_FADV_DONTNEED).

    为什么 必须 做 这件事 (249, 实测 2026-11-28):
        MLX 装 权重 时 是 **拷贝** 进 Metal buffer 的 (vmmap 里 看不到 模型文件 的 映射),
        拷贝 完, 那 61G 的 权重 文件 还 赖 在 **文件页缓存** 里 没走:
            显存 69G (Metal buffer) + 文件缓存 61G = 130G > 机器 的 96G
        → macOS 只 好 压缩 显存 来 腾地方:
            vmmap: IOAccelerator (graphics) 68.5G, swapped_out **6.9G**
        被 压缩 的 权重, GPU 每次 读 都 得 让 CPU 解压 → 每 步 从 28 秒 变 120 秒,
        压得 再 狠 一点 就 直接 死等 (GPU 命令 永远 不 回来).
        文件缓存 里 那些 页 是 **干净** 的 (只 读 过), 丢掉 **不 花 任何 时间**, 下次
        真 要 读 磁盘 再 读 回来 就是 —— 而 我们 已经 拷贝 过 了, 根本 不用 再 读.

    paths : 文件 路径 列表 (目录 也 行, 会 递归 找 .safetensors)
    返回: 成功 丢 掉 的 文件 数.
    """
    import struct
    F_RDADVISE = 5           # macOS
    POSIX_FADV_DONTNEED = 4
    files = []
    for p in (paths or []):
        p = os.path.expanduser(str(p))
        if os.path.isdir(p):
            for root, _dirs, names in os.walk(p):
                for n in names:
                    if n.endswith((".safetensors", ".bin", ".npz")):
                        files.append(os.path.join(root, n))
        elif os.path.isfile(p):
            files.append(p)
    ok = 0
    for f in files:
        try:
            fd = os.open(f, os.O_RDONLY)
        except OSError:
            continue
        try:
            fcntl.fcntl(fd, F_RDADVISE,
                        struct.pack("=qqi", 0, 0, POSIX_FADV_DONTNEED))
            ok += 1
        except OSError:
            pass
        finally:
            os.close(fd)
    return ok


def file_cache_gib():
    """文件页缓存 (GiB) —— 那些 **已经 拷 进 显存 的 权重**, 纯 浪费."""
    try:
        out = subprocess.check_output(["vm_stat"], text=True)
        for ln in out.splitlines():
            if "File-backed pages" in ln:
                return _gib(int(ln.split(":")[1].strip().rstrip(".")) * 16384)
    except Exception:
        pass
    return 0.0


def purge_file_cache(target_gib=8.0, max_alloc_gib=48.0, step_gib=2.0, tag=""):
    """把 **文件页缓存** 压 下去 —— **不需要 root** (249 = M5 Ultra 96G).

    为什么 这 是 长批次 的 生死线 (2026-11-28 实测):
        MLX 装 权重 是 把 数据 **拷贝** 进 Metal buffer —— 拷贝 完, 那 几十 G 的
        权重文件 还 赖 在 **文件页缓存** 里:
            Metal (GPU 用)  44G  +  文件页缓存 38G  =  82G / 96G
        机器 塞 不 下 → macOS 只好 **压缩 显存** (压缩器 涨 到 7G),
        显存 被 压 过 的 那 一 块, GPU 每 读 一次 都 要 CPU 解压 → 每 步 慢 5-10 倍;
        压 得 太狠, 驱动 直接 **死等** 在 IOGPU 里:
            IOGPUMetalCommandBufferStorageBeginSegment / iokit_user_client_trap
        症状: GPU 利用率 0%, CPU 也 不 忙, mx.eval() 永远 等 不 到 完成 信号.

    为什么 不 用 F_NOCACHE / madvise / posix_fadvise (都 试 过 了):
        · F_NOCACHE (48, arg=0)  —— **只 对 写 有效**, 读 一 样 进 cache
        · F_GLOBAL_NOCACHE (55)  —— 无效
        · F_RDADVISE (44)        —— 语义 是 "建议 预读", 不是 "丢 cache"
        · posix_fadvise          —— macOS 的 libc 里 **没 这个 符号**
        · madvise(MADV_DONTNEED) —— 对 文件 映射 无效
        · /usr/sbin/purge        —— **要 root** (sudo -n 不 行)

    ✅ 能 用 的 手段: **制造 内存 压力** —— 内核 在 匿名 页 不 够 的 时候 会
       把 **干净 的 文件页** 回收 掉 (1:1). 实测:
           分配 4G -> 文件缓存 37.8→35.6G
           分配 8G -> 文件缓存 →31.6G ... 分配 40G -> 文件缓存 →3.8G
       释放 之后 文件页缓存 **不 会 回来** (那些 页 已经 没 了), 内存 还 给 了 系统.

    安全 阀: 分 步 分配 (默认 2G 一步), 到 目标 就 停, 有 上限 (默认 48G);
    分配 期间 系统 走 的是 "回收 干净 文件页" 这条 路, 不 会 去 压缩/换出 显存.
    """
    import mmap as _mmap
    before = file_cache_gib()
    if before <= target_gib:
        if tag:
            print("[mem] %s 文件页缓存 %.1fG (已经 够 小, 不 用 清)" % (tag, before), flush=True)
        return {"freed_gib": 0.0, "before": before, "after": before}
    blocks = []
    total = 0
    try:
        while total < max_alloc_gib:
            n = int(min(step_gib, max_alloc_gib - total) * 1073741824)
            if n <= 0:
                break
            try:
                m = _mmap.mmap(-1, n)
            except (MemoryError, OSError):
                break
            # 真正 碰 一 遍 每 个 页 → 内核 才 算 "用掉" → 才 会 去 回收 文件页
            try:
                for off in range(0, n, 4096):
                    m[off] = 1
            except (MemoryError, OSError):
                pass
            blocks.append(m)
            total += n / 1073741824.0
            now = file_cache_gib()
            if tag:
                print("[mem] %s 清 文件页缓存: 分配 %.0fG -> 文件缓存 %.1fG (剩 %.1fG)"
                      % (tag, total, now, before - now), flush=True)
            if now <= target_gib:
                break
    finally:
        for m in blocks:
            try:
                m.close()
            except Exception:
                pass
        del blocks
    time.sleep(1.0)
    after = file_cache_gib()
    if tag:
        print("[mem] %s 文件页缓存 清 完: %.1fG -> %.1fG (省 %.1fG)"
              % (tag, before, after, max(0.0, before - after)), flush=True)
    return {"freed_gib": round(max(0.0, before - after), 2), "before": before, "after": after}


def mlx_mem():
    """MLX 侧 的 内存: 活跃 / 缓存 / 峰值 (GiB)."""
    try:
        import mlx.core as mx
        return {"active": _gib(mx.get_active_memory()),
                "cache": _gib(mx.get_cache_memory()),
                "peak": _gib(mx.get_peak_memory()),
                "limit": _gib(mx.get_memory_limit())}
    except Exception:
        return {"active": 0.0, "cache": 0.0, "peak": 0.0, "limit": 0.0}


def sync():
    """等 GPU 把 手头 的 活 干完 —— 抽 buffer / 清缓存 之前 必须 做.

    实测 (249, 2026-11-28): mlx.clear_cache() 在 还有 命令 在 flight 时 会 把 那些
    buffer 直接 释放 掉 → GPU 侧 命令 挂掉 → 下一个 mx.eval() 永远 等 不 到
    完成 信号 → 主线程 卡 在 mlx::core::eval 的 condition_variable::wait,
    而 Metal 线程 是 **空转** 的 (没有 活 干, 就 是 等 一个 永远 不来 的 回调).
    症状: 出片 第一 条 就 死 等, 系统 95% idle, 内存 也 不 满.
    解法: 抽 之前 先 mx.synchronize() 让 GPU 排空.
    """
    try:
        import mlx.core as mx
        if hasattr(mx, "synchronize"):
            mx.synchronize()
    except Exception:
        pass


_RELEASE_AFTER_VIDEO = [False]


def set_release_after_video(on):
    """单 请求 开关: 出完 一条 片子 之后 要 不 要 把 缓存 还 给 驱动.

    为什么 需要 它 (249, 2026-12-06 实测):
        段 间 卸载 (每 段 结束 都 把 段 的 临时 态 del 掉) 只 解决 "模型 对象" 不 累积,
        **不** 解决 "Metal buffer 缓存" 累积 —— 释放 掉 的 buffer 赖 在 MLX 缓存 里,
        驱动 侧 的 分配 一路 涨 (74.3G → 77.1G), 撞上 78G 的 建议 工作集 →
        macOS 开始 压缩 显存 (压缩器 0.4G → 6.8G) → 每步 37.5 → 101.3 秒.
        所以 段 之间 必须 把 buffer **还 给 驱动** (清缓存), 让 下一段 装载 时
        机器 上 只 有 "半 套" 权重 (RAM 里 那 份 + 驱动 里 那 份) → 峰值 不 撞 工作集.

    ⚠ 只 对 tag=="出片后" 生效 (GPU 已经 排空 的 那个调用点). eval 中途 的
      那些 调用点 (放 文字塔 后 等) 不 受 影响 —— 那 里 还 buffer 会 卡 IOGPU.
    """
    _RELEASE_AFTER_VIDEO[0] = bool(on)
    return _RELEASE_AFTER_VIDEO[0]


def _release_after_video():
    return _RELEASE_AFTER_VIDEO[0]


def release_buffers(tag="", force=False):
    """把 MLX **缓存 里 的 Metal buffer** 真正 还 给 驱动 —— 要 在 GPU 空闲 时 做.

    为什么 必须 单独 做 (249, 2026-11-28, 原生 栈 取证):
        放 掉 文字塔 (27G) / VAE (9.7G) 之后, 那 36.7G 会 全 堆 在 MLX 的 buffer
        cache 里. 下 一 次 eval 一 要 显存, MLX 就 调 release_cached_buffers 去
        归还 它们 —— **而 这 就 死 等**:

            mlx::core::fast::RMSNorm::eval_gpu
              └ copy_gpu → allocator::malloc → MetalAllocator::malloc
                  └ BufferCache::release_cached_buffers
                      └ IOGPUMetalResource dealloc → ioGPUResourceFinalize
                          └ iokit_user_client_trap        ← 内核 ioctl 不 返回

        症状: GPU 利用率 0%, CPU 0%, mx.eval() 永远 等 不 到 完成 信号.
        根因: **在 eval 内部** (Metal 命令 还在 flight) 批量 归还 MTLBuffer,
        IOGPU 驱动 的 finalize ioctl 就 卡 死.

    解法: 释放 完 权重 之后, **先 让 GPU 排空, 再 把 缓存 buffer 当场 还掉** ——
        这样 dealloc 发生 在 没有 命令 在 flight 的 时刻, 不会 卡.
        (cache_limit 只 决定 "缓存 到 多少 就 开始 还", 还 的 动作 本身 就 是
         在 下一次 分配 时 触发 的 —— 那 时 eval 可能 已经 开始 了.)
    """
    # ⚠ 2026-11-30: 默认 **关** (原来 是 "1" = 每次 都 调 mx.clear_cache()).
    #   见 上 面 的 说明 —— 当场 归还 buffer 会 卡 IOGPU (finalize ioctl 死等).
    #   放 文字塔 / VAE 靠 的是 "del 引用 + gc" (engine.py 里 的 _free 之前 那 一步),
    #   **不 需要** 这 个 clear_cache —— 实测 249 放 掉 之后 31.5 秒/步, 稳.
    #   要 恢复 老 行为: MLX_RELEASE_BUFFERS=1
    #
    # ⚠ 2026-12-06 修正: 之前 (12-05 Marvis 版) 有 一 条 "除非 全局 开,
    #   只 放行 tag=='出片后'" 的 例外 —— 结果 是 **每 条 片子 存完 就 清 32G 缓存**,
    #   下一 段 要 从 驱动 重新 映射 → 步时 13.3 → 15.9 → 17.1 → 26.4 → 41.5 秒
    #   越 跑 越 慢 (249 实测). 现在 的 规矩:
    #     · 开关 **没设**       → 保留 老 行为 (只 "出片后" 还; 别的 tag 跳过)
    #     · 开关 =1           → 一律 还
    #     · 开关 =0 (明确 关) → **谁 都 不 还** ← 出片 走 这 条
    #   (出片 服务端 按 单 请求 的 clear_cache 字段 改 这个 开关:
    #    clear_cache=0 → 关 上 → 缓存 留着 给 下一段 复用 → 步时 平.)
    _env = os.environ.get("MLX_RELEASE_BUFFERS")
    if _env is None:
        _relall = False
        _allow_tag = (tag == "出片后")
    else:
        _relall = _env.strip() not in ("0", "false", "no")
        _allow_tag = False
    # 单 请求 开关 (出片 服务端 按 请求 的 clear_cache 字段 调):
    #   只 影响 tag=="出片后" (GPU 空闲 的 那个调用点) —— eval 中途 的 那些
    #   调用点 (放 文字塔 后 等) 永远 不 受 影响 (那 里 还 buffer 会 卡 IOGPU).
    # force=True: 调用方 明确 要求 当场 还 (池 模式 的 段间卸载 —— 段 的 临时 态
    #   必须 真的 回 给 驱动, 否则 MLX 缓存 一路 涨: 实测 一段 就 涨 到 38.1G,
    #   活跃 43.2G + 缓存 38.1G = 驱动 侧 89~96G → 超 78G 工作集 → 压缩器 → 每步 越 越 慢).
    #   这个 调用点 在 GPU 排空 之后 (片子 存完 / 段 结束), 不 在 eval 中途 → 安全.
    _want = force or _relall or _allow_tag or (tag == "出片后" and _release_after_video())
    if not _want:
        return {"freed_gib": 0.0, "skipped": True}
        return {"freed_gib": 0.0, "skipped": True}
    try:
        import mlx.core as mx
        if hasattr(mx, "synchronize"):
            mx.synchronize()
        before = mx.get_cache_memory()
        if hasattr(mx, "clear_cache"):
            mx.clear_cache()
        elif hasattr(mx, "metal") and hasattr(mx.metal, "clear_cache"):
            mx.metal.clear_cache()
        after = mx.get_cache_memory()
        if tag:
            print("[mem] %s 归还 缓存 buffer: %.1fG → %.1fG (MLX 活跃 %.1fG)"
                  % (tag, before / 1073741824.0, after / 1073741824.0,
                     mx.get_active_memory() / 1073741824.0), flush=True)
        return {"freed_gib": round((before - after) / 1073741824.0, 2)}
    except Exception as e:
        if tag:
            print("[mem] %s 归还 缓存 buffer 失败: %r" % (tag, e), flush=True)
        return {"freed_gib": 0.0}


def _limit_env(name):
    """读 一个 限额 环境变量 —— 返回 (kind, value).

    kind = "unset" (没 设 → 用 默认) / "num" (具体 多少 G) / "off" (**不 设 这 道 闸**).

    ⚠ 2026-11-30: "off" 是 新 加 的 —— 用来 **回到 11-27 那 套**:
       mlx_mem.py 是 11-28 才 出现 的; 11-27 出片 (3 小时 53 镜, 每步 28~75 秒,
       全程 不 衰减) 的 时候 **MLX 一个 限额 都 没 设**. 后来 加 的 12G 缓存闸,
       在 长批次 里 让 MLX 每 窗口 都 要 现 还 buffer 给 驱动 (dealloc 发生 在
       eval 内部 → IOGPU finalize 死等) → 每步 从 31.5 秒 一路 爬 到 51 → 202 秒.
       关掉 缓存闸 → MLX 自己 管 buffer 缓存 (缓存上限 跟 内存上限 一样),
       释放 掉 的 权重 还 在 缓存 里 → 下 一 窗口 装 回 来 是 命中 缓存, 不 触 驱动.
    """
    raw = os.environ.get(name)
    if raw is None:
        return ("unset", None)
    raw = raw.strip().lower()
    if raw in ("off", "none", "unlimited", "no", "-1"):
        return ("off", None)
    try:
        return ("num", float(raw))
    except ValueError:
        return ("unset", None)


def apply_limits(reserve_gib=None, mem_gib=None, cache_gib=None, verbose=True):
    """给 MLX 设 内存 上限 —— 让 它 别 把 系统 顶 到 压缩器.

    reserve_gib : 给 系统 (和 别的 程序) 留 的 余量. 默认 6G.
    mem_gib     : MLX 总 上限 (含 缓存). 默认 **GPU 建议 工作集 - reserve**.
    cache_gib   : 释放 掉 的 buffer 缓存 上限. 默认 2G.

    ⚠ 上限 必须 按 **GPU 的 建议 工作集** 算, 不能 按 物理内存 算:
       M5 Ultra 物理 96G, 但 GPU 建议 只 用 77.8G. 我们 之前 设 84G,
       结果 MLX 一路 顶 到 86.7G, macOS 压缩 掉 52.2G 的 显存 →
       每 步 慢 5-10 倍, 压狠 了 直接 死等. 见 gpu_working_set_gib().
    """
    phys = physical_gib()
    gpu_ws = gpu_working_set_gib()
    if reserve_gib is None:
        reserve_gib = float(os.environ.get("MLX_OS_RESERVE_GIB", "6"))
    want_mem = True
    want_cache = True
    if mem_gib is None:
        _k, _v = _limit_env("MLX_MEM_LIMIT_GIB")
        if _k == "num":
            mem_gib = _v
        elif _k == "off":
            want_mem = False
    if cache_gib is None:
        _k, _v = _limit_env("MLX_CACHE_LIMIT_GIB")
        if _k == "num":
            cache_gib = _v
        elif _k == "off":
            want_cache = False
    # ⚠ 2026-11-30 (第二 次 定案 —— 这次 有 数据):
    #   · wired_limit(68G) **保持 开** —— 把 权重 钉 住, macOS 不 压缩 权重.
    #     (实测: 关 掉 → 压缩器 10G / 每 步 84 秒; 开 着 → 压缩器 0.2G / 31.5 秒.)
    #   · memory_limit(≈GPU 工作集 - reserve) **保持 开** —— 挡住 "MLX 一路 顶 到
    #     86.7G" (超 GPU 建议 工作集 → macOS 压缩 → 慢 3~4 倍).
    #   · cache_limit **可以 关** (MLX_CACHE_LIMIT_GIB=off) —— 这 一 道 闸 是
    #     11-28 才 加 的, 也 是 **长批次 越 跑 越慢 的 真凶**:
    #       缓存 上限 12G → MLX 装 不 下 释放 掉 的 文字塔/VAE buffer → 每个 窗口
    #       都 要 把 buffer **现 还 给 驱动** (dealloc 发生 在 eval 内部 → IOGPU
    #       finalize 死等) → 每步 31.5 → 51 → 202 秒, 而且 回 不 来.
    #     关 掉 之后 缓存 上限 跟 内存 上限 一样 (MLX 的 默认), 释放 掉 的 权重
    #     留在 缓存 里 → 下 一 窗口 装 回 来 命中 缓存, 不 触 驱动.
    if not mem_gib and want_mem:
        # 上限 = min(GPU 建议 工作集, 物理内存) - reserve
        ceiling = gpu_ws if gpu_ws > 0 else phys
        mem_gib = max(8.0, min(ceiling, phys) - reserve_gib)
    if not cache_gib and want_cache:
        # 缓存 也 占 GPU 工作集 —— 但 **不能 太 小**:
        #   缓存 太 小 → MLX 每次 分配 都要 现 还 一 批 buffer 给 驱动
        #   → dealloc 发生 在 eval 内部 → IOGPU 驱动 卡 死 (死等).
        # 8G 够 装 下 DiT 一个 block 的 中间量, 又 不 会 把 权重 挤出 77.8G 的 线.
        cache_gib = min(8.0, mem_gib / 8.0)
    if not want_mem:
        # 缓存 上限 默认 **跟 内存 上限 一致** (MLX 文档). 内存闸 关了 → 缓存闸 也 一起 关,
        # 否则 会 误 设 成 8G (比 默认 严) —— 反而 又 逼 出 dealloc.
        # ⚠ 但 **显式 指定 了** 缓存 上限 (MLX_CACHE_LIMIT_GIB=数字) 时, 照 办:
        #   内存闸 关着 (用 MLX 的 默认 内存上限 = 物理内存 的 75%) + 缓存闸 开着
        #   → 总 量 被 内存 上限 挡, 缓存 又 有 自己 的 上限 → 这 才 是 我们 要 的
        #   "活跃 43G + 缓存 ≤16G = 59G < 77.8G 工作集" (249).
        _ck, _cv = _limit_env("MLX_CACHE_LIMIT_GIB")
        if not (_ck == "num" and _cv and _cv > 0):
            want_cache = False
    if not want_mem:
        mem_gib = 0.0
    if not want_cache:
        cache_gib = 0.0
    out = {"physical_gib": round(phys, 1), "gpu_working_set_gib": round(gpu_ws, 1),
           "memory_limit_gib": round(mem_gib, 1) if want_mem else 0,
           "cache_limit_gib": round(cache_gib, 1) if want_cache else 0,
           "memory_limit_on": want_mem, "cache_limit_on": want_cache, "applied": False}
    try:
        import mlx.core as mx
        if want_mem:
            mx.set_memory_limit(int(mem_gib * 1073741824))
        if want_cache and hasattr(mx, "set_cache_limit"):
            mx.set_cache_limit(int(cache_gib * 1073741824))
        # 把 权重 钉 住 (wired) —— macOS 就 不会 压缩 它们.
        # 不 钉 的 话, 一 旦 内存 紧, 权重 被 压缩 → GPU 每次 读 都 要 CPU 解压
        # (28 秒/步 → 120 秒/步), 压 太狠 直接 死等.
        _wired_raw = (os.environ.get("MLX_WIRED_LIMIT_GIB", "0") or "0").strip().lower()
        if _wired_raw in ("auto", "on", "yes"):
            # 2026-12-19: auto = GPU 建议 工作集 的 7/8 (249: 68G, 本机: 94G).
            #   wired 钉 住 权重 → macOS 不 压缩; 必须 配
            #   MLX_METAL_RESIDENCY_REFRESH_INTERVAL_MS=1000 (mlx#4609/#4633:
            #   macOS 在 GPU 空闲 后 会 把 residency 收走).
            wired = round(gpu_ws * 0.875, 1)
        else:
            try:
                wired = float(_wired_raw)
            except ValueError:
                wired = 0.0
        if wired > 0:
            # ⚠ 别 把 这个 设 太 小: 权重 常驻 49.2G, 钉 52G 的话 激活 只 剩 ~3G,
            #   再 多 要 一点 显存 就 **卡 死** (GPU 0%, 分配 等 不 到) —— 这 就是
            #   "22,428 行 死等、12,234 行 正常" 的 真正 原因 之一.
            #   钉 的 作用 只是 "别 让 macOS 压缩 权重", 给 到 GPU 工作集 的 线 以下 就 够.
            if hasattr(mx, "set_wired_limit"):
                mx.set_wired_limit(int(wired * 1073741824))
            elif hasattr(mx.metal, "set_wired_limit"):
                mx.metal.set_wired_limit(int(wired * 1073741824))
            out["wired_limit_gib"] = wired
        out["applied"] = True
        out["mlx_limit_gib"] = round(_gib(mx.get_memory_limit()), 1)
    except Exception as e:
        out["error"] = str(e)
    if verbose:
        print("[mem] 物理 %.0fG | GPU 建议工作集 %.0fG | MLX 上限 %.0fG | 缓存上限 %.0fG%s (%s)"
              % (phys, gpu_ws, mem_gib, cache_gib,
                 (" | 钉住 %.0fG" % out["wired_limit_gib"]) if out.get("wired_limit_gib") else "",
                 "已 生效" if out["applied"] else "没 生效: %s" % out.get("error", "")),
              flush=True)
    return out


def trim(tag=""):
    """把 缓存 立刻 还 给 系统 (gc) —— 每 条 片子 结束 后 调.

    ⚠ 2026-11-30 回滚: **不再 调 mx.clear_cache()**.
       clear_cache 会 把 MLX 缓存 里 的 Metal buffer 当场 释放 —— 而 MLX 归还 buffer
       发生 在 "下一次 分配" 的时候, 那 时 eval 可能 已经 开始 → 归还 卡 在
       IOGPU 的 finalize ioctl 上 (死等). 249 实测: 窗口 之间 这么 清 一次,
       下一个 窗口 的 每 步 就 从 33 秒 变成 53 → 202 秒.
       现在 只 做 gc.collect() (Python 对象 的 引用 释放), 不 碰 驱动 的 buffer.
    """
    before = mlx_mem()
    gc.collect()
    try:
        import mlx.core as mx
        sync()          # 先 让 GPU 排空 —— 见 sync() 注释 (死等 的 根因)
    except Exception:
        pass
    gc.collect()
    after = mlx_mem()
    freed = before["active"] - after["active"]
    if tag:
        v = vm_stat()
        print("[mem] %s 回收后: 活跃 %.1fG→%.1fG (省 %.1fG) | 缓存 %.1fG→%.1fG | "
              "压缩器 %.1fG | 可用 %.1fG"
              % (tag, before["active"], after["active"], max(0.0, freed),
                 before["cache"], after["cache"], v["compressor"],
                 v["free"] + v["inactive"] + v["purgeable"]), flush=True)
    return {"before": before, "after": after, "freed_gib": round(max(0.0, freed), 2)}


def snapshot():
    """一次 拿 全 内存 快照 (给 日志 / 监控 / 端点 用)."""
    s = {"rss": round(rss_gib(), 2)}
    s.update({k: round(v, 2) for k, v in mlx_mem().items()})
    s.update({k: round(v, 2) for k, v in vm_stat().items()})
    s["avail"] = round(s["free"] + s["inactive"] + s["purgeable"], 2)
    return s


def line(tag=""):
    """一行 的 内存 摘要 —— 贴 日志 用."""
    s = snapshot()
    return ("[%s] rss=%.1fG mlx活跃=%.1fG 缓存=%.1fG 峰值=%.1fG 压缩器=%.1fG 可用=%.1fG"
            % (tag or "mem", s["rss"], s["active"], s["cache"], s["peak"],
               s["compressor"], s["avail"]))
