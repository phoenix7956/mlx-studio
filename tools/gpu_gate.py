"""**GPU 任务 启动 闸门** —— 起 任何 GPU 活儿 之前 先 过 这 一 道.

为什么 需要 它 (2026-12-06 09:14 内核 panic 的 直接 教训):
    老板 的 硬 要求 是 "所有 事 都 必须 串行, 不能 并行". 这 条 要求 之前 只
    活在 我们 的 记性 里, 没有 任何 强制 手段. 于是 12-06 上午:
        08:15  launchctl submit -l pooltestlocal   (旧 测试)
        08:22  launchctl submit -l pooltestlocal2  (没 等 旧的 跑完)
        09:00  launchctl submit -l pooltestlocal3  (又 起 一个)
    外加 一个 KeepAlive 的 com.test.pool4 被 launchd 在 08:51 自动 重启.
    四个 python 各 吃 71~75 GB, 合计 221 GB 压 128 GB 的 机器 →
    压缩器 段位 100% 打满 → fseventsd 抢不到 CPU → watchdogd 93 秒 无 check-in
    → 内核 panic, 09:15:13 重启.

这把 闸门 拦 两种 东西:
    ① 持锁 的 进程 (flock)             —— 守 规矩 的 那 些
    ② 没 拿锁 却 吃 几十 GB 的 野进程   —— 12-06 真正 杀 死 机器 的 是 这 种
    ③ launchd 里 还 挂 着 的 GPU job    —— KeepAlive 被 重启 的 那 次

用法 (起 GPU 活儿 之前):
    python3 tools/gpu_gate.py              # 只 检查, 打印 现状
    python3 tools/gpu_gate.py --wait 600   # 等 最多 600 秒, 等 到 就 返回 0
    python3 tools/gpu_gate.py --wait 600 && <真正 要 跑 的 命令>

退出码:
    0 = 没人 占着 GPU, 可以 起
    1 = 有 人 在 跑 (且 没 等 到)
    2 = 参数 错误
"""
import argparse
import fcntl
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import mlx_mem


# 单 进程 RSS 超过 这个 值 就 算 "野进程" (12-06 那 四个 都 是 71~75 GB).
# ⚠ 阈值 不能 太 低: 机器 上 常驻 的 服务 (ACE 出歌 引擎 空闲 时 也 占 十几 G)
#   不是 "野进程" —— 阈值 低 会 让 闸门 永远 说 "忙", 久而久之 就 没人 相信 它.
#   30 GB: 一个 进程 就 占 掉 这 台 机器 的 四分之一 → 它 跑 的 时候 别 的 别 起.
HOG_GIB = float(os.environ.get("MLX_GATE_HOG_GIB", "30"))
# 服务 进程 是 常驻 的 (权重 常 在 内存 里), 空闲 时 不 占 锁 —— 不 算 野进程.
SERVER_HINTS = ("mlx_server/server.py", "com.ours.mlxstudio",
                "ace_serial_app", "acestep.api_server")
# launchd job 名 里 出现 这些 词 → 认定 是 GPU 作业.
GPU_JOB_KEYS = ("pool", "test_segment", "gpu", "bench", "comfy", "sustain",
                 "render_worker", "video_gen")


def _ps(args):
    try:
        return subprocess.check_output(["/bin/ps"] + args, text=True,
                                      stderr=subprocess.DEVNULL, timeout=10)
    except Exception:
        return ""


def _proc_start_epoch(pid):
    """进程 的 启动 时刻 (epoch 秒) —— 用来 判断 pid 有没有 被 复用."""
    out = _ps(["-o", "lstart=", "-p", str(pid)])
    if not out.strip():
        return None
    try:
        return time.mktime(time.strptime(out.strip(), "%a %b %d %H:%M:%S %Y"))
    except Exception:
        return None


def _proc_is_zombie(pid):
    """僵尸 进程 (Z) —— 已经 退出 了, 只是 还没 被 父进程 收尸.

    ⚠ os.kill(pid, 0) 对 僵尸 **仍然 成功** —— 所以 光靠 它 判断 "还 活着"
    会 出 大 错: 持锁 的 进程 已经 退出 (锁 已经 释放), 但 父进程 还没 wait
    → 闸门 永远 认为 "还 在 跑" → 死 等. 12-06 测试 时 就 撞 上 过 这个.
    """
    out = _ps(["-o", "stat=", "-p", str(pid)]).strip()
    return out.startswith("Z")


def who_holds():
    """谁 占着 GPU 锁 —— 返回 dict 或 None."""
    path = mlx_mem.gpu_lock_path()
    try:
        with open(path) as f:
            txt = f.read().strip()
    except Exception:
        return None
    if not txt:
        return None
    parts = txt.split()
    pid = int(parts[0]) if parts and parts[0].isdigit() else 0
    tag = parts[1] if len(parts) > 1 else "-"
    when = parts[2] if len(parts) > 2 else "-"
    epoch = 0.0
    if len(parts) > 3:
        try:
            epoch = float(parts[3])
        except ValueError:
            epoch = 0.0
    # 持锁 的 进程 还 活着 吗 —— 死了 说明 是 残留
    alive = False
    reused = False
    if pid:
        try:
            os.kill(pid, 0)
            alive = True
        except OSError:
            alive = False
        if alive and _proc_is_zombie(pid):
            alive = False
        if alive and epoch:
            # pid 可能 被 复用: 真正 的 持有者 启动 时间 一定 **不晚于** 写锁 时刻.
            st = _proc_start_epoch(pid)
            if st is not None and st > epoch + 1:
                alive = False
                reused = True
    return {"pid": pid, "tag": tag, "when": when, "alive": alive, "reused": reused}


def lock_held():
    """GPU 锁 现在 是否 被 别人 持有 (flock 探测, 权威 判据).

    判定 方式: 用 一个 **独立 的 fd** 去 flock 试 一下 (LOCK_EX|LOCK_NB).
    - 拿 到 → 没 人 持锁 (试 完 立刻 放掉).
    - 拿不到 → 有 人 持锁.
    注意: 不 走 gpu_lock() —— 它 是 generator-based contextmanager,
    手动 __enter__ 而 不 走 __exit__ 会 让 generator 悬着, 顺带 漏 掉 fd.
    """
    path = mlx_mem.gpu_lock_path()
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
    except Exception:
        pass
    try:
        fh = open(path, "a+")
    except Exception:
        return False
    try:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        return False
    except OSError:
        return True
    finally:
        try:
            fh.close()
        except Exception:
            pass


def clean_stale(holder):
    """残留 锁 (持有者 已经 死 了) —— 清 掉 它, 免得 每次 都 报警."""
    if not holder or holder["alive"]:
        return False
    path = mlx_mem.gpu_lock_path()
    try:
        with open(path, "r+") as f:
            f.seek(0)
            f.truncate()
    except Exception:
        return False
    return True


def hogs():
    """吃 内存 的 野进程 —— [(pid, gib, cmd)]."""
    out = _ps(["-axo", "pid=,rss=,args="])
    me = os.getpid()
    hits = []
    for line in out.splitlines():
        parts = line.strip().split(None, 2)
        if len(parts) < 3:
            continue
        try:
            pid = int(parts[0])
            rss_kb = int(parts[1])
        except ValueError:
            continue
        if pid == me:
            continue
        cmd = parts[2]
        if any(h in cmd for h in SERVER_HINTS):
            continue  # 常驻 服务, 空闲 时 不 占 锁
        gib = rss_kb / 1048576.0
        if gib >= HOG_GIB:
            hits.append((pid, gib, cmd))
    hits.sort(key=lambda x: -x[1])
    return hits


def list_gpu_jobs():
    """launchd 里 正在 跑 的 GPU 相关 job (压测 / 出片 / 跑批).

    ⚠ 只 认 **真正 会 吃 GPU** 的 作业 名 —— 之前 宽 泛 地 匹配 "mlx"/"ours",
    结果 把 ssh 隧道、渲染 队列 守护进程 也 当成 GPU 作业, 闸门 永远 说 "忙",
    久而久之 就 没人 相信 它 了.
    现在 的 判据: ① job **正在 跑** (PID 不是 "-") ② 名字 命中 GPU 关键词.
    """
    try:
        out = subprocess.check_output(["launchctl", "list"], text=True,
                                      stderr=subprocess.DEVNULL, timeout=10)
    except Exception:
        return []
    hits = []
    for line in out.splitlines():
        parts = line.split()
        if len(parts) < 3:
            continue
        pid, label = parts[0], parts[2]
        if pid == "-":
            continue  # 没 在 跑
        low = label.lower()
        if low.startswith("com.apple."):
            continue
        if "com.ours.mlxstudio" in low:
            continue  # 主 服务 是 常驻 的, 不 算
        if any(k in low for k in GPU_JOB_KEYS):
            hits.append(line.strip())
    return hits


def survey():
    """一次性 采集 现状 —— 返回 (busy, 说明 行 们)."""
    lines = []
    busy = False

    # ⚠ 顺序 很 重要: **flock 是 权威**, 锁 文件 里 的 内容 只是 "给人 看 的".
    #   之前 先 看 内容 再 看 flock, 结果 持锁 进程 退出 后 (锁 已 释放) 内容
    #   还 在 → 永远 判 成 "忙" → 死 等. 现在 反过来.
    held = lock_held()
    holder = who_holds()
    if held:
        busy = True
        if holder and holder["alive"]:
            lines.append("GPU 锁 被 占: pid=%s 用途=%s 起于=%s"
                         % (holder["pid"], holder["tag"], holder["when"]))
        else:
            lines.append("GPU 锁 拿不到 —— 有 别的 进程 正 持有 (或 正在 抢)")
    elif holder:
        # 锁 已经 没人 持 了 → 文件 里 的 内容 是 残留 → 清 掉
        clean_stale(holder)
        lines.append("GPU 锁 有 残留 (pid=%s 已 死) —— 已 清 掉" % holder["pid"])

    jobs = list_gpu_jobs()
    if jobs:
        busy = True
        lines.append("launchd 里 还有 GPU job:")
        for j in jobs:
            lines.append("    %s" % j)

    for pid, gib, cmd in hogs():
        busy = True
        # 显示 尾部 (脚本 路径 在 后面) —— 头部 是 解释器 路径, 没 用
        tail = cmd[-110:] if len(cmd) > 110 else cmd
        lines.append("野进程 吃 内存: pid=%s %.1f GB  %s" % (pid, gib, tail))

    return busy, lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wait", type=float, default=0,
                    help="最多 等 多少 秒 让 别 人 跑完 (0 = 不 等, 立刻 判)")
    args = ap.parse_args()
    if args.wait < 0:
        print("--wait 不能 为 负", file=sys.stderr)
        return 2

    deadline = time.time() + args.wait
    last = None
    heartbeat = 0.0
    while True:
        busy, lines = survey()
        blob = "\n".join(lines)
        now = time.time()
        if blob != last:
            for ln in lines:
                print(ln, flush=True)
            last = blob
            heartbeat = now
        elif now - heartbeat >= 30:
            print("还 在 等 (还 剩 %.0f 秒) ..." % max(0, deadline - now), flush=True)
            heartbeat = now
        if not busy:
            print("GPU 空闲 —— 可以 起 (串行: 一次 只 一个)", flush=True)
            return 0
        if now >= deadline:
            print("拒绝 起 第 二 个 GPU 进程 —— 串行 是 硬 要求. 等 上面 的 跑完 再 来.",
                  file=sys.stderr)
            return 1
        time.sleep(1.0)


if __name__ == "__main__":
    sys.exit(main())
