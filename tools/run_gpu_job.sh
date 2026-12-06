#!/bin/bash
# 起 一个 GPU 活儿 —— **串行 闸门 + 自己 管 PID**.
#
# ⚠ 为什么 不 再 用 `launchctl submit` (2026-12-06 内核 panic 的 直接 原因):
#     launchctl submit 起 的 job 归 launchd 管, 它 会 **自动 重启** (KeepAlive),
#     而且 submit **不 检查 有没有 人 已经 在 跑** —— 于是:
#         08:51  com.test.pool4 被 launchd 自动 重启
#         08:54  pooltestlocal2
#         09:00  pooltestlocal3
#     三个 python 各 吃 71~75 GB → 221 GB 压 128 GB → 压缩器 打满 →
#     fseventsd 抢不到 CPU → watchdog 93 秒 无 check-in → 内核 panic.
#     老板 的 要求 是 "所有 事 都 必须 串行" —— 这 就 是 强制 它 的 工具.
#
# 用法:
#     tools/run_gpu_job.sh <日志文件> <要跑 的 命令...>
#     tools/run_gpu_job.sh stop <pid 文件>
#
# 行为:
#     ① 先 过 闸门 (tools/gpu_gate.py) —— 有 人 占着 GPU 就 **拒绝 起** (不 排队).
#     ② 用 setsid + nohup 起, **不 交给 launchd** → 崩 了 也 不会 被 自动 重启.
#     ③ PID 写 进 <日志文件>.pid → 随时 能 停.
#
# 环境变量:
#     GPU_GATE_WAIT_S  等 锁 多少 秒 (默认 0 = 有 人 在 跑 就 立刻 拒绝)
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${GPU_PYTHON:-python3}"

# 锁 路径 要 和 真正 的 服务 一致 —— 服务 的 env.sh 里 有 MLX_STUDIO_HOME.
if [ -f "$HOME/.ours/mlx_server/env.sh" ]; then
    # shellcheck disable=SC1091
    set -a; . "$HOME/.ours/mlx_server/env.sh"; set +a
fi

stop_job() {
    local pf="$1"
    [ -f "$pf" ] || { echo "没有 pid 文件: $pf"; exit 1; }
    local pid; pid="$(cat "$pf" 2>/dev/null | tr -d '[:space:]')"
    if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
        kill -TERM "$pid" 2>/dev/null
        for _ in $(seq 1 20); do
            kill -0 "$pid" 2>/dev/null || break
            sleep 0.5
        done
        kill -0 "$pid" 2>/dev/null && kill -KILL "$pid" 2>/dev/null
        echo "已 停 (pid=$pid)"
    else
        echo "进程 已经 不 在 了 (pid=$pid)"
    fi
    rm -f "$pf"
}

if [ "${1:-}" = "stop" ]; then
    stop_job "${2:?用法: run_gpu_job.sh stop <pid 文件>}"
    exit 0
fi

LOG="${1:?用法: run_gpu_job.sh <日志文件> <命令...>}"
shift
[ "$#" -ge 1 ] || { echo "缺 命令"; exit 2; }

mkdir -p "$(dirname "$LOG")"
PF="$LOG.pid"

# ① 闸门
WAIT="${GPU_GATE_WAIT_S:-0}"
echo "=== 闸门: 等 最多 $WAIT 秒 ==="
if ! "$PY" "$ROOT/tools/gpu_gate.py" --wait "$WAIT"; then
    echo "!!! 拒绝 起 —— 串行 是 硬 要求. 等 上面 的 跑完 再 来." >&2
    exit 1
fi

# ② 起 —— **不 归 launchd 管** (所以 崩 了 也 不会 被 自动 重启 成 第 二 个).
#    macOS 没有 setsid → 用 Python 的 start_new_session=True (新 会话, 脱离 终端).
export _GPU_JOB_LOG="$LOG"
PID="$("$PY" - "$@" <<'PYEOF'
import os, subprocess, sys
log = os.environ["_GPU_JOB_LOG"]
with open(log, "ab") as f:
    p = subprocess.Popen(sys.argv[1:], stdout=f, stderr=subprocess.STDOUT,
                         stdin=subprocess.DEVNULL, start_new_session=True,
                         close_fds=True)
print(p.pid)
PYEOF
)"
echo "$PID" >"$PF"
echo "=== 已 起: pid=$PID | 日志: $LOG | pid 文件: $PF"
echo "=== 停 它: tools/run_gpu_job.sh stop $PF"

# ③ 顺手 报 一下 谁 在 吃 内存 (万一 又 有人 想 一次 起 好几个)
sleep 1
"$PY" "$ROOT/tools/gpu_gate.py" --wait 0 || true
