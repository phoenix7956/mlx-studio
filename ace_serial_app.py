"""**ACE-Step 出歌 服务 的 串行 包装层** —— 让 它 也 参与 全局 GPU 排他锁.

为什么 需要 它 (2026-12-06):
    老板 的 硬 要求 是 "所有 事 都 必须 串行, 不能 并行". 但 出歌 走 的 是
    **另一个 独立 的 服务** (ACE-Step, :7861, 常驻 ~23G 显存) —— 它 自己 不 认识
    那把 跨进程 flock 锁. 于是:
        · 服务端 的 出片 (占 40~70G) 和 ACE 的 出歌 (占 23G) **可以 同时 跑**
        · 谁 都 没 错 —— 因为 串行 这 条 要求 在 线上 **没有 强制 手段**
    12-06 09:14 那 次 内核 panic (四个 压测 进程 并行 吃 221G) 就是 这 类 问题
    的 极端 版本. 这 一 层 是 把 出歌 也 拉进 同一 把 锁.

怎么 做到 不 改 厂商 源码:
    ACE 是 第三方 项目 (~/Applications/ace-step/repo-v15), 直接 改 它 的 文件
    会在 下次 更新 时 被 冲掉. 所以 这里 用 **包装**: import 它 的 app, 把
    两个 真正 吃 GPU 的 方法 包 上 锁, 再 把 app 交给 uvicorn.
        AceStepHandler.initialize_service  ← 装 权重 (23G, 头 一 首歌 时)
        AceStepHandler.generate_music     ← 真正 的 推理
    plist 里 把 `uvicorn acestep.api_server:app` 改成 `uvicorn ace_serial_app:app`.

⚠ 死锁 注意 (很 重要):
    **服务端 的 出歌 路由 不能 再 拿 这把 锁** —— 服务端 拿 着 锁 等 ACE 出歌,
    ACE 又 要 等 这把 锁 → 死等. 所以 两边 **只能 有 一边 拿**:
        · ACE 侧 拿 (就 是 这个 文件) → 直接 打 :7861 的 客户端 也 被 管住
        · 服务端 **不** 拿 (server.py 里 的 `_gpu_serial("音乐")` 已 去掉)
"""
import os
import sys

# mlx_mem 在 ~/.ours/mlx_server (跟 server.py 放 一起); 也 允许 从 仓库 直接 跑.
_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (_HERE, os.path.join(_HERE, "mlx_studio")):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

try:
    import mlx_mem
except Exception as _e:  # pragma: no cover
    # 拿不到 锁 模块 → ** refuse 起** —— 宁可 不 出歌, 也 不要 "无锁 的 出歌".
    sys.stderr.write(
        "[ace-serial] 导入 mlx_mem 失败: %r —— "
        "全局 串行 锁 不可用, 拒绝 起 服务 (串行 是 硬 要求)\n" % (_e,))
    raise SystemExit(2)

from acestep.api_server import app  # noqa: E402  (ACE 自己 的 app)
from acestep.handler import AceStepHandler  # noqa: E402

# 等 锁 的 上限: 出片 可能 跑 很 久 (一 镜 几十分钟), 出歌 等 这么久 合理.
WAIT_S = float(os.environ.get("MLX_GATE_WAIT_S", "3600"))


def _locked(name, fn):
    def _w(self, *a, **kw):
        with mlx_mem.gpu_lock(name, timeout=WAIT_S):
            return fn(self, *a, **kw)
    _w.__name__ = getattr(fn, "__name__", name)
    _w.__doc__ = getattr(fn, "__doc__", None)
    return _w


_orig_init = AceStepHandler.initialize_service
_orig_gen = AceStepHandler.generate_music
AceStepHandler.initialize_service = _locked("出歌-装模型", _orig_init)
AceStepHandler.generate_music = _locked("出歌", _orig_gen)

sys.stderr.write(
    "[ace-serial] 全局 GPU 串行 锁 已 接入 (锁文件: %s, 等锁 上限 %.0f 秒)\n"
    % (mlx_mem.gpu_lock_path(), WAIT_S))
sys.stderr.flush()

