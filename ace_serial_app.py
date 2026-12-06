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
import importlib.util
import os
import sys


def _load_mlx_mem():
    """按 **明确 的 文件路径** 加载 mlx_mem —— **不 把 它 的 目录 塞进 sys.path**.

    ⚠ 为什么 不能 直接 `sys.path.insert(0, mlx_server)`:
        mlx_server 目录 里 有 一个 空 的 `kernels/` (还有 outputs/ tools/ ui/ vendor/ …).
        Python 会 把 这些 空 目录 当成 PEP 420 的 **namespace package** —— 于是
        `import kernels` 成功, `import outputs` 成功, …… 谁 都 可能 冒充 一个
        真正 的 第三方 包. ACE 恰好 就 因为 这个 误判 了 flash-attn3 (见 下).
        所以 这里 用 importlib **按 文件** 加载, 目录 不进 sys.path.
    """
    here = os.path.dirname(os.path.abspath(__file__))
    cands = []
    env_home = os.environ.get("MLX_STUDIO_HOME")
    if env_home:
        cands.append(os.path.join(env_home, "mlx_mem.py"))
    cands += [
        os.path.join(here, "mlx_mem.py"),
        os.path.join(here, "mlx_studio", "mlx_mem.py"),
        os.path.join(os.path.expanduser("~"), ".ours", "mlx_server", "mlx_mem.py"),
    ]
    for path in cands:
        if not os.path.isfile(path):
            continue
        try:
            spec = importlib.util.spec_from_file_location("mlx_mem", path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            sys.modules["mlx_mem"] = mod
            return mod
        except Exception:
            continue
    raise ImportError("找不到 mlx_mem.py (试过: %s)" % ", ".join(cands))


try:
    mlx_mem = _load_mlx_mem()
except Exception as _e:  # pragma: no cover
    # 拿不到 锁 模块 → ** refuse 起** —— 宁可 不 出歌, 也 不要 "无锁 的 出歌".
    sys.stderr.write(
        "[ace-serial] 导入 mlx_mem 失败: %r —— "
        "全局 串行 锁 不可用, 拒绝 起 服务 (串行 是 硬 要求)\n" % (_e,))
    raise SystemExit(2)

from acestep.api_server import app  # noqa: E402  (ACE 自己 的 app)
from acestep.handler import AceStepHandler  # noqa: E402
from acestep.llm_inference import LLMHandler  # noqa: E402


# =============================================================================
# flash-attn3 的 误判 (2026-12-06) —— 本机 出歌 全 挂 的 根因
# =============================================================================
# 现象: 每首歌 都 报
#     RuntimeError: Music generation failed: ❌ Error generating from formatted
#     prompt: '`kernels-community/flash-attn3` is not a valid attention
#     implementation registered in the `AttentionInterface`'
#
# 因果链 (每 一 环 都 要 凑齐 才 炸):
#   ① ACE 判断 "flash-attn3 可用" 只 看 **`import kernels` 能不能 成功**
#      (acestep/handler.py:215 / acestep/llm_inference.py:197).
#   ② 但 Python 里, **任何 空 目录** 放 在 sys.path 上, 都 会 被 当成 PEP 420 的
#      **namespace package** —— `import kernels` 照样 成功 (只是 __file__ 是 None).
#   ③ 这个 空 目录 是 `~/.ours/mlx_server/kernels` (2026-11-05 建, 两台机 都 有).
#      今天 我 为了 让 ACE 也 参与 全局 串行锁, 把 `~/.ours/mlx_server` 加进了
#      ACE 的 PYTHONPATH —— 于是 ③ 恰好 露 出来, 撞上 ①.
#   ④ ACE 于是 让 transformers 用 `kernels-community/flash-attn3`; 但 transformers
#      5.13 只 在 **真的 kernels 包** 装好 时 才 注册 这个 名字 → 加载 时 不报,
#      **生成 时 才 炸** (所以 表现 是 "能 装 上, 但 出不来 歌").
#
# 修法: 不 改 厂商 源码 (更新 会 被 冲掉), 在 包装层 把 选型 纠正:
#   · flash-attn 系 (flash_attn / flash-attn3 / FA4) 只有 **真 CUDA 机器** 有意义
#     → 本机 (mps/cpu) 直接 别 选;
#   · 就算 在 CUDA 机器 上, 也 要 用 transformers 自己 的 `is_kernels_available()`
#     (它 检查 版本 区间 0.15.2 <= v < 0.16.0, 并且 **已经 正确 识别** 了
#     "namespace package 冒充" 的 情况 —— transformers/utils/import_utils.py:76)
#     才 敢 选.

def _pick_attn_impl(self):
    """选 attention 实现 —— 比 厂商 的 版本 更 保守, 但 更 正确."""
    try:
        import torch
        _cuda = torch.cuda.is_available()
        _xpu = (getattr(torch, "xpu", None) is not None
                and torch.xpu.is_available())
        if not (_cuda or _xpu):
            # 本机 / CPU 机: flash-attn 系 全 都 用不了.
            return "sdpa"
    except Exception:
        pass

    # CUDA 机器: flash-attn3 要 **真 kernels 包** (且 版本 兼容) 才 有意义.
    try:
        from transformers.utils.import_utils import is_kernels_available
        if is_kernels_available():
            return "kernels-community/flash-attn3"
    except Exception:
        pass

    try:
        import flash_attn  # noqa: F401
        return "flash_attention_2"
    except ImportError:
        pass

    return "sdpa"


for _cls in (AceStepHandler, LLMHandler):
    _cls.get_best_attn_implementation = _pick_attn_impl

sys.stderr.write("[ace-serial] attention 实现 选型 已 纠正 "
                 "(非 CUDA 机器 走 sdpa, 不再 误选 kernels-community/flash-attn3)\n")
sys.stderr.flush()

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

