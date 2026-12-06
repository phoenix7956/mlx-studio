#!/usr/bin/env python3
"""release_buffers 的 开关 逻辑 自测 (不 真 的 清 缓存).

背景 (249, 2026-12-06 实测): 12-05 那 版 mlx_mem.py 里 有 一 条
"除非 全局 开, 只 放行 tag=='出片后'" 的 例外 → **每 条 片子 存完 就 清 32G 缓存**
→ 下一段 从 驱动 重新 映射 → 步时 13.3 → 15.9 → 17.1 → 26.4 → 41.5 秒.
规矩 (12-06 修正):
    开关 没设       → 老 行为 (只 "出片后" 还)
    开关 =1        → 一律 还
    开关 =0 (明确) → 谁 都 不 还   ← 出片 走 这 条
"""
import os
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import mlx_mem  # noqa: E402


def _fake_mx(cleared):
    pkg = types.ModuleType("mlx")
    pkg.__path__ = []          # 让 import mlx.core 走 sys.modules
    mx = types.ModuleType("mlx.core")
    mx.get_cache_memory = lambda: 100 * 1073741824
    mx.get_active_memory = lambda: 38 * 1073741824
    mx.synchronize = lambda: None

    def _clear():
        cleared.append(True)

    mx.clear_cache = _clear
    sys.modules["mlx"] = pkg
    sys.modules["mlx.core"] = mx
    return mx


def case(env, tag, flag=False):
    cleared = []
    _fake_mx(cleared)
    if env is None:
        os.environ.pop("MLX_RELEASE_BUFFERS", None)
    else:
        os.environ["MLX_RELEASE_BUFFERS"] = env
    mlx_mem.set_release_after_video(flag)
    r = mlx_mem.release_buffers(tag)
    did = bool(cleared)
    print("  env=%-6s tag=%-8s flag=%-5s → 清了缓存=%-5s 返回=%s"
          % ("没设" if env is None else env, tag, flag, did, r))
    return did


def main():
    print("release_buffers 开关 逻辑:")
    ok = True
    # 1) 开关 =0 (明确 关) → 就算 tag 是 "出片后" 也 **不** 清 ← 12-06 新规矩
    ok &= case("0", "出片后") is False
    # 2) 开关 =1 → 一律 清
    ok &= case("1", "出片后") is True
    ok &= case("1", "任意") is True
    # 3) 开关 没设 → 老 行为: 只 "出片后" 清
    ok &= case(None, "出片后") is True
    ok &= case(None, "卸 一段 后") is False
    # 4) 单 请求 开关 (出片 服务端 用): 只 影响 tag=="出片后"
    ok &= case("0", "出片后", flag=True) is True
    ok &= case("0", "卸 一段 后", flag=True) is False
    print("结果:", "全过" if ok else "有 失败")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
