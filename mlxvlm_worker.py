#!/usr/bin/env python3
"""多模态 大模型 的 独立 进程 —— 用 **补丁 版 mlx-vlm** (带 inkling2 / qwen4_moe).

为什么 单独 一个 进程:
    主 服务 的 venv 里 装 的 是 mlx-vlm 0.7.12 (出图/出片 的 H3 文字塔 要 用 它, 不能 动).
    上游 的 新 架构 (Qwen4-35B-A3B 的 qwen4_moe、Inkling-2-Mini 的 inkling2_loop) 在 0.8.x 才 有,
    所以 把 上游 新增 的 模型目录 + 必要的 公共模块 嫁接 成 一 份 补丁 包
    (~/.ours/mlx_vlm_new/mlx_vlm), 放 到 **子进程** 里 用 —— 主 服务 一 行 代码 都 不用 改.

协议 (一行 一个 JSON):
    <- {"cmd":"load","path":"/path/to/model"}   -> {"ok":true}
    <- {"cmd":"gen","prompt":"...","max_tokens":256} -> {"text":"..."}
"""

import json
import os
import sys
import time

def _real_home() -> str:
    """真实 用户 的 home —— 沙箱 里 $HOME 是 假 的, expanduser 会 指 到 沙箱 home."""
    try:
        import pwd

        return pwd.getpwuid(os.getuid()).pw_dir
    except Exception:
        home = os.path.expanduser("~")
        return home if os.path.isdir(os.path.join(home, ".ours")) else "/Users/feng"


PKG = os.environ.get("MLXVLM_PKG", os.path.join(_real_home(), ".ours", "mlx_vlm_new"))
if PKG not in sys.path:
    sys.path.insert(0, PKG)

MODEL = None
PROCESSOR = None


def load_model(path: str):
    global MODEL, PROCESSOR
    from mlx_vlm.utils import load

    t0 = time.time()
    MODEL, PROCESSOR = load(path)
    print("[mlxvlm] 装好 %s (%.1fs)" % (path, time.time() - t0), file=sys.stderr, flush=True)


def generate(prompt: str, max_tokens: int = 256, temp: float = 0.6) -> str:
    from mlx_vlm import generate as vlm_generate

    out = vlm_generate(MODEL, PROCESSOR, prompt, max_tokens=max_tokens, verbose=False)
    if isinstance(out, (list, tuple)):
        text = out[0].get("text", "") if isinstance(out[0], dict) else str(out[0])
    elif isinstance(out, dict):
        text = out.get("text", "")
    else:
        text = str(out)
    return text


def main() -> int:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except Exception:
            continue
        cmd = req.get("cmd")
        try:
            if cmd == "load":
                load_model(req["path"])
                reply = {"ok": True}
            elif cmd == "gen":
                reply = {"ok": True, "text": generate(
                    req.get("prompt", ""), int(req.get("max_tokens", 256)),
                    float(req.get("temp", 0.6)))}
            elif cmd == "ping":
                reply = {"ok": True, "loaded": MODEL is not None}
            else:
                reply = {"ok": False, "error": "unknown cmd"}
        except Exception as exc:  # noqa: BLE001
            reply = {"ok": False, "error": "%s: %s" % (type(exc).__name__, exc)}
        sys.stdout.write(json.dumps(reply, ensure_ascii=False) + "\n")
        sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
