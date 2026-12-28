# -*- coding: utf-8 -*-
"""内存归因探针 —— 回答 "MLX 缓存 45G 到底是谁吃的".

同一个服务进程, 依次发 三个 尺寸 不同 的 请求, 每个 结束 后 读 服务端 打 的
"[mem] 出片后 回收后: 活跃 X | 缓存 Y | 压缩器 Z | 可用 W".
(服务端 每条 结束 会 把 缓存 还 给 系统 —— MLX_RELEASE_BUFFERS=1 —— 所以
 每次 读到的 缓存 = **那一条 请求 自己** 的 工作集, 不是 历史累计.)

用法: python3 mem_attr_probe.py
"""
import base64
import json
import os
import subprocess
import sys
import time

API = os.environ.get("MLX_API", "http://127.0.0.1:11251")
LOG = "/Users/feng/.ours/mlx_studio/out.log"
PNG = ("/Users/feng/Library/Application Support/com.tencent.mac.marvis/MarvisData/User/"
       "oAN1i2V9Xr_kIQ0lwsd2kJrlfFpg/workspace/conv_1e6c55990ab649f08bcd7e8d42188b40/"
       "output/pilot_v31/shot_008.png")

CASES = [
    # (宽, 高, 帧数, 步数, 备注)
    (512, 384, 39, 4, "小: 2443 行"),
    (1344, 704, 30, 8, "中: v31 配置, 11227 行"),
    (1344, 768, 39, 8, "大: 12-01 配置, 14689 行"),
]


def server_mem(n=1):
    out = subprocess.run(["tail", "-60", LOG], capture_output=True, text=True).stdout
    lines = [l for l in out.splitlines() if "出片后 回收后" in l]
    return lines[-n:] if lines else ["(没读到 服务端 内存 行)"]


def run_case(w, h, nf, steps, seed):
    b64 = base64.b64encode(open(PNG, "rb").read()).decode()
    body = {"model": "h3-4bit",
            "prompt": "a glass of water on a wooden table, slow dolly in, cinematic",
            "first_frame_image": b64, "num_frames": nf, "steps": steps,
            "seed": seed, "width": w, "height": h, "sound": False}
    reqf = "/tmp/_attr_req.json"
    respf = "/tmp/_attr_resp.json"
    with open(reqf, "w") as f:
        f.write(json.dumps(body))
    cmd = ["/usr/bin/curl", "-sS", "-m", "3000", "-H", "Content-Type: application/json",
           "--data-binary", "@" + reqf, API + "/v1/video/generations",
           "-o", respf, "-w", "%{http_code}"]
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True)
    el = time.time() - t0
    code = (p.stdout or "").strip()
    try:
        d = json.load(open(respf))
    except Exception:
        d = {}
    ok = bool(d.get("url"))
    print("=" * 70, flush=True)
    print("[%dx%d %d帧 %d步] http=%s 耗时=%.0f 秒 (%.1f 秒/步) %s"
          % (w, h, nf, steps, code, el, el / steps, "OK" if ok else "FAIL"), flush=True)
    for l in server_mem(1):
        print("    服务端: %s" % l.strip(), flush=True)
    return ok


if __name__ == "__main__":
    print("=== 内存 归因 探针 ===", flush=True)
    for i, (w, h, nf, st, note) in enumerate(CASES):
        print("\n>>> 用例 %d: %dx%d, %d 帧, %d 步  (%s)" % (i + 1, w, h, nf, st, note), flush=True)
        run_case(w, h, nf, st, 700 + i)
    print("\n=== 完 ===", flush=True)
