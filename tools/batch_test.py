#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""batch_test.py —— 批量 出片 + 内存 采样 (验证 长批次 的 内存 压力 治理).

在 出片 机 上 跑:
    python tools/batch_test.py --clips 4 --sec 5 --steps 8 --width 1344 --height 768

做 的 事:
    1. 往 /v1/video/batch 交 一 个 清单 (N 条, 每 条 一个 首帧)
    2. 每 秒 采 一次 内核 进程 的 RSS + 系统 压缩器 / 空闲
    3. 每 条 结束 打印: 耗时 / 每步 耗时 / 打包 行数 / 内存 快照
"""
import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request


def vm():
    out = {}
    try:
        o = subprocess.check_output(["vm_stat"], text=True)
        for ln in o.splitlines():
            if ":" in ln:
                k, v = ln.split(":", 1)
                try:
                    out[k.strip()] = int(v.strip().rstrip(".")) * 16384 / 1073741824.0
                except Exception:
                    pass
    except Exception:
        pass
    return out


def server_pid():
    try:
        o = subprocess.check_output(["pgrep", "-f", "server.py --port"], text=True).split()
        return int(o[0]) if o else 0
    except Exception:
        return 0


def rss(pid):
    try:
        o = subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)], text=True).strip()
        return int(o) * 1024 / 1073741824.0
    except Exception:
        return 0.0


def post(url, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode())


def get(url):
    with urllib.request.urlopen(url, timeout=60) as r:
        return json.loads(r.read().decode())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=11251)
    ap.add_argument("--clips", type=int, default=4)
    ap.add_argument("--sec", type=float, default=5)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--width", type=int, default=1344)
    ap.add_argument("--height", type=int, default=768)
    ap.add_argument("--img-dir", default="")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    base = "http://127.0.0.1:%d" % args.port
    root = os.path.expanduser("~/Documents/MLX Studio 输出/图片")
    img_dir = args.img_dir or root
    imgs = sorted([os.path.join(img_dir, f) for f in os.listdir(img_dir)
                   if f.lower().endswith((".png", ".jpg", ".jpeg"))])[:args.clips]
    if not imgs:
        print("[test] 没有 图 可以 用")
        return
    items = [{"prompt": "a cinematic shot of a street at dusk, slow camera push in",
              "first": p} for p in imgs]
    print("[test] 提交 %d 条 (%s)" % (len(items), ", ".join(os.path.basename(p) for p in imgs)))
    r = post(base + "/v1/video/batch", {"items": items, "seconds": args.sec,
                                        "steps": args.steps, "width": args.width,
                                        "height": args.height})
    job = r.get("job_id")
    print("[test] job_id=%s" % job)

    pid = server_pid()
    samples = []
    t0 = time.time()
    last_done = 0
    while True:
        time.sleep(1)
        v = vm()
        s = {"t": round(time.time() - t0, 1), "rss": round(rss(pid), 2),
             "compressor": round(v.get("Pages occupied by compressor", 0), 2),
             "free": round(v.get("Pages free", 0), 2),
             "inactive": round(v.get("Pages inactive", 0), 2)}
        samples.append(s)
        try:
            st = get(base + "/v1/video/batch?id=" + job)
        except Exception:
            continue
        done = st.get("done", 0)
        if done != last_done:
            last_done = done
            print("[test] %d/%d 完成 | rss=%.1fG 压缩器=%.1fG 空闲=%.1fG"
                  % (done, st.get("total", 0), s["rss"], s["compressor"], s["free"]))
        if st.get("status") in ("succeeded", "failed"):
            print("[test] 批次 %s | 用时 %.0f 秒" % (st.get("status"), time.time() - t0))
            for ln in st.get("log", []):
                print("      %s" % ln)
            for it in st.get("items", []):
                print("      #%d ok=%s %s 秒 %s" % (it.get("idx"), it.get("ok"),
                                                     it.get("sec"), it.get("error") or ""))
            break
        if time.time() - t0 > 3600:
            print("[test] 超时")
            break
    if args.out:
        with open(args.out, "w") as fh:
            json.dump({"samples": samples}, fh)
        print("[test] 采样 写 到 %s" % args.out)
    peak = max((s["rss"] for s in samples), default=0)
    peak_c = max((s["compressor"] for s in samples), default=0)
    print("[test] 峰值: RSS %.1fG | 压缩器 %.1fG" % (peak, peak_c))


if __name__ == "__main__":
    main()
