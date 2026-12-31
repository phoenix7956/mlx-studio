#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ACE Music V1 Flash engine bridge for MLX Studio.

Same JSON-lines protocol as acestep_mlx.engine_service / minimax_music3_service:
    stdin  {"id":.., "cmd":"generate", "prompt":"..", "options":{..}}
    stdout {"event":"ready"|"phase"|"done"|"error", ..}

The model runs through the official `acemusic` CLI's resident service
(MLX backend, 4-bit language model). This file only translates the protocol.
"""
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone

_PROTO_FD = os.dup(1)
os.dup2(2, 1)

ACEMUSIC = os.environ.get("ACEMUSIC_BIN") or os.path.expanduser("~/.local/bin/acemusic")
OUT_DIR = os.environ.get("ACEMUSIC_SONGS") or os.path.expanduser("~/.ours/acemusic-songs")


def emit(**kw):
    try:
        os.write(_PROTO_FD, (json.dumps(kw, ensure_ascii=False) + "\n").encode("utf-8"))
    except Exception:
        pass


def _run(args, timeout=1800):
    return subprocess.run([ACEMUSIC] + args, capture_output=True, text=True, timeout=timeout)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    t0 = time.time()
    try:
        p = _run(["service", "start"], timeout=900)
        if p.returncode != 0:
            msg = (p.stderr or p.stdout or "").strip()[-500:]
            emit(event="error", message="acemusic service start failed: %s" % msg)
            return
    except Exception as e:
        emit(event="error", message="acemusic service start error: %s" % e)
        return
    load_s = time.time() - t0
    emit(event="ready", load_s=round(load_s, 1))
    print("[acemusic-bridge] ready, load_s=%.1f" % load_s, file=sys.stderr, flush=True)

    stopped = False
    try:
        for line in sys.stdin:
            line = (line or "").strip()
            if not line:
                continue
            try:
                req = json.loads(line)
            except Exception:
                continue
            cmd = req.get("cmd")
            if cmd == "shutdown":
                break
            if cmd != "generate":
                continue

            rid = req.get("id") or ""
            prompt = (req.get("prompt") or "").strip()
            opts = req.get("options") or {}
            try:
                dur = float(opts.get("duration") or 60.0)
            except Exception:
                dur = 60.0
            dur = max(1.0, min(600.0, dur))
            lyrics = (opts.get("lyrics") or "").strip()
            instrumental = opts.get("vocals") is False
            seed = opts.get("seed")

            # 每 首 歌 一个 子目录 (跟 ACE-Step / Music3 一个 样) ——
            #   ① 广场 「引擎产出」 只 扫 子目录 (扁平 的 扫 不到);
            #   ② song.json 跟 mp3 放 一起, 输出目录 靠 它 复制 元信息.
            _rid = rid or str(int(time.time() * 1000))
            _dir = os.path.join(OUT_DIR, time.strftime("%Y%m%d-%H%M%S") + "-" + _rid[:8])
            try:
                os.makedirs(_dir, exist_ok=True)
            except Exception:
                pass
            out = os.path.join(_dir, "%s.mp3" % _rid)
            args = ["run", prompt, "--duration", str(dur), "--json", "-o", out, "-q"]
            if lyrics and not instrumental:
                args += ["--lyrics", lyrics]
            if seed is not None:
                args += ["--seed", str(int(seed))]

            emit(event="phase", id=rid, phase="render")
            t1 = time.time()
            try:
                p = _run(args, timeout=1800)
            except Exception as e:
                emit(event="error", id=rid, message="acemusic run error: %s" % e)
                continue
            if p.returncode != 0:
                msg = (p.stderr or p.stdout or "").strip()[-500:]
                emit(event="error", id=rid, message="acemusic run failed: %s" % msg)
                continue
            try:
                j = json.loads(p.stdout.strip())
            except Exception as e:
                emit(event="error", id=rid, message="acemusic json parse error: %s" % e)
                continue

            f = j.get("file") or out
            if not os.path.isfile(f):
                emit(event="error", id=rid, message="acemusic produced no file: %s" % f)
                continue
            # 写 song.json —— 别的 引擎 都 写 (ACE-Step / Music3).
            #   不 写 的 话: 输出目录 里 的 副本 没 元信息 (广场 里 没 提示词 / 没法 复刻).
            try:
                _plan = j.get("plan") or {}
                _meta = {
                    "prompt": prompt,
                    "lyrics": lyrics,
                    "instrumental": bool(instrumental),
                    "duration": float(j.get("seconds") or dur),
                    "seed": seed if seed is not None else j.get("seed"),
                    "engine": "ace-music-v1-flash",
                    # 引擎 自己 写 的 plan —— caption 是 它 把 歌词/提示词 消化 后 的
                    #   结果 (人声 标注 有没有 被 读懂, 看 caption 就 知道).
                    "caption": _plan.get("caption") or "",
                    "bpm": _plan.get("bpm"),
                    "keyscale": _plan.get("keyscale"),
                    "language": _plan.get("language"),
                    "timesignature": _plan.get("timesignature"),
                    "lm_model": j.get("lm_model") or j.get("model") or "acemusic",
                    "dit_model": j.get("dit_model") or "acemusic",
                    "format": "mp3",
                    "audio": os.path.basename(f),
                    "created": datetime.now(timezone.utc).isoformat(),
                    "render_s": round(time.time() - t1, 1),
                }
                _jp = os.path.join(os.path.dirname(f), "song.json")
                with open(_jp, "w", encoding="utf-8") as _fh:
                    json.dump(_meta, _fh, ensure_ascii=False, indent=2)
            except Exception:
                pass
            emit(event="done", id=rid,
                 song={"dir": os.path.dirname(f), "audio": os.path.basename(f),
                       "duration": j.get("seconds") or dur,
                       "engine": "ace-music-v1-flash",
                       "render_s": round(time.time() - t1, 1),
                       "seed": j.get("seed")})
    finally:
        if not stopped:
            try:
                _run(["service", "stop"], timeout=120)
            except Exception:
                pass


if __name__ == "__main__":
    main()
