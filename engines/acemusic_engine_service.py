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

            out = os.path.join(OUT_DIR, "%s.mp3" % (rid or int(time.time() * 1000)))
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
