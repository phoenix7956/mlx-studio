#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成 接口 的 统一 约定 —— 出歌 / 出图 / 出视频.

三个 模态 走 同一 套 形状, 这样 脚本 / Agent / MCP 都 只 用 记 一 种:

    POST <endpoint>
    {
      "prompt":     "必填 —— 要 生成 什么",
      "model":      "可选 —— 模型 id (不填 = 当前 挂载 的)",
      "seed":       0,      # 可选, 0 = 随机
      "steps":      0,      # 可选, 0 = 引擎 默认
      ...模态 特有 的 参数 (见 MODALITY_PARAMS)
    }

    →
    {
      "ok":        true,
      "modality":  "music" | "image" | "video",
      "engine":    "mlx-ours" | ...,
      "model":     "ours/ace-step-v15-turbo-mlx-17b",
      "sec":       12.34,        # 渲染 用时 (秒)
      "data":      [ {...} ],    # 产物 (OpenAI 形状: url / b64_json)
      "applied":   { ... },      # 实际 生效 的 参数 (回显, 便于 复现)
      # 音乐 额外 有:
      "duration":         215.0,
      "duration_reason":  "7 段 · 47 行 · 359 字 · 按 68 BPM"
    }

模态 参数:
  music: lyrics, title, duration_seconds ("auto" = 按 歌词 + BPM 算),
         bpm, keyscale, timesignature, vocal_type, vocal_language,
         instrumental, structure, structure_seconds{intro,inst,outro}
  image: size ("1344x768"), n
  video: seconds | duration_seconds, fps, first_frame, last_frame

端点:
  音乐   POST /v1/music/generate            (Studio 自家, 参数 最全)
         POST /v1/audio/music-generations    (OpenAI 形状 的 别名)
  出图   POST /v1/images/generations
  出片   POST /v1/video/generations
"""

MODALITY_PARAMS = {
    "music": ("lyrics", "title", "duration_seconds", "bpm", "keyscale",
              "timesignature", "vocal_type", "vocal_language", "instrumental",
              "structure", "structure_seconds"),
    "image": ("size", "n", "negative_prompt"),
    "video": ("seconds", "duration_seconds", "fps", "first_frame", "last_frame"),
}


def envelope(modality, engine="", model="", sec=None, data=None, applied=None, **extra):
    """统一 的 返回 形状 (出歌 / 出图 / 出片 都 用 它)."""
    out = {"ok": True, "modality": modality}
    if engine:
        out["engine"] = engine
    if model:
        out["model"] = model
    if sec is not None:
        try:
            out["sec"] = round(float(sec), 2)
        except (TypeError, ValueError):
            pass
    out["data"] = list(data or [])
    if applied:
        out["applied"] = applied
    out.update(extra)
    return out


def common(body):
    """三个 模态 共用 的 参数 (prompt / model / seed / steps …)."""
    b = body or {}
    out = {"prompt": (b.get("prompt") or "").strip()}
    for k in ("model", "negative_prompt"):
        v = b.get(k)
        if v:
            out[k] = v
    for k in ("seed", "steps", "n"):
        v = b.get(k)
        if isinstance(v, (int, float)) and v:
            out[k] = int(v)
    return out


def modality_params(modality, body):
    """模态 特有 的 参数 —— 只 回显 真正 用上 的 (0/空 不 回显)."""
    b = body or {}
    out = {}
    for k in MODALITY_PARAMS.get(modality, ()):
        v = b.get(k)
        if v in (None, "", 0, False):
            continue
        out[k] = v
    return out
