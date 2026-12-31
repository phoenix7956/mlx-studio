#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""music_workbench.py — 出歌工作台 的 后端 (并 进 我们 自研 内核).

原来 这个 能力 住在 独立的 桌面端 (MC 出歌工作台, tkinter). 现在 整 个 并 进
MLX Studio, 服务端 提供 三 组 端点, 前端 一 个 「音乐」 页 全 接管:

  本地 出歌   POST /v1/music/generate   —— 走 MLX (ACE-Step Turbo), 秒 级 出 歌
  广场          GET  /v1/music/square     —— 我们 自己 模型 出 的 歌
  作品库      GET  /v1/music/works      —— 本地 成品
  批量 出歌   POST /v1/music/batch      —— 清单 批量, 后台 跑

出歌 引擎 有 两 级:
  1) MLX  (首选) —— 闭源 mlx-serve 的 acestep 架构 (Zig/MLX 原生 重实现),
     30 秒 歌 ≈ 12 秒, 60 秒 带 词 ≈ 4 秒. 快 60 倍.
  2) ACE-Step :7861 (兜底) —— 本机 PyTorch CPU 那 套, 慢 (14 分钟/首),
     但 支持 5Hz LM 的 CoT 编曲. MLX 挂 了 才 走 它.

所有 端点 都 免 登录 —— 全部 走 本机 引擎, 不 连 任何 云端.
"""
import json
import os
import random
import re
import shutil
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

import outputs

HERE = os.path.dirname(os.path.abspath(__file__))

# ===== 人声 (男声 / 女声 / 对唱 …) 和 人声 语言 =====
#   两个 引擎 的 情况 不 一样:
#     · MiniMax Music3 —— 只 看 「提示词」 一 条 文字, **没有** 单独 的 人声 参数
#     · ACE-Step       —— 有 vocal_language 参数, 但 **没有** 性别 参数
#   所以 人声 描述 统一 写进 提示词 (两边 都 认), 语言 另外 照样 传给 ACE.
VOCAL_DESCRIPTORS = {
    "female": "female vocal",
    "male": "male vocal",
    # 对唱 —— 有 哪 几 个 人 在 唱, 引擎 写 的 描述 不 一样:
    "duet": "male and female duet vocals",        # 默认: 男 + 女
    "duet_mf": "male and female duet vocals",
    "duet_ff": "two female voices singing in unison",
    "duet_mm": "two male voices singing in unison",
    "child": "childlike vocal",
    "choir": "choir vocals",
}
LANG_DESCRIPTORS = {
    "zh": "Mandarin vocals", "yue": "Cantonese vocals", "en": "English vocals",
    "ja": "Japanese vocals", "ko": "Korean vocals", "es": "Spanish vocals",
    "fr": "French vocals", "de": "German vocals", "it": "Italian vocals",
    "pt": "Portuguese vocals", "ru": "Russian vocals", "ar": "Arabic vocals",
    "hi": "Hindi vocals", "th": "Thai vocals", "vi": "Vietnamese vocals",
    "tr": "Turkish vocals", "pl": "Polish vocals", "nl": "Dutch vocals",
    "sv": "Swedish vocals", "id": "Indonesian vocals",
}


def vocal_prompt_bits(vocal_type=None, vocal_language=None):
    """人声 类型 + 人声 语言 -> 提示词 里 要 补 的 那 几句 (没有 就 返回 空)."""
    bits = []
    t = (vocal_type or "").strip().lower()
    if t in VOCAL_DESCRIPTORS:
        bits.append(VOCAL_DESCRIPTORS[t])
    lang = (vocal_language or "").strip().lower()
    if lang and lang not in ("unknown", "auto", "follow"):
        d = LANG_DESCRIPTORS.get(lang)
        if d:
            bits.append(d)
    return bits


# —— 段落 标签 解析 ——
#   用户 的 标签 是 最准 的 规格: 「[Verse1｜男声 粤语]」= 这段 男声 唱 粤语.
#   但 标签 里 的 中文 会 被 当成 **歌词内容** 一起 编码 —— 唱出来 就是 普通话 口音
#   (粤语/国语 混着 来), 段落 结构 也 被 破坏 (「｜」 根本 不是 结构词).
#   所以 标签 要 **翻译** 而不是 直接 丢给 引擎:
#     · 结构 词 留 ASCII (Verse1/Chorus...)      -> 引擎 认 结构
#     · 人声/语言 拎出来 -> 提示词 里 的 「人声计划」 -> 提示词 才是 DiT 真正 吃 的 条件.
# 引擎 认 的 段落 词表 (上游 openrouter_adapter 的 marker 列表 + 它 自己的 示例
# "[Verse 1] / [Chorus] / [Bridge] / [Intro] / [Outro] / [Pre-Chorus 1] / [Hook 1] / [Refrain] / [Instrumental]").
# 用户 写 的 是 "[Pre1]" 这种 —— 引擎 不认, 会被 当成 普通 歌词 唱 出来.
_STRUCT_ALIAS = {
    # 英文 (大小写 不敏感)
    "verse": "Verse", "verses": "Verse", "v": "Verse",
    "prechorus": "Pre-Chorus", "pre": "Pre-Chorus",
    "chorus": "Chorus", "c": "Chorus",
    "hook": "Hook", "refrain": "Refrain",
    "bridge": "Bridge", "intro": "Intro", "outro": "Outro", "ending": "Outro",
    "instrumental": "Instrumental", "inst": "Instrumental", "interlude": "Instrumental",
    "break": "Break", "drop": "Drop", "rap": "Rap", "solo": "Solo",
    # 中文 别名
    "主歌": "Verse", "第一段": "Verse", "副歌": "Chorus", "高潮": "Chorus",
    "前奏": "Intro", "序奏": "Intro", "尾奏": "Outro", "尾声": "Outro",
    "结尾": "Outro", "桥段": "Bridge", "间奏": "Instrumental", "器乐": "Instrumental",
    "过渡": "Break", "念白": "Rap", "说唱": "Rap", "独唱": "Verse",
    "合唱": "Chorus", "和声": "Chorus",
}
_VOICE_ZH = {
    "男声": "male vocal", "女声": "female vocal",
    "双人": "male and female duet vocals", "对唱": "male and female duet vocals",
    "男女": "male and female duet vocals",
    "和声": "male and female duet vocals", "合唱": "choir vocals",
    "轻哼": "humming vocal", "哼唱": "humming vocal",
    "粤语": "Cantonese vocals", "国语": "Mandarin vocals", "普通话": "Mandarin vocals",
    "英文": "English vocals", "英语": "English vocals",
    "日语": "Japanese vocals", "韩语": "Korean vocals",
}
# 唱法/音色 细节 —— 也 可以 写 在 标签 的 ｜ 后面, 会 一并 进 提示词.
_VOICE_STYLE_ZH = {
    "低沉": "deep low-register vocal", "沙哑": "raspy vocal", "气声": "breathy vocal",
    "温柔": "soft gentle vocal", "清亮": "clear bright vocal", "空灵": "airy ethereal vocal",
    "磁性": "magnetic husky vocal", "高八度": "higher-register vocal",
    "低八度": "lower-register vocal", "真假声": "falsetto vocal",
    "耳语": "whispered vocal", "呢喃": "murmured vocal", "呐喊": "shouting vocal",
    "转音": "vibrato singing", "渐强": "building vocal intensity",
    "收声": "fading vocal", "怒唱": "furious intense vocal",
    "吟唱": "chanting vocal", "说唱": "rap vocal", "清唱": "a cappella vocal",
}
_LANG_OF = {"粤语": "yue", "国语": "zh", "普通话": "zh", "英文": "en",
            "英语": "en", "日语": "ja", "韩语": "ko"}
_TAG_RE = re.compile(r"^\s*\[([^\]]{1,60})\]\s*$")


def _canon_section(tag):
    """标签 -> 引擎 认 的 写法 ('[Verse 1]'); 认 不出 就 原样 返回 (去掉 非 ASCII)."""
    raw = tag.strip()
    # ⚠ 剥 掉 标注 部分 —— 带 ｜的 标签 ([Verse 2｜男声 粤语]) 里
    #   ｜后面 那 半 是 人声 标注 (调用方 另外 拎 走 了), 不是 段落名.
    #   不 剥 的 话 「男声 粤语」会 粘 进 段落名 -> 引擎 认 不 出 这 段 结构.
    raw = re.split(r"[｜|丨]", raw)[0].strip()
    m = re.search(r"^(.*?)[\s_-]*(\d{1,2})$", raw)
    base = (m.group(1) if m else raw).strip()
    num = m.group(2) if m else ""
    key = re.sub(r"[\s_\-]+", "", base).lower()
    canon = _STRUCT_ALIAS.get(key)
    if canon is None:
        canon = _STRUCT_ALIAS.get(base.lower())
    if canon is None:
        # 认 不出 的 标签: 只 留 ASCII, 别 让 中文 被 唱 出来
        ascii_only = re.sub(r"[^\w\s\-]", "", raw, flags=re.UNICODE).strip()
        return ascii_only or "Verse"
    return ("%s %s" % (canon, num)).strip()


def parse_lyric_tags(lyrics, keep_annotations=False):
    """段落 标签 -> (干净歌词, 人声计划, 语言提示).

    keep_annotations=True 时, 标签 里 的 ｜人声 标注 **原样 留在 歌词 里** ——
      ace-music / Music3 这 类 通用 LLM **读得懂** 歌词 里 的 标注
      (实测: acemusic 收到 "[Chorus｜男声 粤语 合唱 高八度 呐喊]" 后,
       它 自己 的 plan caption 写 出 了 "anthemic group choir vocals" —— 读懂了),
      所以 这 两个 引擎 不 该 把它 剥 掉.

    · 标签 规范化 成 引擎 认 的 写法 ([Pre1] -> [Pre-Chorus 1], [Verse1] -> [Verse 1])
    · 标签 里 的 人声/语言 备注 (｜男声 粤语) 拎出来 -> 提示词 里 的 「人声计划」
      (DiT 真正 吃 的 是 提示词; 中文 留在 标签 里 会被 当 歌词 唱, 变成 普通话 口音)
    · 语言 提示 是 语言码 (yue/zh/en/...) —— 调用方 没 指定 语言 时 用 标签 里 读到 的.
    """
    if not lyrics:
        return "", "", ""
    out, plan, lang = [], [], ""
    for line in lyrics.splitlines():
        m = _TAG_RE.match(line)
        if not m:
            out.append(line)
            continue
        raw = m.group(1)
        parts = [q.strip() for q in re.split(r"[｜|丨·/]", raw) if q.strip()]
        head = _canon_section(parts[0] if parts else "verse")
        rest = " ".join(parts[1:]) if len(parts) > 1 else ""
        bits = []
        for zh, en in _VOICE_ZH.items():
            if zh in rest:
                if zh in _LANG_OF:
                    if not lang:
                        lang = _LANG_OF[zh]      # 语言 全局 说 一次 就 够
                else:
                    bits.append(en)
        for zh, en in _VOICE_STYLE_ZH.items():
            if zh in rest:
                bits.append(en)
        # 认 不出 的 中文 备注: 原样 带上去 (引擎 看 不 懂 也会 当 描述, 总 比 丢掉 好)
        #   先 把 已经 认出来 的 词 从 备注 里 摘掉, 别 重复.
        _leftover = rest
        for zh in list(_VOICE_ZH) + list(_VOICE_STYLE_ZH):
            if zh in _leftover:
                _leftover = _leftover.replace(zh, " ")
        for w in re.split(r"[\s,，、;；/|]+", _leftover):
            w = w.strip()
            if len(w) >= 2:
                bits.append(w)
        if bits:
            plan.append("%s: %s" % (head, ", ".join(dict.fromkeys(bits))))
        out.append(line.strip() if keep_annotations else "[%s]" % head)
    return "\n".join(out), "; ".join(plan), lang


def augment_prompt(prompt, vocal_type=None, vocal_language=None):
    """把 人声 描述 补进 提示词 —— 已经 有 了 就 不 重复 加 (幂等)."""
    p = (prompt or "").strip()
    bits = vocal_prompt_bits(vocal_type, vocal_language)
    if not bits:
        return p
    low = p.lower()
    add = [b for b in bits if b.lower() not in low]
    if not add:
        return p
    tail = ", ".join(add)
    return (p + ", " + tail) if p else tail


_TIME_SIG_RE = re.compile(r"^\s*(\d{1,2})\s*(?:/\s*(\d{1,2}))?\s*$")


def normalize_timesig(ts):
    """拍号 归一化 —— '4' -> '4/4', '6/8' -> '6/8', 认 不得 就 返回 ''.

    拍号 是 「分子/分母」 (4/4、3/4、6/8、5/4 …), 不是 裸数字.
    以前 界面 给 的 是 裸数字, 后端 一律 按 /4 拼 —— 选 "6" 会 变成 "6/4" 这种 怪拍子.
    """
    m = _TIME_SIG_RE.match(str(ts or ""))
    if not m:
        return ""
    num = int(m.group(1))
    den = int(m.group(2)) if m.group(2) else 4
    if num <= 0 or den <= 0 or num > 32 or den > 32:
        return ""
    return "%d/%d" % (num, den)


def timesig_phrase(ts):
    """拍号 -> 提示词 里 的 那 一 句 ('in 4/4 time'); 没有 就 空."""
    t = normalize_timesig(ts)
    return ("in %s time" % t) if t else ""


_KEY_RE = re.compile(r"^\s*([A-Ga-g])\s*([#b♯♭]?)\s*(m|min|minor|maj|major|小调|大调)?\s*$")


def normalize_key(k):
    """调性 归一化 —— 'C' -> 'C major', 'Am' -> 'A minor', 'f#m' -> 'F# minor'.

    调性 就是 曲 的 调子 (主音 + 大调/小调). 认 不得 的 直接 忽略, 不 污染 提示词.
    """
    m = _KEY_RE.match(str(k or ""))
    if not m:
        return ""
    letter = m.group(1).upper()
    acc = {"#": "#", "b": "b", "♯": "#", "♭": "b"}.get(m.group(2) or "", "")
    mode = (m.group(3) or "").lower()
    minor = mode in ("m", "min", "minor", "小调")
    return "%s%s %s" % (letter, acc, "minor" if minor else "major")


# ===== 全局 GPU 串行 锁 (2026-12-06) =====
#   用户 的 硬 要求: 所有 事 都 必须 串行, 不能 并行.
#   出歌 有 三 条 路, 锁 要 **按 "谁 真正 干 GPU 活" 来 放**:
#     ① 我们 自研 的 MLX 引擎 → **子进程** (music_mlx.py 起 的), 它 自己 不 拿锁
#        → 父进程 (服务端) 拿 (就 是 这里).
#     ② 闭源 mlx-serve App  → 外部 进程, 用户 已经 删 了; 当 外部 服务 处理 (不 拿锁).
#     ③ ACE-Step :7861     → **它 自己 拿** 那把 锁 (ace_serial_app.py 包装 层),
#        所以 这里 **绝对 不能** 再 拿 —— 两边 都 拿 = 死等.
def _gpu_lock(tag, timeout=3600.0):
    """全局 GPU 排他锁 —— 拿不到 就 等 (出片 可能 跑 几十分钟)."""
    try:
        import mlx_mem
    except Exception as e:
        # 拿不到 锁模块 → 宁可不 出歌, 也 不要 "无锁 的 出歌" (串行 是 硬 要求).
        raise RuntimeError("导入 mlx_mem 失败 (%r) —— 全局 串行 锁 不可用" % (e,))
    return mlx_mem.gpu_lock(tag, timeout=timeout)


# 我们 自研 的 MLX 出歌 引擎 (ACE-Step 1.5 · 纯 MLX) —— 主 路.
# 代码/权重 都在 本机 (~/.ours/ace-step-engine, ~/.ours/models/ace-step-mlx), 不 依赖 闭源.
try:
    import music_mlx as _OURS
except Exception:                                    # 内核 还没 装 这 个 模块 时 不 炸
    _OURS = None

# 闭源 mlx-serve (逆向 出来 的 那 个) —— 只 作为 兼容 兜底 (用户 已经 把它 删 了)
MLX_SERVE = os.environ.get("MLX_SERVE_URL", "http://127.0.0.1:11296")
MLX_MUSIC_MODEL = os.environ.get(
    "MLX_MUSIC_MODEL", "ddalcu/ACE-Step-1.5-XL-Turbo-MLX-Serve-4bit")

# 本地 成品 扫描 目录 —— 与 原来 桌面端 的 LOCAL_MUSIC_DIRS 一致
LOCAL_MUSIC_DIRS = [
    ("产出", os.path.join(os.path.dirname(HERE), "产出")),
    ("Studio 输出", os.path.join(outputs.ROOT, "音频")),
    ("每日创作歌曲", os.path.expanduser("~/Desktop/每日创作歌曲")),
    ("ComfyUI 输出", os.path.expanduser("~/Desktop/workspace/ComfyUI_Output")),
    ("ACE-Step 缓存", os.path.expanduser(
        "~/Applications/ace-step/repo-v15/.cache/acestep/tmp/api_audio")),
    ("ACE-Step 缓存2", os.path.expanduser("~/.cache/acestep/tmp/api_audio")),
]
AUDIO_EXT = (".wav", ".mp3", ".m4a", ".flac", ".ogg", ".aac")

# —— 本地 广场 —— 我们 自己 的 模型 出 的 歌 ——
# 参照 「模型」页 的 做法: 每 首 都 标 上 是 哪个 模型 出 的, 能 试听,
# 能 拿 提示词 直接 再 跑 一 首. 引擎 原始 目录 里 的 成品 也 一并 收进来.
LOCAL_SONG_DIRS = [
    ("ours/ace-step-v15-turbo-mlx", "ACE-Step 1.5",
     os.path.join(outputs.HOME, ".ours/ace-songs")),
    ("ours/minimax-music3-4bit", "MiniMax Music3",
     os.path.join(outputs.HOME, ".ours/music3-songs")),
    ("ours/ace-music-v1-flash-mlx", "ACE Music V1 Flash",
     os.path.join(outputs.HOME, ".ours/acemusic-songs")),
]

MODEL_LABELS = {
    "ours/ace-step-v15-turbo-mlx": "ACE-Step 1.5",
    "ours/minimax-music3-4bit": "MiniMax Music3",
    "ours/ace-music-v1-flash-mlx": "ACE Music V1 Flash",
}

_batch_jobs = {}
_batch_lock = threading.Lock()


def _log(*a):
    print("[music_workbench]", *a, file=sys.stderr, flush=True)


def _http_json(url, data=None, method=None, timeout=60, headers=None):
    """小 HTTP 帮手 —— 返回 (status, obj). obj 是 dict 或 原始 文本."""
    hdrs = {"User-Agent": "MLXMusicWorkbench/1.0"}
    if headers:
        hdrs.update(headers)
    body = None
    if data is not None:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        hdrs.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=body, headers=hdrs,
                                 method=method or ("POST" if body is not None else "GET"))
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read().decode("utf-8", "replace")
            st = r.status
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", "replace")
        st = e.code
    except Exception as e:
        raise RuntimeError("连不上 %s：%s" % (url, e))
    try:
        return st, json.loads(raw)
    except ValueError:
        return st, raw


def _http_bin(url, data=None, timeout=900, headers=None):
    """下载 二进制 (WAV). 返回 (status, bytes)."""
    hdrs = {"User-Agent": "MLXMusicWorkbench/1.0"}
    if headers:
        hdrs.update(headers)
    body = None
    if data is not None:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        hdrs.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=body, headers=hdrs,
                                 method="POST" if body is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()
    except Exception as e:
        raise RuntimeError("连不上 %s：%s" % (url, e))


def _wav_to_mp3(path):
    """WAV -> MP3. 有 ffmpeg 就 转, 没 就算了 (WAV 也 能 播)."""
    try:
        import subprocess
        out = os.path.splitext(path)[0] + ".mp3"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", path,
                        "-codec:a", "libmp3lame", "-q:a", "2", out],
                       timeout=180, check=True)
        if os.path.exists(out) and os.path.getsize(out) > 1024:
            os.remove(path)
            return out
    except Exception as e:
        _log("wav->mp3 失败 (留 wav):", e)
    return path


def _mlx_model():
    """在 MLX 内核 的 模型 表 里 找 出歌 模型 (返回 dict 或 None)."""
    try:
        st, d = _http_json(MLX_SERVE + "/v1/models", timeout=6)
        if st != 200:
            return None
        items = d.get("data") if isinstance(d, dict) else d
        for m in items or []:
            if not isinstance(m, dict):
                continue
            mid = str(m.get("id") or "")
            caps = m.get("capabilities") or []
            if MLX_MUSIC_MODEL.split("/")[-1].lower() in mid.lower() or \
                    ("music" in caps and "acestep" in mid.lower()):
                return m
    except Exception:
        return None
    return None


def mlx_ready():
    """出歌 引擎 在 不 在 —— 我们 自研 的 MLX 引擎 (主) , 闭源 那个 (兜底)."""
    if _OURS is not None:
        try:
            if _OURS.available():
                return True
        except Exception:
            pass
    return _mlx_model() is not None


def mlx_loaded():
    """出歌 权重 现在 有没有 挂 在 内存 里 (卸载 后 = False)."""
    if _OURS is not None:
        try:
            if _OURS.available():
                return bool(_OURS.running())
        except Exception:
            pass
    m = _mlx_model()
    if not m:
        return False
    if "loaded" in m:
        return bool(m.get("loaded"))
    return str(m.get("state") or "").lower() in ("loaded", "ready")


def stop_our_mlx():
    """停 我们 自研 的 MLX 出歌 引擎 (闲置 自动 卸载 / 手动 卸载 都 用 它)."""
    if _OURS is None:
        return False
    try:
        if _OURS.available():
            _OURS.stop()
            return True
    except Exception:
        pass
    return False


def our_mlx_status():
    """我们 自研 引擎 的 详细 状态 (给 /v1/music/health)."""
    if _OURS is None:
        return {"available": False, "running": False, "engine": "none"}
    try:
        return _OURS.status()
    except Exception as e:
        return {"available": False, "running": False, "error": str(e)}


def _stage_audio(path, title=""):
    """把 成品 复制 到 统一 输出 目录 (~/Documents/MLX Studio 输出/音频/).

    我们 自研 的 引擎 把 歌 存在 ~/.ours/ace-songs/... (带 song.json 元数据),
    那个 目录 不 在 /out/ 的 搜索 范围 里 —— 直接 给 basename 会 404,
    界面 里 就 播 不 出 声音. 这里 复制 一 份 到 输出 目录 (命名 跟 别的 产物 一致),
    顺便 把 song.json 也 带 过去 (改 同名 .json), 资料库 跨 重启 还能 扫 到.

    文件名 用 **歌名** (没 歌名 才 用 mx_audio_<时间戳>) —— 访达 里 一眼 就 认得出.
    """
    if not path or not os.path.isfile(path):
        return path
    try:
        ext = os.path.splitext(path)[1] or ".mp3"
        dst = outputs.path_for_named("audio", title, ext)
        shutil.copyfile(path, dst)
        meta = os.path.join(os.path.dirname(path), "song.json")
        if os.path.isfile(meta):
            try:
                shutil.copyfile(meta, os.path.splitext(dst)[0] + ".json")
            except Exception:
                pass
        return dst
    except Exception:
        return path

def _plan_to_natural(plan):
    """「段落: 人声」 结构化 -> **自然语言** (通用 LLM 读得懂).

    原来 只 喂 结构化 ("Chorus: male vocal, choir vocals") —— ACE-Step 的 5Hz LM
    训练时 见过 这种 metadata, 认; 但 ace-music / Music3 是 **通用 LLM**,
    读 不懂 半结构化 列表 -> 人声 锁不住 (老板 12-31 报的).
    acemusic 的 description 参数 说明 明确 写 着 "Style, instruments, mood, **voice**
    and tempo" —— 自然语言 它 认.
    """
    buckets = {}
    for item in (plan or "").split(";"):
        item = item.strip()
        if not item or ":" not in item:
            continue
        sec, desc = item.split(":", 1)
        sec, desc = sec.strip(), desc.strip()
        if sec and desc:
            buckets.setdefault(desc, []).append(sec)
    return "; ".join("%s in %s" % (d, " and ".join(s)) for d, s in buckets.items())


def _fingerprint(prompt, lyrics, seed, model, dur):
    """输入 的 短 指纹 (8 位) —— 用来 判断 「两版 的 输入 到底 一不一样」."""
    try:
        import hashlib
        raw = "\n".join([str(prompt or ""), str(lyrics or ""), str(seed),
                          str(model or ""), str(dur)])
        return hashlib.md5(raw.encode("utf-8")).hexdigest()[:8]
    except Exception:
        return ""


def _dur_reason(info):
    """时长 依据 -> 一句 人话 (界面 显示 「自动 为什么 是 这个 时长」)"""
    if not info:
        return ""
    try:
        import music_duration as MD
        return MD.explain(info)
    except Exception:
        return info.get("capped") or ""


def _md_has_struct(lyrics):
    """歌词 里 有 没有 器乐段 标记 ([Intro]/[Instrumental]/[Outro] ...)"""
    try:
        import music_duration as MD
        return MD.has_structure_tags(lyrics)
    except Exception:
        return False


def _audio_out_path(out_dir, title, ext):
    """成品 落 盘 的 路径 —— 有 歌名 就 用 歌名.

    批量 出歌 会 自带 一个 子目录 (out_dir), 那 时 就 落 在 那个 子目录 里 (别 跑 回 根目录);
    单独 出歌 则 落 统一 的 音频 目录.
    """
    if out_dir:
        try:
            os.makedirs(out_dir, exist_ok=True)
        except Exception:
            pass
        base = outputs.safe_name(title) or ("mx_audio_%d" % int(time.time()))
        return os.path.join(out_dir, "%s.%s" % (base, str(ext).lstrip(".")))
    return outputs.path_for_named("audio", title, ext)


# —— 书面语 -> 粤语字 ——
#   为什么 需要 这个: 引擎 的 语言标记 (# Languages yue) 和 caption 里 的 "Cantonese vocals"
#   都 是 **软提示**; 真正 决定 发音 的 是 **字 本身** 的 先验 —— 晚风拍岸/对望之间 这些
#   书面语 汉字 在 训练数据 里 绝大多数 是 普通话 读音, 所以 哪怕 语言标记 写成 yue,
#   唱 出来 还是 普通话. 而 嘅/係/唔/咗/哋/嗰/冇/啲/佢/乜嘢 这些 粤语字 在 普通话 数据 里 几乎 不出现,
#   引擎 对 它们 的 先验 就是 粤语读音 -> 换成 粤语字, 口音 才 会 翻过去.
_YUE_KEEP = ("目的", "目的性", "有的", "有的放矢", "的确", "别的", "似的", "千真万确", "一方面")
_YUE_SUBST = {
    "对不起": "對唔住", "没有": "冇", "我们": "我哋", "你们": "你哋", "他们": "佢哋",
    "什么": "乜嘢", "怎么": "點解", "这样": "咁", "那样": "噉", "这么": "咁",
    "一起": "一齐", "现在": "而家", "还是": "仲係", "就是": "就係", "但是": "但係",
    "因为": "因為", "说话": "講嘢", "告诉": "話俾", "东西": "嘢", "时候": "時候",
    "觉得": "覺得", "喜欢": "鍾意", "认识": "識", "记得": "記得", "回来": "返嚟",
    "过来": "過嚟", "起来": "起嚟", "出来": "出嚟", "进去": "入去", "已经": "已經",
    "或许": "或者", "也许": "或者", "终于": "終於", "眼泪": "眼淚", "声音": "聲音",
    "房间": "房間", "钥匙": "鎖匙", "石头": "石頭", "影子": "影子", "拥抱": "擁抱",
    "温柔": "溫柔", "孤独": "孤獨", "永远": "永遠", "呼吸": "呼吸", "瞬间": "瞬間",
    "温暖": "溫暖", "燃烧": "燃燒", "灰烬": "灰燼", "写信": "寫信", "余烬": "餘燼",
    "从来": "從來", "留下": "留低", "放开": "放開", "放下": "放下", "继续": "繼續",
    "决定": "決定", "选择": "選擇", "寻找": "搵", "原来": "原來", "真的": "真係",
    "有些": "有啲", "感觉": "感覺", "寂寞": "寂寞", "难过": "難過", "开心": "開心",
    "愤怒": "憤怒", "挣扎": "掙扎", "逃避": "逃避", "原谅": "原諒", "犹豫": "猶豫",
    "后悔": "後悔", "遗憾": "遺憾", "快乐": "快樂", "幸福": "幸福", "痛苦": "痛苦",
    "面对": "面對", "承担": "承擔", "现实": "現實", "回忆": "回憶", "记忆": "記憶",
    "遗忘": "遺忘", "谢谢": "多謝", "再见": "再見",
}
_YUE_SUBST.update({
    "他": "佢", "她": "佢", "它": "佢", "这": "呢", "那": "嗰", "们": "哋",
    "是": "係", "不": "唔", "了": "咗", "说": "講", "讲": "講", "吗": "咩", "啊": "呀", "吧": "啦",
})


def to_cantonese_chars(text):
    """书面语 汉字 -> 粤语字（少数 词 保留 正确 写法）."""
    if not text:
        return text
    out = str(text)
    for a, b in sorted(_YUE_SUBST.items(), key=lambda kv: (-len(kv[0]), kv[0])):
        out = out.replace(a, b)
    for keep in _YUE_KEEP:                      # 的 -> 嘅（带 例外）
        out = out.replace(keep, "\x00%s\x00" % keep)
    out = out.replace("的", "嘅")
    for keep in _YUE_KEEP:
        out = out.replace("\x00%s\x00" % keep, keep)
    return out


def generate(payload, out_dir=None, timeout=1200):
    """出一首歌. 返回 dict:
       {"ok":bool, "path":..., "sec":..., "engine":"mlx"|"ace",
        "title":..., "duration":..., "error":...}
    """
    # —— 段落 标签 先 解析 ——
    #   标签 是 用户 最准 的 规格 (「[Verse1｜男声 粤语]」): 中文 备注 不能 当 歌词 唱,
    #   要 变成 提示词 里 的 「人声计划」; 标签 里 读到 的 语言 也 算数.
    lyrics = (payload.get("lyrics") or "").strip()
    # ace-music / Music3 读得懂 歌词 里 的 ｜标注 (它 自己 的 plan caption 会 用 上),
    #   所以 这 两个 引擎 **保留** 标注; ACE-Step 的 5Hz LM 认 结构化 metadata,
    #   标注 留 歌词 里 反而 会被 当 歌词 唱 (国粤混唱), 所以 给 它 剥 掉.
    _want = str(payload.get("model") or "")
    _keep_ann = ("ace-music" in _want) or ("music3" in _want)
    lyrics, vocal_plan, tag_lang = parse_lyric_tags(lyrics, keep_annotations=_keep_ann)
    # 粤语字 转换（可选）—— 换 完 引擎 的 发音 先验 才 会 翻 到 粤语
    if payload.get("cantonese_chars"):
        lyrics = to_cantonese_chars(lyrics)
    vlang = payload.get("vocal_language")
    if (not vlang or str(vlang).strip().lower() in ("unknown", "auto", "follow", "")) and tag_lang:
        vlang = tag_lang
    # —— 粤语 -> 粤拼 (Jyutping) ——
    #   ACE 的 5Hz LM 词表 里 **没有 汉字**: 它 的 歌词 是 「罗马拼音+声调数字」.
    #   喂 汉字 -> LM 自己 转成 **普通话** 拼音 -> 国粤 混唱 + 吃词.
    #   喂 粤拼 -> LM 原样保留, DiT 照着 唱 (实测 有效).
    #   所以: 界面 里 照常 写 中文, 出歌 前 自动 转 粤拼.
    roman_report = None
    _roman_plan = ""
    # 时长 估算 要 用 **原始 歌词** (汉字) —— 界面 上 显示 的 那个 数 就是 用 它 算 的.
    #   转 完 粤拼 再 算, 两边 会 对不上 (界面 250 秒 / 服务端 450 秒).
    est_lyrics = lyrics
    if lyrics and not bool(payload.get("instrumental")):
        _vl = str(vlang or "").strip().lower()
        # ⚠ 只 对 **ACE** 转 粤拼 —— Music3 原生 吃 汉字, 给 它 粤拼 等于 唱 乱码.
        _mdl = str(payload.get("model") or "").lower()
        _is_music3 = ("music3" in _mdl) or ("minimax" in _mdl)
        _is_acemusic = ("ace-music" in _mdl) or ("acemusic" in _mdl)
        if _vl == "yue" and not _is_music3 and not _is_acemusic and payload.get("yue_romanize", True):
            try:
                import yue_romanize as YR
                if YR.available() and YR.has_han(lyrics):
                    lyrics, roman_report = YR.romanize_lyrics(lyrics)
                    # 说话人 标签 被 剥 掉 了 -> 补进 人声计划 (引擎 只 看 提示词)
                    _sp = sorted(set(s["label"] for s in (roman_report.get("speakers") or [])))
                    if _sp:
                        _roman_plan = "alternating vocals by line: " + "/".join(_sp)
            except Exception as e:
                _log("粤拼 转换 失败 (原样 送 引擎):", e)
                roman_report = {"ok": False, "error": str(e)}
    prompt = (payload.get("prompt") or payload.get("caption") or "").strip()
    # 人声 (男声/女声/对唱) + 人声 语言 —— 补进 提示词, 两个 引擎 都 认.
    prompt = augment_prompt(prompt, payload.get("vocal_type"), vlang)
    # 段落 人声计划 (从 标签 来) —— DiT 真正 吃 的 是 提示词, 标签 的 信息 要 落到 这儿.
    if vocal_plan:
        # 自然语言 + 结构化 两份 都 给 ——
        #   自然语言: ace-music / Music3 这 类 通用 LLM 认 (它 读 不懂 半结构化 列表);
        #   结构化:   ACE-Step 的 5Hz LM 训练时 见过, 认.
        _plan_nl = _plan_to_natural(vocal_plan)
        _plan_bits = [b for b in (_plan_nl, "Vocal plan: " + vocal_plan) if b]
        prompt = (prompt + ". " + ". ".join(_plan_bits)) if prompt else ". ".join(_plan_bits)
    if _roman_plan:
        prompt = (prompt + ". " + _roman_plan) if prompt else _roman_plan
    # 拍号 —— 也 写进 提示词 (我们 自研 的 引擎 只 看 提示词, 没有 单独 的 拍号 参数).
    #   跟 BPM / 调性 一样: 4/4、3/4、6/8 这种 正规 写法.
    _ts = timesig_phrase(payload.get("timesignature"))
    if _ts and _ts.lower() not in prompt.lower():
        prompt = (prompt + ", " + _ts) if prompt else _ts
    # 调性 —— 同样 写进 提示词 (自研 引擎 只 看 提示词).
    _ks = normalize_key(payload.get("keyscale"))
    if _ks:
        _kp = "key " + _ks
        if _kp.lower() not in prompt.lower():
            prompt = (prompt + ", " + _kp) if prompt else _kp
    instrumental = bool(payload.get("instrumental"))
    raw_lyrics = est_lyrics
    struct_secs = payload.get("structure_seconds")
    do_structure = payload.get("structure", False) is not False
    # —— 结构 补全 (前奏 / 间奏 / 尾奏) ——
    #    只 算 时长 不 够: 引擎 也 要 **看到** 这些 标记, 才 会 真的 留白.
    #    不 想 补 的 话: 请求里 带 "structure": false.
    structured = []
    if do_structure and lyrics and not instrumental:
        try:
            import music_duration as MD
            lyrics, structured = MD.structure_lyrics(lyrics, seconds=struct_secs)
        except Exception:
            structured = []
    # —— 时长: 给 数字 (手动), 或者 "auto" (按 歌词 结构 自动 算) ——
    raw_dur = payload.get("duration_seconds")
    if raw_dur is None:
        raw_dur = payload.get("audio_duration")
    auto = bool(payload.get("duration_auto")) or (
        isinstance(raw_dur, str) and raw_dur.strip().lower() in ("auto", "自动"))
    max_dur = 480.0
    try:
        if _OURS is not None:
            max_dur = float(_OURS.max_duration())
    except Exception:
        pass
    dur_info = None
    if not auto and raw_dur is not None and str(raw_dur).strip() != "":
        try:
            float(raw_dur)
        except (TypeError, ValueError):
            return {"ok": False, "code": 400,
                    "error": 'duration_seconds 得 是 数字 或 "auto" (收到 %r)' % (raw_dur,)}
    if auto:
        import music_duration as MD
        dur, dur_info = MD.estimate(raw_lyrics, instrumental=instrumental, max_s=max_dur,
                                    structure=do_structure, structure_seconds=struct_secs,
                                    bpm=payload.get("bpm"))
    else:
        try:
            dur = float(raw_dur)
        except (TypeError, ValueError):
            dur = 60.0
        dur = max(10.0, min(max_dur, dur))
        if dur_info is None:
            # ⚠ 这 行 之前 直接 float(raw_dur) —— 传 "abc" 会 ValueError 把 连接 断 掉.
            try:
                _raw_f = float(raw_dur or 0)
            except (TypeError, ValueError):
                _raw_f = 0.0
            if _raw_f > max_dur:
                dur_info = {"capped": "超过 引擎 上限 %d 秒, 已 按 上限" % int(max_dur)}
    seed = payload.get("seed")
    # 种子 留空 = 随机 —— 但 **随机 出来 的 那个 值 必须 告诉 用户**,
    #   否则 想 复刻/做 A/B 时 无从下手 (老板 12-31: 「完全一样, 两次 出 的 不一样」).
    # ⚠⚠ 别 用 `str(seed or "")` —— **0 是 falsy**! 种子 填 0 (合法 值) 会 被 当成
    #   「没填」-> 每次 随机 -> 老板 12-31 报的 「完全一样 两次 出 的 不一样」 就是 这个.
    _raw = payload.get("seed")
    _txt = ("" if _raw is None else str(_raw)).strip()
    try:
        seed = int(_txt) if _txt != "" else None
    except (TypeError, ValueError):
        seed = None
    if seed is None:
        seed = random.randint(0, 2 ** 31 - 1)
    title = (payload.get("title") or "").strip() or "未命名"

    if not prompt and not lyrics:
        return {"ok": False, "error": "提示词 和 歌词 都 是 空 的, 出不了歌"}

    t0 = time.time()
    body = {"model": MLX_MUSIC_MODEL, "prompt": prompt, "duration_seconds": dur}
    if instrumental:
        body["lyrics"] = ""
    elif lyrics:
        body["lyrics"] = lyrics
    for k in ("vocal_language", "bpm", "keyscale", "timesignature"):
        v = payload.get(k)
        if v not in (None, ""):
            body[k] = v
    if seed is not None:
        try:
            body["seed"] = int(seed)
        except (TypeError, ValueError):
            pass

    # ---- 0) 我们 自研 的 MLX 引擎 (ACE-Step 1.5 · 纯 MLX) —— 主 路 ----
    if _OURS is not None:
        try:
            if _OURS.available():
                # UI 下拉 选 的 出歌 模型 —— 只 认 我们 自己 的 ("ours/...")
                want = (payload.get("model") or "").strip()
                ours_model = want if want.startswith("ours/") else None
                # ⚠ 锁 由 **父进程 (这里)** 拿 —— 我们 的 引擎 是 子进程, 自己 不 拿.
                #   (ACE 兜底 那 条 路 不 在 这里 加锁 —— ACE 服务 自己 拿, 两边 都 拿 会 死等.)
                with _gpu_lock("出歌"):
                    path, msg = _OURS.generate(
                        prompt, lyrics=lyrics, duration=dur, instrumental=instrumental,
                        bpm=payload.get("bpm"), keyscale=_ks or payload.get("keyscale"),
                        language=payload.get("vocal_language"), model_id=ours_model,
                        seed=seed, steps=payload.get("steps"),
                        # 前奏/间奏/尾奏 各 多少 秒 —— 引擎 没 这 个 输入, 只能 写进 提示词.
                        # ⚠ 只 在 歌词 里 真的 有 对应 标记 时 才 给 (否则 会 凭空 多 一 段).
                        structure=struct_secs if _md_has_struct(lyrics) else None,
                        reference_audio=payload.get("reference_audio") or None,
                        voice=payload.get("voice") or None,
                        audio_cover_strength=payload.get("audio_cover_strength"),
                        timeout=timeout)
                if path:
                    path = _stage_audio(path, title)
                    return {"ok": True, "path": path, "sec": round(time.time() - t0, 1),
                            "engine": "mlx-ours", "title": title, "duration": dur,
                            "model": ours_model or _OURS.MODEL_ID, "note": msg,
                            "duration_auto": bool(auto), "duration_reason": _dur_reason(dur_info),
                            "seed": seed,
                            # 版本指纹 —— prompt+歌词+种子+模型+时长 的 哈希.
                            #   界面上 两版 指纹 相同 = 输入 完全 一样 (输出 还 不同 才 是 引擎 侧 问题);
                            #   指纹 不同 = 输入 变了 (多半 是 期间 改 了 代码 或 改 了 提示词).
                            "fingerprint": _fingerprint(prompt, lyrics, seed, ours_model, dur),
                            "vocal_plan": vocal_plan, "lyric_language": vlang or "",
                            "yue_romanized": bool(roman_report and roman_report.get("ok")),
                            "roman_report": roman_report or {},
                            "lyrics_sent": lyrics}
                _log("我们 的 MLX 引擎 出不了 (降级):", msg)
        except Exception as e:
            _log("我们 的 MLX 引擎 异常 (降级):", e)

    # ---- 1) 闭源 MLX-Serve (如果 还 在) ----
    if mlx_ready():
        try:
            st, raw = _http_bin(MLX_SERVE + "/v1/audio/music-generations",
                                 data=body, timeout=timeout)
            if st == 200 and raw[:4] == b"RIFF":
                out_dir = out_dir or outputs.dir_for("audio")
                os.makedirs(out_dir, exist_ok=True)
                p = _audio_out_path(out_dir, title, "wav")
                with open(p, "wb") as f:
                    f.write(raw)
                p = _wav_to_mp3(p)
                return {"ok": True, "path": p, "sec": round(time.time() - t0, 1),
                        "engine": "mlx", "title": title, "duration": dur,
                        "model": MLX_MUSIC_MODEL,
                        "duration_auto": bool(auto), "duration_reason": _dur_reason(dur_info)}
            _log("MLX 出歌 返回 异常:", st, raw[:120])
        except Exception as e:
            _log("MLX 出歌 异常 (降级 ACE):", e)

    # ---- 2) ACE-Step :7861 (慢, 但 有 CoT 编曲) ----
    ace = os.environ.get("ACE_MUSIC_URL", "http://127.0.0.1:7861")
    try:
        ab = {"prompt": prompt, "lyrics": "" if instrumental else lyrics,
              "thinking": True, "task_type": "text2music",
              "vocal_language": payload.get("vocal_language") or "en",
              "inference_steps": int(payload.get("steps") or 8),
              "guidance_scale": float(payload.get("cfg") or 7.0),
              "use_random_seed": seed is None,
              "seed": int(seed or -1), "audio_format": "mp3",
              "audio_duration": dur, "use_cot_caption": True,
              "use_cot_language": True, "lm_backend": "pt"}
        st, d = _http_json(ace + "/release_task", data=ab, timeout=120)
        if st >= 300 or not isinstance(d, dict) or not d.get("task_id"):
            raise RuntimeError("ACE 建任务 失败：%s" % str(d)[:200])
        tid = d["task_id"]
        deadline = t0 + timeout
        while time.time() < deadline:
            time.sleep(3)
            st, qr = _http_json(ace + "/query_result",
                                data={"task_id_list": [tid]}, timeout=60)
            if not isinstance(qr, list) or not qr:
                continue
            item = qr[0]
            code = int(item.get("status") or 0)
            if code == 1:
                raw = item.get("result")
                if isinstance(raw, str):
                    try:
                        raw = json.loads(raw)
                    except ValueError:
                        raw = []
                fp = ""
                for r in (raw or []):
                    if isinstance(r, dict) and r.get("file"):
                        fp = r["file"]
                        break
                if not fp:
                    raise RuntimeError("ACE 完成 但 没 音频")
                if fp.startswith("/v1/audio"):
                    au = urllib.request.urlopen(ace + fp, timeout=120).read()
                elif fp.startswith("http"):
                    au = urllib.request.urlopen(fp, timeout=120).read()
                else:
                    q = urllib.parse.quote(fp, safe="")
                    au = urllib.request.urlopen(ace + "/v1/audio?path=" + q,
                                               timeout=120).read()
                out_dir = out_dir or outputs.dir_for("audio")
                os.makedirs(out_dir, exist_ok=True)
                p = _audio_out_path(out_dir, title, "mp3")
                with open(p, "wb") as f:
                    f.write(au)
                return {"ok": True, "path": p, "sec": round(time.time() - t0, 1),
                        "engine": "ace", "title": title, "duration": dur,
                        "duration_auto": bool(auto), "duration_reason": _dur_reason(dur_info)}
            if code == 2:
                raise RuntimeError("ACE 失 败: %s" % str(item.get("result"))[:200])
        raise RuntimeError("ACE 超 时")
    except Exception as e:
        return {"ok": False, "error": str(e), "sec": round(time.time() - t0, 1)}


def model_label(model_id):
    """模型 id -> 好 看 的 名字 (参照 模型 页 的 口径)."""
    if not model_id:
        return "未知模型"
    if model_id in MODEL_LABELS:
        return MODEL_LABELS[model_id]
    for mid, lbl, _d in LOCAL_SONG_DIRS:
        if model_id == mid:
            return lbl
    return model_id


def _read_json(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def _song_model(meta, fallback_id=""):
    """song.json -> 模型 id (和 模型 页 认 的 id 对齐)."""
    e = str(meta.get("engine") or "").lower()
    d = str(meta.get("dit_model") or "").lower()
    if "minimax" in e or "music3" in e or "music3" in d:
        return "ours/minimax-music3-4bit"
    if "acestep" in e or "acestep" in d or meta.get("lm_model"):
        return "ours/ace-step-v15-turbo-mlx"
    return fallback_id


def audio_url(path):
    """本地 成品 的 播放 地址 —— 输出 目录 里 的 走 /out/, 别 的 走 受控 的 /v1/music/audio."""
    try:
        ap = os.path.abspath(str(path))
        if ap.startswith(os.path.abspath(outputs.ROOT) + os.sep):
            return "/out/" + outputs.rel(ap)
    except Exception:
        pass
    return "/v1/music/audio?path=" + urllib.parse.quote(str(path))


def audio_path(p):
    """受控 的 本地 音频 读取 —— 只 允许 落在 允许 的 目录 里 (防 目录 穿越)."""
    if not p:
        return None
    try:
        ap = os.path.abspath(str(p))
    except Exception:
        return None
    roots = [os.path.abspath(outputs.ROOT)]
    for _mid, _lbl, d in LOCAL_SONG_DIRS:
        roots.append(os.path.abspath(d))
    for _lbl, d in LOCAL_MUSIC_DIRS:
        roots.append(os.path.abspath(d))
    for r in roots:
        if ap == r or ap.startswith(r + os.sep):
            return ap if os.path.isfile(ap) else None
    return None


def local_square(limit=200):
    """本地 广场 —— 我们 的 模型 出 的 歌 (标 模型 / 可 试听 / 可 复刻)."""
    rows = []
    seen = set()

    def add(path, meta, model_id, src):
        try:
            st = os.stat(path)
        except OSError:
            return
        # 同 一 首 歌 在 「输出目录」 和 「引擎 原始目录」 各 有 一 份 ——
        # 用 song.json 里 的 audio 名 (复制 时 保留) 做 键, 只 留 一 条.
        key = str(meta.get("audio") or os.path.basename(path))
        if key in seen:
            return
        seen.add(key)
        prompt = (meta.get("prompt") or meta.get("caption") or "").strip()
        try:
            dur = float(meta.get("duration") or meta.get("audio_duration") or 0)
        except (TypeError, ValueError):
            dur = 0.0
        title = (meta.get("title") or "").strip() or (prompt[:18] or "未命名")
        rows.append({
            "title": title, "tags": prompt[:160], "prompt": prompt,
            "duration": round(dur, 1), "model": model_label(model_id),
            "model_id": model_id, "src": src, "url": audio_url(path),
            "path": path, "size": st.st_size, "mtime": st.st_mtime,
            "ts": time.strftime("%m-%d %H:%M", time.localtime(st.st_mtime)),
        })

    # 1) 统一 输出 目录 —— Studio 里 出 的 都 在 这
    adir = outputs.dir_for("audio")
    if os.path.isdir(adir):
        for fn in sorted(os.listdir(adir)):
            if not fn.lower().endswith(AUDIO_EXT):
                continue
            fp = os.path.join(adir, fn)
            meta = _read_json(os.path.splitext(fp)[0] + ".json")
            add(fp, meta, _song_model(meta), "输出目录")

    # 2) 引擎 原始 目录 —— CLI / 批次 出 的, 没 进 输出 目录 的
    for mid, lbl, d in LOCAL_SONG_DIRS:
        if not os.path.isdir(d):
            continue
        for sub in os.listdir(d):
            sp = os.path.join(d, sub)
            if not os.path.isdir(sp):
                # 引擎 目录 里 直接 躺着 的 mp3 (老 版本 的 ace-music 是 扁平 的,
                #   没 子目录 也没 song.json) —— 列 出来, 标签 留空.
                if sub.lower().endswith(AUDIO_EXT):
                    add(sp, {}, mid, "引擎 产出")
                continue
            meta = _read_json(os.path.join(sp, "song.json"))
            af = (meta.get("audio") or "").strip()
            cand = os.path.join(sp, af) if af else ""
            if not (cand and os.path.isfile(cand)):
                cands = [f for f in os.listdir(sp) if f.lower().endswith(AUDIO_EXT)]
                cand = os.path.join(sp, cands[0]) if cands else ""
            if not cand or not os.path.isfile(cand):
                continue
            add(cand, meta, _song_model(meta, mid), "引擎 产出")

    rows.sort(key=lambda r: r["mtime"], reverse=True)
    total = len(rows)
    rows = rows[:max(1, int(limit or 200))]
    return {"ok": True, "items": rows, "count": len(rows), "total": total,
            "source": "local"}


def square(code="trending", page=1, page_size=50, source="local"):
    """广场 —— 我们 自己 模型 出 的 歌 (本地, 不联网)."""
    return local_square(limit=max(50, int(page_size or 50) * 4))


def works(token=None, page=1, page_size=100):
    """作品库 —— 本地 成品 (我们 自己 的 引擎 出 的)."""
    rows = []
    for label, d in LOCAL_MUSIC_DIRS:
        if not os.path.isdir(d):
            continue
        for dirpath, _dirs, files in os.walk(d):
            for fn in files:
                if not fn.lower().endswith(AUDIO_EXT):
                    continue
                p = os.path.join(dirpath, fn)
                try:
                    stt = os.stat(p)
                except OSError:
                    continue
                rows.append({"name": fn, "path": p, "src": label,
                             "size": stt.st_size,
                             "mtime": stt.st_mtime,
                             "ts": time.strftime("%m-%d %H:%M",
                                                time.localtime(stt.st_mtime))})
    rows.sort(key=lambda r: r["mtime"], reverse=True)
    local = rows[:500]
    return {"ok": True, "local": local, "online": [],
            "local_count": len(local), "online_count": 0}


def batch(items, out_dir=None, concurrency=1, model=None, backend="mlx"):
    """批量 出歌 —— 后台 跑, 返回 job_id. 进度 用 batch_status 查."""
    if isinstance(items, dict):
        items = items.get("items") or []
    items = [i for i in (items or []) if isinstance(i, dict)]
    if not items:
        return {"ok": False, "error": "清单 是 空 的"}
    out_dir = out_dir or os.path.join(
        outputs.ROOT, "音频",
        "批次%s" % time.strftime("%m%d%H%M"))
    os.makedirs(out_dir, exist_ok=True)
    job_id = "batch_%d" % int(time.time() * 1000)
    with _batch_lock:
        _batch_jobs[job_id] = {"id": job_id, "status": "running", "done": 0,
                               "total": len(items), "out_dir": out_dir,
                               "items": [], "log": [], "started": time.time()}

    def _one(it, idx):
        title = (it.get("title") or "").strip() or "未命名"
        desc = (it.get("description") or "").strip()
        lyr = (it.get("lyrics") or "").strip()
        tags = it.get("tags") or ""
        if isinstance(tags, list):
            tags = ", ".join(tags)
        if it.get("styles"):
            tags = (tags + ", " + str(it["styles"])).strip(", ")
        prompt = desc or tags or title
        if tags and desc:
            prompt = desc + ", " + tags
        payload = {"prompt": prompt, "lyrics": lyr,
                   "instrumental": bool(it.get("instrumental")),
                   "duration_seconds": it.get("duration") or 120,
                   "title": title}
        # 人声 / 语言 / 步数 / 结构 —— 清单 里 也 能 逐 首 指定
        for k in ("vocal_type", "vocal_language", "steps"):
            if it.get(k) is not None:
                payload[k] = it[k]
        if it.get("structure") is not None:
            payload["structure"] = bool(it["structure"])
        if it.get("duration_auto"):
            payload["duration_seconds"] = "auto"
        if it.get("seed") is not None:
            payload["seed"] = it["seed"]
        sub = os.path.join(out_dir, "%03d-%s" % (idx, title))
        os.makedirs(sub, exist_ok=True)
        r = generate(payload, out_dir=sub)
        return {"title": title, "ok": r.get("ok"), "path": r.get("path"),
                "engine": r.get("engine"), "sec": r.get("sec"),
                "duration": r.get("duration"), "duration_reason": r.get("duration_reason"),
                "error": r.get("error")}

    def _run():
        from concurrent.futures import ThreadPoolExecutor
        # ⚠ **只 允许 1 个** —— 用户 的 硬 要求: 所有 事 都 必须 串行, 不能 并行.
        #   出歌 的 GPU 活儿 在 子进程 里; 两个 同时 跑 = 两 个 进程 抢 GPU =
        #   显存 叠加 → 撞 压缩器 → 每 首 都 慢 5-10 倍 (249 实测).
        #   参数 里 传 concurrency 也 **不 生效** —— 故意 写死 1.
        with ThreadPoolExecutor(max_workers=1) as ex:
            futs = [(i, ex.submit(_one, it, i + 1)) for i, it in enumerate(items)]
            for _i, f in futs:
                try:
                    res = f.result()
                except Exception as e:
                    res = {"ok": False, "error": str(e)}
                with _batch_lock:
                    j = _batch_jobs.get(job_id)
                    if j:
                        j["items"].append(res)
                        j["done"] = len(j["items"])
                        j["log"].append("%s %s" % ("✅" if res.get("ok") else "❌",
                                                   res.get("title")))
                        if not res.get("ok"):
                            j["log"].append("   %s" % res.get("error"))
        with _batch_lock:
            j = _batch_jobs.get(job_id)
            if j:
                j["status"] = "succeeded" if j["done"] == j["total"] else "failed"
                j["ended"] = time.time()

    threading.Thread(target=_run, daemon=True).start()
    return {"ok": True, "job_id": job_id, "total": len(items), "out_dir": out_dir}


def batch_status(job_id):
    with _batch_lock:
        j = _batch_jobs.get(job_id)
        if not j:
            return {"ok": False, "error": "没 这个 批次"}
        return {"ok": True, **j}


def unload_music():
    """卸载 出歌 模型 —— 放 掉 显存."""
    out = []
    if _OURS is not None:
        try:
            if _OURS.available():
                _OURS.stop()
                out.append("已 卸载 (进程 停了, 内存 放 掉)")
        except Exception as e:
            out.append("❌ %s" % e)
    # 闭源 MLX-Serve 只是 **兜底** —— 装 了 的 机器 上 顺 带 卸 一下;
    # 没 装 是 正常 的, 不 往 提示 里 塞 那些 吓人 又 没 用 的 话.
    try:
        st, _d = _http_json(MLX_SERVE + "/v1/unload-model", timeout=30,
                             data={"model": MLX_MUSIC_MODEL})
        if st == 200:
            out.append("闭源 MLX-Serve: 也 已 卸载")
    except Exception as e:
        if not ("refused" in str(e) or "连不上" in str(e)):
            out.append("闭源 MLX-Serve: ❌ %s" % e)
    return "\n".join(out) or "没 装 任何 引擎"


def load_music(model_id=None):
    """加载 出歌 模型 —— 把 权重 拉 进 内存 (免 得 第一次 出歌 等 半天)."""
    out = []
    if _OURS is not None:
        try:
            if _OURS.available():
                mid = (model_id or "").strip()
                # 装 权重 = 占 显存 → 要 跟 别的 GPU 活 排队 (串行 是 硬 要求).
                # ⚠ 我们 的 引擎 是 **子进程**, 它 自己 不 拿 锁 → 由 父进程 (服务端) 拿.
                with _gpu_lock("出歌-装模型"):
                    ok = _OURS.start(mid if mid.startswith("ours/") else None)
                st = _OURS.status()
                if ok:
                    secs = st.get("load_s")
                    out.append("已 加载 %s%s" % (st.get("name") or mid,
                                                ("（%s 秒）" % secs) if secs else ""))
                else:
                    out.append("❌ 起 不 来: %s" % (st.get("last_error") or ""))
            else:
                out.append("❌ 组件 不 全 (权重/代码/解释器)")
        except Exception as e:
            out.append("❌ %s" % e)
    # 闭源 MLX-Serve 只是 **兜底** —— 装 了 的 机器 上 顺 带 载 一下;
    # 没 装 是 正常 的, 不 往 提示 里 塞 那些 吓人 又 没 用 的 话.
    try:
        st, _d = _http_json(MLX_SERVE + "/v1/load-model", timeout=900,
                            data={"model": MLX_MUSIC_MODEL, "capability": "music"})
        if st == 200:
            out.append("闭源 MLX-Serve: 也 已 加载")
    except Exception as e:
        if not ("refused" in str(e) or "连不上" in str(e)):
            out.append("闭源 MLX-Serve: ❌ %s" % e)
    return "\n".join(out) or "没 装 任何 引擎"


def health():
    ours = our_mlx_status()
    return {"ok": True, "mlx": mlx_ready(), "loaded": mlx_loaded(),
            "mlx_url": MLX_SERVE,
            "model": (ours.get("model") if ours.get("available") else MLX_MUSIC_MODEL),
            "ours": ours,
            "model_name": (ours.get("name") if ours.get("available") else MLX_MUSIC_MODEL),
            "suno": False}


def reveal(path):
    """在 访达 中 定位 这个 文件."""
    if not path or not os.path.isfile(path):
        return {"ok": False, "error": "文件 不 在 了"}
    try:
        import subprocess
        subprocess.run(["/usr/bin/open", "-R", path], timeout=20, check=True)
        return {"ok": True, "path": path}
    except Exception as e:
        return {"ok": False, "error": str(e)}
