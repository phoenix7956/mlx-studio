"""汉字 / 粤语字  ->  粤拼 (Jyutping) —— 让 ACE 真的 唱 粤语 的 必需 一环.

为什么 需要 这个:

* ACE-Step 的 5Hz LM 词表 (151643 个 token) 里 **一个汉字都没有** ——
  它 的 歌词 形式 是 「罗马拼音 + 声调数字」(普通话: `wan3 feng2`),
  粤语 是 粤拼 (jyutping: `maan5 fung1`).
* 喂 汉字 进去, ACE 的 LM 会 **自己** 把 汉字 转成 **普通话** 拼音.
  于是: 国粤 同形 的 字 (人/风/海/晚) 读音 一模一样 -> 「粤语国语混着来」;
  粤语 专属 字 被 转成 普通话 音 (嘅->ge3, 係->xi4) -> 「吃词」.
* 但 它 **认** 粤拼: 喂 `maan5 fung1 paak3 ngon5` 进去, LM 原样保留, DiT 照着 唱.

所以: 界面 里 照常 写 中文 (该 用 嘅/係/咗 就 用), 出歌 前 自动 转 粤拼.

依赖: pycantonese (粤拼词典 + 粤语分词) + zhconv (简->繁) + pypinyin (兜底).
"""

import re

_HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_TOKEN = re.compile(r"(\[[^\]]*\]|[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]+)")
# 括号 里 的 是 **制作说明** (乐器/风格 标注) —— 原样 保留, 别 转 粤拼
#   (转 了 反而 让 引擎 看 不懂 那是 说明 还是 词).
_ANNOT = re.compile(r"[(（][^)\n]*[)）]")

# 说话人 标签 (男：/ 女：/ 合：) —— ACE 没有 人声 标签, 它 会 把 「男」 当 词 唱 出来.
# 所以 剥 掉 (信息 落到 提示词 的 人声计划 里), 只 记录 给 调用方.
_SPEAKER = re.compile(
    r"(^|[\s，,、])"
    r"(男|女|合|齐|男声|女声|合唱|齊唱|M|F|MALE|FEMALE)"
    r"\s*[：:]\s*"
)

_pc = None
_zhconv = None
_pypinyin = None


def _load():
    """懒加载 依赖 —— 缺 一个 都 不 该 让 服务 挂 掉."""
    global _pc, _zhconv, _pypinyin
    if _pc is None:
        try:
            import pycantonese
            _pc = pycantonese
        except Exception:
            _pc = False
    if _zhconv is None:
        try:
            import zhconv
            _zhconv = zhconv
        except Exception:
            _zhconv = False
    if _pypinyin is None:
        try:
            import pypinyin
            _pypinyin = pypinyin
        except Exception:
            _pypinyin = False
    return _pc, _zhconv, _pypinyin


def available():
    """粤拼 词典 在 不 在 —— 不 在 就 别 转 (原样 送 引擎)."""
    pc, _, _ = _load()
    return bool(pc)


def has_han(text):
    """歌词 里 有 没有 汉字 —— 没有 就 说明 用户 已经 写 粤拼 了, 别 动."""
    return bool(_HAN.search(text or ""))


def _to_trad(text):
    if _zhconv:
        try:
            return _zhconv.convert(text, "zh-hant")
        except Exception:
            return text
    return text


def _fallback(word):
    """词典 里 没有 的 字 -> 普通话 拼音 (带 声调数字) 兜底, 并 记 一 笔."""
    if not _pypinyin:
        return word, True
    try:
        from pypinyin import pinyin, Style
        out = []
        for ch in word:
            py = pinyin(ch, style=Style.TONE3, strict=False)
            out.append((py[0] if py else "") or ch)
        return " ".join(out), True
    except Exception:
        return word, True


def _char_jyutping(ch):
    """单 字 粤拼 (None = 词典 里 没有)."""
    if not _pc:
        return None
    try:
        got = _pc.characters_to_jyutping([ch])
        return got[0][1] if got and got[0][1] else None
    except Exception:
        return None


def _word_jyutping(word):
    """词 -> 粤拼 音节 串.  词级 词典 能 解决 多音字 (行 hong4/hang4)."""
    if not _pc:
        return None
    try:
        got = _pc.characters_to_jyutping([word])
        if got and got[0][1]:
            return got[0][1]
    except Exception:
        pass
    # 词级 查 不到 -> 逐 字 查
    out = []
    for ch in word:
        jy = _char_jyutping(ch)
        if not jy:
            fb, bad = _fallback(ch)
            out.append(fb)
            continue
        out.append(jy)
    return " ".join(out) if out else None


def _run_to_jyutping(run):
    """一 段 连续 汉字 -> 粤拼 音节 串 (空格 分隔)."""
    trad = _to_trad(run)
    words = [trad]
    if _pc:
        try:
            seg = _pc.segment(trad)
            if seg:
                words = seg
        except Exception:
            words = [trad]
    out = []
    for w in words:
        if not _HAN.search(w):
            out.append(w)
            continue
        jy = _word_jyutping(w)
        if jy:
            out.append(jy)
        else:
            fb, _ = _fallback(w)
            out.append(fb)
    return " ".join(x for x in out if x)


def romanize_lyrics(lyrics, warn_unknown=True):
    """整 首 歌词 -> 粤拼 版.

    返回 (粤拼歌词, 报告dict).  报告 里 有 没 翻 出来 的 字 (给 用户 看).
    """
    lyrics = lyrics or ""
    pc, _, _ = _load()
    if not pc:
        return lyrics, {"ok": False, "error": "粤拼词典 没装 (pycantonese)"}
    unknown = []
    speakers = []
    out_lines = []
    for lineno, raw in enumerate(lyrics.splitlines(), 1):
        line = raw
        # 括号 说明 先 摘 出来 保护, 转 完 再 放回 (里面 的 汉字 不 转)
        annots = []
        def _stash(m):
            annots.append(m.group(0))
            return "@@ANNOT%d@@" % (len(annots) - 1)
        line = _ANNOT.sub(_stash, line)
        # 说话人 标签 -> 剥 掉 (记录 下来)
        def _sp(m):
            speakers.append({"label": m.group(2), "line": lineno})
            return m.group(1)
        line = _SPEAKER.sub(_sp, line)
        # 整行 是 段落 标签 ([Verse 1] / [Hook 1｜男声 粤语] / [Intro]) -> 原样
        st = line.strip()
        if st.startswith("[") and st.endswith("]") and not _HAN.search(st):
            out_lines.append(line)
            continue

        def _rep(m, _unknown=unknown):
            tok = m.group(1)
            if tok.startswith("["):
                return tok                      # 方括号 里 的 标签 原样
            jy = _run_to_jyutping(tok)
            if not jy:
                return tok
            for ch in tok:
                if not _char_jyutping(_to_trad(ch)) and ch not in _unknown:
                    _unknown.append(ch)
            return jy

        line = _TOKEN.sub(_rep, line)
        if annots:
            line = re.sub(r"@@ANNOT(\d+)@@", lambda m: annots[int(m.group(1))], line)
        out_lines.append(line)
    out = "\n".join(out_lines)
    report = {
        "ok": True,
        "unknown": unknown if warn_unknown else [],
        "speakers": speakers,
        "converted": has_han(lyrics),
    }
    return out, report


def preview(lyrics):
    """给 前端 用 的 预览 —— 只 转, 不 报 错."""
    try:
        out, rep = romanize_lyrics(lyrics)
        return {"ok": True, "lyrics": out, "report": rep}
    except Exception as e:
        return {"ok": False, "error": str(e), "lyrics": lyrics}

