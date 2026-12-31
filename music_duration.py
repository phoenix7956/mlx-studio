"""出歌 时长 估算 —— 「自动时长」用 的 那 个 脑子.

为什么 需要: 出歌 引擎 的 时长 是 **输入** (要 多少 秒 就 渲染 多少 秒),
所以 手动 拖 滑块 有 两个 毛病:
  · 拖 短 了 -> 歌词 唱 不完, 结尾 被 硬切;
  · 拖 长 了 -> 词 唱 完 了 后面 全 是 器乐 垫子, 白 等 一 倍 时间.
这个 模块 按 **歌词 本身** 算出 「这首歌 大概要 多少 秒」:
  · 认 段落 标记 ([intro] [verse] [chorus] [bridge] [outro] ... 也 认 "Verse:")
  · 每段 按 文字 量 算 唱 的 时间 (中文 按 字, 英文 按 词)
  · 每行 + 换气 停顿, 每段 + 过渡, 每段 有 最小 时长
  · 纯音乐 (没 歌词 / 勾了 纯音乐) 按 段落 数 × 器乐 段 时长
  · 结果 向上 取整 到 5 秒, 再 clamp 到 [min_s, max_s]
max_s 必须 是 **引擎 真 上限** —— 不能 悄悄 截断 (截断了 歌 就 少 一截).

返回 (秒数, 依据 dict). 依据 里 有 段落 数 / 行数 / 字数 / 词数 —— 界面 要 拿 它
把 「为什么 是 这个 时长」 告诉 用户.
"""
import math
import re

MIN_S = 10.0
DEFAULT_S = 60.0

# 段落 标记 -> (类别, 固定秒数 或 None)
#   类别: "vocal" 按 文字 算 / "intro" "outro" 器乐 段 / "inst" 纯器乐 段
_TAGS = {
    "intro": ("intro", 6.0), "verse": ("vocal", None), "pre-chorus": ("vocal", None),
    "prechorus": ("vocal", None), "pre chorus": ("vocal", None),
    "chorus": ("vocal", None), "hook": ("vocal", None), "refrain": ("vocal", None),
    "bridge": ("vocal", None), "verse2": ("vocal", None),
    "outro": ("outro", 6.0), "inst": ("inst", 8.0), "instrumental": ("inst", 8.0),
    "interlude": ("inst", 8.0), "break": ("inst", 6.0), "drop": ("inst", 8.0),
}
# 中文 常见 段落 写法 (有些 人 写 "[副歌]" 而不是 "[chorus]")
_TAGS_ZH = {
    "前奏": ("intro", 6.0), "主歌": ("vocal", None), "副歌": ("vocal", None),
    "预副歌": ("vocal", None), "桥段": ("vocal", None), "尾奏": ("outro", 6.0),
    "间奏": ("inst", 8.0), "器乐": ("inst", 8.0), "间奏段": ("inst", 8.0),
}

# 段落 标记 只 认 两种 写法:
#   带 括号:  [verse] / [Chorus 1] / （副歌）
#   带 冒号:  Verse: / 副歌:
# 而且 括号 里 的 词 必须 在 已知 名单 里 —— 否则 一 句 歌词 "[夜色沉进车窗]"
# 会被 误 当 成 段落 标记.
_SEC_BRACKET_RE = re.compile(r"^\s*[\[\(（]\s*([^\]\)）]{1,60}?)\s*[\]\)）]\s*$")
_SEC_COLON_RE = re.compile(r"^\s*([A-Za-z一-鿿][A-Za-z0-9 一-鿿_-]{0,18}?)\s*[:：]\s*$")
# 唱 的 速度 (含 一点 拖腔) —— 中文流行 约 3.5~4 字/秒, 英文 约 3~4 词/秒
ZH_CHARS_PER_SEC = 3.6
# 英文 语速: 2026-12-28 标定 —— 原来 1.8 词/秒 是 按 中文 标定 的, 英文歌 一律 高估 1.3~2.1 倍
#   (《Static Sky》10 首: 参考 162~182s, auto 估出 215~390s, 均值 1.7 倍偏长).
#   按 10 首 参考总时长 反标定 -> 4.0 词/秒 时 平均只差 12.7s.
#   ⚠ 只 影响 **英文词数** 统计 (中文走 ZH_CHARS_PER_SEC), 别 顺手 改 中文 那 个.
EN_WORDS_PER_SEC = 4.0
# 这 两个 语速 是 **120 BPM** 基准 —— 慢歌 (60~80 BPM) 唱 同样 的 字 要 多 差不多 一 倍 时间.
#   2026-12-24 实测: 68 BPM 的 粤语 慢歌 实际 只 唱 到 1.89 字/秒, 而 估算器 按 3.6 字/秒 给 时长
#   → 时长 给 少 了 40%, 模型 唱 到 后面 就 没 预算, 末段 直接 丢 掉 (吃词 + 少唱).
BASE_BPM = 120.0
BPM_FACTOR_MIN = 0.55
BPM_FACTOR_MAX = 1.5
# 没 填 BPM 时 的 假设 —— 2026-12-24 实测: 引擎 给 这 类 慢歌 自己 选 的 是 68~85 (中位 72),
#   按 120 算 会 把 时长 给 少 40%, 结果 每 首 都 掉 尾巴. 所以 默认 按 75 算 (慢歌 安全).
DEFAULT_BPM = 75.0
# 换气 的 时长 (每 换 一次 气), 每 段 过渡
LINE_BREATH_S = 0.6
SECTION_GAP_S = 1.0
MIN_SECTION_S = 5.0
# —— 换气 次数 按 **内容** 算, 不 看 折行 ——
#   2026-12-31 老板 指出 的 最大 坑: 同样 的 歌词, 只要 折行 不一样,
#   「自动时长」就 不一样 (以前 是 「每个 非空行 +0.6 秒」, 折 行 变 一 下,
#   时长 就 差 好几 秒 —— 歌 唱 不 完 / 白 等 一 段 器乐).
#   现在 只 看 **字 数 + 停顿 标点**: 折 行 怎么 改, 时长 都 一样.
UNITS_PER_PHRASE = 8.0          # 唱 ~8 个 字/词 换 一次 气
_PAUSE_RE = re.compile(r"[。！？!?…；;：:]")   # 句末 标点 -> 断 句
_SOFT_PAUSE = "，,、"                          # 逗号 -> 半 次 换气
# 中日文 字符
_CJK = re.compile(r"[一-鿿぀-ヿ]")
# 英文 单词
_ENWORD = re.compile(r"[A-Za-z']+")
# 粤拼 音节 (gau6 / gaai1 / dik1 …) —— 字母 + 声调数字.
#   它 既 不是 汉字 也 不是 英文单词, 但 它 是 **一个 一个 的 唱音**,
#   速度 按 汉字 算 (不是 按 英文单词 算) —— 否则 时长 会 撑 大 一倍多.
_SYLLABLE = re.compile(r"[A-Za-z]{1,6}[1-6]\b")

# 括号 里 的 是 **制作说明** (给 模型 看 的: 用 什么 乐器 / 什么 风格),
#   不是 歌词 —— 引擎 会 读 它 (实测 2026-12-31: 括号 里 的 字 **不会** 被 唱出来),
#   但 估算 时 不能 把 它 当 词 算进 字数 / 换气.
_ANNOT_RE = re.compile(r"[(（][^)\n]*[)）]")


def strip_annotations(text):
    """去掉 括号 里 的 制作说明 —— 留 歌词 本体."""
    return _ANNOT_RE.sub(" ", text or "")


def split_annotations(text):
    """歌词 -> (去掉 括号 说明 的 歌词, 说明 列表).

    ace-music / Music3 这两 条 路 是 通用 LLM + 声学模型, **不 认** 括号 是 注释 ——
    实测 (2026-12-31): 括号 里 的 「banana 香蕉」 被 唱成 「阿娜娜」, 「一万八千」 被 唱成
    乱码 数字. 所以 这 两个 引擎 要 把 说明 剥 出来 改 进 提示词, 不 留 在 歌词 里.
    (ACE-Step MLX 的 DiT 认 得 这是 注释, 留着 反而 有用 —— 那条 路 不 用 剥.)
    """
    notes = []

    def _grab(m):
        s = m.group(0).strip()
        s = s[1:-1].strip("()（） 　")
        if s:
            notes.append(s)
        return " "

    return _ANNOT_RE.sub(_grab, text or ""), notes


def _split_sections(lyrics):
    """歌词 -> [(段落标记 或 None, [行, ...]), ...]"""
    out = []
    cur_tag, cur = None, []
    for raw in (lyrics or "").splitlines():
        line = raw.strip()
        # 只 写 标注 (｜男声 粤语) 的 行 —— 是 给 引擎 看 的 说明, 不是 歌词
        if line.startswith(("｜", "|", "丨")):
            continue
        tag = _detect_tag(line)
        if tag is not None:
            if cur_tag is not None or cur:
                out.append((cur_tag, cur))
            cur_tag, cur = tag, []
            continue
        cur.append(line)
    if cur_tag is not None or cur:
        out.append((cur_tag, cur))
    return out


def _detect_tag(line):
    """这一 行 是不是 段落 标记? 是 的话 返回 标记 (小写), 不是 返回 None."""
    line = (line or "").strip()
    m = _SEC_BRACKET_RE.match(line)
    if m:
        # 方括号 里 带 ｜ 的 写法 ([Verse｜男声 粤语]) -> 只 取 段落名 那 一半,
        # 后面 那 半 是 标注 (谁唱/怎么唱), 不是 名字.
        cand = re.split(r"[｜|丨·/]", m.group(1).strip().lower())[0].strip()
        if _known_tag(cand):
            return cand
    m = _SEC_COLON_RE.match(line)
    if m:
        cand = m.group(1).strip().lower()
        if _known_tag(cand):
            return cand
    return None


def _known_tag(t):
    """这个 词 像 不 像 段落 标记"""
    if not t:
        return False
    if t in _TAGS or t in _TAGS_ZH:
        return True
    base = re.sub(r"[\s_-]*\d+$", "", t).strip()
    return base in _TAGS or base in _TAGS_ZH


# 「大」 段落 (副歌 / hook) —— 间奏 最 常 插 在 它 前面
_HOOK_TAGS = ("chorus", "hook", "refrain")


def _is_hook(tag):
    if not tag:
        return False
    base = re.sub(r"[\s_-]*\d+$", "", tag.strip().lower())
    return base in _HOOK_TAGS


# —— 结构 补全 (前奏 / 间奏 / 尾奏) ——
#   「自动时长」 只 按 字 数 算 —— 唱 完 就 完 了, **一点 余量 都 没有**,
#   所以 出来 的 歌 连 前奏 都 没有 (想 要 器乐 铺垫, 也 没 那 个 时间).
#   这 里 替 你 把 缺 的 结构 补 上, 时长 也 一起 算 进去.
MAX_IMPLICIT_INTERLUDES = 2
# 自动 补 的 段落, 各 占 多少 秒 —— **可以 在 界面 上 调** (传 structure_seconds 覆盖).
#   注意: 这 是 给 时长 留 的 **预算** (引擎 只 拿 总时长 + 段落 标签),
#   真正 唱 多长 还是 模型 自己 定.
IMPLICIT_SECONDS = {"intro": 6.0, "inst": 8.0, "outro": 4.0}


def structure_lyrics(lyrics, max_interludes=MAX_IMPLICIT_INTERLUDES, seconds=None):
    """歌词 补 结构 —— 返回 (新歌词, 补了 什么 的 列表).

    规则:
      · 没 写 [Intro]  -> 头 上 补 一个 前奏
      · 没 写 器乐段   -> 大段落 (副歌/hook) 前面 补 间奏 (最多 2 个)
      · 没 写 [Outro] -> 尾 上 补 一个 尾奏
    幂等: 已经 有 的 不 重复 补.

    seconds: {"intro": 8, "inst": 10, "outro": 6} —— 覆盖 默认 秒数.
    返回 的 列表 里 每 项: {"kind": "intro"/"inst"/"outro", "sec": 秒数, "idx": 第几段}
    """
    src = (lyrics or "").strip()
    if not src:
        return src, []
    secs = dict(IMPLICIT_SECONDS)
    if seconds:
        for k, v in seconds.items():
            try:
                secs[k] = max(0.0, float(v))
            except (TypeError, ValueError):
                pass
    lines = src.splitlines()
    tags = [(i, t) for i, t in ((i, _detect_tag(l)) for i, l in enumerate(lines)) if t]
    kinds = [_tag_kind(t)[0] for _, t in tags]
    has_intro = "intro" in kinds
    has_inst = "inst" in kinds
    has_outro = "outro" in kinds
    added = []
    ins = {}

    if not has_intro and secs.get("intro", 0) > 0:
        ins.setdefault(0, []).append(("[Intro]", "intro"))
        added.append("前奏")

    if not has_inst and secs.get("inst", 0) > 0 and len(tags) >= 2:
        hooks = [i for i, (_, t) in enumerate(tags) if _is_hook(t)]
        if len(hooks) >= 2:
            # 间奏 插 在 第 2 个 和 最后 一个 大段落 前面
            picks = []
            for idx in hooks[1:]:
                if idx not in picks:
                    picks.append(idx)
            for idx in picks[-max_interludes:]:
                ln = tags[idx][0]
                ins.setdefault(ln, []).append(("[Instrumental]", "inst"))
                added.append("间奏")

    if not has_outro and secs.get("outro", 0) > 0:
        ins.setdefault(len(lines), []).append(("[Outro]", "outro"))
        added.append("尾奏")

    out = []
    implicit = []
    sec_idx = 0
    for i, line in enumerate(lines):
        for text, kind in ins.get(i, []):
            out.append(text)
            implicit.append({"kind": kind, "sec": secs.get(kind, 0.0), "idx": sec_idx})
            sec_idx += 1
        if _detect_tag(line) is not None:
            sec_idx += 1
        out.append(line)
    for text, kind in ins.get(len(lines), []):
        out.append(text)
        implicit.append({"kind": kind, "sec": secs.get(kind, 0.0), "idx": sec_idx})
    return "\n".join(out), implicit


def _tag_kind(tag):
    """段落 标记 -> (类别, 固定秒数 或 None)"""
    if not tag:
        return ("vocal", None)
    t = tag.strip().lower()
    if t in _TAGS:
        return _TAGS[t]
    if t in _TAGS_ZH:
        return _TAGS_ZH[t]
    # "verse 2" / "chorus 1" 这种
    base = re.sub(r"[\s_-]*\d+$", "", t).strip()
    if base in _TAGS:
        return _TAGS[base]
    if base in _TAGS_ZH:
        return _TAGS_ZH[base]
    return ("vocal", None)


def has_structure_tags(lyrics):
    """歌词 里 有 没有 器乐段 标记 ([Intro] / [Instrumental] / [Outro] ...).

    界面 那 三个 「前奏/间奏/尾奏 多少 秒」 只 在 歌词 里 真 有 这 类 标记 时
    才 有 意义 —— 引擎 没 这 个 输入, 秒数 是 **写进 提示词** 让 LM 自己 分 的.
    """
    for raw in (lyrics or "").splitlines():
        tag = _detect_tag(raw.strip())
        if tag:
            kind, _fixed = _tag_kind(tag)
            if kind in ("intro", "inst", "outro"):
                return True
    return False


def tempo_factor(bpm=None):
    """BPM -> 语速 系数 (1.0 = 120 BPM). 慢歌 系数 小, 字 唱 得 慢, 时长 要 得 多."""
    if not bpm:
        return DEFAULT_BPM / BASE_BPM
    try:
        b = float(bpm)
    except (TypeError, ValueError):
        return DEFAULT_BPM / BASE_BPM
    if b <= 0:
        return DEFAULT_BPM / BASE_BPM
    return max(BPM_FACTOR_MIN, min(BPM_FACTOR_MAX, b / BASE_BPM))


_BPM_IN_TEXT = re.compile(r"(\d{2,3})\s*(?:bpm|拍)", re.I)


def bpm_from_prompt(prompt=""):
    """从 提示词 里 抠 出来 的 BPM —— '68 bpm' / '72 拍' 都 认.

    有些 人 把 BPM 写 在 风格 提示词 里 而不是 那个 框, 那 就 从 文本 里 找.
    """
    m = _BPM_IN_TEXT.search(str(prompt or ""))
    if not m:
        return None
    try:
        b = int(m.group(1))
    except ValueError:
        return None
    return b if 30 <= b <= 220 else None


def _text_stats(lines, tempo=1.0):
    """一行 文字 的 唱 时长 + 字数/词数 + 换气 次数"""
    # ⚠ 括号 里 的 制作说明 (乐器/风格 标注) **不 是 歌词** —— 不 计入 字数/换气.
    #   引擎 会 读 它 并 按 它 演奏, 但 歌 里 不 会 唱 出 来.
    text = strip_annotations(" ".join(l for l in lines if l))
    cjk = len(_CJK.findall(text))
    syl = len(_SYLLABLE.findall(text))
    words = len(_ENWORD.findall(text))
    # 粤拼 音节 按 汉字 速度 唱, 别 让 它 再 被 当 英文单词 算 一遍.
    words = max(0, words - syl)
    sec = (cjk / ZH_CHARS_PER_SEC + syl / ZH_CHARS_PER_SEC
           + words / EN_WORDS_PER_SEC) / max(0.1, tempo)
    breaths = _breath_units(text)
    # ⚠ 换气 也 跟 BPM 走 —— 慢歌 换气 也 久 (唱得 慢 -> 气 拉得 长).
    #   原来 是 固定 0.6 秒, 慢歌 这里 少 给 了 (12-31 老板 指出: BPM 76 唱 不完,
    #   而 88 唱 得 完 —— 差 的 就是 这 部分).
    sec += breaths * LINE_BREATH_S / max(0.1, tempo)
    return sec, cjk, syl, words, breaths


def _breath_units(text):
    """这段 词 要 换 几 次 气 —— 只 看 **字 和 停顿标点**, 不 看 折行.

    · 句末 标点 (。！？!?…；;：:) 断 句 -> 每 句 至少 一次 换气;
    · 逗号 (，,、) -> 半 次;
    · 一 句 里 字 太多 -> 每 UNITS_PER_PHRASE 个 字/词 再 断 一 次.
    """
    total = 0.0
    for chunk in _PAUSE_RE.split(text or ""):
        soft = sum(chunk.count(c) for c in _SOFT_PAUSE)
        body = chunk
        for c in _SOFT_PAUSE:
            body = body.replace(c, "")
        syl = len(_SYLLABLE.findall(body))
        words = max(0, len(_ENWORD.findall(body)) - syl)
        n = len(_CJK.findall(body)) + syl + words
        if n:
            total += math.ceil(n / UNITS_PER_PHRASE)
        total += soft * 0.5
    return total


def estimate(lyrics="", instrumental=False, bpm=None, min_s=MIN_S, max_s=240.0,
             default_s=DEFAULT_S, structure=False, structure_seconds=None,
             bpm_source=""):
    """算 一首歌 该 多长.

    返回 (seconds, 依据). lyrics 空 且 非 纯音乐 -> 用 default_s.
    """
    lyrics = (lyrics or "").strip()
    tempo = tempo_factor(bpm)
    if not lyrics and not instrumental:
        return float(default_s), {"sections": 0, "lines": 0, "chars": 0, "words": 0,
                                 "lang": "-", "basis": "没 歌词, 用 默认"}
    # —— 自动 补 结构 (插 [Intro]/[Instrumental]) 默认 **关** ——
    #    用户 自己 在 歌词 里 写 结构, 这里 只 负责 给 那 几 段 留 时间.
    added = []
    implicit = {}
    if structure and lyrics and not instrumental:
        lyrics, _imp = structure_lyrics(lyrics, seconds=structure_seconds)
        implicit = {a["idx"]: a for a in _imp}
        added = [a["kind"] for a in _imp]
    # 用户 指定 的 秒数 (前奏/间奏/尾奏 各 留 多久) —— 用在 **歌词里 写 的** 那 几 段 上
    secs = dict(IMPLICIT_SECONDS)
    if structure_seconds:
        for k, v in structure_seconds.items():
            try:
                secs[k] = max(0.0, float(v))
            except (TypeError, ValueError):
                pass
    sections = _split_sections(lyrics)
    # ⚠ struct_agg 要 在 分支 **之前** 初始化 —— 纯音乐 (instrumental) 分支 不 进 下面
    #   的 else, 后面 `if struct_agg:` 会 撞 UnboundLocalError (纯音乐 自动 时长 必崩).
    struct_agg = {}
    if instrumental:
        # 纯音乐: 每 段 一 个 器乐 块
        n = max(1, len(sections))
        total = n * 8.0 / max(0.1, tempo)
        base = {"sections": n, "lines": 0, "chars": 0, "words": 0, "lang": "inst",
                "basis": "纯音乐 · %d 段 × 8 秒" % n}
    else:
        total = 0.0
        vocal_s = 0.0
        n_lines = 0
        n_cjk = 0
        n_syl = 0
        n_words = 0
        n_breaths = 0.0
        for sidx, (tag, lines) in enumerate(sections):
            kind, fixed = _tag_kind(tag)
            # 只 含 括号 说明 的 行 不算 唱词 —— [Intro] 下面 只 写 (guitar arpeggio)
            #   仍然 是 器乐 前奏 (不是 vocal intro).
            voiced = [l for l in lines if strip_annotations(l).strip()]
            imp = implicit.get(sidx)
            if imp is not None:
                sec = imp["sec"]          # 我们 补 的 段落 -> 按 界面 调 的 秒数 算
            elif kind == "inst":
                sec = secs.get("inst", fixed)     # 歌词里 写 的 [Instrumental] -> 界面 的 秒数
            elif kind in ("intro", "outro"):
                # [Intro] / [Outro] 是 **器乐段 的 标记** —— 前奏 完了 才 唱词.
                #   段里 没 词 -> 就是 界面 填 的 秒数 (纯器乐);
                #   段里 有 词 -> vocal intro/outro (人声 前奏): 词 唱 完 为准,
                #     但 **不 少于** 界面 填 的 秒数 —— 词 多 了 宁可 长 一点,
                #     也 别 截 掉 词 (踩坑 272 批: 时长 给 少 了 末段 直接 丢).
                sec = secs.get(kind, fixed)
                if voiced:
                    vsec, c, syl, w, br = _text_stats(voiced, tempo)
                    sec = max(sec, vsec, MIN_SECTION_S / max(0.1, tempo))
                    vocal_s += sec
                    n_lines += len(voiced)
                    n_cjk += c
                    n_syl += syl
                    n_words += w
                    n_breaths += br
                else:
                    sec = max(sec, MIN_SECTION_S / max(0.1, tempo))
            elif not voiced:
                continue          # 空 段落 (只有 标记) 不 算
            else:
                sec, c, syl, w, br = _text_stats(voiced, tempo)
                sec = max(MIN_SECTION_S / max(0.1, tempo), sec)
                vocal_s += sec
                n_lines += len(voiced)
                n_cjk += c
                n_syl += syl
                n_words += w
                n_breaths += br
            if kind in ("inst", "intro", "outro"):
                slot = struct_agg.setdefault(kind, [0, sec])
                slot[0] += 1
            total += sec + SECTION_GAP_S / max(0.1, tempo)
        if total <= 0:
            return float(default_s), {"sections": len(sections), "lines": 0, "chars": 0,
                                      "words": 0, "lang": "-", "basis": "没 歌词, 用 默认"}
        # 粤拼 音节 算 中文 侧 (它 是 一个 一个 的 唱音, 不是 英文单词)
        lang = "en" if n_words > n_cjk + n_syl else "zh"
        base = {"sections": len(sections), "lines": n_lines, "chars": n_cjk,
                "syllables": n_syl, "words": n_words, "lang": lang,
                # 换气 次数 —— 时长 按 它 算 (跟 折行 无关), 界面 让 用户 看 得 懂
                "breaths": round(n_breaths, 1),
                # 真正 唱 的 那 几 秒 —— 词 密不密 要 看 它, 不 是 看 总时长
                "vocal_s": round(vocal_s, 1),
                "basis": "%d 段 · %s · 换气 %d 次"
                          % (len(sections),
                             ("%d 词" % n_words) if lang == "en" else ("%d 字" % (n_cjk + n_syl)),
                             round(n_breaths))}
        base["basis"] += " · 按 %d BPM" % int(round(float(bpm or DEFAULT_BPM)))
        base["bpm"] = int(round(float(bpm or DEFAULT_BPM)))
        base["bpm_source"] = bpm_source or "默认"
        if not bpm:
            base["basis"] += " 估"
            base["tempo_factor"] = round(tempo, 3)
    if struct_agg:
        names = {"intro": "前奏", "inst": "间奏", "outro": "尾奏"}
        agg = struct_agg
        txt = " · ".join("%s %gs%s" % (names.get(k, k), s, ("×%d" % c if c > 1 else ""))
                         for k, (c, s) in agg.items())
        base["basis"] = base["basis"] + " · " + txt
        base["structure_added"] = [names.get(k, k) for k in agg]
        base["structure_seconds"] = {k: s for k, (c, s) in agg.items()}
    # 向上 取整 到 5 秒 —— 别 给 出 「97.3 秒」 这种 假 精确
    total = float(int(total + 4.999) // 5 * 5)
    if total < min_s:
        total = float(min_s)
        base["capped"] = "太 短, 按 最小 %d 秒" % int(min_s)
    if total > max_s:
        total = float(max_s)
        base["capped"] = "超过 引擎 上限 %d 秒, 已 按 上限" % int(max_s)
    base["seconds"] = total
    return total, base


def explain(base):
    """依据 dict -> 一句 人话 (界面 显示 用)"""
    if not base:
        return ""
    bits = [b for b in (base.get("basis"),) if b]
    if base.get("capped"):
        bits.append(base["capped"])
    return " · ".join(bits)
