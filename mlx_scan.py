"""MLX Studio 的 模型 自动 扫描 —— 「权重 丢 进来 就 被 认出来」.

设计 (2026-12-12):
   模型 只有 两条 下载 路 —— 魔搭 和 LM Studio. 下 完 的 权重 统一 搬进
   $MLX_HOME/models (通用) 或 $MLX_HOME/quant (量化), 然后 **不 用 手写 catalog**:
   MLX 自己 扫 目录, 认 出 这是 什么 模型, 挂 在 自己 的 接口 后面.

扫 出 的 条目 需要 三 样 东西:

   1. **能力 (cap)** —— 靠 model_type 推. 但 mlx_lm 的 架构 覆盖 一直在 变
      (qwen3_5 / qwen4_moe / inkling2_loop 都是 后加 的), 手写 一 张 表 迟早 落伍.
      所以 直接 问 mlx_lm 自己: `mlx_lm.models.<model_type>` 存在 = 它 认得 = 能 跑.

   2. **规范 id** —— 模型 在 外面 叫什么 (盘古 / 客户端 都 用 这个 名).
      LM Studio 下载 时 会 写 一 份 model.yaml 到 ~/.lmstudio/hub/models/<owner>/<name>/,
      里面 有 规范 名 (`model: qwen/qwen3.8-27b`) 和 它 对应 的 HF repo 名
      (`repo: Qwen3.8-27B-MLX-4bit`) —— 后者 正好 就是 权重 目录 名.
      所以: 拿 权重 目录名 去 yaml 里 反查, 就 能 把 "目录" 翻译 成 "模型名",
      还 顺带 拿到 vision / reasoning / tool / ctx 这些 能力 标注.
      ⚠ 这 是 **可选 增强** —— 没有 yaml 就 退回 <org>/<repo> 的 目录 名.

   3. **能不能 真 加载** —— 光 认出来 不够, mlx_lm 没有 那个 架构 的 实现,
      加载 会 直接 报错. 所以 单独 标 一个 loadable=False, 让 界面 能 说清
      「这个 权重 在 盘 里, 但 MLX 跑不了 它 (架构 没 实现)」.
"""
import importlib.util
import json
import os
import re
import struct

import mlx_paths

# LM Studio 的 model.yaml 真源 目录 (下载器 顺手 写的 元数据)
LMSTUDIO_HUB = os.path.expanduser("~/.lmstudio/hub/models")


def yaml_index():
    """{权重目录名(小写): 元数据} —— 从 LM Studio 的 model.yaml 建 的 索引."""
    idx = {}
    try:
        import yaml
    except Exception:
        return idx
    try:
        owners = sorted(os.listdir(LMSTUDIO_HUB))
    except Exception:
        return idx
    for owner in owners:
        op = os.path.join(LMSTUDIO_HUB, owner)
        if not os.path.isdir(op):
            continue
        for name in sorted(os.listdir(op)):
            yp = os.path.join(op, name, "model.yaml")
            if not os.path.isfile(yp):
                continue
            try:
                with open(yp, encoding="utf-8") as f:
                    d = yaml.safe_load(f) or {}
            except Exception:
                continue
            mid = str(d.get("model") or "").strip()
            if not mid:
                continue
            ov = d.get("metadataOverrides") or {}
            meta = {
                "id": mid,
                "vision": bool(ov.get("vision")),
                "reasoning": bool(ov.get("reasoning")),
                "tool": bool(ov.get("trainedForToolUse")),
                "arch": list(ov.get("architectures") or []),
                "ctx": int((ov.get("contextLengths") or [0])[0] or 0),
                "params": list(ov.get("paramsStrings") or []),
                "domain": str(ov.get("domain") or ""),
            }
            # base[].repo 就是 权重 目录名 —— 反查 的 钥匙
            for b in (d.get("base") or []):
                b = b or {}
                # repo 可能 在 base[] 直接 下面, 也 可能 藏在 sources[] 里
                repos = [b.get("repo")]
                for s in (b.get("sources") or []):
                    repos.append((s or {}).get("repo"))
                for repo in repos:
                    repo = str(repo or "").strip()
                    if repo:
                        idx[repo.lower()] = meta
    return idx


_MlxSupported = {}


# 某些 架构 的 model_type 名字 和 mlx_lm 的 实现 包 名 对不上.
#   Qwen4-35B-A3B: LM Studio 写 model_type="qwen4_moe", 但 权重/字段 其实 是
#   mlx-lm 的 qwen4_exp (hybrid attention + MoE + n-gram 那 一 套).
#   mlx-lm 的 model_package() 查 表 决定 用 哪个 实现 —— 表 是 普通 dict,
#   所以 运行时 加 一 条 映射 就 够, 不 用 改 别人 的 代码.
ARCH_REMAP = {
    ("qwen4_moe", "Qwen4MoeForConditionalGeneration"): "qwen4_exp",
}


def apply_mlx_lm_remapping():
    """把 ARCH_REMAP 装进 mlx_lm 的 解析 表 (幂等)."""
    try:
        import mlx_lm.models as _m
    except Exception:
        return False
    t = getattr(_m, "MODEL_ARCHITECTURE_REMAPPING", None)
    if not isinstance(t, dict):
        return False
    changed = False
    for k, v in ARCH_REMAP.items():
        if t.get(k) != v:
            t[k] = v
            changed = True
    return changed


def mlx_lm_supports(model_type):
    """mlx_lm 认不认 这个 架构 —— 它 有 没有 对应 的 实现 模块."""
    mt = str(model_type or "").strip()
    if not mt:
        return False
    if mt in _MlxSupported:
        return _MlxSupported[mt]
    # 先 过 一 遍 映射 (model_type -> 实现 包 名)
    try:
        import mlx_lm.models as _m
        for (mt0, arch), pkg in ARCH_REMAP.items():
            if mt0 == mt:
                mt = pkg
                break
    except Exception:
        pass
    try:
        ok = importlib.util.find_spec("mlx_lm.models." + mt) is not None
    except Exception:
        ok = False
    _MlxSupported[mt] = ok
    return ok


def _cap_of(cfg, mtype_cap, domain_hint=""):
    """config.json -> (能力, model_type). 认不出 就 (None, mt)."""
    mt = str(cfg.get("model_type") or "").strip()
    cap = mtype_cap.get(mt)
    if cap:
        return cap, mt
    low = str((cfg.get("architectures") or [""])[0]).lower()
    if "causallm" in low or "llama" in low or "formcausal" in low:
        return "llm", mt
    # mlx_lm 认得 的 新 架构 (qwen3_5 / qwen4_moe / inkling2_loop ...) —— 全 当 对话 模型
    if mlx_lm_supports(mt):
        return "llm", mt
    # mlx_lm 认不得 的 架构 (比如 qwen4_moe / inkling2_loop) —— 但 下载器 的 model.yaml
    # 知道 它 是 什么 类别. 照样 列 出来, 只是 标 loadable=False (MLX 加载 会 报错).
    if domain_hint:
        return domain_hint, mt
    return None, mt


def _read_cfg(rp):
    cfg = os.path.join(rp, "config.json")
    if not os.path.isfile(cfg):
        return None
    try:
        with open(cfg, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _has_weights(rp):
    """目录 里 有 没有 真 权重 —— 光 有 config.json 不算 模型.
    (text_encoder / vae 这 类 只有 配置 + tokenizer 的 子目录 不是 模型)"""
    try:
        for f in os.listdir(rp):
            if f == "model.safetensors" or f == "model.safetensors.index.json":
                return True
            if f.endswith(".safetensors") and f.startswith("model-"):
                return True
            if f.endswith(".safetensors") and f.startswith("model."):
                return True
    except Exception:
        pass
    return False


def _has_lm_weights(rp):
    """权重 里 有 没有 「独立 对话模型」 的 标志 (embedding / lm_head).

    ⚠ 为什么 需要 这一 层: 光看 model_type 不够 —— 投机解码 的 **草稿模型**
    (DFlash2 之类) 的 model_type 也是 qwen3, mlx_lm 有 qwen3 的 实现, 但
    它 根本 不是 一个 独立 的 LM (没有 embed_tokens / lm_head) ⇒ 加载 一定 报
    "Received N parameters not in model". 扫出来 只能 标 loadable=False.
    """
    try:
        idx = os.path.join(rp, "model.safetensors.index.json")
        keys = []
        if os.path.isfile(idx):
            with open(idx, encoding="utf-8") as f:
                keys = list((json.load(f).get("weight_map") or {}).keys())
        else:
            import glob
            files = sorted(glob.glob(os.path.join(rp, "*.safetensors")))
            if files:
                with open(files[0], "rb") as fh:
                    n = struct.unpack("<Q", fh.read(8))[0]
                    keys = list((json.loads(fh.read(n)) or {}).keys())
        if not keys:
            return True          # 读不出 权重 名 → 不 乱 判
        for k in keys:
            if "embed_tokens" in k or "lm_head" in k or "token_embeddings" in k:
                return True
        return False
    except Exception:
        return True


def _entry(rp, org, repo, yidx, mtype_cap, exclude=None):
    """一个 权重 目录 -> 一 条 模型 条目 (认不出 就 None)."""
    if exclude and _under(rp, exclude):
        return None
    cfg = _read_cfg(rp)
    if cfg is None:
        return None
    if not _has_weights(rp):
        return None
    meta = yidx.get(repo.lower()) or {}
    cap, mt = _cap_of(cfg, mtype_cap, str(meta.get("domain") or ""))
    if not cap:
        return None
    mid = meta.get("id") or ("%s/%s" % (org, repo) if org else repo)
    loadable = True
    if cap == "llm":
        loadable = mlx_lm_supports(mt)
        if loadable and not _has_lm_weights(rp):
            loadable = False
            e_load_note = "权重 里 没有 embedding/lm_head —— **不是 独立 对话模型** (投机解码 草稿 之类), MLX 装不了 它."
        else:
            e_load_note = ""
    else:
        e_load_note = ""
    # 能力 词表 要 跟 内核 既有的 CAPS 一致 (api_full.CAPS):
    #   llm → ["chat","streaming"] —— **不是** "llm"! 客户端 (盘古 等) 按 "chat"
    #   判 一个 模型 能不能 聊天, 写 "llm" 它 会 判 成 「没有 chat 能力」.
    caps = ["chat", "streaming"] if cap == "llm" else ([cap] if cap else [])
    if cap == "llm":
        if meta.get("reasoning"):
            caps.append("reasoning")
        if meta.get("vision"):
            caps.append("vision")
        if meta.get("tool"):
            caps.append("tool")
    e = {
        "id": mid,
        "name": cfg.get("_name_or_path") or meta.get("id") or repo,
        "cap": cap,
        "caps": caps,
        "engine": "our-server /" + cap,
        "local": rp,
        "ctx": int(meta.get("ctx") or cfg.get("max_position_embeddings") or 32768),
        "arch": (meta.get("arch") or [mt or repo])[0],
        "scanned": True,
        "loadable": loadable,
    }
    if meta.get("vision"):
        e["vision"] = True
    if meta.get("reasoning"):
        e["reasoning"] = True
    if meta.get("tool"):
        e["tool"] = True
    if not loadable:
        e["note"] = e_load_note or (
            "权重 在 盘 里, 但 **MLX 跑不了 它** —— mlx_lm 没有 %s 架构 的 实现 "
            "(现在 只能 靠 LM Studio 跑)." % (mt or "?"))
    return e


def _under(path, dirs):
    """path 在 dirs 里 某个 目录 之下 (或 就是 它) 吗."""
    try:
        p = os.path.realpath(path)
    except Exception:
        return False
    for d in dirs:
        try:
            if p == os.path.realpath(d) or p.startswith(os.path.realpath(d) + os.sep):
                return True
        except Exception:
            continue
    return False


def _variant_of(repo):
    """权重 目录名 里 的 变体 后缀 —— 「Qwen3.8-27B-MLX-6bit」-> "6bit"."""
    r = str(repo or "")
    m = re.search(r"-(\d+bit)$", r, re.I)
    if m:
        return m.group(1).lower()
    m = re.search(r"-([a-z0-9]+)$", r, re.I)
    return m.group(1).lower() if m else ""


def _sort_key(repo):
    """同 一 个 模型 的 多个 量化 档位 谁 排 第一.
    规则: MLX 量化 档 优先 (比 Dflash2 草稿 模型 更 像 能 直接 用 的 主 模型),
    同 一 类 里 按 bit 数 从 小 到 大 —— 4bit 最 省 显存, 当 默认."""
    r = str(repo or "").lower()
    is_mlx = 0 if "-mlx-" in r else 1
    m = re.search(r"-(\d+)bit$", r)
    bits = int(m.group(1)) if m else 999
    return (is_mlx, bits, r)


def _dedupe_ids(entries):
    """同一个 规范 名 (yaml 里 的 model:) 可能 对应 多个 量化 档位.
    挑 一个 当 默认 (保持 规范 名 原样), 其余 加 @变体 后缀 —— 别 名 不会 撞."""
    groups = {}
    for e in entries:
        groups.setdefault(e["id"], []).append(e)
    for mid, lst in groups.items():
        if len(lst) < 2:
            continue
        lst.sort(key=lambda e: _sort_key(os.path.basename(e.get("local") or "")))
        for i, e in enumerate(lst):
            if i == 0:
                continue
            v = _variant_of(os.path.basename(e.get("local") or ""))
            e["id"] = "%s@%s" % (mid, v or str(i))
            e["variant_of"] = mid
    return entries


def scan(dirs, mtype_cap=None, exclude_dirs=None):
    """扫 目录 -> 模型 条目 列表. 支持 两种 布局:
         <dir>/<org>/<repo>/config.json   (通用 权重: models/)
         <dir>/<repo>/config.json          (量化 产物: quant/, 平铺)
    """
    out = []
    exclude = []
    for d in (exclude_dirs or []):
        d = os.path.expanduser(d or "")
        if d and os.path.isdir(d):
            exclude.append(d)
    if mtype_cap is None:
        try:
            from server import MTYPE_CAP
            mtype_cap = MTYPE_CAP
        except Exception:
            mtype_cap = {}
    yidx = yaml_index()
    for d in (dirs or []):
        root = os.path.expanduser(d)
        if not os.path.isdir(root):
            continue
        try:
            kids = sorted(os.listdir(root))
        except Exception:
            continue
        for org in kids:
            op = os.path.join(root, org)
            if not os.path.isdir(op) or org.startswith("."):
                continue
            # 平铺 布局: <dir>/<repo>/config.json
            if _read_cfg(op) is not None:
                e = _entry(op, "", org, yidx, mtype_cap, exclude)
                if e:
                    out.append(e)
                continue
            # org/repo 布局: <dir>/<org>/<repo>/config.json
            try:
                repos = sorted(os.listdir(op))
            except Exception:
                continue
            for repo in repos:
                rp = os.path.join(op, repo)
                if not os.path.isdir(rp):
                    continue
                e = _entry(rp, org, repo, yidx, mtype_cap, exclude)
                if e:
                    out.append(e)
    return _dedupe_ids(out)

