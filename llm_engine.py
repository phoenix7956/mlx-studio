"""我们 自己 的 本 地 大 模 型 引 擎 — Apple MLX 本 体 + mlx_lm, 全 在 本 地.

内存纪律: load/unload 与 engine.Engine 一致, 必须 gc + mx.clear_cache,
否则反复 load 堆冷页 (compressor 52G 真凶)."""
import os, gc, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from engine import _free
# Qwen3-0.8B-MLX 是 vision 重包 (mlx_lm 加载不到), 改走纯 Qwen3-0.8B-4bit
# (mlx-community 量化, 两边内核一致). 路径可被 H3M_LLM 覆盖.
# 默认 Qwen3-4B (2026-11-10 魔塔 mlx-community/Qwen3-4B-4bit 拉完, 2.1G).
# 0.8B 目录保留为 fallback: 4B 不在就回 0.8B (vision 重包加载不到, 但有 0.8B-4bit 纯包).
_DEFAULT = os.path.expanduser("~/.ours/models/mlm/Qwen3-4B-MLX")
_FALLBACK = os.path.expanduser("~/.ours/models/mlm/Qwen3-0.8B-4bit")
MODEL = os.environ.get("H3M_LLM", _DEFAULT if os.path.isdir(_DEFAULT) else _FALLBACK)


def _model_id_from_path(p):
    """权重 目录 名 -> 模型 卡 的 id (Qwen3-4B-MLX -> qwen3-4b)."""
    base = os.path.basename(os.path.normpath(p)).lower()
    for suf in ("-mlx-serve", "-mlx", "_mlx"):
        if base.endswith(suf):
            base = base[: -len(suf)]
            break
    return base


MODEL_ID = _model_id_from_path(MODEL)

# 默认 思考 预算 (客户端 没 指定 reasoning_effort 时 用)
DEFAULT_THINK_BUDGET = 1024


# ---- 工具调用 (Qwen 模板 的 <tool_call>{...}</tool_call>) ----------------------
import re as _re
_TOOLCALL_RE = _re.compile(r"<\s*tool_call\s*>\s*(\{.*?\})\s*<\s*/\s*tool_call\s*>", _re.S)


def _norm_tools_for_template(tools):
    """把 各种 形状 的 工具 定义 归一成 Qwen 模板 认得 的 {type,function{...}}."""
    out = []
    for t in (tools or []):
        if not isinstance(t, dict):
            continue
        if isinstance(t.get("function"), dict):
            fn = dict(t["function"])
            fn.setdefault("name", t.get("name") or "")
            fn.setdefault("description", t.get("description") or "")
            params = fn.get("parameters")
            if not params:
                params = fn.get("input_schema") or t.get("input_schema") or fn.get("parameters")
            if params:
                fn["parameters"] = params
            out.append({"type": "function", "function": fn})
        elif t.get("name"):
            fn = {"name": t.get("name") or "",
                  "description": t.get("description") or ""}
            params = t.get("parameters") or t.get("input_schema")
            if params:
                fn["parameters"] = params
            out.append({"type": "function", "function": fn})
    return out


def extract_tool_calls(text):
    """从 模型 输出 里 抠出 <tool_call>{...}</tool_call> ⇒ OpenAI 形状 的 tool_calls.

    返回 (干净正文, tool_calls 列表). 客户端 (盘古 等) 认 的 是 OpenAI 的
    choices[0].message.tool_calls —— 不 转换 的话 客户端 只 看到 一段 文本.
    """
    import json
    calls = []
    def _sub(m):
        raw = m.group(1)
        try:
            obj = json.loads(raw)
        except Exception:
            try:
                obj = json.loads(json.dumps(raw))
            except Exception:
                return m.group(0)
        if not isinstance(obj, dict):
            return m.group(0)
        name = obj.get("name") or (obj.get("function") or {}).get("name")
        if not name:
            return m.group(0)
        args = obj.get("arguments")
        if args is None:
            args = (obj.get("function") or {}).get("arguments")
        if isinstance(args, (dict, list)):
            args = json.dumps(args, ensure_ascii=False)
        if args is None:
            args = "{}"
        calls.append({"type": "function",
                      "function": {"name": str(name), "arguments": str(args)}})
        return ""
    try:
        clean = _TOOLCALL_RE.sub(_sub, text or "")
    except Exception:
        clean = text or ""
    return clean, calls

class LLMEngine:
    # 模型 卡 的 id (装 的 是 哪 一 份 权重) —— /v1/models 的 loaded 态 按 它 算,
    # 不 能 按 "llm 引擎 在 不 在" 算 (否则 目录 里 所有 LLM 都 显示 loaded).
    model_id = MODEL_ID

    def __init__(self, path=None, model_id=None):
        self.model=None; self.tokenizer=None
        self.last_info={}          # 最近 一 次 生成 的 元信息 (phase/truncated)
        # 前缀 KV 缓存 (2026-12-13): 盘古 每 轮 的 system prompt 是 **同一个**
        # (24K 字符), 每 轮 只 多 几 行 对话 ⇒ 那 一 大坨 算 一次 就 够.
        # 没有 它, 每 轮 白付 40~72s prefill (实测 20K prompt → 首字 39~72s).
        self._pcache=None          # KV cache (list)
        self._pcache_ids=[]       # 缓存 里 现在 装 着 的 token
        self._pcache_model=""      # 缓存 属于 哪个 模型 (换模型 必须 丢)
        # path: 「加载 / 更换」 时 用户 指定 的 那 一 份 权重 目录 (不 给 就 用 默认 的 Qwen3-4B)
        self.path = path or MODEL
        if model_id: self.model_id = model_id
    # 多模态 (VLM) 模型: 上游 新 架构, 走 补丁 版 mlx-vlm 的 独立 进程
    VLM_MODEL_TYPES = ("qwen4_moe", "qwen4_moe_text", "inkling2_loop")

    def _vlm_kind(self):
        """这份 权重 是不是 多模态 新 架构 (要 走 mlx-vlm 而不是 mlx_lm)."""
        try:
            import json as _json
            cfg = _json.load(open(os.path.join(self.path, "config.json")))
            return cfg.get("model_type") or ""
        except Exception:
            return ""

    def _vlm_proc(self):
        """(重)起 一个 多模态 worker 进程 —— 模型 常驻, 请求 只 传 文本."""
        import subprocess
        proc = getattr(self, "_vlm_p", None)
        if proc is not None and proc.poll() is None:
            return proc
        worker = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mlxvlm_worker.py")
        proc = subprocess.Popen([sys.executable, worker], stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, stderr=sys.stderr,
                                text=True, bufsize=1)
        self._vlm_p = proc
        import json as _json
        proc.stdin.write(_json.dumps({"cmd": "load", "path": self.path}) + "\n")
        proc.stdin.flush()
        line = proc.stdout.readline()
        try:
            rep = _json.loads(line)
        except Exception:
            rep = {"ok": False, "error": line[:200]}
        if not rep.get("ok"):
            raise RuntimeError("多模态 引擎 装载 失败: %s" % rep.get("error"))
        return proc

    def _vlm_generate(self, prompt, max_tokens, temp):
        import json as _json
        proc = self._vlm_proc()
        proc.stdin.write(_json.dumps({"cmd": "gen", "prompt": prompt,
                                     "max_tokens": int(max_tokens), "temp": temp}) + "\n")
        proc.stdin.flush()
        line = proc.stdout.readline()
        rep = _json.loads(line)
        if not rep.get("ok"):
            raise RuntimeError("多模态 生成 失败: %s" % rep.get("error"))
        return rep.get("text", "")

    def load(self):
        if self.model: return
        # 反复 load 堆冷页防护: 先卸干净旧引用, 再 load
        self._drop()
        # 架构 别名 (qwen4_moe -> qwen4_exp 之类) —— 装进 mlx_lm 的 解析 表
        try:
            import mlx_scan
            mlx_scan.apply_mlx_lm_remapping()
        except Exception:
            pass
        # mlx_lm.load() 把绝对路径当成 HF repo 报 401/校验错 — 本地目录必须走底层 API.
        from pathlib import Path as _Path
        from mlx_lm.utils import load as _mlx_load
        mp=_Path(self.path)
        # 先探 config; 若没有就自动从 model.safetensors 推 (mlx-lm 量化包自带 mlm meta)
        cfg_path=mp/"config.json"
        if not cfg_path.exists():
            # 兜底: 写最小 Qwen3-0.6B 架构 (0.8B 用 0.6B 的 config)
            import json as _json
            cfg={"architectures":["Qwen3ForCausalLM"],
                 "hidden_size":1024,"intermediate_size":3072,
                 "num_attention_heads":16,"num_hidden_layers":36,"num_key_value_heads":8,
                 "head_dim":64,"max_position_embeddings":32768,
                 "rms_norm_eps":1e-06,"vocab_size":151936,
                 "tie_word_embeddings":True,"model_type":"qwen3",
                 "rope_theta":5000000,"mlf_config":"mlx"}
            cfg_path.write_text(_json.dumps(cfg))
            print(f"[llm_engine] 写 兜 底 config -> {cfg_path}", file=sys.stderr, flush=True)
        if self._vlm_kind() in self.VLM_MODEL_TYPES:
            # 多模态 新 架构: 交给 补丁 版 mlx-vlm 的 worker 进程 (主 venv 的 mlx-lm 不认)
            self._vlm_proc()
            return
        self.model,self.tokenizer=_mlx_load(str(mp), lazy=False)
        gc.collect()
    def _drop(self):
        # 多模态 (VLM) 走 的 是 独立 worker 进程 —— 权重 装 在 那 个 进程 的 地址 空间 里.
        # 这里 只 del 引用 的话, worker 还 活着, 那 一 份 权重 (20G+ 量级) 永远 回 不 来:
        #   机器 内存 被 吃 住 → 后 面 的 出片 被 内存 护栏 拦 住 (504 内存不够出片),
        #   而 「模型」页 上 显示 的 是 已 卸载 —— 状态 和 实际 对 不 上.
        # 所以 卸载 必须 把 worker 进程 一起 收 掉.
        proc = getattr(self, "_vlm_p", None)
        if proc is not None:
            try:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=10)
                    except Exception:
                        proc.kill()
            except Exception:
                pass
            self._vlm_p = None
        if self.model is not None:
            del self.model; self.model=None
        if self.tokenizer is not None:
            del self.tokenizer; self.tokenizer=None
        # 前缀 缓存 跟着 权重 一起 丢 (否则 缓存 里 的 KV 对不上 新 权重)
        self._pcache=None; self._pcache_ids=[]; self._pcache_model=""
        _free()
    def unload(self):
        self._drop()
    # ---- 生成: 思考 预算 与 正文 预算 分 开 ----
    #
    # Qwen3 这 类 模型 会 先 吐 一大段 <think>...</think> 再 给 正文.
    # 如果 把 客户端 给 的 max_tokens 全 让 给 思考, 回答 就 是 空 的 ——
    # 这是 mlx-serve 这 类 服务 最 常见 的 "模型 不 回话" 故障.
    # 所以 我们 把 token 预算 拆 两 份 (与 原版 reasoning_effort 语义 对齐):
    #   think_budget: 思考 阶段 的 上限 (由 reasoning_effort 决定)
    #   max_tokens:   正文 阶段 的 上限 (客户端 给 的 值, 语义 不 变)
    PROBE_TOKENS = 24        # 前 N 个 token 没 <think> -> 认定 模型 不 思考
    MIN_NEW_TOKENS = 4       # 前 N 个 生成 token 禁 EOS (防 "模型 首 token 就 结束" -> 空 回答)

    # ---------------- 前缀 KV 缓存 (2026-12-13) ----------------
    def _cache_prompt_ids(self, prompt):
        """把 prompt 文本 变成 token ids (跟 mlx_lm 的 编码 口径 一致)."""
        tok = self.tokenizer
        bos = getattr(tok, "bos_token", None)
        add_special = (bos is None) or (not str(prompt).startswith(str(bos)))
        try:
            ids = tok.encode(prompt, add_special_tokens=add_special)
        except TypeError:
            ids = tok.encode(prompt)
        return [int(x) for x in ids]

    def _reuse_prefix_cache(self, prompt):
        """复用 上一轮 的 KV 缓存: 返回 (要 送进 模型 的 token, generate 的 kwargs).

        mlx_lm 的 generate_step 约定: **prompt_cache 里 已经 装 着 的 前缀 不用 再 算**,
        prompt 只 传 **新增 的 那 一段**. 所以:
          1. 算 新旧 prompt 的 公共 前缀 长度 n
          2. 把 缓存 裁剪 到 n (裁不掉 ⇒ 这轮 不 用 缓存)
          3. prompt 只 传 ids[n:]
        """
        from mlx_lm.models.cache import (make_prompt_cache, trim_prompt_cache,
                                        can_trim_prompt_cache)
        ids = self._cache_prompt_ids(prompt)
        mid = str(self.model_id or "")
        if self._pcache is None or self._pcache_model != mid:
            # 换模型 ⇒ 旧 缓存 作废
            self._pcache = make_prompt_cache(self.model)
            self._pcache_ids = []
            self._pcache_model = mid
        n = 0
        for a, b in zip(self._pcache_ids, ids):
            if a != b:
                break
            n += 1
        if n < len(self._pcache_ids):
            if not can_trim_prompt_cache(self._pcache):
                # 这个 模型 的 cache 裁不动 (RotatingKVCache 等) ⇒ 这轮 老老实实 重算
                self._pcache = make_prompt_cache(self.model)
                self._pcache_ids = []
                n = 0
            else:
                trim_prompt_cache(self._pcache, len(self._pcache_ids) - n)
        self._pcache_ids = ids[:n]
        if n >= len(ids):
            # 完全 一样 的 prompt ⇒ 没有 新 token 可 送 ⇒ 至少 送 1 个 (模型 要 有 输入)
            return [ids[-1]] if ids else [], {"prompt_cache": self._pcache}
        return ids[n:], {"prompt_cache": self._pcache}

    def _commit_prefix_cache(self, ids, gen_ids):
        """生成 完 把 缓存 里 的 token 记 下来 (下一轮 好 对 前缀)."""
        try:
            self._pcache_ids = list(ids) + list(gen_ids)
        except Exception:
            self._pcache_ids = []

    def _raw_stream(self, prompt, budget, temp=0.6, top_p=0.9, top_k=0):
        """底层 生成: 逐 片段 yield, 只 管 EOS 停, 不 做 任何 拆分."""
        from mlx_lm.generate import stream_generate
        from mlx_lm.sample_utils import make_sampler
        eos_ids = self._eos_ids()
        s = make_sampler(
            float(temp), float(top_p), 0.0, int(top_k), 0,
            xtc_probability=0.0, xtc_threshold=0.1,
            xtc_special_tokens=eos_ids or None,
        )
        # 采样 是 随机 的 (temp 0.6): Qwen3 在 /no_think 下 有 20~30% 概率
        # 首 token 就 吐 <|im_end|> —— 整个 回答 就 是 空 的 (用户 看到 的 是 "模型 不 回话").
        # 所以 前 MIN_NEW_TOKENS 个 生成 token 把 EOS 禁掉 (vLLM 的 min_tokens 语义).
        plen = None
        try:
            plen = len(self.tokenizer.encode(prompt))
        except Exception:
            plen = None
        lp = self._no_eos_processor(plen)
        eos_set = set(eos_ids or [])
        # —— 前缀 缓存: 公共 前缀 不 重算 ——
        _gen_kwargs = {}
        _prompt_arg = prompt
        try:
            _prompt_arg, _gen_kwargs = self._reuse_prefix_cache(prompt)
        except Exception:
            _prompt_arg, _gen_kwargs = prompt, {}
        _gen_ids = []
        for tok in stream_generate(self.model, self.tokenizer, _prompt_arg,
                                  max_tokens=max(1, int(budget)), sampler=s,
                                  logits_processors=([lp] if lp else None),
                                  **_gen_kwargs):
            try:
                _t = getattr(tok, "token", None)
                if isinstance(_t, int):
                    _gen_ids.append(_t)
                elif isinstance(_t, (list, tuple)):
                    _gen_ids.extend([x for x in _t if isinstance(x, int)])
            except Exception:
                pass
            tid = tok.token
            # 用 mlx_lm 自己 的 流式 detokenizer: 它 会 把 跨 token 的 多字节 字符
            # (中文/emoji) 攒 齐 再 吐. 自己 decode([tid]) 会 把 一个 字 拆 成
            # 几个 坏 字节 -> "等" 变成 "���" (控制台 里 能 看到 豆腐块).
            piece = getattr(tok, "text", None)
            if piece is None:
                piece = ""
            is_eos = False
            if isinstance(tid, int):
                is_eos = tid in eos_set
            elif isinstance(tid, list):
                is_eos = any(t in eos_set for t in tid)
            elif isinstance(tid, str):
                piece = piece or tid
            else:
                pass
            if piece:
                yield piece
            if is_eos:
                break
        # 生成 完 ⇒ 缓存 里 现在 装 着 的 是 [公共前缀 + 这次生成的 token]
        try:
            base = list(self._pcache_ids)
            self._pcache_ids = base + list(_gen_ids)
        except Exception:
            pass

    def _no_eos_processor(self, plen):
        """logits 处理器: 前 MIN_NEW_TOKENS 个 生成 token 禁掉 EOS."""
        eos_ids = self._eos_ids()
        if not eos_ids:
            return None
        try:
            import mlx.core as mx
        except Exception:
            return None
        eos_arr = mx.array(list(eos_ids))
        cache = {}

        def lp(tokens, logits):
            try:
                n = int(tokens.shape[-1])
            except Exception:
                return logits
            if plen is not None and n - plen >= self.MIN_NEW_TOKENS:
                return logits
            v = int(logits.shape[-1])
            m = cache.get("m")
            if m is None or m.shape[-1] != v:
                idx = mx.arange(v)
                m = mx.any(mx.equal(idx[:, None], eos_arr[None, :]), axis=1)
                cache["m"] = m
            neg = mx.full(logits.shape, mx.finfo(logits.dtype).min, logits.dtype)
            return mx.where(m, neg, logits)

        return lp

    def _iter(self, prompt, max_tokens, think_budget=DEFAULT_THINK_BUDGET, temp=0.6,
               top_p=0.9, top_k=0):
        """带 思考 预算 的 生成 (stream 与 generate 共用 同一 套 语义).

        think_budget > 0 : 先 给 思考 预算, </think> 出现 后 再 给 正文 max_tokens
        think_budget == 0: 单 阶段, 预算 全 给 正文
        temp == 0.0      : 贪心 解码 (摘要 这 类 需要 忠实 于 原文 的 任务 用)
        结束后 self.last_info = {"phase","truncated","tokens"}, api 层 据此 定 finish_reason.
        """
        self.load()
        max_tokens = max(1, int(max_tokens))
        think_budget = int(think_budget or 0)
        # 兜底 重试: 生成 出 的 是 空 的 -> 换 次 采样 再 来 (随机 采样, 第二次 基本 会 出 内容)
        # ⚠️ 重试 时 **思考 预算 要 抬高** (2026-12-04 实测 踩 到 的):
        #   思考 阶段 超 预算 就 break, 后面 的 正文 预算 根本 用 不上 ⇒ 正文 空。
        #   而 模型 思考 长度 本身 有 波动 —— 同一个 prompt, 这次 思考 800 token 够,
        #   下次 可能 要 1200 ⇒ 光 "重采样" 不 一定 管用, 得 同时 给 更宽 的 思考 预算。
        #   阶梯: 1× → 3× (封顶 4096), 两 轮 之内 覆盖 绝大多数 情况。
        for attempt in range(2):
            budget = think_budget if attempt == 0 else min(think_budget * 3, 4096)
            if think_budget <= 0:
                acc = ""
                for piece in self._raw_stream(prompt, max_tokens, temp=temp,
                                              top_p=top_p, top_k=top_k):
                    acc += piece
                    yield piece
                self.last_info = {"phase": "answer", "truncated": False, "tokens": len(acc)}
            else:
                total = budget + max_tokens
                acc = ""
                ntok = 0
                phase = "probe"
                phase_start = 0
                truncated = False
                closed = False
                flushed = False
                pending = []
                for piece in self._raw_stream(prompt, total, temp=temp,
                                              top_p=top_p, top_k=top_k):
                    acc += piece
                    ntok += 1
                    pending.append(piece)
                    if not closed and "</think>" in acc:
                        closed = True
                        if phase != "answer":
                            phase = "answer"
                            phase_start = ntok
                        continue
                    if phase == "probe":
                        if "<think>" in acc:
                            phase = "think"
                            phase_start = ntok
                        elif ntok >= self.PROBE_TOKENS:
                            # 模型 没 吐 <think> -> 当 它 不 思考, 后面 都 算 正文
                            phase = "answer"
                            phase_start = ntok
                    # 只 有 真的 见到 正文 才 吐 给 上层 —— 思考 阶段 的 片段 先 攒着:
                    # 万一 思考 吃光 预算 只 剩 一个 没闭合 的 <think> (正文 是 空 的),
                    # 攒着 就 可以 干净 地 丢掉 重来, 不 会 把 半截 思考 吐 出去。
                    if phase == "answer":
                        tail = acc.split("</think>", 1)[-1] if closed else acc
                        if tail.strip():
                            if not flushed:
                                flushed = True
                                for p in pending:
                                    yield p
                                pending = []
                            else:
                                yield piece
                    if phase == "think":
                        if ntok - phase_start >= budget:
                            truncated = True
                            break
                    elif phase == "answer":
                        if ntok - phase_start >= max_tokens:
                            truncated = True
                            break
                self.last_info = {"phase": phase, "truncated": truncated, "tokens": ntok}
            # 「有 正文」才 算 成功 —— **不能** 看 原始 文本 是不是 空:
            #   思考 阶段 超 预算 被 截断 时, 原始 文本 里 只有 一个 没闭合 的 <think>,
            #   它 是 非空 的, 但 **正文 是 空 的** (api 层 split 出来 content 就是 "")。
            #   原来 这里 用 `if acc.strip(): return` 判 非空 ⇒ 这种 情况 不 重试,
            #   于是 客户端 收到 一个 content 为空 的 回执 —— "模型 不 回话"。
            answer = acc
            if "</think>" in answer:
                answer = answer.split("</think>", 1)[1]
            elif "<think>" in answer:
                answer = ""      # 没闭合 的 思考 => 正文 空
            if answer.strip():
                return
            # 正文 空 -> 换 次 采样 重来 (片段 都 攒在 pending 里, 没吐 出去)

    def generate(self, prompt, max_tokens=256, think_budget=DEFAULT_THINK_BUDGET, temp=0.6,
                 top_p=0.9, top_k=0):
        """非流式 生成: 返回 原始 文本 (含 <think> 标签), 由 api 层 拆 思考/正文."""
        if self._vlm_kind() in self.VLM_MODEL_TYPES:
            self.load()
            return self._vlm_generate(prompt, max_tokens, temp)
        return "".join(self._iter(prompt, max_tokens, think_budget, temp=temp,
                                  top_p=top_p, top_k=top_k))

    def stream(self, prompt, max_tokens=256, think_budget=DEFAULT_THINK_BUDGET, temp=0.6,
               top_p=0.9, top_k=0):
        """逐 片段 产出 (给 chat/completions 与 /v1/messages 的 SSE)."""
        # 多模态 (VLM) 模型 走 worker 进程：它 没有 mlx_lm 的 tokenizer，直接进
        # _iter/_raw_stream 会 `TokenizerWrapper(None)` → "'NoneType' object has
        # no attribute 'decode'" (2026-12-17 线上 err.log 里 两次)。
        if self._vlm_kind() in self.VLM_MODEL_TYPES:
            self.load()
            text = self._vlm_generate(prompt, max_tokens, temp)
            if text:
                yield text
            return
        for piece in self._iter(prompt, max_tokens, think_budget, temp=temp,
                                top_p=top_p, top_k=top_k):
            yield piece

    def chat_prompt(self, messages, tools=None, enable_thinking=True):
        """用 模型 自带 的 chat template 组 prompt (没有 template 时 回退 朴素 拼接)."""
        self.load()
        try:
            import json as _json
            msgs = []
            for m in messages or []:
                role = m.get("role", "user")
                content = m.get("content")
                if isinstance(content, list):
                    parts = []
                    for x in content:
                        if not isinstance(x, dict):
                            continue
                        if x.get("type") == "text":
                            parts.append(x.get("text", ""))
                        elif x.get("type") == "image_url":
                            parts.append("[image]")
                    content = " ".join(p for p in parts if p)
                msgs.append({"role": role, "content": str(content or "")})
            tpl = getattr(self.tokenizer, "apply_chat_template", None)
            if tpl is not None:
                # ⚠ tools 必须 **交给模板** (Qwen 系 模板 有 render_tools 宏: 把 工具
                #   签名 渲染 进 <tools>…</tools>, 并 让 模型 进入 工具调用 模式,
                #   输出 <tool_call>{…}</tool_call>)。
                #   以前 只 把 工具 当 中文 散文 拼 在 prompt 尾巴上 ⇒ 模型 根本
                #   不知道 自己 该 调 工具, 只会 写 一大段 英文 自言自语; 那段 还在
                #   <think> 里 ⇒ 客户端 丢弃 思考 后 收到 "0 正文 0 工具" ⇒ 熔断。
                tpl_kwargs = {}
                if tools:
                    tpl_kwargs["tools"] = _norm_tools_for_template(tools)
                try:
                    out = tpl(msgs, tokenize=False, add_generation_prompt=True, **tpl_kwargs)
                except TypeError:
                    # 模板 不认 tools 参数 (老 模板) ⇒ 退回 散文 兜底
                    out = tpl(msgs, tokenize=False, add_generation_prompt=True)
                    if tools:
                        out += ("\n\n可用工具(JSON): "
                                + _json.dumps(tools, ensure_ascii=False))
                if out:
                    return out
        except Exception as e:
            print("[llm_engine] chat template 失败 (%s), 回退 ChatML" % e,
                  file=sys.stderr, flush=True)
        # tokenizer 没 带 chat_template (我们 的 MLX 量化 包 常常 不带) 时:
        # Qwen 系 用 标准 ChatML, 别的 型号 仍 回退 朴素 拼接
        if self._is_chatml():
            out = []
            for m in msgs:
                out.append("<|im_start|>%s\n%s<|im_end|>\n" % (m.get("role", "user"),
                                                                 m.get("content", "")))
            # Qwen3 的 思考 标签 是 模型 自己 吐 的 (<think>...</think>).
            # 关 思考 的 官方 做法: 在 最后 一条 用户 消息 末尾 加 /no_think
            # (模型 会 吐 一个 空 的 <think></think>, 然后 直接 给 答案).
            if not enable_thinking:
                for i in range(len(out) - 1, -1, -1):
                    if "user\n" in out[i]:
                        out[i] = out[i].replace("<|im_end|>", "/no_think<|im_end|>")
                        break
            if not enable_thinking:
                # 官方 模板 的 关 思考 形态: 预 闭合 一个 空 的 思考 块.
                # 不 这样 做, 模型 会 吐 孤零零 的 </think> (没 配对 的 开 标签),
                # 正文 里 就 会 混 进 标签 碎片.
                out.append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
            else:
                out.append("<|im_start|>assistant\n")
            return "".join(out)
        sys_txt = ""
        turns = []
        for m in msgs:
            if m.get("role") == "system":
                sys_txt += str(m.get("content", "")) + "\n"
            else:
                turns.append("%s: %s" % (m.get("role", "user"), m.get("content", "")))
        return (sys_txt.strip() + "\n" if sys_txt else "") + "\n".join(turns)

    def _is_chatml(self):
        """模型 是 不是 Qwen 系 (要 用 ChatML 模板)."""
        try:
            cfg = os.path.join(self.path, "config.json")
            import json as _json
            c = _json.load(open(cfg))
            mt = str(c.get("model_type") or "")
            return mt.startswith("qwen")
        except Exception:
            return False

    def _eos_ids(self):
        """停止 token 集合: tokenizer 自带 的 eos + ChatML 的 <|im_end|>.

        注意: <think> / </think> 绝对 不能 当 EOS ——
        Qwen3 的 思考 块 结束 标记 后面 还有 正文, 当 EOS 会 让 回答 直接 变 空.
        """
        ids = []
        try:
            ids.extend(list(getattr(self.tokenizer, "eos_token_ids", None) or []))
        except Exception:
            pass
        for tokstr in ("<|im_end|>", "<|endoftext|>"):
            try:
                enc = self.tokenizer.encode(tokstr, add_special_tokens=False)
                if isinstance(enc, list):
                    ids.extend(enc)
                elif isinstance(enc, int):
                    ids.append(enc)
            except Exception:
                pass
        out = []
        for i in ids:
            if i not in out:
                out.append(i)
        return out

    def tokenize(self, text):
        """文本 -> token id 列表 (原版 /v1/tokenize)."""
        self.load()
        enc = self.tokenizer.encode(text, add_special_tokens=False)
        if isinstance(enc, dict):
            enc = enc.get("input_ids", [])
        return list(enc)

    def detokenize(self, ids):
        """token id 列表 -> 文本 (原版 /v1/detokenize)."""
        self.load()
        return self.tokenizer.decode(list(ids))
