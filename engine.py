"""我们 自己 的 mlx_server 推理 引擎 — Apple MLX 本体 + 开源 port, 不 碰 闭源.
会 话 内 DiT(4bit 25G) 常 驻; 出 片 时 调 port 的 pipeline (临 时 载 TE/VAE), 出 完 卸.
峰 值 只 在 出 片 那 几 分 钟, 不 是 长 时 驻 留 87G."""
import os, sys, time, gc
try:
    import mlx_paths
except Exception:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import mlx_paths
# 内 核 一 份, 机 器 无 关 — 默 认 走 我 们 共 用 的 ~\.ours 布 局 (两台机 都 有 这 条 路).
# 本 机 开 发 覆 盖: H3M_PORT_DIR / H3M_MLX_ROOT / H3M_QUANT_DIR (指 到 本 机 权 重 路 径).
PORT = os.environ.get("H3M_PORT_DIR", os.path.expanduser("~/.ours/rea-ours/_vendor/minimax-h3_mlx_src"))
if PORT not in sys.path: sys.path.insert(0, PORT)
MLX_ROOT = os.environ.get("H3M_MLX_ROOT", mlx_paths.model_dir("MiniMax", "MiniMax-H3", "FL2VA"))
QUANT_DIR = os.environ.get("H3M_QUANT_DIR", mlx_paths.quant_dir("h3-mlx-4bit"))
# 文字塔 的 量化 权重 目录 (空 = 用 原始 bf16 的 48.7G).
# 出片 机 96G: DiT 24G + 文字塔 48.7G + VAE 9.7G = 82G 常驻, 激活 只 剩 十几 G →
# 长 一点 的 片 子 一 顶 就 把 系统 推进 压缩器, 每 步 从 28 秒 变 120 秒.
# 量化 后 文字塔 ~24G (8bit) / ~14G (4bit) —— 见 tools/quantize_te.py.
def _pick_te_quant_dir():
    """文字塔 量化 目录 —— 没 显式 指定 就 自动 挑 一个 存在 的.

    优先 4bit (~15G): 出片 机 96G, 常驻 要 留 得下 激活 的 余量.
    DiT 23.5G + 文字塔 15G = 38.5G, 再 加 激活 ~13G = 51.5G,
    远 在 GPU 建议 工作集 (77.8G) 之内 → macOS 不 会 启动 压缩器.
    """
    env = os.environ.get("H3M_TE_QUANT_DIR", "").strip()
    if env and os.path.isdir(env):
        return env
    if env:
        # ⚠ env.sh 里 写 的 目录 可能 已经 被 挪 走 (8bit 那份 量化 到 Trash 了).
        #   直接 照 用 → 文字塔 装 不 上 → 出片 直接 挂. 宁可 自动 挑 一个 存在 的.
        print("[engine] H3M_TE_QUANT_DIR=%s 不存在 —— 自动 挑 一个" % env,
              file=sys.stderr, flush=True)
    base = os.path.dirname(os.path.abspath(QUANT_DIR))
    for name in ("h3-te-4bit", "h3-te-8bit"):
        cand = os.path.join(base, name)
        if os.path.isdir(cand):
            return cand
    return ""


TE_QUANT_DIR = _pick_te_quant_dir()


def _te_bits():
    """文字塔 量化 位数 (从 目录 名 推; 不是 量化 目录 = 0)."""
    b = os.path.basename(os.path.normpath(TE_QUANT_DIR or "")).lower()
    for pre in ("h3-te-", "h3_te_"):
        if b.startswith(pre):
            tail = b[len(pre):]
            if tail.endswith("bit"):
                try:
                    return int(tail[:-3])
                except ValueError:
                    return 0
    return 0


def _release_te_default():
    """文字塔 要 不 要 在 DiT 循环 期间 放 掉.

    ⚠ 这 是 长批次 (20 分钟 = 240 条 5 秒片) 的 **关键** 一个 决定:
       每 条 片 子 结束 都 放 掉 文字塔 → 下 一 条 又 装 回来 = 每 条
       **装载 + 释放** 一 份 15~48G 的 权重. 那 个 churn 就是 长批次
       内存 压力 的 主 源 (装 的 瞬间 尖峰, 释放 完 缓存 里 还 留着
       一 份, 下一 条 再 装 一 份 → 越 跑 RSS 越 高).
    量化 到 4bit 之后 (15G), 常驻 完全 装得 下 → **不 再 每 条 重 装**:
       常驻 = DiT 23.5G + 文字塔 15G = 38.5G, DiT 循环 峰值 ~51.5G,
       在 77.8G 的 线 以内 → 不 触发 压缩器, 每 条 的 耗时 也 就 平 了.
    没 量化 (bf16 48.7G) 还是 老 行为 (放 掉) —— 那 个 装 不 下.
    """
    v = os.environ.get("H3M_RELEASE_TE", "").strip()
    if v:
        return v
    return "0" if _te_bits() and _te_bits() <= 4 else "1"


def _release_vae_default():
    """VAE 要 不 要 在 DiT 循环 之前 下线.

    ⚠ 2026-11-28 实测 (249): **放 VAE 本身 就 是 死 等 的 触发 条件** ——
       放 VAE = 把 8.1G 的 Metal buffer 还 给 驱动, 那个 dealloc 在 IOGPU 里
       会 挂 住 (iokit_user_client_trap 不 返回), 紧接 着 的 DiT 第一步
       就 永远 等 不 到 完成 信号 (GPU 0%, CPU 也 不 忙).
       实测: 只 装 DiT (24,452 行) 跑 得 好 好 的; 一 走 完整 管道 (放 VAE 之后)
       5 秒 的 片 (14,854 行) 就 卡 死.

    量化 文字塔 (4bit ~14G) 出来 之后, 内存 腾 出 了 32G —— **够 一直 带着 VAE**:
        DiT 23.5G + 文字塔 14.2G + VAE 9.7G = 47.4G 常驻
        + 激活 (5 秒片 ~2G, 大画布 ~10G) + 缓存 8G = 57~65G < 68G 上限
    所以 默认 **不 放 VAE** (H3M_RELEASE_VAE=0), 少 一 次 8.1G 的 分配/释放 抖动.
    没 量化 文字塔 (bf16 48.7G) 还是 老 行为 —— 那 个 装 不 下.
    """
    v = os.environ.get("H3M_RELEASE_VAE", "").strip()
    if v:
        return v
    return "0" if _te_bits() and _te_bits() <= 4 else "1"


def _pool_default():
    """段 间 卸载 的 模式: 权重 留 池 里, 还是 每段 全 卸.

    "pool" (默认): **权重 (DiT/文字塔/VAE) 留 池 里** —— 只 卸 这段 的 临时 态
                    (激活/条件向量/中间 buffer). 下一段 直接 接着 用, 不 重 装.
    "full": 老 行为 —— 段 结束 把 模型/塔/VAE 全 卸, 下一段 从 磁盘 重 装.

    ⚠⚠ 为什么 默认 改 成 pool (2026-12-06, 249 实测 + 本机 复现):
       **每段 全量 重装 权重 = 每段 重搬 39G** → 驱动 的 分配/释放 churn 一段 一段 累积
       → 每步 越 越 慢, 确定性 复现 (249, 05:20 和 06:09 两次 冷启, 曲线 一模一样):
           15.7 → 22.2 → 28.2 → 31.6 → 82.4 → 122.7 秒/步 → 死等 (Device Util 0%).
       池 里 的 权重 是 **常数** (38G), 不 随 段 数 增长 —— 内存 压力 不 累积.
       真正 会 累积 的 是 **段 的 临时 态**, 那 一 部分 照样 每段 卸 掉 (见 unload_segment).
    """
    v = os.environ.get("H3M_SEGMENT_POOL", "").strip().lower()
    if v in ("1", "true", "yes", "pool"):
        return "pool"
    if v in ("0", "false", "no", "full"):
        return "full"
    return "pool"


def _new_text_encoder(load_vision):
    """建 文字塔 —— 有 量化 权重 就 用 量化 的 (config/tokenizer 仍然 走 原目录)."""
    from minimax_h3_mlx.text_encoder import MiniMaxH3TextEncoder
    from pathlib import Path
    src = Path(MLX_ROOT) / "text_encoder"
    if TE_QUANT_DIR and os.path.isdir(TE_QUANT_DIR):
        return MiniMaxH3TextEncoder(TE_QUANT_DIR, load_vision=load_vision, source_dir=src)
    return MiniMaxH3TextEncoder(src, load_vision=load_vision)


def _model_id_from_quant(p):
    """量化 目录 名 -> 模型 卡 的 id (h3-mlx-4bit -> h3-4bit)."""
    base = os.path.basename(os.path.normpath(p)).lower()
    for pre in ("h3-mlx-", "h3_"):
        if base.startswith(pre):
            return "h3-" + base[len(pre):]
    return base


def _encode_scatter(te, prompt, images):
    """照 port 的 encode 流程 走 一遍, 但 视觉特征 用 masked_scatter 回填.

    port 原样 用 mx.where(image_mask[..., None], hidden[None], inputs_embeds) ——
    两个 形状 广播 不 了 (seq_len 含 文本 token, hidden 只有 图 token).
    mlx_vlm 自己 是 按 位置 填 (masked_scatter), 这里 照 抄.
    """
    import mlx.core as mx
    import numpy as np
    from mlx_vlm.models.qwen3_vl.language import LanguageModel

    input_ids, token_tags, vision_inputs = te.build_request(prompt, images)
    pixel_values, grid_np = vision_inputs
    grid_thw = mx.array(grid_np.astype(np.int32))
    hidden, deepstack_embeds = te.vision(
        mx.array(pixel_values).astype(te.dtype), grid_thw, output_hidden_states=True
    )
    inputs_embeds = te.language.embed_tokens(input_ids)
    image_mask = input_ids == te.image_token_id
    # 按 位置 填: 把 图 特征 塞 到 image token 所在 的 那些 位置
    # inputs_embeds: (1, seq_len, hidden) —— 按 行 (seq 位置) 填, 不 是 按 元素
    seq, hid = inputs_embeds.shape[1], inputs_embeds.shape[2]
    emb2d = inputs_embeds.reshape(seq, hid)
    rows = mx.array(np.where(np.asarray(image_mask).reshape(-1))[0], mx.uint32)
    emb2d[rows] = hidden.astype(inputs_embeds.dtype)
    inputs_embeds = emb2d.reshape(inputs_embeds.shape)

    position_ids, _ = LanguageModel.get_rope_index(
        te, input_ids, image_grid_thw=grid_thw, video_grid_thw=None, attention_mask=None
    )
    hidden_states = te._hidden_states(
        input_ids, position_ids,
        inputs_embeds=inputs_embeds,
        visual_pos_masks=image_mask,
        deepstack_visual_embeds=deepstack_embeds,
    )
    mx.eval(hidden_states)
    return hidden_states, token_tags


MODEL_ID = _model_id_from_quant(QUANT_DIR)

# 模型 卡 id -> DiT 量化 目录. 出片 的 权重 宽度 是 可以 在 同一 进程 里 切 的
# (换 目录, 不用 改 env / 重启):
#   h3-4bit         → 我们 的 4bit (adaln 也 4bit, 18.8G, 常驻 11.5G)
#   h3-4bit-adaln8  → 官方 配方 的 4bit (core 4bit + adaln 8bit, 25.3G, 常驻 同样 11.5G)
#   h3-8bit         → 官方 配方 的 8bit (35.3G, 常驻 21.5G)
H3_QUANT_VARIANTS = {
    # 默认档 = 官方 配方 (core 4bit + adaln 8bit): 磁盘 25.3G, 常驻 同样 11.5G,
    # 调制表 误差 0.0025 (作者 所有 发布 版 都 把 adaln 留 8bit).
    "h3-4bit": "h3-mlx-4bit-adaln8",
    # 我们 自己 把 adaln 也 压到 4bit 的 版: 最 省 磁盘 (18.8G), 调制表 误差 0.0077.
    "h3-4bit-adaln4": "h3-mlx-4bit",
    "h3-8bit": "h3-mlx-8bit",
}

def _free():
    """释放 Metal 池 + 冷页.
    实测: del 模型引用 + gc.collect() 后 MLX Metal 池 active 立刻 回 到 0
    (605MB -> 8B), 所以 关 键 是 先 del 引 用 再 gc.
    mx.metal_flush 不 存 在 (AttributeError), 真 实 API 是 mx.clear_cache()
    (ml 4.x 起 从 mx.metal 迁 到 mx 顶 层, mx.metal.clear_cache 已 deprecated).
    顺序: del 引用 (调 用 方 做) -> gc.collect() -> mx.clear_cache() -> 再 gc.
    purge_inactive_memory 需 要 pyobjc Foundation, h3m3 venv 没 装, 改 不 着 就 跳 过
    (Metal 池 已 经 回 0, 系 统 级 purge 是 后 面 兜 底, 不 影 响 内 核 释 放)."""
    gc.collect()
    try:
        import mlx.core as mx
        # 先 让 GPU 排空 再 清 缓存 —— 见 mlx_mem.sync() 的 注释 (死等 的 根因)
        if hasattr(mx, "synchronize"):
            mx.synchronize()
        # 新 版 mlx: mx.clear_cache(); 老 版: mx.metal.clear_cache()
        if hasattr(mx, "clear_cache"):
            mx.clear_cache()
        elif hasattr(mx, "metal") and hasattr(mx.metal, "clear_cache"):
            mx.metal.clear_cache()
    except Exception:
        pass
    gc.collect()

class Engine:
    # 当前 装 的 是 哪 一 份 DiT 量化 权重
    model_id = MODEL_ID

    def __init__(self):
        self.pipe=None; self._last=0
        self._dit=None; self._te=None; self._vv=None; self._av=None
        self._te_has_vision=False
        self._te_needed_vision=False
        # 出片 进度 回调 —— 服务端 把 它 接 到 StallWatchdog.note_progress.
        # 每 完成 一个 去噪 步 调 一次 (i, 秒).
        self.on_step_done=None
    def load(self):
        if self.pipe: return
        # 防反复 load 堆冷页: 先清干净旧引用再 load (上一轮 unload 没 flush 到 就 在 这 兜 底)
        for a in ("pipe","_dit","_te","_vv","_av"):
            setattr(self,a,None)
        # ⚠ 这里 **不** clear_cache: 紧 跟着 就 要 装 几十 G 权重, 中间 清 缓存
        #   等 于 把 Metal 的 buffer 池 掏 空 再 重 新 填, 容易 把 命令 队列 搞 坏.
        #   (实测: clear_cache 之后 紧接着 的 第一次 大 分配 会 死等.)
        gc.collect()
        from minimax_h3_mlx.pipeline import MiniMaxH3Pipeline
        from minimax_h3_mlx.load import load_dit, load_video_vae, load_audio_vae
        from minimax_h3_mlx.config import PipelineConfig
        from pathlib import Path
        root=Path(MLX_ROOT); q=QUANT_DIR
        # 按 模型 卡 id 选 DiT 权重 (宽度 档); 目录 不在 就 退回 env 里 的 那份
        _variant = H3_QUANT_VARIANTS.get(str(self.model_id or "").strip().lower())
        if _variant:
            _dir = mlx_paths.quant_dir(_variant)
            if os.path.isdir(_dir):
                q = _dir
                print("[engine] %s → DiT 权重 %s" % (self.model_id, _dir), file=sys.stderr, flush=True)
        # DiT 走本地 quant (含 quant_config.json), TE/VAE 走 FL2VA 全精模型
        dit=load_dit(q, verbose=False)
        # 视觉塔 (Qwen3-VL 的 vision) —— 首尾帧 必需: 文字编码器 要 吃 图 才 能 编码 关键帧.
        # ⚠ 直接 一次 装 好 (vision 也 带 上), **不** 再 半路 换:
        #   半路 换 = 放 掉 旧塔 (27G) 再 装 新塔 (27G) —— 每 条 带图 的 片子 都 要
        #   重 读 27G 权重, 而且 刚 放 完 27G 就 再 装 27G, 内存 尖峰 很难 看.
        #   视觉塔 本身 只 多 占 ~2.6G (bf16), 换 来 的 是 "每 条 都 不 用 重 载".
        te=_new_text_encoder(load_vision=True)
        self._fix_conv_weights(te)
        self._fix_embed_scatter(te)
        vv=load_video_vae(root/"video_vae"); av=load_audio_vae(root/"audio_vae")
        cfg=PipelineConfig.from_model_index(root/"model_index.json")
        p=MiniMaxH3Pipeline(dit,te,vv,av,cfg)
        # 全量 load 完, 让 Metal buffer 立即可被 flush 掉 (Metal shared memory)
        gc.collect()
        # 显式 持 有 子 组 件 引用, 卸 时 逐 个 del, 防 pipeline 内 还 持 有 隐 式 参 照
        self._dit=dit; self._te=te; self._vv=vv; self._av=av
        self._te_has_vision=True
        self.pipe=p; self._last=time.time()
        # 权重 已经 拷贝 进 Metal buffer 了 —— 模型文件 那 50G 还 赖 在 文件页缓存 里,
        # 加上 显存 (44G) 就 超过 机器 的 96G, macOS 会 开始 压缩 显存
        # (每步 慢 5-10 倍), 压 得 太狠 驱动 直接 死等 在 IOGPU 里.
        #
        # ⚠ macOS 上 没有 root 免不了的 "丢 文件缓存" 的 API (F_NOCACHE 只 管 写,
        #   madvise 对 文件 映射 无效, posix_fadvise 根本 没 这个 符号) ——
        #   唯一 能 用 的 手段 是 **制造 内存 压力**, 让 内核 回收 干净 的 文件页.
        #   实测: 文件缓存 37.8G -> 3.8G, 释放 之后 不 会 回来.
        try:
            import mlx_mem
            if os.environ.get("H3M_PURGE_FILE_CACHE","1").strip()!="0":
                mlx_mem.purge_file_cache(tag="装 完 模型")
        except Exception as e:
            print("[engine] 清 文件页缓存 失败: %s" % e, file=sys.stderr, flush=True)
        try:
            paths=[q, root/"text_encoder", root/"video_vae", root/"audio_vae"]
            if TE_QUANT_DIR:
                paths.append(TE_QUANT_DIR)
            # ⚠ 2026-12-10: 加 开关. 默认 **关** —— 见 下面 的 说明.
            #   pool 模式 (H3M_SEGMENT_POOL=pool) 下 权重 **常驻** Metal buffer,
            #   文件页缓存 里 那份 是 纯 浪费, 丢 掉 本来 是 对 的.
            #   但 实测: 丢 完 之后 那 一 段 的 步时会 明显 变慢 (8 步段 从 64 秒 变 190+ 秒),
            #   因为 丢页缓存 触发 了 系统 的 内存回收压力 -> 压缩器 涨 -> GPU 每次 读 都 要 解压.
            #   所以 现在 **默认 不 丢**, 让 页缓存 留着 (96G 机器, 权重 38G + 页缓存 ~38G 装得下).
            #   要 丢 的话: H3M_DROP_FILE_CACHE=1
            if os.environ.get("H3M_DROP_FILE_CACHE","0").strip()=="1":
                n=mlx_mem.drop_file_cache(paths)
                print("[engine] 文件缓存 已 清 %d 个 权重文件" % n, file=sys.stderr, flush=True)
            else:
                print("[engine] 文件缓存 保留 (H3M_DROP_FILE_CACHE=0)", file=sys.stderr, flush=True)
        except Exception as e:
            print("[engine] 清 文件缓存 失败: %s" % e, file=sys.stderr, flush=True)
        # 记 下 画布 参数 (行数 估算 用) —— VAE 会 被 临时 放掉, 不能 临时 去 问 它.
        try:
            self._spatial_ratio=int(vv.config.spatial_compression_ratio)
            self._patch=tuple(dit.config.patch_size)
        except Exception:
            self._spatial_ratio=16; self._patch=(1,2,2)
        # 权重 生命周期 钩子: 出片 的 中间 那 几分钟 (DiT 循环) 里, 文字塔 用 不 上.
        #
        # ⚠ 默认 **释放** (H3M_RELEASE_TE=1). 249 是 96G 的 机, GPU 建议 工作集 只 77.8G:
        #   文字塔 (27G) 常驻 的话, DiT 循环 期间 驱动 侧 要 66G, 再 加 文件页缓存,
        #   Metal 驱动 就 **卡 在 IOGPUMetalResource init** (拿 不 到 新 显存) ——
        #   mx.eval() 永远 等 不 到 完成 信号, GPU 利用率 0%, CPU 0%: **死等**.
        #   放 掉 之后 DiT 循环 期间 只 留 DiT 23.5G + 激活 13G = **36.5G 峰值**,
        #   驱动 侧 有 余量, 步 时 才 是 正常 的 (24,900 行 ~28 秒/步).
        #
        # ⚠ 之前 之所以 "释放 文字塔 就 死等", 是 **释放 的 位置** 错 了:
        #   老 位置 在 提示词 编码 之后, 紧接 着 就是 首帧 的 VAE 编码 —— 刚 释放 掉
        #   27G, 紧接 的 大 分配 就 把 驱动 卡 死. 现在 挪 到 首帧 编码 **之后**
        #   (见 pipeline.py), 就 安全 了.
        #   代价: 每 条 片 子 要 重 读 27G 文字塔 权重 (文件页缓存 热 的 话 几 秒).
        #   想 试 老 行为 (常驻 换 少 一次 重读) 可以 export H3M_RELEASE_TE=0.
        #
        # ⚠ 2026-11-28: 量化 文字塔 (4bit ~15G) 之后, **默认 改成 常驻** ——
        #   长批次 (240 条) 每 条 重 装 一 次 文字塔 = 每 条 一个 几十G 的 尖峰,
        #   那 个 churn 正是 用户 问 的 "长片 内存 压力" 的 主 源.
        #   常驻 15G 换 每 条 少 一 次 装载/释放 → 内存 平, 耗时 也 平.
        if _release_te_default() == "1":
            p.release_text_encoder=self._release_text_encoder
        # 进度 回调: 每 完成 一个 去噪 步 调 一次 —— 给 服务端 的 StallWatchdog 用.
        try:
            p.on_step_done = self._step_done
        except Exception:
            pass
        # VAE 装卸 钩子 —— DiT 循环 期间 VAE 完全 用 不 上 (首帧 已经 编 完 了),
        # 下线 它 能 **省 9.7G 显存**, 而 这 9.7G 正好 是 "DiT 循环 的 激活 峰值"
        # 撞 上 macOS 压缩器 的 那 一 块.
        #
        # ⚠ 这 两个 钩子 之前 **只 定义 没 接线** (port 的 pipeline 有 这 两个 槽位,
        #   engine 却 忘 了 赋值) —— 所以 VAE 一直 赖 在 显存 里, 白 占 9.7G.
        #   11-27 那 次 "活跃 23.6G" 的 日志 是 接线 正常 时 的 样子.
        if _release_vae_default()=="1":
            p.release_vae=self._release_vae
            p.restore_vae=self._restore_vae
        else:
            # ⚠ 不 放 VAE —— 放 VAE 的 那个 dealloc 会 把 IOGPU 驱动 卡 死
            #   (2026-11-28 实测: 放 完 VAE 之后 的 DiT 第一步 永远 等 不 到).
            #   量化 文字塔 省 下 的 32G 够 一直 带着 它.
            print("[engine] VAE 常驻 (不放) —— 量化 文字塔 省下的 内存 够 用",
                  file=sys.stderr,flush=True)

    def _step_done(self, i, dt):
        """一个 去噪 步 完成 了 —— 转给 上层 (服务端 的 看门狗)."""
        cb = self.on_step_done
        if cb is not None:
            try:
                cb(i, dt)
            except Exception:
                pass
        # ---- 每 完成 一个 步: 把 缓存 里 的 Metal buffer 当场 还 给 驱动 -----------
        #   12-01 实测 (249 + 本机): MLX 的 缓存 **每 步 都 在 涨** —— 一个 39 帧
        #   窗口 就 涨 到 46G → 驱动 一路 顶 到 74G → 机器 只 剩 0.2G 空 + 7~20G
        #   压缩 → 每步 越 来 越 慢 (31 → 50 → 57 → 225 秒/步; GPU 利用率 1%,
        #   进程 CPU 0% —— 不 是 算 不动, 是 每步 都 在 等 操作系统 解压).
        #   这里 是 **一步 刚 eval 完** 的 时刻: Metal 命令 已经 跑完, GPU 空闲
        #   → 当场 归还 buffer **不会** 卡 IOGPU 的 finalize ioctl
        #   (卡死 只 会 发生 在 eval **中途** 归还 的 时候).
        #   ⚠ 开关: **MLX_RELEASE_BUFFERS_STEP=1** (默认 **关** —— 老 行为 保持 不变).
        #     每 步 都 还 → 下 一 步 要 **重新 分配** 那 几 G 的 buffer (页错误 +
        #     IOGPU 重新 映射) → 实测 每步 从 31 秒 变 68 秒 (249, 12-01 14:57).
        #     所以 **只 在 一 条 片子 出完 (GPU 空闲) 时 还** —— server.py 里 那 一 次.
        #     缓存 在 一个 窗口 内 涨 到 18G 是 可以 接受 的 (实测 窗口 内 31 秒/步 全平).
        try:
            import os as _os
            if _os.environ.get("MLX_RELEASE_BUFFERS_STEP", "0").strip() in ("1", "true", "yes"):
                import mlx_mem
                mlx_mem.release_buffers("步 %d 后" % (i + 1))
        except Exception:
            pass

    def _release_text_encoder(self):
        """文字 塔 用 完 就 放 (下一 条 再 装)."""
        # ⚠ 顺序 很重要: 先 synchronize() 让 GPU 把 手头 的 命令 跑完,
        #   再 丢 引用. 反过来 (先 丢 引用 / 先 clear_cache) 会 把 还在 flight 的
        #   buffer 抽 走 → GPU 命令 挂 掉 → 后面 的 mx.eval() 死 等 (实测 卡在
        #   mlx::core::eval 的 condition_variable::wait, Metal 线程 空转).
        #   放 完 也 不 立刻 clear_cache —— 让 set_cache_limit(8G) 自己 慢慢 吐 回 去.
        try:
            import mlx.core as mx
            if hasattr(mx, "synchronize"):
                mx.synchronize()
        except Exception:
            pass
        if self.pipe is not None:
            self.pipe.text_encoder=None
        self._te=None
        gc.collect()
        # ⚠ 关键: 把 那 27G **当场 还给 驱动**, 别 留 在 MLX 的 buffer cache 里.
        #   留 着 的 话, 下 一 次 eval 分配 显存 时 MLX 会 在 eval 内部 批量 dealloc,
        #   IOGPU 驱动 的 finalize ioctl 会 **卡死** (GPU 0% / CPU 0% 的 死等).
        #   详见 mlx_mem.release_buffers() 的 原生 栈 说明.
        try:
            import mlx_mem
            mlx_mem.release_buffers("放 文字塔 后")
        except Exception:
            pass
        try:
            import mlx.core as mx
            print("[engine] 文字塔 已 放掉 (MLX 活跃 %.1fG)"
                  % (mx.get_active_memory()/1073741824.0), file=sys.stderr, flush=True)
        except Exception:
            pass

    def _release_vae(self):
        """视频/音频 VAE 在 DiT 循环 之前 下线 (解码 时 再 装回来)."""
        # ⚠ 顺序 和 _release_text_encoder 一样, **不能 反**:
        #   先 synchronize() 让 GPU 把 手头 的 命令 跑完, 再 丢 引用.
        #   反过来 (先 丢 引用 / 先 clear_cache) 会 把 还在 flight 的 buffer 抽走 →
        #   GPU 命令 挂 掉 → 后面 的 mx.eval() 死等 (卡 在 mlx::core::eval 的
        #   condition_variable::wait, Metal 线程 空转).
        #   放 完 也 **不** clear_cache —— 让 cache_limit 自己 慢慢 吐 回 去.
        try:
            import mlx.core as mx
            if hasattr(mx, "synchronize"):
                mx.synchronize()
        except Exception:
            pass
        if self.pipe is not None:
            self.pipe.video_vae=None; self.pipe.audio_vae=None
        self._vv=None; self._av=None
        gc.collect()
        # 同 上: 当场 还 给 驱动, 别 让 下 一 次 eval 去 还.
        try:
            import mlx_mem
            mlx_mem.release_buffers("放 VAE 后")
        except Exception:
            pass
        try:
            import mlx.core as mx
            print("[engine] VAE 已 放掉 (MLX 活跃 %.1fG)"
                  % (mx.get_active_memory()/1073741824.0), file=sys.stderr, flush=True)
        except Exception:
            pass

    def _restore_vae(self):
        """解码 之前 把 VAE 装回来 (从 磁盘 读, 几 秒)."""
        if self.pipe is None or self.pipe.video_vae is not None:
            return
        # 装 回来 之前 先 把 缓存 buffer 还掉 —— 别 让 这次 9.7G 的 分配
        # 顺带 触发 一 批 dealloc (那 会 卡 IOGPU 驱动).
        try:
            import mlx_mem
            mlx_mem.release_buffers("装 VAE 前")
        except Exception:
            pass
        from minimax_h3_mlx.load import load_video_vae, load_audio_vae
        from pathlib import Path
        root=Path(MLX_ROOT)
        vv=load_video_vae(root/"video_vae"); av=load_audio_vae(root/"audio_vae")
        # 装 回来 之后 先 让 GPU 排空 —— 刚 读 完 的 9.7G 权重 要 真的 落到
        # Metal buffer 里, 不然 后面 的 decode 会 撞 上 "buffer 还在 flight" 的 坑.
        try:
            import mlx.core as mx
            if hasattr(mx, "synchronize"):
                mx.synchronize()
        except Exception:
            pass
        self.pipe.video_vae=vv; self.pipe.audio_vae=av
        self._vv=vv; self._av=av
        gc.collect()
        try:
            import mlx.core as mx
            print("[engine] VAE 已 装回 (MLX 活跃 %.1fG)"
                  % (mx.get_active_memory()/1073741824.0), file=sys.stderr, flush=True)
        except Exception:
            pass

    def _ensure_vision(self):
        """首尾帧 路径 —— 补装 视觉塔 (Qwen3-VL vision).

        编码器 是 用 load_vision=False 建 的 (纯文本 出片 够 用, 省 内存).
        首/尾帧 要 让 文字编码器 看 图, 那 就 得 把 vision 部分 装 上.
        同一个 checkpoint 里 就有 (model.visual.*), 所以 重 载 一次 权重 即可.

        ⚠ 还要 修 一个 权重 布局 的 坑:
          checkpoint (torch 布局) 的 Conv3d 权重 是 (O, C_in, kD, kH, kW)
          MLX 的 Conv3d 要         (O, kD, kH, kW, C_in)   —— 通道 在 最后
          port 的 _load_weights 直接 搬 权重, 没 转 —— 于是 首尾帧 一跑 就
          "input and weight array to match" 报错. 语言塔 的 Linear 是 (out, in),
          两边 一致, 所以 纯文本 出片 看 不 出 问题.
        """
        if self._te_has_vision and self._te is not None:
            return
        if self._te is None and self._te_has_vision:
            # 文字塔 只是 在 DiT 循环 期间 被 **放掉** 了 (不是 换 塔) ——
            # 直接 装 回来 就 行, 不 用 重 走 一遍 "换 塔" 的 流程 (那 会 多 读 一 遍 权重).
            self._ensure_text_encoder()
            return
        # 旧塔 (如果 还 在) 先 放 掉 —— 两个 文字塔 同时 在 内存 里 会 把 机 顶 爆.
        self._te=None
        if self.pipe is not None:
            self.pipe.text_encoder=None
        gc.collect(); _free()
        te=_new_text_encoder(load_vision=True)
        self._fix_conv_weights(te)
        self._fix_embed_scatter(te)
        self._te=te
        self.pipe.text_encoder=te
        self._te_has_vision=True
        self._te_needed_vision=True
        gc.collect(); _free()
        # 旧塔 的 显存 已经 还 给 系统 了 —— 这 一 步 是 关键, 不 能 省.
        try:
            import mlx.core as mx
            print("[engine] 视觉塔 已 换 上 (旧文字塔 已 释放, 当前 MLX 活跃 %.1fG)"
                  % (mx.get_active_memory()/1073741824.0), file=sys.stderr, flush=True)
        except Exception:
            pass

    def _ensure_text_encoder(self):
        """文字塔 可能 在 上一 条 结束 后 被 放 掉 (出片 的 中间 用 不 上) —— 这 时 装回来."""
        if self.pipe is None:
            return
        if self.pipe.text_encoder is not None:
            return
        te=_new_text_encoder(load_vision=self._te_has_vision)
        if self._te_has_vision:
            self._fix_conv_weights(te)
            self._fix_embed_scatter(te)
        self._te=te
        self.pipe.text_encoder=te
        gc.collect(); _free()
        try:
            import mlx.core as mx
            print("[engine] 文字塔 已 装回 (MLX 活跃 %.1fG)"
                  % (mx.get_active_memory()/1073741824.0), file=sys.stderr, flush=True)
        except Exception:
            pass

    @staticmethod
    def _fix_embed_scatter(te):
        """修 视觉特征 回填 的 广播 bug (port 里 用 mx.where, 但 形状 对 不 上).

        port 原样 是:
            inputs_embeds = mx.where(image_mask[..., None], hidden[None], inputs_embeds)
        image_mask 是 (1, seq_len) -> [..., None] 是 (1, seq_len, 1)
        hidden 是 (n_img_token, hidden) -> [None] 是 (1, n_img_token, hidden)
        两个 形状 广播 不 了 —— seq_len (含 文本 token) 跟 n_img_token (只 图 token) 不等.

        mlx_vlm 自己 是 用 masked_scatter: 把 图 特征 按 位置 填 进 文本 embedding,
        不 参与 广播. 这里 照 同样 的 做法 自己 走 一遍.
        """
        import mlx.core as mx
        import numpy as np
        if getattr(te, "_ours_scatter_fixed", False):
            return
        orig_encode = te.encode

        def encode(prompt, images=None, *a, **kw):
            if not images:
                return orig_encode(prompt, images, *a, **kw)
            try:
                return orig_encode(prompt, images, *a, **kw)
            except Exception as e:
                if "broadcast_shapes" not in str(e):
                    raise
                return _encode_scatter(te, prompt, images)

        te.encode = encode
        te._ours_scatter_fixed = True

    @staticmethod
    def _fix_conv_weights(te):
        """把 视觉塔 里 Conv3d 的 权重 从 torch 布局 转 成 MLX 布局.

        checkpoint: (O, C_in, kD, kH, kW)  →  MLX: (O, kD, kH, kW, C_in)
        """
        try:
            vision = getattr(te, "vision", None)
            if vision is None:
                return
            pe = getattr(vision, "patch_embed", None)
            proj = getattr(pe, "proj", None) if pe else None
            if proj is None:
                return
            w = proj.weight
            if w is not None and w.ndim == 5 and w.shape[1] == 3:
                # (O, C, kD, kH, kW) -> (O, kD, kH, kW, C)
                import mlx.core as mx
                new = mx.transpose(w, (0, 2, 3, 4, 1))
                proj.weight = new
                mx.eval(new)
                print("[engine] 视觉塔 Conv3d 权重 已 转成 MLX 布局 %s -> %s"
                      % (w.shape, new.shape), file=sys.stderr, flush=True)
        except Exception as e:
            print("[engine] 视觉塔 权重 布局 修正 失败: %s" % e, file=sys.stderr, flush=True)
    def unload(self):
        if self.pipe or self._has():
            for a in ("pipe","_dit","_te","_vv","_av"):
                setattr(self,a,None)
            gc.collect(); _free()
    def _has(self):
        return any(getattr(self,a,None) is not None for a in ("pipe","_dit","_te","_vv","_av"))
    def unload_segment(self, hard=False):
        """卸 掉 **这一段** 的 加载 —— 下一段 从 干净 状态 开始.

        用户 的 要求 (2026-12-06): "出第三段的时候, 第一段的加载就应该卸载".
        这 里 的 "卸载" = 段 的 权重/激活/塔/VAE **全部 释放**, 不 再 背着 上一段.

        软 (hard=False, 默认) vs 硬 (hard=True):
          软: del 引用 + gc + synchronize —— **不** clear_cache.
              MLX 自己 把 那些 Metal buffer 留在 缓存 里 → 下一段 装 回 来 是 缓存 命中,
              不 碰 驱动 (11-27 出片 的 行为: 3.5~3.9 秒/帧, 连跑 3 小时 不 衰减).
          硬: 再 clear_cache + 把 buffer 还 给 驱动 —— 真正 把 显存还给 系统, 但
              下一段 要 从 驱动 重新 申请 → 实测 249: 每步 从 27 秒 变 45~200 秒.

        ⚠ 顺序 不能 反: 先 synchronize (让 GPU 把 手头 命令 跑完), 再 丢 引用.
           反过来 = 把 还在 flight 的 buffer 抽走 → 驱动 死等 (mlx_mem.py 里 的 栈).
        """
        if not (self.pipe or self._has()):
            return {"active": 0.0, "hard": False}
        if _pool_default() == "pool":
            return self._unload_segment_pool(hard)
        # 先 把 pipeline 上 的 子组件 断开 (它 自己 还 持 有 引用).
        if self.pipe is not None:
            self.pipe.text_encoder=None
            self.pipe.video_vae=None
            self.pipe.audio_vae=None
        for a in ("pipe","_dit","_te","_vv","_av"):
            setattr(self,a,None)
        gc.collect()
        try:
            import mlx.core as mx
            if hasattr(mx,"synchronize"):
                mx.synchronize()
            active=mx.get_active_memory()/1073741824.0
        except Exception:
            active=0.0
        gc.collect()
        if hard:
            try:
                import mlx_mem
                # ⚠ force=True: **必须** 当场 把 缓存 buffer 还 给 驱动 —— 不还,
                #   驱动 侧 的 分配 一路 涨 (249 实测 71.5G), GPU 就 被 钉 在 低功耗 态
                #   (空闲 时 也 只有 3 TFLOPS; 停 掉 服务 立刻 回 83 TFLOPS).
                #   段 结束 这时 GPU 已经 排空 → 不 会 卡 IOGPU finalize.
                mlx_mem.release_buffers("卸 一段 后", force=True)
            except Exception:
                pass
        try:
            import mlx.core as mx
            print("[engine] 一段 已 卸 (软=%s, MLX 活跃 %.1fG)"
                  % (not hard, active), file=sys.stderr, flush=True)
        except Exception:
            pass
        return {"active": active, "hard": bool(hard)}

    def _unload_segment_pool(self, hard=False):
        """池 模式: 权重 留 池 里, 只 卸 这段 的 临时 态.

        用户 的 要求 (2026-12-06): "出第三段的时候, 第一段的加载就应该卸载".
        池 模式 里 被 卸 掉 的 是 **这段 的 临时 态** —— 激活 / 条件向量 / 中间 buffer:
        段 一 出完 就 放 掉, 下一段 不 再 背着 它 (这 一 部分 才是 会 一段 一段 累积 的).

        ⚠⚠ 权重 (DiT 22.8G + 文字塔 15.3G + VAE 9.7G) 留在 池 里, **不** 每段 重装:
           显存 工作集 只有 78G, 而 权重 38G + 段 的 激活 ~13G 已经 站 了 一半 ——
           每段 重装 权重 = 再 搬 39G, **装 不 下**, 而且 那个 分配/释放 churn 会 让
           每步 越 越 慢 (249, 12-06 实测: 15.7 → 22.2 → 28.2 → 31.6 → 82.4 →
           122.7 秒/步 → 死等; 05:20 和 06:09 两次 冷启, 曲线 一模一样).
           池 里 的 权重 是 **常数**, 不 随 段 数 增长 —— 内存 压力 不 累积.

        ⚠ 缓存 (MLX 留着 释放 掉 的 Metal buffer) **要 当场 还 给 驱动** —— 否则 一段
           就 把 缓存 撑 到 38G (见 下), 机器 直接 被 推进 压缩器.
           H3M_POOL_KEEP_CACHE=1 可以 保留 缓存 (A/B 用: 保留 = 下一段 复用, 快,
           但 缓存 会 涨; 不 保留 = 稳).
        """
        keep_cache = os.environ.get("H3M_POOL_KEEP_CACHE", "0").strip() in ("1", "true", "yes")
        # 1) 先 让 GPU 把 手头 的 命令 跑完 (顺序 不能 反: 先 丢 引用 会 把 还在 flight
        #    的 buffer 抽走 → 驱动 死等).
        try:
            import mlx.core as mx
            if hasattr(mx,"synchronize"):
                mx.synchronize()
        except Exception:
            pass
        gc.collect()
        # 2) 段 的 临时 态: generate() 返回 时 就 没 了 引用 —— 这里 只是 兜 底 gc.
        #    ⚠ 但 **缓存 必须 当场 还 给 驱动** —— 这是 12-06 本机 实测 的 头号 元凶:
        #       一段 跑完, MLX 缓存 从 1.7G 涨 到 **38.1G** (DiT 循环 的 临时 buffer
        #       释放 之后 全 赖 在 缓存 里), 活跃 43.2G + 缓存 38.1G = 驱动 侧 89~96G
        #       → 超 78G 的 工作集 → macOS 压缩器 接管 → **每步 从 11.4 秒 爬到 23.4 秒**
        #       (本机, 6 段 连续 实测 的 第 1 段; 249 同一个 现象: 15.7 → 82 → 122 秒).
        #       还 的 时刻 是 GPU 排空 之后 (片子 已经 存完) → 不会 卡 IOGPU finalize.
        #    权重 (池) 不 受 影响: 释放 的 只是 **缓存 里 的 空闲 buffer**, 活跃 的 权重 不 动.
        if not keep_cache:
            try:
                import mlx_mem
                mlx_mem.release_buffers("卸 一段 后", force=True)
            except Exception:
                pass
        try:
            import mlx.core as mx
            act = mx.get_active_memory() / 1073741824.0
            cac = mx.get_cache_memory() / 1073741824.0
            print("[engine] 一段 已 卸 (池 模式: 权重 留 池, 活跃 %.1fG 缓存 %.1fG)"
                  % (act, cac), file=sys.stderr, flush=True)
            return {"active": act, "cache": cac, "hard": bool(hard), "pool": True}
        except Exception:
            return {"active": 0.0, "cache": 0.0, "hard": bool(hard), "pool": True}

    def generate(self, prompt, seconds=5.0, steps=8, seed=0, height=None, width=None,
                 images=None, keyframe_anchors=(), ref_images=None, num_frames=None):
        """出片.

        height/width     : 画布 覆盖 (H3 只 在 768 短边 发布, 别 的 尺寸 属于 离群)
        images           : 关键帧 图 (first / last) —— 闭源 契约 的
                           first_frame_image / last_frame_image
        keyframe_anchors : ("first",) / ("first", "last")
        ref_images       : 参考图 (只 进 文本塔) —— H3 官方 的 reference 模式,
                           提示词 里 用 <Picture N> 指代 (官方 文案: @图片N)
        num_frames       : 显式 帧数 (链式 长片 用). 不给 就 按 seconds × FPS 反推.
                           显式 给 的 好处: 链式 长片 每个 窗口 的 帧数 **精确**,
                           不会 因为 对齐 17n+5 而 把 一条 5 秒 的 片 撑 成 6.5 秒.
        """
        self.load()
        if images or ref_images:
            # 带 首尾帧 —— 必须 有 视觉塔, 不然 编码器 直接 抛 "cannot take images"
            self._ensure_vision()
        else:
            # 文字塔 可能 在 上一 条 结束 后 被 放 掉 —— 装 回来 再 编码
            self._ensure_text_encoder()
        kw = {}
        if height:
            kw["height"] = int(height)
        if width:
            kw["width"] = int(width)
        if images:
            kw["images"] = images
            kw["keyframe_anchors"] = tuple(keyframe_anchors or ())
        if ref_images:
            kw["ref_images"] = list(ref_images)
        # drop_adaln=False —— AdaLN 投影 (13B 参数) **不要 删**.
        #
        # 上游 默认 True: 调制表 建 好 后 就 把 每 个 block 的 adaln_proj 删掉, 省 ~6.5G (4bit).
        # 但 那 是 **一次性** 操作 —— 权重 删了 就 永远 回不来.
        # 而 我们 的 出片 引擎 是 **常驻 服务**, 一条 请求 可能 连着 跑 好几次:
        #   · chain_windows 长片: 第 2 个 窗口 有 首帧 条件 → 调度表 变了 → 缓存 要 重建
        #     → 重建 要 调 adaln_proj → 权重 已经 被 删 → "QuantizedLinear has no attribute 'weight'"
        #   · 批量 出片 / 不同 长度 / 不同 步数: 同理
        # 一次 调度表 变了 就 崩, 所以 长片 这条路 从来 没 跑 通 过.
        #
        # 不 drop 的 代价: 4bit 下 多 占 ~6.5G 显存 两台机 都 宽裕,
        # 换来 的 是 任何 次数 的 连续 出片 都 不 会 崩 —— 值.
        if num_frames:
            kw["num_frames"] = int(num_frames)
        res = self.pipe(prompt, duration_seconds=seconds, num_inference_steps=steps,
                        seed=seed, drop_adaln=False, **kw)
        self._last = time.time()
        return res


# =====================================================================
# Wan2.2 TI2V-5B —— 第二个 出片 引擎 (开源, Apache-2.0).
# 和 H3 是 兄弟 关系, 不 是 替代:
#   H3    —— 支持 完整 首尾帧, 出片 慢 (33B DiT)
#   Wan2  —— 只有 首帧 (I2V), 出片 快 (5B DiT), 720P/24fps, 自带 静音
# 引擎 代码 = vendor 进来 的 mlx-video (MIT) + 我们 自己 的 port_wan2_mlx.
# =====================================================================
WAN2_DEFAULT_STEPS = 40          # Wan2.2 官方 40 步 (guide 5.0 / shift 5.0)
WAN2_FPS = 24
WAN2_MAX_AREA = 901120           # 1280x704 = 720P, 模型 的 上限
# 我们 自己 量化 的 Wan2.2 (统一 存放 位置) —— 4bit DiT, 比现成 q8 省 2.4G.
WAN2_BASE_QUANT_DIR = mlx_paths.quant_dir("wan2-ti2v-5b-4bit")
WAN2_FAST_DIR = mlx_paths.model_dir("wan2-fastwan-q8")
WAN2_BASE_DIR = mlx_paths.model_dir("wan2-ti2v-5b")


class Wan2Engine:
    """Wan2.2 TI2V-5B 引擎 —— 跟 Engine 一样 的 接口, server 不用 改 太多."""

    def __init__(self, model_dir=None, model_id="wan2-ti2v-5b"):
        self.model_id = model_id
        self.model_dir = model_dir or self._pick_dir()
        self.pipe = None
        self._last = 0

    @staticmethod
    def _pick_dir():
        """权重 目录 —— 优先 FastWan (DMD 3 步, 快 10 倍), 退而 求 次 原版.

        FastWan 是 同一个 DiT 的 DMD 蒸馏版 —— 实测 720P/5秒 = 3.4 分钟,
        原版 40 步 要 33 分钟 (比 H3 还 慢), 所以 优先 用 蒸馏版.
        """
        env = os.environ.get("WAN2_MLX_DIR")
        if env:
            return env
        for d in (WAN2_FAST_DIR, WAN2_BASE_QUANT_DIR, WAN2_BASE_DIR):
            if os.path.isfile(os.path.join(d, "model.safetensors")):
                return d
        return WAN2_FAST_DIR

    # ------------------------------------------------------------ 装 / 卸
    def load(self):
        if self.pipe is not None:
            return
        if not os.path.isdir(self.model_dir):
            raise FileNotFoundError(
                "Wan2.2 权重 目录 不 在: %s —— 先 在 「模型」页 下载 这个 模型"
                % self.model_dir)
        from port_wan2_mlx.pipeline import Wan2Pipeline
        self.pipe = Wan2Pipeline(self.model_dir)
        self.pipe.load()
        self._last = time.time()

    def unload(self):
        if self.pipe is not None:
            self.pipe.unload()
        self.pipe = None
        gc.collect()
        _free()

    def _has(self):
        return self.pipe is not None

    # -------------------------------------------------------------- 出片
    def generate(self, prompt, seconds=5.0, steps=WAN2_DEFAULT_STEPS, seed=0,
                 height=None, width=None, images=None, keyframe_anchors=(),
                 ref_images=None):
        """出片 —— Wan2.2 是 文生视频 / 图生视频 (首帧) 二合一.

        只有 首帧: Wan 的 架构 没有 尾帧 条件 (那是 H3 的 活).
        尾帧 传 进来 -> 直接 报 清楚, 别 默默 丢掉.
        参考图 (ref_images): Wan2.2 没有 reference 模式, 只 能 把 图 当 首帧.
        """
        self.load()
        anchors = tuple(keyframe_anchors or ())
        if "last" in anchors:
            raise RuntimeError(
                "Wan2.2 只 支持 首帧 (图生视频), 没有 尾帧 条件 —— "
                "要 完整 首尾帧 请 选 H3")
        if ref_images:
            raise RuntimeError(
                "Wan2.2 没有 参考图 模式 (reference) —— 要 参考图 请 选 H3")

        # 帧数 必须是 4n+1 (Wan 的 VAE 时间 压缩 是 4)
        want = int(round(float(seconds) * WAN2_FPS))
        num_frames = max(1, (want // 4) * 4 + 1)
        if num_frames != want:
            # 5s -> 120 帧 不 合法, 抬 到 121 (5.04s)
            num_frames = ((want - 1) // 4) * 4 + 1

        # 画布: 默认 720P; 模型 上限 901120 像素 (1280x704)
        w = int(width or 1280)
        h = int(height or 704)
        if w * h > WAN2_MAX_AREA:
            scale = (WAN2_MAX_AREA / float(w * h)) ** 0.5
            w = int(w * scale) // 32 * 32
            h = int(h * scale) // 32 * 32

        img_path = None
        if images:
            from PIL import Image
            import tempfile, os as _os
            im = images[0]
            if not isinstance(im, Image.Image):
                im = Image.fromarray(im)
            fd, img_path = tempfile.mkstemp(suffix=".png")
            _os.close(fd)
            im.convert("RGB").save(img_path)

        # 步数: 界面 传 的 可能 是 H3 的 值 (8 步). 步数 由 权重 自己 决定 ——
        #   DMD 蒸馏版 = 3 步 (pipeline 内部 会 强制), 原版 Wan2.2 = 40 步.
        #   低于 12 步 一律 当 成 「没指定」, 按 权重 的 配方 走.
        steps = int(steps or 0)
        if steps < 12:
            steps = self.pipe.default_steps() if self.pipe else WAN2_DEFAULT_STEPS

        try:
            res = self.pipe.generate(
                prompt=prompt, image=img_path, width=w, height=h,
                num_frames=num_frames, steps=steps,
                seed=int(seed))
        finally:
            if img_path and os.path.exists(img_path):
                try:
                    os.remove(img_path)
                except Exception:
                    pass
        self._last = time.time()
        return res
