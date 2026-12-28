"""H3-Image 出图引擎 —— MiniMax-H3-Image (纯图像 版 的 H3 DiT).

权重 (我们 自己 量化 的 4bit):
    DiT    ~/.ours/quant/h3-image-4bit       (18G, 标准 MLX affine 4bit)
    文字塔  ~/.ours/quant/h3-image-te-4bit    (15G, 4bit)
    VAE    ~/.ours/models/h3-image/vae/       (原版 fp32, 2.2G —— VAE 没 量)

采样 (固定 六 步 pdd sigmas + Euler) 与 `Anionex/h3-image-mlx` (Apache-2.0) 的 实现 一致,
但 权重 / 模块 / 量化 全 走 我们 的 端口 (minimax_h3_mlx) —— 他们 的 int8+convrot 格式
喂 不进 我们 的 权重, 所以 移植 了一份 等价 的 采样 逻辑 (见 h3image_pipeline.py).

尺寸: 模型 原生 ~16MP (1:1 → 4096x4096, 21:9 → 6272x2688). 请求 面积 小于 MIN_AREA 时,
按 同 比例 在 16MP 画布 上 生成 再 LANCZOS 缩回 —— 官方 `min_generation_area` 就是 这个 做法.

本机 (249 出片机) 直接 跑; 88 上 没 权重 → ssh 到 249 跑 (CLI) 再 scp 回图.
"""

import math
import os
import subprocess
import sys
import time
try:
    import mlx_paths
except Exception:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import mlx_paths

MODEL_ID = "h3-image"

# 我们 的 量化 权重. 默认 **6bit** —— 4bit 颗粒感 明显 (高频 能量 +25%), 8bit 相对 6bit
# 几乎 没 提升 (只 多 5G 磁盘), 所以 6bit 是 甜点.
QUANT_DIR = mlx_paths.quant_dir("h3-image-6bit")
# 文字塔: **用 视频 那一份** (h3-te-4bit) —— 出图 自己 那份 (h3-image-te-4bit) 已 删.
#   两份 是 同一个 架构 (各 1608 个 张量, 名字/形状/dtype 全一致, 含 351 个 vision 张量),
#   700 个 scales+biases 里 672 个 (96%) 逐字节 相同; 差 的 28 个 (4%) 集中在 9 层 的
#   q_proj + 2 层 的 MLP 投影 —— 量化 源 不同 (h3-te-src vs h3image-src/text_encoder).
#   实测 (2026-12-12, 同 seed=42 同 prompt, 1024x1024, 6 步): 换成 这 一份 后
#   逐像素 平均差 **2.865/255**, 画面 肉眼 无法 区分 ⇒ 一份 就够.
TE_QUANT_DIR = mlx_paths.quant_dir("h3-te-4bit")
MODEL_DIR = mlx_paths.model_dir("h3-image")
TE_SOURCE_DIR = os.path.join(MODEL_DIR, "text_encoder")
VAE_FILE = os.path.join(MODEL_DIR, "vae", "diffusion_pytorch_model.safetensors")
VAE_CONFIG = os.path.join(MODEL_DIR, "vae", "config.json")

def _remote_target():
    """远端 节点 (user@host) —— 环境变量 优先, 再 读 节点 配置 (~/.ours/node.json).

    ⚠ 默认 **空**: 源码 里 不 该 写死 某台 机器 的 地址 / 用户名 ——
      换 台 机器 装 就 会 打 到 别人 家 去. 没 配置 就 老实 走 本机.
    """
    t = (os.environ.get("H3IMAGE_REMOTE") or "").strip()
    if t:
        return t
    try:
        import remote_node
        return (remote_node.target() or "").strip()
    except Exception:
        return ""


REMOTE_HOST = _remote_target()
# 远端 那 台 机器 上 的 路径 —— 用 ~ 让 远端 的 shell 自己 展开 (不 写死 谁 的 家目录)
REMOTE_PY = os.environ.get("H3IMAGE_REMOTE_PY", "~/.venvs/h3m3/bin/python")
REMOTE_CLI = os.environ.get("H3IMAGE_REMOTE_CLI", "~/.ours/mlx_studio/h3image_cli.py")

# 原生 ~16MP (4096x4096) 的 尺寸 规则: 两边 32 的倍数, 面积 16.78MP
NATIVE_AREA = 4096 * 4096
MIN_AREA = 4 * 1024 * 1024          # 官方 min_generation_area 默认 4MP (小 请求 在 >=4MP 画布 上 生成 再 缩回)
MAX_AREA = 20 * 1024 * 1024         # 官方 说 4MP-20MP
MAX_EDGE = 6272


def native_size(width: int, height: int) -> tuple[int, int]:
    """给定 宽高比, 算 出 ~16MP 的 原生 尺寸 (两边 32 的倍数).

    复刻 官方 Sizes 表:
        1:1  → 4096x4096      4:3  → 4736x3552      3:2  → 5024x3360
        16:9 → 5472x3072      21:9 → 6272x2688
    """
    ratio = max(float(width), 1.0) / max(float(height), 1.0)
    w = math.floor(math.sqrt(NATIVE_AREA * ratio) / 32 + 0.5) * 32
    h = math.floor(math.sqrt(NATIVE_AREA / ratio) / 32 + 0.5) * 32
    return int(w), int(h)


def plan_size(width: int, height: int) -> tuple[int, int, int, int]:
    """返回 (生成宽, 生成高, 输出宽, 输出高).

    面积 < MIN_AREA → 按 同 比例 在 >=MIN_AREA (4MP) 的 画布 上 生成, 之后 缩回 请求 的 尺寸
    (官方 min_generation_area 的 做法; **不** 直接 跳 到 16MP —— 那 会 让 一个
     1024² 的 请求 在 88 上 跑 5 分多钟).
    其余 → 就 按 请求 的 尺寸 生成.
    """
    width = max(int(width), 32)
    height = max(int(height), 32)
    if width * height < MIN_AREA:
        scale = math.sqrt(MIN_AREA / float(width * height))
        gw = max(int(round(width * scale / 32) * 32), 32)
        gh = max(int(round(height * scale / 32) * 32), 32)
        return gw, gh, width, height
    return width, height, width, height


def _remote_ready() -> bool:
    """配 了 远端 节点 (249 出片机) 吗 —— 有 就 该 让 它 主力 出图.

    2026-12-13 老板 拍: 「主要 249, 88 临时出」.
    以前 的 判定 只 看「本机 有没有 权重」⇒ 88 有 h3-image 就 **自己 跑**
    (4096² 实测 本地 425 秒, 还会 把 对话 引擎 顶掉 —— llm ↔ image 互斥).
    现在: 远端 可用 ⇒ **远端 主力**, 本机 只 在 远端 挂 了 的 时候 **临时 兜底**.
    """
    try:
        import remote_node as _rn
        return bool(_rn.target())
    except Exception:
        return False


def _have_ours(quant_dir: str | None = None) -> bool:
    return (
        os.path.isdir(quant_dir or QUANT_DIR)
        and os.path.isdir(TE_QUANT_DIR)
        and os.path.isfile(VAE_FILE)
        and os.path.isfile(VAE_CONFIG)
        and os.path.isdir(TE_SOURCE_DIR)
    )


class H3ImageEngine:
    SUPPORTS_ADVANCED = True   # H3-Image 支持 参考图 / 编辑
    """H3-Image 出图. 4bit 权重 常驻 (18G DiT + 15G 文字塔), 出图 完 不 卸."""

    model_id = MODEL_ID
    max_size = MAX_EDGE
    default_steps = 6

    def __init__(self, model_id: str = MODEL_ID):
        self.model_id = model_id
        # 模型 id 带 宽度 后缀 → 换 对应 的 量化 目录:
        #   h3-image       → h3-image-4bit   (默认)
        #   h3-image-6bit  → h3-image-6bit
        #   h3-image-8bit  → h3-image-8bit
        suffix = model_id.replace(MODEL_ID, "").strip("-")
        self.quant_dir = (
            mlx_paths.quant_dir("%s-%s" % (MODEL_ID, suffix))
            if suffix
            else QUANT_DIR
        )
        self._pipe = None
        self._mode = None

    # -- 生命周期 --------------------------------------------------------

    def load(self) -> None:
        if self._pipe is not None or self._mode is not None:
            return
        # 远端 优先 (249 主力, 88 临时兜底); _force_local 是 远端 失败 后 的 回落 开关
        _prefer_remote = _remote_ready() and not getattr(self, "_force_local", False)
        if _have_ours(self.quant_dir) and not _prefer_remote:
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            from h3image_pipeline import H3ImagePipeline

            self._pipe = H3ImagePipeline(
                dit_dir=self.quant_dir,
                te_dir=TE_QUANT_DIR,
                te_source_dir=TE_SOURCE_DIR,
                vae_file=VAE_FILE,
                vae_config=VAE_CONFIG,
                verbose=True,
            )
            self._mode = "ours"
        else:
            # 本机 没 权重 (88) → 走 远端 (249).
            self._mode = "remote"

    def unload(self) -> None:
        self._pipe = None
        self._mode = None

    # -- 生成 ------------------------------------------------------------

    def generate(self, prompt: str, out: str = "/tmp/h3image.png", width: int = 1024,
                 height: int = 1024, steps: int | None = None, seed: int = 0,
                 references: list | None = None, **kw) -> str:
        self.load()
        gen_w, gen_h, out_w, out_h = plan_size(width, height)
        if self._mode == "ours":
            return self._generate_ours(prompt, out, gen_w, gen_h, out_w, out_h, seed,
                                       references=references)
        try:
            return self.generate_remote(prompt, out, width, height, seed, references=references)
        except Exception as e:
            # 远端 (249) 挂 了/忙 ⇒ 本机 **临时** 兜底 (老板: 88 临时出)
            if _have_ours(self.quant_dir):
                print("[h3image] 远端 出图 失败 (%s) ⇒ 本机 临时 兜底" % str(e)[:160],
                      file=sys.stderr, flush=True)
                self._force_local = True
                self._mode = None
                self._pipe = None
                self.load()
                if self._mode == "ours":
                    return self._generate_ours(prompt, out, gen_w, gen_h, out_w, out_h, seed,
                                               references=references)
            raise

    def _generate_ours(self, prompt, out, gen_w, gen_h, out_w, out_h, seed,
                       references=None) -> str:
        started = time.time()
        refs = _save_refs(references)
        image = self._pipe.generate(prompt, width=gen_w, height=gen_h, seed=int(seed),
                                   references=refs or None)
        if (out_w, out_h) != image.size:
            image = image.resize((out_w, out_h), _LANCZOS)
        image.save(out)
        print("[h3-image] %dx%d (生成 %dx%d) seed=%s 用时 %.1fs"
              % (out_w, out_h, gen_w, gen_h, seed, time.time() - started),
              file=sys.stderr, flush=True)
        return out

    # -- 远端 (88 没有 权重 时) -------------------------------------------

    def generate_advanced(self, prompt: str, out: str = "/tmp/h3image.png", width: int = 1024,
                          height: int = 1024, steps: int | None = None, seed: int = 0,
                          negative_prompt: str = "", guidance: float = 0.0,
                          source=None, references=None, ref_weights=None, cond_gain: float = 1.0,
                          strength: float = 1.0, transparent: bool = False,
                          color_transfer=None, color_weight: float = 0.0, **kw):
        """参考图 编辑 (源图 + 参考图 -> 新 图).

        H3-Image 没有 CFG, 也没 单独 的 SDEdit 强度 参数 —— 参考图 走 图像 VAE 编码 成 条件 行
        (钉 在 t=0.999), 源图 当 第一 张 参考图. `strength`/`cond_gain` 这 些 通用 参数 它 用 不上,
        这里 只 记 一下 (供 UI 显示), 不 改 数学.
        """
        refs = list(references or [])
        if source is not None:
            refs = [source] + refs
        if not refs:
            # 没有 参考图 就 退化成 普通 文生图 (这样 UI 的 「编辑」 也能 用 这个 引擎)
            return self.generate(prompt, out=out, width=width, height=height, steps=steps,
                                 seed=seed)
        try:
            path = self.generate(prompt, out=out, width=width, height=height, steps=steps,
                                 seed=seed, references=refs)
        except Exception:
            import traceback
            traceback.print_exc()
            raise
        # ⚠ 契约: generate_advanced **只 返回 路径** (api_full 里 是 `out = srv.mlx.call(...)`,
        #   不是 解包) —— 返回 元组 会 让 后面 的 record_library 拿到 tuple 直接 炸.
        print("[h3-image] 参考图 编辑: %d 张 参考, strength=%.2f"
              % (len(refs), strength), file=sys.stderr, flush=True)
        return path

    def generate_remote(self, prompt: str, out: str, width: int, height: int, seed: int,
                        references=None) -> str:
        """本机 没 权重 → ssh 到 249 跑 我们 的 CLI, 再 scp 回图.

        参考图 要 先 scp 过去 (远端 那边 读 不 到 本地 文件).
        """
        if not REMOTE_HOST:
            raise RuntimeError("没 配置 远端 节点 (H3IMAGE_REMOTE 或 ~/.ours/node.json) —— "
                               "本机 没 H3-Image 权重, 出 不 了 图.")
        gen_w, gen_h, out_w, out_h = plan_size(width, height)
        remote_png = "/tmp/h3image_%d.png" % int(time.time() * 1000)
        bits = "6"          # 默认 = 甜点 档 (跟 QUANT_DIR 一致)
        suffix = self.model_id.replace(MODEL_ID, "").strip("-")
        if suffix:
            bits = suffix.replace("bit", "")

        refs = _save_refs(references)
        remote_refs = []
        for ref in refs:
            rpath = "/tmp/h3img_ref_%d_%d.png" % (int(seed), int(time.time() * 1000) % 100000)
            sc = subprocess.run(["scp", "-o", "ConnectTimeout=15", ref, "%s:%s" % (REMOTE_HOST, rpath)],
                                capture_output=True, text=True, timeout=1800)
            if sc.returncode:
                raise RuntimeError("H3-Image 参考图 传 不 到 249: %s" % sc.stderr.strip()[-200:])
            remote_refs.append(rpath)

        cmd = [
            "ssh", "-o", "ConnectTimeout=15", REMOTE_HOST,
            "%s %s --prompt %s --output %s --width %d --height %d --seed %d --bits %s%s"
            % (REMOTE_PY, REMOTE_CLI, _sh_quote(prompt), remote_png,
               gen_w, gen_h, int(seed), bits,
               "".join(" --ref %s" % _sh_quote(r) for r in remote_refs)),
        ]
        started = time.time()
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=7200)
        if proc.returncode:
            raise RuntimeError("H3-Image 远端 失败: %s" % proc.stderr.strip()[-400:])
        scp = subprocess.run(
            ["scp", "-o", "ConnectTimeout=15", "%s:%s" % (REMOTE_HOST, remote_png), out],
            capture_output=True, text=True, timeout=1800,
        )
        if scp.returncode:
            raise RuntimeError("H3-Image 取图 失败: %s" % scp.stderr.strip()[-300:])
        if (out_w, out_h) != (width, height):
            _resize_png(out, out_w, out_h)
        print("[h3-image] 远端 %dx%d (生成 %dx%d) 用时 %.1fs"
              % (out_w, out_h, gen_w, gen_h, time.time() - started),
              file=sys.stderr, flush=True)
        return out


def _sh_quote(text: str) -> str:
    return "'" + str(text).replace("'", "'\\''") + "'"


def _resize_png(path: str, width: int, height: int) -> None:
    from PIL import Image

    with Image.open(path) as image:
        image.convert("RGB").resize((width, height), _LANCZOS).save(path)


def _move_png(src: str, dst: str, width: int, height: int) -> None:
    import shutil

    shutil.move(src, dst)
    if (width, height) != _png_size(dst):
        _resize_png(dst, width, height)


def _png_size(path: str) -> tuple[int, int]:
    from PIL import Image

    with Image.open(path) as image:
        return image.size


try:
    from PIL import Image as _PILImage

    _LANCZOS = _PILImage.Resampling.LANCZOS
except Exception:  # pragma: no cover - Pillow 永远 有, 只是 兜底
    _LANCZOS = 1


def _save_refs(references) -> list:
    """PIL 图 / 路径 -> 临时 png 路径 列表 (管线 要 读 文件)."""
    if not references:
        return []
    import tempfile

    from PIL import Image

    out = []
    for i, ref in enumerate(references):
        if isinstance(ref, str):
            out.append(ref)
            continue
        fd, path = tempfile.mkstemp(prefix="h3img_ref%d_" % i, suffix=".png")
        os.close(fd)
        ref.convert("RGB").save(path)
        out.append(path)
    return out
