"""The MiniMax-H3 text/keyframe -> video+audio pipeline in MLX.

One packed sequence carries text, keyframe conditioning, audio and video rows at once, and a single
transformer forward per step predicts the velocity of every row — video and audio are denoised
*jointly*, on two schedules with different sigma shifts (12.0 and 3.0). The checkpoint is
CFG-distilled, so there is no unconditional pass and no guidance scale.

Conditioning rows are re-imposed by construction rather than by masking: only the generated rows are
ever written back, so keyframe anchors survive the whole loop untouched.

The AdaLN modulation cache is built once over the union of every timestep the run will present, and
the 13B of `adaln_proj` is then dropped — see :mod:`minimax_h3_mlx.adaln`.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten

from .adaln import ModulationCache, drop_adaln_weights
from .config import PipelineConfig
from .packing import (
    AUDIO_CHANNELS,
    FPS,
    KEYFRAME_NOISE_AUG,
    PIXEL_MEAN,
    PIXEL_STD,
    align_num_frames,
    audio_latent_num_frames,
    build_packed_sequence,
    build_row_timesteps,
    patchify_video_latents,
    resolve_canvas_size,
    unpack_audio_tokens,
    unpatchify_video_tokens,
    video_latent_num_frames,
)

# —— 每 个 去噪 步 之间 的 让步 (秒) ——
# GPU **持续 满载** 时, 平台 会 降 功耗 (boost 时钟 掉 下去) —— 现象:
# 同 一 条 片子, 同一 个 行数, 前 几 步 26 秒/步, 跑 到 第 4 步 变 40 秒/步.
# 实测 (249, 2026-11-29, 1344x768 39 帧 12234 行):
#     26.4 / 25.6 / 26.0 / 29.2 / 40.4 / 39.6 秒
# 不是 驱动 坏了 (recoveryCount=0), 不是 内存 不够 (压缩器 0.8G, 可用 63G),
# 不是 热 告警 (pmset -g therm 无 记录) —— 就是 **持续 满载**.
# ⚠️ 试过 **每 步 之间 歇 15 秒** —— 之前 误判 成 "更慢", 其实 **不是**:
#   歇 15 秒 那 次 的 步 时 是 41.4 / 40.3 / 40.3 秒, 而 **纯 计算 是 26 秒**
#   (41.4 = 26.4 + 15). 也就是说 **歇息 本身 不 影响 GPU 速度**, 只是 每步 多 花 15 秒.
#   所以: 默认 关 (0) —— 要 "让 GPU 歇" 的 时候 再 用 这个 开关.
#
# ⚠️ 真正 的 "慢/卡" **不是** 降功耗, 是 **驱动 挂死** (见 mlx_mem.py 的 原生 栈 说明):
#   MLX 在 eval 内部 批量 归还 Metal buffer -> IOGPU 的 finalize ioctl 卡 死
#   -> 主线程 卡 在 mlx::core::eval 的 condition_variable::wait, 而 GPU 利用率 0%.
STEP_GAP_S = float(os.environ.get("MLX_H3_STEP_GAP_S", "0"))
from .scheduler import MiniMaxH3Scheduler


@dataclass
class GenerationResult:
    video: np.ndarray  # (frames, height, width, 3) uint8
    audio: np.ndarray  # (2, samples) float32, in [-1, 1]
    sample_rate: int
    fps: int = FPS
    seconds_per_step: float = 0.0
    total_seconds: float = 0.0
    # 打包 后 的 序列 长度 (token 行数) —— 耗时 几乎 完全 由 它 决定 (注意力 是 平方)
    sequence_length: int = 0
    width: int = 0
    height: int = 0
    num_frames: int = 0


class MiniMaxH3Pipeline:
    """Joint video + audio generation."""

    def __init__(
        self,
        dit,
        text_encoder,
        video_vae,
        audio_vae,
        config: PipelineConfig | None = None,
    ):
        self.dit = dit
        self.text_encoder = text_encoder
        self.video_vae = video_vae
        self.audio_vae = audio_vae
        # 画布 换算 要 用 的 压缩比 —— **记 在 这 里**: 出片 的 中间 阶段 VAE 可能 被 放掉
        # (见 engine.py 的 权重 生命周期), 那 时 再 去 问 video_vae 就 拿 不 到 了.
        try:
            self._spatial_ratio = int(video_vae.config.spatial_compression_ratio)
        except Exception:
            self._spatial_ratio = 16
        self.config = config or PipelineConfig()
        self._cache: ModulationCache | None = None
        self._cache_timesteps: tuple[float, ...] | None = None
        # —— 权重 生命周期 钩子 (长批次 的 内存 压力 治理) ——
        # 文字塔 26.7G, 视频 VAE 9.7G —— 两者 加 起来 比 激活 还 大, 而且 只 在 出片 的
        # 头尾 用 到: 文字塔 只 用来 编码 提示词/首帧 (几 秒), VAE 只 用来 解码 (最后).
        # 中间 那 几分钟 的 DiT 循环 里, 它们 是 **纯 占用**.
        # 让 调用方 (engine.py) 在 不用 的 时候 把 它们 放 掉, 机器 就 不会 因为 塞 不 下
        # 而 让 macOS 压缩 权重 —— 压缩 掉 的 权重 会 让 每 一步 都 慢 5-10 倍.
        # 回调 都是 可选 的 (None = 不 管), 端口 自己 用 不 关心.
        self.release_text_encoder = None   # 文字 编码 完 之后 调
        self.release_vae = None            # 首帧 编码 完 (VAE 最后 一次 用) 之后 调
        self.restore_vae = None            # 解码 之前 调
        # 每 完成 一个 去噪 步 就 回调 一次 —— 给 StallWatchdog 当 "有 进展" 的 信号.
        # ⚠ 没有 它 看门狗 只能 靠 GPU 利用率 猜, 而 那个 读数 在 纯 计算 负载 时
        #   经常 是 0% -> 把 VAE 解码 误判 成 卡死 (249, 2026-11-28 踩过).
        self.on_step_done = None

    @classmethod
    def from_pretrained(
        cls,
        checkpoint_dir: str | Path,
        transformer_dir: str | Path | None = None,
        dtype: mx.Dtype = mx.bfloat16,
        load_vision: bool = False,
        verbose: bool = True,
    ) -> "MiniMaxH3Pipeline":
        """Load a released ``FL2VA/`` (or ``Ref2VA/``) directory.

        Args:
            checkpoint_dir: the upstream release, which supplies the VAEs and the text encoder.
            transformer_dir: load the DiT from here instead of ``<checkpoint_dir>/transformer``.
                This is how a published quant is used: the quantized repository holds only the
                transformer, and everything else still comes from upstream. ``load_dit`` picks up
                the recorded recipe from its ``quant_config.json`` automatically.
        """
        from .load import load_audio_vae, load_dit, load_video_vae
        from .text_encoder import MiniMaxH3TextEncoder

        root = Path(checkpoint_dir)
        dit_path = Path(transformer_dir) if transformer_dir else root / "transformer"
        config = PipelineConfig.from_model_index(root / "model_index.json")

        def step(label, fn):
            started = time.perf_counter()
            out = fn()
            if verbose:
                print(f"  {label}: {time.perf_counter() - started:.1f}s")
            return out

        if verbose:
            print(f"loading MiniMax-H3 from {root}")
        text_encoder = step(
            "text encoder", lambda: MiniMaxH3TextEncoder(root / "text_encoder", dtype=dtype, load_vision=load_vision)
        )
        dit = step(f"transformer ({dit_path.name})", lambda: load_dit(dit_path))
        video_vae = step("video vae", lambda: load_video_vae(root / "video_vae"))
        audio_vae = step("audio vae", lambda: load_audio_vae(root / "audio_vae"))
        return cls(dit, text_encoder, video_vae, audio_vae, config)

    # -- schedule -----------------------------------------------------------------------------

    def _build_schedules(self, num_inference_steps: int):
        video = MiniMaxH3Scheduler(shift=self.config.sigma_shift_video)
        audio = MiniMaxH3Scheduler(shift=self.config.sigma_shift_audio)
        video.set_timesteps(num_inference_steps)
        audio.set_timesteps(num_inference_steps)
        return video, audio

    def _row_timestep_plan(self, layout, video_timesteps, audio_timesteps):
        """Per-step ``(timestep_indices,)`` against one global timestep table.

        The transformer is handed the same table at every step, so a single
        :class:`ModulationCache` covers the whole run. Conditioning video rows sit at
        ``max(t, 0.999)`` and reference audio rows at ``1.0``, matching the reference.
        """
        per_step = []
        for t, at in zip(video_timesteps.tolist(), audio_timesteps.tolist()):
            distinct, inverse = build_row_timesteps(
                layout, float(t), float(at), max(float(t), KEYFRAME_NOISE_AUG), 1.0
            )
            per_step.append((np.array(distinct), np.array(inverse)))

        table = sorted({float(v) for distinct, _ in per_step for v in distinct})
        lookup = {v: i for i, v in enumerate(table)}
        plan = []
        for distinct, inverse in per_step:
            remap = np.array([lookup[float(v)] for v in distinct], dtype=np.int32)
            plan.append(mx.array(remap[inverse].astype(np.int32)))
        return mx.array(np.array(table, dtype=np.float32)), plan

    def _ensure_cache(self, timesteps: mx.array, drop_adaln: bool, verbose: bool):
        key = tuple(round(float(v), 9) for v in timesteps.tolist())
        if self._cache is not None and self._cache_timesteps == key:
            return
        started = time.perf_counter()
        self._cache = ModulationCache.build(self.dit, timesteps, dtype=mx.bfloat16)
        self._cache_timesteps = key
        if verbose:
            print(f"  adaln cache: {len(key)} timesteps, {self._cache.nbytes() / 1e6:.0f} MB "
                  f"in {time.perf_counter() - started:.1f}s")
        if drop_adaln:
            freed = drop_adaln_weights(self.dit)
            mx.eval(self.dit.parameters())
            if verbose:
                print(f"  dropped adaln projections, freeing {freed / 1e9:.1f} GB")

    # -- keyframe conditioning ----------------------------------------------------------------

    def _encode_keyframes(self, images: list, height: int, width: int) -> mx.array:
        """Encode ``fl2va`` keyframes into packed conditioning rows.

        Keyframes are single frames, so they go through the video VAE's **spatial** encoder only —
        none of its 17-frame temporal chunking applies. Two details of the reference are load-bearing
        and easy to miss:

        * the posterior is **sampled**, not taken at its mode, under a generator seeded with 42
          independently of the request seed;
        * the sampled latent is **rounded through float16** before normalization, which is about 11
          bits of every conditioning latent — the released model's conditioning cannot be reproduced
          without it.

        MLX's RNG differs from torch's, so the seed-42 draw is not bit-identical to the reference's;
        the distribution and every other step are.
        """
        from .packing import KEYFRAME_ENCODE_SEED, prepare_keyframe_image

        cfg = self.video_vae.config
        latents_mean = mx.array(np.array(cfg.latents_mean, np.float32)).reshape(1, -1, 1, 1, 1)
        latents_std = mx.array(np.array(cfg.latents_std, np.float32)).reshape(1, -1, 1, 1, 1)
        pixel_mean = np.array(PIXEL_MEAN, np.float32).reshape(1, 3, 1, 1, 1)
        pixel_std = np.array(PIXEL_STD, np.float32).reshape(1, 3, 1, 1, 1)

        mx.random.seed(KEYFRAME_ENCODE_SEED)
        rows = []
        for index, image in enumerate(images):
            prepared = prepare_keyframe_image(image, height, width, stretch=index == 0)
            pixels = np.asarray(prepared, dtype=np.float32).transpose(2, 0, 1)[None, :, None]
            pixels = (pixels / 255.0 - pixel_mean) / pixel_std

            # (1, 3, 1, H, W) -> channels-last for the spatial encoder.
            moments = self.video_vae._encode_clip(mx.array(pixels).transpose(0, 2, 3, 4, 1))
            channels = cfg.latent_channels
            mean, logvar = moments[..., :channels], moments[..., channels:]
            logvar = mx.clip(logvar, -30.0, 20.0)
            std = mx.exp(0.5 * logvar)
            latent = mean + std * mx.random.normal(mean.shape)
            # -> (1, C, 1, H', W'), then the float16 round trip the reference relies on.
            latent = latent.transpose(0, 4, 1, 2, 3).astype(mx.float16).astype(mx.float32)
            normalized = (latent - latents_mean) / latents_std
            rows.append(patchify_video_latents(normalized, self.dit.config.patch_size))
        return mx.concatenate(rows)

    # -- generation ---------------------------------------------------------------------------

    def __call__(
        self,
        prompt: str,
        duration_seconds: float = 5.0,
        num_frames: int | None = None,
        aspect: tuple[int, int] = (16, 9),
        num_inference_steps: int = 16,
        seed: int = 0,
        images: list | None = None,
        keyframe_anchors: tuple[str, ...] = (),
        ref_images: list | None = None,
        height: int | None = None,
        width: int | None = None,
        drop_adaln: bool = True,
        verbose: bool = True,
    ) -> GenerationResult:
        """Generate a clip.

        Args:
            duration_seconds: 5 to 15; snapped up to the ``17n + 5`` frame grid the VAE encodes.
            num_frames: 显式 指定 帧数 (链式 长片 用 —— 每个 窗口 的 帧数 要 **精确**,
                不能 靠 duration_seconds 反推, 否则 每个 窗口 都会 向上 取整 到 17n+5,
                一条 5 秒 的 片 会被 撑 成 6.5 秒, 白 跑 30% 的 算力).
                仍然 会 对齐 到 17n+5 网格 (VAE 硬性 要求), 但 **不 再 额外 往上 撑**.
            num_inference_steps: the weights are CFG-distilled, so each step is one forward.
            keyframe_anchors: ``"first"`` / ``"last"`` per conditioning keyframe, in packed order.
            ref_images: 参考图 (只 进 文本塔 的 视觉块, 不 当 关键帧 条件).
                        H3 官方 的 reference/multimodal 模式: 图片 <=9、视频 <=3、音频 <=3;
                        提示词 里 用 ``<Picture N>`` 指代 (官方 文案 写 ``@图片N``)。
            height, width: override the canvas ``aspect`` would resolve to. Both must be multiples
                of 32. H3 was released for a 768-pixel short edge only, so anything else is
                off-distribution — useful for exercising the pipeline, not for quality.
        """
        run_started = time.perf_counter()

        # 1. Text conditioning. Keyframe vision blocks come back tagged as *video* rows.
        refs = list(ref_images or [])
        # 参考图 排在 前面 —— 提示词 里 的 <Picture 1> 就是 第 一 张 参考图。
        prompt_embeds, text_token_tags = self.text_encoder.encode(prompt, refs + list(images or []))
        # ⚠ 先 把 结果 落地 (求值) 再 放 文字塔 —— encode 返回 的 是 **惰性** 数组,
        #   它 还 引用 着 文字塔 的 buffer; 不 求值 就 放 掉 = use-after-free.
        mx.eval(prompt_embeds)

        # 2. Geometry.
        if height is None or width is None:
            height, width = resolve_canvas_size(*aspect)
        elif height % 32 or width % 32:
            raise ValueError(f"`height` and `width` must be multiples of 32, got {height}x{width}.")
        if num_frames is not None:
            # 显式 帧数 (链式 长片): 直接 对齐 到 17n+5, **不 再** 从 秒数 反推.
            num_frames = align_num_frames(int(num_frames))
        else:
            num_frames = align_num_frames(int(round(duration_seconds * FPS)))
        num_latent_frames = video_latent_num_frames(num_frames)
        ratio = self._spatial_ratio
        latent_height, latent_width = height // ratio, width // ratio
        num_audio_latents = audio_latent_num_frames(num_frames)
        patch_size = self.dit.config.patch_size

        layout = build_packed_sequence(
            text_token_tags,
            num_latent_frames,
            latent_height,
            latent_width,
            num_audio_latents,
            patch_size,
            keyframe_anchors,
        )
        if verbose:
            print(f"canvas {width}x{height}, {num_frames} frames ({num_latent_frames} latent), "
                  f"{num_audio_latents} audio latents")
            print(f"packed sequence: {layout.sequence_length:,} rows "
                  f"({len(text_token_tags):,} text, {layout.num_condition_video_rows:,} condition)")

        # 3. Keyframe conditioning rows, encoded before any request noise is drawn.
        condition_rows = None
        if images:
            condition_rows = self._encode_keyframes(images, height, width)
            mx.eval(condition_rows)      # 同理: 求值 之后 才 能 放 VAE
        # ⚠ 文字塔 放 掉 —— 但 **必须 等 首帧 编码 完** 才 放.
        #
        # 之前 是 放 在 提示词 编码 之后 (紧 接 着 就是 首帧 的 VAE 编码), 实测 **死等**:
        #   刚 释放 掉 文字塔 的 27G, 紧接 的 大 分配 就 把 Metal 驱动 卡 在
        #   IOGPUMetalResource init (sample 抓 到 的 原生 栈:
        #     mx.eval → condition_variable::wait → gpu::eval → qmm_splitk →
        #     concatenate_gpu → MetalAllocator::malloc → IOGPUMetalResource init)
        #   —— 驱动 拿 不 到 新 显存, 就 一直 卡 着. 首帧 编码 走 的 是 视频 VAE,
        #   不 依赖 文字塔, 所以 挪 到 这里 既 安全 又 能 让 DiT 循环 期间
        #   **只 留 DiT (23.5G)**, 显存 峰值 从 63G 掉 到 36G.
        if self.release_text_encoder is not None:
            self.release_text_encoder()
        # ⚠ VAE 可能 被 放掉 (DiT 循环 期间 省 9.7G 显存) —— 后面 step 4 还要 用
        #   它的 通道 数, 所以 **先 把 标量 取 出来**, 放 掉 后 就 问 不 到 了.
        video_latent_channels = self.video_vae.config.latent_channels
        audio_latent_channels = self.audio_vae.config.latent_channels
        if self.release_vae is not None:
            self.release_vae()

        # 4. Initial noise. Draw order matches the reference — the conditioning noise comes off the
        #    request generator first, then video, then audio — so a seed reproduces the same run.
        mx.random.seed(seed)
        if condition_rows is not None:
            condition_noise = mx.random.normal(condition_rows.shape).astype(mx.float32)
            # Anchors are not fully clean: they are noised to t = 0.999 and held there every step.
            condition_rows = MiniMaxH3Scheduler(shift=self.config.sigma_shift_video).scale_noise(
                condition_rows, KEYFRAME_NOISE_AUG, condition_noise
            )

        latents = mx.random.normal(
            (1, video_latent_channels, num_latent_frames, latent_height, latent_width)
        ).astype(mx.float32)
        video_rows = patchify_video_latents(latents, patch_size)
        audio_rows = mx.random.normal(
            (num_audio_latents * AUDIO_CHANNELS, audio_latent_channels)
        ).astype(mx.float32)
        if condition_rows is not None:
            video_rows = mx.concatenate([condition_rows, video_rows])

        # 5. Two schedules over one shared forward.
        video_sched, audio_sched = self._build_schedules(num_inference_steps)
        timestep_table, plan = self._row_timestep_plan(layout, video_sched.timesteps, audio_sched.timesteps)
        self._ensure_cache(timestep_table, drop_adaln, verbose)

        n_cond_v = layout.num_condition_video_rows
        n_cond_a = layout.num_condition_audio_rows
        embeds = prompt_embeds.astype(mx.bfloat16)

        # 6. Denoise. One forward per step; only generated rows are written back, so the
        #    conditioning anchors survive without any masking.
        step_times = []
        for i, t in enumerate(video_sched.timesteps.tolist()):
            started = time.perf_counter()
            video_pred, audio_pred = self.dit(
                video_rows[None].astype(mx.bfloat16),
                audio_rows[None].astype(mx.bfloat16),
                embeds,
                timestep_table,
                plan[i],
                layout.token_tags,
                layout.position_ids,
                layout.video_indices,
                layout.audio_indices,
                layout.text_indices,
                modulation_cache=self._cache,
            )
            # Rebind rather than assign into a slice: the stepped result is a lazy graph reading the
            # very rows it would overwrite, and with conditioning rows present the two halves must
            # stay distinct. Concatenating is unambiguous and costs nothing next to the forward.
            stepped_video = video_sched.step(
                video_pred[0, n_cond_v:].astype(mx.float32), float(t), video_rows[n_cond_v:]
            )
            stepped_audio = audio_sched.step(
                audio_pred[0, n_cond_a:].astype(mx.float32),
                float(audio_sched.timesteps[i].item()),
                audio_rows[n_cond_a:],
            )
            video_rows = (
                mx.concatenate([video_rows[:n_cond_v], stepped_video]) if n_cond_v else stepped_video
            )
            audio_rows = (
                mx.concatenate([audio_rows[:n_cond_a], stepped_audio]) if n_cond_a else stepped_audio
            )
            mx.eval(video_rows, audio_rows)
            step_times.append(time.perf_counter() - started)
            # 有 进展 了 —— 看门狗 靠 这个 重置 计时 (见 __init__ 里 的 on_step_done).
            cb = getattr(self, "on_step_done", None)
            if cb is not None:
                try:
                    cb(i + 1, step_times[-1])
                except Exception:
                    pass
            if verbose:
                done = i + 1
                mean = sum(step_times) / len(step_times)
                eta = mean * (len(video_sched.timesteps) - done)
                print(f"  step {done}/{len(video_sched.timesteps)}  "
                      f"{step_times[-1]:.1f}s  eta {eta / 60:.1f} min", flush=True)
            # —— 每 步 之间 让 GPU 歇 一会儿 (默认 关) ——
            # 持续 满载 → 平台 降 功耗 → 后 面 的 步 慢 1.5 倍 (见 STEP_GAP_S 的 说明).
            # 最后 一 步 后面 不歇 (后面 是 VAE 解码, 已经 不 是 满载 了).
            if STEP_GAP_S > 0 and i + 1 < len(video_sched.timesteps):
                if verbose:
                    print(f"  … 歇 {STEP_GAP_S:.0f} 秒 (让 GPU 拉 回 频率)", flush=True)
                time.sleep(STEP_GAP_S)

        # 7. Decode both modalities.
        if self.restore_vae is not None:
            self.restore_vae()
        video = self._decode_video(video_rows[n_cond_v:], num_latent_frames, latent_height, latent_width)
        audio = self._decode_audio(audio_rows[n_cond_a:], num_audio_latents)
        total = time.perf_counter() - run_started
        return GenerationResult(
            video=video,
            audio=audio,
            sample_rate=self.audio_vae.config.sampling_rate,
            seconds_per_step=sum(step_times) / max(len(step_times), 1),
            total_seconds=total,
            sequence_length=int(layout.sequence_length),
            width=int(width),
            height=int(height),
            num_frames=int(num_frames),
        )

    # -- decoding -----------------------------------------------------------------------------

    @staticmethod
    def _vae_dtype(vae) -> mx.Dtype:
        """The dtype a VAE's activations should run in — the dtype of its own weights.

        The video/audio VAEs ship in float32 upstream, but a float16 copy of the weights is a
        legitimate deployment of the same module: the convolutions, the group norms and the ViT
        decoder are all dtype-agnostic, and the norms compute their statistics in float32
        regardless (see ``video_vae.ViTBlock``), so the numerics are unchanged.

        It has to be read off the weights rather than hardcoded, because MLX **promotes** a mixed
        dtype operation to float32: ``mx.conv3d`` with float16 weights and a float32 input
        returns float32, so a hardcoded float32 latent silently upcasts every weight back up and
        the float16 copy buys nothing. Casting the latent to the weights' own dtype keeps the
        whole decode in float16.
        """
        for _, value in tree_flatten(vae.parameters()):
            if value.dtype in (mx.float16, mx.bfloat16, mx.float32):
                return value.dtype
        return mx.float32

    def _decode_video(self, rows, num_latent_frames, latent_height, latent_width) -> np.ndarray:
        cfg = self.video_vae.config
        latents = unpatchify_video_tokens(
            rows, num_latent_frames, latent_height, latent_width, cfg.latent_channels, self.dit.config.patch_size
        )
        mean = mx.array(np.array(cfg.latents_mean, np.float32)).reshape(1, -1, 1, 1, 1)
        std = mx.array(np.array(cfg.latents_std, np.float32)).reshape(1, -1, 1, 1, 1)
        latents = latents * std + mean

        frames = np.array(self.video_vae.decode(latents.astype(self._vae_dtype(self.video_vae))))
        # The VAE decodes into ImageNet-normalized RGB over a [0, 1] base range.
        pixel_mean = np.array(PIXEL_MEAN, np.float32).reshape(1, 3, 1, 1, 1)
        pixel_std = np.array(PIXEL_STD, np.float32).reshape(1, 3, 1, 1, 1)
        frames = frames * pixel_std + pixel_mean
        frames = np.clip(frames, 0.0, 1.0)[0].transpose(1, 2, 3, 0)  # -> (F, H, W, 3)
        return (frames * 255.0 + 0.5).astype(np.uint8)

    def _decode_audio(self, rows, num_audio_latents) -> np.ndarray:
        cfg = self.audio_vae.config
        latents = unpack_audio_tokens(rows, num_audio_latents)
        mean = mx.array(np.array(cfg.latents_mean, np.float32)).reshape(1, -1, 1)
        std = mx.array(np.array(cfg.latents_std, np.float32)).reshape(1, -1, 1)
        latents = latents * std + mean
        waveform = np.array(self.audio_vae.decode(latents.astype(self._vae_dtype(self.audio_vae))))
        return waveform[:, 0, :].astype(np.float32)  # (2, samples), one row per stereo channel
