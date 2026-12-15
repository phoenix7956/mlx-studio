"""MiniMax-H3-Image 文生图 管线 —— 用 我们 自己 量化 的 4bit 权重.

权重:
    DiT    ~/.ours/quant/h3-image-4bit       (标准 MLX affine 4bit, 18G)
    文字塔  ~/.ours/quant/h3-image-te-4bit    (4bit, 15G)
    VAE    原版 fp32 (2.2G)

采样 (六 步 pdd sigmas + Euler) 与 `Anionex/h3-image-mlx` (Apache-2.0) 的 实现 一致 ——
那个 实现 用 的 是 int8+convrot 自研 格式, 喂 不进 我们 的 权重, 所以 这里 把 同一 套 数学
重新 落到 我们 的 端口 (minimax_h3_mlx) 上.

要点 (跟 他们 一致):
    * 采样 是 **固定 六 步**, sigma 网格 来自 模型 自带 的 pdd_config.json —— **不能 改**.
    * latent 是 24 通道、空间 16 倍 下采样; DiT 的 patch 是 2x2 → 每 32x32 像素 一个 token.
    * 文字行 的 时间坐标 = 文字 长度 (媒体 时钟 跟着 文字 长度 走), 图像 行 的 空间坐标
      按 面积 归一化 后 乘 32.
    * AdaLN 调制表 一次 算 好 (13B 的 adaln 投影 之后 全 丢) —— 每 块 每 步 只 查表.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from minimax_h3_mlx.adaln import ModulationCache, drop_adaln_weights
from minimax_h3_mlx.config import TAG_TEXT, TAG_VIDEO
from minimax_h3_mlx.load import load_dit
from minimax_h3_mlx.packing import (
    PackedSequence,
    build_packed_sequence,
    patchify_video_latents,
    unpatchify_video_tokens,
)
from minimax_h3_mlx.scheduler import MiniMaxH3Scheduler
from minimax_h3_mlx.text_encoder import MiniMaxH3TextEncoder

# 模型 自带 的 六 步 采样 网格 (H3-Image 的 pdd_config.json).
DEFAULT_SIGMAS = [
    1.0,
    0.9675236940383911,
    0.8875485062599182,
    0.75,
    0.5327739119529724,
    0.23200887441635132,
    0.0,
]

LATENT_CHANNELS = 24
VAE_DOWNSCALE = 16
PATCH = (1, 2, 2)


class H3ImagePipeline:
    """H3-Image 文生图 (单图)."""

    def __init__(
        self,
        dit_dir: str | Path,
        te_dir: str | Path,
        te_source_dir: str | Path,
        vae_file: str | Path,
        vae_config: str | Path,
        sigmas: list[float] | None = None,
        verbose: bool = True,
    ):
        self.sigmas = list(sigmas or DEFAULT_SIGMAS)
        self.verbose = verbose
        self.vae_file = str(vae_file)
        self.vae_stats = json.loads(Path(vae_config).read_text())

        self.dit = load_dit(str(dit_dir), verbose=verbose)
        # load_vision=True: 参考图 编辑 需要 文字塔 的 视觉塔 (多占 ~2.6G).
        # 文生图 用 不 到 它, 但 常开 免得 中途 重建 文字塔 (要 重读 15G).
        self.te = MiniMaxH3TextEncoder(
            str(te_dir), load_vision=True, source_dir=str(te_source_dir), verbose=verbose
        )
        self._cache: ModulationCache | None = None
        self._cache_key: tuple[float, ...] | None = None
        # 图像 VAE —— 只 在 用 参考图 时候 才 载入 (2.2G fp32)
        self.vae_file = vae_file
        self.vae_stats = json.loads(Path(vae_config).read_text())
        self._vae_weights = None

    # -- 采样 ----------------------------------------------------------

    def _ensure_cache(self, timesteps: mx.array) -> ModulationCache:
        key = tuple(round(float(v), 9) for v in timesteps.tolist())
        if self._cache is not None and self._cache_key == key:
            return self._cache
        started = time.perf_counter()
        self._cache = ModulationCache.build(self.dit, timesteps, dtype=mx.bfloat16)
        self._cache_key = key
        if self.verbose:
            print(
                "  adaln cache: %d 步, %.0f MB (%.1fs)"
                % (len(key), self._cache.nbytes() / 1e6, time.perf_counter() - started),
                file=sys.stderr,
                flush=True,
            )
            freed = drop_adaln_weights(self.dit)
            mx.eval(self.dit.parameters())
            print("  丢 掉 adaln 投影, 省 %.1f GB" % (freed / 1e9), file=sys.stderr, flush=True)
        return self._cache

    # -- 打包 ------------------------------------------------------------

    def _layout(self, text_tags, latent_h, latent_w, num_text, refs, seed):
        """[文字 | 参考图 条件 行 | 目标 图] 的 打包.

        没有 参考图 时 用 端口 自带 的 build_packed_sequence (位置/标签 约定 一致);
        有 参考图 时 自己 拼 —— 因为 每个 参考图 有 自己 的 空间 网格, 时间 坐标 依次 往后 挪.
        """
        if not refs:
            layout = build_packed_sequence(
                text_tags,
                num_latent_frames=1,
                latent_height=latent_h,
                latent_width=latent_w,
                num_audio_latents=0,
                patch_size=PATCH,
            )
            return layout, None

        from h3image_refvae import encode_reference, load_weights

        if self._vae_weights is None:
            self._vae_weights = load_weights(self.vae_file)
        cond_latents = [encode_reference(self._vae_weights, p, self.vae_stats) for p in refs]
        mx.eval(*cond_latents)

        # 条件 行: patch 化 + 噪声 增强 (钉 在 t=0.999, 和 FL2VA 的 首帧 一致).
        rng = np.random.default_rng(seed)
        rows, grids = [], []
        for z in cond_latents:
            r = patchify_video_latents(z[None, :, None], PATCH)
            noise = mx.array(rng.standard_normal(r.shape, dtype=np.float32))
            rows.append(r * 0.999 + noise * 0.001)
            grids.append((int(z.shape[1]) // 2, int(z.shape[2]) // 2))
        cond_rows = mx.concatenate(rows, axis=0)

        def image_positions(h, w, cursor):
            """空间 网格 归一化 后 乘 32 (和 参考实现 一致)."""
            area = (h * w) ** 0.5
            def axis(n):
                return (np.arange(n) * (n / area / n) + (1 - n / area) / 2) * 32
            yy, xx = np.meshgrid(axis(h), axis(w), indexing="ij")
            return np.stack([np.full(h * w, cursor), yy.flatten(), xx.flatten()], axis=-1)

        n_cond = int(cond_rows.shape[0])
        n_target = (latent_h // 2) * (latent_w // 2)
        seq_len = num_text + n_cond + n_target

        pos = [np.zeros((num_text, 3), dtype=np.float32)]
        pos[0][:, 0] = np.arange(num_text, dtype=np.float32)
        cursor = num_text
        for (h, w) in grids:
            pos.append(image_positions(h, w, cursor).astype(np.float32))
            cursor += 1
        pos.append(image_positions(latent_h // 2, latent_w // 2, cursor).astype(np.float32))
        position_ids = mx.array(np.concatenate(pos).astype(np.float32))

        tags = np.empty(seq_len, dtype=np.int64)
        tags[:num_text] = np.asarray(text_tags)
        tags[num_text:] = 0                      # 参考图 + 目标图 都是 图像 模态

        layout = PackedSequence(
            sequence_length=seq_len,
            position_ids=position_ids,
            token_tags=mx.array(tags.astype(np.int32)),
            video_indices=mx.array(np.arange(num_text, seq_len, dtype=np.int32)),
            audio_indices=mx.array(np.array([], dtype=np.int32)),
            text_indices=mx.array(np.arange(0, num_text, dtype=np.int32)),
            num_condition_video_rows=n_cond,
            num_condition_audio_rows=0,
        )
        return layout, cond_rows

    def generate(self, prompt: str, width: int = 1024, height: int = 1024, seed: int = 0,
                 references: list | None = None):
        """出 一 张 图. 返回 PIL.Image.

        references: 参考图 路径 列表 —— 参考图 走 两条 路:
          ① 图像 VAE 编码 成 latent -> 条件 行 (钉 在 t=0.999, 位置 网格 自己 的);
          ② 同时 进 文字塔 的 视觉塔 (语义 条件).
        """
        if width % 32 or height % 32 or min(width, height) < 32:
            raise ValueError("Width and height must be positive multiples of 32")

        started = time.perf_counter()
        latent_h = height // VAE_DOWNSCALE
        latent_w = width // VAE_DOWNSCALE
        refs = list(references or [])

        # 1. 文字塔 -> 条件 (未 归一化 的 隐状态, H3 的 约定). 参考图 也 进 视觉塔.
        if refs:
            from PIL import Image

            images = [Image.open(p).convert("RGB") for p in refs]
            text_embeds, text_tags = self.te.encode(prompt, images=images)
        else:
            text_embeds, text_tags = self.te.encode(prompt)
        mx.eval(text_embeds)
        num_text = int(text_embeds.shape[1])

        # 2. 打包: [文字 | 参考图 条件 行 | 目标 图].
        layout, cond_rows = self._layout(text_tags, latent_h, latent_w, num_text, refs, seed)
        seq_len = int(layout.sequence_length)

        # 3. 采样 网格 + AdaLN 调制表 (一次 算 好).
        scheduler = MiniMaxH3Scheduler()
        scheduler.set_timesteps(sigmas=self.sigmas)
        timesteps = scheduler.timesteps
        if cond_rows is not None:
            # 条件 行 钉 在 噪声 增强 档 (0.999) —— 和 FL2VA 的 首帧 一致.
            timesteps = mx.concatenate([timesteps, mx.array([0.999], dtype=mx.float32)])
        cache = self._ensure_cache(timesteps)

        # 4. 初始 噪声 (patch 空间).
        rng = np.random.default_rng(seed)
        latent = mx.array(
            rng.standard_normal((LATENT_CHANNELS, latent_h, latent_w), dtype=np.float32)
        )
        target_rows = patchify_video_latents(
            latent[None, :, None], PATCH
        ).reshape(-1, LATENT_CHANNELS * 4)
        if cond_rows is not None:
            patches = mx.concatenate([cond_rows, target_rows], axis=0)[None]
        else:
            patches = target_rows[None]

        # 5. 六 步 Euler.
        for step, t in enumerate(scheduler.timesteps.tolist()):
            step_started = time.time()
            _ti = np.full(seq_len, step, dtype=np.int32)
            if cond_rows is not None:
                # 条件 行 不 跟着 步进 —— 它们 一直 钉 在 0.999.
                _ti[layout.video_indices[: layout.num_condition_video_rows]] = len(timesteps) - 1
            timestep_indices = mx.array(_ti)
            video_out, _ = self.dit(
                video_latents=patches,
                audio_latents=None,
                text_embeds=text_embeds,
                timestep=timesteps,
                timestep_indices=timestep_indices,
                token_tags=layout.token_tags,
                position_ids=layout.position_ids,
                video_indices=layout.video_indices,
                audio_indices=layout.audio_indices,
                text_indices=layout.text_indices,
                modulation_cache=cache,
            )
            sigma, next_sigma = self.sigmas[step], self.sigmas[step + 1]
            patches = patches + (sigma - next_sigma) * video_out.astype(mx.float32)
            mx.eval(patches)
            if self.verbose:
                print(
                    "  step %d/%d  sigma %.4f -> %.4f  %.1fs"
                    % (step + 1, len(scheduler.timesteps), sigma, next_sigma, time.time() - step_started),
                    file=sys.stderr,
                    flush=True,
                )

        # 6. 还原 成 latent, 交给 图像 VAE 解码.
        _target = patches.reshape(-1, LATENT_CHANNELS * 4)
        if cond_rows is not None:
            _target = _target[layout.num_condition_video_rows:]
        latent = unpatchify_video_tokens(
            _target,
            num_latent_frames=1,
            latent_height=latent_h,
            latent_width=latent_w,
            channels=LATENT_CHANNELS,
            patch_size=PATCH,
        )[0, :, 0]
        mx.eval(latent)

        image = self._decode(latent)
        if self.verbose:
            print(
                "  h3-image %dx%d seed=%s 共 %.1fs"
                % (width, height, seed, time.perf_counter() - started),
                file=sys.stderr,
                flush=True,
            )
        return image

    def _decode(self, latent: mx.array):
        """图像 VAE 解码 —— 借 Anionex/h3-image-mlx 的 解码器 (它 读 的 是 原版 命名 的 权重,
        我们 的 原版 VAE 命名 一模一样, 只是 fp32)."""
        from h3_image_mlx.vae import decode

        return decode(self.vae_file, latent, self.vae_stats)
