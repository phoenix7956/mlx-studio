"""H3-Image 参考图 编码器 —— 把 一 张 参考图 编成 latent (图像 VAE 的 2D 编码器).

实现 参照 Anionex/h3-image-mlx (Apache-2.0) 的 `ref_vae.py`: H3 的 VAE 是 **因果 3D** 卷积,
单张 静止 图 只需要 **最后 一个 时间 抽头** (前面 的 抽头 都 乘 在 因果 零填充 上).

用法:
    from h3image_refvae import encode_reference
    z = encode_reference("/path/ref.png", vae_safetensors, stats)   # -> (24, H/16, W/16)
"""

from __future__ import annotations

import math
import os

import mlx.core as mx
import numpy as np
from PIL import Image, ImageOps


class WeightsLite:
    """safetensors 的 轻量 包装: 支持 w["key"] / w.header / w.cache."""

    def __init__(self, arrays: dict):
        self._arrays = arrays
        self.header = {
            k: {"shape": tuple(v.shape), "dtype": str(v.dtype)} for k, v in arrays.items()
        }
        self.cache: dict = {}

    def __getitem__(self, key: str):
        return self._arrays[key]

    def __contains__(self, key: str) -> bool:
        return key in self._arrays


def load_weights(path: str) -> WeightsLite:
    from minimax_h3_mlx.mlx_io import load_safetensors

    return WeightsLite(load_safetensors(path))


def reference_image(path: str, max_short_edge: int = 2048) -> np.ndarray:
    """读 参考图: EXIF 转正 → RGB → 短边 缩到 [1024, max_short_edge] → 两边 32 的倍数."""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        short = min(im.size)
        scale = min(max(short, 1024), max_short_edge) / short
        size = tuple(max(32, round(v * scale / 32) * 32) for v in im.size)
        return np.asarray(im.resize(size, Image.Resampling.LANCZOS), dtype=np.float32) / 255


def tile_positions(size: int):
    """VAE 的 分块 位置 (16 像素 一块, 块间 重叠 4)."""
    if size <= 16:
        return [0], size
    count = math.ceil((size - 4) / 12)
    extra = 16 * count - 4 * (count - 1) - size
    gaps = [12 - extra // (count - 1) - (i < extra % (count - 1)) for i in range(count - 1)]
    return [0, *np.cumsum(gaps).tolist()], 16


def encode_reference(w: WeightsLite, path: str, stats: dict) -> mx.array:
    """一张 参考图 -> 归一化 latent (24, H/16, W/16)."""
    img = reference_image(path, 2048)
    normed = (img - np.array([0.485, 0.456, 0.406], dtype="f4")) / np.array(
        [0.229, 0.224, 0.225], dtype="f4"
    )
    image = mx.array(normed).astype(mx.float16)

    def conv(x, p, stride=1, down=False):
        name = p + ".frame_weight"
        if name not in w.cache:
            # 静止 帧: 更早 的 时间 抽头 都 乘 在 因果 零填充 上 → 只 取 最后 一个.
            weight = w[p + ".weight"][:, :, -1].transpose(0, 2, 3, 1)
            w.cache[name] = mx.contiguous(weight)
            mx.eval(w.cache[name])
            w.cache.pop(p + ".weight", None)
        weight = w.cache[name]
        if weight.shape[1] > 1:
            lo = 0 if down else 1
            for axis in (1, 2):
                ids = np.pad(np.arange(x.shape[axis]), (lo, 1), mode="reflect")
                x = mx.take(x, mx.array(ids), axis=axis)
        return mx.conv2d(x, weight, stride=stride) + w[p + ".bias"]

    def norm_act(x, p):
        batch, h, width, c = x.shape
        xx = x.astype(mx.float32).reshape(batch, h, width, 32, c // 32)
        avg = xx.mean((1, 2, 4), keepdims=True)
        xx = (xx - avg) * mx.rsqrt(
            mx.mean(mx.square(xx - avg), axis=(1, 2, 4), keepdims=True) + 1e-6
        )
        yy = (xx.reshape(x.shape) * w[p + ".weight"] + w[p + ".bias"]).astype(x.dtype)
        return yy * mx.sigmoid(yy)

    def moments(tile):
        x = conv(tile, "encoder.conv_in")
        for i in range(6):
            prefix = "encoder.down.%d" % i
            for j in range(2):
                p = "%s.block.%d" % (prefix, j)
                h = conv(norm_act(x, p + ".norm1"), p + ".conv1")
                h = conv(norm_act(h, p + ".norm2"), p + ".conv2")
                if p + ".nin_shortcut.weight" in w.header:
                    x = conv(x, p + ".nin_shortcut")
                x = x + h
            if prefix + ".downsample.conv.weight" in w.header:
                x = conv(x, prefix + ".downsample.conv", stride=2, down=True)
            mx.eval(x)
        x = conv(norm_act(x, "encoder.norm_out"), "encoder.conv_out")
        return conv(x, "quant_conv")

    H, W = image.shape[0] // 16, image.shape[1] // 16
    ys, h = tile_positions(H)
    xs, width = tile_positions(W)
    raw = []
    for y in ys:
        row = []
        for i in range(0, len(xs), 4):
            batch = mx.stack(
                [
                    image[y * 16 : (y + h) * 16, x * 16 : (x + width) * 16]
                    for x in xs[i : i + 4]
                ]
            )
            row.extend(np.asarray(moments(batch).astype(mx.float32)))
        raw.append(row)

    # 编码器 在 每 个 相邻 块 之间 做 混合, 然后 丢掉 重叠 的 部分.
    strips = []
    for i, y in enumerate(ys):
        tiles = []
        for j, x in enumerate(xs):
            tile = raw[i][j].copy()
            if i:
                size = ys[i - 1] + h - y
                alpha = np.arange(size, dtype="f4")[:, None, None] / size
                tile[:size] = (1 - alpha) * raw[i - 1][j][-size:] + alpha * tile[:size]
            if j:
                size = xs[j - 1] + width - x
                alpha = np.arange(size, dtype="f4")[None, :, None] / size
                tile[:, :size] = (1 - alpha) * raw[i][j - 1][:, -size:] + alpha * tile[:, :size]
            tiles.append(
                tile[
                    : ys[i + 1] - y if i + 1 < len(ys) else h,
                    : xs[j + 1] - x if j + 1 < len(xs) else width,
                ]
            )
        strips.append(np.concatenate(tiles, axis=1))

    mean, logvar = np.split(np.concatenate(strips, axis=0), 2, axis=-1)
    noise = (
        np.random.default_rng(42).standard_normal((24, H, W), dtype=np.float32).transpose(1, 2, 0)
    )
    z = mean + np.exp(0.5 * logvar.clip(-30, 20)) * noise
    z = (z - np.array(stats["latents_mean"], dtype="f4")) / np.array(stats["latents_std"], dtype="f4")
    return mx.array(z.transpose(2, 0, 1))
