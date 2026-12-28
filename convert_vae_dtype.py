# -*- coding: utf-8 -*-
"""把 H3 的 video_vae / audio_vae 从 fp32 转成 fp16 —— 省 5.1 GiB 常驻.

为什么 必须 做:
    FL2VA/video_vae/source/model.safetensors = 9.70 GiB, 560 个 张量 **全是 F32**
    FL2VA/audio_vae                          = 0.56 GiB, 1087 个 张量 **全是 F32**
    VAE 是 卷积 + ViT —— MLX 的 nn.quantize 只 量化 nn.Linear, 卷积 量化 不了;
    但 它 本来 就是 float32 存 的, 转 fp16 是 **纯 dtype 转换** (不是 有损 量化):
    尾数 从 24 位 到 11 位, 对 VAE 解码 视觉 几乎 无 感, 常驻 直接 减半
    (9.70 + 0.56 -> 4.85 + 0.28).
    顺带: 解码 的 激活 峰值 也 减半 (解码 走 fp16; 之前 pipeline 的 _decode_video
    写死 astype(mx.float32)).

用法:
    python3 convert_vae_dtype.py --root <FL2VA 目录> --out-root <新的 FL2VA 目录>
"""
import argparse
import os
import shutil
import time
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file, save_file


def convert_one(src_dir, out_dir, dtype):
    src = src_dir / "source" / "model.safetensors"
    if not src.is_file():
        # audio_vae 是 平铺 的 model.safetensors (没有 source/ 子目录)
        alt = src_dir / "model.safetensors"
        if alt.is_file():
            src = alt
    if not src.is_file():
        print("[vae-dtype] 跳过 %s (没有 source/model.safetensors)" % src_dir.name, flush=True)
        return 0.0, 0.0
    dst_file = (out_dir / "source" / "model.safetensors" if src.parent.name == "source"
                else out_dir / "model.safetensors")
    if dst_file.exists() and dst_file.stat().st_size > 0:
        print("[vae-dtype] 跳过 %s (已经 转 过: %s)" % (src_dir.name, dst_file), flush=True)
        return 0.0, 0.0
    t0 = time.time()
    print("[vae-dtype] 读 %s (%.2f GiB)" % (src, src.stat().st_size / 2 ** 30), flush=True)
    d = load_file(str(src))
    before = sum(v.nbytes for v in d.values()) / 2 ** 30
    out = {}
    for k, v in d.items():
        if v.dtype == np.float32:
            v = v.astype(dtype)
        out[k] = v
    after = sum(v.nbytes for v in out.values()) / 2 ** 30
    out_dir.mkdir(parents=True, exist_ok=True)
    dst_file.parent.mkdir(parents=True, exist_ok=True)
    # 目录 里 的 .py / .json (config.json 等) 直接 软链 —— 只 换 权重
    for p in src_dir.iterdir():
        if p.name == "source":
            continue
        dst = out_dir / p.name
        if dst.exists() or dst.is_symlink():
            continue
        if p.is_dir():
            shutil.copytree(str(p), str(dst))
        else:
            os.symlink(str(p), str(dst))
    save_file(out, str(dst_file))
    print("[vae-dtype] %s: %.2f GiB -> %.2f GiB  (%.0f 秒)"
          % (src_dir.name, before, after, time.time() - t0), flush=True)
    return before, after


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root",
                    default="/Users/feng/.ours/models/models/MiniMax--MiniMax-H3/snapshots/master/FL2VA")
    ap.add_argument("--out-root",
                    default="/Users/feng/.ours/models/models/MiniMax--MiniMax-H3/snapshots/master/FL2VA_fp16")
    ap.add_argument("--dtype", default="float16", choices=("float16", "bfloat16"))
    args = ap.parse_args()
    # numpy 只认 numpy 的 dtype (mlx 的 dtype 传 不进 astype)
    dt = np.float16

    root = Path(args.root)
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    # 根目录 里 其余 的 (transformer / text_encoder / tokenizer / model_index.json ...)
    # 全部 软链 —— 不 复制 (60G+ 的 全精度 权重 不 用 动)
    for p in root.iterdir():
        if p.name in ("video_vae", "audio_vae"):
            continue
        dst = out_root / p.name
        if dst.exists() or dst.is_symlink():
            continue
        os.symlink(str(p), str(dst))
    tot_b = tot_a = 0.0
    for name in ("video_vae", "audio_vae"):
        b, a = convert_one(root / name, out_root / name, dt)
        tot_b += b
        tot_a += a
    print("[vae-dtype] 合计 %.2f GiB -> %.2f GiB (省 %.2f GiB)" % (tot_b, tot_a, tot_b - tot_a), flush=True)
    print("[vae-dtype] 新 根目录: %s" % out_root, flush=True)


if __name__ == "__main__":
    main()
