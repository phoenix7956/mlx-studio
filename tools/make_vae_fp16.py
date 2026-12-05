#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""make_vae_fp16.py —— 把 视频/音频 VAE 的 float32 权重 就地 转 成 float16.

背景 (2026-12-05):
    上游 的 视频 VAE 是 **float32** (10.4 GB) —— 占 常驻 内存 的 五分之一,
    而 H3 只 在 768 短边 发布, fp16 的 精度 绰绰 有余 (实测 PSNR 74.7 dB).
    转 完 省 5.2 GB, 而且 **不 用 传 权重** —— 各 台 机 自己 转 就 行.

做法:
    读 safetensors → 每个 浮点 张量 astype(float16) → 写回.
    原 权重 改名 成 `*.f32` 留着 (想 回退 就 改名 回来).

⚠ 配套 改动 (必须有, 否则 白 转):
    pipeline.py 的 `_decode_video` / `_decode_audio` 要 **跟随 权重 的 dtype** ——
    MLX 会 把 混合 dtype 的 运算 提升 到 float32, 硬编码 float32 latent 会 把
    fp16 权重 又 升 回 f32.

用法:
    source ~/.ours/mlx_server/env.sh
    python tools/make_vae_fp16.py --in-place
    # 或者 写 到 新 的 根 目录:
    python tools/make_vae_fp16.py --out ~/.ours/models/.../FL2VA_fp16
"""
import argparse
import os
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def convert(src_file: Path, dst_file: Path, backup: Path | None):
    import mlx.core as mx

    t0 = time.time()
    tensors = mx.load(str(src_file))
    before = sum(v.nbytes for v in tensors.values())
    out = {}
    for key, value in tensors.items():
        if value.dtype in (mx.float32, mx.float16, mx.bfloat16):
            out[key] = value.astype(mx.float16)
        else:
            out[key] = value
    mx.eval(list(out.values()))
    after = sum(v.nbytes for v in out.values())
    if backup is not None and backup.exists():
        backup.unlink()
    if backup is not None:
        shutil.move(str(src_file), str(backup))
    dst_file.parent.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(dst_file), out)
    count = len(tensors)
    del tensors, out
    import gc
    gc.collect()
    mx.clear_cache()
    return count, before, after, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="", help="FL2VA 根 目录 (默认 env 的 H3M_MLX_ROOT)")
    ap.add_argument("--out", default="", help="输出 根 目录 (默认 就地 替换)")
    ap.add_argument("--in-place", action="store_true", help="就地 替换 (原 权重 留 *.f32)")
    ap.add_argument("--no-backup", action="store_true")
    ap.add_argument("--only", default="", help="只 转 指定 的 那 一个 (video_vae / audio_vae)")
    args = ap.parse_args()

    import engine as ENG

    src = Path(args.src) if args.src else Path(ENG.MLX_ROOT)
    out = Path(args.out) if args.out else src

    jobs = [
        ("video_vae", src / "video_vae" / "source" / "model.safetensors",
         out / "video_vae" / "source" / "model.safetensors"),
        ("audio_vae", src / "audio_vae" / "model.safetensors",
         out / "audio_vae" / "model.safetensors"),
    ]

    for tag, sfile, dfile in jobs:
        if args.only and tag != args.only:
            continue
        if not sfile.exists():
            print("[vae-fp16] 跳过 %s —— %s 不存在" % (tag, sfile), flush=True)
            continue
        inplace = sfile.resolve() == dfile.resolve()
        if inplace and not args.in_place:
            print("[vae-fp16] 跳过 %s —— 源 目标 相同 (要 转换 请 加 --in-place)" % tag, flush=True)
            continue
        backup = None
        if args.in_place and not args.no_backup:
            backup = sfile.with_suffix(sfile.suffix + ".f32")
        if inplace:
            # mx.save_safetensors 会 自动 补 ".safetensors" 后缀 —— 名字 必须 自带.
            tmp = sfile.with_name(sfile.name + ".fp16tmp.safetensors")
            n, before, after, dt = convert(sfile, tmp, backup)
            tmp.replace(sfile)
        else:
            if dfile.exists():
                dfile.unlink()
            n, before, after, dt = convert(sfile, dfile, backup)
        print("[vae-fp16] %s: %d 个 张量, %.2f GB -> %.2f GB (%.0f 秒)%s"
              % (tag, n, before / 1e9, after / 1e9, dt,
                 " | 原 权重: %s" % backup if backup else ""), flush=True)

    if args.out and out.resolve() != src.resolve():
        for name in ("model_index.json", "processor", "text_encoder", "tokenizer"):
            s = src / name
            d = out / name
            if not s.exists() or d.exists():
                continue
            d.symlink_to(s)
        for name in ("config.json", "config.yaml", "metadata.json"):
            for sub in ("audio_vae", "video_vae"):
                s = src / sub / name
                d = out / sub / name
                if s.exists() and not d.exists():
                    d.symlink_to(s)
        print("[vae-fp16] 输出 根 目录: %s" % out, flush=True)
    print("[vae-fp16] 完 事", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
