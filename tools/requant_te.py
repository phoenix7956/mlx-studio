#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""requant_te.py —— 重新 量化 文字塔 (Qwen3-VL): 视觉塔 bf16 → 4bit.

背景 (2026-12-05):
    现有 的 h3-te-4bit: 语言塔 已经 4bit (12.2G), 但 **视觉塔 还是 bf16 (1.19G)** ——
    视觉塔 的 线性层 (attn.qkv / attn.proj / mlp.linear_fc1 / mlp.linear_fc2) 跟 语言塔
    一模一样, 量化 得 了. 上游 之所以 不 量化, 是 因为 视觉塔 的 误差 会 通过 **deepstack**
    注入 到 条件 向量 里 被 放大 —— 所以 这里 **先 量 再 存**.

质量 闸门 (脚本 自己 跑, 在 同 一个 进程 里):
    同一个 提示词 + 同一 张 图, 视觉塔 bf16 vs 4bit, 比 条件 向量 的 rel-L2.
    语言塔 两次 都 是 4bit (完全 相同), 所以 测 出来 的 差异 **就是** 视觉塔 量化 造成 的.
    判据:
        rel-L2 < 0.02  → 通过
        rel-L2 < 0.05  → 勉强 (能 出片, 但 要 盯 着 看)
        更大          → 别 用

用法:
    source ~/.ours/mlx_server/env.sh
    python tools/requant_te.py --src ~/.ours/quant/h3-te-4bit \
                               --out ~/.ours/quant/h3-te-4bit-v2 --vision-bits 4
"""
import argparse
import gc
import json
import os
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _footprint(tree) -> float:
    from mlx.utils import tree_flatten
    params = tree.parameters() if hasattr(tree, "parameters") else tree
    return sum(v.nbytes for _, v in tree_flatten(params) if hasattr(v, "nbytes")) / 1e9


def _rel_l2(a, b) -> float:
    import mlx.core as mx
    a = a.astype(mx.float32)
    b = b.astype(mx.float32)
    num = mx.sqrt(mx.sum((a - b) ** 2))
    den = mx.sqrt(mx.sum(a * a))
    return float((num / den).item())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="", help="现有 的 量化 目录 (默认 env 的 H3M_TE_QUANT_DIR)")
    ap.add_argument("--out", default="", help="输出 目录")
    ap.add_argument("--vision-bits", type=int, default=4, choices=(4, 6, 8))
    ap.add_argument("--group-size", type=int, default=64)
    ap.add_argument("--shard-gb", type=float, default=4.0)
    ap.add_argument("--image", default="", help="首帧 图 (可 选)")
    ap.add_argument("--prompt", default="a cinematic shot of a rainy street at night, neon lights")
    ap.add_argument("--force", action="store_true", help="质量 闸门 不过 也 写")
    args = ap.parse_args()

    import mlx.core as mx
    from mlx.utils import tree_flatten

    import engine as ENG
    from minimax_h3_mlx.quantize import te_predicate
    from minimax_h3_mlx.text_encoder import MiniMaxH3TextEncoder

    src = Path(args.src) if args.src else Path(ENG.TE_QUANT_DIR)
    out = Path(args.out) if args.out else src.with_name(src.name + "-v2")
    source_dir = Path(ENG.MLX_ROOT) / "text_encoder"

    print("[requant-te] 源: %s" % src, flush=True)
    print("[requant-te] 出: %s" % out, flush=True)

    images = []
    if args.image:
        from PIL import Image
        images = [Image.open(args.image).convert("RGB")]

    t0 = time.time()
    te = MiniMaxH3TextEncoder(src, load_vision=True, source_dir=source_dir, verbose=True)
    print("[requant-te] 装好 (%.0f 秒)" % (time.time() - t0), flush=True)
    before = _footprint(te.language) + _footprint(te.vision)
    print("[requant-te] 量化 前: %.1f GB (语言 %.1f + 视觉 %.1f)"
          % (before, _footprint(te.language), _footprint(te.vision)), flush=True)

    # -- 基准 (视觉塔 bf16) ------------------------------------------------------------------
    t0 = time.time()
    hidden_ref, _tags = te.encode(args.prompt, images)
    mx.eval(hidden_ref)
    dt = time.time() - t0
    print("[requant-te] 基准 编码 %.2f 秒 | 行数 %s" % (dt, hidden_ref.shape), flush=True)

    # -- 重新 量化 视觉塔 --------------------------------------------------------------------
    from mlx.nn import quantize as _quantize
    pred = te_predicate(args.vision_bits, args.group_size)
    _quantize(te.vision, group_size=args.group_size, bits=args.vision_bits, class_predicate=pred)
    mx.eval(te.vision.parameters())
    gc.collect()
    mx.clear_cache()
    after = _footprint(te.language) + _footprint(te.vision)
    print("[requant-te] 量化 后: %.1f GB (视觉 %.1f)" % (after, _footprint(te.vision)), flush=True)

    # -- 闸门 -------------------------------------------------------------------------------
    t0 = time.time()
    hidden_new, _tags = te.encode(args.prompt, images)
    mx.eval(hidden_new)
    dt = time.time() - t0
    rel = _rel_l2(hidden_ref, hidden_new)
    verdict = "通过" if rel < 0.02 else ("勉强" if rel < 0.05 else "别 用")
    print("[requant-te] 条件 向量 rel-L2 = %.5f (编码 %.2f 秒) -> %s" % (rel, dt, verdict), flush=True)
    print("[requant-te] 对照: 语言塔 4bit 本身 已 贡献 0.018", flush=True)
    del hidden_ref, hidden_new
    gc.collect()
    mx.clear_cache()

    if rel >= 0.05 and not args.force:
        print("[requant-te] 质量 闸门 不过 —— 没有 写. 加 --force 才 写.", flush=True)
        return 1

    # -- 写 ---------------------------------------------------------------------------------
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)

    tensors = {}
    for path, value in tree_flatten(te.language.parameters()):
        tensors["model.language_model." + path] = value
    for path, value in tree_flatten(te.vision.parameters()):
        tensors["model.visual." + path] = value

    limit = int(args.shard_gb * 1e9)
    shard, size, index, names = {}, 0, 0, []
    for key in sorted(tensors):
        value = tensors[key]
        if shard and size + value.nbytes > limit:
            index += 1
            name = "model-%05d-of-%05d.safetensors" % (index, 0)
            print("[requant-te] 写 %s (%.1f GB)" % (name, size / 1e9), flush=True)
            mx.save_safetensors(str(out / name), shard)
            names.append(name)
            shard, size = {}, 0
        shard[key] = value
        size += value.nbytes
    total = index + 1
    name = "model-%05d-of-%05d.safetensors" % (total, total)
    print("[requant-te] 写 %s (%.1f GB)" % (name, size / 1e9), flush=True)
    mx.save_safetensors(str(out / name), shard)
    names.append(name)

    for i, old in enumerate(names, start=1):
        new = "model-%05d-of-%05d.safetensors" % (i, total)
        if old != new and (out / old).exists():
            os.rename(out / old, out / new)

    with open(src / "quant_config.json") as fh:
        recipe = json.load(fh)
    recipe["quantize_vision_bits"] = args.vision_bits
    recipe["requantized_from"] = str(src)
    recipe["condition_rel_l2"] = round(rel, 6)
    recipe["gb_before"] = round(before, 2)
    recipe["gb_after"] = round(after, 2)
    with open(out / "quant_config.json", "w") as fh:
        json.dump(recipe, fh, indent=2)
    print("[requant-te] 完 事 —— %s (%.1f GB, 条件 rel-L2 %.5f)" % (out, after, rel), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
