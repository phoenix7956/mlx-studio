#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""requant_dit.py —— 把 已经 量化 好 的 DiT **重新 量化**, 不 重读 62G 原始 bf16 权重.

背景 (2026-12-05):
    现有 的 h3-mlx-4bit: 核心 4bit + **AdaLN 投影 8bit**.
    AdaLN 是 全 模型 最大 的 一 块 —— 50 blocks x [96768, 2688]:
        打包 权重 13.0G (uint32 位串) + scales/biases 1.0G (bf16) = **14.0G**, 占 整个 DiT 的 54%.
    而 它 的 输入 **只有 timestep embedding** (跟 序列 长度 无关), 所以 量化 它 的 精度 代价 极 小.

做法:
    现有 目录 里 的 adaln 权重 已经 是 打包 好 的 (uint32 + scales + biases):
        反量化 回 bf16 → 再 量化 到 目标 位数.
    8bit 那 一 层 的 误差 (rel-L2 ~0.7%) 远 小于 4bit 本身 的 误差, 所以 结果 就是 一次 干净 的
    4bit 量化 —— 不 需要 62G 的 bf16 原始 权重 在 场.

质量 闸门 (脚本 自己 跑):
    重新 量化 前后 各 建 一 次 **调制表** (AdaLN 投影 的 输出), 比 rel-L2.
    判据 (跟 port 量化 DiT 的 口径 一致):
        rel-L2 < 0.02  → 通过
        rel-L2 < 0.05  → 勉强 (能 出片, 但 要 盯 着 看)
        更大          → 别 用
    对照: 4bit **核心** 自己 的 velocity 误差 已经 是 0.033 —— AdaLN 的 误差 应该 明显 小于 它.

用法:
    source ~/.ours/mlx_server/env.sh
    python tools/requant_dit.py --src ~/.ours/quant/h3-mlx-4bit \
                                --out ~/.ours/quant/h3-mlx-4bit-v2 --adaln-bits 4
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="", help="现有 的 量化 目录 (默认 env 的 H3M_QUANT_DIR)")
    ap.add_argument("--out", default="", help="输出 目录")
    ap.add_argument("--adaln-bits", type=int, default=4, choices=(4, 6, 8))
    ap.add_argument("--group-size", type=int, default=64)
    ap.add_argument("--shard-gb", type=float, default=5.0)
    ap.add_argument("--force", action="store_true", help="质量 闸门 不过 也 写")
    args = ap.parse_args()

    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten

    import engine as ENG
    from minimax_h3_mlx.dit import timestep_embedding
    from minimax_h3_mlx.load import load_dit
    from minimax_h3_mlx.scheduler import MiniMaxH3Scheduler

    src = Path(args.src) if args.src else Path(ENG.QUANT_DIR)
    out = Path(args.out) if args.out else src.with_name(src.name + "-v2")

    print("[requant-dit] 源: %s" % src, flush=True)
    print("[requant-dit] 出: %s" % out, flush=True)

    t0 = time.time()
    dit = load_dit(src, verbose=True)
    print("[requant-dit] 装好 (%.0f 秒), %.1f GB" % (time.time() - t0, _footprint(dit.parameters())), flush=True)

    # -- 质量 闸门: 调制表 对比 ------------------------------------------------------------
    sched = MiniMaxH3Scheduler(shift=12.0)
    sched.set_timesteps(8)
    ts = sched.timesteps
    temb = dit.time_embedder(timestep_embedding(ts, dit.config.timestep_input_dim))
    mx.eval(temb)
    print("[requant-dit] 建 调制表 (%d 个 timestep) —— 量化 前" % ts.shape[0], flush=True)
    before = [tuple(t.astype(mx.float32) for t in block.adaln_proj(temb)) for block in dit.blocks]
    mx.eval([t for tbl in before for t in tbl])

    # -- 重新 量化 ---------------------------------------------------------------------------
    changed = 0
    for block in dit.blocks:
        linear = block.adaln_proj.linear
        if not isinstance(linear, nn.QuantizedLinear):
            continue
        w = mx.dequantize(linear.weight, linear.scales, linear.biases,
                           linear.group_size, linear.bits)
        packed, scales, biases = mx.quantize(w, args.group_size, args.adaln_bits)
        linear.weight = packed
        linear.scales = scales
        linear.biases = biases
        linear.bits = args.adaln_bits
        changed += 1
    mx.eval(dit.parameters())
    gc.collect()
    mx.clear_cache()
    print("[requant-dit] 重新 量化 %d 个 adaln 投影 -> %d bit" % (changed, args.adaln_bits), flush=True)

    print("[requant-dit] 建 调制表 —— 量化 后", flush=True)
    after = [tuple(t.astype(mx.float32) for t in block.adaln_proj(temb)) for block in dit.blocks]
    mx.eval([t for tbl in after for t in tbl])

    per_block = []
    for i, (b, a) in enumerate(zip(before, after)):
        num_sq = mx.zeros((), dtype=mx.float32)
        den_sq = mx.zeros((), dtype=mx.float32)
        for x, y in zip(b, a):
            num_sq = num_sq + mx.sum((x - y) ** 2)
            den_sq = den_sq + mx.sum(x ** 2)
        num = mx.sqrt(num_sq)
        den = mx.sqrt(den_sq)
        per_block.append(float((num / den).item()))
    rel = sum(per_block) / len(per_block)
    worst = max(per_block)
    verdict = "通过" if rel < 0.02 else ("勉强" if rel < 0.05 else "别 用")
    print("[requant-dit] 调制表 rel-L2 = %.5f (最差 block %.5f) -> %s" % (rel, worst, verdict), flush=True)
    print("[requant-dit] 对照: 4bit 核心 的 velocity 误差 是 0.033", flush=True)
    del before, after
    gc.collect()
    mx.clear_cache()

    if rel >= 0.05 and not args.force:
        print("[requant-dit] 质量 闸门 不过 —— 没有 写. 加 --force 才 写.", flush=True)
        return 1

    # -- 写 ---------------------------------------------------------------------------------
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(src / "config.json", out / "config.json")

    tensors = dict(tree_flatten(dit.parameters()))
    limit = int(args.shard_gb * 1e9)
    shard, size, index, names = {}, 0, 0, []
    for key in sorted(tensors):
        value = tensors[key]
        if shard and size + value.nbytes > limit:
            index += 1
            name = "model-%05d-of-%05d.safetensors" % (index, 0)
            print("[requant-dit] 写 %s (%.1f GB)" % (name, size / 1e9), flush=True)
            mx.save_safetensors(str(out / name), shard)
            names.append(name)
            shard, size = {}, 0
        shard[key] = value
        size += value.nbytes
    total = index + 1
    name = "model-%05d-of-%05d.safetensors" % (total, total)
    print("[requant-dit] 写 %s (%.1f GB)" % (name, size / 1e9), flush=True)
    mx.save_safetensors(str(out / name), shard)
    names.append(name)

    for i, old in enumerate(names, start=1):
        new = "model-%05d-of-%05d.safetensors" % (i, total)
        if old != new and (out / old).exists():
            os.rename(out / old, out / new)

    with open(src / "quant_config.json") as fh:
        recipe = json.load(fh)
    recipe["adaln_bits"] = args.adaln_bits
    recipe["requantized_from"] = str(src)
    recipe["modulation_table_rel_l2"] = round(rel, 6)
    recipe["gb_on_disk"] = round(_footprint(dit.parameters()), 2)
    with open(out / "quant_config.json", "w") as fh:
        json.dump(recipe, fh, indent=2)
    print("[requant-dit] 完 事 —— %s (%.1f GB, 调制表 rel-L2 %.5f)"
          % (out, _footprint(dit.parameters()), rel), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
