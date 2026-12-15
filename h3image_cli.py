#!/usr/bin/env python3
"""H3-Image 文生图 CLI —— 我们 自己 量化 的 4bit 权重.

    python3 h3image_cli.py --prompt "..." --output /tmp/x.png \
        [--width 4096] [--height 4096] [--seed 42]

88 上 没 权重 时, 通过 ssh 调 这个 (249 上 有 权重).
"""

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def main() -> int:
    parser = argparse.ArgumentParser(description="MiniMax-H3-Image 文生图 (我们 的 4bit)")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--width", type=int, default=4096)
    parser.add_argument("--height", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bits", type=int, default=6, choices=(4, 6, 8),
                        help="DiT 量化 宽度 (4/6/8)")
    parser.add_argument("--ref", action="append", default=[],
                        help="参考图 路径 (可 多次 传) —— 参考图 编辑")
    args = parser.parse_args()

    port_dir = os.environ.get("H3M_PORT_DIR", os.path.expanduser("~/.ours/vendor/minimax-h3_mlx_src"))
    for path in (port_dir, HERE):
        if path and path not in sys.path:
            sys.path.insert(0, path)

    from h3image_pipeline import H3ImagePipeline

    home = os.path.expanduser("~")
    model_dir = os.path.join(home, ".ours/models/h3-image")
    dit_dir = os.path.join(home, ".ours/quant/h3-image-%dbit" % args.bits)
    # 文字塔 走 mlx_paths (单一 真源): 老 的 "h3-image-te-4bit" 已 在 2026-12-12
    # 合并 成 "h3-te-4bit" (出图 与 出片 共用 一份), 硬编码 会 找不到 权重.
    try:
        import mlx_paths
        te_dir = mlx_paths.quant_dir("h3-te-4bit")
    except Exception:
        te_dir = os.path.join(home, ".ours/quant/h3-te-4bit")
    pipe = H3ImagePipeline(
        dit_dir=dit_dir,
        te_dir=te_dir,
        te_source_dir=os.path.join(model_dir, "text_encoder"),
        vae_file=os.path.join(model_dir, "vae", "diffusion_pytorch_model.safetensors"),
        vae_config=os.path.join(model_dir, "vae", "config.json"),
        verbose=True,
    )
    image = pipe.generate(args.prompt, width=args.width, height=args.height, seed=args.seed,
                          references=args.ref or None)
    image.save(args.output)
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
