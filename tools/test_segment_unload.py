"""段 间 卸载 的 实测 (本机): 小窗口 (22 帧) + 卸 完 再 出 一 段.

跑法 (先 source 本机 env.sh):
    source ~/.ours/mlx_server/env.sh
    /Users/feng/.venvs/mtx/bin/python tools/test_segment_unload.py --frames 22 --steps 7

输出:
    A 段: 加载 耗时 / 每步 耗时
    卸 一 段 (软): MLX 活跃 / 缓存
    B 段: 重新加载 耗时 / 每步 耗时   ← 关键: 应该 和 A 段 **一样平**
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def make_frame(w, h):
    from PIL import Image
    import random
    random.seed(7)
    im = Image.new("RGB", (w, h))
    px = im.load()
    for y in range(0, h, 8):
        for x in range(0, w, 8):
            c = ((x * 7) % 256, (y * 5) % 256, ((x + y) * 3) % 256)
            for dy in range(8):
                for dx in range(8):
                    if y + dy < h and x + dx < w:
                        px[x + dx, y + dy] = c
    return im


def run(eng, args, tag):
    steps = []
    eng.on_step_done = lambda i, dt: steps.append((i, dt))
    im = make_frame(args.width, args.height)
    t0 = time.time()
    res = eng.generate(
        "a glass cup on a wooden table, slow camera push in",
        seconds=args.frames / 24.0,
        steps=args.steps,
        seed=42,
        height=args.height,
        width=args.width,
        images=[im],
        keyframe_anchors=("first",),
    )
    el = time.time() - t0
    print("[%s] %d 帧 / %d 步 / %.1fs 总耗时 → %.2f 秒/帧"
          % (tag, res.video.shape[0], args.steps, el, el / max(1, res.video.shape[0])),
          flush=True)
    print("[%s] 每步: %s" % (tag, " ".join("%.1f" % d for _, d in steps)), flush=True)
    return steps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=22)
    ap.add_argument("--steps", type=int, default=7)
    ap.add_argument("--width", type=int, default=1344)
    ap.add_argument("--height", type=int, default=704)
    args = ap.parse_args()

    import mlx.core as mx
    from engine import Engine

    eng = Engine()
    t0 = time.time()
    eng.load()
    print("=== 冷加载: %.1fs ===" % (time.time() - t0), flush=True)

    a = run(eng, args, "A 段")
    print("[mem] A 段 后: 活跃 %.1fG 缓存 %.1fG"
          % (mx.get_active_memory() / 1073741824.0,
             mx.get_cache_memory() / 1073741824.0), flush=True)

    print("=== 卸 一段 (软: del + gc, 不 clear_cache) ===", flush=True)
    eng.unload_segment(hard=False)
    print("[mem] 卸 完: 活跃 %.1fG 缓存 %.1fG"
          % (mx.get_active_memory() / 1073741824.0,
             mx.get_cache_memory() / 1073741824.0), flush=True)

    t0 = time.time()
    eng.load()
    print("=== 重新加载: %.1fs ===" % (time.time() - t0), flush=True)

    b = run(eng, args, "B 段")

    sa = [d for _, d in a]
    sb = [d for _, d in b]
    print("=== 对比 ===")
    print("A 段 每步: 均 %.1fs 最大 %.1fs" % (sum(sa) / len(sa), max(sa)))
    print("B 段 每步: 均 %.1fs 最大 %.1fs" % (sum(sb) / len(sb), max(sb)))
    verdict = "OK —— 卸 完 再 出, 速度 没 退化" if max(sb) < max(sa) * 1.25 else \
        "⚠ B 段 明显 变慢 —— 卸 的 方式 有 问题"
    print(verdict)


if __name__ == "__main__":
    main()
