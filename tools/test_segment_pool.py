"""段 间 卸载 (池 模式) 的 连续 实测 —— 本机 跑, 不 碰 249.

目的 (2026-12-06): 证明 "权重 留 池 里 + 每段 卸 临时 态" 的 步时 **不 随 段 数 劣化**,
并且 每段 结束 之后 缓存 真的 回 给 驱动 (老板 的 要求: "出第三段的时候,
第一段的加载就应该卸载").

跑法 (先 source 本机 env.sh, 并 让 H3M_PORT_DIR 指 到 本 仓库 的 vendor):
    source ~/.ours/mlx_server/env.sh
    export H3M_PORT_DIR="$PWD/vendor/minimax-h3_mlx_src"
    /Users/feng/.venvs/mtx/bin/python tools/test_segment_pool.py --segments 3 --gap 30

输出 (每 段 一 行):
    段 N: 每步 [..] 均 x.x 秒 | 活跃 xG 缓存 xG | 文件页缓存 xG | 可用 xG
最后 一 行: 判定 —— 后面 的 段 比 第一段 慢 多少 (超 25% = 劣化).
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def make_frame(w, h):
    from PIL import Image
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


def mem_line(tag):
    import mlx.core as mx
    try:
        import mlx_mem
        fc = mlx_mem.file_cache_gib()
        av = mlx_mem.avail_gib()
    except Exception:
        fc = av = -1
    act = mx.get_active_memory() / 1073741824.0
    cac = mx.get_cache_memory() / 1073741824.0
    print("      [mem %s] 活跃 %.1fG 缓存 %.1fG 文件页缓存 %.1fG 可用 %.1fG"
          % (tag, act, cac, fc, av), flush=True)
    return act, cac


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--segments", type=int, default=6)
    ap.add_argument("--frames", type=int, default=22)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--width", type=int, default=1344)
    ap.add_argument("--height", type=int, default=704)
    ap.add_argument("--mode", default=os.environ.get("H3M_SEGMENT_POOL", "pool"),
                    help="pool | full  (段 间 模式)")
    ap.add_argument("--unload", default="soft", help="soft | hard | none")
    ap.add_argument("--gap", type=float, default=0.0,
                    help="段 与 段 之间 空 几 秒 (GPU 满载 后 要 回 boost)")
    args = ap.parse_args()
    os.environ["H3M_SEGMENT_POOL"] = args.mode

    import mlx.core as mx
    from engine import Engine
    import mlx_mem

    print("=== 段 间 模式=%s 卸载=%s 段数=%d 帧=%d 步=%d gap=%.0fs ==="
          % (args.mode, args.unload, args.segments, args.frames, args.steps, args.gap),
          flush=True)
    # ⚠ 2026-12-06: 全局 GPU 排他锁 —— 这 个 脚本 必须 和 server 出片 抢 同一 把 锁.
    #
    # 之前 这个 脚本 直接 load() 就 跑, 完全 绕开 server 的 排他 —— 于是 12-06
    # 上午 我 用 launchctl submit 起了 三 个 (com.test.pool4 / pooltestlocal2 /
    # pooltestlocal3), 三个 python 各 吃 71~75 GB, 合计 221 GB 压 128 GB 的 机器,
    # 压缩器 段位 100% 打满 → fseventsd 抢不到 CPU → watchdog 93 秒 无 check-in
    # → 内核 panic, 09:15:13 重启.
    #
    # 拿 不到 锁 就 直接 退出 (不 等待): 压测 是 我 自己 手动 触发的, 撞上 别人
    # 在 跑 就 应该 立刻 报 "有 人 在 跑", 而不是 默默 变 成 第 二 个 吃 内存 的 进程.
    print("=== 抢 全局 GPU 锁 (一次 只 允许 一个 GPU 任务) ===", flush=True)
    try:
        _lock_cm = mlx_mem.gpu_lock("压测", timeout=0)
        _lock_cm.__enter__()
    except RuntimeError as e:
        print("!!! %s" % e, flush=True)
        print("!!! 拒绝 起 第 二 个 GPU 进程 —— 串行 是 硬 要求. 等 前面 的 跑完 再 来.",
              flush=True)
        sys.exit(2)
    try:
        eng = Engine()
        t0 = time.time()
        eng.load()
        print("=== 冷加载 %.1f 秒 ===" % (time.time() - t0), flush=True)
        mem_line("装载后")

        im = make_frame(args.width, args.height)
        rows = []
        for seg in range(1, args.segments + 1):
            steps = []
            def _cb(i, dt, _s=steps):
                _s.append(dt)
                print("      step %d/%d  %.1fs" % (i + 1, args.steps, dt), flush=True)
            eng.on_step_done = _cb
            t0 = time.time()
            res = eng.generate(
                "a glass cup on a wooden table, slow camera push in, shot %d" % seg,
                seconds=args.frames / 24.0,
                steps=args.steps,
                seed=42 + seg,
                height=args.height,
                width=args.width,
                images=[im],
                keyframe_anchors=("first",),
            )
            el = time.time() - t0
            avg = sum(steps) / len(steps) if steps else 0
            print("  段 %d: %d 帧 / %d 步 / %.1f 秒 → 均 %.1f 秒/步 | 每步 %s"
                  % (seg, res.video.shape[0], args.steps, el, avg,
                     " ".join("%.0f" % d for d in steps)), flush=True)
            rows.append(avg)
            if args.unload != "none" and seg < args.segments:
                eng.unload_segment(hard=(args.unload == "hard"))
            mem_line("段 %d 后" % seg)
            if args.gap > 0 and seg < args.segments:
                print("      空 %.0f 秒 让 GPU 回 boost (持续满载 会 降功耗)" % args.gap,
                      flush=True)
                time.sleep(args.gap)

        first = rows[0]
        worst = max(rows[-3:]) if len(rows) >= 3 else max(rows)
        print("=== 判定 ===")
        print("每段 平均步时: %s" % " ".join("%.1f" % r for r in rows))
        verdict = "OK —— 步时 没 退化" if worst <= first * 1.25 else \
            "⚠ 劣化 —— 后面 %s 比 第一段 %s 慢 %.0f%%" % (
                "%.1f" % worst, "%.1f" % first, (worst / first - 1) * 100)
        print(verdict, flush=True)
    finally:
        _lock_cm.__exit__(None, None, None)


if __name__ == "__main__":
    main()
