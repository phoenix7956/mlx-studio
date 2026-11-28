"""Where does the DiT's attention time actually go?

Standalone attention at 24,866 rows runs at 0.27s (cold) to 0.64s (throttled), but the
same call inside the real DiT measures 2.4-3.3s. This probe times the SDPA call itself
inside the real model and dumps the tensor metadata, so we can see whether the DiT is
hitting a different kernel path (dtype / layout / residency) or whether the time is
really in the projections around it.

Usage:
    python3 tools/probe_dit_attn.py --sec 3 --steps 1
"""

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sec", type=float, default=3.0)
    ap.add_argument("--width", type=int, default=1344)
    ap.add_argument("--height", type=int, default=768)
    ap.add_argument("--steps", type=int, default=1)
    ap.add_argument("--mem-limit", type=float, default=96)
    ap.add_argument("--cache-limit", type=float, default=64)
    ap.add_argument("--no-limits", action="store_true")
    ap.add_argument("--max-calls", type=int, default=60)
    ap.add_argument("--repeat", type=int, default=1,
                    help="run the DiT forward N times in one process; the "
                         "second run tells us whether the slowdown is transient "
                         "(thermal/power) or persistent state")
    args = ap.parse_args()

    import mlx.core as mx
    import mlx_mem

    if not args.no_limits:
        mlx_mem.apply_limits(mem_gib=args.mem_limit or None,
                             cache_gib=args.cache_limit or None)

    real_sdpa = mx.fast.scaled_dot_product_attention
    calls = []

    def timed_sdpa(q, k, v, *a, **kw):
        # Force q/k/v (and the projections behind them) to be materialised
        # *before* the clock starts, so the measurement covers the attention
        # kernel alone and not the lazy graph that produced its inputs.
        mx.eval(q, k, v)
        t0 = time.perf_counter()
        out = real_sdpa(q, k, v, *a, **kw)
        mx.eval(out)
        dt = time.perf_counter() - t0
        if len(calls) == 2 and q.shape[2] > 5000:
            capture(q, k, v)
        calls.append(
            {
                "sec": dt,
                "shape": tuple(q.shape),
                "dtype": str(q.dtype),
                "k_dtype": str(k.dtype),
                "v_dtype": str(v.dtype),
                "q_strides": getattr(q, "strides", None),
                "k_strides": getattr(k, "strides", None),
                "v_strides": getattr(v, "strides", None),
                "mask": kw.get("mask", a[0] if a else None),
                "active": mx.get_active_memory() / 1e9,
                "cache": mx.get_cache_memory() / 1e9,
            }
        )
        return out

    mx.fast.scaled_dot_product_attention = timed_sdpa

    # Capture one layer's real q/k/v and bench them in isolation. This splits the
    # "fresh allocation is slow" hypothesis apart from the "23.5 GB of resident
    # weights is slow" one: re-running on the *same* tensors that are fast means
    # cold pages; if they stay slow, the environment is the problem.
    captured = {}

    def capture(q, k, v):
        if captured:
            return
        captured["q"], captured["k"], captured["v"] = q, k, v
        shape = tuple(q.shape)
        d = shape[-1]
        print("\n[bench] captured real q/k/v %s" % (shape,), flush=True)

        def bench(tag, qq, kk, vv):
            times = []
            for _ in range(3):
                mx.eval(qq, kk, vv)
                t0 = time.perf_counter()
                out = real_sdpa(qq, kk, vv, scale=d**-0.5)
                mx.eval(out)
                times.append(time.perf_counter() - t0)
                del out
            flops = 4.0 * shape[0] * shape[1] * shape[2] * shape[2] * d
            print(
                "  %-26s %s  -> %.1f TFLOPS"
                % (tag, " ".join("%.3f" % t for t in times),
                   flops / min(times) / 1e12),
                flush=True,
            )

        bench("real tensors (as-is)", q, k, v)
        bench("real tensors (again)", q, k, v)
        qc, kc, vc = mx.contiguous(q), mx.contiguous(k), mx.contiguous(v)
        bench("contiguous copies", qc, kc, vc)
        del qc, kc, vc
        fresh = [mx.random.normal(shape=shape).astype(mx.bfloat16) for _ in range(3)]
        bench("fresh random same shape", *fresh)
        del fresh
        mx.clear_cache()
        bench("real tensors (post-clear)", q, k, v)

    import engine as ENG  # noqa: F401  (puts the vendored port on sys.path)
    from minimax_h3_mlx.dit import Attention, TransformerBlock

    attn_total = {"sec": 0.0}

    orig_attn = Attention.__call__

    def attn(self, *a, **kw):
        t0 = time.perf_counter()
        r = orig_attn(self, *a, **kw)
        mx.eval(r)
        attn_total["sec"] += time.perf_counter() - t0
        return r

    orig_block = TransformerBlock.__call__

    def block(self, *a, **kw):
        n0 = len(calls)
        t0 = time.perf_counter()
        r = orig_block(self, *a, **kw)
        mx.eval(r)
        dt = time.perf_counter() - t0
        inner = calls[n0:]
        sdpa = sum(c["sec"] for c in inner)
        print(
            "  block %2d: %6.2fs total | sdpa %6.2fs (%d calls) | rest %6.2fs"
            % (getattr(self, "_probe_idx", -1), dt, sdpa, len(inner), dt - sdpa),
            flush=True,
        )
        if inner:
            c = inner[0]
            print(
                "           sdpa shape=%s dtype=%s k=%s v=%s mask=%r active=%.1fG cache=%.1fG"
                % (c["shape"], c["dtype"], c["k_dtype"], c["v_dtype"],
                   c["mask"], c["active"], c["cache"]),
                flush=True,
            )
            print(
                "           strides q=%s k=%s v=%s"
                % (c["q_strides"], c["k_strides"], c["v_strides"]),
                flush=True,
            )
        return r

    Attention.__call__ = attn
    TransformerBlock.__call__ = block

    eng = ENG.Engine()
    eng.load()
    for i, b in enumerate(eng.pipe.dit.blocks):
        try:
            b._probe_idx = i
        except Exception:
            pass

    for run in range(args.repeat):
        calls.clear()
        t0 = time.time()
        print("\n[probe] === run %d/%d === 开始 生成 (秒=%.1f) ..."
              % (run + 1, args.repeat, args.sec), flush=True)
        eng.generate("a cinematic shot of a rainy street at night",
                     seconds=args.sec, steps=args.steps, seed=7,
                     width=args.width, height=args.height)
        print("[probe] run %d 用时 %.1f 秒" % (run + 1, time.time() - t0),
              flush=True)

    if calls:
        secs = [c["sec"] for c in calls]
        print("\n[summary] sdpa calls=%d  total=%.1fs  first=%.3fs  last=%.3fs"
              % (len(secs), sum(secs), secs[0], secs[-1]), flush=True)


if __name__ == "__main__":
    main()
