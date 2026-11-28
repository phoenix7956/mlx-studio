"""Which SDPA path does MLX actually take, and how fast is each one?

The DiT runs full self-attention over the packed sequence (B=1, H=56, S=rows, D=head_dim).
MLX has several implementations behind ``mx.fast.scaled_dot_product_attention``: a fused
flash-style kernel and a fallback that materialises the score matrix. The fallback is
O(S^2) in both time and memory, so at S=24452 the score matrix is ~67 GB.

This probe measures each path so we can tell which one the DiT is actually hitting and
what the fast path would buy us.

Usage:  python tools/probe_sdpa_paths.py [--sizes 1024,4096,...] [--heads 56]
"""

import argparse
import time

import mlx.core as mx


def timeit(fn, iters=3, warmup=1):
    for _ in range(warmup):
        fn()
    mx.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    mx.synchronize()
    return (time.perf_counter() - t0) / iters


def tflops(b, h, s, d, seconds):
    # 2*B*H*S*S*D for Q@K^T plus the same again for P@V.
    flops = 4.0 * b * h * s * s * d
    return flops / seconds / 1e12


def make_pair(b, h, s, d, dtype, transposed):
    """Return q, k, v as (B, H, S, D)."""
    if transposed:
        # Emulate the DiT layout: packed as (B, S, H, D) then transposed to (B, H, S, D),
        # so the array is a strided view rather than a contiguous block.
        qkv = mx.random.normal(shape=(b, s, h, 3 * d)).astype(dtype)
        qkv = qkv.reshape(b, s, h, 3, d)
        q = qkv[:, :, :, 0].transpose(0, 2, 1, 3)
        k = qkv[:, :, :, 1].transpose(0, 2, 1, 3)
        v = qkv[:, :, :, 2].transpose(0, 2, 1, 3)
        return q, k, v
    q = mx.random.normal(shape=(b, h, s, d)).astype(dtype)
    k = mx.random.normal(shape=(b, h, s, d)).astype(dtype)
    v = mx.random.normal(shape=(b, h, s, d)).astype(dtype)
    return q, k, v


def run(args):
    dtypes = {"bf16": mx.bfloat16, "fp16": mx.float16, "fp32": mx.float32}
    for dtype_name in args.dtypes:
        dtype = dtypes[dtype_name]
        print(f"\n=== dtype={dtype_name} heads={args.heads} ===")
        for s in args.sizes:
            for d in args.head_dims:
                b, h = 1, args.heads
                scale = d**-0.5

                for transposed in (False, True):
                    q, k, v = make_pair(b, h, s, d, dtype, transposed)
                    label = "transposed" if transposed else "contiguous"
                    try:
                        mx.eval(q, k, v)
                        base = mx.get_peak_memory()
                        mx.reset_peak_memory()
                        fn = lambda: mx.eval(
                            mx.fast.scaled_dot_product_attention(q, k, v, scale=scale)
                        )
                        sec = timeit(fn)
                        peak = (mx.get_peak_memory() - base) / 1e9
                        tf = tflops(b, h, s, d, sec)
                        print(
                            f"{s:>8} {d:>4} fast/{label:<18} {sec:>9.3f} {tf:>9.1f} {peak:>8.2f}"
                        )
                    except Exception as exc:  # noqa: BLE001
                        print(f"{s:>8} {d:>4} fast/{label:<18} FAILED: {exc}")
                    finally:
                        del q, k, v
                        mx.clear_cache()

                # force_fused asks MLX to use the fused kernel even when it would
                # otherwise pick the memory-lighter fallback.
                q, k, v = make_pair(b, h, s, d, dtype, True)
                try:
                    mx.eval(q, k, v)
                    base = mx.get_peak_memory()
                    mx.reset_peak_memory()
                    fn = lambda: mx.eval(
                        mx.fast.scaled_dot_product_attention(
                            q, k, v, scale=scale, force_fused=True
                        )
                    )
                    sec = timeit(fn)
                    peak = (mx.get_peak_memory() - base) / 1e9
                    tf = tflops(b, h, s, d, sec)
                    print(
                        f"{s:>8} {d:>4} fast/force_fused{'':<8} {sec:>9.3f} {tf:>9.1f} {peak:>8.2f}"
                    )
                except Exception as exc:  # noqa: BLE001
                    print(f"{s:>8} {d:>4} fast/force_fused       FAILED: {exc}")
                finally:
                    del q, k, v
                    mx.clear_cache()

                # The naive op materialises the full score matrix. MLX only ships the
                # fused entry point, so compare against a causal-mask run instead.
                if s <= args.naive_max:
                    q, k, v = make_pair(b, h, s, d, dtype, True)
                    try:
                        mx.eval(q, k, v)
                        base = mx.get_peak_memory()
                        mx.reset_peak_memory()
                        fn = lambda: mx.eval(
                            mx.fast.scaled_dot_product_attention(
                                q, k, v, scale=scale, mask="causal"
                            )
                        )
                        sec = timeit(fn, iters=1, warmup=0)
                        peak = (mx.get_peak_memory() - base) / 1e9
                        tf = tflops(b, h, s, d, sec)
                        print(
                            f"{s:>8} {d:>4} naive/{'':<18} {sec:>9.3f} {tf:>9.1f} {peak:>8.2f}"
                        )
                    except Exception as exc:  # noqa: BLE001
                        print(f"{s:>8} {d:>4} naive                  FAILED: {exc}")
                    finally:
                        del q, k, v
                        mx.clear_cache()

                # Query-chunked attention. Every query already attends to every
                # key, so splitting the query axis into chunks is mathematically
                # identical -- it only changes the shape the kernel sees.
                if args.chunk_sizes:
                    for chunk in args.chunk_sizes:
                        if chunk >= s:
                            continue
                        q, k, v = make_pair(b, h, s, d, dtype, True)
                        try:
                            mx.eval(q, k, v)
                            base = mx.get_peak_memory()
                            mx.reset_peak_memory()

                            def fn(chunk=chunk, q=q, k=k, v=v):
                                parts = [
                                    mx.fast.scaled_dot_product_attention(
                                        q[i : i + chunk], k, v, scale=scale
                                    )
                                    for i in range(0, q.shape[2], chunk)
                                ]
                                mx.eval(mx.concatenate(parts, axis=2))

                            sec = timeit(fn, iters=2, warmup=1)
                            peak = (mx.get_peak_memory() - base) / 1e9
                            tf = tflops(b, h, s, d, sec)
                            print(
                                f"{s:>8} {d:>4} chunk{chunk:<19} {sec:>9.3f} {tf:>9.1f} {peak:>8.2f}"
                            )
                        except Exception as exc:  # noqa: BLE001
                            print(f"{s:>8} {d:>4} chunk{chunk:<19} FAILED: {exc}")
                        finally:
                            del q, k, v
                            mx.clear_cache()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--sizes", type=int, nargs="+", default=[1024, 4096, 8192, 16384, 24452])
    p.add_argument("--head-dims", type=int, nargs="+", default=[128])
    p.add_argument("--heads", type=int, default=56)
    p.add_argument("--dtypes", nargs="+", default=["bf16"])
    p.add_argument("--naive-max", type=int, default=8192)
    p.add_argument("--chunk-sizes", type=int, nargs="*", default=[])
    run(p.parse_args())
