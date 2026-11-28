"""probe_dit_dtypes.py —— DiT 到底 跑 在 什么 dtype 上.

为什么: 若 量化 层 的 scale 是 **fp32**, param_dtype() 就 返回 fp32 ——
    整个 DiT (投影 / attention / 打包 序列) 都 会 跑 在 fp32 上,
    比 bf16 慢 ~8 倍, 正好 是 "28 秒/步 → 250 秒/步" 的 差.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    import mlx.core as mx
    import engine as ENG
    from minimax_h3_mlx.dit import param_dtype

    eng = ENG.Engine()
    eng.load()
    dit = eng.pipe.dit

    print("[dtype] blocks: %d" % len(dit.blocks), flush=True)
    b = dit.blocks[0]
    for name, mod in (("qkv_proj", b.attn.qkv_proj),
                      ("out_proj", b.attn.out_proj),
                      ("fc1", b.mlp.fc1),
                      ("fc2", b.mlp.fc2),
                      ("condition_proj", dit.condition_proj),
                      ("video_patch_proj", dit.video_patch_proj)):
        w = getattr(mod, "weight", None)
        sc = getattr(mod, "scales", None)
        bi = getattr(mod, "biases", None)
        print("[dtype] %-16s weight=%-12s scales=%-12s biases=%-12s param_dtype=%s"
              % (name,
                 getattr(w, "dtype", "-"),
                 getattr(sc, "dtype", "-"),
                 getattr(bi, "dtype", "-"),
                 param_dtype(mod)), flush=True)
        if sc is not None:
            print("        scales shape=%s  biases shape=%s"
                  % (sc.shape, getattr(bi, "shape", "-")), flush=True)

    print("[dtype] heads=%d head_dim=%d hidden=%d ffn=%d"
          % (dit.config.num_attention_heads, dit.config.attention_head_dim,
             dit.config.hidden_size, dit.config.ffn_hidden_size), flush=True)


if __name__ == "__main__":
    main()
