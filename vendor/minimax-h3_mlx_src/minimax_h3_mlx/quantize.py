"""Quantization for the MiniMax-H3 DiT.

Read the performance note in the README before reaching for this. H3's bottleneck is **attention
FLOPs**, which quantization does not reduce — the linear layers are ~42% of the work for a 5 s clip
and ~20% for 15 s, so a 4-bit DiT is worth roughly 1.2-1.4x end to end. Quantizing H3 is about
fitting it on a smaller Mac, not about making generation quick.

What is and is not quantized, and why:

* **Quantized** — the block stack's `attn.qkv_proj`, `attn.out_proj`, `mlp.fc1`, `mlp.fc2`, and the
  same four in the token refiner. That is essentially all of the 20B core.
* **Never quantized** — the two input patch projections, `condition_proj`, the timestep MLP and the
  two output heads. These are float32 in the release for a reason (`_keep_in_fp32_modules` in the
  reference) and together are well under 1% of the model, so quantizing them buys nothing and costs
  precision exactly where the signal enters and leaves the stack.
* **`adaln_proj` is off by default but 8-bit is measured-safe** (`--quantize-adaln`). Its 13B is the
  largest block of parameters and, left at bfloat16, it dominates the download of every build — a
  3-bit core is 9 GB resident inside a 35 GB repository.

  The first-principles argument against quantizing it is that every block reads the same `temb`, so
  an error there biases all 50 blocks identically. That argument is wrong, and `eval_adaln_quant.py`
  is what showed it: the table is computed **once**, so quantization perturbs it like slightly
  different modulation weights rather than introducing drift that compounds along the trajectory.

  Measured shift in the modulation table, against the velocity error the *core* already carries at
  the same width:

  | adaln bits | table rel-L2 | worst tensor | core velocity rel-L2 |
  |---:|---:|---|---:|
  | 8 | **0.0025** | shift_mlp 0.0035 | 0.0329 |
  | 6 | 0.0031 | shift_mlp 0.0074 | 0.0611 |
  | 4 | 0.0077 | shift_mlp 0.0282 | 0.1649 |

  At 8 bits the table moves an order of magnitude less than the core's own error, for 12.2 GB off
  every download. The published builds use it; 4-bit AdaLN is measurably worse and is not
  recommended even when the core is 4-bit.

Norms and biases stay in their original precision throughout, as MLX's quantizer requires.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten


# =============================================================================
# 文字塔 (Qwen3-VL) 的 量化 —— 跟 DiT 的 量化 是 两 件 事, 但 用 同一 套 机制.
#
# 为什么 要 单独 做: H3 的 文字塔 是 Qwen3-VL 32B 的 前 50 层, bf16 下 **48.7G**,
# 而 DiT 4bit 才 24G, 视频 VAE 9.7G —— 三个 加 起来 82G. 出片 机 只有 96G,
# 模型 自己 就 塞 满 了, 激活 只 剩 十几 G, 再 来 一 条 长一点 的 片 子 就 把
# macOS 推进 压缩器 (实测 加载 完 压缩器 就 63G), 后面 每 步 都 慢 到 120 秒.
#
# 量化 之后 文字塔 ~24G (8bit) / ~14G (4bit) —— 激活 有 几十 G 余量, 长批次 才 稳.
#
# 注意: embed_tokens (1.6G) 是 查表 不是 矩阵乘, 量化 没意义, 保持 bf16.
# =============================================================================

#: 文字塔 语言 部分 的 线性层 (占 参数 质量 的 几乎 全部).
TE_LANGUAGE_LINEARS = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)

#: 视觉塔 的 线性层 (小, 但 首尾帧 路径 必需 —— 一样 量化).
TE_VISION_LINEARS = (
    "attn.qkv",
    "attn.proj",
    "mlp.linear_fc1",
    "mlp.linear_fc2",
)


def te_predicate(bits: int = 8, group_size: int = 64, counts: dict | None = None, verbose: bool = False):
    """`nn.quantize` 的 判定 —— 文字塔 里 哪些 线性层 要 量化.

    量化 / 加载 两 边 必须 用 同一个 判定, 否则 权重 对不上 名字.
    """

    def predicate(path: str, module: nn.Module) -> bool | dict:
        if not isinstance(module, nn.Linear):
            return False
        if not any(path.endswith(s) for s in TE_LANGUAGE_LINEARS + TE_VISION_LINEARS):
            return False
        if module.weight.shape[-1] % group_size:
            if verbose:
                print(f"  skip {path}: in_features {module.weight.shape[-1]} "
                      f"not divisible by group_size {group_size}")
            return False
        if counts is not None:
            counts[bits] = counts.get(bits, 0) + 1
        return {"group_size": group_size, "bits": bits}

    return predicate


def apply_te_quantization_structure(language, vision, bits: int = 8, group_size: int = 64,
                                    vision_bits: int | None = None) -> None:
    """把 文字塔 的 模块树 换成 量化 结构 (权重 还是 空 的, 靠 后续 加载 填).

    语言塔 和 视觉塔 分开 量化 —— 两者 的 参数 路径 不一样, 一起 量化 会 混.

    `vision_bits=None` → **视觉塔 不 量化** (保持 bf16).
    这 是 实测 出来 的: 视觉塔 只有 1.2G, 量化 省 不 了 什么, 但 它 的 误差 会 通过
    deepstack 注入 放大 到 条件 向量 的 80%+ —— 视觉塔 保持 bf16, 语言塔 量化,
    条件 向量 的 误差 只有 1.8%.
    """
    nn.quantize(language, group_size=group_size, bits=bits,
                class_predicate=te_predicate(bits, group_size))
    if vision is not None and vision_bits:
        nn.quantize(vision, group_size=group_size, bits=vision_bits,
                    class_predicate=te_predicate(vision_bits, group_size))

# Suffixes of the linear layers that carry the DiT's weight mass.
CORE_LINEARS = (
    ".attn.qkv_proj",
    ".attn.out_proj",
    ".mlp.fc1",
    ".mlp.fc2",
)

# Modules kept at full precision: float32 in the release, and <1% of the parameters.
NEVER_QUANTIZE = (
    "video_patch_proj",
    "audio_patch_proj",
    "condition_proj",
    "time_embedder",
    "final_layer.video_out",
    "final_layer.audio_out",
    "final_layer.adaln_proj",
)


@dataclass
class QuantConfig:
    """How to quantize a DiT."""

    bits: int = 4
    group_size: int = 64
    #: Quantize the per-block AdaLN projections too. Off by default — see the module docstring.
    quantize_adaln: bool = False
    #: Bits for `adaln_proj` when `quantize_adaln` is set; kept higher than the core deliberately.
    adaln_bits: int = 8
    #: Layers whose quantization is overridden, by exact module path.
    overrides: dict[str, int] = field(default_factory=dict)

    def bits_for(self, path: str) -> int | None:
        """Bit width for a module path, or ``None`` to leave it unquantized."""
        if path in self.overrides:
            return self.overrides[path]
        if any(path.endswith(suffix) or f"{suffix}." in path for suffix in NEVER_QUANTIZE):
            return None
        if any(name in path for name in NEVER_QUANTIZE):
            return None
        if ".adaln_proj." in path or path.endswith(".adaln_proj.linear"):
            return self.adaln_bits if self.quantize_adaln else None
        if any(path.endswith(suffix) for suffix in CORE_LINEARS):
            return self.bits
        return None


def _class_predicate(config: QuantConfig, counts: dict[int, int] | None = None, verbose: bool = False):
    """Build the `nn.quantize` predicate for a recipe, shared by conversion and loading."""

    def predicate(path: str, module: nn.Module) -> bool | dict:
        if not isinstance(module, nn.Linear):
            return False
        bits = config.bits_for(path)
        if bits is None:
            return False
        # A layer whose input dimension is not a multiple of the group size cannot be grouped.
        if module.weight.shape[-1] % config.group_size:
            if verbose:
                print(f"  skip {path}: in_features {module.weight.shape[-1]} "
                      f"not divisible by group_size {config.group_size}")
            return False
        if counts is not None:
            counts[bits] = counts.get(bits, 0) + 1
        return {"group_size": config.group_size, "bits": bits}

    return predicate


def apply_quantization_structure(model, config: QuantConfig) -> None:
    """Convert the module tree to quantized layers *without* meaningful weights.

    Loading a quantized checkpoint needs the tree to already hold `QuantizedLinear` layers, since
    those carry packed weights plus scales and biases under different names than `nn.Linear`. This
    replays the recorded recipe so the keys line up; the values are then overwritten by the load.
    """
    nn.quantize(
        model,
        group_size=config.group_size,
        bits=config.bits,
        class_predicate=_class_predicate(config),
    )


def quantize_dit(model, config: QuantConfig | None = None, verbose: bool = False) -> dict[str, object]:
    """Quantize a :class:`~minimax_h3_mlx.dit.MiniMaxH3DiT` in place.

    Returns a summary with the before/after footprint and the per-width layer counts.
    """
    config = config or QuantConfig()
    before = _footprint(model)
    counts: dict[int, int] = {}

    nn.quantize(
        model,
        group_size=config.group_size,
        bits=config.bits,
        class_predicate=_class_predicate(config, counts, verbose),
    )
    mx.eval(model.parameters())
    after = _footprint(model)

    summary = {
        "bits": config.bits,
        "group_size": config.group_size,
        "quantized_layers": dict(sorted(counts.items())),
        "gb_before": before,
        "gb_after": after,
        "ratio": before / after if after else 0.0,
    }
    if verbose:
        layers = ", ".join(f"{n} at {b}-bit" for b, n in sorted(counts.items()))
        print(f"  quantized {layers}")
        print(f"  {before:.1f} GB -> {after:.1f} GB ({before / after:.2f}x)")
    return summary


def _footprint(model) -> float:
    return sum(v.nbytes for _, v in tree_flatten(model.parameters())) / 1e9


def resident_footprint(model) -> dict[str, float]:
    """Footprint split into what stays resident and what is dropped after the cache is built."""
    total = adaln = 0
    for key, value in tree_flatten(model.parameters()):
        total += value.nbytes
        if key.startswith("blocks.") and ".adaln_proj." in key:
            adaln += value.nbytes
    return {
        "total_gb": total / 1e9,
        "adaln_gb": adaln / 1e9,
        "resident_gb": (total - adaln) / 1e9,
    }
