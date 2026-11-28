"""MiniMax-H3's Qwen3-VL-32B conditioner, in MLX.

H3 does not use Qwen3-VL as a language model. It reads the **unnormalized** hidden state after the
50th of its 64 decoder layers (``hidden_states[50]``, where ``hidden_states[0]`` is the embedding
output) and feeds that straight into the DiT's ``condition_proj``. The language-model head, the
final norm and the last 14 decoder layers are never evaluated.

That is worth exploiting: the port loads **only the 50 layers it reads**, skipping ``lm_head``
(151936 x 5120) and layers 50-63 entirely. For a text-only request the vision tower is skipped too.

The transformer stack itself is mlx-vlm's ``qwen3_vl`` implementation — it already has the
interleaved M-RoPE, the ``mrope_section`` split and the deepstack visual merge — so this module only
supplies H3's request presentation, the truncated forward, and a loader that reads a subset.

**Request presentation** (from the reference; no chat template and no special tokens anywhere):
each keyframe contributes a ``"<Picture i>: "`` label followed by a vision block
(``<|vision_start|>``, one ``<|image_pad|>`` per merged patch, ``<|vision_end|>``), then the prompt
verbatim. The rows of a vision block are tagged **video**, not text — that tag is what the DiT's
AdaLN modulation keys off.
"""

from __future__ import annotations

import glob
import json
from pathlib import Path

import mlx.core as mx

from . import mlx_io
import numpy as np

from .config import TAG_TEXT, TAG_VIDEO
from .packing import TEXT_ENCODER_LAYER


class MiniMaxH3TextEncoder:
    """Qwen3-VL-32B truncated to the layers MiniMax-H3 actually conditions on."""

    def __init__(
        self,
        model_dir: str | Path,
        num_layers: int = TEXT_ENCODER_LAYER,
        dtype: mx.Dtype = mx.bfloat16,
        load_vision: bool = True,
        verbose: bool = False,
        source_dir: str | Path | None = None,
    ):
        from mlx_vlm.models.qwen3_vl.config import ModelConfig, TextConfig, VisionConfig
        from mlx_vlm.models.qwen3_vl.language import Qwen3VLModel
        from mlx_vlm.models.qwen3_vl.vision import VisionModel

        model_dir = Path(model_dir)
        # source_dir: config / tokenizer / processor 住在 哪 (量化 版 权重 目录 里 没有 这些).
        source_dir = Path(source_dir) if source_dir else model_dir
        with open(source_dir / "config.json") as fh:
            raw = json.load(fh)

        full_layers = raw["text_config"]["num_hidden_layers"]
        if full_layers <= num_layers:
            raise ValueError(
                f"MiniMax-H3 conditions on hidden_states[{num_layers}] of its Qwen3-VL conditioner, "
                f"which needs more than {num_layers} decoder layers, but the checkpoint has "
                f"{full_layers}. The last hidden state of a stack truncated to exactly {num_layers} "
                "layers is post-norm and is not the conditioning MiniMax-H3 expects."
            )

        self.num_layers = num_layers
        self.full_layers = full_layers
        self.dtype = dtype
        self.quantized = False
        self.quant_bits = 0

        text_raw = dict(raw["text_config"])
        text_raw["num_hidden_layers"] = num_layers  # build only what we evaluate
        self.text_config = TextConfig.from_dict(text_raw)
        self.vision_config = VisionConfig.from_dict(raw["vision_config"])
        self.model_config = ModelConfig.from_dict(
            {
                **raw,
                "text_config": text_raw,
                "vision_config": raw["vision_config"],
                "model_type": raw.get("model_type", "qwen3_vl"),
            }
        )
        self.model_config.text_config = self.text_config
        self.model_config.vision_config = self.vision_config

        self.language = Qwen3VLModel(self.text_config)
        self.vision = VisionModel(self.vision_config) if load_vision else None
        self._load_weights(model_dir, dtype, verbose)
        self._fix_vision_conv_layout()

        self.image_token_id = raw["image_token_id"]
        self.vision_start_token_id = raw["vision_start_token_id"]
        self.vision_end_token_id = raw["vision_end_token_id"]
        self.merge_size = self.vision_config.spatial_merge_size

        self._tokenizer = None
        self._processor = None
        self._model_dir = source_dir
        self._weight_dir = model_dir

    # -- loading ---------------------------------------------------------------------------

    def _wanted(self, key: str) -> str | None:
        """Map a checkpoint key onto this module's parameter path, or ``None`` to skip it."""
        if key.startswith("lm_head"):
            return None  # never evaluated
        if key.startswith("model.language_model."):
            rest = key[len("model.language_model.") :]
            if rest.startswith("layers."):
                index = int(rest.split(".")[1])
                if index >= self.num_layers:
                    return None  # beyond the conditioning layer
            # `norm` is loaded (it is 5120 floats) to keep the module tree complete, but it is never
            # applied: H3 reads the hidden state *before* the final norm.
            return ("language", rest)
        if key.startswith("model.visual."):
            if self.vision is None:
                return None
            return ("vision", key[len("model.visual.") :])
        return None

    def _load_weights(self, model_dir: Path, dtype: mx.Dtype, verbose: bool) -> None:
        from mlx.utils import tree_flatten, tree_unflatten

        # 量化 版 文字塔: 目录 里 有 quant_config.json —— 先 把 模块树 换成 量化 结构,
        # 再 直接 读 打包 好 的 权重 (packed uint32 + scales + biases, 不 能 再 astype).
        quant_recipe = model_dir / "quant_config.json"
        if quant_recipe.exists():
            self._load_quantized_weights(model_dir, quant_recipe, verbose)
            return

        shards = sorted(glob.glob(str(model_dir / "*.safetensors")))
        if not shards:
            raise FileNotFoundError(f"No safetensors in {model_dir}.")

        buckets: dict[str, dict[str, mx.array]] = {"language": {}, "vision": {}}
        expected = {
            "language": {k for k, _ in tree_flatten(self.language.parameters())},
            "vision": set() if self.vision is None else {k for k, _ in tree_flatten(self.vision.parameters())},
        }
        skipped = 0
        for shard in shards:
            for key, tensor in mlx_io.load_safetensors(shard).items():
                target = self._wanted(key)
                if target is None:
                    skipped += 1
                    continue
                bucket, path = target
                if path not in expected[bucket]:
                    skipped += 1
                    continue
                buckets[bucket][path] = tensor.astype(dtype)
            if verbose:
                print(f"  {Path(shard).name}: kept {len(buckets['language']) + len(buckets['vision'])}")

        for bucket, module in (("language", self.language), ("vision", self.vision)):
            if module is None:
                continue
            missing = sorted(expected[bucket] - buckets[bucket].keys())
            if missing:
                raise KeyError(
                    f"{bucket} encoder missing {len(missing)} tensors, e.g. {missing[:4]}."
                )
            module.update(tree_unflatten(list(buckets[bucket].items())))
        mx.eval(self.language.parameters())
        if self.vision is not None:
            mx.eval(self.vision.parameters())
        self.skipped_tensors = skipped

    def _load_quantized_weights(self, model_dir: Path, recipe_path: Path, verbose: bool) -> None:
        """加载 量化 版 的 文字塔 权重.

        量化 目录 里 的 权重 是 **打包** 的 (uint32 位串 + scales + biases) —— astype 会 把 它们
        毁 掉, 所以 走 另一 条 路: 按 记录 的 配方 先 把 模块树 变成 QuantizedLinear,
        再 按 原来 的 键 名 ("model.language_model.*" / "model.visual.*") 装 回去.
        """
        from mlx.utils import tree_flatten, tree_unflatten
        from .quantize import apply_te_quantization_structure

        with open(recipe_path) as fh:
            recipe = json.load(fh)
        bits = int(recipe.get("bits", 8))
        group_size = int(recipe.get("group_size", 64))
        # 视觉塔 默认 **不 量化** —— 它 的 误差 会 通过 deepstack 放大 (实测 80%+),
        # 而 它 只有 1.2G, 量化 省 不 了 什么.
        vision_bits = recipe.get("quantize_vision_bits") or None
        apply_te_quantization_structure(self.language, self.vision, bits=bits,
                                        group_size=group_size, vision_bits=vision_bits)

        shards = sorted(glob.glob(str(model_dir / "*.safetensors")))
        if not shards:
            raise FileNotFoundError(f"No safetensors in {model_dir}.")
        buckets: dict[str, dict[str, mx.array]] = {"language": {}, "vision": {}}
        expected = {
            "language": {k for k, _ in tree_flatten(self.language.parameters())},
            "vision": set() if self.vision is None else {k for k, _ in tree_flatten(self.vision.parameters())},
        }
        skipped = 0
        for shard in shards:
            for key, tensor in mlx_io.load_safetensors(shard).items():
                target = self._wanted(key)
                if target is None:
                    skipped += 1
                    continue
                bucket, path = target
                if path not in expected[bucket]:
                    skipped += 1
                    continue
                buckets[bucket][path] = tensor
            if verbose:
                print(f"  {Path(shard).name}: {sum(len(b) for b in buckets.values())} tensors")
        for bucket, module in (("language", self.language), ("vision", self.vision)):
            if module is None:
                continue
            missing = sorted(expected[bucket] - buckets[bucket].keys())
            if missing:
                raise KeyError(
                    f"{bucket} encoder missing {len(missing)} tensors, e.g. {missing[:4]}."
                )
            module.update(tree_unflatten(list(buckets[bucket].items())))
        mx.eval(self.language.parameters())
        if self.vision is not None:
            mx.eval(self.vision.parameters())
        self.skipped_tensors = skipped
        self.quantized = True
        self.quant_bits = bits

    def _fix_vision_conv_layout(self) -> None:
        """把 视觉塔 Conv3d 权重 从 torch 布局 转 成 MLX 布局.

        checkpoint: (O, C_in, kD, kH, kW)  →  MLX: (O, kD, kH, kW, C_in)

        port 原样 搬 权重 没 转 —— 于是 一 碰到 首尾帧 就 报
        "input and weight array to match". 以前 是 在 上层 引擎 补 一 刀,
        现在 放 到 端口 里, 谁 用 都 修 好.
        """
        if self.vision is None:
            return
        try:
            pe = getattr(self.vision, "patch_embed", None)
            proj = getattr(pe, "proj", None) if pe else None
            if proj is None:
                return
            w = proj.weight
            if w is not None and w.ndim == 5 and w.shape[1] == 3:
                new = mx.transpose(w, (0, 2, 3, 4, 1))
                proj.weight = new
                mx.eval(new)
                print(f"[text_encoder] 视觉塔 Conv3d 权重 已转成 MLX 布局 "
                      f"{w.shape} -> {new.shape}", flush=True)
        except Exception as e:
            print(f"[text_encoder] 视觉塔 权重 布局 修正 失败: {e}", flush=True)

    # -- tokenizer / processor -------------------------------------------------------------

    @property
    def tokenizer(self):
        if self._tokenizer is None:
            from transformers import AutoTokenizer

            root = self._model_dir.parent
            path = root / "tokenizer" if (root / "tokenizer").exists() else self._model_dir
            self._tokenizer = AutoTokenizer.from_pretrained(str(path))
        return self._tokenizer

    @property
    def processor(self):
        if self._processor is None:
            from transformers import AutoProcessor

            self._processor = AutoProcessor.from_pretrained(str(self._model_dir.parent / "processor"))
        return self._processor

    # -- request presentation --------------------------------------------------------------

    def build_request(self, prompt: str, images: list | None = None):
        """Build H3's token sequence and its per-row modality tags.

        Returns ``(input_ids, token_tags, vision_inputs)``; ``vision_inputs`` is ``None`` for a
        text-only request, otherwise the processor's ``pixel_values`` / ``image_grid_thw``.
        """
        if not isinstance(prompt, str):
            raise ValueError(f"`prompt` must be a single string, got {type(prompt).__name__}.")

        token_ids: list[int] = []
        token_tags: list[int] = []
        vision_inputs = None

        if images:
            vision = self.processor.image_processor(images=images, return_tensors="np")
            pixel_values = np.asarray(vision["pixel_values"])
            grid_thw = np.asarray(vision["image_grid_thw"])
            merge = self.processor.image_processor.merge_size**2
            start = self.tokenizer.convert_tokens_to_ids("<|vision_start|>")
            pad = self.tokenizer.convert_tokens_to_ids("<|image_pad|>")
            end = self.tokenizer.convert_tokens_to_ids("<|vision_end|>")

            for index in range(len(images)):
                num_image_tokens = int(grid_thw[index].prod()) // merge
                label_ids = self.tokenizer(f"<Picture {index + 1}>: ", add_special_tokens=False)["input_ids"]
                vision_ids = [start] + [pad] * num_image_tokens + [end]
                token_ids += label_ids + vision_ids
                # The whole vision block is tagged *video*; only the label stays text.
                token_tags += [TAG_TEXT] * len(label_ids) + [TAG_VIDEO] * len(vision_ids)
            vision_inputs = (pixel_values, grid_thw)

        prompt_ids = self.tokenizer(prompt, add_special_tokens=False)["input_ids"]
        token_ids += prompt_ids
        token_tags += [TAG_TEXT] * len(prompt_ids)

        return (
            mx.array(np.array([token_ids], dtype=np.int32)),
            np.array(token_tags, dtype=np.int64),
            vision_inputs,
        )

    # -- forward ---------------------------------------------------------------------------

    def _hidden_states(
        self,
        input_ids: mx.array,
        position_ids: mx.array,
        inputs_embeds: mx.array | None = None,
        visual_pos_masks: mx.array | None = None,
        deepstack_visual_embeds: list | None = None,
    ) -> mx.array:
        """Run the truncated stack and return the hidden state **before** the final norm."""
        from mlx_vlm.models.base import create_attention_mask

        model = self.language
        h = model.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        mask = create_attention_mask(h, None)

        position_embeddings = None
        if position_ids is not None and not model.layers[0].self_attn.rotary_emb.fused_apply:
            position_embeddings = model.layers[0].self_attn.rotary_emb(h, position_ids)

        for layer_idx, layer in enumerate(model.layers):
            h = layer(h, mask, None, position_ids, position_embeddings)
            if deepstack_visual_embeds is not None and layer_idx < len(deepstack_visual_embeds):
                h = model._deepstack_process(h, visual_pos_masks, deepstack_visual_embeds[layer_idx])
        # No `model.norm(h)`: H3 conditions on the unnormalized state.
        return h

    def encode(self, prompt: str, images: list | None = None) -> tuple[mx.array, np.ndarray]:
        """Encode a request into ``((1, num_text_tokens, 5120), (num_text_tokens,))``."""
        from mlx_vlm.models.qwen3_vl.language import LanguageModel

        input_ids, token_tags, vision_inputs = self.build_request(prompt, images)

        inputs_embeds = None
        visual_pos_masks = None
        deepstack_embeds = None
        grid_thw = None

        if vision_inputs is not None:
            if self.vision is None:
                raise ValueError("This encoder was built with `load_vision=False`; it cannot take images.")
            pixel_values, grid_np = vision_inputs
            grid_thw = mx.array(grid_np.astype(np.int32))
            hidden, deepstack_embeds = self.vision(
                mx.array(pixel_values).astype(self.dtype), grid_thw, output_hidden_states=True
            )
            inputs_embeds = self.language.embed_tokens(input_ids)
            image_mask = input_ids == self.image_token_id
            # 视觉特征 按 位置 回填 —— 不能 用 mx.where:
            # image_mask 是 (1, seq_len) → (1, seq_len, 1), 而 hidden 是 (n_img_token, hidden)
            # → (1, n_img_token, hidden). 文本 token 数 跟 图 token 数 不 等, 广播 不 了
            # ("Shapes (1,1028,1) and (1,1008,5120) cannot be broadcast").
            # mlx_vlm 自己 是 按 位置 填 (masked_scatter), 这里 照 抄.
            seq, hid = inputs_embeds.shape[1], inputs_embeds.shape[2]
            emb2d = inputs_embeds.reshape(seq, hid)
            rows = mx.array(np.where(np.asarray(image_mask).reshape(-1))[0], mx.uint32)
            emb2d[rows] = hidden.astype(inputs_embeds.dtype)
            inputs_embeds = emb2d.reshape(inputs_embeds.shape)
            visual_pos_masks = image_mask

        # Qwen3-VL's 3D M-RoPE index, derived from the vision-start/pad token ids.
        position_ids, _ = LanguageModel.get_rope_index(
            self, input_ids, image_grid_thw=grid_thw, video_grid_thw=None, attention_mask=None
        )

        hidden_states = self._hidden_states(
            input_ids,
            position_ids,
            inputs_embeds=inputs_embeds,
            visual_pos_masks=visual_pos_masks,
            deepstack_visual_embeds=deepstack_embeds,
        )
        mx.eval(hidden_states)
        return hidden_states, token_tags

    # `LanguageModel.get_rope_index` reads `self.config`; expose the same attribute.
    @property
    def config(self):
        return self.model_config
