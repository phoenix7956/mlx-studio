"""MLX Studio 的 模型 根目录 —— 单一 真相源.

所有 模型 / 量化 / 缓存 路径 都 从 这里 解析, 不再 到处 硬编码:

    $MLX_HOME/models    通用 模型 权重 (对话 / TTS / 音乐 / 图像)
    $MLX_HOME/quant     量化 产物 (视频 / 图像 DiT)
    $MLX_HOME/cache     下载 缓存 (modelscope / huggingface)
    $MLX_HOME/src       上游 全精度 源 (只 用 来 重新 量化, 可选)

MLX_HOME 默认 ~/.ours (向后 兼容 老 布局), 生产 上 设成 ~/mlx-models.
老 路径 (~/.ours/models、~/.ours/quant) 在 两台 机器 上 都 保留 成 软链 指向 新 根目录,
所以 别的 脚本 / 老 代码 照样 能 找 到 权重 —— 但 MLX 自己 只 从 MLX_HOME 找.
"""
import os

MLX_HOME = os.path.expanduser(os.environ.get("MLX_HOME") or "~/.ours")
MODELS_DIR = os.path.join(MLX_HOME, "models")
QUANT_ROOT = os.path.join(MLX_HOME, "quant")
CACHE_DIR = os.path.join(MLX_HOME, "cache")
SRC_DIR = os.path.join(MLX_HOME, "src")

# 自动 扫描 的 目录 —— 权重 丢 进来 就 被 认出来, 不 用 手写 catalog.
#   models/   通用 权重 (org/repo 布局: <org>/<repo>/config.json)
#   quant/    量化 产物 (平铺 布局: <name>/config.json)
SCAN_DIRS = [MODELS_DIR, QUANT_ROOT]

# 魔搭 / HF 下载 缓存 —— 落在 自己 的 目录 里, 不 再 污染 ~/.cache
MODELSCOPE_CACHE = os.path.join(CACHE_DIR, "modelscope")
HF_HOME = os.path.join(CACHE_DIR, "huggingface")


def model_dir(*parts):
    """$MLX_HOME/models/<...>"""
    return os.path.join(MODELS_DIR, *parts)


def quant_dir(*parts):
    """$MLX_HOME/quant/<...>"""
    return os.path.join(QUANT_ROOT, *parts)


def cache_dir(*parts):
    """$MLX_HOME/cache/<...>"""
    return os.path.join(CACHE_DIR, *parts)

