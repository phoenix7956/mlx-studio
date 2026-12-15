"""Writing MiniMax-H3 output to files.

Deliberately dependency-free: stereo WAV goes through the standard library's ``wave`` module and
video is piped as raw RGB frames into the ``ffmpeg`` binary, so the port needs no imageio,
soundfile or torchvision. If ``ffmpeg`` is absent the frames can still be written as a PNG
sequence.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import wave
from pathlib import Path

import numpy as np


def find_ffmpeg() -> str | None:
    """Locate an ``ffmpeg`` binary.

    Some machines (the remote node box in particular) ship without Homebrew, so the
    binary is not on PATH. We look in a few predictable places before giving
    up: a local ``~/.ours/bin`` drop, the ``imageio-ffmpeg`` wheel, and the
    usual Homebrew prefixes.
    """
    found = shutil.which("ffmpeg")
    if found:
        return found
    home = os.path.expanduser("~")
    for candidate in (
        os.path.join(home, ".ours", "bin", "ffmpeg"),
        os.path.join(home, ".ours", "ffmpeg", "ffmpeg"),
        "/opt/homebrew/bin/ffmpeg",
        "/usr/local/bin/ffmpeg",
    ):
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    try:  # pip install imageio-ffmpeg -> 一个 自带 的 静态 ffmpeg
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and os.path.isfile(exe):
            return exe
    except Exception:
        pass
    return None

def save_wav(path: str | Path, audio: np.ndarray, sample_rate: int) -> Path:
    """Write ``(channels, samples)`` float audio in ``[-1, 1]`` as 16-bit PCM."""
    path = Path(path)
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim == 1:
        audio = audio[None]
    # ⚠ 2026-12-09 修: 有的 引擎 (Wan2) 给 的 是 (samples, channels) 而不是
    #   (channels, samples) —— 之前 一律 当 (channels, samples) 处理, 于是
    #   nchannels = samples 数 (几万), 写 WAV 头 时 ushort 溢出:
    #     struct.error: ushort format requires 0 <= number <= 65535
    #   判据: 声道 数 几乎 不可能 超过 8; 样本 数 一定 远大于 声道 数.
    #   所以 若 第 0 维 远大于 第 1 维, 就 当 (samples, channels) 转置回来.
    if audio.ndim == 2 and audio.shape[0] > 8 and audio.shape[1] <= 8:
        audio = audio.T
    clipped = np.clip(audio, -1.0, 1.0)
    # Interleave channels, which is what WAV expects.
    pcm = (clipped.T * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as fh:
        fh.setnchannels(audio.shape[0])
        fh.setsampwidth(2)
        fh.setframerate(int(sample_rate))
        fh.writeframes(pcm.tobytes())
    return path


def save_mp4(
    path: str | Path,
    video: np.ndarray,
    fps: int,
    audio: np.ndarray | None = None,
    sample_rate: int = 32000,
    crf: int = 18,
) -> Path:
    """Encode ``(frames, height, width, 3)`` uint8 video, muxing audio when given.

    Raises if ``ffmpeg`` is not on PATH; use :func:`save_frames` in that case.
    """
    ffmpeg = find_ffmpeg()
    if ffmpeg is None:
        raise RuntimeError("ffmpeg not found; use save_frames() instead.")

    path = Path(path)
    video = np.ascontiguousarray(video, dtype=np.uint8)
    frames, height, width, _ = video.shape

    audio_path = None
    if audio is not None:
        audio_path = path.with_suffix(".wav")
        save_wav(audio_path, audio, sample_rate)

    cmd = [
        ffmpeg, "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{width}x{height}", "-r", str(fps), "-i", "pipe:0",
    ]
    if audio_path is not None:
        cmd += ["-i", str(audio_path), "-c:a", "aac", "-b:a", "192k", "-shortest"]
    cmd += ["-c:v", "libx264", "-crf", str(crf), "-pix_fmt", "yuv420p", str(path)]

    process = subprocess.run(cmd, input=video.tobytes(), capture_output=True)
    if process.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {process.stderr.decode()[:500]}")
    return path


def save_frames(directory: str | Path, video: np.ndarray, limit: int | None = None) -> Path:
    """Write frames as ``frame_00000.png`` — the fallback when ffmpeg is unavailable."""
    from PIL import Image

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    count = len(video) if limit is None else min(limit, len(video))
    for index in range(count):
        Image.fromarray(video[index]).save(directory / f"frame_{index:05d}.png")
    return directory
