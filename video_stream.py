"""video_stream.py —— **边 出 边 写**: 长片 不 在 内存 里 攒.

为什么 (用户 问 的 原话, 2026-11-28):
    "关键 不是 一 共 多长, 是 这么 长 对 内存 的 压力 怎么 解决"

之前 的 做法 (server._video_windows) 是:
    把 每 个 窗口 的 帧 全 攒 在 一个 list 里 → np.concatenate
20 分钟 = 240 条 5 秒片 = 28800 帧 × 1344×768×3 字节 ≈ **89GB** ——
光 这个 list 就 把 机器 顶 爆 (而且 是 numpy, macOS 压 不 动, 直接 死等).

现在 的 做法:
    每个 窗口 出 完, **立刻** 把 帧 喂 给 一个 一直 开 着 的 ffmpeg
    (rawvideo 管道). 内存 里 永远 只 有 一个 窗口 (5 秒 ≈ 3.9G 帧).
    音频 逐 段 追加 进 一个 wave 文件 (顺序 写 = 拼接).
    最后 ffmpeg 第二 趟 把 音频 贴 回去 (视频 不 重 编).

结果: 出 一 条 20 分钟 的 长片, 内存 峰值 **跟 出 一 条 5 秒片 一样**.
"""
import os
import subprocess
import tempfile
import wave

import numpy as np


def find_ffmpeg():
    """找 ffmpeg —— port 的 media.find_ffmpeg 逻辑 (保持 一致)."""
    try:
        from minimax_h3_mlx.media import find_ffmpeg as _ff
        p = _ff()
        if p:
            return p
    except Exception:
        pass
    import shutil
    for c in (shutil.which("ffmpeg"),
              os.path.expanduser("~/.ours/bin/ffmpeg"),
              os.path.expanduser("~/.ours/ffmpeg/ffmpeg"),
              "/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg"):
        if c and os.path.isfile(c) and os.access(c, os.X_OK):
            return c
    try:
        import imageio_ffmpeg
        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and os.path.isfile(exe):
            return exe
    except Exception:
        pass
    return None


class VideoStreamWriter:
    """帧 **逐 批** 喂 进 ffmpeg —— 内存 里 只 留 当前 这一 批."""

    def __init__(self, path, fps, width, height, sample_rate=32000, crf=18):
        self.path = str(path)
        self.fps = int(fps)
        self.width = int(width)
        self.height = int(height)
        self.sample_rate = int(sample_rate)
        self.crf = int(crf)
        self.frames = 0
        self._proc = None
        self._tmp_video = None
        self._wav = None
        self._audio_ch = None
        self._closed = False
        self._fallback_dir = None

    # ------------------------------------------------------------------
    def _open(self):
        if self._proc is not None or self._fallback_dir is not None:
            return
        ff = find_ffmpeg()
        if ff is None:
            # 没 ffmpeg → 退 回 抽 帧 (PNG 序列). 内存 一样 有界, 只是 占 磁盘.
            self._fallback_dir = self.path + ".frames"
            os.makedirs(self._fallback_dir, exist_ok=True)
            return
        base = os.path.splitext(self.path)[0]
        fd, self._tmp_video = tempfile.mkstemp(suffix=".mp4", dir=os.path.dirname(base) or ".")
        os.close(fd)
        cmd = [ff, "-y", "-loglevel", "error",
               "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", "%dx%d" % (self.width, self.height),
               "-r", str(self.fps), "-i", "pipe:0",
               "-c:v", "libx264", "-crf", str(self.crf),
               "-pix_fmt", "yuv420p", self._tmp_video]
        self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE,
                                      stdout=subprocess.DEVNULL,
                                      stderr=subprocess.PIPE)
        # 音频 先 写 一个 wav (顺序 追加 = 拼接), 最后 ffmpeg 第二 趟 贴 回去.
        self._wav = wave.open(self.path + ".wav", "wb")
        self._wav.setnchannels(2)
        self._wav.setsampwidth(2)
        self._wav.setframerate(self.sample_rate)

    # ------------------------------------------------------------------
    def write(self, frames):
        """写 一 批 帧 (n, h, w, 3) uint8 —— 写 完 就 释放, 内存 不 累积."""
        if self._closed:
            raise RuntimeError("VideoStreamWriter 已 关闭")
        if frames is None or len(frames) == 0:
            return
        self._open()
        arr = np.ascontiguousarray(frames, dtype=np.uint8)
        if arr.ndim != 4 or arr.shape[3] != 3:
            raise ValueError("帧 形状 要是 (n, h, w, 3), 现在 是 %s" % (arr.shape,))
        if arr.shape[1] != self.height or arr.shape[2] != self.width:
            self.height, self.width = int(arr.shape[1]), int(arr.shape[2])
        if self._fallback_dir is not None:
            from PIL import Image
            for i in range(arr.shape[0]):
                Image.fromarray(arr[i]).save(
                    os.path.join(self._fallback_dir, "frame_%06d.png" % (self.frames + i)))
            self.frames += arr.shape[0]
            return
        try:
            self._proc.stdin.write(arr.tobytes())
        except (BrokenPipeError, OSError):
            err = b""
            try:
                err = self._proc.stderr.read() or b""
            except Exception:
                pass
            raise RuntimeError("ffmpeg 挂 了: %s" % err.decode(errors="ignore")[:400])
        self.frames += arr.shape[0]

    def write_audio(self, audio):
        """追加 一 段 音频 (channels, samples) float —— 顺序 写 = 拼接."""
        if self._closed:
            raise RuntimeError("VideoStreamWriter 已 关闭")
        self._open()
        if audio is None:
            return
        a = np.asarray(audio, dtype=np.float32)
        if a.ndim == 1:
            a = a[None]
        if a.shape[0] > a.shape[1]:
            a = a.T           # (samples, channels) -> (channels, samples)
        ch = a.shape[0]
        if self._audio_ch is None:
            self._audio_ch = ch
            try:
                self._wav.setnchannels(ch)
            except Exception:
                pass
        pcm = (np.clip(a, -1.0, 1.0).T * 32767.0).astype("<i2")
        try:
            self._wav.writeframes(pcm.tobytes())
        except Exception:
            pass

    # ------------------------------------------------------------------
    def close(self, audio=None):
        """收尾 —— 视频 封 盘 + 音频 贴 回去. 返回 最终 路径."""
        if self._closed:
            return self.path
        self._closed = True
        if self._fallback_dir is not None:
            if audio is not None:
                try:
                    from minimax_h3_mlx.media import save_wav
                    save_wav(self.path + ".wav", audio, self.sample_rate)
                except Exception:
                    pass
            return self._fallback_dir
        if self._proc is None:
            self._open()
        if self._wav is not None:
            try:
                if audio is not None:
                    self.write_audio(audio)
            except Exception:
                pass
            try:
                self._wav.close()
            except Exception:
                pass
            self._wav = None
        try:
            self._proc.stdin.close()
        except Exception:
            pass
        rc = self._proc.wait()
        if rc != 0:
            err = b""
            try:
                err = self._proc.stderr.read() or b""
            except Exception:
                pass
            raise RuntimeError("ffmpeg 退出 %d: %s" % (rc, err.decode(errors="ignore")[:400]))
        # 第二 趟: 把 音频 贴 回去 (视频 不 重 编).
        #
        # ⚠ **不** 用 -shortest: 那 会 把 输出 截 到 **最短 的 那 条 流** ——
        #   音频 短 一 点, 视频 就 被 砍 掉 (实测: 15 毫秒 的 音频 → 出来 0 帧 的 mp4).
        #   视频 是 主 流, 音频 短 就 让 它 短 着.
        ff = find_ffmpeg()
        wav = self.path + ".wav"
        if ff and os.path.isfile(wav) and os.path.getsize(wav) > 44:
            cmd = [ff, "-y", "-loglevel", "error",
                   "-i", self._tmp_video, "-i", wav,
                   "-map", "0:v:0", "-map", "1:a:0",
                   "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
                   self.path]
            p2 = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            if p2.returncode != 0:
                # 贴 音频 失败 —— 至少 把 视频 留下
                try:
                    os.replace(self._tmp_video, self.path)
                except Exception:
                    pass
            try:
                os.remove(wav)
            except Exception:
                pass
        else:
            try:
                os.replace(self._tmp_video, self.path)
            except Exception:
                pass
        try:
            if self._tmp_video and os.path.exists(self._tmp_video):
                os.remove(self._tmp_video)
        except Exception:
            pass
        return self.path

    def abort(self):
        """中途 出错 —— 清 掉 半成品."""
        self._closed = True
        try:
            if self._proc is not None:
                try:
                    self._proc.kill()
                except Exception:
                    pass
        except Exception:
            pass
        for p in (self._tmp_video, self.path + ".wav"):
            try:
                if p and os.path.exists(p):
                    os.remove(p)
            except Exception:
                pass
