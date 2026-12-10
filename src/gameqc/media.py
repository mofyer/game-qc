"""读视频信息（PyAV）、抽帧和抽音轨（ffmpeg）。所有外部命令都走 run。

ffmpeg 优先用系统里装的；没有就用 imageio-ffmpeg 包自带的，Windows 上不用另外安装。"""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path


class MediaError(RuntimeError):
    pass


def ffmpeg() -> str:
    """ffmpeg 可执行文件：系统里有就用系统的，没有就用 imageio-ffmpeg 自带的。"""
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, RuntimeError) as e:
        raise MediaError("找不到 ffmpeg：系统里没有，imageio-ffmpeg 也用不了（uv sync 会装上）") from e


def run(cmd: list[str]) -> str:
    name = Path(cmd[0]).name
    try:
        # Windows 上默认按系统代码页解码，ffmpeg 输出里有中文路径时会出错，统一按 UTF-8
        proc = subprocess.run(
            cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False
        )
    except FileNotFoundError as e:
        raise MediaError(f"找不到命令 {name}") from e
    if proc.returncode != 0:
        tail = "\n".join(proc.stderr.strip().splitlines()[-8:])
        raise MediaError(f"{name} 执行失败（退出码 {proc.returncode}）：\n{tail}")
    return proc.stdout


@dataclass(frozen=True)
class VideoInfo:
    width: int
    height: int
    duration_ms: int
    has_audio: bool


def probe(video: Path) -> VideoInfo:
    try:
        import av
    except ImportError as e:
        raise MediaError("读视频信息需要 av（uv sync 会装上）") from e
    try:
        with av.open(str(video)) as container:
            if not container.streams.video:
                raise MediaError(f"{video} 里没有视频流")
            v = container.streams.video[0]
            if container.duration:
                duration = container.duration / av.time_base
            elif v.duration and v.time_base:
                duration = float(v.duration * v.time_base)
            else:
                duration = 0.0
            return VideoInfo(
                width=int(v.codec_context.width),
                height=int(v.codec_context.height),
                duration_ms=round(duration * 1000),
                has_audio=bool(container.streams.audio),
            )
    except (av.FFmpegError, OSError) as e:
        raise MediaError(f"读不了视频 {video}：{e}") from e


def extract_frames(video: Path, out_dir: Path, fps: float) -> list[Path]:
    """按固定帧率抽帧，第 i 张对应时间 i / fps 秒。

    不放大：在 960×432 的微信录屏上实测，放大 2 倍、3 倍后识别出的真单词比例反而略低（92–93% 对 94%），
    带变音符的乱码字母更多。
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("f_*.png"):
        old.unlink()
    run(
        [
            ffmpeg(),
            "-v",
            "error",
            "-y",
            "-i",
            str(video),
            "-vf",
            f"fps={fps}",
            "-start_number",
            "0",
            str(out_dir / "f_%05d.png"),
        ]
    )
    frames = sorted(out_dir.glob("f_*.png"))
    if not frames:
        raise MediaError("没有抽出任何帧")
    return frames


def extract_audio(video: Path, wav: Path) -> Path:
    """抽成 16 kHz 单声道，给语音识别用。"""
    wav.parent.mkdir(parents=True, exist_ok=True)
    run([ffmpeg(), "-v", "error", "-y", "-i", str(video), "-ac", "1", "-ar", "16000", str(wav)])
    return wav
