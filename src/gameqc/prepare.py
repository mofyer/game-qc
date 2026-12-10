"""gameqc setup：检查并准备运行环境，逐项打印结果。

Python 依赖由 uv 在第一次运行时自动安装；这里再确认 ffmpeg、读视频、文字识别、词典能用，
并提前下载语音识别模型（第一次约 460 MB），免得正式检查时卡在下载上。
"""

from __future__ import annotations

import platform
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from gameqc import media
from gameqc.ocr import SANDBOX_HINT, vision_recognizer
from gameqc.rapid import rapid_recognizer
from gameqc.wordlist import load_dictionary

SAMPLE_TEXT = "Hello QC check"
MIRROR_HINT = "国内网络下载慢或失败时，先设置环境变量 HF_ENDPOINT=https://hf-mirror.com 再运行"


@dataclass(frozen=True)
class Check:
    name: str
    ok: bool
    detail: str
    required: bool = True


def _sample_image(folder: Path) -> Path:
    from PIL import Image, ImageDraw, ImageFont

    img = Image.new("RGB", (720, 140), "white")
    ImageDraw.Draw(img).text((30, 40), SAMPLE_TEXT, fill="black", font=ImageFont.load_default(size=48))
    path = folder / "sample.png"
    img.save(path)
    return path


def _reads_sample(recognize: Callable[[Path], list], image: Path) -> bool:
    text = " ".join(line.text for line in recognize(image)).lower()
    return "hello" in text and "check" in text


def check_ffmpeg() -> Check:
    try:
        exe = media.ffmpeg()
        version = media.run([exe, "-version"]).splitlines()[0]
    except media.MediaError as e:
        return Check("ffmpeg", False, str(e))
    source = "自带的" if "imageio_ffmpeg" in exe else "系统里装的"
    return Check("ffmpeg", True, f"用{source}：{version}")


def check_video() -> Check:
    try:
        import av
    except ImportError as e:
        return Check("读视频", False, f"缺少 av：{e}（重新运行一次，uv 会装上）")
    return Check("读视频", True, f"PyAV {av.__version__}")


def check_ocr(image: Path) -> list[Check]:
    """macOS 上查系统识别和 RapidOCR 两个；其他系统只查 RapidOCR。至少一个能用就行。"""
    checks = []
    if sys.platform == "darwin":
        try:
            ok = _reads_sample(vision_recognizer(), image)
            detail = "可用" if ok else "能运行，但没认出测试图片里的字"
        except RuntimeError as e:
            ok, detail = False, f"用不了：{e}"
            if SANDBOX_HINT not in detail:
                detail += SANDBOX_HINT
        checks.append(Check("文字识别：macOS 系统识别", ok, detail, required=False))
    try:
        ok = _reads_sample(rapid_recognizer(load_dictionary()), image)
        detail = "可用" if ok else "能运行，但没认出测试图片里的字"
    except RuntimeError as e:
        ok, detail = False, f"用不了：{e}"
    checks.append(Check("文字识别：RapidOCR", ok, detail, required=False))
    if not any(c.ok for c in checks):
        checks.append(Check("文字识别", False, "没有可用的文字识别，见上面两行的原因"))
    return checks


def check_dictionary() -> Check:
    size = len(load_dictionary().words)
    if size < 100_000:
        return Check(
            "英文词典", False, f"只有 {size} 个词，词表没装上（重新运行一次，uv 会装上 english-words）"
        )
    return Check("英文词典", True, f"{size:,} 个词")


def check_asr(model: str) -> Check:
    try:
        from faster_whisper import WhisperModel

        WhisperModel(model, device="cpu", compute_type="int8")
    except Exception as e:  # 下载失败、磁盘满、库加载失败都在这里，统一给出原因
        return Check(f"语音识别模型 {model}", False, f"准备失败：{e}。{MIRROR_HINT}", required=False)
    return Check(f"语音识别模型 {model}", True, "已就绪")


def run_checks(asr_model: str | None) -> list[Check]:
    checks = [check_ffmpeg(), check_video()]
    with tempfile.TemporaryDirectory() as tmp:
        checks += check_ocr(_sample_image(Path(tmp)))
    checks.append(check_dictionary())
    if asr_model:
        checks.append(check_asr(asr_model))
    return checks


def format_checks(checks: list[Check]) -> str:
    head = f"环境检查（{platform.system()} {platform.release()}，Python {platform.python_version()}）："
    lines = [head]
    for c in checks:
        lines.append(f"{'✓' if c.ok else '✗'} {c.name}：{c.detail}")
    failed = [c for c in checks if c.required and not c.ok]
    optional = [c for c in checks if not c.required and not c.ok]
    if failed:
        lines.append(f"有 {len(failed)} 项必需的没就绪，按上面的说明处理后再运行 gameqc setup。")
    elif optional:
        lines.append("可以开始检查录屏了；打 ✗ 的是可选项，影响见说明。")
    else:
        lines.append("全部就绪，可以开始检查录屏了。")
    return "\n".join(lines)


def ready(checks: list[Check]) -> bool:
    return all(c.ok for c in checks if c.required)
