"""用 faster-whisper 识别音轨里的语音，用来查字幕和配音是否对得上。模型在 asr 依赖组（默认安装）。"""

from __future__ import annotations

import json
import logging
import wave
from pathlib import Path

from gameqc.models import AudioInfo, Segment

DEFAULT_MODEL = "small"


def load_model(model: str = DEFAULT_MODEL):
    """加载（第一次先下载）语音识别模型；关掉 ctranslate2 的英文提示，免得混进给用户看的输出。"""
    try:
        import ctranslate2
        from faster_whisper import WhisperModel
    except ImportError as e:
        raise RuntimeError("语音识别需要 faster-whisper（uv sync 会装上）") from e
    ctranslate2.set_log_level(logging.ERROR)
    return WhisperModel(model, device="cpu", compute_type="int8")


def transcribe(wav: Path, model: str = DEFAULT_MODEL) -> AudioInfo:
    import numpy as np

    m = load_model(model)
    with wave.open(str(wav)) as w:
        audio = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768
    segs, info = m.transcribe(audio, vad_filter=True, beam_size=5)
    segments = tuple(
        Segment(
            start_ms=round(s.start * 1000),
            end_ms=round(s.end * 1000),
            text=s.text.strip(),
            no_speech=float(s.no_speech_prob),
        )
        for s in segs
    )
    return AudioInfo(
        language=info.language, language_probability=float(info.language_probability), segments=segments
    )


def save_audio(info: AudioInfo, path: Path) -> None:
    data = {
        "language": info.language,
        "language_probability": info.language_probability,
        "segments": [s.__dict__ for s in info.segments],
    }
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)


def load_audio(path: Path) -> AudioInfo:
    data = json.loads(path.read_text(encoding="utf-8"))
    return AudioInfo(
        language=data["language"],
        language_probability=float(data["language_probability"]),
        segments=tuple(Segment(**s) for s in data["segments"]),
    )


def speech_segments(info: AudioInfo, max_no_speech: float = 0.5, min_words: int = 2) -> tuple[Segment, ...]:
    """去掉大概率不是人声的片段（背景音乐常被识别成零星几个词）。"""
    return tuple(
        s for s in info.segments if s.no_speech <= max_no_speech and len(s.text.split()) >= min_words
    )
