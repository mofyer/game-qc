"""字幕不匹配、音频字幕不一致：把语音识别结果和同一时间画面上的字幕对照。"""

from __future__ import annotations

from collections.abc import Sequence
from difflib import SequenceMatcher

from gameqc import categories as C
from gameqc.asr import speech_segments
from gameqc.categories import default_severity
from gameqc.models import AudioInfo, Frame, Issue, Segment, TextGroup
from gameqc.rules.common import RuleContext, group_issue
from gameqc.texts import norm

MATCH = 0.75
PARTIAL = 0.45
LANGUAGE_CONFIDENCE = 0.7
WINDOW_MS = 600


def _visible(groups: Sequence[TextGroup], seg: Segment) -> list[TextGroup]:
    lo, hi = seg.start_ms - WINDOW_MS, seg.end_ms + WINDOW_MS
    return [g for g in groups if any(lo <= t <= hi for t in g.times_ms) and len(g.text.split()) >= 2]


def _score(seg: Segment, g: TextGroup) -> float:
    a, b = norm(seg.text), norm(g.text)
    if a and a in b:
        return 1.0
    return SequenceMatcher(None, a, b, autojunk=False).ratio()


def _nearest_frame(frames: Sequence[Frame], t_ms: int) -> Frame | None:
    return min(frames, key=lambda f: abs(f.t_ms - t_ms), default=None)


def check_audio(
    audio: AudioInfo | None,
    groups: Sequence[TextGroup],
    frames: Sequence[Frame],
    ctx: RuleContext,
    target_language: str,
) -> tuple[list[Issue], list[str]]:
    """返回 (问题, 说明)。说明写进报告的“说明”页，例如没有配音所以查不了。"""
    if audio is None:
        return [], ["没有做语音识别（未装 asr 依赖组或用了 --no-asr），字幕和配音两类没有检查。"]
    speech = speech_segments(audio)
    if not speech:
        return [], ["音轨里没有识别出人声配音（只有音乐和音效），“字幕不匹配”“音频字幕不一致”两类无法检查。"]
    issues: list[Issue] = []
    notes = [
        f"语音识别出 {len(speech)} 句人声，识别语种 {audio.language}（置信度 {audio.language_probability:.2f}）。"
    ]
    if audio.language != target_language and audio.language_probability >= LANGUAGE_CONFIDENCE:
        f = _nearest_frame(frames, speech[0].start_ms)
        issues.append(
            Issue(
                category=C.AUDIO_MISMATCH,
                severity=default_severity(C.AUDIO_MISMATCH),
                text=speech[0].text,
                reason=f"配音语种识别为 `{audio.language}`，和要检查的目标语言 `{target_language}` 不一致，可能播错了语言资源。",
                fix="检查语音资源包的语言配置。",
                times_ms=(speech[0].start_ms,),
                frame=f.index if f else None,
                method="语音识别",
            )
        )
        return issues, notes
    scored = [
        (
            seg,
            max(
                ((_score(seg, g), g) for g in _visible(groups, seg)), default=(0.0, None), key=lambda x: x[0]
            ),
        )
        for seg in speech
    ]
    has_subtitles = any(score >= MATCH for _, (score, _) in scored)
    for seg, (score, g) in scored:
        if score >= MATCH:
            continue
        if g is not None and score >= PARTIAL:
            issues.append(
                group_issue(
                    g,
                    ctx,
                    C.VO_SUBTITLE,
                    method="语音识别",
                    reason=f"配音说的是 `{seg.text}`，字幕是 `{g.text}`，两者有出入（语音识别也可能有误，请听原声确认）。",
                    fix="按实际台词改字幕，或按字幕重录配音。",
                )
            )
        elif has_subtitles:
            f = _nearest_frame(frames, seg.start_ms)
            issues.append(
                Issue(
                    category=C.VO_SUBTITLE,
                    severity=default_severity(C.VO_SUBTITLE),
                    text=seg.text,
                    reason=f"这句配音 `{seg.text}` 播放时画面上没有对应的字幕。",
                    fix="补上这句台词的字幕。",
                    times_ms=(seg.start_ms,),
                    frame=f.index if f else None,
                    method="语音识别",
                )
            )
    return issues, notes
