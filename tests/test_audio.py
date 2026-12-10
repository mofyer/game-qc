from conftest import frame, group

from gameqc import categories as C
from gameqc.asr import load_audio, save_audio, speech_segments
from gameqc.models import AudioInfo, Segment
from gameqc.rules.audio import check_audio

FRAMES = [frame(i, []) for i in range(40)]


def _audio(*segs, lang="en", prob=0.99):
    return AudioInfo(language=lang, language_probability=prob, segments=tuple(segs))


def test_no_asr_and_no_speech_are_notes(ctx):
    issues, notes = check_audio(None, [], FRAMES, ctx, "en")
    assert issues == [] and "没有做语音识别" in notes[0]
    music = _audio(Segment(0, 3000, "Music", 0.9), Segment(3000, 4000, "la la", 0.95))
    issues, notes = check_audio(music, [], FRAMES, ctx, "en")
    assert issues == [] and "没有识别出人声" in notes[0]


def test_wrong_language(ctx):
    audio = _audio(Segment(1000, 3000, "你不用跟着我 如果真是我的队伍"), lang="zh")
    [issue], _ = check_audio(audio, [], FRAMES, ctx, "en")
    assert issue.category == C.AUDIO_MISMATCH and issue.frame == 2


def test_subtitle_match_mismatch_and_missing(ctx):
    groups = [
        group(["You can go back now. Turn right here."] * 4, gid=1, start=2),
        group(["Good work, ally base received your signal."] * 4, gid=2, start=12),
    ]
    audio = _audio(
        Segment(1000, 2500, "You can go back now. Turn right here."),
        Segment(6000, 7500, "Good work ally you got the signal at last."),
        Segment(15000, 16500, "We should leave this place right now."),
    )
    issues, notes = check_audio(audio, groups, FRAMES, ctx, "en")
    assert [i.category for i in issues] == [C.VO_SUBTITLE, C.VO_SUBTITLE]
    assert issues[0].group == 2 and "两者有出入" in issues[0].reason
    assert issues[1].group is None and "没有对应的字幕" in issues[1].reason
    assert "3 句人声" in notes[0]


def test_speech_segments_and_roundtrip(tmp_path):
    info = _audio(Segment(0, 1000, "Hello there", 0.1), Segment(1000, 2000, "Hi", 0.1))
    assert [s.text for s in speech_segments(info)] == ["Hello there"]
    path = tmp_path / "asr.json"
    save_audio(info, path)
    assert load_audio(path) == info


def test_save_audio_atomic(tmp_path):
    """缺陷3：save_audio 应先写临时文件再替换，不留 .tmp 残留。"""
    info = _audio(Segment(0, 1000, "Hello there", 0.1))
    path = tmp_path / "asr.json"
    save_audio(info, path)
    assert path.exists()
    assert not path.with_suffix(".tmp").exists()
    # 读回来验证内容没损坏
    assert load_audio(path) == info
