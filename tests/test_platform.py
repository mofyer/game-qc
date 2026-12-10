"""跨平台：自带 ffmpeg 兜底、PyAV 读视频信息、UTF-8 输出、环境检查（gameqc setup）、识别引擎的选择和回退。"""

import io
import subprocess
import sys
from dataclasses import replace

import pytest

from gameqc import cli, media, pipeline, prepare
from gameqc.ocr import OnlineRecognizer
from gameqc.prepare import Check
from gameqc.tasks import TaskChat
from gameqc.wordlist import Dictionary

D = Dictionary(frozenset({"hello", "check"}))


def test_ffmpeg_prefers_system_then_bundled(monkeypatch):
    monkeypatch.setattr(media.shutil, "which", lambda name: "/opt/bin/ffmpeg")
    assert media.ffmpeg() == "/opt/bin/ffmpeg"
    monkeypatch.setattr(media.shutil, "which", lambda name: None)
    assert "imageio_ffmpeg" in media.ffmpeg()
    monkeypatch.setitem(sys.modules, "imageio_ffmpeg", None)
    with pytest.raises(media.MediaError, match="找不到 ffmpeg"):
        media.ffmpeg()


def test_run_reports_failures_in_utf8():
    script = "import sys; sys.stderr.write('第一行\\n坏了\\n'); sys.exit(3)"
    with pytest.raises(media.MediaError, match="退出码 3") as e:
        media.run([sys.executable, "-c", script])
    assert "坏了" in str(e.value)
    with pytest.raises(media.MediaError, match="找不到命令"):
        media.run(["gameqc-no-such-command"])


def test_probe_reads_video_info(tmp_path):
    video = tmp_path / "v.mp4"
    lavfi = ["-f", "lavfi", "-i", "testsrc=size=320x180:rate=10", "-f", "lavfi", "-i", "sine=frequency=440"]
    subprocess.run(
        [media.ffmpeg(), "-v", "error", *lavfi, "-t", "1.5", "-pix_fmt", "yuv420p", str(video)], check=True
    )
    info = media.probe(video)
    assert (info.width, info.height, info.has_audio) == (320, 180, True)
    assert 1400 <= info.duration_ms <= 1700
    text = tmp_path / "x.txt"
    text.write_text("不是视频", encoding="utf-8")
    with pytest.raises(media.MediaError):
        media.probe(text)


def test_utf8_output(monkeypatch):
    out = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", out)
    cli._utf8_output()
    print("中文")
    out.flush()
    assert out.encoding == "utf-8" and "中文".encode() in out.buffer.getvalue()


def test_setup_command_prints_checks(monkeypatch, capsys):
    good = [Check("ffmpeg", True, "可用"), Check("语音识别模型 small", False, "准备失败", required=False)]
    monkeypatch.setattr(prepare, "run_checks", lambda asr: good)
    assert cli.main(["setup", "--no-asr"]) == 0
    out = capsys.readouterr().out
    assert "✓ ffmpeg：可用" in out and "✗ 语音识别模型 small" in out and "打 ✗ 的是可选项" in out
    monkeypatch.setattr(prepare, "run_checks", lambda asr: [Check("英文词典", False, "词表没装上")])
    assert cli.main(["setup"]) == 1
    assert "有 1 项必需的没就绪" in capsys.readouterr().out
    monkeypatch.setattr(prepare, "run_checks", lambda asr: [Check("ffmpeg", True, "可用")])
    assert cli.main(["setup"]) == 0
    assert "全部就绪" in capsys.readouterr().out


def test_prepare_checks_on_this_machine(tmp_path):
    assert prepare.check_ffmpeg().ok
    assert prepare.check_video().ok
    assert prepare.check_dictionary().ok
    ocr = prepare.check_ocr(prepare._sample_image(tmp_path))
    assert any(c.ok for c in ocr) and all(c.name.startswith("文字识别") for c in ocr)


def test_prepare_reports_what_is_missing(monkeypatch, tmp_path):
    import faster_whisper

    def no_network(*a, **k):
        raise OSError("连不上")

    monkeypatch.setattr(faster_whisper, "WhisperModel", no_network)
    asr = prepare.check_asr("small")
    assert not asr.ok and not asr.required and "HF_ENDPOINT" in asr.detail

    def broken(*a, **k):
        raise RuntimeError("坏了")

    monkeypatch.setattr(prepare, "vision_recognizer", broken)
    monkeypatch.setattr(prepare, "rapid_recognizer", broken)
    ocr = prepare.check_ocr(prepare._sample_image(tmp_path))
    assert not any(c.ok for c in ocr) and ocr[-1].required

    monkeypatch.setattr(media, "ffmpeg", lambda: (_ for _ in ()).throw(media.MediaError("找不到 ffmpeg")))
    assert not prepare.check_ffmpeg().ok
    monkeypatch.setattr(prepare, "load_dictionary", lambda: Dictionary(frozenset({"a"})))
    assert not prepare.check_dictionary().ok
    monkeypatch.setitem(sys.modules, "av", None)
    assert not prepare.check_video().ok


def test_run_checks_skips_asr_when_asked(monkeypatch):
    monkeypatch.setattr(prepare, "check_asr", lambda model: pytest.fail("不该准备语音模型"))
    names = [c.name for c in prepare.run_checks(None)]
    assert names[:2] == ["ffmpeg", "读视频"] and "英文词典" in names


def _recognize(line):
    def rec(path):
        return [line]

    return rec


def test_recognizer_falls_back_from_vision_to_rapid(monkeypatch, tmp_path):
    opts = pipeline.Options(video=tmp_path / "v.mp4", out=tmp_path)
    frame = tmp_path / "f_00000.png"
    frame.write_bytes(b"")

    def sandboxed():
        def rec(path):
            raise RuntimeError("文字识别失败：None")

        return rec

    monkeypatch.setattr(pipeline, "vision_recognizer", sandboxed)
    monkeypatch.setattr(pipeline, "rapid_recognizer", lambda d: _recognize("rapid"))
    rec, name = pipeline._recognizer(opts, pipeline._Online(opts, None), D, frame)
    assert name == pipeline.RAPID_NAME and rec(frame) == ["rapid"]
    with pytest.raises(RuntimeError, match="文字识别失败"):
        pipeline._recognizer(replace(opts, ocr="mac"), pipeline._Online(opts, None), D, frame)
    rec, name = pipeline._recognizer(replace(opts, ocr="rapid"), pipeline._Online(opts, None), D)
    assert name == pipeline.RAPID_NAME

    monkeypatch.setattr(pipeline, "vision_recognizer", lambda: _recognize("vision"))
    assert pipeline._recognizer(opts, pipeline._Online(opts, None), D, frame)[1] == pipeline.VISION_NAME


def test_recognizer_without_any_local_ocr(monkeypatch, tmp_path):
    opts = pipeline.Options(video=tmp_path / "v.mp4", out=tmp_path)

    def missing(*a):
        raise RuntimeError("用不了")

    monkeypatch.setattr(pipeline, "vision_recognizer", missing)
    monkeypatch.setattr(pipeline, "rapid_recognizer", missing)
    with pytest.raises(RuntimeError, match="用不了"):
        pipeline._recognizer(replace(opts, ocr="rapid"), pipeline._Online(opts, None), D)
    host = TaskChat(tmp_path / "t", tmp_path / "a")
    with pytest.raises(RuntimeError, match="gameqc setup"):
        pipeline._recognizer(opts, pipeline._Online(opts, host), D)  # 当前对话的模型不逐帧读字
    api = replace(opts, engine="api")
    with pytest.raises(RuntimeError, match="在线读图也用不了"):
        pipeline._recognizer(api, pipeline._Online(api, None, tmp_path), D)

    class FakeChat:
        name = "fake"

    rec, name = pipeline._recognizer(opts, pipeline._Online(opts, FakeChat()), D)
    assert isinstance(rec, OnlineRecognizer) and "fake" in name
    with pytest.raises(ValueError):
        pipeline._recognizer(replace(opts, ocr="paddle"), pipeline._Online(opts, None), D)


def test_recognizer_uses_online_reading_when_asked(tmp_path):
    opts = pipeline.Options(video=tmp_path / "v.mp4", out=tmp_path, ocr="online")

    class FakeChat:
        name = "fake"

    rec, name = pipeline._recognizer(opts, pipeline._Online(opts, FakeChat()), D)
    assert isinstance(rec, OnlineRecognizer) and "fake" in name
    with pytest.raises(RuntimeError, match="在线读图用不了"):
        pipeline._recognizer(
            replace(opts, engine="api"), pipeline._Online(replace(opts, engine="api"), None), D
        )


def test_dictionary_without_system_word_list(tmp_path):
    from gameqc.wordlist import load_dictionary, packaged_words

    d = load_dictionary(path=tmp_path / "no-such-words")  # Windows 上没有 /usr/share/dict/words
    assert len(packaged_words()) > 200_000 and d.is_word("harbor") and d.is_word("lighthouses")
