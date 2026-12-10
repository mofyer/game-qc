"""整条流程和命令行。用 ffmpeg 现场生成一段 3 秒的小视频，文字识别、语音识别、大模型都换成假的。"""

import json
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest
from openpyxl import load_workbook
from PIL import Image, ImageDraw, ImageFont

from gameqc import categories as C
from gameqc import cli, media
from gameqc.models import AudioInfo, OcrLine
from gameqc.ocr import load_frames, recognize_frames, save_frames, vision_recognizer
from gameqc.pipeline import Options, run


def _make_video(path: Path, audio: bool = True) -> Path:
    cmd = [media.ffmpeg(), "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=white:s=320x180:d=3:r=10"]
    if audio:
        cmd += ["-f", "lavfi", "-i", "sine=frequency=440:duration=3", "-shortest"]
    subprocess.run([*cmd, str(path)], check=True)
    return path


def fake_recognizer(path: Path) -> list[OcrLine]:
    i = int(path.stem.split("_")[1])
    lines = [OcrLine("HP Boost+8.0% for 1 Round(s)", (20, 20, 220, 34))]
    if i >= 2:
        lines.append(OcrLine("You have to check the team now", (20, 100, 240, 114)))
    return lines


class FakeChat:
    name = "fake"
    parallel = 1

    def __init__(self):
        self.calls = 0
        self.visual_calls = 0

    def complete(self, messages):
        if isinstance(messages[1]["content"], list):  # 看图审校：说第一张图的第 1 行被挡住
            self.visual_calls += 1
            return json.dumps(
                [{"image": 1, "type": "UI 重叠", "line": "L1", "reason": "被手指挡住", "fix": "挪开"}]
            )
        self.calls += 1
        lines = messages[1]["content"].splitlines()
        idx = next(int(ln[1 : ln.index("]")]) for ln in lines if "check the team" in ln)
        return json.dumps(
            [{"id": idx, "type": "不地道", "quote": "check the team", "reason": "生硬", "fix": "x"}]
        )


def fake_transcriber(wav: Path) -> AudioInfo:
    return AudioInfo(language="en", language_probability=0.9, segments=())


@pytest.mark.media
def test_media_probe_and_extract(tmp_path):
    video = _make_video(tmp_path / "v.mp4")
    info = media.probe(video)
    assert (info.width, info.height, info.has_audio) == (320, 180, True)
    assert 2900 <= info.duration_ms <= 3100
    frames = media.extract_frames(video, tmp_path / "frames", fps=2)
    assert len(frames) == 6 and Image.open(frames[0]).size == (320, 180)
    wav = media.extract_audio(video, tmp_path / "a" / "a.wav")
    assert wav.stat().st_size > 1000
    silent = _make_video(tmp_path / "silent.mp4", audio=False)
    assert media.probe(silent).has_audio is False
    with pytest.raises(media.MediaError, match="读不了视频"):
        media.probe(tmp_path / "missing.mp4")
    with pytest.raises(media.MediaError, match="找不到命令"):
        media.run(["no-such-command-xyz"])


@pytest.mark.media
def test_run_end_to_end_with_fakes_and_cache(tmp_path):
    video = _make_video(tmp_path / "v.mp4")
    out = tmp_path / "qc"
    chat = FakeChat()
    opts = Options(video=video, out=out, fps=2)
    result = run(opts, recognizer=fake_recognizer, chat=chat, transcriber=fake_transcriber)
    cats = {i.category for i in result.issues}
    assert {C.MISSING_SPACE, C.SEMANTIC, C.NATURALNESS} <= cats
    assert result.report.exists() and chat.calls == 1 and chat.visual_calls == 1
    notes = dict(result.notes)
    assert (
        "没有识别出人声" in notes["字幕和配音"]
        and "fake" in notes["文字审校"]
        and "fake" in notes["看图审校"]
    )
    seen = [i for i in result.issues if i.category == C.UI_OVERLAP and i.method == "大模型看图"]
    assert seen and seen[0].group is not None and seen[0].text.startswith("HP Boost")
    ws = load_workbook(result.report)["问题清单"]
    assert ws.max_row == len(result.issues) + 1

    # 第二次：抽帧、识别、语音、大模型都走缓存
    def boom(_):
        raise AssertionError("不该再识别")

    chat2 = FakeChat()
    again = run(opts, recognizer=boom, chat=chat2, transcriber=boom)
    assert chat2.calls == 0 and chat2.visual_calls == 0 and len(again.issues) == len(result.issues)

    # 换了抽帧参数：缓存作废，重新识别
    calls = []

    def counting(path):
        calls.append(path)
        return fake_recognizer(path)

    run(Options(video=video, out=out, fps=1, use_llm=False, use_asr=False), recognizer=counting)
    assert len(calls) == 3


@pytest.mark.media
def test_run_handles_missing_models(tmp_path):
    video = _make_video(tmp_path / "v.mp4")

    class Broken:
        name = "broken"

        def complete(self, messages):
            raise RuntimeError("在线模型调用失败：401")

    def no_asr(wav):
        raise RuntimeError("语音识别需要 faster-whisper")

    result = run(
        Options(video=video, out=tmp_path / "qc"),
        recognizer=fake_recognizer,
        chat=Broken(),
        transcriber=no_asr,
    )
    notes = dict(result.notes)
    assert (
        "401" in notes["文字审校"] and "401" in notes["看图审校"] and "没有做语音识别" in notes["字幕和配音"]
    )

    # 指定用在线接口但没有设置：两步都跳过，说明里写清楚怎么设置
    result = run(
        Options(video=video, out=tmp_path / "qc2", use_asr=False, engine="api"), recognizer=fake_recognizer
    )
    notes = dict(result.notes)
    assert "GAMEQC_API_KEY" in notes["文字审校"] and "GAMEQC_API_KEY" in notes["看图审校"]


@pytest.mark.media
def test_run_with_tables(tmp_path):
    video = _make_video(tmp_path / "v.mp4", audio=False)
    strings = tmp_path / "s.csv"
    strings.write_text("原文,译文\n你得去查看队伍,You have to check the team now\n", encoding="utf-8")
    glossary = tmp_path / "g.csv"
    glossary.write_text("原文,译文\n回合,Turn\n", encoding="utf-8")
    result = run(
        Options(
            video=video,
            out=tmp_path / "qc",
            strings=strings,
            glossary=glossary,
            use_llm=False,
            use_visual=False,
        ),
        recognizer=fake_recognizer,
    )
    notes = dict(result.notes)
    assert "s.csv" in notes["字符串表"] and "g.csv" in notes["术语表"] and "--no-llm" in notes["文字审校"]


def test_recognize_frames_cache_roundtrip(tmp_path):
    paths = [tmp_path / f"f_{i:05d}.png" for i in range(3)]
    cache = tmp_path / "ocr.json"
    seen = []
    frames = recognize_frames(paths, 2, fake_recognizer, cache=cache, progress=lambda i, n: seen.append(i))
    assert seen == [1, 2, 3] and frames[2].t_ms == 1000 and len(frames[2].lines) == 2
    assert load_frames(cache) == frames
    assert recognize_frames(paths, 2, lambda p: [], cache=cache) == frames
    save_frames(frames[:1], cache)
    assert len(recognize_frames(paths, 2, fake_recognizer, cache=cache)) == 3  # 帧数对不上就重新识别


@pytest.mark.macos
def test_vision_recognizer_reads_rendered_text(tmp_path):
    img = Image.new("RGB", (640, 160), "white")
    font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 48)
    ImageDraw.Draw(img).text((20, 50), "Daily Tasks", fill="black", font=font)
    path = tmp_path / "t.png"
    img.save(path)
    lines = vision_recognizer()(path)
    assert [ln.text for ln in lines] == ["Daily Tasks"]
    x0, y0, x1, y1 = lines[0].box
    assert 0 <= x0 < 60 and 30 < y0 < 80 and x1 > 250 and y1 < 130


def test_cli_parser_and_errors(tmp_path, capsys):
    assert cli.main(["run", str(tmp_path / "none.mp4")]) == 2
    assert "找不到录屏" in capsys.readouterr().err
    args = cli.build_parser().parse_args(["run", "v.mp4", "--no-llm", "--fps", "1"])
    assert args.no_llm and args.fps == 1.0 and not args.no_asr and not args.no_visual and args.ocr == "auto"
    args = cli.build_parser().parse_args(
        ["run", "v.mp4", "--no-visual", "--ocr", "online", "--model", "gpt-x", "--config", "c.toml"]
    )
    assert args.no_visual and args.ocr == "online" and args.model == "gpt-x" and args.config == Path("c.toml")


@pytest.mark.media
def test_cli_run_and_compare(tmp_path, capsys, monkeypatch):
    video = _make_video(tmp_path / "v.mp4", audio=False)
    monkeypatch.setattr("gameqc.pipeline.vision_recognizer", lambda: fake_recognizer)
    assert cli.main(["run", str(video), "--no-llm", "--no-visual"]) == 0
    report = tmp_path / "QC_v" / "QC问题清单_自动检出.xlsx"
    assert report.exists() and "条疑似问题" in capsys.readouterr().out
    assert cli.main(["compare", str(report), str(report)]) == 0
    assert "检出" in capsys.readouterr().out
    bad = tmp_path / "bad.mp4"
    bad.write_text("not a video", encoding="utf-8")
    assert cli.main(["run", str(bad), "--no-llm"]) == 1
    assert "出错" in capsys.readouterr().err


# ---- 新增：稳健性缺陷修复验证 ----


def test_probe_duration_falls_back_to_stream_then_zero(monkeypatch):
    """容器没写总时长时用视频流的时长，都没有就是 0，不报错。"""
    from fractions import Fraction
    from types import SimpleNamespace

    import av

    class Ctx:
        def __init__(self, c):
            self.c = c

        def __enter__(self):
            return self.c

        def __exit__(self, *a):
            return None

    def opener(duration, stream_duration):
        stream = SimpleNamespace(
            duration=stream_duration,
            time_base=Fraction(1, 10),
            codec_context=SimpleNamespace(width=320, height=180),
        )
        return lambda path: Ctx(
            SimpleNamespace(duration=duration, streams=SimpleNamespace(video=[stream], audio=[]))
        )

    monkeypatch.setattr(av, "open", opener(None, 30))
    assert media.probe(Path("fake.mp4")).duration_ms == 3000
    monkeypatch.setattr(av, "open", opener(None, None))
    info = media.probe(Path("fake.mp4"))
    assert (info.width, info.height, info.duration_ms, info.has_audio) == (320, 180, 0, False)


@pytest.mark.media
def test_frame_size_from_image_not_ffprobe(tmp_path, monkeypatch):
    """缺陷2：竖屏录屏时 FrameSize 应从第一张帧图片读实际尺寸，而非 ffprobe 编码宽高。"""
    from gameqc import media
    from gameqc.models import FrameSize
    from gameqc.rules.common import RuleContext

    video = _make_video(tmp_path / "v.mp4", audio=False)
    out = tmp_path / "qc"

    real_probe = media.probe

    # monkeypatch probe: 返回宽高对调的值（模拟竖屏旋转元数据）
    def swapped_probe(p):
        info = real_probe(p)
        return media.VideoInfo(info.height, info.width, info.duration_ms, info.has_audio)

    captured: list[FrameSize] = []
    real_ctx_init = RuleContext.__init__

    def capturing_init(self, size, **kw):
        captured.append(size)
        real_ctx_init(self, size, **kw)

    monkeypatch.setattr(media, "probe", swapped_probe)
    monkeypatch.setattr(RuleContext, "__init__", capturing_init)

    run(Options(video=video, out=out, use_llm=False, use_asr=False), recognizer=fake_recognizer)

    # 视频是 320×180，ffprobe 被模拟成返回 180×320，
    # 但 ffmpeg 抽出的帧实际是 320×180，pipeline 应按图片尺寸修正
    assert captured and captured[0] == FrameSize(320, 180)


def test_ocr_corrupt_cache_is_ignored(tmp_path):
    """缺陷4：损坏的 OCR 缓存应当作没有缓存处理，重新识别，不应崩溃。"""
    cache = tmp_path / "ocr.json"
    cache.write_text("{corrupted json", encoding="utf-8")

    paths = [tmp_path / f"f_{i:05d}.png" for i in range(2)]
    seen: list[Path] = []

    def counting(p: Path):
        seen.append(p)
        return []

    frames = recognize_frames(paths, 2.0, counting, cache=cache)
    assert len(seen) == 2 and len(frames) == 2  # 全部重新识别


def test_pipeline_corrupt_meta_json_clears_work(tmp_path, monkeypatch):
    """缺陷4：_work/meta.json 损坏时清掉旧缓存，不应崩溃。"""
    from gameqc.pipeline import Options, _prepare_work

    video = tmp_path / "v.mp4"
    video.write_bytes(b"x" * 100)
    work = tmp_path / "_work"
    work.mkdir()
    (work / "meta.json").write_text("{bad", encoding="utf-8")
    # _prepare_work 不应抛异常，会清掉旧目录重建
    opts = Options(video=video, out=tmp_path)
    result = _prepare_work(opts)
    assert result.exists()


def test_ocr_partial_cache_resumes(tmp_path):
    """缺陷5：OCR 中断后重跑时从部分缓存接着识别，不重复识别已完成的帧。"""
    n = 60
    paths = [tmp_path / f"f_{i:05d}.png" for i in range(n)]
    cache = tmp_path / "ocr.json"
    seen: list[int] = []

    def counting(p: Path) -> list:
        idx = int(p.stem.split("_")[1])
        seen.append(idx)
        return []

    # 第一次：只跑前 50 帧后中断（模拟：只识别前50帧并写部分缓存）
    # 直接调 recognize_frames，它会在 50 帧时写部分缓存
    recognize_frames(paths[:50], 2.0, counting, cache=cache)
    assert len(seen) == 50

    # 第二次：缓存里有 50 帧，fps/total 匹配（此次传 60 帧），需重识别后 10 帧
    seen.clear()
    # 保存部分缓存（50帧，total=60）
    save_frames(list(load_frames(cache)), cache, fps=2.0, total=60)
    frames = recognize_frames(paths, 2.0, counting, cache=cache)
    assert len(seen) == 10  # 只识别了后 10 帧
    assert len(frames) == 60


@pytest.mark.media
def test_run_host_mode_writes_tasks_then_reads_answers(tmp_path):
    """没有接口设置时由当前对话的模型作答：第一次只出任务，答完再跑出报告。"""
    video = _make_video(tmp_path / "v.mp4")
    opts = Options(video=video, out=tmp_path / "qc", use_asr=False)
    first = run(opts, recognizer=fake_recognizer)
    assert first.report is None and first.pending and first.task_index.exists()
    kinds = {t.kind for t in first.pending}
    assert kinds == {"文字审校", "看图审校"}
    for t in first.pending:
        assert t.path.exists() and "## 审校要求" in t.path.read_text(encoding="utf-8")
        t.answer.write_text("[]", encoding="utf-8")
    second = run(opts, recognizer=fake_recognizer)
    assert second.report is not None and second.report.exists() and not second.pending
    notes = dict(second.notes)
    assert "当前对话的模型" in notes["文字审校"] and "当前对话的模型" in notes["看图审校"]
    # 换了作答的模型就是另一批任务，不会沿用别的模型的答案
    third = run(replace(opts, engine="host", model="gpt-x"), recognizer=fake_recognizer)
    assert third.pending and {t.id for t in third.pending}.isdisjoint({t.id for t in first.pending})


def test_cli_prints_pending_tasks(monkeypatch, tmp_path, capsys):
    from gameqc.pipeline import Result
    from gameqc.tasks import Task

    video = tmp_path / "v.mp4"
    video.write_bytes(b"x")
    task = Task(
        "文字_abc", "文字审校", tmp_path / "t.md", tmp_path / "a.json", "上次写的答案不是一个 JSON 数组"
    )
    pending = Result(report=None, issues=(), notes=(), pending=(task,), task_index=tmp_path / "待答任务.md")
    monkeypatch.setattr(cli, "run", lambda opts: pending)
    assert cli.main(["run", str(video), "--engine", "host"]) == cli.PENDING
    out = capsys.readouterr().out
    assert "1 个审校任务" in out and "a.json" in out and "不是一个 JSON 数组" in out and "再运行一次" in out
