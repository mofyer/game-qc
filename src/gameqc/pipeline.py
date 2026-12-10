"""整条流程：抽帧 → 文字识别 → 合并文字 → 规则检查 →（语音识别）→（在线模型：文字审校、看图审校）→ 合并 → 出报告。

中间结果放在 输出目录/_work/，按视频文件和参数判断能否复用，改了规则重跑只需几秒。
"""

from __future__ import annotations

import json
import logging
import re
import shutil
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from PIL import Image as _PilImage

from gameqc import asr, media
from gameqc.chat import Chat, OnlineChat
from gameqc.config import ConfigError, load_settings
from gameqc.llm import review
from gameqc.merge import merge
from gameqc.models import AudioInfo, FrameSize, Issue
from gameqc.ocr import OnlineRecognizer, Recognizer, recognize_frames, vision_recognizer
from gameqc.rapid import NAME as RAPID_NAME
from gameqc.rapid import rapid_recognizer
from gameqc.report import write_report
from gameqc.rules import consistency, content, layout
from gameqc.rules.audio import check_audio
from gameqc.rules.common import RuleContext
from gameqc.rules.linebreak import check_line_breaks
from gameqc.tables import load_glossary, load_strings, match_strings
from gameqc.tasks import Task, TaskChat
from gameqc.texts import group_blocks
from gameqc.visual import attach_groups, review_screens
from gameqc.wordlist import Dictionary, load_dictionary

log = logging.getLogger("gameqc")

Transcriber = Callable[[Path], AudioInfo]


@dataclass(frozen=True)
class Options:
    video: Path
    out: Path
    fps: float = 2.0
    strings: Path | None = None
    glossary: Path | None = None
    language: str = "en"
    # 在线模型的文字审校（语法、不地道、误译等）
    use_llm: bool = True
    # 在线模型的看图审校（遮挡、超框、截断、美术字、排版）
    use_visual: bool = True
    # 文字识别：auto 在 macOS 上用系统识别，其他系统或系统识别用不了时用 RapidOCR，都不行再用在线模型读图；
    # mac / rapid / online 指定
    ocr: str = "auto"
    # 谁来做模型判断：host 由调用工具的 AI 助手（当前对话选的模型）按任务文件作答；api 调在线接口；
    # auto 有接口设置就用接口，没有就用 host
    engine: str = "auto"
    # 在线模型的设置文件（见 config.py）；不给就按环境变量和默认位置找
    config: Path | None = None
    # api：换一个模型名，不给就用设置里的；host：当前对话的模型叫什么，只写进报告
    model: str | None = None
    use_asr: bool = True
    asr_model: str = asr.DEFAULT_MODEL


@dataclass(frozen=True)
class Result:
    # 还有待答任务时不出报告，report 为 None
    report: Path | None
    issues: tuple[Issue, ...]
    notes: tuple[tuple[str, str], ...]
    pending: tuple[Task, ...] = ()
    # 待答任务清单文件
    task_index: Path | None = None


def _prepare_work(opts: Options) -> Path:
    """工作目录里的缓存只在视频和参数都没变时复用。"""
    work = opts.out / "_work"
    stat = opts.video.stat()
    meta = {
        "video": str(opts.video.resolve()),
        "size": stat.st_size,
        "mtime": int(stat.st_mtime),
        "fps": opts.fps,
    }
    meta_path = work / "meta.json"
    if meta_path.exists():
        try:
            cached_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, KeyError, TypeError) as e:
            log.warning("meta.json 损坏，清掉旧的中间结果：%s", e)
            cached_meta = None
        if cached_meta != meta:
            log.info("视频或抽帧参数变了，清掉旧的中间结果")
            shutil.rmtree(work)
    work.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    return work


def _frames(opts: Options, work: Path) -> list[Path]:
    frames_dir = work / "frames"
    existing = sorted(frames_dir.glob("f_*.png"))
    if existing and (work / "frames.done").exists():
        return existing
    log.info("抽帧：每秒 %s 帧", opts.fps)
    paths = media.extract_frames(opts.video, frames_dir, opts.fps)
    (work / "frames.done").write_text(str(len(paths)), encoding="utf-8")
    return paths


def _audio(
    opts: Options, info: media.VideoInfo, work: Path, transcriber: Transcriber | None
) -> AudioInfo | None:
    if not opts.use_asr or not info.has_audio:
        return None
    cache = work / f"asr_{opts.asr_model}.json"
    if cache.exists():
        try:
            return asr.load_audio(cache)
        except (json.JSONDecodeError, KeyError, TypeError) as e:
            log.warning("语音识别缓存损坏，重新识别：%s", e)
    wav = media.extract_audio(opts.video, work / "audio16k.wav")
    log.info("语音识别（faster-whisper %s）", opts.asr_model)
    try:
        result = (transcriber or (lambda p: asr.transcribe(p, opts.asr_model)))(wav)
    except RuntimeError as e:
        log.warning("跳过语音识别：%s", e)
        return None
    asr.save_audio(result, cache)
    return result


def _glossary_words(glossary: tuple[tuple[str, str], ...]) -> list[str]:
    return [w for _, tgt in glossary for w in re.findall(r"[A-Za-z][A-Za-z']+", tgt)]


OCR_CHOICES = ("auto", "mac", "rapid", "online")
VISION_NAME = "macOS 文字识别"
ENGINE_CHOICES = ("auto", "host", "api")


def _connect(opts: Options, work: Path) -> Chat:
    if opts.engine not in ENGINE_CHOICES:
        raise ValueError(f"engine 只能是 {'/'.join(ENGINE_CHOICES)}：{opts.engine}")
    host = TaskChat(work / "tasks", work / "answers", opts.model)
    if opts.engine == "host":
        return host
    try:
        return OnlineChat(load_settings(opts.config).with_model(opts.model))
    except ConfigError:
        if opts.engine == "api":
            raise
        return host


class _Online:
    """在线模型按需连接，只连一次；设置缺失时记下原因，各步骤自己决定跳过还是报错。"""

    def __init__(self, opts: Options, chat: Chat | None, work: Path | None = None) -> None:
        self._opts = opts
        self._chat = chat
        self._work = work or opts.out / "_work"
        self.error = ""

    @property
    def current(self) -> Chat | None:
        """已经连上的模型；没用到或没连上是 None。"""
        return self._chat

    def get(self) -> Chat | None:
        if self._chat is None and not self.error:
            try:
                self._chat = _connect(self._opts, self._work)
            except RuntimeError as e:
                self.error = str(e)
        return self._chat


def _vision(first_frame: Path | None) -> Recognizer:
    """macOS 系统识别；先拿第一帧试一次，沙箱里用不了时这里就报错，好改用 RapidOCR。"""
    rec = vision_recognizer()
    if first_frame is not None:
        rec(first_frame)
    return rec


def _recognizer(
    opts: Options, online: _Online, dictionary: Dictionary, first_frame: Path | None = None
) -> tuple[Recognizer, str]:
    """auto：macOS 系统识别 → RapidOCR → 在线模型读图，按顺序用第一个能用的。"""
    if opts.ocr not in OCR_CHOICES:
        raise ValueError(f"ocr 只能是 {'/'.join(OCR_CHOICES)}：{opts.ocr}")
    problems = []
    if opts.ocr in ("auto", "mac"):
        try:
            return _vision(first_frame), VISION_NAME
        except RuntimeError as e:
            if opts.ocr == "mac":
                raise
            problems.append(f"系统文字识别用不了（{e}）")
    if opts.ocr in ("auto", "rapid"):
        try:
            rec = rapid_recognizer(dictionary)
        except RuntimeError as e:
            if opts.ocr == "rapid":
                raise
            problems.append(str(e))
        else:
            if problems:
                log.warning("%s，改用 %s", problems[0], RAPID_NAME)
            return rec, RAPID_NAME
    chat = online.get()
    if chat is None:
        why = "在线读图用不了" if opts.ocr == "online" else "；".join([*problems, "在线读图也用不了"])
        raise RuntimeError(f"{why}：{online.error}")
    if isinstance(chat, TaskChat):
        raise RuntimeError(
            "；".join(problems or ["没有可用的文字识别"])
            + "。让当前对话的模型逐帧读字要几百个任务，不支持；请先运行 gameqc setup 检查环境"
        )
    rec = OnlineRecognizer(chat)
    return rec, rec.name


def _online_step(
    name: str, enabled: bool, skipped: str, online: _Online, step: Callable[[Chat], tuple]
) -> tuple:
    """跑一步在线审校。没开、连不上、全部出错时返回空结果和写进报告的说明。"""
    if not enabled:
        return [], [skipped]
    chat = online.get()
    if chat is None:
        log.warning("跳过%s：%s", name, online.error)
        return [], [f"没有运行：{online.error}"]
    try:
        return step(chat)
    except RuntimeError as e:
        log.warning("跳过%s：%s", name, e)
        return [], [f"没有运行：{e}"]


def run(
    opts: Options,
    recognizer: Recognizer | None = None,
    chat: Chat | None = None,
    transcriber: Transcriber | None = None,
) -> Result:
    info = media.probe(opts.video)
    work = _prepare_work(opts)
    paths = _frames(opts, work)
    online = _Online(opts, chat, work)
    glossary = load_glossary(opts.glossary) if opts.glossary else ()
    dictionary = load_dictionary(extra=_glossary_words(glossary))
    if recognizer is None:
        recognizer, ocr_name = _recognizer(opts, online, dictionary, paths[0] if paths else None)
    else:
        ocr_name = getattr(recognizer, "name", "文字识别")

    log.info("文字识别（%s）：%d 帧", ocr_name, len(paths))
    frames = recognize_frames(
        paths,
        opts.fps,
        recognizer,
        cache=work / "ocr.json",
        engine=ocr_name,
        progress=lambda i, n: log.info("  已识别 %d/%d", i, n) if i % 50 == 0 or i == n else None,
    )
    groups = group_blocks(frames)
    if opts.strings:
        groups = match_strings(groups, load_strings(opts.strings))
    # ffmpeg 抽帧会按旋转元数据自动转正，实际尺寸以第一张帧图片为准
    if paths:
        with _PilImage.open(paths[0]) as _img:
            size = FrameSize(_img.width, _img.height)
    else:
        size = FrameSize(info.width, info.height)
    ctx = RuleContext(size=size, dictionary=dictionary, glossary=glossary)
    log.info("规则检查：%d 段文字", len(groups))

    issues: list[Issue] = []
    issues += content.check_all(groups, ctx)
    issues += check_line_breaks(groups, ctx)
    issues += layout.check_all(groups, frames, ctx)
    issues += consistency.check_all(groups, ctx)

    audio = _audio(opts, info, work, transcriber)
    audio_issues, audio_notes = check_audio(audio, groups, frames, ctx, opts.language)
    issues += audio_issues

    llm_issues, llm_notes = _online_step(
        "文字审校",
        opts.use_llm,
        "没有做（用了 --no-llm），语法、不地道、误译等语言类问题只靠规则，会漏很多。",
        online,
        lambda c: review(
            groups,
            c,
            ctx,
            cache=work / "llm_replies.json",
            progress=lambda i, n: log.info("  文字审校 %d/%d 批", i, n),
        ),
    )
    visual_issues, visual_notes = _online_step(
        "看图审校",
        opts.use_visual,
        "没有做（用了 --no-visual），遮挡、超框、美术字、排版等显示问题只靠规则，会漏很多。",
        online,
        lambda c: review_screens(
            frames,
            lambda i: paths[i],
            size,
            c,
            cache=work / "visual_replies.json",
            progress=lambda i, n: log.info("  看图审校 %d/%d 批", i, n),
        ),
    )
    issues += llm_issues + attach_groups(visual_issues, groups)

    merged = tuple(merge(issues))
    host = online.current
    if isinstance(host, TaskChat) and host.pending:
        index = host.write_index()
        log.info("还有 %d 个审校任务等当前对话的模型作答，清单：%s", len(host.pending), index)
        return Result(report=None, issues=(), notes=(), pending=host.pending, task_index=index)
    notes = _notes(opts, info, len(frames), len(groups), ocr_name, audio_notes, llm_notes, visual_notes)
    report = write_report(merged, frame_path=lambda i: paths[i], out_dir=opts.out, notes=notes)
    log.info("完成：%d 条疑似问题 → %s", len(merged), report)
    return Result(report=report, issues=merged, notes=notes)


def _notes(
    opts: Options,
    info: media.VideoInfo,
    n_frames: int,
    n_groups: int,
    ocr_name: str,
    audio_notes: list[str],
    llm_notes: list[str],
    visual_notes: list[str],
) -> tuple[tuple[str, str], ...]:
    secs = info.duration_ms // 1000
    rows = [
        ("检查对象", f"{opts.video.name}，{secs // 60} 分 {secs % 60} 秒，{info.width}×{info.height}"),
        (
            "检查方法",
            f"每秒 {opts.fps:g} 帧抽帧，共 {n_frames} 帧；"
            f"{ocr_name}取出文字和位置，跨帧合并成 {n_groups} 段文字后按规则检查。",
        ),
        (
            "复核方式",
            "表里全部是自动检出的疑似问题，需要人工逐条看截图判断，在“复核结论”列选 保留 / 误报 / 待定。"
            "“汇总”页的数量是公式，用 Excel 或 WPS 打开时自动计算。",
        ),
        ("字幕和配音", "；".join(audio_notes)),
        ("文字审校", "；".join(llm_notes)),
        ("看图审校", "；".join(visual_notes)),
        (
            "字符串表",
            f"已对照 {opts.strings.name}"
            if opts.strings
            else "没有提供字符串表：误译只能根据上下文推断，多余空格等识别看不出的问题会漏。",
        ),
        (
            "术语表",
            f"已对照 {opts.glossary.name}" if opts.glossary else "没有提供术语表，术语统一只按全片前后对比。",
        ),
        (
            "查不到的",
            "看图审校只看挑出来的关键画面，一闪而过的画面、动画过程中的遮挡可能漏；美术字里的拼写、语法问题也查不到，需要人工过一遍录屏。"
            "低分辨率录屏里的小字容易认错，拼写类条目请以截图为准。",
        ),
    ]
    return tuple(rows)
