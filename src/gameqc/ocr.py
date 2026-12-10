"""逐帧取出文字和位置，结果缓存成 JSON。

macOS 上用系统自带的文字识别（Vision）：不用部署，逐字照抄，位置准。其他系统没有它，用 RapidOCR（见 rapid.py）。
在线模型读图只在两者都用不了时兜底：它会把看不清的小字“读”成通顺的句子、顺手改掉拼写错误，
拼写类结果要以截图为准，而且每帧一次请求，慢也费额度。
缓存里记下识别引擎的名字，换了引擎就重新识别。
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

from gameqc.chat import Chat, image_part, parse_reply
from gameqc.models import Frame, OcrLine

log = logging.getLogger("gameqc")

Recognizer = Callable[[Path], list[OcrLine]]

# 同时开英文和简体中文：残留的汉字要能认出来，才能查“译文缺失”
LANGUAGES = ("en-US", "zh-Hans")
# 每识别这么多帧原子写一次部分结果，中断后接着识别
SAVE_EVERY = 50

ONLINE_PROMPT = """逐行抄出这张游戏截图（宽 {w}、高 {h} 像素）里所有能看清的文字，英文、中文、数字都要，并给出每行的像素框 [x0, y0, x1, y1]（左上角为原点）。
逐字照抄看到的字符：拼错的词、多余或缺少的空格、标点都照原样抄，不要纠正，也不要按上下文补全。被挡住、被裁掉或看不清的字不要写出来，只抄看得见的部分。
同一行里离得很远的两段文字分开写。只输出 JSON 数组：[{{"text": "...", "box": [x0, y0, x1, y1]}}]，没有文字就输出 []。"""


class OnlineRecognizer:
    """在线模型读图取字。parallel 告诉 recognize_frames 可以同时识别几帧。"""

    name = "在线模型读图"

    def __init__(self, chat: Chat) -> None:
        self._chat = chat
        self.parallel = max(1, getattr(chat, "parallel", 1))
        self.name = f"在线模型 {chat.name} 读图"

    def __call__(self, path: Path) -> list[OcrLine]:
        with Image.open(path) as im:
            w, h = im.size
        image, scale = image_part(path)
        prompt = ONLINE_PROMPT.format(w=round(w * scale), h=round(h * scale))
        reply = self._chat.complete([{"role": "user", "content": [{"type": "text", "text": prompt}, image]}])
        items = parse_reply(reply)
        if items is None:
            raise RuntimeError(f"在线读图的回复解析不了：{path.name}")
        lines = []
        for it in items:
            text, box = str(it.get("text", "")).strip(), it.get("box")
            if not text or not (isinstance(box, list) and len(box) == 4):
                continue
            try:
                x0, y0, x1, y1 = (round(float(v) / scale) for v in box)
            except (TypeError, ValueError):
                continue
            x0, x1 = sorted((max(0, min(w, x0)), max(0, min(w, x1))))
            y0, y1 = sorted((max(0, min(h, y0)), max(0, min(h, y1))))
            if x1 > x0 and y1 > y0:
                lines.append(OcrLine(text=text, box=(x0, y0, x1, y1), conf=1.0))
        return lines


# 实测：在 Codex 的沙箱（macOS seatbelt）里调系统文字识别会直接失败、错误为空
SANDBOX_HINT = "。在 AI 客户端的沙箱里运行时系统文字识别用不了，请在沙箱外运行这条命令（客户端会请求批准）"


def vision_recognizer(languages: Sequence[str] = LANGUAGES) -> Recognizer:
    try:
        import Quartz
        import Vision
        from Foundation import NSURL
    except ImportError as e:  # 不是 macOS 或没装 pyobjc
        raise RuntimeError("系统文字识别需要 macOS 和 pyobjc-framework-Vision（uv sync 会装上）") from e

    def recognize(path: Path) -> list[OcrLine]:
        src = Quartz.CGImageSourceCreateWithURL(NSURL.fileURLWithPath_(str(path)), None)
        if src is None:
            raise RuntimeError(f"读不了图片 {path}")
        img = Quartz.CGImageSourceCreateImageAtIndex(src, 0, None)
        w, h = Quartz.CGImageGetWidth(img), Quartz.CGImageGetHeight(img)
        req = Vision.VNRecognizeTextRequest.alloc().init()
        req.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
        # 关掉自动纠错：纠错会把真实的拼写错误“改对”，QC 就查不出来了
        req.setUsesLanguageCorrection_(False)
        req.setRecognitionLanguages_(list(languages))
        handler = Vision.VNImageRequestHandler.alloc().initWithCGImage_options_(img, None)
        ok, err = handler.performRequests_error_([req], None)
        if not ok:
            hint = SANDBOX_HINT if os.environ.get("CODEX_SANDBOX") or err is None else ""
            raise RuntimeError(f"文字识别失败：{path}：{err}{hint}")
        out = []
        for r in req.results() or []:
            cand = r.topCandidates_(1)[0]
            bb = r.boundingBox()
            x0 = bb.origin.x * w
            y0 = (1 - bb.origin.y - bb.size.height) * h
            box = (round(x0), round(y0), round(x0 + bb.size.width * w), round(y0 + bb.size.height * h))
            out.append(OcrLine(text=str(cand.string()), box=box, conf=round(float(cand.confidence()), 2)))
        return out

    return recognize


def recognize_frames(
    frames: Sequence[Path],
    fps: float,
    recognizer: Recognizer,
    cache: Path | None = None,
    progress: Callable[[int, int], None] | None = None,
    engine: str = "",
) -> list[Frame]:
    """逐帧识别；cache 的帧数、fps、识别引擎都一致时直接读缓存，部分缓存则接着识别。每 50 帧原子写一次部分结果。"""
    done: dict[int, Frame] = {}
    total = len(frames)
    if cache is not None and cache.exists():
        try:
            raw = json.loads(cache.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and (raw.get("fps"), raw.get("total"), raw.get("engine", "")) == (
                fps,
                total,
                engine,
            ):
                done = {f.index: f for f in _decode_frames(raw["frames"])}
                if len(done) == total:
                    return [done[i] for i in range(total)]
            elif isinstance(raw, list) and len(raw) == total:
                # 兼容旧格式（纯列表）：fps 未知，只按帧数匹配
                return _decode_frames(raw)
        except (json.JSONDecodeError, KeyError, TypeError) as e:
            log.warning("OCR 缓存损坏，重新识别：%s", e)
            done = {}

    todo = [i for i in range(total) if i not in done]
    workers = max(1, getattr(recognizer, "parallel", 1))

    def one(i: int) -> Frame:
        return Frame(index=i, t_ms=round(i * 1000 / fps), lines=tuple(recognizer(frames[i])))

    def save() -> None:
        if cache is not None:
            save_frames([done[i] for i in sorted(done)], cache, fps=fps, total=total, engine=engine)

    count = total - len(todo)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        run = pool.map if workers > 1 else map
        for start in range(0, len(todo), SAVE_EVERY):
            try:
                for f in run(one, todo[start : start + SAVE_EVERY]):
                    done[f.index] = f
                    count += 1
                    if progress:
                        progress(count, total)
            finally:
                save()
    save()
    return [done[i] for i in range(total)]


def _decode_frames(frame_list: list) -> list[Frame]:
    return [
        Frame(
            index=int(f["index"]),
            t_ms=int(f["t_ms"]),
            lines=tuple(
                OcrLine(text=ln["text"], box=tuple(int(v) for v in ln["box"]), conf=float(ln.get("conf", 1)))
                for ln in f["lines"]
            ),
        )
        for f in frame_list
    ]


def save_frames(
    frames: Sequence[Frame], path: Path, fps: float | None = None, total: int | None = None, engine: str = ""
) -> None:
    """把识别结果写到 path。fps、total、识别引擎写入元数据，用于 recognize_frames 的断点续传判断。"""
    frame_list = [
        {
            "index": f.index,
            "t_ms": f.t_ms,
            "lines": [{"text": ln.text, "box": list(ln.box), "conf": ln.conf} for ln in f.lines],
        }
        for f in frames
    ]
    data = {
        "fps": fps,
        "total": total if total is not None else len(frames),
        "engine": engine,
        "frames": frame_list,
    }
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def load_frames(path: Path) -> list[Frame]:
    """读取缓存文件，兼容旧格式（纯列表）和新格式（带 fps/total 元数据的字典）。"""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        return _decode_frames(raw)
    return _decode_frames(raw["frames"])
