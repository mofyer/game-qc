"""看图审校：把有代表性的画面交给在线模型看，查只看文字查不出来的显示问题（遮挡、超框、截断、美术字、排版）。

挑画面：画面上的文字和上一个选中画面相比变化明显时算新画面，每段优先取静止的帧（文字和前后帧一样，
不是界面正在滑入、淡入的过渡帧），再取文字多的。
每张图附上文字识别按行读出的文字和位置。模型会把看不清的小字“读”成通顺但字面不同的句子，
所以要求它不猜文字内容；它指认的行必须在识别结果里，
红框和条目文字都用识别结果。
模型只看一帧，分不清动画过程：说文字被截断，而几秒内同一位置显示过包含它的完整文字、或者同样的字
换了位置（界面在滑动）的，是动画造成的，不列出。美术字按定义是图片里的字还是中文，报告的文字里没有中文的
（比如说美术字拼错）超出了它能看准的范围，不列出。
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any

from gameqc import categories as C
from gameqc.categories import default_severity
from gameqc.chat import Chat, ReplyCache, image_part, parse_reply
from gameqc.models import Box, Frame, FrameSize, Issue, TextGroup, area, intersection_area
from gameqc.report import fmt_time
from gameqc.rules.common import ui_position
from gameqc.texts import letters, norm

# 画面文字和上一个选中画面的重合度低于这个值，算新画面
NEW_SCREEN_BELOW = 0.6
MAX_SCREENS = 80
SCREENS_PER_REQUEST = 3
METHOD = "大模型看图"
# 截断条目前后这么久之内，同一位置显示过完整文字，就当作动画过程
TRANSIENT_MS = 4000
# 判断“同一位置”时，框向左右各放宽几倍字高、上下各放宽一倍字高（界面滑入时文字会平移）
SAME_PLACE_PAD = 4
# 同样的字位置变了超过字高的这个比例，算在移动
MOVED_SHARE = 0.5
_CJK = re.compile(r"[\u4e00-\u9fff]")
# 条目的红框和某段文字重叠超过框面积的这个比例，就算这段文字的问题（和规则查出的同一段同类问题合并）
OWNER_SHARE = 0.5

TYPES = {
    "UI 重叠": C.UI_OVERLAP,
    "文本超框": C.OVERFLOW,
    "文本截断": C.TRUNCATED,
    "美术字": C.ART_TEXT,
    "排版问题": C.UI_DISPLAY,
    "译文缺失": C.UNTRANSLATED,
}

SYSTEM = """你是资深游戏本地化 QC。下面是游戏录屏里的几张截图，每张标了编号和时间，并附有文字识别按行读出的屏幕文字和像素位置（左上角为原点，按发给你的图片尺寸）。
只检查画面显示问题，类型只能是：UI 重叠、文本超框、文本截断、美术字、排版问题、译文缺失。
- UI 重叠：文字被立绘、图标、特效、引导气泡、手指等元素盖住，或两段文字叠在一起；对话气泡、提示框、弹窗的边框压住或贴住和它同一层、没有变暗的文字、数字、按钮（比如顶部或角落 HUD 上的进度、计数），哪怕只压住一点也要报。
- 文本超框：文字超出了它所在的框、按钮或底板。
- 文本截断：文字在框边被裁掉，或显示不全（开头、结尾少字，被省略号截掉）。
- 美术字：画进图片里的文字（标题、按钮图案、贴图）还是中文或没有本地化。
- 排版问题：对齐明显错乱、字号明显不协调、行距挤在一起、文字和底板错位。
- 译文缺失：画面上仍有中文（美术字除外）。
要求：
- 只报告你在图上确实看到的问题。文字太小看不清时不要猜它写的是什么，也不要报告语言问题（语法、拼写、措辞另有人查）。
- line 填问题所在那一行的识别编号（如 "L3"）；问题不在任何识别行上（比如美术字、图标）就填 null，并在 box 里给出大致像素位置。
- 截图可能正好截在动画过程中：界面正在滑入、淡入、镜头在移动时文字被画面边缘裁掉或半透明，列表滚动时边上的行被裁掉，都是正常的，不报。
- 对话框、弹窗、新手引导出现时，背后的界面整体变暗或变模糊（遮罩），表示背后暂时不用看，被它们盖住是正常的，不报。
- 战斗画面里的飘字、伤害数字、技能名、血条叠在角色或特效上是正常表现，不报；分数栏、图标这类非文字元素的样式也不报。
- 同一个问题在几张图里都出现，只在第一张报一次。
输出一个 JSON 数组，每个问题一项：{"image": 图编号, "type": "类型", "line": "L编号" 或 null, "box": [x0, y0, x1, y1] 或 null, "text": "美术字照图上写，其他留空", "reason": "用中文说明看到了什么", "fix": "建议怎么改"}。
没有问题就输出 []。只输出 JSON，不要别的文字。"""


def _signature(frame: Frame) -> frozenset[str]:
    return frozenset(norm(ln.text) for ln in frame.lines if letters(ln.text) >= 3)


def _overlap(a: frozenset[str], b: frozenset[str]) -> float:
    return len(a & b) / len(a | b) if a | b else 1.0


def key_frames(frames: Sequence[Frame], max_screens: int = MAX_SCREENS) -> list[Frame]:
    """每段画面取一帧：先看静止程度（文字和前后帧相同），再看文字多少；没有文字的帧不送。超过上限时均匀抽。"""
    sigs = [_signature(f) for f in frames]

    def settled(k: int) -> int:
        return sum(1 for j in (k - 1, k + 1) if 0 <= j < len(sigs) and sigs[j] == sigs[k])

    segments: list[list[int]] = []
    anchor: frozenset[str] | None = None
    for k, sig in enumerate(sigs):
        if not sig:
            continue
        if anchor is not None and _overlap(sig, anchor) >= NEW_SCREEN_BELOW:
            segments[-1].append(k)
            continue
        segments.append([k])
        anchor = sig
    picks = [frames[max(seg, key=lambda k: (settled(k), len(sigs[k]), -k))] for seg in segments]
    if len(picks) <= max_screens:
        return picks
    step = len(picks) / max_screens
    return [picks[int(i * step)] for i in range(max_screens)]


def build_messages(
    batch: Sequence[Frame], frame_path: Callable[[int], Path]
) -> tuple[list[dict[str, Any]], list[float]]:
    """返回消息和每张图的缩放比例。识别位置按发出去的图片尺寸换算。"""
    parts: list[dict[str, Any]] = []
    scales: list[float] = []
    for n, f in enumerate(batch, 1):
        image, scale = image_part(frame_path(f.index))
        lines = [
            f"  L{k} ({', '.join(str(round(v * scale)) for v in ln.box)}) {ln.text}"
            for k, ln in enumerate(f.lines, 1)
        ]
        head = f"[图 {n}] 时间 {fmt_time(f.t_ms)}，文字识别结果：\n" + (
            "\n".join(lines) or "  （没有识别出文字）"
        )
        parts += [{"type": "text", "text": head}, image]
        scales.append(scale)
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": parts}], scales


def _box(value: Any, scale: float, size: FrameSize) -> Box | None:
    if not (isinstance(value, list) and len(value) == 4):
        return None
    try:
        x0, y0, x1, y1 = (round(float(v) / scale) for v in value)
    except (TypeError, ValueError):
        return None
    x0, x1 = sorted((max(0, min(size.width, x0)), max(0, min(size.width, x1))))
    y0, y1 = sorted((max(0, min(size.height, y0)), max(0, min(size.height, y1))))
    return (x0, y0, x1, y1) if x1 > x0 and y1 > y0 else None


def _line(frame: Frame, ref: str) -> int | None:
    """ "L3" → 第 3 行的下标；编号不存在返回 None。"""
    try:
        k = int(ref.strip().upper().lstrip("L"))
    except ValueError:
        return None
    return k - 1 if 1 <= k <= len(frame.lines) else None


def to_issues(
    items: Sequence[Mapping[str, Any]], batch: Sequence[Frame], scales: Sequence[float], size: FrameSize
) -> list[Issue]:
    out = []
    for it in items:
        try:
            idx = int(it.get("image", 0))
        except (TypeError, ValueError):
            continue
        cat = TYPES.get(str(it.get("type", "")).strip())
        reason = str(it.get("reason", "")).strip()
        if not (1 <= idx <= len(batch)) or cat is None or not reason:
            continue
        frame = batch[idx - 1]
        ref = it.get("line")
        if ref:
            k = _line(frame, str(ref))
            if k is None:
                continue  # 指认了不存在的行：模型编的
            box: Box | None = frame.lines[k].box
            text = frame.lines[k].text
        else:
            box = _box(it.get("box"), scales[idx - 1], size)
            text = str(it.get("text", "")).strip() or "（画面元素）"
        if cat == C.ART_TEXT and not _CJK.search(text):
            continue  # 美术字只查还是中文的
        out.append(
            Issue(
                category=cat,
                severity=default_severity(cat),
                text=text,
                reason=reason,
                fix=str(it.get("fix", "")).strip(),
                times_ms=(frame.t_ms,),
                frame=frame.index,
                boxes=(box,) if box else (),
                ui=ui_position(box, size) if box else "",
                method=METHOD,
            )
        )
    return out


def _moved(a: Box, b: Box, height: int) -> bool:
    return max(abs(a[0] - b[0]), abs(a[1] - b[1])) >= MOVED_SHARE * height


def _animating_nearby(issue: Issue, frames: Sequence[Frame]) -> bool:
    """同一位置前后几秒内，显示过包含这行字、而且更长的文字，或者同样的字换了位置。"""
    key = norm(issue.text)
    if not key or issue.frame is None or not issue.boxes:
        return False
    x0, y0, x1, y1 = issue.boxes[0]
    pad = max(1, y1 - y0)
    region = (x0 - SAME_PLACE_PAD * pad, y0 - pad, x1 + SAME_PLACE_PAD * pad, y1 + pad)
    t = issue.times_ms[0]
    return any(
        intersection_area(ln.box, region) > 0
        and (
            (len(n := norm(ln.text)) > len(key) and key in n)
            or (n == key and _moved(ln.box, issue.boxes[0], pad))
        )
        for f in frames
        if f.index != issue.frame and abs(f.t_ms - t) <= TRANSIENT_MS
        for ln in f.lines
    )


def drop_transient(issues: Sequence[Issue], frames: Sequence[Frame]) -> tuple[list[Issue], int]:
    """去掉动画过程造成的截断条目，返回留下的条目和去掉的条数。"""
    kept = [i for i in issues if not (i.category == C.TRUNCATED and _animating_nearby(i, frames))]
    return kept, len(issues) - len(kept)


def attach_groups(issues: Sequence[Issue], groups: Sequence[TextGroup]) -> list[Issue]:
    """条目落在某段文字上时记下是哪段：条目文字换成整段文字，和规则查出的同一段同类问题合并成一行。"""
    out = []
    for issue in issues:
        owner = None
        if issue.frame is not None and issue.boxes:
            box = issue.boxes[0]
            overlap, best = max(
                (
                    (intersection_area(b.box, box), g)
                    for g in groups
                    for b in g.blocks
                    if b.frame == issue.frame
                ),
                default=(0, None),
                key=lambda x: x[0],
            )
            if best is not None and overlap >= OWNER_SHARE * area(box):
                owner = best
        out.append(replace(issue, group=owner.gid, text=owner.text) if owner else issue)
    return out


def review_screens(
    frames: Sequence[Frame],
    frame_path: Callable[[int], Path],
    size: FrameSize,
    chat: Chat,
    cache: Path | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> tuple[list[Issue], list[str]]:
    """把关键画面分批交给模型看。每批都出错直接抛出第一个错误；部分出错保留其余结果并写进说明。"""
    screens = key_frames(frames)
    batches = [screens[i : i + SCREENS_PER_REQUEST] for i in range(0, len(screens), SCREENS_PER_REQUEST)]
    store = ReplyCache(cache)

    def one(batch: Sequence[Frame]) -> list[Issue] | RuntimeError | None:
        messages, scales = build_messages(batch, frame_path)
        key = ReplyCache.key(chat.name, messages)
        reply = store.get(key)
        items = parse_reply(reply) if reply is not None else None
        if items is None:
            try:
                reply = chat.complete(messages)
            except RuntimeError as e:
                return e
            items = parse_reply(reply)
            if items is None:
                return None
            store.put(key, reply)
        return to_issues(items, batch, scales, size)

    issues: list[Issue] = []
    errors: list[tuple[int, RuntimeError]] = []
    unparsed = 0
    with ThreadPoolExecutor(max_workers=max(1, getattr(chat, "parallel", 1))) as pool:
        for n, outcome in enumerate(pool.map(one, batches), 1):
            if isinstance(outcome, RuntimeError):
                errors.append((n, outcome))
            elif outcome is None:
                unparsed += 1
            else:
                issues += outcome
            if progress:
                progress(n, len(batches))
    if batches and len(errors) == len(batches):
        raise errors[0][1]
    issues, transient = drop_transient(issues, frames)
    notes = [
        f"从 {len(frames)} 帧里挑出 {len(screens)} 个画面交给大模型 {chat.name} 看，分 {len(batches)} 批。"
    ]
    if transient:
        notes.append(f"有 {transient} 条截断在几秒内同一位置显示过完整文字或在移动，是动画过程，没有列出。")
    for n, e in errors:
        notes.append(f"第 {n} 批出错（{e}），这批画面没有看。")
    if unparsed:
        notes.append(f"有 {unparsed} 批回复解析不了，这几批画面没有结果。")
    return issues, notes
