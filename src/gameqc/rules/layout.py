"""显示类问题：文字被遮挡、被别的文字盖住、贴着屏幕边缘被裁、句首句尾缺了半个词。

只看文字识别结果，不看图像本身，所以只能抓到“文字少了一块”这类迹象；
图标压图标、颜色对比之类看不出来，报告里会写明。
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher

from gameqc import categories as C
from gameqc.categories import default_severity
from gameqc.models import Box, Frame, Issue, OcrLine, TextGroup, area, height, intersection_area, union
from gameqc.rules.common import RuleContext, group_issue, readable, ui_position
from gameqc.texts import build_blocks, is_stable, letters, norm

MIN_OCCLUDED_CHARS = 3
MIN_OCCLUDED_FRAMES = 2
EDGE_MARGIN = 0.004
LOOKBACK_MS = 2000


def _hidden_chars(full: str, seen: str) -> int:
    """seen 比 full 少掉、且不在句尾的字符数。只在句尾少字是打字机效果，不算遮挡。"""
    sm = SequenceMatcher(None, full, seen, autojunk=False)
    hidden = 0
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if i2 == len(full):
            continue
        if op == "delete":
            hidden += i2 - i1
        elif op == "replace":
            hidden += max(0, (i2 - i1) - (j2 - j1))
    return hidden


def _matching_line(ref: OcrLine, lines: Sequence[OcrLine]) -> OcrLine | None:
    h = height(ref.box)
    cy = (ref.box[1] + ref.box[3]) / 2
    cands = [
        ln
        for ln in lines
        if abs((ln.box[1] + ln.box[3]) / 2 - cy) <= 0.5 * h and intersection_area(ln.box, ref.box)
    ]
    return min(cands, key=lambda ln: abs(ln.box[0] - ref.box[0]), default=None)


@dataclass(frozen=True)
class _Hit:
    frame: int
    t_ms: int
    ref: OcrLine
    seen: OcrLine
    hidden: int
    group: TextGroup


def _occluded(ref: OcrLine, seen: OcrLine) -> int:
    """seen 这一行被挡掉的字数；不像被挡就返回 0。

    两种证据：开头或中间少了至少 3 个字；或者开头少了 2 个字、同时识别框整体右移了大半个字高
    （左边那截被盖住，识别不到，框就从被挡处开始）。
    """
    full, s = norm(ref.text), norm(seen.text)
    if letters(ref.text) < 5 or not s or s == full:
        return 0
    # 看到的字必须几乎都是完整那行里的字：滚动列表里同一高度换成另一行、状态栏数字在变，都不算遮挡
    kept = sum(b.size for b in SequenceMatcher(None, full, s, autojunk=False).get_matching_blocks())
    if kept < 0.8 * len(s):
        return 0
    hidden = _hidden_chars(full, s)
    if hidden >= MIN_OCCLUDED_CHARS:
        return hidden
    shifted = seen.box[0] - ref.box[0] >= 0.6 * height(ref.box)
    return hidden if hidden >= 2 and shifted and full.endswith(s) else 0


def _occlusion_hits(groups: Sequence[TextGroup], ctx: RuleContext) -> list[_Hit]:
    hits = []
    for g in groups:
        for blk in g.blocks:
            found = []
            for ref in g.block.lines:
                if not readable(ref.text, ctx.dictionary):
                    continue
                seen = _matching_line(ref, blk.lines)
                n = _occluded(ref, seen) if seen else 0
                if n:
                    found.append(_Hit(blk.frame, blk.t_ms, ref, seen, n, g))
            if found:
                hits.append(max(found, key=lambda h: h.hidden))
    return hits


def _cluster(hits: Sequence[_Hit]) -> list[list[_Hit]]:
    """按位置聚类：同一块区域反复被挡（例如对话框左边每次都被立绘的手挡住），合成一条。"""
    clusters: list[tuple[Box, list[_Hit]]] = []
    for h in sorted(hits, key=lambda x: x.t_ms):
        pad = height(h.ref.box)
        grown = (h.ref.box[0] - pad, h.ref.box[1] - pad, h.ref.box[2] + pad, h.ref.box[3] + pad)
        idx = next((i for i, (box, _) in enumerate(clusters) if intersection_area(box, grown)), None)
        if idx is None:
            clusters.append((h.ref.box, [h]))
        else:
            box, members = clusters[idx]
            clusters[idx] = (union([box, h.ref.box]), [*members, h])
    return [members for _, members in clusters]


def check_occlusion(groups: Sequence[TextGroup], ctx: RuleContext) -> list[Issue]:
    """文字在一些帧里缺了开头或中间几个字：有东西盖在文字上（例如立绘的手）。"""
    out = []
    for members in _cluster(_occlusion_hits(groups, ctx)):
        frames = {h.frame for h in members}
        if len(frames) < MIN_OCCLUDED_FRAMES:
            continue
        best = max(members, key=lambda h: h.hidden)
        n_lines = len({h.group.gid for h in members})
        times = tuple(sorted({h.t_ms for h in members}))
        out.append(
            Issue(
                category=C.UI_OVERLAP,
                severity=default_severity(C.UI_OVERLAP),
                text=best.group.text,
                reason=(
                    f"这块区域的文字在 {len(frames)} 帧里有一部分看不到（涉及 {n_lines} 段文字）。"
                    f"例如完整应为 `{best.ref.text.strip()}`，被挡时只剩 `{best.seen.text.strip()}`。"
                    "说明有别的画面元素（立绘、特效、图标）盖在文字上。"
                ),
                fix="调整层级让文字在最上层，或加大文本区边距，避开遮挡物的活动范围。",
                times_ms=times,
                frame=best.frame,
                boxes=(best.ref.box,),
                ui=ui_position(best.ref.box, ctx.size),
            )
        )
    return out


def _similar(a: str, b: str, ratio: float) -> bool:
    return SequenceMatcher(None, norm(a), norm(b), autojunk=False).ratio() >= ratio


def _present(line: OcrLine, lines: Sequence[OcrLine], same_place: bool = False) -> bool:
    h = height(line.box)
    for other in lines:
        if not _similar(line.text, other.text, 0.7):
            continue
        if same_place:
            if abs(other.box[0] - line.box[0]) <= 0.5 * h and abs(other.box[1] - line.box[1]) <= 0.5 * h:
                return True
        elif intersection_area(other.box, line.box):
            return True
    return False


def _covering(
    prev: Frame,
    cur: Frame,
    nxt: Frame,
    earlier: Sequence[Frame],
    ctx: RuleContext,
) -> list[tuple[OcrLine, OcrLine]]:
    """prev 里有、cur 里被别的字占了位置的行。earlier 是 cur 之前一小段时间的帧：
    “新”出现的字如果在那里出现过，是提示消失后原来的字又露出来，不是盖住。"""
    found = []
    for blk in build_blocks(prev):
        if len(blk.lines) < 2:
            continue
        for gone in blk.lines:
            if letters(gone.text) < 3 or not readable(gone.text, ctx.dictionary) or _present(gone, cur.lines):
                continue
            # 同一段里别的行还在原位：弹窗没关，只是这一行被盖住了
            others = [ln for ln in blk.lines if ln is not gone]
            if not any(_present(o, cur.lines, same_place=True) for o in others):
                continue
            for new in cur.lines:
                if letters(new.text) < 3 or not readable(new.text, ctx.dictionary):
                    continue
                if _similar(new.text, gone.text, 0.5) or any(_present(new, f.lines) for f in earlier):
                    continue
                inter = intersection_area(new.box, gone.box)
                if inter < 0.3 * min(area(new.box), area(gone.box)):
                    continue
                # 下一帧还是这样，才不是一闪而过的过渡画面
                if not (_present(new, nxt.lines) and not _present(gone, nxt.lines)):
                    continue
                found.append((gone, new))
    return found


def _recent(frames: Sequence[Frame], i: int) -> list[Frame]:
    """第 i 帧之前 LOOKBACK_MS 内的帧，近的在前。弹窗打开动画那几帧常常什么字都识别不到，要跳过去比。"""
    t = frames[i].t_ms
    return [f for f in reversed(frames[:i]) if t - f.t_ms <= LOOKBACK_MS and f.lines]


def check_covered(frames: Sequence[Frame], ctx: RuleContext) -> list[Issue]:
    """一行字消失、同一位置冒出另一行字，而同一个弹窗里的其他行都还在：新出现的提示盖住了原来的字。"""
    out: dict[tuple[str, str], Issue] = {}
    for i in range(1, len(frames) - 1):
        recent = _recent(frames, i)
        pairs = next(
            (p for prev in recent if (p := _covering(prev, frames[i], frames[i + 1], recent, ctx))),
            [],
        )
        for gone, new in pairs:
            key = (norm(gone.text), norm(new.text))
            if key in out:
                continue
            out[key] = Issue(
                category=C.UI_OVERLAP,
                severity=default_severity(C.UI_OVERLAP),
                text=f"{new.text.strip()}（盖住了 {gone.text.strip()}）",
                reason=f"`{new.text.strip()}` 出现时正好压在 `{gone.text.strip()}` 上，"
                "同一处的其他文字都还在，说明是新出现的提示把原来的字盖住了。",
                fix="提示条避开弹窗区域显示，或弹窗打开期间延后显示提示。",
                times_ms=(frames[i].t_ms,),
                frame=frames[i].index,
                boxes=(new.box, gone.box),
                ui=ui_position(new.box, ctx.size),
            )
    return list(out.values())


def check_text_overlap(frames: Sequence[Frame], ctx: RuleContext) -> list[Issue]:
    """同一帧里两行字的框叠在一起，连续两帧以上。"""
    seen: dict[tuple[str, str], list[tuple[Frame, Box, Box]]] = {}
    for f in frames:
        lines = [ln for ln in f.lines if letters(ln.text) >= 3 and readable(ln.text, ctx.dictionary)]
        for i, a in enumerate(lines):
            for b in lines[i + 1 :]:
                na, nb = norm(a.text), norm(b.text)
                if na in nb or nb in na:
                    continue  # 同一段字被识别了两次，不是两段字叠在一起
                # 段落里上下两行的框本来就会挨着，要叠住一半以上才算
                inter = intersection_area(a.box, b.box)
                if inter >= 0.5 * min(area(a.box), area(b.box)):
                    key = tuple(sorted((a.text.strip(), b.text.strip())))
                    seen.setdefault(key, []).append((f, a.box, b.box))
    out = []
    for (ta, tb), hits in seen.items():
        if len(hits) < 2:
            continue
        f, ba, bb = hits[0]
        out.append(
            Issue(
                category=C.UI_OVERLAP,
                severity=default_severity(C.UI_OVERLAP),
                text=f"{ta} ｜ {tb}",
                reason=f"`{ta}` 和 `{tb}` 两段文字叠在同一个位置。",
                fix="调整两处文字的位置或显示时机，避免重叠。",
                times_ms=tuple(h[0].t_ms for h in hits),
                frame=f.index,
                boxes=(ba, bb),
                ui=ui_position(ba, ctx.size),
            )
        )
    return out


def _touches_edge(box: Box, ctx: RuleContext) -> bool:
    mx, my = ctx.size.width * EDGE_MARGIN, ctx.size.height * EDGE_MARGIN
    return box[0] <= mx or box[1] <= my or box[2] >= ctx.size.width - mx or box[3] >= ctx.size.height - my


def check_edges(groups: Sequence[TextGroup], ctx: RuleContext) -> list[Issue]:
    """文字贴着屏幕边缘：多半是超出了屏幕被裁掉。"""
    out = []
    for g in groups:
        lines = [ln for ln in g.block.lines if letters(ln.text) >= 4 and _touches_edge(ln.box, ctx)]
        if not lines:
            continue
        share = sum(1 for b in g.blocks if any(_touches_edge(ln.box, ctx) for ln in b.lines)) / len(g.blocks)
        if share < 0.5:
            continue
        out.append(
            group_issue(
                g,
                ctx,
                C.TRUNCATED,
                boxes=tuple(ln.box for ln in lines),
                reason="文字紧贴屏幕边缘，可能有一部分跑出屏幕被裁掉了。请看截图确认是否完整。",
                fix="缩短译文或调整文本框位置，给屏幕边缘留出安全边距。",
            )
        )
    return out


FIRST_TOKEN = re.compile(r"^([a-z]{2,})\b")
LAST_TOKEN = re.compile(r"\b([A-Za-z]{3,})$")
_VOCAB_WORD = re.compile(r"[A-Za-z]+")


def _vocabulary(groups: Sequence[TextGroup]) -> tuple[frozenset[str], frozenset[str]]:
    """全片出现过的词（小写），以及在句子中间出现过的词。"""
    every, inner = set(), set()
    for g in groups:
        words = [w.lower() for w in _VOCAB_WORD.findall(g.text)]
        every.update(words)
        inner.update(words[1:])
    return frozenset(every), frozenset(inner)


def _cut_start(token: str, ctx: RuleContext, vocab: tuple[frozenset[str], frozenset[str]]) -> bool:
    """token 像是某个词的后半截（前面几个字母被裁掉了）。

    不是词：词典里有词以它结尾就算。是词典里的词（系统词典收了很多生僻词，比如 `loy`）：要它在全片句子中间
    从没出现过，而补上开头几个字母后是全片别处出现过的词（`deploy`），才算。"""
    t = token.lower()
    if token not in ctx.dictionary:
        return any(w.endswith(t) and 0 < len(w) - len(t) <= 4 for w in ctx.dictionary.words)
    every, inner = vocab
    if t in inner:
        return False
    return any(w.endswith(t) and 0 < len(w) - len(t) <= 4 and w in ctx.dictionary for w in every)


def check_cut_words(groups: Sequence[TextGroup], ctx: RuleContext) -> list[Issue]:
    """整句的开头或结尾是半个词，而且多数帧都这样：文字被文本框裁掉了。"""
    vocab = _vocabulary(groups)
    out = []
    for g in groups:
        text = g.text.strip()
        if len(text.split()) < 3 or not readable(text, ctx.dictionary):
            continue
        problems, frags = [], []
        m = FIRST_TOKEN.match(text)
        if m and is_stable(g, m.group(1)) and _cut_start(m.group(1), ctx, vocab):
            problems.append(f"开头 `{m.group(1)}` 是半个词，前面的字母被裁掉了")
            frags.append(m.group(1))
        m = LAST_TOKEN.search(text)
        if m and m.group(1) not in ctx.dictionary and is_stable(g, m.group(1)):
            done = ctx.dictionary.completions(m.group(1))
            if done:
                problems.append(f"结尾 `{m.group(1)}` 是半个词（可能是 {'、'.join(done[:3])}）")
                frags.append(m.group(1))
        if problems:
            out.append(
                group_issue(
                    g,
                    ctx,
                    C.TRUNCATED,
                    fragment=frags[0],
                    reason="；".join(problems) + "，文字没有完整显示。",
                    fix="加宽文本框或缩短译文，确保整句完整显示。",
                )
            )
    return out


def check_all(groups: Sequence[TextGroup], frames: Sequence[Frame], ctx: RuleContext) -> list[Issue]:
    return (
        check_occlusion(groups, ctx)
        + check_covered(frames, ctx)
        + check_text_overlap(frames, ctx)
        + check_edges(groups, ctx)
        + check_cut_words(groups, ctx)
    )
