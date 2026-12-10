"""把每帧识别出的行拼成“段”，再跨帧合并成“同一段文字”。

所有距离阈值都按行高算，不写死像素，换分辨率不用改。
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Sequence
from difflib import SequenceMatcher

from gameqc.models import Block, Box, Frame, OcrLine, TextGroup, height, intersection_area, union

# 同一段文字前后两次出现之间允许的最大间隔：超过就当成新出现，避免把隔很久的同位置新台词并进来
SIMILAR_WINDOW_MS = 15_000
SIMILAR_RATIO = 0.8
MIN_AFFIX_CHARS = 8


def norm(text: str) -> str:
    """比较用的文本：小写，只留字母数字和汉字，其余折成一个空格。"""
    return re.sub(r"[^0-9a-z一-鿿]+", " ", text.lower()).strip()


def letters(text: str) -> int:
    return len(re.findall(r"[A-Za-z一-鿿]", text))


def _same_row(a: OcrLine, b: OcrLine) -> bool:
    h = max(height(a.box), height(b.box))
    gap = b.box[0] - a.box[2]
    return (
        abs(a.box[1] - b.box[1]) <= 0.3 * h
        and abs(a.box[3] - b.box[3]) <= 0.3 * h
        and -0.2 * h <= gap <= 1.0 * h
    )


def _merge_rows(lines: Sequence[OcrLine]) -> list[OcrLine]:
    """同一行被识别成左右两截时拼回去。"""
    out: list[OcrLine] = []
    for line in sorted(lines, key=lambda ln: (ln.box[1], ln.box[0])):
        hit = next((i for i, prev in enumerate(out) if _same_row(prev, line)), None)
        if hit is None:
            out.append(line)
            continue
        prev = out[hit]
        out[hit] = OcrLine(
            text=f"{prev.text.rstrip()} {line.text.lstrip()}",
            box=union([prev.box, line.box]),
            conf=min(prev.conf, line.conf),
        )
    return out


def _continues(a: OcrLine, b: OcrLine) -> bool:
    """b 是否是 a 所在段的下一行。"""
    ha, hb = height(a.box), height(b.box)
    h = max(ha, hb)
    if h / min(ha, hb) > 2.0:
        return False
    gap = b.box[1] - a.box[3]
    if not -0.5 * h <= gap <= 1.0 * h:
        return False
    if min(a.box[2], b.box[2]) - max(a.box[0], b.box[0]) <= 0:
        return False
    left = abs(a.box[0] - b.box[0]) <= 0.8 * h
    center = abs((a.box[0] + a.box[2]) - (b.box[0] + b.box[2])) / 2 <= 0.8 * h
    return left or center


def build_blocks(frame: Frame) -> list[Block]:
    lines = [ln for ln in frame.lines if re.search(r"[0-9A-Za-z一-鿿]", ln.text)]
    rows = sorted(_merge_rows(lines), key=lambda ln: (ln.box[1], ln.box[0]))
    stacks: list[list[OcrLine]] = []
    for line in rows:
        cands = [s for s in stacks if _continues(s[-1], line)]
        if cands:
            best = min(cands, key=lambda s: line.box[1] - s[-1].box[3])
            best.append(line)
        else:
            stacks.append([line])
    return [Block(frame=frame.index, t_ms=frame.t_ms, lines=tuple(s)) for s in stacks]


def _expand(box: Box, by: int) -> Box:
    return (box[0] - by, box[1] - by, box[2] + by, box[3] + by)


def _related(a: str, b: str) -> bool:
    """两个文本是否是同一段文字的不同版本：相似、打字机效果的前缀、被遮住开头后的后缀。"""
    if not a or not b:
        return False
    short, long_ = sorted((a, b), key=len)
    if len(short) >= MIN_AFFIX_CHARS and (long_.startswith(short) or long_.endswith(short)):
        return True
    sm = SequenceMatcher(None, a, b, autojunk=False)
    return (
        sm.real_quick_ratio() >= SIMILAR_RATIO
        and sm.quick_ratio() >= SIMILAR_RATIO
        and (sm.ratio() >= SIMILAR_RATIO)
    )


class _Entry:
    """合并过程中的临时状态（只在本模块内部用，结果转成不可变的 TextGroup）。"""

    def __init__(self, block: Block, n: str) -> None:
        self.blocks = [block]
        self.longest = n
        self.box = block.box
        self.last_ms = block.t_ms

    def add(self, block: Block, n: str) -> None:
        self.blocks.append(block)
        if len(n) > len(self.longest):
            self.longest = n
        self.box = block.box
        self.last_ms = block.t_ms


def _find(entries: list[_Entry], block: Block, n: str) -> _Entry | None:
    h = max(height(ln.box) for ln in block.lines)
    for e in reversed(entries):
        if block.t_ms - e.last_ms > SIMILAR_WINDOW_MS:
            continue
        if not intersection_area(_expand(e.box, h), block.box):
            continue
        if _related(n, e.longest):
            return e
    return None


def _representative(blocks: Sequence[Block]) -> Block:
    """出现次数最多的完整版本：识别噪声每帧不同，多数票能把它们压下去。"""
    longest = max(len(norm(b.text)) for b in blocks)
    full = [b for b in blocks if len(norm(b.text)) >= 0.9 * longest]
    counts = Counter(b.text for b in full)
    best = max(counts.values())
    return next(b for b in full if counts[b.text] == best)


def _absorb_prefixes(entries: list[_Entry]) -> list[_Entry]:
    """打字机效果开头几个字太短，没能并进整句，这里按位置和前缀再并一次。"""
    keep: list[_Entry] = []
    for e in sorted(entries, key=lambda x: -len(x.longest)):
        host = next(
            (
                k
                for k in keep
                if k.longest.startswith(e.longest)
                and intersection_area(_expand(union([b.box for b in k.blocks]), 4), e.blocks[0].box)
                and abs(k.blocks[0].t_ms - e.blocks[-1].t_ms) <= SIMILAR_WINDOW_MS
            ),
            None,
        )
        if host is None:
            keep.append(e)
        else:
            host.blocks.extend(e.blocks)
    return keep


def group_blocks(frames: Iterable[Frame], min_letters: int = 2) -> list[TextGroup]:
    entries: list[_Entry] = []
    exact: dict[str, _Entry] = {}
    for frame in frames:
        for block in build_blocks(frame):
            if letters(block.text) < min_letters:
                continue
            n = norm(block.text)
            entry = exact.get(n)
            if entry is not None and block.t_ms - entry.last_ms > SIMILAR_WINDOW_MS:
                entry = None
            if entry is None:
                entry = _find(entries, block, n)
            if entry is None:
                entry = _Entry(block, n)
                entries.append(entry)
            else:
                entry.add(block, n)
            exact[n] = entry
    merged = _absorb_prefixes(entries)
    ordered = sorted(merged, key=lambda e: min(b.t_ms for b in e.blocks))
    groups = []
    for gid, e in enumerate(ordered):
        blocks = tuple(sorted(e.blocks, key=lambda b: b.t_ms))
        rep = _representative(blocks)
        groups.append(TextGroup(gid=gid, text=rep.text, block=rep, blocks=blocks))
    return groups


def stable_share(group: TextGroup, fragment: str) -> float:
    """片段在这段文字各个完整版本里出现的比例，用来区分真实错误和偶发的识别噪声。"""
    variants = group.full_variants or (group.text,)
    return sum(1 for v in variants if fragment in v) / len(variants)


def is_stable(group: TextGroup, fragment: str, share: float = 0.5) -> bool:
    """片段在多数完整版本里出现；这段文字出现过两帧以上时，片段也至少要出现在两帧里。"""
    seen = sum(1 for b in group.blocks if fragment in b.text)
    return stable_share(group, fragment) >= share and seen >= min(2, len(group.blocks))
