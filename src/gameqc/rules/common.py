"""各条规则共用的上下文和构造问题条目的方法。"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from difflib import SequenceMatcher

from gameqc.categories import default_severity
from gameqc.models import Box, FrameSize, Issue, TextGroup
from gameqc.texts import norm
from gameqc.wordlist import Dictionary

LOW_RES_SHORT_SIDE = 720
# 两段文字相似到这个程度，当作同一句话在不同时刻的显示
SAME_SENTENCE = 0.7
_WORD = re.compile(r"[A-Za-z][A-Za-z']*[A-Za-z]|[A-Za-z]")

_POSITIONS = (
    ("画面左上", "画面上方中间", "画面右上"),
    ("画面左侧", "画面中央", "画面右侧"),
    ("画面左下", "画面下方中间", "画面右下"),
)


@dataclass(frozen=True)
class RuleContext:
    size: FrameSize
    dictionary: Dictionary
    # 术语表：(原文, 译文)
    glossary: tuple[tuple[str, str], ...] = ()
    # 额外允许的缩写和全称对照（会和内置的常见游戏缩写合并）
    abbreviations: tuple[tuple[str, str], ...] = field(default=())

    @property
    def low_res(self) -> bool:
        """短边不到 720 像素的录屏：小字识别容易认混字母，拼写类规则要更保守。"""
        return min(self.size.width, self.size.height) < LOW_RES_SHORT_SIDE


def ui_position(box: Box, size: FrameSize) -> str:
    """按文字在画面里的位置给个大致描述，方便复核时找。"""
    cx = (box[0] + box[2]) / 2 / max(1, size.width)
    cy = (box[1] + box[3]) / 2 / max(1, size.height)
    return _POSITIONS[min(2, max(0, int(cy * 3)))][min(2, max(0, int(cx * 3)))]


def readable(text: str, dictionary: Dictionary, min_share: float = 0.7) -> bool:
    """3 个字母以上的词里，真单词（或首字母大写的名字）占多数：不是识别乱码。"""
    words = [w for w in re.findall(r"[A-Za-z][A-Za-z']*", text) if len(w) >= 3]
    if not words:
        return True
    real = sum(1 for w in words if w in dictionary or w[0].isupper())
    return real / len(words) >= min_share


def word_share(text: str, dictionary: Dictionary) -> float:
    """3 个字母以上的词里，词典里有的占多少（不把大写词当名字放过），用来比较同一句话哪个版本更干净。"""
    words = [w for w in _WORD.findall(text) if len(w) >= 3]
    return sum(1 for w in words if w in dictionary) / len(words) if words else 1.0


def same_sentence(group: TextGroup, groups: Sequence[TextGroup]) -> list[TextGroup]:
    """别的时刻显示的同一句话：被遮挡、识别噪声不同时，同一句话会被分成好几段。"""
    mine = norm(group.text)
    out = []
    for other in groups:
        if other.gid == group.gid:
            continue
        sm = SequenceMatcher(None, mine, norm(other.text), autojunk=False)
        if (
            sm.real_quick_ratio() >= SAME_SENTENCE
            and sm.quick_ratio() >= SAME_SENTENCE
            and sm.ratio() >= SAME_SENTENCE
        ):
            out.append(other)
    return out


def degraded_copy(group: TextGroup, same: Sequence[TextGroup], dictionary: Dictionary) -> bool:
    """同一句话在别处有更干净的版本（真单词更多）：这一版是被挡或认坏了的，里面的错字不算数。"""
    mine = word_share(group.text, dictionary)
    return any(word_share(o.text, dictionary) > mine for o in same)


def boxes_for(group: TextGroup, fragment: str) -> tuple[Box, ...]:
    """代表帧里包含这个片段的行；找不到就用整段的框。"""
    frag = fragment.lower().strip()
    hits = tuple(ln.box for ln in group.block.lines if frag and frag in ln.text.lower())
    return hits or (group.block.box,)


def group_issue(
    group: TextGroup,
    ctx: RuleContext,
    category: str,
    reason: str,
    fix: str = "",
    fragment: str = "",
    text: str | None = None,
    boxes: tuple[Box, ...] | None = None,
    severity: str | None = None,
    method: str = "规则",
    topic: str = "",
) -> Issue:
    bx = boxes if boxes is not None else boxes_for(group, fragment)
    return Issue(
        category=category,
        severity=severity or default_severity(category),
        text=text if text is not None else group.text,
        reason=reason,
        fix=fix,
        times_ms=group.times_ms,
        frame=group.block.frame,
        boxes=bx,
        ui=ui_position(group.block.box, ctx.size),
        method=method,
        group=group.gid,
        topic=topic,
    )
