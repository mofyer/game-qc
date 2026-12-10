"""换行错误：单词被拆到两行、标点或单个字母单独成行。

看的是代表帧里同一段文字的各行。被拆开那半截如果太小没识别出来（例如 Exploratio / n / Path 里的 n），
就看上下两行之间是否留着一行的空隙，再看补一两个字母能否成词。
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from gameqc import categories as C
from gameqc.models import Box, Issue, OcrLine, TextGroup, height
from gameqc.rules.common import RuleContext, group_issue
from gameqc.texts import is_stable
from gameqc.wordlist import Dictionary

LAST_WORD = re.compile(r"([A-Za-z]+)$")
FIRST_WORD = re.compile(r"^([A-Za-z]+)")
LEADING_PUNCT = re.compile(r"^[,.;:!?)\]」』]")
MIN_FRAGMENT = 4


@dataclass(frozen=True)
class Break:
    fragment: str
    word: str
    detail: str
    boxes: tuple[Box, ...]


def _strip(text: str) -> str:
    return re.sub(r"^[^A-Za-z0-9(\[\"'“]+", "", text.strip())


def _broken_word(a: OcrLine, b: OcrLine, dictionary: Dictionary) -> Break | None:
    ma, mb = LAST_WORD.search(_strip(a.text)), FIRST_WORD.search(_strip(b.text))
    if not ma:
        return None
    left = ma.group(1)
    if len(left) < 2 or left in dictionary:
        return None
    if mb and (left + mb.group(1)) in dictionary:
        word = (left + mb.group(1)).lower()
        return Break(left, word, f"`{word}` 被拆成 `{left}` 和 `{mb.group(1)}` 两行", (a.box, b.box))
    # 用两行里较矮的那行算行高：带图标的那行框会偏高，按它算会把一行的空隙算小
    h = min(height(a.box), height(b.box))
    gap = b.box[1] - a.box[3]
    if len(left) >= MIN_FRAGMENT and gap >= 0.6 * h:
        done = dictionary.completions(left)
        if done:
            word = done[0]
            missing = word[len(left) :]
            return Break(
                left,
                word,
                f"`{word}` 在 `{left}` 后断行，`{missing}` 被挤到下一行（下一行太小，识别不到）",
                (a.box, b.box),
            )
    return None


def _orphan(b: OcrLine) -> str:
    t = b.text.strip()
    if LEADING_PUNCT.match(t):
        return f"标点 `{t[0]}` 出现在行首"
    if len(t) == 1 and t.isalpha() and t not in "aAI":
        return f"字母 `{t}` 单独成行"
    return ""


def find_breaks(group: TextGroup, dictionary: Dictionary) -> list[Break]:
    lines = group.block.lines
    out = []
    for a, b in zip(lines, lines[1:], strict=False):
        br = _broken_word(a, b, dictionary)
        if br:
            out.append(br)
        orphan = _orphan(b)
        if orphan:
            out.append(Break(b.text.strip(), "", orphan, (a.box, b.box)))
    return out


def split_fragments(group: TextGroup, dictionary: Dictionary) -> set[str]:
    """被换行拆开的半截词：拼写检查跳过它们，免得同一处报两次。"""
    return {br.fragment for br in find_breaks(group, dictionary)}


def check_line_breaks(groups: Sequence[TextGroup], ctx: RuleContext) -> list[Issue]:
    out = []
    for g in groups:
        breaks = [br for br in find_breaks(g, ctx.dictionary) if is_stable(g, br.fragment)]
        if not breaks:
            continue
        shown = " / ".join(ln.text.strip() for ln in g.block.lines)
        fixes = [f"按整词换行，保持 `{br.word}` 完整" for br in breaks if br.word]
        out.append(
            group_issue(
                g,
                ctx,
                C.LINE_BREAK,
                text=shown,
                reason="；".join(br.detail for br in breaks) + "。",
                fix="；".join(fixes) or "调整换行位置，避免标点或单个字母单独成行。",
                boxes=tuple(bx for br in breaks for bx in br.boxes),
            )
        )
    return out
