"""合并重复的问题条目：同一段文字同一类问题只留一行，规则查出的优先于大模型，文字审校优先于看图。"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import replace

from gameqc.models import Issue
from gameqc.texts import norm

VISUAL = "大模型看图"
_METHOD_ORDER = {"规则": 0, "语音识别": 1, "大模型": 2, VISUAL: 3}
_QUOTE = re.compile(r"`([^`]+)`：")


def _alone(issue: Issue) -> tuple | None:
    """看图条目没落在任何文字段上（美术字、图标、“（画面元素）”）时，条目文字不能说明是哪里，
    按文字合并会把不同画面的红框拼到一张截图上；这种按帧和位置各算一条。"""
    if issue.method == VISUAL and issue.group is None:
        return ("v", issue.frame, issue.boxes, issue.category)
    return None


def _key(issue: Issue) -> tuple:
    if issue.topic:
        return ("topic", issue.category, issue.topic)
    if issue.group is not None:
        return ("g", issue.group, issue.category)
    return _alone(issue) or ("t", norm(issue.text), issue.category)


def _combine(a: Issue, b: Issue) -> Issue:
    times = tuple(sorted(set(a.times_ms) | set(b.times_ms)))
    # 按 topic 合并的是同一个毛病在别处又出现，原因不用重复写
    if a.method == b.method and not a.topic and b.reason not in a.reason:
        return replace(
            a, reason=f"{a.reason}；{b.reason}", times_ms=times, boxes=tuple(dict.fromkeys(a.boxes + b.boxes))
        )
    return replace(a, times_ms=times)


def _quote(issue: Issue) -> str | None:
    """大模型条目的说明以 `引用片段`： 开头，取出引用片段。"""
    m = _QUOTE.match(issue.reason)
    return m.group(1) if m else None


def _explained_by_rule(issue: Issue, rules: Iterable[Issue]) -> bool:
    """大模型引用的片段，同一段文字的规则结论里已经点名了（例如规则说 `loy` 是被裁掉的半个词，
    大模型又说 `loy` 拼错）：规则那条已经说清楚，大模型这条不再单列。"""
    quote = _quote(issue)
    if issue.method != "大模型" or issue.group is None or not quote:
        return False
    return any(r.group == issue.group and f"`{quote}`" in r.reason for r in rules)


def merge(issues: Iterable[Issue]) -> list[Issue]:
    issues = list(issues)
    rules = [i for i in issues if i.method == "规则"]
    issues = [i for i in issues if not _explained_by_rule(i, rules)]
    ordered = sorted(issues, key=lambda i: _METHOD_ORDER.get(i.method, 9))
    kept: dict[tuple, Issue] = {}
    for issue in ordered:
        k = _key(issue)
        kept[k] = _combine(kept[k], issue) if k in kept else issue
    # 不同段落里同一句话（例如同一句台词出现两次）同一类问题，再按文本合并一次
    by_text: dict[tuple, Issue] = {}
    for issue in kept.values():
        k = _alone(issue) or (norm(issue.text), issue.category)
        if k in by_text:
            first = by_text[k]
            by_text[k] = replace(first, times_ms=tuple(sorted(set(first.times_ms) | set(issue.times_ms))))
        else:
            by_text[k] = issue
    return sorted(by_text.values(), key=lambda i: (i.first_ms, i.category))
