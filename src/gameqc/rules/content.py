"""逐段文字查的规则：译文缺失、缺少空格、组合语义、标点、拼写。

每条规则只在“多数帧里都这么显示”时才报（见 texts.is_stable），偶发的识别噪声不报。
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import replace

from gameqc import categories as C
from gameqc.models import Issue, TextGroup
from gameqc.rules.common import RuleContext, degraded_copy, group_issue, readable, same_sentence
from gameqc.rules.linebreak import split_fragments
from gameqc.texts import is_stable
from gameqc.wordlist import looks_like_ocr_error

HAN = re.compile(r"[一-鿿]{2,}")
KEY = re.compile(r"\b[A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)+\b|\b[a-z][a-z0-9]*(?:\.[a-z0-9_]+){2,}\b")
PLACEHOLDER = re.compile(
    r"\{\d*\}|\{[A-Za-z_][A-Za-z0-9_]*\}|%(?:\d\$)?[sdif](?![a-z])|</?color[^>]*>|</?[bi]>|\\n|\[/?[a-z]+\]"
)

GLUED_SIGN = re.compile(r"[A-Za-z]{2,}[+＋](?=\d)")
GLUED_COMMA = re.compile(r"[A-Za-z]{2,}[,;](?=[A-Za-z])")
GLUED_STOP = re.compile(r"[a-z]{2,}[.!?:](?=[A-Z][a-z])")
CAMEL = re.compile(r"\b([A-Z]?[a-z]{2,})([A-Z][a-z]{2,})\b")

OPTIONAL_PLURAL = re.compile(r"\b[A-Za-z]+\((?:s|es)\)")
ONE_PLURAL = re.compile(r"\b1\s+([A-Za-z]+s)\b")
# 游戏里最常和数字连用的可数单位；只查这些，避免把 “2 other characters” 之类误判
UNITS = (
    "turn",
    "stack",
    "time",
    "second",
    "minute",
    "hour",
    "day",
    "round",
    "wave",
    "layer",
    "hit",
    "target",
    "ally",
    "enemy",
    "character",
    "point",
    "charge",
    "use",
    "attempt",
    "star",
    "item",
)
MANY_SINGULAR = re.compile(r"\b(?:[2-9]|[1-9]\d+)\s+(" + "|".join(UNITS) + r")\b(?!\()", re.IGNORECASE)
SINGULAR_S = frozenset(
    {
        "boss",
        "bonus",
        "status",
        "class",
        "plus",
        "gas",
        "bus",
        "news",
        "series",
        "species",
        "chaos",
        "focus",
        "radius",
        "corpus",
        "atlas",
        "virus",
        "canvas",
        "less",
        "process",
    }
)

DOUBLE_PUNCT = re.compile(r"(?<![.])\.\.(?![.])|,,|;;|!!!+|\?\?\?+|[,;:][ ]?[,;:]")
SPACE_BEFORE = re.compile(r"\w (?:[,;:!?]|\.(?!\.))(?=\s|$)")
WORD = re.compile(r"[A-Za-z][A-Za-z']*[A-Za-z]|[A-Za-z]")
# 拼写错误要在八成以上的完整版本里都这么显示，才不是识别噪声
SPELLING_SHARE = 0.8


def check_untranslated(groups: Sequence[TextGroup], ctx: RuleContext) -> list[Issue]:
    out = []
    for g in groups:
        han = HAN.findall(g.text)
        stable_han = [h for h in han if is_stable(g, h)]
        if stable_han:
            out.append(
                group_issue(
                    g,
                    ctx,
                    C.UNTRANSLATED,
                    fragment=stable_han[0],
                    reason=f"画面上残留中文“{'、'.join(stable_han)}”。如果这几个字是图片里的，属于美术字问题。",
                    fix="补上目标语言的译文；图片里的字需要替换本地化版本的图片。",
                )
            )
        for key in {m.group(0) for m in KEY.finditer(g.text)}:
            if is_stable(g, key):
                out.append(
                    group_issue(
                        g,
                        ctx,
                        C.UNTRANSLATED,
                        fragment=key,
                        reason=f"显示的是字符串 Key “{key}”，不是译文。",
                        fix="检查这个 Key 在目标语言的字符串表里是否有译文、是否被正确引用。",
                    )
                )
        for ph in {m.group(0) for m in PLACEHOLDER.finditer(g.text)}:
            if is_stable(g, ph):
                out.append(
                    group_issue(
                        g,
                        ctx,
                        C.SEMANTIC,
                        fragment=ph,
                        reason=f"变量或格式标签 “{ph}” 没有被替换，直接显示出来了。",
                        fix="检查译文里的占位符写法是否和原文一致（数量、编号、大小写）。",
                    )
                )
    return out


def check_missing_space(groups: Sequence[TextGroup], ctx: RuleContext) -> list[Issue]:
    out = []
    for g in groups:
        hits = []
        for pat in (GLUED_SIGN, GLUED_COMMA, GLUED_STOP):
            hits += [m.group(0) for m in pat.finditer(g.text)]
        for m in CAMEL.finditer(g.text):
            whole, a, b = m.group(0), m.group(1), m.group(2)
            if a in ctx.dictionary and b in ctx.dictionary and whole not in ctx.dictionary:
                hits.append(whole)
        stable = sorted({h for h in hits if is_stable(g, h)})
        if stable:
            sample = "、".join(f"`{h}`" for h in stable[:4])
            out.append(
                group_issue(
                    g,
                    ctx,
                    C.MISSING_SPACE,
                    fragment=stable[0],
                    reason=f"{sample} 处缺少空格，单词和符号或数字粘在一起。",
                    fix="在数值、符号、标点后补空格，例如 `Bonus +8.0%`。",
                    topic="|".join(sorted({re.sub(r"[\d.%]+", "#", h) for h in stable})),
                )
            )
    return out


def _plural_of_known(word: str, ctx: RuleContext) -> bool:
    w = word.lower()
    if w in SINGULAR_S or not w.endswith("s"):
        return False
    stems = [w[:-1]]
    if w.endswith("es"):
        stems.append(w[:-2])
    if w.endswith("ies"):
        stems.append(w[:-3] + "y")
    return any(s in ctx.dictionary.words for s in stems)


def check_semantic(groups: Sequence[TextGroup], ctx: RuleContext) -> list[Issue]:
    out = []
    for g in groups:
        found = [m.group(0) for m in OPTIONAL_PLURAL.finditer(g.text)]
        found += [m.group(0) for m in ONE_PLURAL.finditer(g.text) if _plural_of_known(m.group(1), ctx)]
        found += [m.group(0) for m in MANY_SINGULAR.finditer(g.text)]
        stable = list(dict.fromkeys(f for f in found if is_stable(g, f)))
        if not stable:
            continue
        sample = "、".join(f"`{f}`" for f in stable[:5])
        optional = any(OPTIONAL_PLURAL.search(f) for f in stable)
        out.append(
            group_issue(
                g,
                ctx,
                C.SEMANTIC,
                fragment=stable[0],
                reason=f"数量和名词拼接后单复数不对或没有处理：{sample}。"
                + ("数量是确定的，不该用 (s) 这种写法。" if optional else ""),
                fix="按数量选单复数（1 stack / 2 stacks），在拼接文本的代码里处理复数。",
                topic="(s)" if optional else "",
            )
        )
    return out


def _unbalanced(text: str) -> str:
    if text.count("(") != text.count(")"):
        return "括号不成对"
    if text.count('"') % 2:
        return "引号不成对"
    return ""


def check_punctuation(groups: Sequence[TextGroup], ctx: RuleContext) -> list[Issue]:
    out = []
    for g in groups:
        hits = [m.group(0) for m in DOUBLE_PUNCT.finditer(g.text)]
        if ctx.low_res:
            # 低分辨率下省略号常被认少一个点（... 认成 ..），点和空格这类小字形不可靠
            hits = [h for h in hits if "." not in h]
        else:
            hits += [m.group(0) for m in SPACE_BEFORE.finditer(g.text)]
        stable = list(dict.fromkeys(h for h in hits if is_stable(g, h)))
        problems = [f"`{h.strip()}` 处标点重复或标点前多了空格" for h in stable]
        unbalanced = (
            _unbalanced(g.text) if readable(g.text, ctx.dictionary) and len(g.text.split()) >= 3 else ""
        )
        variants = g.full_variants or (g.text,)
        if unbalanced and sum(1 for v in variants if _unbalanced(v)) / len(variants) >= 0.5:
            problems.append(unbalanced)
        if problems:
            out.append(
                group_issue(
                    g,
                    ctx,
                    C.PUNCTUATION,
                    fragment=stable[0] if stable else "",
                    reason="；".join(problems) + "。",
                    fix="删掉多余的标点和空格，补全成对的括号、引号。",
                )
            )
    return out


def _sentence_initial(text: str, start: int) -> bool:
    before = text[:start].rstrip()
    return not before or before[-1] in '.!?:"(“'


def _proper_names(groups: Sequence[TextGroup]) -> set[str]:
    """句中大写、在两段以上文字里出现的词，当作人名地名。"""
    seen: dict[str, set[int]] = {}
    for g in groups:
        for m in WORD.finditer(g.text):
            w = m.group(0)
            if w[0].isupper() and not _sentence_initial(g.text, m.start()):
                seen.setdefault(w, set()).add(g.gid)
    return {w for w, gids in seen.items() if len(gids) >= 2}


def _shown_correctly_elsewhere(near: Sequence[str], same: Sequence[TextGroup]) -> bool:
    """同一句话在别的时刻显示过正确的写法：这里的错字是遮挡或识别造成的，不是译文本身拼错。"""
    fixes = {w.lower() for w in near}
    return any(fixes & {w.lower() for w in WORD.findall(o.text)} for o in same)


def check_spelling(groups: Sequence[TextGroup], ctx: RuleContext) -> list[Issue]:
    names = _proper_names(groups)
    found: dict[str, tuple[TextGroup, list[str]]] = {}
    times: dict[str, set[int]] = {}
    for g in groups:
        if len(g.blocks) < 2 or not readable(g.text, ctx.dictionary):
            continue
        same = same_sentence(g, groups)
        if degraded_copy(g, same, ctx.dictionary):
            continue
        skip = split_fragments(g, ctx.dictionary)
        tokens = list(WORD.finditer(g.text))
        # 整段的第一个和最后一个词可能被裁掉半截（由“文本截断”规则管），这里不当拼写错误
        for m in tokens[1:-1]:
            w = m.group(0)
            if len(w) < 4 or w.isupper() or w in names or w in skip or w in ctx.dictionary:
                continue
            # 只报差一个字母就能成词的：真实的拼写错误绝大多数如此，差得远的多是名字或识别乱码
            near = ctx.dictionary.near_misses(w)
            if not near or (w[0].isupper() and len(w) < 5):
                continue
            # 低分辨率录屏里“只差一个易认混字母”的，几乎都是识别误差，交给大模型和人工判断
            if ctx.low_res and any(looks_like_ocr_error(w, c) for c in near):
                continue
            if not is_stable(g, w, share=SPELLING_SHARE) or _shown_correctly_elsewhere(near, same):
                continue
            found.setdefault(w, (g, near))
            times.setdefault(w, set()).update(g.times_ms)
    out = []
    for w, (g, near) in found.items():
        ocr_like = [c for c in near if looks_like_ocr_error(w, c)]
        reason = f"`{w}` 不是英文单词，可能是 {'、'.join(near[:3])}。"
        if ocr_like:
            reason += "也可能是识别误差（个别字母容易认混），请看截图确认。"
        issue = group_issue(
            g, ctx, C.SPELLING, fragment=w, reason=reason, fix=f"改为 {near[0]}" if near else "核对拼写。"
        )
        out.append(_with_times(issue, times[w]))
    return out


def _with_times(issue: Issue, times: set[int]) -> Issue:
    return replace(issue, times_ms=tuple(sorted(times)))


def check_all(groups: Sequence[TextGroup], ctx: RuleContext) -> list[Issue]:
    out: list[Issue] = []
    for rule in (check_untranslated, check_missing_space, check_semantic, check_punctuation, check_spelling):
        out += rule(groups, ctx)
    return out
