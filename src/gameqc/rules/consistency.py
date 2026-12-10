"""不统一：全片范围内比较。缩写和全称混用、同一写法空格或大小写不同、没按术语表译。"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, replace

from gameqc import categories as C
from gameqc.models import Box, Issue, TextGroup, intersection_area
from gameqc.rules.common import RuleContext, group_issue
from gameqc.texts import is_stable, norm

DOTTED = re.compile(r"\b(?:[A-Z]\.){2,}[A-Z]?\.?")
CONNECTORS = frozenset({"for", "of", "the", "and", "in", "on", "to", "de", "du", "la"})
TOKEN = re.compile(r"[A-Za-z][A-Za-z'-]*")
ABBR_NUMBER = re.compile(r"\b([A-Za-z]{1,4})\.( ?)(\d+)")
# 一处位置的写法要在至少 2 帧、且七成以上的帧里都这样显示，才不是识别把空格认丢了
MIN_STYLE_FRAMES = 2
STYLE_SHARE = 0.7

# 游戏数值里常见的缩写和全称；同一个游戏里混用就算不统一
ABBREVIATIONS = (
    ("Atk", "Attack"),
    ("Def", "Defense"),
    ("Dmg", "Damage"),
    ("Lv", "Level"),
    ("Exp", "Experience"),
    ("Crit", "Critical"),
    ("Spd", "Speed"),
)


def _expansions(text: str) -> list[tuple[str, str]]:
    """连续的首字母大写词（中间可夹 for / of 等小词），返回 (短语, 首字母)。"""
    out = []
    tokens = list(TOKEN.finditer(text))
    i = 0
    while i < len(tokens):
        if not tokens[i].group(0)[0].isupper():
            i += 1
            continue
        j, caps, last = i, [], i
        while j < len(tokens):
            if j > i and re.search(r"[^\s]", text[tokens[j - 1].end() : tokens[j].start()]):
                break  # 中间隔着标点，已经是下一句或下一项了
            w = tokens[j].group(0)
            if w[0].isupper():
                caps.append(w[0])
                last = j
            elif w.lower() not in CONNECTORS:
                break
            j += 1
        if len(caps) >= 3:
            out.append((text[tokens[i].start() : tokens[last].end()], "".join(caps)))
        i = last + 1
    return out


def check_acronyms(groups: Sequence[TextGroup], ctx: RuleContext) -> list[Issue]:
    acronyms: dict[str, list[TextGroup]] = {}
    for g in groups:
        for m in DOTTED.finditer(g.text):
            acronyms.setdefault(m.group(0).rstrip("."), []).append(g)
    out = []
    for acro, acro_groups in acronyms.items():
        letters = acro.replace(".", "")
        hits = [(g, phrase) for g in groups for phrase, ini in _expansions(g.text) if ini == letters]
        if not hits:
            continue
        g, phrase = hits[0]
        times = {t for h, _ in hits for t in h.times_ms} | {t for a in acro_groups for t in a.times_ms}
        shown = list(dict.fromkeys(a.text for a in acro_groups[:2]))
        examples = "；".join(shown)
        issue = group_issue(
            g,
            ctx,
            C.INCONSISTENCY,
            fragment=phrase.split()[0],
            # 屏幕原文把全称和用缩写的句子并列，复核时一眼看到两种写法
            text=" ｜ ".join([phrase, *shown]),
            reason=(
                f"同一个名称有的地方写全称 `{phrase}`，有的地方写缩写 `{acro}.`（如：{examples}），"
                "玩家可能看不出是同一个东西。"
            ),
            fix=f"统一用 `{acro}.`；需要全称时只在第一次出现时写，并写进术语表。",
        )
        out.append(replace(issue, times_ms=tuple(sorted(times))))
    return out


def _find_word(groups: Sequence[TextGroup], word: str) -> list[TextGroup]:
    pat = re.compile(rf"\b{re.escape(word)}\b", re.IGNORECASE)
    return [g for g in groups if pat.search(g.text) and is_stable(g, pat.search(g.text).group(0))]


def check_abbreviations(groups: Sequence[TextGroup], ctx: RuleContext) -> list[Issue]:
    out = []
    for short, full in ABBREVIATIONS + ctx.abbreviations:
        with_short, with_full = _find_word(groups, short), _find_word(groups, full)
        if not with_short or not with_full:
            continue
        g = with_short[0]
        examples = f"`{with_short[0].text[:60]}` ｜ `{with_full[0].text[:60]}`"
        issue = group_issue(
            g,
            ctx,
            C.INCONSISTENCY,
            fragment=short,
            text=f"{short} ｜ {full}",
            reason=f"缩写 `{short}` 和全称 `{full}` 混用（如：{examples}）。如果其中一处是动词等别的用法，可忽略。",
            fix=f"同类界面统一用一种写法（`{short}` 或 `{full}`），写进术语表。",
        )
        times = {t for x in with_short + with_full for t in x.times_ms}
        out.append(replace(issue, times_ms=tuple(sorted(times))))
    return out


@dataclass(frozen=True)
class _Style:
    abbr: str
    space: str
    form: str
    box: Box
    frame: int
    t_ms: int
    group: TextGroup


def _style_hits(groups: Sequence[TextGroup]) -> list[_Style]:
    """逐帧逐行找“缩写.数字”。按行看而不是按组的代表文本：同一组里可能混着画面上不同位置的几处文字。"""
    seen, out = set(), []
    for g in groups:
        for b in g.blocks:
            for ln in b.lines:
                for m in ABBR_NUMBER.finditer(ln.text):
                    key = (b.frame, ln.box, m.start())
                    if key not in seen:
                        seen.add(key)
                        out.append(
                            _Style(m.group(1).lower(), m.group(2), m.group(0), ln.box, b.frame, b.t_ms, g)
                        )
    return out


def _places(hits: Sequence[_Style]) -> list[list[_Style]]:
    """按画面位置分堆：框（各向外扩半个行高）相交的算同一处。"""
    places: list[list[_Style]] = []
    for h in hits:
        pad = (h.box[3] - h.box[1]) / 2
        grown = (h.box[0] - pad, h.box[1] - pad, h.box[2] + pad, h.box[3] + pad)
        home = next((p for p in places if any(intersection_area(grown, o.box) > 0 for o in p)), None)
        if home is None:
            places.append([h])
        else:
            home.append(h)
    return places


def _place_style(place: Sequence[_Style]) -> str | None:
    """这一处多数帧显示的写法（有空格 / 没空格）；只出现一帧或者各帧不一致（多半是识别误差）就不算。"""
    frames: dict[str, set[int]] = {}
    for h in place:
        frames.setdefault(h.space, set()).add(h.frame)
    space, shown = max(frames.items(), key=lambda kv: len(kv[1]))
    total = len({h.frame for h in place})
    return space if len(shown) >= MIN_STYLE_FRAMES and len(shown) / total >= STYLE_SHARE else None


def check_number_spacing(groups: Sequence[TextGroup], ctx: RuleContext) -> list[Issue]:
    """`Lv.1` 和 `Lv. 1` 这种缩写加数字，点后面有的地方有空格、有的地方没有。"""
    by_abbr: dict[str, list[_Style]] = {}
    for h in _style_hits(groups):
        by_abbr.setdefault(h.abbr, []).append(h)
    out = []
    for hits in by_abbr.values():
        styled: dict[str, list[_Style]] = {}
        for place in _places(hits):
            space = _place_style(place)
            if space is not None:
                styled.setdefault(space, []).extend(h for h in place if h.space == space)
        if len(styled) < 2:
            continue
        forms = [min(hs, key=lambda h: h.t_ms).form for hs in styled.values()]
        anchor = min(styled.get("", next(iter(styled.values()))), key=lambda h: h.t_ms)
        issue = group_issue(
            anchor.group,
            ctx,
            C.INCONSISTENCY,
            fragment=anchor.form,
            text=" ｜ ".join(forms),
            reason=f"同一种写法格式不一致：{'、'.join(f'`{f}`' for f in forms)}（点后面有的有空格，有的没有）。",
            fix="统一格式，例如都写成 `Lv. 1`。",
            boxes=(anchor.box,),
        )
        times = sorted({h.t_ms for hs in styled.values() for h in hs})
        out.append(replace(issue, times_ms=tuple(times), frame=anchor.frame))
    return out


def check_case_variants(groups: Sequence[TextGroup], ctx: RuleContext) -> list[Issue]:
    """短标签（4 个词以内）只有大小写不同。"""
    by_norm: dict[str, dict[str, TextGroup]] = {}
    for g in groups:
        words = g.text.split()
        if 1 <= len(words) <= 4 and len(g.blocks) >= 2 and re.search(r"[a-z]", g.text):
            by_norm.setdefault(norm(g.text), {}).setdefault(g.text.strip(), g)
    out = []
    for variants in by_norm.values():
        if len(variants) < 2 or len({v.lower() for v in variants}) > 1:
            continue
        forms = list(variants)
        g = variants[forms[0]]
        issue = group_issue(
            g,
            ctx,
            C.INCONSISTENCY,
            text=" ｜ ".join(forms),
            reason=f"同一个词组大小写不一致：{'、'.join(f'`{f}`' for f in forms)}。也可能是识别误差，请看截图确认。",
            fix="按界面规范统一大小写（标题式或句首大写）。",
        )
        times = {t for x in variants.values() for t in x.times_ms}
        out.append(replace(issue, times_ms=tuple(sorted(times))))
    return out


def check_glossary(groups: Sequence[TextGroup], ctx: RuleContext) -> list[Issue]:
    out = []
    for src, tgt in ctx.glossary:
        if not re.search(r"[A-Za-z]", tgt):
            continue
        pat = re.compile(rf"\b{re.escape(tgt)}\b", re.IGNORECASE)
        for g in groups:
            wrong = sorted({m.group(0) for m in pat.finditer(g.text) if m.group(0) != tgt})
            wrong = [w for w in wrong if is_stable(g, w)]
            if wrong:
                out.append(
                    group_issue(
                        g,
                        ctx,
                        C.INCONSISTENCY,
                        fragment=wrong[0],
                        reason=f"术语表里是 `{tgt}`，这里写成 `{wrong[0]}`（大小写不同）。",
                        fix=f"改为 `{tgt}`。",
                    )
                )
            if src and g.source and src in g.source and not pat.search(g.text):
                out.append(
                    group_issue(
                        g,
                        ctx,
                        C.INCONSISTENCY,
                        reason=f"原文里有术语“{src}”，术语表规定译为 `{tgt}`，译文里没有用这个译法。",
                        fix=f"按术语表把“{src}”译为 `{tgt}`。",
                    )
                )
    return out


def check_all(groups: Sequence[TextGroup], ctx: RuleContext) -> list[Issue]:
    return (
        check_acronyms(groups, ctx)
        + check_abbreviations(groups, ctx)
        + check_number_spacing(groups, ctx)
        + check_case_variants(groups, ctx)
        + check_glossary(groups, ctx)
    )
