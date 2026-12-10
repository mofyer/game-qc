"""大模型审校：语法、不地道、标点、拼写、误译、组合语义。

模型见 chat.py：OpenAI 兼容的在线接口（可以走中转站）。模型回复按批缓存，重跑报告不用重新问。
模型说的问题必须能在原句里找到它引用的片段，找不到的一律丢掉，防止编造。
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from gameqc import categories as C
from gameqc.chat import Chat, ReplyCache, parse_reply
from gameqc.models import Issue, TextGroup
from gameqc.report import fmt_time
from gameqc.rules.common import RuleContext, group_issue, readable, same_sentence, word_share
from gameqc.texts import is_stable, norm
from gameqc.wordlist import looks_like_ocr_error

__all__ = ["ReplyCache", "candidates", "parse_reply", "review"]

BATCH_SIZE = 10
# 一句里至少有这么多个 3 字母以上的词典词，才像一句话而不是识别乱码
MIN_WORDS = 3
# 3 字母以上的词里真单词至少占这么多；译文真有错字也就一两个，再多是识别坏了，送审只会得到一堆误报
MIN_REAL_SHARE = 0.8
# 模型说拼错的词，要在八成以上的完整版本里都这么显示，才不是识别噪声
SPELLING_SHARE = 0.8
# 两帧的读法相似到这个程度，算同一个版本（个别字母认错、被挡掉一两个字母）
SAME_READING = 0.9
_WORD = re.compile(r"[A-Za-z][A-Za-z']*[A-Za-z]")

TYPES = {
    "不地道": C.NATURALNESS,
    "语法": C.GRAMMAR,
    "标点": C.PUNCTUATION,
    "拼写": C.SPELLING,
    "误译": C.MISTRANSLATION,
    "组合语义": C.SEMANTIC,
}

SYSTEM = """你是资深游戏本地化英文审校。下面是从游戏录屏里识别出的英文文本，按编号给出，顺序就是出现顺序，可以当上下文看；带“原文”的是对应的中文原文。
每句前面括号里是第一次出现的时间，时间相近的是同一个画面上的文字（比如技能名、技能说明和它的升级项），判断时互相参照。
文本来自文字识别，会有识别误差：个别字母认错（如 f 认成 t、m 认成 rn）、空格缺失或多余、开头或结尾的字母被遮挡截掉、相邻两块不相关的文字被拼成一句。这些都不是译文的问题，不要报告；拿不准是识别误差还是译文写错时，也不要报告。
只报告你有把握的语言问题，类型只能是：不地道、语法、标点、拼写、误译、组合语义。界面上的标签、标题、按钮也要查，不只是整句。
- 不地道：意思对，但表达生硬、逐字直译、不像母语玩家会说的话。
- 语法：时态、单复数、冠词、介词、语序等错误；标签、标题里名词的单复数和搭配不对（例如表示汇总、全部的标签用了单数）。
- 标点：标点缺失或多余、逗号连接两个独立句。
- 拼写：拼错的单词，或专有名词、固定说法的大小写错误。
- 误译：和原文意思不符，或和上下文、同一画面的其他文字、游戏功能明显矛盾。没有原文时只报明显矛盾的。
  技能说明要逐条核对：升级项、数值项里提到的每一种效果（伤害、治疗、护盾、流血、眩晕等），在同一技能的主说明里有没有出现过。主说明里根本没有的效果，多半是把效果词译错了（比如主说明只有护盾，升级项却写“伤害提高”），按误译报告，说明需对照原文确认；只觉得措辞不顺的另报不地道。
- 组合语义：数量、变量拼接后不通顺。
输出一个 JSON 数组，每个问题一项：{"id": 编号, "type": "类型", "quote": "有问题的片段，从原句逐字照抄", "reason": "用中文简要说明", "fix": "改好的整句英文"}。
一句有几个问题就输出几项。没有问题就输出 []。只输出 JSON，不要别的文字。"""


def _sentence_like(text: str, ctx: RuleContext) -> bool:
    """像一句话：至少 3 个词典词，绝大多数是真单词。"""
    if sum(1 for w in _WORD.findall(text) if len(w) >= 3 and w in ctx.dictionary) < MIN_WORDS:
        return False
    return readable(text, ctx.dictionary, min_share=MIN_REAL_SHARE)


def _junk(text: str, ctx: RuleContext) -> int:
    """不含词典词的片段个数，比如拼进来的分数 11418、识别出的乱码符号。"""
    return sum(1 for tok in text.split() if not any(w in ctx.dictionary for w in _WORD.findall(tok)))


def _review_version(g: TextGroup, ctx: RuleContext) -> TextGroup | None:
    """送审用多数帧支持的版本。同一句话被挡掉一两个字母、个别字母认错时，各帧读法略有不同，甚至没有两帧
    完全一样；所以和它几乎一样的读法有几帧，就算几帧支持。支持最多的里面先挑完全一样的帧多的，
    再挑真单词比例高的、不成词的片段（拼进来的数字、符号）少的，最后挑长的。
    代表文本可能是和旁边的数字、标签拼在一起的一次性读法，和正常读法差得远，得不到支持。
    只有一帧支持的不送审，除非这段文字本来就只有一帧。"""
    texts = [b.text for b in g.blocks]
    versions = {t for t in texts if _sentence_like(t, ctx)}
    if not versions:
        return None
    keys = {t: norm(t) for t in set(texts)}

    def support(v: str) -> int:
        return sum(1 for t in texts if SequenceMatcher(None, keys[t], keys[v]).ratio() >= SAME_READING)

    scored = {v: support(v) for v in versions}
    exact = Counter(texts)
    text = max(
        versions,
        key=lambda v: (scored[v], exact[v], word_share(v, ctx.dictionary), -_junk(v, ctx), len(v), v),
    )
    if scored[text] < min(2, len(g.blocks)):
        return None
    block = next(b for b in g.blocks if b.text == text)
    return replace(g, text=text, block=block)


def candidates(groups: Sequence[TextGroup], ctx: RuleContext) -> list[TextGroup]:
    """值得送审的句子。同一句话被遮挡、认错、截短会分成几段，只送最干净、最完整的一段，按出现顺序排。"""
    ok = [v for g in groups if (v := _review_version(g, ctx)) is not None]
    ranked = sorted(
        ok, key=lambda g: (-word_share(g.text, ctx.dictionary), -len(norm(g.text)), -len(g.blocks), g.gid)
    )
    kept: list[TextGroup] = []
    for g in ranked:
        key = norm(g.text)
        if any(key in norm(k.text) for k in kept) or same_sentence(g, kept):
            continue
        kept.append(g)
    return sorted(kept, key=lambda g: g.gid)


def build_messages(batch: Sequence[TextGroup], glossary: Sequence[tuple[str, str]]) -> list[dict[str, str]]:
    lines = []
    for i, g in enumerate(batch, 1):
        lines.append(f"[{i}] ({fmt_time(g.times_ms[0])}) {g.text}")
        if g.source:
            lines.append(f"    原文：{g.source}")
    text = " ".join(g.text.lower() for g in batch)
    sources = " ".join(g.source for g in batch)
    terms = [(s, t) for s, t in glossary if t.lower() in text or (s and s in sources)][:40]
    if terms:
        lines.append("\n术语表（必须按这个译法）：")
        lines += [f"- {s} → {t}" for s, t in terms]
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "\n".join(lines)}]


def to_issues(
    items: Sequence[Mapping[str, Any]], batch: Sequence[TextGroup], ctx: RuleContext
) -> list[Issue]:
    out = []
    for it in items:
        try:
            idx = int(it.get("id", 0))
        except (TypeError, ValueError):
            continue
        cat = TYPES.get(str(it.get("type", "")).strip())
        quote = str(it.get("quote", "")).strip()
        reason = str(it.get("reason", "")).strip()
        if not (1 <= idx <= len(batch)) or cat is None or not quote or not reason:
            continue
        g = batch[idx - 1]
        if norm(quote) not in norm(g.text):
            continue  # 引用的片段原句里没有：模型编的
        if cat == C.SPELLING and _ocr_noise(quote, g, ctx):
            continue
        if cat == C.MISTRANSLATION and not g.source:
            reason += "（没有中文原文，需对照原文确认）"
        out.append(
            group_issue(
                g,
                ctx,
                cat,
                fragment=quote,
                reason=f"`{quote}`：{reason}",
                fix=str(it.get("fix", "")).strip(),
                method="大模型",
            )
        )
    return out


def _ocr_noise(quote: str, g: TextGroup, ctx: RuleContext) -> bool:
    """模型说拼错的词更像识别误差：只在一帧里见过、不是每帧都这么显示；或者低分辨率下和正确写法只差一对
    易认混的字母；或者离哪个真单词都差不止一个字母（多半是专有名词或乱码）。大小写问题（词本身是对的）不受影响。"""
    for w in _WORD.findall(quote):
        if len(w) < 3 or w in ctx.dictionary:
            continue
        if len(g.blocks) < 2 or not is_stable(g, w, share=SPELLING_SHARE):
            return True
        near = ctx.dictionary.near_misses(w)
        if not near or (ctx.low_res and any(looks_like_ocr_error(w, c) for c in near)):
            return True
    return False


def _ask(
    batch: Sequence[TextGroup], chat: Chat, ctx: RuleContext, store: ReplyCache
) -> tuple[list[Issue], int]:
    """审一批；回复解析不了就拆成两半重审（多半是问题太多、回复被截断）。返回问题和最终没审成的句数。
    只缓存解析得了的回复，坏回复下次会重新问。"""
    messages = build_messages(batch, ctx.glossary)
    key = ReplyCache.key(chat.name, messages)
    reply = store.get(key)
    items = parse_reply(reply) if reply is not None else None
    if items is None:
        reply = chat.complete(messages)
        items = parse_reply(reply)
        if items is not None:
            store.put(key, reply)
    if items is not None:
        return to_issues(items, batch, ctx), 0
    if len(batch) == 1:
        return [], 1
    half = len(batch) // 2
    first, lost_a = _ask(batch[:half], chat, ctx, store)
    second, lost_b = _ask(batch[half:], chat, ctx, store)
    return first + second, lost_a + lost_b


def split_batches(todo: Sequence[TextGroup], size: int) -> list[list[TextGroup]]:
    """按出现顺序分批，每批约 size 句，可以多或少一半；在相邻两句出现时间间隔最大的地方切开，
    同一个画面的文字（比如技能主说明和它的升级项）留在同一批，模型判断时能互相参照。"""
    slack = size // 2
    out: list[list[TextGroup]] = []
    start = 0
    while len(todo) - start > size:
        lo, hi = start + max(1, size - slack), min(start + size + slack, len(todo) - 1)
        cut = max(
            range(lo, hi + 1),
            key=lambda k: (todo[k].times_ms[0] - todo[k - 1].times_ms[0], -abs(k - start - size)),
        )
        out.append(list(todo[start:cut]))
        start = cut
    if start < len(todo):
        out.append(list(todo[start:]))
    return out


def review(
    groups: Sequence[TextGroup],
    chat: Chat,
    ctx: RuleContext,
    cache: Path | None = None,
    batch_size: int = BATCH_SIZE,
    progress: Any = None,
) -> tuple[list[Issue], list[str]]:
    """逐批审校，模型支持时几批同时问。每批都出错（比如没装依赖、没登录）直接抛出第一个错误；
    只有部分批出错时保留其余结果，在说明里写明哪几批没审。"""
    todo = candidates(groups, ctx)
    store = ReplyCache(cache)
    batches = split_batches(todo, batch_size)

    def one(batch: Sequence[TextGroup]) -> tuple[list[Issue], int] | RuntimeError:
        try:
            return _ask(batch, chat, ctx, store)
        except RuntimeError as e:
            return e

    issues: list[Issue] = []
    errors: list[tuple[int, RuntimeError]] = []
    lost = 0
    with ThreadPoolExecutor(max_workers=max(1, getattr(chat, "parallel", 1))) as pool:
        for n, outcome in enumerate(pool.map(one, batches), 1):
            if isinstance(outcome, RuntimeError):
                errors.append((n, outcome))
            else:
                issues += outcome[0]
                lost += outcome[1]
            if progress:
                progress(n, len(batches))
    if batches and len(errors) == len(batches):
        raise errors[0][1]
    notes = [f"大模型 {chat.name} 审了 {len(todo)} 句，分 {len(batches)} 批。"]
    for n, e in errors:
        notes.append(f"第 {n} 批出错（{e}），这批 {len(batches[n - 1])} 句没有审。")
    if lost:
        notes.append(f"有 {lost} 句大模型的回复解析不了，这几句没有语言类结果。")
    return issues, notes
