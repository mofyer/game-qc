"""跑完后打印的结果摘要：报告位置、按类型和检出方式的条数、逐条列表、没跑成的步骤。

skill 里的 AI 助手照着它向用户汇报，所以条目编号和 Excel 里一致，文字截短但不改写。
"""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING

from gameqc.report import fmt_times

if TYPE_CHECKING:
    from gameqc.pipeline import Result

TEXT_CHARS = 60
REASON_CHARS = 90
# 说明页里这些字样表示某一步没做或没做完
_TROUBLE = ("没有运行", "没有做", "出错", "解析不了", "跳过")


def _cut(text: str, limit: int) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _counts(values: list[str]) -> str:
    return "、".join(f"{k} {n}" for k, n in Counter(values).most_common()) or "无"


def format_result(result: Result) -> str:
    issues = result.issues
    lines = [
        f"报告：{result.report.resolve()}" if result.report else "报告：还没出",
        f"截图：{result.report.resolve().parent / '截图'}" if result.report else "",
        f"共 {len(issues)} 条疑似问题。",
        f"按类型：{_counts([i.category for i in issues])}",
        f"按检出方式：{_counts([i.method for i in issues])}",
        f"按严重度：{_counts([i.severity for i in issues])}",
        "",
        "条目（编号 时间 类型 严重度 | 屏幕原文 | 说明）：",
    ]
    for n, i in enumerate(issues, 1):
        lines.append(
            f"#{n} {fmt_times(i.times_ms)} {i.category} {i.severity} | {_cut(i.text, TEXT_CHARS)} | "
            f"{_cut(i.reason, REASON_CHARS)}"
        )
    trouble = [(k, v) for k, v in result.notes if any(t in v for t in _TROUBLE)]
    if trouble:
        lines += ["", "没做或没做完的步骤（见报告“说明”页）："]
        lines += [f"- {k}：{_cut(v, 200)}" for k, v in trouble]
    return "\n".join(line for line in lines if line is not None)
