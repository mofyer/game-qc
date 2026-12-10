"""拿人工 QC 清单对照自动检出的清单，算检出率，用来评估和调规则。

判定：人工的一条，如果自动清单里有时间相差不超过 TOLERANCE_S 秒、屏幕原文说的是同一处文字的条目，
类型也相同算“检出”，类型不同算“位置对、类型不同”。只看时间会把同一时刻别的句子上的问题也算成检出。
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from openpyxl import load_workbook

TOLERANCE_S = 3
# 两边屏幕原文里 4 个字母以上的词，重合的至少占较少一方的这么多，才算说的是同一处文字
TEXT_OVERLAP = 0.5
_TEXT_WORD = re.compile(r"[a-z][a-z']{3,}")


@dataclass(frozen=True)
class Row:
    no: int
    times: tuple[int, ...]
    category: str
    text: str


def parse_times(text: str) -> tuple[int, ...]:
    return tuple(int(m) * 60 + int(s) for m, s in re.findall(r"(\d{1,2}):(\d{2})", text or ""))


class CompareError(ValueError):
    pass


def read_rows(path: Path, sheet: str = "问题清单") -> list[Row]:
    wb = load_workbook(path, read_only=True)
    if sheet not in wb.sheetnames:
        raise CompareError(f"文件 {path.name} 里没有「{sheet}」工作表")
    ws = wb[sheet]
    header = [str(c or "") for c in next(ws.iter_rows(max_row=1, values_only=True))]
    required = ("编号", "时间点", "问题类型", "屏幕原文")
    missing = [n for n in required if n not in header]
    if missing:
        raise CompareError(f"文件 {path.name} 的 {sheet} 缺少列：{'、'.join(missing)}")
    col = {name: header.index(name) for name in required}
    rows = []
    for r in ws.iter_rows(min_row=2, values_only=True):
        raw_no = r[col["编号"]]
        if raw_no is None:
            continue
        try:
            no = int(raw_no)
        except (ValueError, TypeError):
            continue  # 合计行或其他非数字行，跳过
        rows.append(
            Row(
                no,
                parse_times(str(r[col["时间点"]] or "")),
                str(r[col["问题类型"]] or ""),
                str(r[col["屏幕原文"]] or ""),
            )
        )
    return rows


def _near(a: Sequence[int], b: Sequence[int]) -> bool:
    return any(abs(x - y) <= TOLERANCE_S for x in a for y in b)


def _same_text(a: str, b: str) -> bool:
    """两条说的是同一处文字。任何一边英文词不到 2 个（例如人工写的是“引导气泡压住 Strength 标签”这类描述）就不比。"""
    wa, wb = set(_TEXT_WORD.findall(a.lower())), set(_TEXT_WORD.findall(b.lower()))
    if len(wa) < 2 or len(wb) < 2:
        return True
    return len(wa & wb) / min(len(wa), len(wb)) >= TEXT_OVERLAP


def compare(manual: Sequence[Row], auto: Sequence[Row]) -> dict[str, list[tuple[Row, list[Row]]]]:
    result: dict[str, list[tuple[Row, list[Row]]]] = {"检出": [], "位置对、类型不同": [], "漏检": []}
    for m in manual:
        near = [a for a in auto if _near(m.times, a.times) and _same_text(m.text, a.text)]
        same = [a for a in near if a.category == m.category]
        if same:
            result["检出"].append((m, same))
        elif near:
            result["位置对、类型不同"].append((m, near))
        else:
            result["漏检"].append((m, []))
    return result


def format_result(result: dict[str, list[tuple[Row, list[Row]]]], n_auto: int) -> str:
    total = sum(len(v) for v in result.values())
    hit = len(result["检出"])
    lines = [
        f"人工 {total} 条，自动 {n_auto} 条；检出 {hit} 条（{hit / max(1, total):.0%}），"
        f"位置对、类型不同 {len(result['位置对、类型不同'])} 条，漏检 {len(result['漏检'])} 条。"
    ]
    for kind, items in result.items():
        lines.append(f"\n## {kind}")
        for m, autos in items:
            ref = "、".join(f"#{a.no}" for a in autos[:4])
            lines.append(f"- 人工 #{m.no} {m.category} | {m.text[:50]}" + (f" → 自动 {ref}" if ref else ""))
    return "\n".join(lines)
