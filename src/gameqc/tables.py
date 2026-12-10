"""读取字符串表和术语表（.xlsx / .csv），并把画面上的文字对回字符串表里的原文。

列名按常见写法自动识别：Key 列含 key / id / 键；原文列含 原文 / 中文 / source / zh / cn；
译文列含 译文 / 英文 / 翻译 / target / en / translation。
"""

from __future__ import annotations

import csv
from collections.abc import Sequence
from dataclasses import dataclass, replace
from difflib import SequenceMatcher
from pathlib import Path

from gameqc.models import TextGroup
from gameqc.texts import norm

KEY_NAMES = ("key", "id", "键", "编号")
SOURCE_NAMES = ("原文", "中文", "源文", "source", "zh", "cn", "chinese")
TARGET_NAMES = ("译文", "英文", "翻译", "目标", "target", "en", "english", "translation")
MATCH_RATIO = 0.85


@dataclass(frozen=True)
class StringRow:
    key: str
    source: str
    target: str


class TableError(ValueError):
    pass


def _find_col(header: Sequence[str], names: Sequence[str]) -> int | None:
    low = [h.lower() for h in header]
    for name in names:
        for i, h in enumerate(low):
            if h == name or (len(name) > 2 and name in h):
                return i
    for name in names:
        for i, h in enumerate(low):
            if name in h:
                return i
    return None


def _header_and_body(rows: list[list[str]], need: Sequence[Sequence[str]]) -> tuple[list[int | None], list]:
    for i, row in enumerate(rows[:10]):
        cols = [_find_col(row, names) for names in need]
        if all(c is not None for c in cols[-2:]):
            if cols[-2] == cols[-1]:
                raise TableError(f"原文和译文认成了同一列（{row[cols[-1]]}），请把列名改成「原文」「译文」")
            return cols, rows[i + 1 :]
    raise TableError("没找到表头：需要「原文」和「译文」两列（中英文列名都可以）")


def _cell(row: Sequence[str], i: int | None) -> str:
    return row[i] if i is not None and i < len(row) else ""


def _sheet_rows(ws) -> list[list[str]]:
    return [["" if c is None else str(c).strip() for c in r] for r in ws.iter_rows(values_only=True)]


def _load_path(path: Path, need: Sequence[Sequence[str]]) -> list[list[str]]:
    """读取文件，按 need 指定的列名找表头，返回已按列顺序归一化的数据行。
    xlsx 每个 sheet 各自找表头，CSV 在前 10 行里找表头。
    有任何 sheet / 文件找到表头就算成功，否则抛 TableError。
    """
    if not path.exists():
        raise TableError(f"找不到文件 {path}")
    suffix = path.suffix.lower()
    if suffix == ".csv":
        for enc in ("utf-8-sig", "gb18030"):
            try:
                with path.open(encoding=enc, newline="") as f:
                    rows = [[c.strip() for c in row] for row in csv.reader(f)]
                cols, body = _header_and_body(rows, need)
                return [[_cell(r, c) for c in cols] for r in body]
            except UnicodeDecodeError:
                continue
        raise TableError(f"{path} 不是 UTF-8 或 GBK 编码的 CSV")
    if suffix in (".xlsx", ".xlsm"):
        from openpyxl import load_workbook

        wb = load_workbook(path, read_only=True, data_only=True)
        merged: list[list[str]] = []
        any_found = False
        for ws in wb.worksheets:
            sheet_rows = _sheet_rows(ws)
            try:
                cols, body = _header_and_body(sheet_rows, need)
            except TableError:
                continue
            any_found = True
            merged.extend([_cell(r, c) for c in cols] for r in body)
        if not any_found:
            raise TableError("没找到表头：需要「原文」和「译文」两列（中英文列名都可以）")
        return merged
    raise TableError(f"只支持 .xlsx 和 .csv：{path}")


def load_strings(path: Path) -> tuple[StringRow, ...]:
    rows = _load_path(path, (KEY_NAMES, SOURCE_NAMES, TARGET_NAMES))
    return tuple(StringRow(r[0], r[1], r[2]) for r in rows if r[1] or r[2])


def load_glossary(path: Path) -> tuple[tuple[str, str], ...]:
    rows = _load_path(path, (SOURCE_NAMES, TARGET_NAMES))
    return tuple((r[0], r[1]) for r in rows if r[1])


def match_strings(groups: Sequence[TextGroup], table: Sequence[StringRow]) -> list[TextGroup]:
    """给每段画面文字找字符串表里最像的那一行，填上原文和 Key。"""
    index = [(norm(r.target), r) for r in table if r.target]
    exact = {n: r for n, r in index}
    out = []
    for g in groups:
        n = norm(g.text)
        row = exact.get(n)
        if row is None and len(n) >= 6:
            best, best_ratio = None, MATCH_RATIO
            for tn, r in index:
                if abs(len(tn) - len(n)) > 0.3 * max(len(tn), len(n)):
                    continue
                ratio = SequenceMatcher(None, n, tn, autojunk=False).ratio()
                if ratio >= best_ratio:
                    best, best_ratio = r, ratio
            row = best
        out.append(replace(g, source=row.source, key=row.key) if row else g)
    return out
