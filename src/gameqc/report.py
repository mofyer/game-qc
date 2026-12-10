"""输出：带红框的截图和 Excel 问题清单，格式和人工 QC 的清单一致，另加"检出方式""复核结论"两列。"""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from pathlib import Path

from openpyxl import Workbook
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
from openpyxl.drawing.image import Image as XLImage
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation
from PIL import Image, ImageDraw

from gameqc.categories import CATEGORIES, SEVERITIES
from gameqc.models import Box, Issue, union

FONT = "Arial"
SHOT_W = 520
SEV_FILL = {"高": "F8CBAD", "中": "FCE4D6", "低": "FFF2CC"}
REVIEW_CHOICES = ("保留", "误报", "待定")
HEADERS = (
    "编号",
    "时间点",
    "界面",
    "问题类型",
    "严重度",
    "屏幕原文",
    "Reason（问题说明）",
    "建议修改",
    "检出方式",
    "复核结论",
    "截图文件",
    "截图",
)
WIDTHS = (6, 16, 14, 20, 8, 40, 50, 42, 10, 10, 12, 76)
MAX_TIMES = 6


def fmt_time(ms: int) -> str:
    s = ms // 1000
    return f"{s // 60:02d}:{s % 60:02d}"


def fmt_times(times_ms: Sequence[int]) -> str:
    labels = list(dict.fromkeys(fmt_time(t) for t in sorted(times_ms)))
    shown = "、".join(labels[:MAX_TIMES])
    return shown + (f" 等 {len(labels)} 处" if len(labels) > MAX_TIMES else "")


def crop_region(boxes: Sequence[Box], size: tuple[int, int]) -> Box:
    """问题位置周围留出足够上下文，截图里能看出是哪个界面。"""
    x0, y0, x1, y1 = union(list(boxes))
    w, h = size
    mx = max(w * 0.12, (x1 - x0) * 0.4)
    my = max(h * 0.12, (y1 - y0) * 0.8)
    return (max(0, int(x0 - mx)), max(0, int(y0 - my)), min(w, int(x1 + mx)), min(h, int(y1 + my)))


def render(issue: Issue, frame_path: Path, out: Path) -> tuple[int, int]:
    im = Image.open(frame_path).convert("RGB")
    boxes = issue.boxes or ((0, 0, im.width, im.height),)
    cx0, cy0, cx1, cy1 = crop_region(boxes, im.size)
    shot = im.crop((cx0, cy0, cx1, cy1))
    d = ImageDraw.Draw(shot)
    width = max(2, round(im.width / 480))
    for bx0, by0, bx1, by1 in boxes:
        pad = width + 2
        d.rectangle(
            [bx0 - cx0 - pad, by0 - cy0 - pad, bx1 - cx0 + pad, by1 - cy0 + pad],
            outline=(255, 30, 30),
            width=width,
        )
    out.parent.mkdir(parents=True, exist_ok=True)
    shot.save(out)
    return shot.size


def _style_header(ws, border: Border) -> None:
    for c, (h, w) in enumerate(zip(HEADERS, WIDTHS, strict=True), 1):
        cell = ws.cell(row=1, column=c, value=h)
        cell.font = Font(name=FONT, bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="305496")
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = border
        ws.column_dimensions[get_column_letter(c)].width = w
    ws.freeze_panes = "B2"


def _summary(wb: Workbook, last_row: int) -> None:
    sm = wb.create_sheet("汇总")
    rows: list[tuple[str, str | None]] = [("问题类型", "数量")]
    rows += [(cat, f"=COUNTIF('问题清单'!$D$2:$D${last_row},A{i})") for i, cat in enumerate(CATEGORIES, 2)]
    end = len(rows)
    rows.append(("合计", f"=SUM(B2:B{end})"))
    rows.append(("", None))
    sev_start = len(rows) + 1
    rows.append(("严重度", "数量"))
    rows += [
        (s, f"=COUNTIF('问题清单'!$E$2:$E${last_row},A{sev_start + 1 + i})") for i, s in enumerate(SEVERITIES)
    ]
    rows.append(("", None))
    rev_start = len(rows) + 1
    rows.append(("复核结论", "数量"))
    rows += [
        (s, f"=COUNTIF('问题清单'!$J$2:$J${last_row},A{rev_start + 1 + i})")
        for i, s in enumerate(REVIEW_CHOICES)
    ]
    rows.append(("未复核", f"=COUNTA('问题清单'!$A$2:$A${last_row})-SUM(B{rev_start + 1}:B{rev_start + 3})"))
    bold = {1, end + 1, sev_start, rev_start}
    for r, (a, b) in enumerate(rows, 1):
        sm.cell(row=r, column=1, value=a or None).font = Font(name=FONT, size=10, bold=r in bold)
        if b is not None:
            sm.cell(row=r, column=2, value=b).font = Font(name=FONT, size=10, bold=r in bold)
    sm.column_dimensions["A"].width = 28
    sm.column_dimensions["B"].width = 10


def _notes(wb: Workbook, notes: Sequence[tuple[str, str]]) -> None:
    ws = wb.create_sheet("说明")
    for i, (k, v) in enumerate(notes, 1):
        ws.cell(row=i, column=1, value=k).font = Font(name=FONT, bold=True)
        cell = ws.cell(row=i, column=2, value=v)
        cell.font = Font(name=FONT)
        cell.alignment = Alignment(wrap_text=True, vertical="top")
    ws.column_dimensions["A"].width = 14
    ws.column_dimensions["B"].width = 110


def _write_cell(ws, row: int, col: int, value: object, **kwargs) -> None:
    """写纯文本单元格：去掉控制字符，防止公式注入。"""
    if isinstance(value, str):
        value = ILLEGAL_CHARACTERS_RE.sub("", value)
        if value.startswith("="):
            cell = ws.cell(row=row, column=col, value=value)
            cell.data_type = "s"
        else:
            cell = ws.cell(row=row, column=col, value=value)
    else:
        cell = ws.cell(row=row, column=col, value=value)
    for k, v in kwargs.items():
        setattr(cell, k, v)


def write_report(
    issues: Sequence[Issue],
    frame_path: Callable[[int], Path],
    out_dir: Path,
    notes: Sequence[tuple[str, str]],
    name: str = "QC问题清单_自动检出.xlsx",
) -> Path:
    """frame_path(index) 返回抽帧图片路径。"""
    shot_dir = out_dir / "截图"
    # 删掉上一次生成的截图，防止旧文件残留
    if shot_dir.exists():
        for old in shot_dir.glob("QC_*.png"):
            old.unlink()
    wb = Workbook()
    ws = wb.active
    ws.title = "问题清单"
    thin = Side(style="thin", color="BFBFBF")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)
    _style_header(ws, border)
    review = DataValidation(type="list", formula1='"' + ",".join(REVIEW_CHOICES) + '"', allow_blank=True)
    ws.add_data_validation(review)
    for n, issue in enumerate(issues, 1):
        r = n + 1
        shot_name, size = "", None
        if issue.frame is not None:
            shot_name = f"QC_{n:03d}.png"
            size = render(issue, frame_path(issue.frame), shot_dir / shot_name)
        values = (
            n,
            fmt_times(issue.times_ms),
            issue.ui,
            issue.category,
            issue.severity,
            issue.text,
            issue.reason,
            issue.fix,
            issue.method,
            None,
            shot_name,
        )
        for c, v in enumerate(values, 1):
            _write_cell(
                ws,
                r,
                c,
                v,
                font=Font(name=FONT, size=10),
                alignment=Alignment(vertical="top", wrap_text=True),
                border=border,
            )
        ws.cell(row=r, column=5).fill = PatternFill("solid", fgColor=SEV_FILL[issue.severity])
        review.add(f"J{r}")
        ws.cell(row=r, column=12).border = border
        if size:
            img = XLImage(str(shot_dir / shot_name))
            img.width, img.height = SHOT_W, int(size[1] * SHOT_W / size[0])
            ws.add_image(img, f"L{r}")
            ws.row_dimensions[r].height = max(90, img.height * 0.75 + 6)
        else:
            ws.row_dimensions[r].height = 60
    last = max(2, len(issues) + 1)
    ws.auto_filter.ref = f"A1:K{last}"
    _summary(wb, max(200, last))
    _notes(wb, notes)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / name
    tmp_path = path.with_suffix(".tmp")
    wb.save(tmp_path)
    os.replace(tmp_path, path)
    return path
