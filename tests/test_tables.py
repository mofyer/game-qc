import pytest
from conftest import group
from openpyxl import Workbook

from gameqc.tables import StringRow, TableError, load_glossary, load_strings, match_strings


def test_load_strings_from_csv_with_title_row(tmp_path):
    p = tmp_path / "strings.csv"
    p.write_text("说明,,\nKey,中文原文,英文译文\nUI_OK,确定,Confirm\nUI_X,,\n", encoding="utf-8-sig")
    assert load_strings(p) == (StringRow("UI_OK", "确定", "Confirm"),)


def test_load_strings_gbk_csv(tmp_path):
    p = tmp_path / "gbk.csv"
    p.write_bytes("原文,译文\n确定,Confirm\n".encode("gb18030"))
    assert load_strings(p) == (StringRow("", "确定", "Confirm"),)


def test_load_glossary_from_xlsx(tmp_path):
    wb = Workbook()
    ws = wb.active
    ws.append(["Source", "Target", "Note"])
    ws.append(["灼烧", "Burn", "状态"])
    ws.append(["空", None, None])
    p = tmp_path / "terms.xlsx"
    wb.save(p)
    assert load_glossary(p) == (("灼烧", "Burn"),)


def test_table_errors(tmp_path):
    with pytest.raises(TableError, match="找不到"):
        load_strings(tmp_path / "none.csv")
    bad = tmp_path / "a.txt"
    bad.write_text("x", encoding="utf-8")
    with pytest.raises(TableError, match="只支持"):
        load_strings(bad)
    nohead = tmp_path / "b.csv"
    nohead.write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(TableError, match="表头"):
        load_glossary(nohead)
    same = tmp_path / "c.csv"
    same.write_text("原文译文\n确定\n", encoding="utf-8")
    with pytest.raises(TableError, match="同一列"):
        load_glossary(same)


def test_match_strings_exact_and_fuzzy():
    table = (
        StringRow("K1", "你可以回去了。", "You can go back now."),
        StringRow("K2", "确定", "Confirm"),
    )
    groups = [
        group(["You can go back now"], gid=1),
        group(["You can go bak now."], gid=2),
        group(["Something else entirely"], gid=3),
    ]
    matched = match_strings(groups, table)
    assert [(g.key, g.source) for g in matched] == [
        ("K1", "你可以回去了。"),
        ("K1", "你可以回去了。"),
        ("", ""),
    ]


def test_load_strings_from_multisheet_xlsx(tmp_path):
    """缺陷8：xlsx 多 sheet 时每个 sheet 各自找表头，合并所有能找到表头的数据。"""
    from openpyxl import Workbook

    from gameqc.tables import StringRow, load_strings

    p = tmp_path / "multi.xlsx"
    wb = Workbook()
    # 第一个 sheet：有表头
    ws1 = wb.active
    ws1.title = "Sheet1"
    ws1.append(["Key", "Source", "Target"])
    ws1.append(["K1", "A", "B"])
    # 第二个 sheet：有不同的表头列名
    ws2 = wb.create_sheet("Sheet2")
    ws2.append(["原文", "译文"])
    ws2.append(["C", "D"])
    # 第三个 sheet：没有表头，应跳过
    ws3 = wb.create_sheet("NoHeader")
    ws3.append(["foo", "bar"])
    ws3.append(["1", "2"])
    wb.save(p)

    rows = load_strings(p)
    # 两个有效 sheet 的数据都应读到
    assert StringRow("K1", "A", "B") in rows
    assert StringRow("", "C", "D") in rows
    assert len(rows) == 2
