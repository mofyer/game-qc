import pytest
from openpyxl import Workbook

from gameqc.compare import Row, compare, format_result, parse_times, read_rows


def _book(path, rows):
    wb = Workbook()
    ws = wb.active
    ws.title = "问题清单"
    ws.append(["编号", "时间点", "界面", "问题类型", "严重度", "屏幕原文"])
    for r in rows:
        ws.append(r)
    wb.save(path)


def test_parse_times():
    assert parse_times("00:20、00:28；对照 01:27") == (20, 28, 87)
    assert parse_times("01:07–01:10") == (67, 70)
    assert parse_times(None) == ()


def test_compare_and_read(tmp_path):
    manual, auto = tmp_path / "m.xlsx", tmp_path / "a.xlsx"
    _book(
        manual,
        [
            [1, "00:20", "", "UI 重叠", "中", "hand"],
            [2, "01:00", "", "拼写 - Spelling", "低", "god"],
            [3, "02:00", "", "其他 - Other", "低", "x"],
            [None, None, None, None, None, None],
        ],
    )
    _book(
        auto, [[1, "00:22", "", "UI 重叠", "中", "hand"], [2, "00:59", "", "标点 - Punctuation", "低", "god"]]
    )
    m, a = read_rows(manual), read_rows(auto)
    assert m[0] == Row(1, (20,), "UI 重叠", "hand") and len(m) == 3
    result = compare(m, a)
    assert [r[0].no for r in result["检出"]] == [1]
    assert [r[0].no for r in result["位置对、类型不同"]] == [2]
    assert [r[0].no for r in result["漏检"]] == [3]
    text = format_result(result, len(a))
    assert text.startswith("人工 3 条，自动 2 条；检出 1 条（33%）") and "→ 自动 #1" in text


def test_read_rows_missing_sheet(tmp_path):
    """缺陷9：缺少"问题清单" sheet 时抛带中文说明的 CompareError，不打 traceback。"""
    from gameqc.compare import CompareError, read_rows

    p = tmp_path / "bad.xlsx"
    wb = Workbook()
    wb.active.title = "其他页"
    wb.save(p)
    with pytest.raises(CompareError, match="问题清单"):
        read_rows(p)


def test_read_rows_missing_columns(tmp_path):
    """缺陷9：缺少必要列时抛带中文说明的 CompareError。"""
    from gameqc.compare import CompareError, read_rows

    p = tmp_path / "nocol.xlsx"
    wb = Workbook()
    ws = wb.active
    ws.title = "问题清单"
    ws.append(["编号", "时间点"])  # 缺 "问题类型" 和 "屏幕原文"
    wb.save(p)
    with pytest.raises(CompareError, match="缺少列"):
        read_rows(p)


def test_read_rows_skips_non_integer_rows(tmp_path):
    """缺陷9：编号不是整数的行（如合计行）应跳过，而不是抛异常。"""
    from gameqc.compare import Row, read_rows

    p = tmp_path / "total.xlsx"
    _book(
        p,
        [
            [1, "00:10", "", "拼写 - Spelling", "低", "god"],
            ["合计", None, None, None, None, None],
        ],
    )
    rows = read_rows(p)
    assert len(rows) == 1 and rows[0] == Row(1, (10,), "拼写 - Spelling", "god")


def test_cli_compare_bad_sheet_returns_1(tmp_path, capsys):
    """缺陷9：compare 子命令读到坏文件时返回 1 并打中文提示，不打 traceback。"""
    from gameqc import cli

    p = tmp_path / "bad.xlsx"
    wb = Workbook()
    wb.active.title = "其他"
    wb.save(p)
    ret = cli.main(["compare", str(p), str(p)])
    assert ret == 1
    err = capsys.readouterr().err
    assert "问题清单" in err and "Traceback" not in err


def test_compare_needs_same_text_when_both_have_words():
    manual = [Row(4, (20,), "不地道 - Naturalness", "You can go back now. If the route is open")]
    other = Row(1, (21,), "不地道 - Naturalness", "Instance Target Give all allies the bonus")
    same = Row(2, (22,), "不地道 - Naturalness", "You can go back now. The route is open")
    desc = [Row(5, (20,), "UI 重叠", "引导气泡压住 Strength 标签")]
    assert compare(manual, [other])["漏检"][0][0].no == 4
    assert compare(manual, [other, same])["检出"][0][1] == [same]
    # 人工写的是描述、英文词少：只比时间和类型
    assert compare(desc, [Row(3, (21,), "UI 重叠", "Ally Bonus")])["检出"]
