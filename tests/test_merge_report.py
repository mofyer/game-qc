from openpyxl import load_workbook
from PIL import Image

from gameqc import categories as C
from gameqc.categories import default_severity
from gameqc.merge import merge
from gameqc.models import Issue
from gameqc.report import crop_region, fmt_times, render, write_report


def _issue(
    cat=C.GRAMMAR, text="Some text", group=1, method="规则", times=(1000,), topic="", frame=0, reason="原因"
):
    return Issue(
        category=cat,
        severity=default_severity(cat),
        text=text,
        reason=reason,
        fix="改法",
        times_ms=times,
        frame=frame,
        boxes=((10, 10, 60, 30),),
        ui="画面左上",
        method=method,
        group=group,
        topic=topic,
    )


def test_default_severity_rejects_unknown():
    assert default_severity(C.UI_OVERLAP) == "中" and default_severity(C.SPELLING) == "低"
    try:
        default_severity("不存在")
    except ValueError as e:
        assert "未知" in str(e)
    else:
        raise AssertionError


def test_merge_prefers_rules_and_combines_same_method():
    issues = [
        _issue(method="大模型", reason="模型说的"),
        _issue(method="规则", reason="规则说的", times=(2000,)),
        _issue(cat=C.MISSING_SPACE, group=2, topic="Bonus+", times=(5000,), reason="A"),
        _issue(cat=C.MISSING_SPACE, group=3, topic="Bonus+", times=(6000,), reason="B"),
        _issue(cat=C.NATURALNESS, group=4, method="大模型", reason="一", times=(9000,)),
        _issue(cat=C.NATURALNESS, group=4, method="大模型", reason="二", times=(9000,)),
        _issue(cat=C.PUNCTUATION, group=5, text="Same line", times=(3000,)),
        _issue(cat=C.PUNCTUATION, group=6, text="Same line", times=(8000,)),
    ]
    out = merge(issues)
    grammar = next(i for i in out if i.category == C.GRAMMAR)
    assert grammar.reason == "规则说的" and grammar.times_ms == (1000, 2000)
    space = next(i for i in out if i.category == C.MISSING_SPACE)
    assert space.reason == "A" and space.times_ms == (5000, 6000)
    nat = next(i for i in out if i.category == C.NATURALNESS)
    assert nat.reason == "一；二"
    punct = next(i for i in out if i.category == C.PUNCTUATION)
    assert punct.times_ms == (3000, 8000)
    assert [i.first_ms for i in out] == sorted(i.first_ms for i in out)


def test_fmt_times_and_crop():
    assert fmt_times([65000, 65400, 3000]) == "00:03、01:05"
    many = fmt_times([i * 1000 for i in range(10)])
    assert many.endswith("等 10 处") and many.count("、") == 5
    assert crop_region([(100, 100, 120, 110)], (960, 432)) == (0, 48, 235, 161)


def test_render_and_write_report(tmp_path):
    frame_png = tmp_path / "f_00000.png"
    Image.new("RGB", (320, 180), "white").save(frame_png)
    out = tmp_path / "shot.png"
    w, h = render(_issue(), frame_png, out)
    assert out.exists() and (w, h) == Image.open(out).size
    issues = [_issue(), _issue(cat=C.VO_SUBTITLE, frame=None, group=2, text="No frame")]
    notes = [("检查对象", "测试")]
    path = write_report(issues, lambda i: frame_png, tmp_path / "out", notes)
    wb = load_workbook(path)
    ws = wb["问题清单"]
    assert [c.value for c in ws[1]][:4] == ["编号", "时间点", "界面", "问题类型"]
    assert ws["D2"].value == C.GRAMMAR and ws["K2"].value == "QC_001.png" and ws["K3"].value is None
    assert len(ws._images) == 1
    assert (tmp_path / "out" / "截图" / "QC_001.png").exists()
    summary = wb["汇总"]
    assert summary["B2"].value.startswith("=COUNTIF('问题清单'!$D$2:$D$200")
    assert wb["说明"]["B1"].value == "测试"


def test_write_report_atomic_no_tmp_leftover(tmp_path):
    """缺陷3：write_report 应先写临时文件再替换，不留 .xlsx.tmp 残留。"""
    frame_png = tmp_path / "f_00000.png"
    Image.new("RGB", (320, 180), "white").save(frame_png)
    out = tmp_path / "out"
    path = write_report([_issue(frame=None)], lambda i: frame_png, out, [])
    assert path.exists()
    assert not path.with_suffix(".tmp").exists()


def test_write_report_no_formula_injection(tmp_path):
    """缺陷6：以 "=" 开头的文字不得被 openpyxl 解释为公式。"""
    frame_png = tmp_path / "f_00000.png"
    Image.new("RGB", (320, 180), "white").save(frame_png)
    out = tmp_path / "out"
    eq_text = "=SUM(A1:A10)"
    path = write_report(
        [_issue(text=eq_text, reason=eq_text, frame=None)],
        lambda i: frame_png,
        out,
        [],
    )
    wb = load_workbook(path)
    ws = wb["问题清单"]
    # 屏幕原文列（F=6）和说明列（G=7）的值应为纯字符串，不是公式结果
    assert ws.cell(row=2, column=6).value == eq_text
    assert ws.cell(row=2, column=7).value == eq_text


def test_write_report_clears_old_screenshots(tmp_path):
    """缺陷7：write_report 每次运行前删掉截图目录里的旧 QC_*.png。"""
    frame_png = tmp_path / "f_00000.png"
    Image.new("RGB", (320, 180), "white").save(frame_png)
    out = tmp_path / "out"
    # 第一次：生成 2 条带截图的问题
    write_report(
        [_issue(), _issue(group=2, times=(2000,))],
        lambda i: frame_png,
        out,
        [],
    )
    shots_after_first = set((out / "截图").glob("QC_*.png"))
    assert len(shots_after_first) == 2

    # 第二次：只有 1 条带截图的问题
    write_report([_issue()], lambda i: frame_png, out, [])
    shots_after_second = set((out / "截图").glob("QC_*.png"))
    assert len(shots_after_second) == 1  # 旧的 QC_002.png 应被删掉


def test_merge_drops_model_issue_already_explained_by_rule():
    rule = _issue(cat=C.TRUNCATED, reason="开头 `loy` 是半个词，前面的字母被裁掉了")
    model = _issue(cat=C.SPELLING, method="大模型", reason="`loy`：拼错了，应为 Deploy")
    other = _issue(cat=C.NATURALNESS, method="大模型", reason="`the above`：生硬")
    assert [i.category for i in merge([model, rule, other])] == [C.NATURALNESS, C.TRUNCATED]


def test_merge_keeps_ungrouped_visual_issues_apart():
    def shot(frame, box):
        return Issue(
            C.UI_OVERLAP,
            "低",
            "（画面元素）",
            "被挡住",
            "",
            (frame * 500,),
            frame,
            (box,),
            method="大模型看图",
        )

    a, b = shot(40, (10, 10, 50, 30)), shot(80, (300, 200, 360, 220))
    merged = merge([a, b, shot(40, (10, 10, 50, 30))])
    assert merged == [a, b]  # 不同画面各一条，红框不会拼到一起；同一帧同一处的重复只留一条
