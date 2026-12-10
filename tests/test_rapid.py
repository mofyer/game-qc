"""跨平台文字识别（RapidOCR）：补回丢掉的空格、去掉图标误读的汉字、结果格式转换。"""

import sys
from types import SimpleNamespace

import pytest
from PIL import Image, ImageDraw, ImageFont

from gameqc import rapid
from gameqc.rapid import Char, icon_han, lines_from, respace, to_line
from gameqc.wordlist import Dictionary

D = Dictionary(frozenset("set sail harbor light sky farm done next hello world check".split()))


def chars_for(text, gaps=None, width=6.0, score=1.0):
    """按字宽造逐字位置。gaps 是 {非空白字符序号: 它后面的间隙}，没写的默认 0.5 像素。"""
    gaps = gaps or {}
    out, x = [], 0.0
    for i, ch in enumerate(c for c in text if not c.isspace()):
        out.append(Char(ch, x, x + width, score))
        x += width + gaps.get(i, 0.5)
    return out


def test_respace_restores_dropped_space_only_where_there_is_a_gap():
    assert respace("setsail.", chars_for("setsail.", {2: 3.0}), D) == "set sail."
    # 字母挨得紧：游戏里真的漏了空格，不能“补好”
    assert respace("setsail.", chars_for("setsail."), D) == "setsail."


def test_respace_only_splits_titled_words_at_camel_case():
    assert respace("HarborLight", chars_for("HarborLight", {5: 5.0}), D) == "Harbor Light"
    # 专有名词式的复合词（后半段小写）不拆
    assert respace("Skyfarm", chars_for("Skyfarm", {2: 5.0}), D) == "Skyfarm"


def test_respace_after_punctuation():
    assert respace("Done.Next", chars_for("Done.Next", {4: 4.0}), D) == "Done. Next"
    assert respace("Done.Next", chars_for("Done.Next"), D) == "Done.Next"
    assert respace("Lv.10", chars_for("Lv.10", {2: 4.0}), D) == "Lv.10"  # 标点后是数字：不动


def test_respace_keeps_text_it_cannot_line_up():
    assert respace("set sail now", chars_for("set sail now"), D) == "set sail now"
    assert respace("setsail", chars_for("set"), D) == "setsail"  # 字符位置对不上
    assert respace("setsail", [Char(c, 0, 0) for c in "setsail"], D) == "setsail"  # 没有字宽
    assert respace("set sail", chars_for("set sail", {2: 9.0}), D) == "set sail"  # 原来就有空格


def test_icon_han_tells_misread_icons_from_real_chinese():
    def han(text, scores):
        return [Char(c, 0, 1, s) for c, s in zip(text, scores, strict=True)]

    assert icon_han("食食食食会", han("食食食食会", (0.87, 0.25, 0.7, 0.24, 0.53)))  # 置信度低
    assert icon_han("古古古", han("古古古", (0.93, 0.92, 0.91)))  # 置信度够，但一排同一个字
    assert icon_han("十", han("十", (0.8,)))
    assert not icon_han("领取奖励", han("领取奖励", (1.0, 1.0, 1.0, 1.0)))
    assert not icon_han("背包已满请整理", han("背包已满请整理", (1.0, 1.0, 0.98, 1.0, 0.95, 1.0, 1.0)))
    assert not icon_han("Shop", chars_for("Shop"))


def test_to_line_cleans_text_and_boxes():
    quad = [[10, 20], [60, 18], [62, 40], [9, 42]]
    line = to_line(
        "Lv.1 食食", 0.81, quad, [*chars_for("Lv.1"), Char("食", 30, 34, 0.3), Char("食", 34, 38, 0.4)], D
    )
    assert line.text == "Lv.1" and line.box == (9, 18, 62, 42) and line.conf == 0.81
    assert to_line("食食", 0.6, quad, [Char("食", 0, 4, 0.3), Char("食", 4, 8, 0.2)], D) is None
    assert to_line("flat", 0.9, [[5, 5], [9, 5], [9, 5], [5, 5]], chars_for("flat"), D) is None  # 没有面积


def _quad(x0, x1):
    return [[x0, 0], [x1, 0], [x1, 10], [x0, 10]]


def test_lines_from_converts_engine_result():
    chars = chars_for("setsail.", {2: 3.0})
    words = (tuple((c.text, 0.9, _quad(c.x0, c.x1)) for c in chars), ())
    result = SimpleNamespace(
        txts=("setsail.", "Shop"), scores=(0.95, 0.9), boxes=[_quad(0, 40), _quad(50, 80)], word_results=words
    )
    assert [(ln.text, ln.box) for ln in lines_from(result, D)] == [
        ("set sail.", (0, 0, 40, 10)),
        ("Shop", (50, 0, 80, 10)),
    ]
    empty = SimpleNamespace(txts=None, scores=None, boxes=None, word_results=None)
    assert lines_from(empty, D) == []


def test_rapid_recognizer_wraps_engine_errors(monkeypatch, tmp_path):
    import rapidocr

    def broken(**_):
        raise OSError("onnxruntime 加载失败")

    monkeypatch.setattr(rapidocr, "RapidOCR", broken)
    with pytest.raises(RuntimeError, match="RapidOCR 启动失败"):
        rapid.rapid_recognizer(D)

    def crashing(path):
        raise ValueError("坏图")

    monkeypatch.setattr(rapidocr, "RapidOCR", lambda **_: crashing)
    with pytest.raises(RuntimeError, match="文字识别失败"):
        rapid.rapid_recognizer(D)(tmp_path / "x.png")

    monkeypatch.setitem(sys.modules, "rapidocr", None)
    with pytest.raises(RuntimeError, match="rapidocr"):
        rapid.rapid_recognizer(D)


def test_rapid_recognizer_reads_rendered_text(tmp_path):
    img = Image.new("RGB", (720, 140), "white")
    ImageDraw.Draw(img).text(
        (30, 40), "Hello world check", fill="black", font=ImageFont.load_default(size=48)
    )
    path = tmp_path / "f.png"
    img.save(path)
    lines = rapid.rapid_recognizer(D)(path)
    text = " ".join(ln.text for ln in lines).lower()
    assert "hello" in text and "check" in text  # 大字号时检测偶尔把一行切成重叠的两段，只看字认没认出来
