from conftest import line

from gameqc import categories as C
from gameqc.models import Block, TextGroup
from gameqc.rules.linebreak import check_line_breaks, find_breaks, split_fragments


def _group(lines, frames=2):
    blocks = tuple(Block(frame=i, t_ms=i * 500, lines=tuple(lines)) for i in range(frames))
    return TextGroup(gid=0, text=blocks[0].text, block=blocks[0], blocks=blocks)


def test_word_split_across_visible_lines(dictionary):
    g = _group([line("Explor", 100, 100), line("ation Path", 100, 116)])
    [br] = find_breaks(g, dictionary)
    assert br.word == "exploration" and br.fragment == "Explor"


def test_word_split_with_missing_middle_line(ctx):
    g = _group([line("*Exploratio", 501, 82, 554, h=18), line("Path", 518, 110, 544, h=10)])
    [issue] = check_line_breaks([g], ctx)
    assert issue.category == C.LINE_BREAK
    assert issue.text == "*Exploratio / Path"
    assert "`exploration`" in issue.reason and "`n`" in issue.reason
    assert len(issue.boxes) == 2
    assert split_fragments(g, ctx.dictionary) == {"Exploratio"}


def test_orphan_letter_and_leading_punctuation(dictionary):
    g = _group([line("Claw damage", 100, 100), line("e", 100, 116), line(". Go now", 100, 132)])
    details = [br.detail for br in find_breaks(g, dictionary)]
    assert any("字母 `e`" in d for d in details)
    assert any("标点 `.`" in d for d in details)


def test_no_break_for_normal_wrapping(ctx):
    g = _group([line("Give all allies the bonus", 100, 100), line("to deploy at the base", 100, 116)])
    assert check_line_breaks([g], ctx) == []
    tight = _group([line("Exploratio", 100, 100), line("Path", 100, 114)])
    assert check_line_breaks([tight], ctx) == []  # 两行之间没有一行的空隙
