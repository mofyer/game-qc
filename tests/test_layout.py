from conftest import block, frame, group, line

from gameqc import categories as C
from gameqc.models import TextGroup
from gameqc.rules import layout

L1 = "You can go back now. If the route is"
L2 = "ally forces wait at the base now"


def _dialog(gid, rows_per_frame, start=0):
    blocks = tuple(
        block(start + i, [line(t, x, 300 + k * 18, h=16) for k, (t, x) in enumerate(rows)])
        for i, rows in enumerate(rows_per_frame)
    )
    rep = blocks[0]
    return TextGroup(gid=gid, text=rep.text, block=rep, blocks=blocks)


def test_hidden_chars_ignores_typewriter_tail():
    assert layout._hidden_chars("ally forces wa", "y forces wa") == 3
    assert layout._hidden_chars("ally forces wa", "ally fo") == 0


def test_occlusion_clusters_repeated_hits_in_same_area(ctx):
    a = _dialog(1, [[(L1, 454), (L2, 454)], [(L1, 454), ("y forces wait at the base now", 474)]])
    b = _dialog(
        2,
        [[("We lost signal for the base now", 454)], [("lost signal for the base now", 480)]],
        start=20,
    )
    [issue] = layout.check_occlusion([a, b], ctx)
    assert issue.category == C.UI_OVERLAP
    assert "2 帧" in issue.reason and "涉及 2 段文字" in issue.reason
    assert issue.times_ms == (500, 10500)


def test_occlusion_needs_two_frames_and_ignores_scrolling(ctx):
    once = _dialog(1, [[(L1, 454), (L2, 454)], [(L1, 454), ("y forces wait at the base now", 474)]])
    assert layout.check_occlusion([once], ctx) == []
    scrolled = _dialog(
        2,
        [
            [(L1, 454), (L2, 454)],
            [(L1, 454), ("Give all allies the bonus now", 454)],
            [(L1, 454), ("Units at the front row here", 454)],
        ],
    )
    assert layout.check_occlusion([scrolled], ctx) == []


def test_occlusion_shifted_box_counts_two_missing_letters(ctx):
    rows = [
        [(L1, 454)],
        [("u can go back now. If the route is", 470)],
        [("u can go back now. If the route is", 470)],
    ]
    [issue] = layout.check_occlusion([_dialog(1, rows)], ctx)
    assert "`u can go back now. If the route is`" in issue.reason


def _popup(extra):
    return [line("Your current exploration will be saved when", 342, 186, 616), *extra]


def test_covered_finds_toast_over_popup_across_blank_frames(ctx):
    gone = line("your data will be saved. Leave now?", 378, 204, 582)
    toast = line("A new path to Driftport is now unlocked.", 342, 210, 618)
    frames = [
        frame(0, _popup([gone])),
        frame(1, []),
        frame(2, []),
        frame(3, _popup([toast])),
        frame(4, _popup([toast])),
    ]
    [issue] = layout.check_covered(frames, ctx)
    assert issue.frame == 3 and issue.times_ms == (1500,)
    assert "盖住了 your data will be saved" in issue.text


def test_covered_ignores_dialog_change_and_brief_flash(ctx):
    a = [
        line("No ally has come back from the base yet", 400, 300),
        line("after the base sent the signal back", 400, 318),
    ]
    b = [line("There are supply boxes at the path now", 400, 300), line("over there for you", 400, 318)]
    assert layout.check_covered([frame(0, a), frame(1, b), frame(2, b)], ctx) == []
    gone = line("your data will be saved. Leave now?", 378, 204, 582)
    toast = line("A new path to Driftport is now unlocked.", 342, 210, 618)
    flash = [frame(0, _popup([gone])), frame(1, _popup([toast])), frame(2, _popup([gone]))]
    assert layout.check_covered(flash, ctx) == []


def test_text_overlap_needs_real_overlap_for_two_frames(ctx):
    a, b = line("Reward Progress", 100, 100), line("Daily Tasks now", 110, 102)
    stacked = line("the crisis", 100, 112)
    frames = [frame(0, [a, b, stacked]), frame(1, [a, b, stacked]), frame(2, [a, line("Reward", 100, 100)])]
    [issue] = layout.check_text_overlap(frames, ctx)
    assert issue.text == "Daily Tasks now ｜ Reward Progress"
    assert layout.check_text_overlap(frames[:1], ctx) == []


def test_edges_and_cut_words(ctx):
    edge = group(["Give all allies the bonus here"] * 2, x0=0)
    inside = group(["Give all allies the bonus here"] * 2, x0=200, gid=1)
    [issue] = layout.check_edges([edge, inside], ctx)
    assert issue.category == C.TRUNCATED
    cut = group(["imate animation once per day"] * 2, gid=2)
    tail = group(["Give the same animation reward to activat"] * 2, gid=3)
    whole = group(["animate the same animation per day"] * 2, gid=4)
    issues = layout.check_cut_words(
        [cut, tail, whole],
        ctx.__class__(size=ctx.size, dictionary=ctx.dictionary.with_words(["animate", "activate", "above"])),
    )
    reasons = {i.group: i.reason for i in issues}
    assert set(reasons) == {2, 3}
    assert "开头 `imate`" in reasons[2] and "结尾 `activat`" in reasons[3]


def test_check_all_combines(ctx):
    assert layout.check_all([], [], ctx) == []


def test_cut_start_uses_words_seen_elsewhere(ctx):
    rare = ctx.__class__(size=ctx.size, dictionary=ctx.dictionary.with_words(["loy", "above", "activate"]))
    cut = group(["loy the same animation now to activate"] * 2, gid=1)
    full = group(["We deploy the same animation now"] * 2, gid=2, start=10)
    [issue] = layout.check_cut_words([cut, full], rare)
    assert "开头 `loy`" in issue.reason
    # 别处句子中间正常用到了这个词：是真词，不报
    used = group(["give the loy to the team"] * 2, gid=3, start=20)
    assert layout.check_cut_words([cut, full, used], rare) == []
