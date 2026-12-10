from dataclasses import replace

from conftest import group

from gameqc import categories as C
from gameqc.rules import consistency


def test_expansions_stop_at_punctuation():
    text = "the Stellar Operations Network for Interstellar Commerce. I am here"
    assert consistency._expansions(text) == [
        ("Stellar Operations Network for Interstellar Commerce", "SONIC")
    ]


def test_acronym_and_full_name(ctx):
    issues = consistency.check_acronyms(
        [
            group(["Tap to reach the S.O.N.I.C. Base"] * 2, gid=1),
            group(["This is the Stellar Operations Network for Interstellar Commerce"] * 2, gid=2, start=10),
            group(["The U.S. Army is here"] * 2, gid=3, start=20),
        ],
        ctx,
    )
    [issue] = issues
    assert issue.category == C.INCONSISTENCY and issue.group == 2
    assert issue.text == (
        "Stellar Operations Network for Interstellar Commerce ｜ Tap to reach the S.O.N.I.C. Base"
    )
    assert issue.text.startswith(
        "Stellar Operations Network for Interstellar Commerce ｜ Tap to reach the S.O.N.I.C. Base"
    )
    assert issue.times_ms == (0, 500, 5000, 5500)


def test_abbreviation_and_full_word(ctx):
    groups = [group(["All allies' Atk +6%"] * 2, gid=1), group(["Attack Bonus+8.0%"] * 2, gid=2)]
    [issue] = consistency.check_abbreviations(groups, ctx)
    assert issue.text == "Atk ｜ Attack"
    assert consistency.check_abbreviations(groups[:1], ctx) == []


def test_number_spacing(ctx):
    issues = consistency.check_number_spacing(
        [
            group(["Lv.1 Luminar"] * 2, gid=1, y0=100),
            group(["Surge Blade Lv. 10"] * 2, gid=2, y0=200),
            group(["Lv. 3 only"] * 2, gid=3, y0=300),
        ],
        ctx,
    )
    [issue] = issues
    assert "`Lv.1`" in issue.reason and "`Lv. 10`" in issue.reason


def test_case_variants(ctx):
    issues = consistency.check_case_variants(
        [
            group(["Attack Bonus"] * 2, gid=1),
            group(["Attack bonus"] * 2, gid=2),
            group(["Daily Tasks"] * 2, gid=3),
        ],
        ctx,
    )
    [issue] = issues
    assert issue.text == "Attack Bonus ｜ Attack bonus"


def test_glossary_case_and_missing_term(ctx):
    gctx = replace(ctx, glossary=(("灼烧", "Burn"), ("回合", "Turn")))
    g1 = group(["adds 1 charge of burn"] * 2, gid=1)
    g2 = replace(group(["lasts for one round"] * 2, gid=2), source="持续 1 回合")
    issues = consistency.check_glossary([g1, g2], gctx)
    reasons = sorted(i.reason for i in issues)
    assert any("`burn`" in r for r in reasons)
    assert any("“回合”" in r for r in reasons)


def test_check_all(ctx):
    assert consistency.check_all([group(["Daily Tasks"] * 2)], ctx) == []


def test_number_spacing_by_screen_place(ctx):
    from conftest import block, line

    from gameqc.models import TextGroup

    def g(gid, frames, x, text):
        blocks = tuple(block(i, [line(text(i), x, 50)]) for i in frames)
        return TextGroup(gid=gid, text=blocks[0].text, block=blocks[0], blocks=blocks)

    title = g(1, [10, 11], 300, lambda i: "Lv.1")
    # 同一组里混着另一处位置的 Lv. 1，且偶尔被认丢空格（识别误差，不算一种写法）
    card = g(2, range(20, 26), 800, lambda i: "Lv.1" if i == 22 else "Lv. 1")
    [issue] = consistency.check_number_spacing([title, card], ctx)
    assert issue.text == "Lv.1 ｜ Lv. 1" and issue.frame == 10 and issue.boxes == ((300, 50, 328, 64),)
    noisy = g(3, range(30, 36), 800, lambda i: "Lv.1" if i == 32 else "Lv. 1")
    assert consistency.check_number_spacing([noisy], ctx) == []
