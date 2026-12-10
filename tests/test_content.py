from conftest import group, multi_line_group

from gameqc import categories as C
from gameqc.rules import content


def test_untranslated_han_key_and_placeholder(ctx):
    issues = content.check_untranslated(
        [
            group(["奖励 Reward", "奖励 Reward"], gid=1),
            group(["UI_BTN_CONFIRM", "UI_BTN_CONFIRM"], gid=2),
            group(["Gain {0} stacks", "Gain {0} stacks"], gid=3),
            group(["Daily Tasks", "Daily Tasks"], gid=4),
        ],
        ctx,
    )
    cats = {(i.group, i.category) for i in issues}
    assert cats == {(1, C.UNTRANSLATED), (2, C.UNTRANSLATED), (3, C.SEMANTIC)}
    han = next(i for i in issues if i.group == 1)
    assert "奖励" in han.reason and han.severity == "中" and han.frame == 0


def test_untranslated_ignores_one_off_noise(ctx):
    assert content.check_untranslated([group(["奖励 Reward", "Reward", "Reward"])], ctx) == []


def test_missing_space_and_topic(ctx):
    issues = content.check_missing_space(
        [
            group(["DEF Boost+8.0% ATK Boost+8.0%"] * 2, gid=1),
            group(["ATK,DEF and Speed"] * 2, gid=2),
            group(["Done.Next stage"] * 2, gid=3),
            group(["Skill Description"] * 2, gid=4),
            group(["SkillDescription"] * 2, gid=5),
        ],
        ctx,
    )
    assert {i.group for i in issues} == {1, 2, 3, 5}
    bonus = next(i for i in issues if i.group == 1)
    assert bonus.topic == "Boost+" and "`Boost+`" in bonus.reason


def test_semantic_plural_rules(ctx):
    issues = content.check_semantic(
        [
            group(["adds 1 charge(s) of Burn for 1 Round(s)"] * 2, gid=1),
            group(["lasts 1 turns"] * 2, gid=2),
            group(["hits 3 time"] * 2, gid=3),
            group(["deals 2 other damage and 1 bonus"] * 2, gid=4),
        ],
        ctx,
    )
    assert {i.group for i in issues} == {1, 2, 3}
    first = next(i for i in issues if i.group == 1)
    assert first.topic == "(s)" and "(s)" in first.reason
    assert next(i for i in issues if i.group == 2).topic == ""


def test_punctuation_doubles_and_brackets(hires_ctx, ctx):
    groups = [
        group(["Wait,, go now"] * 2, gid=1),
        group(["Gain power (for 2 turns"] * 2, gid=2),
        group(["Wait.. go now"] * 2, gid=3),
        group(["Is it there ?"] * 2, gid=4),
        group(["Wait... go now"] * 2, gid=5),
    ]
    assert {i.group for i in content.check_punctuation(groups, hires_ctx)} == {1, 2, 3, 4}
    # 低分辨率下点和空格不可靠，不报
    assert {i.group for i in content.check_punctuation(groups, ctx)} == {1, 2}


def test_spelling_reports_stable_one_letter_typos(hires_ctx):
    issues = content.check_spelling(
        [
            group(["the enemy will calm the storm"] * 3, gid=1),
            group(["you have to chek the progress now"] * 3, gid=2),
        ],
        hires_ctx.__class__(size=hires_ctx.size, dictionary=hires_ctx.dictionary.with_words(["check"])),
    )
    assert [(i.group, i.category) for i in issues] == [(2, C.SPELLING)]
    assert "`chek`" in issues[0].reason and issues[0].fix == "改为 check"


def test_spelling_skips_ocr_like_on_low_res_and_noise(ctx, hires_ctx):
    typo = [group(["the enemy will defeat the bosa to win"] * 3, gid=1)]
    assert content.check_spelling(typo, hires_ctx)
    ocr_like = [group(["you have to deploy the characters to the enemi row"] * 3, gid=2)]
    # enemi → enemy：i/y 不是易混字母，高低分辨率都报
    assert content.check_spelling(ocr_like, ctx)
    confusable = [group(["check the Progvess of the team now"] * 3, gid=3)]
    assert content.check_spelling(confusable, ctx) == []
    assert "识别误差" in content.check_spelling(confusable, hires_ctx)[0].reason
    one_frame = [group(["the enemy will defeat the bosa to win"], gid=4)]
    assert content.check_spelling(one_frame, hires_ctx) == []


def test_spelling_skips_copies_shown_correctly_elsewhere(hires_ctx):
    clean = group(["Break through the line to calm the storm"] * 3, gid=1)
    broken = group(["Break through the lina to calm the storm"] * 3, gid=2, start=10)
    assert content.check_spelling([clean, broken], hires_ctx) == []


def test_spelling_skips_names_and_split_fragments(hires_ctx):
    names = [
        group(["then Kira will go to the base"] * 2, gid=1),
        group(["thank you Kira for the signal"] * 2, gid=2),
    ]
    assert content.check_spelling(names, hires_ctx) == []
    split = multi_line_group(["the Exploratio", "Path is now clear"], gap=12)
    assert content.check_spelling([split], hires_ctx) == []


def test_check_all_runs_every_rule(ctx):
    issues = content.check_all([group(["HP Boost+8.0% for 1 Round(s)"] * 2)], ctx)
    assert {i.category for i in issues} == {C.MISSING_SPACE, C.SEMANTIC}
