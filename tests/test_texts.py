from conftest import block, frame, group, line

from gameqc.models import OcrLine
from gameqc.texts import build_blocks, group_blocks, is_stable, letters, norm, stable_share


def test_norm_keeps_letters_digits_and_han():
    assert norm("  Lv. 1 — Upgrade!  ") == "lv 1 upgrade"
    assert norm("残留中文 OK") == "残留中文 ok"


def test_letters_counts_latin_and_han():
    assert letters("Lv. 10 中文") == 4


def test_build_blocks_stacks_left_aligned_lines():
    f = frame(
        0,
        [
            line("You can go back now. If the route is", 454, 298, h=18),
            line("ally forces wait at the base now", 454, 316, h=18),
            line("it out.", 456, 338, h=12),
            line("Skipper Rho", 305, 369, h=28),
        ],
    )
    blocks = build_blocks(f)
    texts = sorted(b.text for b in blocks)
    assert texts == [
        "Skipper Rho",
        "You can go back now. If the route is ally forces wait at the base now it out.",
    ]


def test_build_blocks_stacks_centered_lines_and_skips_symbols():
    f = frame(
        0,
        [
            line("*Exploratio", 501, 82, 554, h=18),
            OcrLine("Path", (518, 110, 544, 120)),
            line("Event", 577, 85, 611, h=15),
            line("•••", 300, 300),
        ],
    )
    blocks = {b.text for b in build_blocks(f)}
    assert blocks == {"*Exploratio Path", "Event"}


def test_build_blocks_joins_a_row_split_in_two():
    f = frame(0, [line("Charge the", 100, 50, 170), line("front gate", 178, 50, 250)])
    assert [b.text for b in build_blocks(f)] == ["Charge the front gate"]


def test_block_text_joins_hyphenated_lines():
    b = block(0, [line("super-", 10, 10), line("heroes", 10, 28)])
    assert b.text == "super-heroes"
    assert b.box == (10, 10, 52, 42)


def test_group_blocks_merges_typewriter_and_occluded_versions():
    full = "You can go back and check the zone"
    frames = [
        frame(0, [line("You", 100, 100)]),
        frame(1, [line("You can go", 100, 100)]),
        frame(2, [line(full, 100, 100)]),
        frame(3, [line(full, 100, 100)]),
        frame(4, [line("u can go back and check the zone", 114, 100)]),
        frame(5, [line(full, 100, 100)]),
    ]
    groups = group_blocks(frames)
    assert len(groups) == 1
    g = groups[0]
    assert g.text == full
    assert len(g.blocks) == 6
    assert g.times_ms == (0, 500, 1000, 1500, 2000, 2500)


def test_group_blocks_keeps_different_lines_apart_and_drops_symbols():
    frames = [
        frame(0, [line("Kira! Good work, you reached the signal.", 100, 300), line("1 2", 10, 10)]),
        frame(1, [line("No signal from the base ally, we stand by.", 100, 300)]),
    ]
    groups = group_blocks(frames)
    assert [g.text for g in groups] == [
        "Kira! Good work, you reached the signal.",
        "No signal from the base ally, we stand by.",
    ]


def test_group_blocks_starts_new_group_after_long_gap():
    frames = [frame(0, [line("Daily Tasks", 10, 10)]), frame(100, [line("Daily Tasks", 10, 10)])]
    assert len(group_blocks(frames)) == 2


def test_representative_is_majority_full_version():
    g = group_blocks(
        [
            frame(0, [line("Deploy 3 characters", 50, 50)]),
            frame(1, [line("Depioy 3 characters", 50, 50)]),
            frame(2, [line("Deploy 3 characters", 50, 50)]),
        ]
    )[0]
    assert g.text == "Deploy 3 characters"


def test_is_stable_needs_majority_and_two_frames():
    g = group(["HP Boost+8.0%", "HP Boost+8.0%", "HP Boost +8.0%"])
    assert stable_share(g, "Boost+") == 2 / 3
    assert is_stable(g, "Boost+")
    assert not is_stable(g, "Boost+", share=0.8)
    single = group(["Good job", "Good j"])
    assert not is_stable(single, "job")
