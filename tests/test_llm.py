import json
from dataclasses import replace

from conftest import group

from gameqc import categories as C
from gameqc.llm import ReplyCache, build_messages, candidates, parse_reply, review, split_batches, to_issues


class FakeChat:
    name = "fake"

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def complete(self, messages):
        self.calls.append(messages)
        return self.replies.pop(0)


def test_candidates_filter_short_garbage_and_duplicates(ctx):
    groups = [
        group(["Good work, ally, you received the signal here."], gid=1),
        group(["Daily Tasks"], gid=2),
        group(["xqz wvt rrp the"], gid=3),
        group(["Good work, ally, you received the signal"], gid=4),
    ]
    assert [g.gid for g in candidates(groups, ctx)] == [1]


def test_build_messages_includes_source_and_relevant_terms():
    g = replace(group(["Adds 1 charge of Burn"]), source="附加 1 层灼烧")
    msgs = build_messages([g], [("灼烧", "Burn"), ("护盾", "Shield")])
    user = msgs[1]["content"]
    assert "[1] (00:00) Adds 1 charge of Burn" in user and "原文：附加 1 层灼烧" in user
    assert "灼烧 → Burn" in user and "Shield" not in user
    assert msgs[0]["role"] == "system"


def test_parse_reply_variants():
    assert parse_reply('好的\n```json\n[{"id": 1, "type": "语法"},]\n```') == [{"id": 1, "type": "语法"}]
    assert parse_reply("<think>[1]</think>[]") == []
    assert parse_reply("没有 JSON") is None
    assert parse_reply("[1, 2") is None
    assert parse_reply('{"id": 1}') is None


def test_to_issues_validates_quotes_types_and_ids(ctx):
    batch = [
        group(["Kira! thank you for the signal."], gid=1),
        group(["Healed amount increases to 115%."], gid=2),
    ]
    items = [
        {"id": 1, "type": "拼写", "quote": "thank you", "reason": "Thank 应大写", "fix": "Thank you..."},
        {"id": 1, "type": "语法", "quote": "not in sentence", "reason": "编的"},
        {"id": 2, "type": "误译", "quote": "Healed amount", "reason": "技能没有治疗"},
        {"id": 3, "type": "语法", "quote": "x", "reason": "越界"},
        {"id": "x", "type": "语法", "quote": "x", "reason": "坏编号"},
        {"id": 1, "type": "别的", "quote": "Kira", "reason": "类型不对"},
    ]
    issues = to_issues(items, batch, ctx)
    assert [(i.group, i.category, i.method) for i in issues] == [
        (1, C.SPELLING, "大模型"),
        (2, C.MISTRANSLATION, "大模型"),
    ]
    assert "需对照原文" in issues[1].reason


S1 = "Give all allies the bonus to deploy now"
S2 = "Back row enemies take physical damage here"
S3 = "The ally base in Driftport is now open"


def _reply(idx, quote):
    return json.dumps([{"id": idx, "type": "不地道", "quote": quote, "reason": "生硬", "fix": "x"}])


def test_review_version_uses_most_common_reading(ctx):
    g = group(
        [
            "11418 You have to check the team now",
            "You have to check the team now",
            "You have to check the team now",
        ]
    )
    [picked] = candidates([g], ctx)
    assert picked.text == "You have to check the team now" and picked.block.frame == 1
    # 两帧读法只差一个字母：算同一个版本，送真单词多的那个
    flicker = group(["Give all allies the bonus now", "Give all allies the bonas now"])
    assert [g.text for g in candidates([flicker], ctx)] == ["Give all allies the bonus now"]
    # 开头被挡住，每帧读法都不一样，只有一帧读对：仍然送读对的那帧
    covered = group(
        [
            "Now there is no longer any eaning to the team.",
            "Now there is no longer any mening to the team.",
            "Now there is no longer any seanineto the team.",
            "Now there is no longer any meaning to the team.",
        ]
    )
    [picked] = candidates([covered], ctx)
    assert picked.text == "Now there is no longer any meaning to the team." and picked.block.frame == 3
    # 只有两帧，一帧拼上了旁边的分数：送没拼的那帧
    pair = group(["11418 You have to check the team now", "You have to check the team now"])
    assert [g.text for g in candidates([pair], ctx)] == ["You have to check the team now"]
    # 两帧读法差得远，谁也得不到支持，不送审
    assert (
        candidates([group(["You have to check the team now", "You need the boss here and now"])], ctx) == []
    )


def test_candidates_keep_cleanest_and_longest_copy(ctx):
    full = group(["Give all allies the bonus to calm the storm"] * 2, gid=1)
    cut = group(["Give all allies the bonus to"] * 2, gid=2, start=10)
    broken = group(["Give all allies the bonas to calm the storm"] * 2, gid=3, start=20)
    assert [g.gid for g in candidates([cut, broken, full], ctx)] == [1]


def test_spelling_from_model_filters_ocr_noise(ctx, hires_ctx):
    def spell(g, quote, c):
        return to_issues([{"id": 1, "type": "拼写", "quote": quote, "reason": "拼错"}], [g], c)

    typo = group(["you have to chek the progress now"] * 3)
    assert spell(typo, "chek", hires_ctx) and spell(typo, "chek", ctx)
    assert spell(group(["you have to chek the progress now"]), "chek", hires_ctx) == []  # 只见过一帧
    flicker = group(["you have to chek the progress now", "you have to check the progress now"] * 2)
    assert spell(flicker, "chek", hires_ctx) == []  # 不是每帧都这么显示
    confusable = group(["check the Progvess of the team now"] * 3)
    assert spell(confusable, "Progvess", ctx) == [] and spell(confusable, "Progvess", hires_ctx)
    name = group(["Welcome to Kharax now"] * 3)
    assert spell(name, "Kharax", hires_ctx) == []  # 离哪个词都不止差一个字母：多半是专有名词
    case = group(["Kira! thank you for the signal."] * 3)
    assert spell(case, "thank you", ctx)  # 大小写问题不受影响


def test_review_batches_and_caches(ctx, tmp_path):
    groups = [group([s] * 2, gid=n, start=n * 10) for n, s in enumerate((S1, S2, S3))]
    chat = FakeChat([_reply(1, "deploy now"), "[]"])
    cache = tmp_path / "llm.json"
    issues, notes = review(groups, chat, ctx, cache=cache, batch_size=2)
    assert len(chat.calls) == 2 and len(issues) == 1
    assert notes == ["大模型 fake 审了 3 句，分 2 批。"]
    again = FakeChat([])
    issues2, _ = review(groups, again, ctx, cache=cache, batch_size=2)
    assert again.calls == [] and issues2 == issues
    assert ReplyCache(tmp_path / "none.json").get("k") is None


def test_bad_reply_is_split_and_not_cached(ctx, tmp_path):
    groups = [group([s] * 2, gid=n, start=n * 10) for n, s in enumerate((S1, S2, S3))]
    # 整批回复被截断 → 拆成 [S1] 和 [S2, S3]；S1 单句仍然坏 → 记为没审成；后一半正常
    chat = FakeChat(['[{"id": 1', "还是不行", _reply(2, "is now open")])
    cache = tmp_path / "llm.json"
    issues, notes = review(groups, chat, ctx, cache=cache, batch_size=3)
    assert [i.group for i in issues] == [2]
    assert "有 1 句大模型的回复解析不了" in notes[-1]
    retry = FakeChat(['[{"id": 1', "[]"])
    review(groups, retry, ctx, cache=cache, batch_size=3)
    assert len(retry.calls) == 2  # 坏回复没进缓存，重跑会再问；好的那批直接用缓存


class FailingChat:
    name = "fail"

    def __init__(self, ok_calls):
        self.ok_calls = ok_calls

    def complete(self, messages):
        if self.ok_calls == 0:
            raise RuntimeError("模型崩了")
        self.ok_calls -= 1
        return "[]"


def test_runtime_error_all_batches_raises_partial_keeps_results(ctx):
    groups = [group([s] * 2, gid=n, start=n * 10) for n, s in enumerate((S1, S2, S3))]
    try:
        review(groups, FailingChat(0), ctx, batch_size=2)
    except RuntimeError as e:
        assert "模型崩了" in str(e)
    else:
        raise AssertionError("每批都出错应该抛出")
    issues, notes = review(groups, FailingChat(1), ctx, batch_size=2)
    assert issues == [] and notes[-1] == "第 2 批出错（模型崩了），这批 1 句没有审。"


class SlowChat:
    name = "slow"
    parallel = 3

    def __init__(self):
        import threading

        self.active = 0
        self.peak = 0
        self.lock = threading.Lock()

    def complete(self, messages):
        import time

        with self.lock:
            self.active += 1
            self.peak = max(self.peak, self.active)
        time.sleep(0.05)
        with self.lock:
            self.active -= 1
        return "[]"


def test_online_model_batches_run_in_parallel(ctx, tmp_path):
    texts = (S1, S2, S3, "Kira! thank you for the signal now.", "Check all the daily supply boxes now")
    groups = [group([t] * 2, gid=n, start=n * 10) for n, t in enumerate(texts)]
    chat = SlowChat()
    seen = []
    review(groups, chat, ctx, cache=tmp_path / "c.json", batch_size=1, progress=lambda n, t: seen.append(n))
    assert chat.peak > 1 and seen == [1, 2, 3, 4, 5]


def test_batches_cut_at_largest_time_gap():
    # 10 句一批：第 8 到 12 句是同一个画面（间隔 1 秒），第 12 和 13 句之间隔了 20 秒，在那里切
    times = [0, 5, 10, 15, 20, 25, 30, 40, 41, 42, 43, 44, 64, 65, 70, 75]
    groups = [group(["Give all allies the bonus now"], gid=n, start=t * 2) for n, t in enumerate(times)]
    assert [len(b) for b in split_batches(groups, 10)] == [12, 4]
    assert [len(b) for b in split_batches(groups[:10], 10)] == [10]
    assert [len(b) for b in split_batches(groups[:3], 1)] == [1, 1, 1]
    assert split_batches([], 10) == []
