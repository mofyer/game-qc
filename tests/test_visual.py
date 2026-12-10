"""看图审校：挑画面、打包消息、解析回复、对上文字段、分批与缓存。"""

import json

import pytest
from conftest import frame, group, line
from PIL import Image

from gameqc import categories as C
from gameqc.models import FrameSize
from gameqc.visual import (
    METHOD,
    attach_groups,
    build_messages,
    drop_transient,
    key_frames,
    review_screens,
    to_issues,
)

SIZE = FrameSize(960, 432)
DIALOG = line("You can go back now. Turn right here.", 455, 302, 663)
TARGET = line("Instance Target", 526, 155, 637)
NAME = line("Skipper Rho", 307, 370, 431)
MENU = line("Daily Tasks Event Center", 40, 40, 300)


def _frames():
    return [
        frame(0, []),  # 没有文字：不送
        frame(1, [TARGET, DIALOG]),
        frame(2, [TARGET, DIALOG, NAME]),  # 同一画面多了角色名：还是这个画面，取文字最多的这帧
        frame(3, [TARGET, DIALOG]),
        frame(4, [MENU]),  # 换了界面
    ]


def _paths(tmp_path, n=5, size=(960, 432)):
    paths = []
    tmp_path.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        p = tmp_path / f"f_{i:05d}.png"
        Image.new("RGB", size, "white").save(p)
        paths.append(p)
    return paths


def test_key_frames_one_per_screen():
    assert [f.index for f in key_frames(_frames())] == [2, 4]
    many = [frame(i, [line(f"Screen number {i} title", 10, 10)]) for i in range(10)]
    assert [f.index for f in key_frames(many, max_screens=4)] == [0, 2, 5, 7]  # 超过上限均匀抽


def test_build_messages_lists_lines_in_sent_image_coordinates(tmp_path):
    paths = _paths(tmp_path, size=(3200, 1440))  # 会缩小一半再发
    frames = [frame(2, [TARGET, DIALOG])]
    messages, scales = build_messages(frames, lambda i: paths[i])
    parts = messages[1]["content"]
    assert scales == [0.5] and parts[1]["type"] == "image_url"
    assert "[图 1] 时间 00:01" in parts[0]["text"] and "L2 (228, 151, 332, 158) You can" in parts[0]["text"]


def test_to_issues_uses_ocr_lines_and_rejects_made_up_ones():
    frames = [frame(2, [TARGET, DIALOG])]
    items = [
        {"image": 1, "type": "UI 重叠", "line": "L2", "reason": "立绘盖住了台词开头", "fix": "挪开"},
        {
            "image": 1,
            "type": "美术字",
            "line": None,
            "box": [10, 10, 60, 30],
            "text": "每日任务",
            "reason": "标题图还是中文",
        },
        {"image": 1, "type": "美术字", "box": [10, 10, 60, 30], "text": "WICTORY", "reason": "美术字拼错"},
        {"image": 1, "type": "文本截断", "line": "L9", "reason": "编的行"},
        {"image": 2, "type": "UI 重叠", "line": "L1", "reason": "没有第 2 张图"},
        {"image": 1, "type": "拼写", "line": "L1", "reason": "不在看图的范围"},
        {"image": "x", "type": "UI 重叠", "reason": "编号坏了"},
        {"image": 1, "type": "排版问题", "line": None, "box": "坏的", "reason": "位置给不出来"},
    ]
    issues = to_issues(items, frames, [0.5], SIZE)
    assert [i.category for i in issues] == [C.UI_OVERLAP, C.ART_TEXT, C.UI_DISPLAY]
    overlap, art, layout = issues
    assert overlap.text == DIALOG.text and overlap.boxes == (DIALOG.box,) and overlap.method == METHOD
    assert overlap.times_ms == (1000,) and overlap.frame == 2 and overlap.ui
    assert art.text == "每日任务" and art.boxes == ((20, 20, 120, 60),)  # 位置按缩放换算回原图
    assert layout.text == "（画面元素）" and layout.boxes == () and layout.ui == ""


def test_attach_groups_links_issue_to_text_group():
    frames = [frame(2, [TARGET, DIALOG])]
    issues = to_issues(
        [
            {"image": 1, "type": "UI 重叠", "line": "L2", "reason": "挡住"},
            {"image": 1, "type": "美术字", "box": [0, 0, 20, 20], "reason": "中文标题"},
        ],
        frames,
        [1.0],
        SIZE,
    )
    dialog = group(["You can go back now. If the route is open"], gid=7, x0=455, y0=302, start=2)
    other = group(["Instance Target"], gid=3, x0=526, y0=155, start=5)  # 不在这一帧
    linked, art = attach_groups(issues, [other, dialog])
    assert linked.group == 7 and linked.text == dialog.text
    assert art.group is None and art.text == "（画面元素）"


class FakeChat:
    name = "fake"
    parallel = 2

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = 0

    def complete(self, messages):
        self.calls += 1
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def test_review_screens_batches_and_caches(tmp_path):
    paths = _paths(tmp_path)
    frames = [*_frames(), *(frame(i, [line(f"Another screen {i} here", 10, 10)]) for i in range(5, 9))]
    paths += _paths(tmp_path / "more", n=9)[5:]
    reply = json.dumps([{"image": 1, "type": "UI 重叠", "line": "L1", "reason": "挡住"}])
    chat = FakeChat([reply, "[]"])
    cache = tmp_path / "v.json"
    seen = []
    issues, notes = review_screens(
        frames, lambda i: paths[i], SIZE, chat, cache=cache, progress=lambda n, t: seen.append((n, t))
    )
    assert chat.calls == 2 and seen == [(1, 2), (2, 2)] and len(issues) == 1
    assert "挑出 6 个画面" in notes[0] and "分 2 批" in notes[0]
    again = FakeChat([])
    assert review_screens(frames, lambda i: paths[i], SIZE, again, cache=cache)[0] == issues
    assert again.calls == 0  # 全部走缓存


def test_review_screens_errors(tmp_path):
    paths = _paths(tmp_path)
    frames = [*_frames(), *(frame(i, [line(f"Another screen {i} here", 10, 10)]) for i in range(5, 9))]
    paths += _paths(tmp_path / "more", n=9)[5:]
    with pytest.raises(RuntimeError, match="401"):
        review_screens(frames, lambda i: paths[i], SIZE, FakeChat([RuntimeError("401"), RuntimeError("401")]))
    chat = FakeChat([RuntimeError("超时"), "不是 JSON"])
    chat.parallel = 1  # 按顺序问，回复才对得上批次
    issues, notes = review_screens(frames, lambda i: paths[i], SIZE, chat)
    assert issues == [] and "第 1 批出错（超时）" in notes[1] and "1 批回复解析不了" in notes[2]
    assert review_screens([], lambda i: paths[i], SIZE, FakeChat([]))[0] == []


def test_key_frames_prefers_settled_frame():
    # 第 1 帧是过渡帧（多了一行正在滑走的字），后面三帧静止：取中间那帧，不取文字最多的过渡帧
    frames = [
        frame(1, [TARGET, DIALOG, NAME]),
        frame(2, [TARGET, DIALOG]),
        frame(3, [TARGET, DIALOG]),
        frame(4, [TARGET, DIALOG]),
    ]
    assert [f.index for f in key_frames(frames)] == [3]


def test_truncation_during_animation_is_dropped():
    sliding = line("ers", 0, 340, 18)  # 界面滑入时只露出半个词
    frames = [
        frame(10, [sliding]),
        frame(12, [line("Characters", 10, 340, 90)]),  # 一秒后同一位置显示完整
        frame(30, [line("Exploratio", 300, 100, 360)]),  # 真截断：附近从没完整显示过
        frame(50, [line("66", 0, 300, 14)]),  # 界面正在滑入
        frame(51, [line("66", 30, 300, 44)]),  # 半秒后同样的字到了正常位置
        frame(70, [line("99", 30, 300, 44)]),
        frame(71, [line("99", 31, 300, 45)]),  # 识别框抖一个像素不算移动
    ]
    cut = {"image": 1, "type": "文本截断", "line": "L1", "reason": "被裁掉"}
    issues = [
        *to_issues(
            [cut, {"image": 1, "type": "UI 重叠", "line": "L1", "reason": "被挡住"}], [frames[0]], [1.0], SIZE
        ),
        *to_issues([cut], [frames[2]], [1.0], SIZE),
        *to_issues([cut], [frames[3]], [1.0], SIZE),
        *to_issues([cut], [frames[5]], [1.0], SIZE),
    ]
    kept, dropped = drop_transient(issues, frames)
    assert dropped == 2 and [(i.category, i.text) for i in kept] == [
        (C.UI_OVERLAP, "ers"),
        (C.TRUNCATED, "Exploratio"),
        (C.TRUNCATED, "99"),
    ]
