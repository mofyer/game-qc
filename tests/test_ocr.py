"""在线读图取字，以及逐帧识别的并发、断点续传。"""

import json
import threading
import time

import pytest
from PIL import Image

from gameqc.models import OcrLine
from gameqc.ocr import OnlineRecognizer, load_frames, recognize_frames


class FakeChat:
    name = "fake"
    parallel = 3

    def __init__(self, reply):
        self.reply = reply
        self.prompts = []

    def complete(self, messages):
        self.prompts.append(messages[0]["content"][0]["text"])
        return self.reply


def test_online_recognizer_scales_boxes_back(tmp_path):
    img = tmp_path / "f_00000.png"
    Image.new("RGB", (3200, 1440), "white").save(img)  # 发出去时缩小一半
    reply = json.dumps(
        [
            {"text": "Daily Tasks", "box": [10, 20, 110, 40]},
            {"text": "  ", "box": [0, 0, 5, 5]},  # 空文字
            {"text": "No box"},
            {"text": "Bad box", "box": [1, "x", 3, 4]},
            {"text": "Outside", "box": [2000, 900, 2100, 950]},  # 夹到图内后没有面积
            {"text": "Reversed", "box": [300, 60, 200, 40]},
        ]
    )
    chat = FakeChat(reply)
    rec = OnlineRecognizer(chat)
    lines = rec(img)
    assert lines == [
        OcrLine("Daily Tasks", (20, 40, 220, 80)),
        OcrLine("Reversed", (400, 80, 600, 120)),
    ]
    assert "宽 1600、高 720" in chat.prompts[0] and "不要纠正" in chat.prompts[0]
    assert rec.parallel == 3 and "fake" in rec.name
    with pytest.raises(RuntimeError, match="解析不了"):
        OnlineRecognizer(FakeChat("看不清"))(img)


class SlowRecognizer:
    parallel = 3

    def __init__(self, fail_at=None):
        self.active = self.peak = 0
        self.lock = threading.Lock()
        self.fail_at = fail_at

    def __call__(self, path):
        i = int(path.stem.split("_")[1])
        with self.lock:
            self.active += 1
            self.peak = max(self.peak, self.active)
        time.sleep(0.01)
        with self.lock:
            self.active -= 1
        if i == self.fail_at:
            raise RuntimeError("在线模型调用失败：超时")
        return [OcrLine(f"frame {i}", (0, 0, 10, 10))]


def test_recognize_frames_in_parallel_keeps_order(tmp_path):
    paths = [tmp_path / f"f_{i:05d}.png" for i in range(12)]
    rec = SlowRecognizer()
    seen = []
    frames = recognize_frames(paths, 2, rec, progress=lambda i, n: seen.append(i))
    assert rec.peak > 1 and seen == list(range(1, 13))
    assert [f.lines[0].text for f in frames] == [f"frame {i}" for i in range(12)]


def test_recognize_frames_saves_progress_before_failing(tmp_path):
    paths = [tmp_path / f"f_{i:05d}.png" for i in range(60)]
    cache = tmp_path / "ocr.json"
    with pytest.raises(RuntimeError, match="超时"):
        recognize_frames(paths, 2, SlowRecognizer(fail_at=55), cache=cache)
    assert len(load_frames(cache)) == 55  # 出错前识别好的 55 帧已经存下
    calls = []

    def counting(p):
        calls.append(p)
        return []

    frames = recognize_frames(paths, 2, counting, cache=cache)
    assert len(calls) == 5 and len(frames) == 60 and frames[0].lines[0].text == "frame 0"
