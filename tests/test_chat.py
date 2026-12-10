"""在线模型的调用、图片打包、回复解析和缓存。用假的客户端代替真接口。"""

import base64
from types import SimpleNamespace

import pytest
from openai import OpenAIError
from PIL import Image

from gameqc.chat import OnlineChat, ReplyCache, image_part, parse_reply
from gameqc.config import ModelSettings

SETTINGS = ModelSettings("https://relay.example.com/v1", "sk-test", "gpt-test", "测试")
MESSAGES = [{"role": "system", "content": "你是审校"}, {"role": "user", "content": "[1] Fair winds"}]


class FakeClient:
    def __init__(self, reply=None, error=None):
        self.calls = []
        self._reply, self._error = reply, error
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, model, messages):
        self.calls.append((model, messages))
        if self._error:
            raise self._error
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=self._reply))])


def test_online_chat_sends_model_and_messages():
    client = FakeClient(reply="[]")
    chat = OnlineChat(SETTINGS, client=client, parallel=3)
    assert chat.complete(MESSAGES) == "[]"
    assert client.calls == [("gpt-test", MESSAGES)]
    assert chat.name == "gpt-test（relay.example.com）" and chat.parallel == 3
    assert OnlineChat(SETTINGS, client=FakeClient(reply=None)).complete(MESSAGES) == ""


def test_online_chat_errors_become_runtime_errors():
    chat = OnlineChat(SETTINGS, client=FakeClient(error=OpenAIError("429 限流")))
    with pytest.raises(RuntimeError, match="在线模型调用失败：429"):
        chat.complete(MESSAGES)


def test_online_chat_builds_real_client_without_network():
    assert OnlineChat(SETTINGS).name.startswith("gpt-test")


def test_image_part_keeps_small_png_and_shrinks_big(tmp_path):
    small = tmp_path / "s.png"
    Image.new("RGB", (960, 432), "white").save(small)
    part, scale = image_part(small)
    assert scale == 1.0 and part["image_url"]["url"].startswith("data:image/png;base64,")
    assert base64.b64decode(part["image_url"]["url"].split(",", 1)[1]) == small.read_bytes()

    big = tmp_path / "b.png"
    Image.new("RGB", (3200, 1800), "white").save(big)
    part, scale = image_part(big)
    assert scale == 0.5 and part["image_url"]["url"].startswith("data:image/jpeg;base64,")
    out = tmp_path / "out.jpg"
    out.write_bytes(base64.b64decode(part["image_url"]["url"].split(",", 1)[1]))
    assert Image.open(out).size == (1600, 900)


def test_parse_reply():
    assert parse_reply('好的\n[{"id": 1}, 2]') == [{"id": 1}]
    assert parse_reply('<think>[x]</think>[{"id": 1},]') == [{"id": 1}]  # 去掉思考过程、容忍尾逗号
    assert parse_reply("没有 JSON") is None and parse_reply("[{坏的") is None
    assert parse_reply('[1] 和 {"a": 1}') == []


def test_reply_cache(tmp_path):
    path = tmp_path / "c.json"
    store = ReplyCache(path)
    key = ReplyCache.key("m", MESSAGES)
    assert key != ReplyCache.key("m2", MESSAGES) and store.get(key) is None
    store.put(key, "[]")
    assert ReplyCache(path).get(key) == "[]"
    path.write_text("{坏的", encoding="utf-8")
    assert ReplyCache(path).get(key) is None  # 缓存坏了当作没有
    ReplyCache(None).put(key, "[]")
