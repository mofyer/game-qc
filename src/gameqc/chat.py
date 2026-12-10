"""在线模型：OpenAI 兼容的 Chat Completions 接口（可以走中转站），同事的电脑上不用部署任何模型。

消息按 OpenAI 的格式传：content 可以是字符串，也可以是文字和图片混排的列表（看图审校、在线读字用）。
这里还放各处共用的两样东西：从回复里取 JSON 数组，以及按请求内容缓存回复。
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from threading import Lock
from typing import Any, Protocol

from PIL import Image

from gameqc.config import ModelSettings

# 推理型模型一个请求可能要几分钟
TIMEOUT_S = 600
RETRIES = 2
# 同时发几个请求；中转站限流（429）时调小
PARALLEL = 4
# 图片长边超过这个值就缩小再发，省流量；位置按比例换算回原图
MAX_SIDE = 1600


class Chat(Protocol):
    name: str
    # 同时可以发几个请求
    parallel: int

    def complete(self, messages: Sequence[Mapping[str, Any]]) -> str: ...


class OnlineChat:
    def __init__(self, settings: ModelSettings, client: Any = None, parallel: int = PARALLEL) -> None:
        self.name = f"{settings.model}（{settings.host}）"
        self.parallel = parallel
        self._model = settings.model
        if client is None:
            try:
                from openai import OpenAI
            except ImportError as e:
                raise RuntimeError("在线模型需要 openai 包（uv sync 会装上）") from e
            client = OpenAI(
                base_url=settings.base_url, api_key=settings.key, timeout=TIMEOUT_S, max_retries=RETRIES
            )
        self._client = client

    def complete(self, messages: Sequence[Mapping[str, Any]]) -> str:
        from openai import OpenAIError

        try:
            reply = self._client.chat.completions.create(model=self._model, messages=list(messages))
        except OpenAIError as e:
            raise RuntimeError(f"在线模型调用失败：{e}") from e
        return reply.choices[0].message.content or ""


def image_part(path: Path, max_side: int = MAX_SIDE) -> tuple[dict[str, Any], float]:
    """一张图片，按 OpenAI 的格式内嵌成 base64。返回内容和缩放比例（发出去的尺寸 / 原图尺寸）。"""
    with Image.open(path) as im:
        scale = min(1.0, max_side / max(im.size))
        if scale == 1.0 and im.format in ("PNG", "JPEG"):
            data, mime = path.read_bytes(), f"image/{im.format.lower()}"
        else:
            size = (max(1, round(im.width * scale)), max(1, round(im.height * scale)))
            buf = io.BytesIO()
            im.convert("RGB").resize(size).save(buf, "JPEG", quality=92)
            data, mime = buf.getvalue(), "image/jpeg"
    url = f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"
    return {"type": "image_url", "image_url": {"url": url}}, scale


def parse_reply(reply: str) -> list[dict[str, Any]] | None:
    """取出回复里的 JSON 数组；解析不了返回 None。"""
    body = re.sub(r"<think>.*?</think>", "", reply, flags=re.S)
    start, end = body.find("["), body.rfind("]")
    if start < 0 or end < start:
        return None
    chunk = body[start : end + 1]
    for attempt in (chunk, re.sub(r",\s*([\]}])", r"\1", chunk)):
        try:
            data = json.loads(attempt)
        except json.JSONDecodeError:
            continue
        return [d for d in data if isinstance(d, dict)] if isinstance(data, list) else None
    return None


class ReplyCache:
    """按模型名和请求内容缓存回复，重跑报告不用重新问。只该存解析得了的回复。"""

    def __init__(self, path: Path | None) -> None:
        self._path = path
        self._lock = Lock()
        self._data: dict[str, str] = {}
        if path is not None and path.exists():
            try:
                self._data = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                self._data = {}

    @staticmethod
    def key(model: str, messages: Sequence[Mapping[str, Any]]) -> str:
        raw = model + json.dumps(list(messages), ensure_ascii=False, sort_keys=True)
        return hashlib.sha1(raw.encode("utf-8")).hexdigest()

    def get(self, key: str) -> str | None:
        return self._data.get(key)

    def put(self, key: str, reply: str) -> None:
        # 几个请求同时在跑，写缓存要排队
        with self._lock:
            self._data = {**self._data, key: reply}
            if self._path is not None:
                tmp = self._path.with_suffix(".tmp")
                tmp.write_text(json.dumps(self._data, ensure_ascii=False, indent=1), encoding="utf-8")
                tmp.replace(self._path)
