"""由当前对话的模型来审校：工具自己不调模型，把要模型判断的内容写成任务文件，交给调用工具的 AI 助手作答。

用在 skill 里：助手是 Codex 就是 Codex 当前选的模型，是 Claude 就是 Claude 当前选的模型，不用密钥。

第一次运行：每个要模型判断的请求写成 任务目录/<编号>.md（图片另存成文件），答案应写到 答案目录/<编号>.json。
有没答的任务时流水线不出报告，列出待答任务。答完再运行同一条命令：请求内容不变、编号不变，读到答案照常解析出报告。
答案不是 JSON 数组时当作没答，任务里写明原因，等重写。
"""

from __future__ import annotations

import base64
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Any

from gameqc.chat import ReplyCache, parse_reply

NAME = "当前对话的模型"
INDEX = "待答任务.md"
_DATA_URL = re.compile(r"data:image/(\w+);base64,(.*)", re.S)


class TaskPending(RuntimeError):
    """这个请求要等当前对话的模型作答。"""


@dataclass(frozen=True)
class Task:
    id: str
    kind: str
    path: Path
    answer: Path
    # 上次的答案为什么不能用；第一次出的任务为空
    problem: str = ""


def _content(messages: Sequence[Mapping[str, Any]]) -> tuple[str, str, list[tuple[str, bytes]]]:
    """拆成（审校要求，要审的内容，图片）。图片按出现顺序取出，原位置留一个占位，写文件时换成路径。"""
    rules: list[str] = []
    body: list[str] = []
    images: list[tuple[str, bytes]] = []
    for m in messages:
        content = m.get("content")
        parts = [{"type": "text", "text": content}] if isinstance(content, str) else list(content or [])
        target = rules if m.get("role") == "system" else body
        for p in parts:
            if p.get("type") == "text":
                target.append(str(p.get("text", "")))
            elif p.get("type") == "image_url":
                hit = _DATA_URL.match(str(p.get("image_url", {}).get("url", "")))
                if not hit:
                    raise ValueError("任务里的图片要内嵌成 base64")
                ext = "jpg" if hit.group(1) == "jpeg" else hit.group(1)
                images.append((ext, base64.b64decode(hit.group(2))))
                body.append(f"\x00{len(images)}\x00")
    return "\n\n".join(rules), "\n".join(body), images


class TaskChat:
    """按 Chat 的样子提供 complete()：有答案就返回答案，没有就写任务文件并抛 TaskPending。"""

    parallel = 8

    def __init__(self, tasks_dir: Path, answers_dir: Path, model: str | None = None) -> None:
        self.name = f"{model}（当前对话）" if model else NAME
        # 写成绝对路径：作答的助手不一定在运行命令的目录里
        self.tasks_dir, self.answers_dir = tasks_dir.resolve(), answers_dir.resolve()
        self._lock = Lock()
        self._pending: dict[str, Task] = {}

    @property
    def pending(self) -> tuple[Task, ...]:
        return tuple(
            self._pending[k] for k in sorted(self._pending, key=lambda k: self._pending[k].path.name)
        )

    def complete(self, messages: Sequence[Mapping[str, Any]]) -> str:
        rules, body, images = _content(messages)
        kind = "看图审校" if images else "文字审校"
        tid = f"{'看图' if images else '文字'}_{ReplyCache.key(self.name, messages)[:10]}"
        answer = self.answers_dir / f"{tid}.json"
        problem = ""
        if answer.exists():
            text = answer.read_text(encoding="utf-8")
            if parse_reply(text) is not None:
                return text
            problem = "上次写的答案不是一个 JSON 数组，请重写（只写 JSON 数组，没有问题写 []）。"
        task = Task(tid, kind, self.tasks_dir / f"{tid}.md", answer, problem)
        self._write(task, rules, body, images)
        with self._lock:
            self._pending = {**self._pending, tid: task}
        raise TaskPending(f"{kind}任务 {tid} 等当前对话的模型作答")

    def _write(self, task: Task, rules: str, body: str, images: Sequence[tuple[str, bytes]]) -> None:
        self.tasks_dir.mkdir(parents=True, exist_ok=True)
        self.answers_dir.mkdir(parents=True, exist_ok=True)
        paths = []
        for n, (ext, data) in enumerate(images, 1):
            path = self.tasks_dir / f"{task.id}_图{n}.{ext}"
            path.write_bytes(data)
            paths.append(path)
        for n, path in enumerate(paths, 1):
            body = body.replace(f"\x00{n}\x00", f"【第 {n} 张图：{path}】（打开这张图看）")
        head = [f"# {task.kind}任务 {task.id}", ""]
        if task.problem:
            head += [f"**{task.problem}**", ""]
        head += [
            f"答案写进：`{task.answer}`",
            "答案文件里只写一个 JSON 数组，没有问题就写 []，不要别的文字。",
        ]
        if paths:
            head.append("每张图都要真的打开看，不能只凭下面的文字识别结果判断。")
        text = "\n".join([*head, "", "## 审校要求", "", rules, "", "## 要审的内容", "", body, ""])
        task.path.write_text(text, encoding="utf-8")

    def write_index(self) -> Path:
        """把待答任务列成一个清单，作答时照着它一个个做。"""
        lines = [f"# 待答任务（{len(self._pending)} 个）", ""]
        lines += [
            "逐个打开任务文件，按里面的“审校要求”作答，把 JSON 数组写进指定的答案文件。",
            "全部写完后，再运行一次同一条 gameqc run 命令出报告。",
            "",
        ]
        for t in self.pending:
            note = f"（{t.problem}）" if t.problem else ""
            lines.append(f"- {t.kind}：`{t.path}` → 答案写进 `{t.answer}`{note}")
        self.tasks_dir.mkdir(parents=True, exist_ok=True)
        index = self.tasks_dir / INDEX
        index.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return index
