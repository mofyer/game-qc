"""贯穿各模块的数据对象。都是不可变的，函数返回新对象。

坐标一律是抽帧图片上的像素 (x0, y0, x1, y1)，时间一律是整数毫秒。
"""

from __future__ import annotations

from dataclasses import dataclass, field

Box = tuple[int, int, int, int]


def union(boxes: tuple[Box, ...] | list[Box]) -> Box:
    if not boxes:
        raise ValueError("没有可合并的框")
    return (
        min(b[0] for b in boxes),
        min(b[1] for b in boxes),
        max(b[2] for b in boxes),
        max(b[3] for b in boxes),
    )


def intersection_area(a: Box, b: Box) -> int:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return max(0, w) * max(0, h)


def area(b: Box) -> int:
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def height(b: Box) -> int:
    return max(1, b[3] - b[1])


@dataclass(frozen=True)
class OcrLine:
    """文字识别出的一行。"""

    text: str
    box: Box
    conf: float = 1.0


@dataclass(frozen=True)
class Frame:
    """一张抽帧和其中识别出的文字。"""

    index: int
    t_ms: int
    lines: tuple[OcrLine, ...]


@dataclass(frozen=True)
class FrameSize:
    width: int
    height: int


@dataclass(frozen=True)
class Block:
    """同一帧里上下相邻、左对齐或居中对齐的几行，视为一段文字。"""

    frame: int
    t_ms: int
    lines: tuple[OcrLine, ...]

    @property
    def text(self) -> str:
        parts: list[str] = []
        for line in self.lines:
            t = line.text.strip()
            if parts and parts[-1].endswith("-"):
                parts[-1] = parts[-1] + t
            else:
                parts.append(t)
        return " ".join(parts)

    @property
    def box(self) -> Box:
        return union([line.box for line in self.lines])


@dataclass(frozen=True)
class TextGroup:
    """全片里的同一段文字：跨帧合并后的结果。

    text 是代表文本（出现最多的完整版本），block 是代表文本所在的那一帧的那一段，
    用来截图和查换行；blocks 是这段文字在各帧的全部出现。
    """

    gid: int
    text: str
    block: Block
    blocks: tuple[Block, ...]
    source: str = ""
    key: str = ""

    @property
    def times_ms(self) -> tuple[int, ...]:
        return tuple(sorted({b.t_ms for b in self.blocks}))

    @property
    def full_variants(self) -> tuple[str, ...]:
        """长度接近代表文本的各帧版本（去掉打字机效果显示到一半的版本）。"""
        target = len(self.text)
        return tuple(b.text for b in self.blocks if len(b.text) >= 0.9 * target)


@dataclass(frozen=True)
class Segment:
    """语音识别的一句。"""

    start_ms: int
    end_ms: int
    text: str
    no_speech: float = 0.0


@dataclass(frozen=True)
class AudioInfo:
    language: str
    language_probability: float
    segments: tuple[Segment, ...]


@dataclass(frozen=True)
class Issue:
    """一条疑似问题。frame 为 None 时没有截图（例如字符串表里查出的问题）。"""

    category: str
    severity: str
    text: str
    reason: str
    fix: str
    times_ms: tuple[int, ...]
    frame: int | None
    boxes: tuple[Box, ...] = ()
    ui: str = ""
    method: str = "规则"
    group: int | None = None
    # 同一个毛病出现在多段文字里时（例如好几段说明都写 Bonus+8.0%），按 topic 合成一行
    topic: str = ""
    notes: tuple[str, ...] = field(default=())

    @property
    def first_ms(self) -> int:
        return min(self.times_ms) if self.times_ms else 0
