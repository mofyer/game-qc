"""测试共用的构造方法。词典用一份小词表，测试结果不依赖系统词典的版本。"""

from __future__ import annotations

import sys

import pytest

from gameqc import media
from gameqc.models import Block, Frame, FrameSize, OcrLine, TextGroup
from gameqc.rules.common import RuleContext
from gameqc.wordlist import Dictionary

WORDS = """
a an the to of and or in on at for with from by is are was be it this that you me my your we our they
i if have has had do does go going check out really team follow don't can will not no yes all any
departure gifts event center daily tasks deploy deployed characters character trait traits same other
another give attribute bonus attack damage powerful hp atk dmg lv level stack stacks turn turns
time times bleed enemy enemies boss resolve crisis reward progress instance target defeat claws claw
back row dealing physical equal initial skill description increases duration extends healed amount
path driftport now unlocked your current exploration will saved when leave cancel confirm exit
ally allies here place come how did wait worried about separated after thank signal received god
territory seems part base tap able act freely facilities organization point over search see good
supply boxes display player new collection meaning item total longer any per animation day once
ultimate only calm storm skipper rho
""".split()


@pytest.fixture(autouse=True)
def _no_real_model(monkeypatch, tmp_path_factory):
    """测试不能连真的在线模型：设置文件指到不存在的地方，清掉相关环境变量。"""
    monkeypatch.setenv("GAMEQC_CONFIG", str(tmp_path_factory.getbasetemp() / "no-such-config.toml"))
    for var in ("GAMEQC_API_URL", "GAMEQC_API_KEY", "GAMEQC_MODEL"):
        monkeypatch.delenv(var, raising=False)


@pytest.fixture
def dictionary() -> Dictionary:
    return Dictionary(frozenset(WORDS))


@pytest.fixture
def ctx(dictionary: Dictionary) -> RuleContext:
    return RuleContext(size=FrameSize(960, 432), dictionary=dictionary)


@pytest.fixture
def hires_ctx(dictionary: Dictionary) -> RuleContext:
    return RuleContext(size=FrameSize(1920, 1080), dictionary=dictionary)


def line(text: str, x0: int, y0: int, x1: int | None = None, h: int = 14) -> OcrLine:
    """一行识别结果；不给右边界时按每个字符 7 像素估。"""
    return OcrLine(text=text, box=(x0, y0, x1 if x1 is not None else x0 + 7 * len(text), y0 + h))


def frame(index: int, lines: list[OcrLine], fps: float = 2.0) -> Frame:
    return Frame(index=index, t_ms=round(index * 1000 / fps), lines=tuple(lines))


def block(index: int, lines: list[OcrLine], fps: float = 2.0) -> Block:
    return Block(frame=index, t_ms=round(index * 1000 / fps), lines=tuple(lines))


def group(texts: list[str], gid: int = 0, x0: int = 100, y0: int = 100, start: int = 0) -> TextGroup:
    """一段文字在连续几帧里的出现；每帧一行，代表文本取第一个最长的。"""
    blocks = tuple(block(start + i, [line(t, x0, y0)]) for i, t in enumerate(texts))
    rep = max(blocks, key=lambda b: len(b.text))
    return TextGroup(gid=gid, text=rep.text, block=rep, blocks=blocks)


def multi_line_group(
    rows: list[str], frames: int = 3, gid: int = 0, x0: int = 100, y0: int = 100, gap: int = 4, h: int = 14
) -> TextGroup:
    """一段多行文字，原样出现在连续几帧里。"""

    def make(i: int) -> Block:
        return block(i, [line(t, x0, y0 + k * (h + gap), h=h) for k, t in enumerate(rows)])

    blocks = tuple(make(i) for i in range(frames))
    return TextGroup(gid=gid, text=blocks[0].text, block=blocks[0], blocks=blocks)


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    try:
        has_ffmpeg = bool(media.ffmpeg())  # 系统的或 imageio-ffmpeg 自带的
    except media.MediaError:
        has_ffmpeg = False
    try:
        import Vision  # noqa: F401

        has_vision = sys.platform == "darwin"
    except ImportError:
        has_vision = False
    for item in items:
        if "media" in item.keywords and not has_ffmpeg:
            item.add_marker(pytest.mark.skip(reason="没有可用的 ffmpeg"))
        if "macos" in item.keywords and not has_vision:
            item.add_marker(pytest.mark.skip(reason="需要 macOS 文字识别"))
