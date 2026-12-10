"""跨平台文字识别：RapidOCR（PP-OCRv6 小模型，onnxruntime 推理；模型随安装包带着，不用另外下载）。

Windows、Linux 没有 macOS 的系统文字识别，用它；macOS 上系统识别在沙箱里用不了时也改用它。
在一段 3 分钟的英文游戏录屏上每 4 帧取 1 帧（83 帧），和 macOS 系统识别对比：
- 每帧约 0.3 秒，系统识别约 0.04 秒；
- 两边认出同一行字时，97% 一字不差；
- 有两类系统性偏差，这里按通用规则修正：
  1. 英文单词之间的空格偶尔会丢（`set sail.` → `setsail.`，`Harbor Light` → `HarborLight`）。按逐字符位置找间隙，
     词典判断拆开后两半都是词才补；首字母大写的词只在后半段也大写时拆（`HarborLight` 拆，`Skyfarm` 不拆）。
     真漏了空格的文字字母挨得紧，没有间隙，不会被“补好”。
  2. 星级、加号这类图标会被读成汉字（`食食专食食`、`古古古`、`十`）：整段录屏里 71 行这样的误读，
     汉字逐字置信度均值最高 0.88，且常常同一个字反复出现；真中文均值大多是 1.0。
     均值低于 0.9、或三个字以上有一个字占一半以上，就去掉这些汉字，免得被当成“译文缺失”。
     代价：识别得不准的短中文（如逐字 1.0、0.46 的“确定”）也会去掉，看图审校还能从截图里查出残留中文。
- 相邻两个词偶尔被读成连在一起、字母之间也没有间隙（`NightOrchard`），这时看不出原本有没有空格，
  不补，“缺少空格”会误报，复核时看截图。
"""

from __future__ import annotations

import re
import statistics
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from gameqc.models import OcrLine
from gameqc.wordlist import Dictionary

NAME = "RapidOCR 文字识别"

# 字母之间的间隙至少是字宽中位数的这么多倍，拆开后两半又都是词，才补空格（83 帧标定）
WORD_GAP = 0.45
# 标点后紧跟字母（Done.Next）：间隙至少是字宽的这么多倍才算识别丢了空格
PUNCT_GAP = 0.6
# 一行汉字逐字置信度均值低于 HAN_MEAN，或三个字以上有一个字占到 HAN_REPEAT，就当作图标被读成了汉字
HAN_MEAN = 0.9
HAN_REPEAT = 0.5

_HAN = re.compile(r"[㐀-鿿]")
_PUNCT = frozenset(".,;:!?")
_SHORT_WORDS = frozenset({"a", "i"})


@dataclass(frozen=True)
class Char:
    """识别结果里的一个字符（不含空格）和它的左右边界、置信度。"""

    text: str
    x0: float
    x1: float
    score: float = 1.0


def _spaced_after(text: str) -> set[int]:
    """text 里每个非空白字符的序号中，后面紧跟空白的那些。"""
    spaced, k = set(), -1
    for ch in text:
        if ch.isspace():
            if k >= 0:
                spaced.add(k)
        else:
            k += 1
    return spaced


def _part_ok(part: str, dictionary: Dictionary) -> bool:
    return (len(part) >= 2 or part.lower() in _SHORT_WORDS) and dictionary.is_word(part)


def _case_ok(token: str, right: str) -> bool:
    """首字母大写的词（专有名词居多）只在驼峰处拆：HarborLight 拆，Skyfarm 不拆。"""
    titled = token[0].isupper() and not token.isupper()
    return not titled or right[0].isupper()


def _cuts(letters: list[str], chars: Sequence[Char], spaced: set[int], dictionary: Dictionary) -> set[int]:
    """要在哪些字符后面补空格。"""
    widths = [c.x1 - c.x0 for c in chars if c.text.isalnum()]
    width = statistics.median(widths) if widths else 0
    if width <= 0:
        return set()

    def gap(i: int) -> float:
        return chars[i + 1].x0 - chars[i].x1

    cuts = set()
    for i in range(len(letters) - 1):
        a, b = letters[i], letters[i + 1]
        after_word = i > 0 and letters[i - 1].isalpha()
        if i not in spaced and a in _PUNCT and b.isalpha() and after_word and gap(i) >= PUNCT_GAP * width:
            cuts.add(i)

    def split(lo: int, hi: int) -> None:
        token = "".join(letters[lo:hi])
        if hi - lo < 4 or dictionary.is_word(token):
            return
        best = None
        for k in range(lo + 1, hi):
            left, right = "".join(letters[lo:k]), "".join(letters[k:hi])
            if (
                gap(k - 1) >= WORD_GAP * width
                and _case_ok(token, right)
                and _part_ok(left, dictionary)
                and _part_ok(right, dictionary)
                and (best is None or gap(k - 1) > gap(best - 1))
            ):
                best = k
        if best is not None:
            cuts.add(best - 1)
            split(lo, best)
            split(best, hi)

    i = 0
    while i < len(letters):
        if not letters[i].isalpha():
            i += 1
            continue
        j = i + 1
        while j < len(letters) and (letters[j].isalpha() or letters[j] == "'") and j - 1 not in spaced:
            j += 1
        split(i, j)
        i = j
    return cuts


def respace(text: str, chars: Sequence[Char], dictionary: Dictionary) -> str:
    """补回识别丢掉的单词间空格。chars 是 text 里非空白字符逐个的位置，对不上就原样返回。"""
    spaced = _spaced_after(text)
    letters = [c.text for c in chars]
    if len(letters) != sum(1 for ch in text if not ch.isspace()):
        return text
    cuts = _cuts(letters, chars, spaced, dictionary) - spaced
    if not cuts:
        return text
    out, k = [], -1
    for ch in text:
        out.append(ch)
        if not ch.isspace():
            k += 1
            if k in cuts:
                out.append(" ")
    return "".join(out)


def icon_han(text: str, chars: Sequence[Char]) -> bool:
    """这一行的汉字是不是多半由图标误读而来：逐字置信度偏低，或同一个字反复出现（一排星星）。"""
    han = [c for c in chars if _HAN.match(c.text)]
    if not han:
        return False
    if sum(c.score for c in han) / len(han) < HAN_MEAN:
        return True
    most = max(Counter(c.text for c in han).values())
    return len(han) >= 3 and most / len(han) >= HAN_REPEAT


def to_line(
    text: str, score: float, quad: Sequence[Sequence[float]], chars: Sequence[Char], dictionary: Dictionary
) -> OcrLine | None:
    """把一行识别结果转成 OcrLine：补空格、去掉图标误读的汉字、四边形框转成外接矩形。"""
    text = respace(text, chars, dictionary)
    if icon_han(text, chars):
        text = " ".join(_HAN.sub(" ", text).split())
    text = text.strip()
    if not text:
        return None
    xs, ys = [p[0] for p in quad], [p[1] for p in quad]
    box = (max(0, round(min(xs))), max(0, round(min(ys))), round(max(xs)), round(max(ys)))
    if box[2] <= box[0] or box[3] <= box[1]:
        return None
    return OcrLine(text=text, box=box, conf=round(float(score), 2))


def _chars(word_result: Any) -> list[Char]:
    out = []
    for item in word_result or ():
        ch, sc, quad = item
        if str(ch).isspace():
            continue
        out.append(Char(text=str(ch), x0=float(quad[0][0]), x1=float(quad[1][0]), score=float(sc)))
    return out


def lines_from(result: Any, dictionary: Dictionary) -> list[OcrLine]:
    """RapidOCR 的识别结果 → OcrLine 列表。"""
    texts = list(result.txts or ())
    scores = list(result.scores or ())
    quads = list(result.boxes) if result.boxes is not None else []
    words = list(result.word_results or ())
    out = []
    for n, text in enumerate(texts):
        if n >= len(quads):
            break
        chars = _chars(words[n]) if n < len(words) else []
        line = to_line(str(text), scores[n] if n < len(scores) else 1.0, quads[n], chars, dictionary)
        if line is not None:
            out.append(line)
    return out


def rapid_recognizer(dictionary: Dictionary) -> Callable[[Path], list[OcrLine]]:
    try:
        from rapidocr import ModelType, OCRVersion, RapidOCR
    except ImportError as e:
        raise RuntimeError("跨平台文字识别需要 rapidocr 和 onnxruntime（uv sync 会装上）") from e
    params = {
        "Global.return_word_box": True,
        "Global.return_single_char_box": True,
        "Global.log_level": "error",
        "Det.ocr_version": OCRVersion.PPOCRV6,
        "Det.model_type": ModelType.SMALL,
        "Rec.ocr_version": OCRVersion.PPOCRV6,
        "Rec.model_type": ModelType.SMALL,
    }
    try:
        engine = RapidOCR(params=params)
    except Exception as e:  # onnxruntime 加载失败、模型缺失等，统一转成可读的错误
        raise RuntimeError(f"RapidOCR 启动失败：{e}") from e

    def recognize(path: Path) -> list[OcrLine]:
        try:
            result = engine(str(path))
        except Exception as e:
            raise RuntimeError(f"文字识别失败：{path}：{e}") from e
        return lines_from(result, dictionary)

    return recognize
