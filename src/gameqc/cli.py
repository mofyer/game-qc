"""命令行入口：gameqc setup 检查环境，gameqc run 录屏.mp4，gameqc compare 人工清单.xlsx 自动清单.xlsx。"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from gameqc import compare as cmp
from gameqc import prepare, summary
from gameqc.compare import CompareError
from gameqc.media import MediaError
from gameqc.pipeline import ENGINE_CHOICES, OCR_CHOICES, Options, run
from gameqc.tables import TableError

# 还有待答任务：不是出错，作答后再运行一次
PENDING = 3


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="gameqc", description="游戏本地化 QC：从录屏里找疑似问题，输出供人工复核的 Excel"
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("setup", help="检查并准备运行环境（第一次会下载语音识别模型）")
    s.add_argument("--asr-model", default="small", help="要准备的 faster-whisper 模型，默认 small")
    s.add_argument("--no-asr", action="store_true", help="不准备语音识别模型")

    r = sub.add_parser("run", help="检查一段录屏")
    r.add_argument("video", type=Path, help="录屏文件")
    r.add_argument("-o", "--out", type=Path, help="输出目录（默认：录屏所在目录下的 QC_文件名）")
    r.add_argument("--strings", type=Path, help="字符串表 .xlsx/.csv，需要“原文”“译文”两列，可选 Key 列")
    r.add_argument("--glossary", type=Path, help="术语表 .xlsx/.csv，需要“原文”“译文”两列")
    r.add_argument("--fps", type=float, default=2.0, help="每秒抽几帧，默认 2")
    r.add_argument("--lang", default="en", help="目标语言的语音识别代码，默认 en")
    r.add_argument(
        "--no-llm", action="store_true", help="不跑在线模型的文字审校（语法、不地道、误译等会漏很多）"
    )
    r.add_argument(
        "--no-visual",
        action="store_true",
        help="不跑在线模型的看图审校（遮挡、超框、美术字、排版等会漏很多）",
    )
    r.add_argument(
        "--ocr",
        choices=OCR_CHOICES,
        default="auto",
        help="文字识别：auto（默认）macOS 上用系统识别，其他系统或系统识别用不了时用 RapidOCR；"
        "mac / rapid / online 指定",
    )
    r.add_argument(
        "--engine",
        choices=ENGINE_CHOICES,
        default="auto",
        help="谁来做模型判断：host 由当前对话的 AI 助手按任务文件作答（skill 用这个）；api 调在线接口；"
        "auto（默认）有接口设置就用接口，没有就用 host",
    )
    r.add_argument("--config", type=Path, help="接口方式的设置文件，默认 ~/.config/gameqc/config.toml")
    r.add_argument(
        "--model", help="api：换一个模型名，不给就用设置里的；host：当前对话的模型叫什么，只写进报告"
    )
    r.add_argument("--no-asr", action="store_true", help="不跑语音识别")
    r.add_argument("--asr-model", default="small", help="faster-whisper 模型，默认 small")

    c = sub.add_parser("compare", help="对照人工清单，算自动检出率")
    c.add_argument("manual", type=Path, help="人工 QC 清单 .xlsx")
    c.add_argument("auto", type=Path, help="自动检出清单 .xlsx")
    return p


def _run(args: argparse.Namespace) -> int:
    video: Path = args.video
    if not video.exists():
        print(f"找不到录屏文件：{video}", file=sys.stderr)
        return 2
    out = args.out or video.parent / f"QC_{video.stem}"
    opts = Options(
        video=video,
        out=out,
        fps=args.fps,
        strings=args.strings,
        glossary=args.glossary,
        language=args.lang,
        use_llm=not args.no_llm,
        use_visual=not args.no_visual,
        ocr=args.ocr,
        engine=args.engine,
        config=args.config,
        model=args.model,
        use_asr=not args.no_asr,
        asr_model=args.asr_model,
    )
    result = run(opts)
    if result.report is None:
        print(f"还有 {len(result.pending)} 个审校任务等当前对话的模型作答。")
        print(f"任务清单：{result.task_index}")
        for t in result.pending:
            note = f"（{t.problem}）" if t.problem else ""
            print(f"- {t.kind}：{t.path} → 答案写进 {t.answer}{note}")
        print("全部答完后，再运行一次同一条命令出报告。")
        return PENDING
    print(summary.format_result(result))
    return 0


def _compare(args: argparse.Namespace) -> int:
    try:
        manual, auto = cmp.read_rows(args.manual), cmp.read_rows(args.auto)
    except CompareError as e:
        print(f"读取对照表失败：{e}", file=sys.stderr)
        return 1
    print(cmp.format_result(cmp.compare(manual, auto), len(auto)))
    return 0


def _setup(args: argparse.Namespace) -> int:
    checks = prepare.run_checks(None if args.no_asr else args.asr_model)
    print(prepare.format_checks(checks))
    return 0 if prepare.ready(checks) else 1


def _utf8_output() -> None:
    """Windows 上输出被管道接走时默认按系统代码页编码，中文会出错；统一用 UTF-8。"""
    for stream in (sys.stdout, sys.stderr):
        encoding = (getattr(stream, "encoding", "") or "").lower().replace("-", "")
        if encoding != "utf8" and hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


NOISY_LOGGERS = ("httpx", "httpx2", "huggingface_hub")

COMMANDS = {"run": _run, "compare": _compare, "setup": _setup}


def main(argv: list[str] | None = None) -> int:
    _utf8_output()
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stderr)
    for name in NOISY_LOGGERS:  # 下载模型时逐条打印的英文请求日志
        logging.getLogger(name).setLevel(logging.WARNING)
    args = build_parser().parse_args(argv)
    try:
        return COMMANDS[args.cmd](args)
    except (MediaError, TableError, RuntimeError) as e:
        print(f"出错：{e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
