"""问题类型和严重度口径，和人工 QC 用的速查表一致。"""

UNTRANSLATED = "译文缺失"
MISSING_SPACE = "缺少空格"
LINE_BREAK = "换行错误"
UI_OVERLAP = "UI 重叠"
OVERFLOW = "文本超框"
TRUNCATED = "文本截断"
ART_TEXT = "美术字"
SOURCE_MISSING = "原文缺失"
NATURALNESS = "不地道 - Naturalness"
INCONSISTENCY = "不统一 - Inconsistency"
UI_DISPLAY = "排版问题 - UI Display"
MISTRANSLATION = "误译 - Mistranslation"
GRAMMAR = "语言规则错误 - Grammar"
SEMANTIC = "组合语义错误 - Semantic"
PUNCTUATION = "标点 - Punctuation"
SPELLING = "拼写 - Spelling"
VO_SUBTITLE = "字幕不匹配 VO Subtitle"
AUDIO_MISMATCH = "音频字幕不一致"
OTHER = "其他 - Other"

CATEGORIES = (
    UNTRANSLATED,
    MISSING_SPACE,
    LINE_BREAK,
    UI_OVERLAP,
    OVERFLOW,
    TRUNCATED,
    ART_TEXT,
    SOURCE_MISSING,
    NATURALNESS,
    INCONSISTENCY,
    UI_DISPLAY,
    MISTRANSLATION,
    GRAMMAR,
    SEMANTIC,
    PUNCTUATION,
    SPELLING,
    VO_SUBTITLE,
    AUDIO_MISMATCH,
    OTHER,
)

HIGH, MEDIUM, LOW = "高", "中", "低"
SEVERITIES = (HIGH, MEDIUM, LOW)

# 自动检出时的默认严重度：影响理解、遮挡信息或可能改变含义的记“中”，其余记“低”；
# “高”留给人工复核时判断（例如关键按钮完全看不到）
_MEDIUM = {
    UNTRANSLATED,
    LINE_BREAK,
    UI_OVERLAP,
    TRUNCATED,
    ART_TEXT,
    SOURCE_MISSING,
    MISTRANSLATION,
    SEMANTIC,
    VO_SUBTITLE,
    AUDIO_MISMATCH,
}


def default_severity(category: str) -> str:
    if category not in CATEGORIES:
        raise ValueError(f"未知的问题类型：{category}")
    return MEDIUM if category in _MEDIUM else LOW
