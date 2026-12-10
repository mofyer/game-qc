"""英文词典：韦氏词典第二版词表，加上游戏里常见的词和术语表里的词。

词表用 english-words 包里的 web2，和 macOS 的 /usr/share/dict/words 是同一份（只少 6 个词），Windows 上也有；
系统里有 /usr/share/dict/words 时再并上它。
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from functools import cache
from pathlib import Path

SYSTEM_WORDS = Path("/usr/share/dict/words")

# 系统词典（1934 年版韦氏）缺的现代常用词和游戏界面通用词
EXTRA_WORDS = frozenset(
    """
online offline login logout email app apps ok okay upgrade upgrades upgraded unlock unlocked unlocks
respawn cooldown cooldowns buff buffs debuff debuffs nerf combo combos gameplay leaderboard
username password inbox checkbox tooltip popup avatar avatars emoji superhuman superhumans superhero
superheroes supervillain playstyle multiplayer teammate teammates gacha summon summons summoned
skin skins loot pvp pve pvp dps hp atk def dmg exp lv crit spd res mp sp vip ui ai id faq
tap tapped taps swipe deploy deployed deploys redeploy recharge stamina gems gem quest quests
""".split()
)

# 系统词典里没有缩约形式：don't = do + n't，must've = must + 've；can't、won't 这类不规则的单列
CONTRACTION_SUFFIXES = ("n't", "'s", "'re", "'ve", "'ll", "'d", "'m")
IRREGULAR_CONTRACTIONS = frozenset({"can't", "won't", "shan't", "ain't", "y'all", "ma'am", "o'clock"})

# 常见的规则屈折，用来把 stacks / deployed / healing 还原成词典里的原形
_SUFFIXES = ("'s", "s", "es", "ed", "d", "ing", "ly", "er", "ers", "est", "ies", "ied")

# 低分辨率录屏里文字识别常认混的字母，两个方向都算
_CONFUSABLE_PAIRS = (
    "rv",
    "li",
    "l1",
    "o0",
    "ec",
    "ao",
    "nh",
    "tf",
    "uv",
    "bh",
    "fp",
    "wf",
    "mn",
    "gq",
    "yv",
    "rf",
    "wv",
    "on",
)
CONFUSABLE = frozenset((a, b) for p in _CONFUSABLE_PAIRS for a, b in (p, p[::-1]))


@dataclass(frozen=True)
class Dictionary:
    words: frozenset[str]

    def __contains__(self, token: str) -> bool:
        return self.is_word(token)

    def is_word(self, token: str) -> bool:
        t = token.lower().replace("’", "'").strip("'")
        if not t:
            return False
        if t in self.words or t in IRREGULAR_CONTRACTIONS:
            return True
        for suf in CONTRACTION_SUFFIXES:
            if t.endswith(suf) and len(t) > len(suf):
                return self.is_word(t[: -len(suf)])
        for suf in _SUFFIXES:
            if t.endswith(suf) and len(t) > len(suf) + 1:
                stem = t[: -len(suf)]
                if stem in self.words or stem + "e" in self.words or stem + "y" in self.words:
                    return True
                if len(stem) > 2 and stem[-1] == stem[-2] and stem[:-1] in self.words:  # stopped / running
                    return True
        return False

    def completions(self, fragment: str, max_extra: int = 2) -> list[str]:
        """补上 1 到 max_extra 个字母能成词的写法，例如 Exploratio → exploration。"""
        f = fragment.lower()
        return sorted(w for w in self.words if w.startswith(f) and 0 < len(w) - len(f) <= max_extra)

    def near_misses(self, token: str) -> list[str]:
        """只差一个字母（替换、多一个、少一个）的词。"""
        t = token.lower()
        alphabet = "abcdefghijklmnopqrstuvwxyz"
        cands = set()
        for i in range(len(t) + 1):
            for ch in alphabet:
                cands.add(t[:i] + ch + t[i:])
            if i < len(t):
                cands.add(t[:i] + t[i + 1 :])
                for ch in alphabet:
                    cands.add(t[:i] + ch + t[i + 1 :])
        cands.discard(t)
        return sorted(c for c in cands if c in self.words)

    def with_words(self, extra: Iterable[str]) -> Dictionary:
        return Dictionary(self.words | {w.lower() for w in extra if w})


def looks_like_ocr_error(token: str, correct: str) -> bool:
    """token 和 correct 只差一个字母，且这对字母是识别常认混的。"""
    t, c = token.lower(), correct.lower()
    if len(t) != len(c):
        return False
    diffs = [(a, b) for a, b in zip(c, t, strict=True) if a != b]
    return len(diffs) == 1 and diffs[0] in CONFUSABLE


@cache
def packaged_words() -> frozenset[str]:
    """english-words 包里的韦氏词表（小写）；没装就是空集。"""
    try:
        from english_words import get_english_words_set
    except ImportError:
        return frozenset()
    return frozenset(get_english_words_set(["web2"], lower=True, alpha=False))


def load_dictionary(path: Path = SYSTEM_WORDS, extra: Iterable[str] = ()) -> Dictionary:
    words: set[str] = set(EXTRA_WORDS) | packaged_words()
    if path.exists():
        words |= {w.strip().lower() for w in path.read_text(encoding="utf-8", errors="ignore").splitlines()}
    words |= {w.lower() for w in extra}
    words.discard("")
    return Dictionary(frozenset(words))
