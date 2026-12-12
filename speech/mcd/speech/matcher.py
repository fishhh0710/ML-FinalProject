"""Card-name spotting on ASR text (toneless pinyin; robust to simplified/traditional,
homophones, mild mispronunciation). Returns positions in the ORIGINAL text."""
from __future__ import annotations
from dataclasses import dataclass
from difflib import SequenceMatcher
from pypinyin import lazy_pinyin, Style


def _cjk(text: str) -> list[tuple[int, str]]:
    """[(index in original text, pinyin)] for CJK chars only."""
    return [(i, lazy_pinyin(ch, style=Style.NORMAL)[0]) for i, ch in enumerate(text) if "一" <= ch <= "鿿"]


def to_syllables(text: str) -> list[str]:
    return [p for _, p in _cjk(text)]


MIN_SYLLABLE = 0.75
# Single-character names are matched literally, so Whisper's simplified output needs its own entry.
# (Names of 2+ characters are matched by pinyin, which already ignores simplified/traditional.)
SIMPLIFIED_SINGLE = {"豬": ("猪",)}


def syllable_score(win: list[str], target: list[str]) -> float:
    """Mean per-syllable similarity of two equal-length syllable lists (1.0 = identical).

    Scored per syllable, not over the joined letters: with 24 card names, joined-letter ratio let
    one stray letter through (不是 bushi ~ 巴士 bashi = 0.80, 氣很 qihen ~ 汽車 qiche = 0.80).
    Every syllable must also be individually close (>= MIN_SYLLABLE), otherwise one identical syllable
    props up a wrong one (天氣很 qi+hen ~ 汽車 qi+che). 0.75 still accepts the usual child
    substitutions (ling/ning 0.75, zi/zhi 0.8, si/shi 0.8) but not hen/che (0.67).
    """
    ratios = [1.0 if a == b else SequenceMatcher(None, a, b).ratio() for a, b in zip(win, target)]
    if min(ratios) < MIN_SYLLABLE:
        return 0.0
    return sum(ratios) / len(ratios)


@dataclass
class Match:
    card_id: str
    name: str
    score: float
    matched_text: str
    start: int   # char offset in original text
    end: int     # exclusive


class CardNameMatcher:
    """Each card is matched by its `name` and any `aliases`; every hit reports the canonical card.

    * 2+ syllables: toneless-pinyin window match, exact or fuzzy (>= fuzzy_threshold).
    * 1 syllable (豬, 船): literal character match only. Pinyin would turn homophones
      (主/住/竹 -> zhu, 穿 -> chuan) into false hits, and fuzzy is meaningless on one syllable.
    """

    def __init__(self, cards: list[dict], fuzzy_threshold: float = 0.8):
        self.cards, self.th = cards, fuzzy_threshold
        self._variants: list[tuple[dict, str, list[str]]] = []
        for c in cards:
            for v in dict.fromkeys([c["name"], *SIMPLIFIED_SINGLE.get(c["name"], ()), *c.get("aliases", [])]):
                self._variants.append((c, v, to_syllables(v)))

    def find(self, text: str) -> list[Match]:
        cj = _cjk(text)
        syl = [p for _, p in cj]
        found: list[Match] = []
        for c, variant, target in self._variants:
            n = len(target)
            if n == 0:
                continue
            if n == 1:
                pos = text.find(variant)
                while pos != -1:
                    found.append(Match(c["id"], c["name"], 1.0, variant, pos, pos + len(variant)))
                    pos = text.find(variant, pos + 1)
                continue
            if len(syl) < n:
                continue
            for i in range(len(syl) - n + 1):
                win = syl[i:i + n]
                score = 1.0 if win == target else syllable_score(win, target)
                if score < 1.0 and score < self.th:
                    continue
                s, e = cj[i][0], cj[i + n - 1][0] + 1
                found.append(Match(c["id"], c["name"], score, text[s:e], s, e))
        # resolve overlaps: keep best score, then the longer span (直升飛機 beats 飛機), then earliest
        found.sort(key=lambda m: (-m.score, -(m.end - m.start), m.start))
        kept: list[Match] = []
        for m in found:
            if all(m.end <= k.start or m.start >= k.end for k in kept):
                kept.append(m)
        return sorted(kept, key=lambda m: m.start)
