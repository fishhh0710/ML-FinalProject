"""Polarity judgement: "這是檸檬" -> 檸檬, "這不像葡萄" -> 非葡萄.

Rule-based and replaceable: any function (text, matches) -> list[Judgement] works,
e.g. swap in an LLM later without touching the rest.

Rules (per mentioned card name):
  * look at the text between the previous mention (or clause start) and this mention
  * a negator there -> negated   (不是 不像 不太像 不會是 不可能是 沒有 並不 才不 不)
  * "是不是X" / "X嗎?"  -> question, NOT negation (label stays positive)
  * "不是X嗎"            -> rhetorical = positive ("這不是檸檬嗎" means it IS lemon)
  * clause breaks (，。！？、 但是 可是 而是 不過 然後) stop the negator's scope
  * bare mention ("檸檬") -> positive
"""
from __future__ import annotations
import re
from dataclasses import dataclass
from .matcher import Match

NEGATORS = ("不太像", "不是", "不像", "不會是", "不可能是", "不可能", "並不", "并不", "才不", "沒有", "没有", "不")
CLAUSE_BREAK = re.compile(r"[，,。.！!？?、；;\s]|但是|可是|而是|不過|不过|然後|然后|所以|還是|还是")
QUESTION_ISNOT = "是不是"
QUESTION_TAIL = re.compile(r"^\s*[嗎吗呢]|^\s*[？?]")


@dataclass
class Judgement:
    card_id: str
    name: str
    negated: bool
    question: bool
    rhetorical: bool
    heard: str
    score: float

    @property
    def label(self) -> str:
        return ("非" if self.negated else "") + self.name


def judge(text: str, matches: list[Match]) -> list[Judgement]:
    out: list[Judgement] = []
    prev_end = 0
    for m in matches:
        seg = text[prev_end:m.start]
        # scope: only the last clause before the mention
        parts = CLAUSE_BREAK.split(seg)
        scope = parts[-1] if parts else seg
        question = QUESTION_ISNOT in scope or bool(QUESTION_TAIL.match(text[m.end:m.end + 2]))
        scope_clean = scope.replace(QUESTION_ISNOT, "是")
        negated = any(n in scope_clean for n in NEGATORS)
        rhetorical = False
        if negated and QUESTION_TAIL.match(text[m.end:m.end + 2]):
            negated, rhetorical = False, True       # "這不是檸檬嗎" -> positive
        out.append(Judgement(m.card_id, m.name, negated, question, rhetorical, m.matched_text, m.score))
        prev_end = m.end
    return out
