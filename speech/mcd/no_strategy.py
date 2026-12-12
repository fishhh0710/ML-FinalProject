"""情境④ 全程未使用策略：連續 4 回合沒唸牌名、沒指認、也沒利用看過的牌。

只用標準函式庫，語音伺服器（即時）和根目錄的 Python（離線重播）都能 import。

視窗 = 連續 4 回合（一回合 = 依序兩次翻開）。時間範圍從視窗第一回合的第一張，到下一回合的
第一張（還沒有下一回合時到遊戲結束），所以最後一回合翻開後唸的牌名也算進去。
在視窗範圍內：

  spoken    說出牌名的次數（語音的 speech.label，否定句「不是葡萄」也算有唸）
  pointing  指認次數（手指停在牌上；模擬遊戲是滑鼠停留 ≥ 0.4 秒）。停在一張牌上之後 reach_s 秒內
            就翻開那張的不算：那是伸手去翻（實體）或滑到牌上點下去（模擬），不是用手指記位置
  opportunities / used
            第一張的配對牌之前翻過、還沒配對 = 一次機會；第二張翻的就是它 = 有利用

判斷：機會 < min_opportunities → 資料不足（flag None）；否則 spoken ≤ max_spoken、
pointing ≤ max_pointing、used ≤ max_used 三個都成立就標記。
score = 沒唸 + 沒指 + 略過比例（0–3），越大越像沒用策略。

離線重播一局（timeline.csv + speech.csv）：
  python speech/mcd/no_strategy.py data/sim/no_strategy/<玩家_時間>
"""
from __future__ import annotations

import csv
import sys
from dataclasses import dataclass, field
from pathlib import Path

PROMPT_TEXT = ("要不要試試看把看到的動物或水果唸出來，這樣比較好記，"
               "或是用手指指著它的位置，可以加深印象喔！")


@dataclass
class Params:
    window: int = 4
    min_opportunities: int = 1
    max_spoken: int = 0
    max_pointing: int = 0
    max_used: int = 0
    reach_s: float = 2.0  # 指認開始後這麼多秒內翻開同一張 = 伸手翻牌，不算指認


def reaching(t: float, slot: str, flips, reach_s: float) -> bool:
    """t 秒開始指著 slot，之後 reach_s 秒內就翻開了它：是伸手翻牌，不是指認策略。flips = [(格位, 時間)]。"""
    return bool(slot) and any(s == slot and t <= ft <= t + reach_s for s, ft in flips)


@dataclass
class _Round:
    first_slot: str
    first_t: float
    second_slot: str = ""
    second_t: float = 0.0
    opportunity: bool = False
    used: bool = False


def kind_of(card_id: str) -> str:
    return card_id.rsplit("_", 1)[0] if "_" in card_id else card_id


@dataclass
class NoStrategyTracker:
    """依序餵翻開（flip）與策略（spoken / pointing），每湊滿一個視窗就回傳判斷。"""
    params: Params = field(default_factory=Params)

    def __post_init__(self):
        self.reset()

    def reset(self) -> None:
        self.rounds: list[_Round] = []
        self.revealed: dict[str, str] = {}  # 格位 → 牌種
        self.matched: set[str] = set()
        self.spoken: list[float] = []
        self.pointing: list[tuple[float, str]] = []  # (時間, 格位)
        self.flips_seen: list[tuple[str, float]] = []  # 所有翻開 (格位, 時間)，判斷伸手翻牌用
        self.n_windows = 0

    def say(self, t: float) -> None:
        self.spoken.append(t)

    def point(self, t: float, slot: str = "") -> None:
        """slot 沒給時無法排除伸手翻牌，一律算指認。"""
        self.pointing.append((t, slot))

    def note_flip(self, slot: str, t: float) -> None:
        """先記下一次翻開（只用來排除伸手翻牌）。flip() 會自己記；要在 flip() 之前收視窗時先呼叫。"""
        if (slot, t) not in self.flips_seen[-2:]:
            self.flips_seen.append((slot, t))

    def flip(self, slot: str, card_id: str, t: float) -> dict | None:
        """一次翻開。開始新回合時，回傳上一個湊滿的視窗判斷（沒有就 None）。"""
        self.note_flip(slot, t)  # 先記：新回合第一張之前那次「停在牌上」是伸手翻它
        kind = kind_of(card_id)
        last = self.rounds[-1] if self.rounds else None
        if last is None or last.second_slot:
            result = self._close_window(end_t=t)
            self.rounds.append(_Round(slot, t))
            self.revealed[slot] = kind
            return result
        if slot == last.first_slot:  # 同一張又翻一次：不算第二張
            return None
        partner = next((s for s, k in self.revealed.items() if k == self.revealed[last.first_slot]
                        and s != last.first_slot and s not in self.matched), "")
        last.second_slot, last.second_t = slot, t
        last.opportunity, last.used = bool(partner), bool(partner) and slot == partner
        if self.revealed[last.first_slot] == kind:
            self.matched.update((last.first_slot, slot))
        self.revealed[slot] = kind
        return None

    def finish(self, t: float) -> dict | None:
        """遊戲結束：最後一個視窗以結束時間收尾。"""
        return self._close_window(end_t=t)

    def _close_window(self, end_t: float) -> dict | None:
        p = self.params
        done = [r for r in self.rounds if r.second_slot]
        if len(done) < p.window or len(done) - p.window + 1 <= self.n_windows:
            return None
        self.n_windows += 1
        win = done[-p.window:]
        start_t = win[0].first_t
        spoken = sum(start_t <= t < end_t for t in self.spoken)
        pointing = sum(start_t <= t < end_t and not reaching(t, slot, self.flips_seen, p.reach_s)
                       for t, slot in self.pointing)
        opportunities = sum(r.opportunity for r in win)
        used = sum(r.used for r in win)
        skip_rate = (opportunities - used) / opportunities if opportunities else 0.0
        if opportunities < p.min_opportunities:
            flag = None
        else:
            flag = int(spoken <= p.max_spoken and pointing <= p.max_pointing and used <= p.max_used)
        reasons = []
        if spoken <= p.max_spoken:
            reasons.append("沒有唸牌名")
        if pointing <= p.max_pointing:
            reasons.append("沒有指認")
        if opportunities and used <= p.max_used:
            reasons.append(f"看過的配對牌 {opportunities} 次都沒翻")
        return {
            "window_id": self.n_windows, "end_round": len(done),
            "start_t": round(start_t, 3), "end_t": round(end_t, 3),
            "spoken": spoken, "pointing": pointing,
            "opportunities": opportunities, "used": used,
            "score": round((spoken <= p.max_spoken) + (pointing <= p.max_pointing) + skip_rate, 3),
            "flag": flag, "reason": "、".join(reasons) if flag else "",
        }


def replay_session(folder: Path, params: Params | None = None) -> list[dict]:
    """重播一局：timeline.csv 的 flip_up / point_start，加上 speech.csv 的 speech.label。"""
    folder = Path(folder)
    events = []  # (時間, 順序, 種類, 格位, 牌號)；同時間時策略先於翻牌
    with open(folder / "timeline.csv", newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["event"] == "flip_up":
                events.append((float(r["time_s"]), 1, "flip", r["slot_id"], r["card_id"]))
            elif r["event"] == "point_start":
                events.append((float(r["time_s"]), 0, "point", r["slot_id"], ""))
    speech = folder / "speech.csv"
    if not speech.exists():
        raise FileNotFoundError(f"{folder} 沒有 speech.csv（這局沒有接語音，無法判斷有沒有唸）")
    with open(speech, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["type"] == "speech.label":
                events.append((float(r["time_s"]), 0, "say", "", ""))
    tracker = NoStrategyTracker(params or Params())
    results = []
    for t, _, kind, slot, card in sorted(events):
        if kind == "flip":
            results.append(tracker.flip(slot, card, t))
        elif kind == "point":
            tracker.point(t, slot)
        else:
            tracker.say(t)
    end_t = max((e[0] for e in events), default=0.0)
    results.append(tracker.finish(end_t + 1e-6))
    return [r for r in results if r]


def main(argv: list[str]) -> None:
    if len(argv) != 1:
        raise SystemExit("用法：python speech/mcd/no_strategy.py <含 timeline.csv、speech.csv 的資料夾>")
    windows = replay_session(Path(argv[0]))
    flagged = sum(w["flag"] == 1 for w in windows)
    print(f"{len(windows)} 個視窗，標記 {flagged} 個")
    for w in windows:
        mark = {1: "*", 0: " ", None: "?"}[w["flag"]]
        print(f" {mark} W{w['window_id']:02} 到第 {w['end_round']:>2} 回合 唸 {w['spoken']} 指 {w['pointing']} "
              f"機會 {w['opportunities']} 利用 {w['used']} score={w['score']:.2f} {w['reason']}")


if __name__ == "__main__":
    main(sys.argv[1:])
