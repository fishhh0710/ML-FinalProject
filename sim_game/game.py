"""翻牌記憶遊戲的規則與事件紀錄（不含畫面）。

回合規則與實體版 memory_game.py 相同：一回合翻兩張不同的牌；配對成功就留著，
失配要兩張都蓋回才能翻下一回合。時間由呼叫端傳入（秒，從開局算），方便測試。
"""
import json
import random
from dataclasses import dataclass
from pathlib import Path

ASSETS = Path(__file__).resolve().parent / "assets" / "cards"
DECKS = ("all", "fruit", "animal", "vehicle", "physical", "random8", "random16")
PHYSICAL_KINDS = ("lemon", "grape", "watermelon", "banana")  # 實體版那 8 張
FIXED_GRIDS = {  # 從整副牌隨機抽幾組圖，排成固定盤面
    "random8": (2, 4),   # 4 組，同實體版 2×4
    "random16": (4, 4),  # 8 組
}
DWELL_S = 0.4  # 停留多久算「手指指著」（同 session_timeline.py 預設）


def load_catalog():
    return json.loads((ASSETS / "cards.json").read_text(encoding="utf-8"))


def kind_of(card_id):
    """lemon_1 → lemon"""
    return card_id.rsplit("_", 1)[0]


def deck_kinds(catalog, deck):
    if deck == "physical":
        return list(PHYSICAL_KINDS)
    whole_deck = deck == "all" or deck in FIXED_GRIDS
    return sorted({c["kind"] for c in catalog if whole_deck or c["category"] == deck})


def auto_grid(n_cards):
    """排成最接近方正的盤面（列 ≤ 欄）：48 → 6×8、18 → 3×6、8 → 2×4。"""
    rows = max(r for r in range(1, int(n_cards ** 0.5) + 1) if n_cards % r == 0)
    return rows, n_cards // rows


@dataclass(frozen=True)
class Board:
    rows: int
    cols: int
    layout: dict  # 格位 S01… → 牌號，由上到下、由左到右編號

    @classmethod
    def deal(cls, deck="all", seed=None, rows=None, cols=None):
        kinds = deck_kinds(load_catalog(), deck)
        if rows is None or cols is None:
            rows, cols = FIXED_GRIDS.get(deck) or auto_grid(2 * len(kinds))
        n_pairs, odd = divmod(rows * cols, 2)
        if odd:
            raise ValueError("格子數要是偶數")
        if n_pairs > len(kinds):
            raise ValueError(f"{deck} 只有 {len(kinds)} 對，放不滿 {rows}×{cols}")
        rng = random.Random(seed)
        chosen = kinds if n_pairs == len(kinds) else rng.sample(kinds, n_pairs)
        cards = [f"{k}_{i}" for k in chosen for i in (1, 2)]
        rng.shuffle(cards)
        return cls(rows, cols, {f"S{i + 1:02d}": c for i, c in enumerate(cards)})


@dataclass(frozen=True)
class Turn:
    number: int
    first_slot: str
    second_slot: str
    matched: bool
    time_s: float


class MemoryGame:
    def __init__(self, board):
        self.board = board
        self.face_up, self.matched, self.awaiting = set(), set(), set()
        self.selection = []
        self.turns = []
        self.events = []  # 時間軸事件，欄位見 storage.TIMELINE_COLUMNS
        self._hover = None  # [格位, 進入時間, 已記 point_start]

    @property
    def finished(self):
        return len(self.matched) == len(self.board.layout)

    @property
    def pairs_found(self):
        return len(self.matched) // 2

    # ── 翻牌 ──
    def click(self, slot, t):
        """點一格。回傳給玩家的提醒文字（沒有就回傳 None）。"""
        if slot in self.matched or self.finished:
            return None
        if slot in self.face_up:
            return self._flip_down(slot, t)
        if self.awaiting:
            return "先把兩張牌點回去蓋好"
        self._flip_up(slot, t)
        return None

    def _flip_up(self, slot, t):
        self.face_up.add(slot)
        self.selection.append(slot)
        self._log(t, "flip_up", slot, evidence="both_tags")
        if len(self.selection) < 2:
            return
        a, b = self.selection
        matched = kind_of(self.board.layout[a]) == kind_of(self.board.layout[b])
        self.turns.append(Turn(len(self.turns) + 1, a, b, matched, t))
        if matched:
            self.matched.update((a, b))
            self.selection.clear()
        else:
            self.awaiting.update((a, b))

    def _flip_down(self, slot, t):
        if slot in self.awaiting:
            self.awaiting.discard(slot)
            if not self.awaiting:
                self.selection.clear()
        elif self.selection == [slot]:  # 只翻一張就蓋回
            self.selection.clear()
        else:
            return None
        self.face_up.discard(slot)
        self._log(t, "flip_down", slot, evidence="white_back")
        return None

    # ── 手指停留（滑鼠停在牌上） ──
    def hover_enter(self, slot, t):
        self.hover_leave(t)
        self._hover = [slot, t, False]

    def hover_leave(self, t, evidence="slot_changed"):
        if self._hover and self._hover[2]:
            slot, start, _ = self._hover
            self._log(t, "point_end", slot, evidence=evidence, point_started_s=start,
                      point_last_seen_s=t, duration_s=t - start)
        self._hover = None

    def poll(self, t):
        """定時呼叫：停留超過 DWELL_S 就記 point_start。"""
        if self._hover and not self._hover[2] and t - self._hover[1] >= DWELL_S:
            slot, start, _ = self._hover
            self._hover[2] = True
            self._log(t, "point_start", slot, evidence="dwell_threshold",
                      point_started_s=start, point_last_seen_s=t)

    def end(self, t):
        self.hover_leave(t, evidence="session_end")

    # ── 紀錄 ──
    def _log(self, t, event, slot, **fields):
        is_point = event.startswith("point")
        card = self.board.layout[slot] if not is_point or slot in self.face_up else ""
        row = {"time_s": t, "event": event, "slot_id": slot, "card_id": card}
        if is_point:
            row.update(hand_track_id=1, handedness="Right")
        row.update(fields)
        self.events.append(row)
