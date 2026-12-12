"""Scenario 3 (repeat: fixating on one card or one region) detector & CLI.

Detects when a player repeatedly flips the same card or stays confined to a
small region across consecutive rounds, using a trained ML classifier plus
endgame and cooldown guardrails.

Works both:
  1. Online inside `hand_tracking.py` via `RepeatDetector.update_from_events(...)`
  2. Offline on recorded `timeline.csv` / session folders:
       python repeat_detector.py data/sim/repeat/<session>
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

PROMPT_TEXT = (
    "這樣一直翻同一張，或是同一區的牌容易卡關喔！"
    "要不要試試看翻別張或是往其他地方找找看？"
)
WINDOW_SIZE = 4
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "models" / "repeat_detector.joblib"
FLIP_EVENTS = ("flip_up", "flip_down", "front_seen")

REPEAT_FEATURES = [
    "distinct_slots",
    "distinct_ratio",
    "max_slot_repeat",
    "single_slot_share",
    "repeat_slot_flips_in_window",
    "flip_spread",
    "bbox_area_ratio",
    "consec_round_dist_mean",
    "repeats_prev_sum",
    "rounds_with_repeat",
    "repeat_same_pair",
    "slot_prev_flips_mean",
    "first_known_no_partner",
    "new_card_flips",
    "unseen_available_ratio",
    "n_cards",
]


def kind_of(card_id: str) -> str:
    return card_id.rsplit("_", 1)[0] if card_id else ""


def slot_to_rc(slot_id: str, cols: int) -> tuple[int, int]:
    idx = int(slot_id[1:]) - 1
    return divmod(idx, cols)


def _chebyshev(p: tuple[int, int], q: tuple[int, int]) -> int:
    return max(abs(p[0] - q[0]), abs(p[1] - q[1]))


@dataclass
class RoundRecord:
    round_id: int
    first_slot: str
    second_slot: str
    first_card: str
    second_card: str
    matched: bool
    valid: bool
    time_s: float
    first_is_new: int
    second_is_new: int
    first_prev_flips: int
    second_prev_flips: int
    repeats_prev_round: int
    repeat_same_pair: int
    first_known_no_partner: int
    unseen_after: int


@dataclass
class RepeatAlert:
    window_id: int
    round_id: int
    time_s: float
    score: float
    threshold: float
    prompt: str
    reason: str
    features: dict[str, float]


@dataclass
class _PendingRound:
    round_id: int
    first_slot: str
    first_card: str
    first_time_s: float
    second_slot: str = ""
    second_card: str = ""
    second_time_s: float = 0.0
    matched: bool = False
    problems: list[str] = field(default_factory=list)


class SessionStateTracker:
    """Reconstruct rounds and board context incrementally from flip events."""

    def __init__(self, rows: int = 2, cols: int = 4):
        self.rows = max(1, int(rows))
        self.cols = max(1, int(cols))
        self.n_cards = self.rows * self.cols

        # Round reconstruction state (matches training/build_dataset.py)
        self._matched_slots: set[str] = set()
        self._awaiting_down: set[str] = set()
        self._current: _PendingRound | None = None
        self._round_count = 0

        # Board replay context state
        self._revealed: dict[str, str] = {}
        self._mismatched_pairs: set[frozenset[str]] = set()
        self._flip_counts: Counter[str] = Counter()
        self._prev_slots: set[str] = set()

        self.all_rounds: list[RoundRecord] = []
        self.valid_rounds: list[RoundRecord] = []

    def process_event(
        self, event: str, slot_id: str, card_id: str, time_s: float
    ) -> RoundRecord | None:
        """Consume one timeline event. Return RoundRecord when a 2-flip round completes."""
        if event not in FLIP_EVENTS:
            return None

        if event == "front_seen":
            if self._current is not None and self._current.second_slot == "":
                self._current.problems.append("front_seen")
            return None

        if event == "flip_down":
            if slot_id in self._awaiting_down:
                self._awaiting_down.discard(slot_id)
            elif (
                self._current is not None
                and self._current.second_slot == ""
                and self._current.first_slot == slot_id
            ):
                # Single card flipped back down does not form a round
                self._current = None
                self._round_count = max(0, self._round_count - 1)
            return None

        # event == "flip_up"
        if slot_id in self._matched_slots:
            return None

        if self._awaiting_down:
            if self._current is not None:
                self._current.problems.append("extra_flip_before_cover")
            self._awaiting_down.add(slot_id)
            return None

        if self._current is not None and self._current.second_slot == "":
            if slot_id == self._current.first_slot:
                return None
            self._current.second_slot = slot_id
            self._current.second_card = card_id
            self._current.second_time_s = time_s
            k1 = kind_of(self._current.first_card)
            k2 = kind_of(card_id)
            self._current.matched = bool(k1) and k1 == k2
            if self._current.matched:
                self._matched_slots.update((self._current.first_slot, slot_id))
            else:
                self._awaiting_down.update((self._current.first_slot, slot_id))
            record = self._finalize_round(self._current)
            self._current = None
            return record

        self._round_count += 1
        self._current = _PendingRound(
            round_id=self._round_count,
            first_slot=slot_id,
            first_card=card_id,
            first_time_s=time_s,
        )
        return None

    def _finalize_round(self, pending: _PendingRound) -> RoundRecord:
        a_slot, b_slot = pending.first_slot, pending.second_slot
        a_card, b_card = pending.first_card, pending.second_card
        problems = list(pending.problems)
        if not a_card or not b_card:
            problems.append("missing_card_id")

        unmatched = {
            s: k for s, k in self._revealed.items() if s not in self._matched_slots
        }
        # Note: _matched_slots already got updated if pending.matched is True;
        # compute pre-round unmatched state using matched slots prior to this round.
        if pending.matched:
            pre_matched = self._matched_slots - {a_slot, b_slot}
        else:
            pre_matched = self._matched_slots
        unmatched_before = {
            s: k for s, k in self._revealed.items() if s not in pre_matched
        }
        kinds_before = Counter(unmatched_before.values())

        first_is_new = int(a_slot not in self._revealed)
        second_is_new = int(b_slot not in self._revealed)
        repeat_pair = int(frozenset((a_slot, b_slot)) in self._mismatched_pairs)
        first_known_no_partner = int(
            a_slot in unmatched_before and kinds_before[unmatched_before[a_slot]] < 2
        )

        if a_card:
            self._revealed[a_slot] = kind_of(a_card)
        if b_card:
            self._revealed[b_slot] = kind_of(b_card)
        if not pending.matched:
            self._mismatched_pairs.add(frozenset((a_slot, b_slot)))

        first_prev = self._flip_counts[a_slot]
        second_prev = self._flip_counts[b_slot]
        repeats_prev = len({a_slot, b_slot} & self._prev_slots)
        self._flip_counts.update((a_slot, b_slot))
        self._prev_slots = {a_slot, b_slot}

        unseen_after = max(0, self.n_cards - len(set(self._revealed) | self._matched_slots))
        valid = not problems

        rec = RoundRecord(
            round_id=pending.round_id,
            first_slot=a_slot,
            second_slot=b_slot,
            first_card=a_card,
            second_card=b_card,
            matched=pending.matched,
            valid=valid,
            time_s=pending.second_time_s,
            first_is_new=first_is_new,
            second_is_new=second_is_new,
            first_prev_flips=first_prev,
            second_prev_flips=second_prev,
            repeats_prev_round=repeats_prev,
            repeat_same_pair=repeat_pair,
            first_known_no_partner=first_known_no_partner,
            unseen_after=unseen_after,
        )
        self.all_rounds.append(rec)
        if valid:
            self.valid_rounds.append(rec)
        return rec


def extract_window_features(
    win: list[RoundRecord], rows: int, cols: int
) -> dict[str, float]:
    """Compute the 16 Scenario 3 features from a 4-round valid window."""
    n_cards = rows * cols
    farthest = max(rows - 1, cols - 1) or 1

    slots = [s for r in win for s in (r.first_slot, r.second_slot)]
    counts = Counter(slots)
    distinct_slots = len(counts)
    max_slot_repeat = max(counts.values())
    total_flips = len(slots)  # 8

    positions = [slot_to_rc(s, cols) for s in slots]
    pair_dists = [
        _chebyshev(p, q)
        for i, p in enumerate(positions)
        for q in positions[i + 1 :]
    ]
    spread = (sum(pair_dists) / len(pair_dists) / farthest) if pair_dists else 0.0

    rs = [p[0] for p in positions]
    cs = [p[1] for p in positions]
    bbox_area = (max(rs) - min(rs) + 1) * (max(cs) - min(cs) + 1)
    bbox_area_ratio = bbox_area / n_cards if n_cards > 0 else 1.0

    # Consecutive round spatial proximity: average min/mean Chebyshev shift between consecutive rounds
    consec_shifts = []
    for r_prev, r_curr in zip(win, win[1:]):
        p1 = slot_to_rc(r_prev.first_slot, cols)
        p2 = slot_to_rc(r_prev.second_slot, cols)
        q1 = slot_to_rc(r_curr.first_slot, cols)
        q2 = slot_to_rc(r_curr.second_slot, cols)
        # Optimal slot-to-slot alignment shift between consecutive rounds
        shift = min(
            (_chebyshev(p1, q1) + _chebyshev(p2, q2)) / 2.0,
            (_chebyshev(p1, q2) + _chebyshev(p2, q1)) / 2.0,
        )
        consec_shifts.append(shift / farthest)
    consec_dist_mean = sum(consec_shifts) / len(consec_shifts) if consec_shifts else 0.0

    prev_flips = [
        (r.first_prev_flips + r.second_prev_flips) / 2.0 for r in win
    ]

    return {
        "distinct_slots": float(distinct_slots),
        "distinct_ratio": float(distinct_slots / min(total_flips, n_cards)) if n_cards else 0.0,
        "max_slot_repeat": float(max_slot_repeat),
        "single_slot_share": float(max_slot_repeat / total_flips),
        "repeat_slot_flips_in_window": float(total_flips - distinct_slots),
        "flip_spread": float(spread),
        "bbox_area_ratio": float(bbox_area_ratio),
        "consec_round_dist_mean": float(consec_dist_mean),
        "repeats_prev_sum": float(sum(r.repeats_prev_round for r in win)),
        "rounds_with_repeat": float(sum(1 for r in win if r.repeats_prev_round > 0)),
        "repeat_same_pair": float(sum(r.repeat_same_pair for r in win)),
        "slot_prev_flips_mean": float(sum(prev_flips) / len(prev_flips)),
        "first_known_no_partner": float(sum(r.first_known_no_partner for r in win)),
        "new_card_flips": float(sum(r.first_is_new + r.second_is_new for r in win)),
        "unseen_available_ratio": float(win[-1].unseen_after / n_cards) if n_cards else 0.0,
        "n_cards": float(n_cards),
    }


def _describe_repeat_reason(feats: dict[str, float]) -> str:
    parts = []
    if feats["max_slot_repeat"] >= 3:
        parts.append(f"單張牌4回合重複翻{int(feats['max_slot_repeat'])}次")
    if feats["distinct_slots"] <= 4:
        parts.append(f"僅翻過{int(feats['distinct_slots'])}個位置")
    if feats["flip_spread"] <= 0.42:
        parts.append(f"集中於局部區域(spread={feats['flip_spread']:.2f})")
    if feats["repeat_same_pair"] >= 1:
        parts.append(f"重複同組失配{int(feats['repeat_same_pair'])}次")
    if not parts:
        parts.append(f"連續回合重複格位(repeats={int(feats['repeats_prev_sum'])})")
    return "、".join(parts)


class RepeatDetector:
    """Online & offline Scenario 3 detector using ML model + guardrails."""

    def __init__(
        self,
        rows: int = 2,
        cols: int = 4,
        model_path: Path | None = DEFAULT_MODEL_PATH,
        threshold: float | None = None,
        cooldown_rounds: int = 3,
        min_unseen: int = 1,
        max_matches_in_window: int = 2,
    ):
        self.rows = max(1, int(rows))
        self.cols = max(1, int(cols))
        self.tracker = SessionStateTracker(self.rows, self.cols)
        self.cooldown_rounds = cooldown_rounds
        self.min_unseen = min_unseen
        self.max_matches_in_window = max_matches_in_window
        self.last_prompt_round = -10_000
        self.window_count = 0

        self.bundle = None
        if model_path is not None and Path(model_path).is_file():
            import joblib
            self.bundle = joblib.load(model_path)

        if threshold is not None:
            self.threshold = float(threshold)
        elif self.bundle is not None:
            self.threshold = float(self.bundle["threshold"])
        else:
            self.threshold = 0.5

    def _score(self, feats: dict[str, float]) -> float:
        if self.bundle is None:
            # Rule fallback if model file is unavailable
            hit = (
                feats["max_slot_repeat"] >= 3
                or feats["distinct_slots"] <= 4
                or (feats["repeats_prev_sum"] >= 3 and feats["flip_spread"] <= 0.45)
            )
            return 1.0 if hit else 0.0

        feature_names = self.bundle["features"]
        X = [[float(feats[name]) for name in feature_names]]
        model = self.bundle["model"]
        if hasattr(model, "predict_proba"):
            return float(model.predict_proba(X)[0][1])
        return float(model.decision_function(X)[0])

    def evaluate_latest_window(self) -> tuple[RepeatAlert | None, dict]:
        """Evaluate the most recent 4-round window; return (alert_or_None, info)."""
        if len(self.tracker.valid_rounds) < WINDOW_SIZE:
            return None, {}

        self.window_count += 1
        win = self.tracker.valid_rounds[-WINDOW_SIZE:]
        feats = extract_window_features(win, self.rows, self.cols)
        score = self._score(feats)
        unseen = win[-1].unseen_after
        tight_region_hit = (
            feats["bbox_area_ratio"] <= 0.35
            and feats["flip_spread"] <= 0.35
            and feats["distinct_ratio"] <= 0.50
            and unseen >= 4
        )
        raw_flag = (score >= self.threshold) or tight_region_hit

        win_matches = sum(1 for r in win if r.matched)
        round_id = win[-1].round_id

        guard_blocked = ""
        if unseen < self.min_unseen:
            guard_blocked = "endgame_no_unseen"
        elif win_matches > self.max_matches_in_window:
            guard_blocked = "high_match_progress"
        elif round_id - self.last_prompt_round < self.cooldown_rounds:
            guard_blocked = "cooldown"

        triggered = bool(raw_flag and not guard_blocked)
        reason = _describe_repeat_reason(feats)
        info = {
            "window_id": self.window_count,
            "round_id": round_id,
            "time_s": win[-1].time_s,
            "score": score,
            "threshold": self.threshold,
            "tight_region_rule": int(tight_region_hit),
            "raw_flag": int(raw_flag),
            "triggered": int(triggered),
            "guard_blocked": guard_blocked,
            "reason": reason,
            "features": feats,
        }
        if not triggered:
            return None, info

        self.last_prompt_round = round_id
        alert = RepeatAlert(
            window_id=self.window_count,
            round_id=round_id,
            time_s=win[-1].time_s,
            score=score,
            threshold=self.threshold,
            prompt=PROMPT_TEXT,
            reason=reason,
            features=feats,
        )
        return alert, info

    def update_from_events(
        self, events: Iterable[tuple[str, str, str, str]], time_ms: int
    ) -> list[RepeatAlert]:
        """Feed BoardTracker events for one frame; return any newly triggered alerts."""
        alerts: list[RepeatAlert] = []
        time_s = time_ms / 1000.0
        for event, slot_id, card_id, _evidence in events:
            rec = self.tracker.process_event(event, slot_id, card_id, time_s)
            if rec is not None and rec.valid:
                alert, _ = self.evaluate_latest_window()
                if alert is not None:
                    alerts.append(alert)
        return alerts

    def process_event(
        self, event: str, slot_id: str, card_id: str, time_s: float
    ) -> tuple[RepeatAlert | None, dict]:
        """Feed one raw event row (for offline CSV replay)."""
        rec = self.tracker.process_event(event, slot_id, card_id, time_s)
        if rec is not None and rec.valid:
            return self.evaluate_latest_window()
        return None, {}


def analyze_timeline(
    timeline_path: Path,
    rows: int | None = None,
    cols: int | None = None,
    model_path: Path | None = DEFAULT_MODEL_PATH,
) -> tuple[list[dict], list[RepeatAlert]]:
    """Replay a timeline.csv file and return (window_infos, alerts)."""
    meta_path = timeline_path.parent / "meta.json"
    if (rows is None or cols is None) and meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        rows = rows or int(meta.get("rows", 2))
        cols = cols or int(meta.get("cols", 4))
    rows = rows or 2
    cols = cols or 4

    detector = RepeatDetector(rows=rows, cols=cols, model_path=model_path)
    window_infos: list[dict] = []
    alerts: list[RepeatAlert] = []
    with open(timeline_path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            alert, info = detector.process_event(
                row["event"],
                row.get("slot_id", ""),
                row.get("card_id", ""),
                float(row["time_s"]),
            )
            if info:
                window_infos.append(info)
            if alert is not None:
                alerts.append(alert)
    return window_infos, alerts


def main():
    ap = argparse.ArgumentParser(description="Offline Scenario 3 (repeat) detector CLI.")
    ap.add_argument("target", type=Path, help="Path to timeline.csv or a session folder")
    ap.add_argument("--rows", type=int, default=None, help="Board rows (auto-read from meta.json or 2)")
    ap.add_argument("--cols", type=int, default=None, help="Board cols (auto-read from meta.json or 4)")
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH, help="Trained joblib model path")
    ap.add_argument("--out", type=Path, default=None, help="Optional output CSV for per-window results")
    args = ap.parse_args()

    timeline_path = args.target / "timeline.csv" if args.target.is_dir() else args.target
    if not timeline_path.is_file():
        raise SystemExit(f"Cannot find timeline.csv at {timeline_path}")

    infos, alerts = analyze_timeline(timeline_path, rows=args.rows, cols=args.cols, model_path=args.model)
    print(f"Analyzed {timeline_path}: {len(infos)} windows, {len(alerts)} prompt(s) triggered.")
    for info in infos:
        f = info["features"]
        status = "TRIGGER" if info["triggered"] else (
            f"BLOCKED({info['guard_blocked']})" if info["raw_flag"] else "normal"
        )
        print(
            f"  W{info['window_id']:02} (R{info['round_id']:02}, t={info['time_s']:.2f}s) "
            f"score={info['score']:+.3f} (thr={info['threshold']:+.3f}) [{status}] "
            f"distinct={int(f['distinct_slots'])} max_rep={int(f['max_slot_repeat'])} "
            f"spread={f['flip_spread']:.2f} | {info['reason']}"
        )
    if alerts:
        print(f"\nPrompt text: {PROMPT_TEXT}")

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        cols_out = ["window_id", "round_id", "time_s", "score", "threshold", "raw_flag", "triggered", "guard_blocked", "reason"]
        with open(args.out, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(cols_out)
            for info in infos:
                w.writerow([info[c] for c in cols_out])
        print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
