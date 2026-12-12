"""Scenario 1: replay flip events, combine timing with observable board context.

Offline: python fast_detector.py SESSION --model training/output/fast/fast_model.joblib
Online: FastDetector(...).update_from_events(board_events, time_ms)
No camera, model-training, or hidden deck-layout dependency in the state tracker.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path

DEFAULT_MODEL = Path(__file__).resolve().parent / "training/output/fast/fast_model.joblib"
TIME_FEATURES = ["pause_s"]
CONTEXT_FEATURES = [
    "n_cards", "remaining_pairs", "remaining_pair_ratio", "unseen_cards",
    "unseen_ratio", "known_unmatched_cards", "known_pairs_available",
    "known_partner_available", "first_seen_before", "first_prev_flips",
    "second_seen_before", "second_prev_flips", "used_known_partner",
    "chose_known_nonpartner", "partner_age_rounds", "slot_distance",
]
FAST_FEATURES = TIME_FEATURES + CONTEXT_FEATURES


def kind_of(card):
    return card.rsplit("_", 1)[0] if card else ""


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows, columns):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


class FastStateTracker:
    """Emit one causal feature row when the second distinct card is revealed.

Only already observed card identities enter features. The current second card's
identity/outcome, later cover time, labels and meta.layout never enter features.
Malformed/missing observations stop subsequent predictions until a new tracker
is created; silently inventing board state would be unsafe for evaluation.
"""

    def __init__(self, rows=2, cols=4):
        self.rows, self.cols = int(rows), int(cols)
        if self.rows <= 0 or self.cols <= 0 or self.rows * self.cols % 2:
            raise ValueError("Board must have a positive, even number of cards")
        self.n_cards = self.rows * self.cols
        self.known, self.last_seen = {}, {}
        self.flips = Counter()
        self.matched, self.awaiting_down = set(), set()
        self.pending = None
        self.round_id = 0
        self.last_time = -math.inf
        self.reliable = True
        self.issues = Counter()

    def _issue(self, name):
        self.issues[name] += 1
        self.reliable = False

    def process_event(self, event, slot, card, time_s, *, pause_s=None,
                      timing_source="confirmed_gap"):
        if event not in ("flip_up", "flip_down", "front_seen"):
            return None
        try:
            time_s = float(time_s)
            index = int(slot[1:])
            if not math.isfinite(time_s) or time_s < 0 or not slot.startswith("S") or not 1 <= index <= self.n_cards:
                raise ValueError()
        except (ValueError, TypeError):
            self._issue("invalid_time_or_slot")
            return None
        if time_s < self.last_time:
            self._issue("nonmonotonic_time")
        self.last_time = time_s
        if not self.reliable:
            return None
        if event == "front_seen":
            self._issue("front_seen_without_known_start")
            return None
        if event == "flip_down":
            if slot in self.awaiting_down:
                self.awaiting_down.remove(slot)
            elif self.pending and slot == self.pending["slot"]:
                self.pending = None
                self.round_id -= 1
            return None
        if slot in self.matched:
            self._issue("matched_slot_flipped")
            return None
        if self.awaiting_down:
            self._issue("extra_flip_before_cover")
            return None
        if self.pending and slot == self.pending["slot"]:
            self._issue("duplicate_flip_up")
            return None
        if not card or not kind_of(card):
            self._issue("missing_card_id")
            return None
        if slot in self.known and self.known[slot] != kind_of(card):
            self._issue("card_changed_in_slot")
            return None
        if self.pending is None:
            self.round_id += 1
            self.pending = {"slot": slot, "card": card, "time_s": time_s,
                            "seen": int(slot in self.known), "prev_flips": self.flips[slot]}
            self.known[slot] = kind_of(card)
            self.last_seen[slot] = self.round_id
            self.flips[slot] += 1
            return None

        first = self.pending
        pause = time_s - first["time_s"] if pause_s is None else float(pause_s)
        if not math.isfinite(pause) or pause < 0:
            self._issue("invalid_pause")
            return None
        available = {s: k for s, k in self.known.items() if s not in self.matched}
        partners = [s for s, k in available.items()
                    if s != first["slot"] and k == kind_of(first["card"])]
        second_known = slot in self.known
        counts = Counter(available.values())
        remaining = (self.n_cards - len(self.matched)) // 2
        unseen = self.n_cards - len(self.known)
        ar, ac = divmod(int(first["slot"][1:]) - 1, self.cols)
        br, bc = divmod(index - 1, self.cols)
        record = {
            "round_id": self.round_id, "time_s": time_s,
            "first_slot_id": first["slot"], "second_slot_id": slot,
            "timing_source": timing_source, "pause_s": pause,
            "n_cards": self.n_cards, "remaining_pairs": remaining,
            "remaining_pair_ratio": 2 * remaining / self.n_cards,
            "unseen_cards": unseen, "unseen_ratio": unseen / self.n_cards,
            "known_unmatched_cards": len(available),
            "known_pairs_available": sum(c // 2 for c in counts.values()),
            "known_partner_available": int(bool(partners)),
            "first_seen_before": first["seen"], "first_prev_flips": first["prev_flips"],
            "second_seen_before": int(second_known), "second_prev_flips": self.flips[slot],
            "used_known_partner": int(slot in partners),
            "chose_known_nonpartner": int(second_known and self.known[slot] != kind_of(first["card"])),
            "partner_age_rounds": min((self.round_id - self.last_seen[s] for s in partners), default=0),
            "slot_distance": max(abs(ar - br), abs(ac - bc)) / max(self.rows - 1, self.cols - 1, 1),
        }
        # Update using the second identity only AFTER constructing all features.
        self.known[slot] = kind_of(card)
        self.last_seen[slot] = self.round_id
        self.flips[slot] += 1
        if kind_of(first["card"]) == kind_of(card):
            self.matched.update((first["slot"], slot))
        else:
            self.awaiting_down.update((first["slot"], slot))
        self.pending = None
        return record


def load_session(folder, rows=None, cols=None):
    """Replay a native session. Meta layout/final totals are never passed to tracker."""
    folder = Path(folder)
    meta_file = folder / "meta.json"
    meta = json.loads(meta_file.read_text(encoding="utf-8-sig")) if meta_file.exists() else {}
    tracker = FastStateTracker(rows or meta.get("rows", 2), cols or meta.get("cols", 4))
    labels = {int(r["round_id"]): r["label"] for r in read_csv(folder / "labels.csv")} if (folder / "labels.csv").exists() else {}
    notes = {int(r["round_id"]): r for r in read_csv(folder / "round_annotations.csv")} if (folder / "round_annotations.csv").exists() else {}
    source = meta.get("source", "unknown")
    simulated = source.startswith("sim_game")
    rows = []
    for event in read_csv(folder / "timeline.csv"):
        note = notes.get(tracker.round_id, {}) if tracker.pending else {}
        pause, timing = None, "sim_click" if simulated else "confirmed_gap"
        if not simulated and event["event"] == "flip_up" and tracker.pending:
            visible = note.get("first_face_visible_s")
            start = note.get("second_flip_start_s")
            if visible not in (None, "") and start not in (None, ""):
                pause, timing = float(start) - float(visible), "manual"
        record = tracker.process_event(event["event"], event.get("slot_id", ""),
                                       event.get("card_id", ""), event["time_s"],
                                       pause_s=pause, timing_source=timing)
        if record:
            scenario = labels.get(record["round_id"], meta.get("scenario", ""))
            record.update(session_id=folder.name, player=meta.get("player", "unknown"),
                          source=source, board=f"{tracker.rows}x{tracker.cols}", scenario=scenario,
                          label=(scenario if simulated else note.get("pause_label", "")))
            rows.append(record)
    return rows, tracker, meta


def predict_scores(model, X):
    if hasattr(model, "predict_proba"):
        positive = list(model.classes_).index(1)
        return model.predict_proba(X)[:, positive]
    return model.decision_function(X)


class FastDetector:
    """Public incremental API; confirmed camera gaps require explicit opt-in.

update_from_events returns scored round dicts (including normal decisions).
process_event accepts pause_s + timing_source='manual'/'sim_click' if available.
"""

    def __init__(self, rows=2, cols=4, model_path=DEFAULT_MODEL, *, allow_confirmed_proxy=False):
        import joblib
        self.bundle = joblib.load(model_path)
        if self.bundle.get("detector") != "fast" or self.bundle.get("schema_version") != 1:
            raise ValueError("Expected a schema_version=1 fast model bundle")
        self.tracker = FastStateTracker(rows, cols)
        self.allow_confirmed_proxy = allow_confirmed_proxy

    def process_event(self, event, slot_id, card_id, time_s, **kwargs):
        record = self.tracker.process_event(event, slot_id, card_id, time_s, **kwargs)
        if record is None:
            return None
        return self.predict_record(record)

    def predict_record(self, record):
        record = dict(record)
        available = record["timing_source"] in ("sim_click", "manual") or (
            record["timing_source"] == "confirmed_gap" and self.allow_confirmed_proxy)
        record.update(prediction_available=int(available), score="", flag="",
                      threshold=self.bundle["threshold"],
                      reason="" if available else "confirmed_gap_is_not_observation_pause")
        if available:
            X = [[record[name] for name in self.bundle["features"]]]
            record["score"] = float(predict_scores(self.bundle["model"], X)[0])
            record["flag"] = int(record["score"] >= self.bundle["threshold"])
        return record

    def update_from_events(self, events, time_ms):
        records = []
        for event, slot, card, _evidence in events:
            record = self.process_event(event, slot, card, time_ms / 1000)
            if record is not None:
                records.append(record)
        return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path, help="Session folder or timeline CSV")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--rows", type=int)
    parser.add_argument("--cols", type=int)
    parser.add_argument("--out", type=Path, default=Path("training/output/fast/predictions.csv"))
    parser.add_argument("--allow-confirmed-proxy", action="store_true")
    args = parser.parse_args()
    timeline = args.target / "timeline.csv" if args.target.is_dir() else args.target
    if timeline.name == "timeline.csv":
        records, tracker, _ = load_session(timeline.parent, args.rows, args.cols)
        rows, cols = tracker.rows, tracker.cols
    else:
        rows, cols = args.rows or 2, args.cols or 4
        tracker = FastStateTracker(rows, cols)
        records = []
        for ev in read_csv(timeline):
            record = tracker.process_event(ev["event"], ev.get("slot_id", ""),
                                           ev.get("card_id", ""), ev["time_s"])
            if record:
                records.append(record)
    detector = FastDetector(rows, cols, args.model, allow_confirmed_proxy=args.allow_confirmed_proxy)
    predictions = [detector.predict_record(r) for r in records]
    columns = ["session_id", "round_id", "time_s", "timing_source", "prediction_available",
               "score", "threshold", "flag", "reason"] + FAST_FEATURES
    write_csv(args.out, predictions, columns)
    print(json.dumps({"rounds": len(predictions), "flagged": sum(r["flag"] == 1 for r in predictions),
                      "abstained": sum(not r["prediction_available"] for r in predictions),
                      "issues": dict(tracker.issues), "out": str(args.out)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
