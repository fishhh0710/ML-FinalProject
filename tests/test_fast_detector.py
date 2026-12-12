"""Synthetic contracts: causal features, error handling, grouped evaluation, CLI parity."""
from collections import Counter
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest

import joblib
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from fast_detector import FAST_FEATURES, FastDetector, FastStateTracker, load_session
from training.audit_fast_data import prepare_data
from training.train_fast_model import best_threshold, session_split, session_weights, train_variant


def up(tracker, slot, card, t):
    return tracker.process_event("flip_up", slot, card, t, timing_source="sim_click")


def cover(tracker, *slots):
    for i, slot in enumerate(slots):
        tracker.process_event("flip_down", slot, "", tracker.last_time + 0.1)


class CausalFeatureTests(unittest.TestCase):
    def test_known_positions_remaining_pairs_and_unseen_have_distinct_meanings(self):
        t = FastStateTracker(2, 4)
        up(t, "S01", "lemon_1", 1)
        first = up(t, "S02", "grape_1", 1.3)
        self.assertEqual(first["remaining_pairs"], 4)
        self.assertEqual(first["unseen_cards"], 7)  # before the second reveal
        self.assertEqual(first["known_partner_available"], 0)
        cover(t, "S01", "S02")
        up(t, "S03", "lemon_2", 2)
        known = up(t, "S01", "lemon_1", 2.1)
        self.assertEqual(known["known_partner_available"], 1)
        self.assertEqual(known["used_known_partner"], 1)
        self.assertEqual(known["known_pairs_available"], 1)
        self.assertEqual(known["first_seen_before"], 0)
        self.assertEqual(known["second_seen_before"], 1)
        self.assertEqual(known["second_prev_flips"], 1)
        self.assertEqual(known["partner_age_rounds"], 1)
        up(t, "S04", "banana_1", 3)
        after = up(t, "S05", "watermelon_1", 3.4)
        self.assertEqual(after["remaining_pairs"], 3)
        self.assertEqual(after["unseen_cards"], 4)
        self.assertEqual(after["known_unmatched_cards"], 2)

    def test_second_new_identity_and_future_cover_do_not_change_features(self):
        records = []
        for second in ("lemon_2", "grape_1"):
            t = FastStateTracker()
            up(t, "S01", "lemon_1", 1)
            row = up(t, "S02", second, 1.25)
            before = {f: row[f] for f in FAST_FEATURES}
            if t.awaiting_down:
                cover(t, "S01", "S02")
            self.assertEqual(before, {f: row[f] for f in FAST_FEATURES})
            records.append(before)
        self.assertEqual(records[0], records[1])
        self.assertNotIn("matched", records[0])

    def test_single_reveal_is_remembered_even_when_not_a_round(self):
        t = FastStateTracker()
        up(t, "S01", "lemon_1", 1)
        cover(t, "S01")
        up(t, "S01", "lemon_1", 2)
        row = up(t, "S02", "grape_1", 2.3)
        self.assertEqual(row["round_id"], 1)
        self.assertEqual(row["first_seen_before"], 1)
        self.assertEqual(row["first_prev_flips"], 1)

    def test_missing_cover_id_time_and_slot_fail_closed(self):
        for event, slot, card, at, issue in [
            ("flip_up", "S03", "banana_1", 2, "extra_flip_before_cover"),
            ("flip_up", "S99", "banana_1", 2, "invalid_time_or_slot"),
            ("flip_up", "S03", "banana_1", float("nan"), "invalid_time_or_slot"),
            ("flip_up", "S03", "banana_1", -1, "invalid_time_or_slot"),
        ]:
            t = FastStateTracker()
            up(t, "S01", "lemon_1", 1)
            up(t, "S02", "grape_1", 1.2)
            self.assertIsNone(t.process_event(event, slot, card, at))
            self.assertEqual(t.issues[issue], 1)
            self.assertFalse(t.reliable)
        t = FastStateTracker()
        self.assertIsNone(up(t, "S01", "", 1))
        self.assertFalse(t.reliable)
        t = FastStateTracker()
        up(t, "S01", "lemon_1", 2)
        self.assertIsNone(up(t, "S02", "grape_1", 1))
        self.assertEqual(t.issues["nonmonotonic_time"], 1)

    def test_hidden_layout_and_final_totals_do_not_enter_features(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            (folder / "timeline.csv").write_text(
                "time_s,event,slot_id,card_id\n1,flip_up,S01,lemon_1\n1.2,flip_up,S02,grape_1\n", encoding="utf-8")
            meta = {"source": "sim_game (mouse)", "rows": 2, "cols": 4,
                    "scenario": "fast", "layout": {"S03": "lemon_2"}, "turns": 1}
            (folder / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
            a, _, _ = load_session(folder)
            meta.update(layout={"S08": "lemon_2"}, turns=999, pairs_found=999, scenario="normal")
            (folder / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
            b, _, _ = load_session(folder)
            self.assertEqual({k: a[0][k] for k in FAST_FEATURES}, {k: b[0][k] for k in FAST_FEATURES})
            self.assertNotEqual(a[0]["label"], b[0]["label"])


class InterfaceTests(unittest.TestCase):
    def test_online_offline_parity_and_camera_proxy_opt_in(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            model = DummyClassifier(strategy="prior").fit([[0], [1]], [0, 1])
            model_path = folder / "model.joblib"
            joblib.dump({"model": model, "features": ["pause_s"], "threshold": 0.5,
                         "detector": "fast", "schema_version": 1}, model_path)
            detector = FastDetector(model_path=model_path)
            self.assertEqual(detector.update_from_events([("flip_up", "S01", "lemon_1", "both_tags")], 1000), [])
            row = detector.update_from_events([("flip_up", "S02", "grape_1", "both_tags")], 1300)[0]
            self.assertEqual(row["prediction_available"], 0)
            self.assertEqual(row["flag"], "")
            proxy = FastDetector(model_path=model_path, allow_confirmed_proxy=True)
            proxy.process_event("flip_up", "S01", "lemon_1", 1)
            scored = proxy.process_event("flip_up", "S02", "grape_1", 1.3)
            self.assertEqual(scored["prediction_available"], 1)
            (folder / "timeline.csv").write_text(
                "time_s,event,slot_id,card_id\n1,flip_up,S01,lemon_1\n1.3,flip_up,S02,grape_1\n", encoding="utf-8")
            (folder / "meta.json").write_text(json.dumps({"source": "sim_game (mouse)"}), encoding="utf-8")
            offline, _, _ = load_session(folder)
            for key in FAST_FEATURES:
                self.assertEqual(offline[0][key], scored[key])
            self.assertEqual(detector.predict_record(offline[0])["score"], scored["score"])

    def test_manual_pause_is_not_replaced_by_confirmation_gap(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            (folder / "timeline.csv").write_text(
                "time_s,event,slot_id,card_id\n1,flip_up,S01,lemon_1\n2,flip_up,S02,grape_1\n", encoding="utf-8")
            (folder / "round_annotations.csv").write_text(
                "round_id,first_face_visible_s,second_flip_start_s,pause_label\n1,0,0.2,fast\n", encoding="utf-8")
            rows, _, _ = load_session(folder)
            self.assertEqual(rows[0]["pause_s"], 0.2)
            self.assertEqual(rows[0]["timing_source"], "manual")
            self.assertEqual(rows[0]["label"], "fast")


class EvaluationTests(unittest.TestCase):
    def make_rows(self):
        return [{"session_id": f"{p}_{label}_{i}", "player": p, "label": label,
                 "pause_s": (0.1 if label == "fast" else 2.0) + j * 0.001}
                for p in ("A", "B") for label in ("normal", "fast") for i in range(10) for j in range(i + 1)]

    def test_grouped_holdout_cv_and_weights(self):
        rows = self.make_rows()
        a = session_split(rows, 113062213)
        b = session_split(rows, 113062213)
        np.testing.assert_array_equal(a, b)
        ids = {name: {r["session_id"] for r, s in zip(rows, a) if s == name} for name in ("train", "test")}
        self.assertFalse(ids["train"] & ids["test"])
        self.assertEqual(len(ids["test"]), 8)
        totals = Counter()
        for r, w in zip(rows, session_weights(rows)):
            totals[r["session_id"]] += w
        self.assertAlmostEqual(max(totals.values()), min(totals.values()))
        train = [r for r, s in zip(rows, a) if s == "train"]
        y = np.array([r["label"] == "fast" for r in train], dtype=int)
        folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=1).split(np.zeros((len(y), 1)), y, [r["session_id"] for r in train]))
        for fit, held in folds:
            self.assertFalse({train[i]["session_id"] for i in fit} & {train[i]["session_id"] for i in held})
        model, selected, _, oof = train_variant(train, ["pause_s"], folds, 1)
        self.assertGreater(selected["f1"], 0.95)
        self.assertTrue(np.isfinite(oof).all())

    def test_threshold_and_snapshot_safety(self):
        self.assertEqual(best_threshold(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9]), np.ones(4)), 0.8)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data, snapshot = root / "data", root / "out"
            data.mkdir()
            (data / "note.txt").write_text("hello", encoding="utf-8")
            first = prepare_data(data, snapshot)
            second = prepare_data(data, snapshot)
            self.assertEqual(first["input_sha256"], second["input_sha256"])
            with self.assertRaises(ValueError):
                prepare_data(data, data / "nested")
            (snapshot / "obsolete.txt").write_text("stale", encoding="utf-8")
            with self.assertRaises(ValueError):
                prepare_data(data, snapshot)


if __name__ == "__main__":
    unittest.main()
