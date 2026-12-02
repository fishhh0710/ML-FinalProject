"""模擬遊戲（sim_game）與訓練資料轉換（training/build_dataset.py）的單元測試。"""
import argparse
import csv
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "sim_game"))
sys.path.insert(0, str(ROOT / "training"))

import build_dataset  # noqa: E402
import game  # noqa: E402
import storage  # noqa: E402

# 上排 S01–S04、下排 S05–S08
LAYOUT = {"S01": "lemon_1", "S02": "grape_1", "S03": "banana_1", "S04": "watermelon_1",
          "S05": "grape_2", "S06": "lemon_2", "S07": "watermelon_2", "S08": "banana_2"}
TIMELINE_COLUMNS = ["frame", "time_s", "event", "slot_id", "card_id", "hand_track_id",
                    "handedness", "point_started_s", "point_last_seen_s", "duration_s", "evidence"]
BUILD_ARGS = argparse.Namespace(window=4, min_opportunities=3, min_skips=2, min_repeats=1)


def play(rounds, scenario="normal", root=None):
    """照順序翻牌（失配就蓋回），每張牌間隔 1 秒，存成一局並回傳資料夾。"""
    g = game.MemoryGame(game.Board(2, 4, dict(LAYOUT)))
    t = 0.0
    for a, b in rounds:
        for slot in (a, b):
            t += 1.0
            g.click(slot, t)
        if b not in g.matched:
            for slot in (a, b):
                t += 0.5
                g.click(slot, t)
    return storage.save_session(g, player="T", scenario=scenario, deck="physical", seed=0,
                                duration_s=t, root=root)


def read(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


class BoardTests(unittest.TestCase):
    def test_decks_fill_their_grids(self):
        expected = {"all": (6, 8), "fruit": (3, 6), "animal": (4, 4), "vehicle": (2, 7),
                    "physical": (2, 4), "random8": (2, 4), "random16": (4, 4)}
        for deck, grid in expected.items():
            board = game.Board.deal(deck, seed=1)
            self.assertEqual((board.rows, board.cols), grid, deck)
            self.assertEqual(len(board.layout), grid[0] * grid[1])
            kinds = [game.kind_of(c) for c in board.layout.values()]
            self.assertTrue(all(kinds.count(k) == 2 for k in kinds), deck)

    def test_physical_and_random_decks(self):
        physical = {game.kind_of(c) for c in game.Board.deal("physical", 3).layout.values()}
        self.assertEqual(physical, set(game.PHYSICAL_KINDS))
        for deck in ("random8", "random16"):
            self.assertEqual(game.Board.deal(deck, 5), game.Board.deal(deck, 5))
            draws = {frozenset(game.kind_of(c) for c in game.Board.deal(deck, s).layout.values())
                     for s in range(10)}
            self.assertGreater(len(draws), 1, deck)


class GameRuleTests(unittest.TestCase):
    def setUp(self):
        self.g = game.MemoryGame(game.Board(2, 4, dict(LAYOUT)))

    def events(self):
        return [(e["event"], e["slot_id"]) for e in self.g.events]

    def test_mismatch_must_be_covered_before_next_round(self):
        self.g.click("S01", 1.0)
        self.g.click("S02", 2.0)
        self.assertEqual(self.g.click("S03", 3.0), "先把兩張牌點回去蓋好")
        self.g.click("S01", 4.0)
        self.g.click("S02", 5.0)
        self.g.click("S03", 6.0)
        self.assertEqual(self.events(), [("flip_up", "S01"), ("flip_up", "S02"),
                                         ("flip_down", "S01"), ("flip_down", "S02"),
                                         ("flip_up", "S03")])
        self.assertEqual(len(self.g.turns), 1)
        self.assertFalse(self.g.turns[0].matched)

    def test_match_stays_and_game_finishes(self):
        for a, b in (("S01", "S06"), ("S02", "S05"), ("S03", "S08"), ("S04", "S07")):
            self.g.click(a, 0.0)
            self.g.click(b, 0.0)
        self.assertTrue(self.g.finished)
        self.assertEqual(self.g.pairs_found, 4)
        self.assertIsNone(self.g.click("S01", 1.0))
        self.assertEqual(len(self.g.events), 8)

    def test_single_card_flipped_back_is_not_a_round(self):
        self.g.click("S01", 1.0)
        self.g.click("S01", 2.0)
        self.assertEqual(self.events(), [("flip_up", "S01"), ("flip_down", "S01")])
        self.assertEqual(self.g.turns, [])

    def test_hover_dwell_becomes_pointing(self):
        self.g.hover_enter("S03", 1.0)
        self.g.poll(1.2)
        self.assertEqual(self.g.events, [])
        self.g.poll(1.5)
        self.g.hover_leave(2.0)
        self.g.hover_enter("S04", 3.0)
        self.g.hover_leave(3.1)  # 太短，不算
        self.assertEqual([e["event"] for e in self.g.events], ["point_start", "point_end"])
        self.assertAlmostEqual(self.g.events[1]["duration_s"], 1.0)


class StorageTests(unittest.TestCase):
    def test_session_folder_layout(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = play([("S01", "S02"), ("S03", "S08")], scenario="fast", root=tmp)
            self.assertEqual(folder.parent.name, "fast")
            self.assertEqual(sorted(p.name for p in folder.iterdir()),
                             ["labels.csv", "meta.json", "timeline.csv"])
            with open(folder / "timeline.csv", encoding="utf-8") as f:
                self.assertEqual(next(csv.reader(f)), TIMELINE_COLUMNS)
            self.assertEqual(read(folder / "labels.csv"),
                             [{"round_id": "1", "label": "fast"}, {"round_id": "2", "label": "fast"}])


class BuildDatasetTests(unittest.TestCase):
    def build(self, rounds, scenario="normal"):
        with tempfile.TemporaryDirectory() as tmp:
            folder = play(rounds, scenario, root=tmp)
            return build_dataset.load_session(folder, BUILD_ARGS)

    def test_round_features(self):
        # 1: 看到檸檬(S01)、葡萄(S02)  2: 翻葡萄(S05)時已知 S02，卻翻 S01 → 略過、重翻已知不合
        # 3: 翻葡萄(S05)選 S02 → 有用到已知配對
        _, rounds, _ = self.build([("S01", "S02"), ("S05", "S01"), ("S05", "S02")], "jumpy")
        r1, r2, r3 = rounds
        self.assertEqual((r1["known_partner_slot_before_second"], r1["used_known_partner"]), ("", ""))
        self.assertEqual((r2["known_partner_slot_before_second"], r2["used_known_partner"],
                          r2["repeated_known_miss"]), ("S02", 0, 1))
        self.assertEqual((r3["used_known_partner"], r3["matched"]), (1, 1))
        self.assertEqual((r1["pause_s"], r1["pause_source"]), (1.0, "sim_click"))
        self.assertEqual(r2["first_slot_prev_flips"], 0)
        self.assertEqual(r3["first_slot_prev_flips"], 1)
        self.assertEqual(r3["repeats_prev_round"], 1)
        self.assertEqual(r1["scenario"], "jumpy")
        self.assertEqual(r1["pause_label"], "")  # 只有 normal / fast 情境會自動給

    def test_windows_and_repeat_columns(self):
        stuck = [("S01", "S02"), ("S01", "S03"), ("S01", "S02"), ("S01", "S03"), ("S01", "S02")]
        flips, rounds, windows = self.build(stuck, "repeat")
        self.assertEqual(len(rounds), 5)
        self.assertEqual(len(windows), 2)
        w = windows[0]
        self.assertEqual((w["distinct_slots"], w["max_slot_repeat"]), (3, 4))
        self.assertEqual(w["unseen_available"], 5)
        self.assertLess(w["flip_spread"], 0.5)
        self.assertEqual(w["window_label"], "repeat")
        self.assertEqual(flips[0]["first_observed_s"], flips[0]["confirmed_s"])

    def test_camera_log_validity(self):
        rows = [("flip_up", "S01", "banana_1"), ("flip_up", "S02", "watermelon_1"),
                ("flip_up", "S03", "grape_1"),  # 還沒蓋回又翻
                ("flip_down", "S01", "banana_1"), ("flip_down", "S02", "watermelon_1"),
                ("flip_down", "S03", "grape_1"),
                ("flip_up", "S04", "lemon_1"), ("front_seen", "S04", "lemon_1"),
                ("flip_up", "S05", "lemon_2")]
        with tempfile.TemporaryDirectory() as tmp:
            with open(Path(tmp) / "timeline.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(TIMELINE_COLUMNS)
                for i, (event, slot, card) in enumerate(rows):
                    w.writerow([i, f"{i:.3f}", event, slot, card] + [""] * 6)
            _, rounds, _ = build_dataset.load_session(Path(tmp), BUILD_ARGS)
        self.assertEqual([r["invalid_reason"] for r in rounds],
                         ["extra_flip_before_cover", "front_seen"])
        self.assertEqual([r["round_valid"] for r in rounds], [0, 0])
        self.assertIsNone(rounds[0]["pause_s"])  # 實拍沒有人工標註就不算停頓


if __name__ == "__main__":
    unittest.main()
