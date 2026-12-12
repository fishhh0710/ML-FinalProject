import csv
import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import pymupdf

from board_tracker import BoardTracker, CardTagBoardTracker, detect_tag_board
from card_locator import CardLocator, DEFAULT_DECK_PATH
from memory_game import GamePanel, MemoryGame
from repeat_detector import (
    DEFAULT_MODEL_PATH,
    PROMPT_TEXT,
    RepeatDetector,
    analyze_timeline,
)
from training.build_dataset import load_session
from tools.make_16card_pdf import COL_X, CARD_H, CARD_W, ROW_Y

REPO_ROOT = Path(__file__).resolve().parent.parent
PDF_16_PATH = REPO_ROOT.parent / "卡牌_16張雙面含背面AprilTag.pdf"


def _render_16_grid_frames():
    """Render synthetic 1920x1080 4x4 back-card and front-card frames from the PDF."""
    doc = pymupdf.open(str(PDF_16_PATH))
    scale = 150 / 72.0
    page_imgs = []
    for pno in range(4):
        pix = doc[pno].get_pixmap(dpi=150)
        arr = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)
        page_imgs.append(cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))
    doc.close()

    deck = json.loads(DEFAULT_DECK_PATH.read_text(encoding="utf-8"))
    # Dark wood-like tabletop so white-back contrast wouldn't even be relied upon,
    # testing pure back-tag mode!
    back_board = np.full((1080, 1920, 3), (45, 55, 65), dtype=np.uint8)
    front_board = back_board.copy()

    w_px = round(CARD_W * scale)
    h_px = round(CARD_H * scale)
    cell_w, cell_h = 260, 165
    margin_x, margin_y = 220, 110
    gap_x, gap_y = 60, 50

    slot_rects = []
    for idx, card in enumerate(deck["cards"]):
        r, c = divmod(idx, 4)
        dx = margin_x + c * (cell_w + gap_x)
        dy = margin_y + r * (cell_h + gap_y)

        # Front crop from PDF
        fp_idx = card["print_page_front"] - 1
        fr = card["print_row"] - 1
        fc = card["print_col_front"] - 1
        fx0 = round(COL_X[fc] * scale)
        fy0 = round(ROW_Y[fr] * scale)
        f_crop = cv2.resize(page_imgs[fp_idx][fy0:fy0 + h_px, fx0:fx0 + w_px], (cell_w, cell_h))

        # Back crop from PDF (mirrored col)
        bp_idx = card["print_page_back"] - 1
        bc = card["print_col_back"] - 1
        bx0 = round(COL_X[bc] * scale)
        by0 = round(ROW_Y[fr] * scale)
        b_crop = cv2.resize(page_imgs[bp_idx][by0:by0 + h_px, bx0:bx0 + w_px], (cell_w, cell_h))

        front_board[dy:dy + cell_h, dx:dx + cell_w] = f_crop
        back_board[dy:dy + cell_h, dx:dx + cell_w] = b_crop
        slot_rects.append((card["card_id"], dx, dy, cell_w, cell_h))

    return back_board, front_board, slot_rects


class SixteenCardVisionTests(unittest.TestCase):
    def test_deck_json_no_tag_overlap(self):
        deck = json.loads(DEFAULT_DECK_PATH.read_text(encoding="utf-8"))
        cards = deck["cards"]
        self.assertEqual(len(cards), 16)
        front_ids = [int(tid) for c in cards for tid in c["front_tags"]]
        back_ids = [int(tid) for c in cards for tid in c["back_tags"]]
        self.assertEqual(len(set(front_ids)), 32)
        self.assertEqual(len(set(back_ids)), 32)
        self.assertFalse(set(front_ids) & set(back_ids))
        self.assertFalse(set(front_ids) & set(range(16)))
        self.assertEqual(sorted(back_ids), list(range(100, 132)))

    @unittest.skipUnless(PDF_16_PATH.is_file(), "Generated 16-card PDF not present")
    def test_locator_and_back_tag_board_tracker_4x4(self):
        back_board, front_board, slot_rects = _render_16_grid_frames()
        locator = CardLocator()

        back_res = locator.locate(back_board)
        self.assertEqual(len(back_res["back_cards"]), 16)
        self.assertEqual(len(back_res["cards"]), 0)

        cal = detect_tag_board(back_res, 16, (1920, 1080), rows=4, cols=4)
        self.assertIsNotNone(cal)
        self.assertEqual(cal["mode"], "back_tag")
        self.assertEqual((cal["rows"], cal["cols"]), (4, 4))
        self.assertEqual([s["slot_id"] for s in cal["slots"]], [f"S{i:02}" for i in range(1, 17)])

        tracker = BoardTracker(cal, back_board)
        # Confirm initial face-down state across 3 frames
        for _ in range(3):
            ev = tracker.update(back_board, back_res, [])
            self.assertEqual(ev, [])
        self.assertTrue(all(s.face == "down" for s in tracker.slots))

        # Flip S01 (car_1) and S02 (car_2) face-up on a dark surface
        mixed = back_board.copy()
        for idx in (0, 1):
            _, dx, dy, cw, ch = slot_rects[idx]
            mixed[dy:dy + ch, dx:dx + cw] = front_board[dy:dy + ch, dx:dx + cw]
        mixed_res = locator.locate(mixed)

        self.assertEqual(tracker.update(mixed, mixed_res, []), [])
        self.assertEqual(tracker.update(mixed, mixed_res, []), [])
        flips_up = tracker.update(mixed, mixed_res, [])
        self.assertEqual(len(flips_up), 2)
        self.assertEqual(flips_up[0][0], "flip_up")
        self.assertEqual(flips_up[0][1], "S01")
        self.assertEqual(flips_up[0][2], "car_1")
        self.assertEqual(flips_up[1][1], "S02")
        self.assertEqual(flips_up[1][2], "car_2")

        # Flip S01 back down using back AprilTags
        mixed_down = mixed.copy()
        _, dx, dy, cw, ch = slot_rects[0]
        mixed_down[dy:dy + ch, dx:dx + cw] = back_board[dy:dy + ch, dx:dx + cw]
        down_res = locator.locate(mixed_down)
        for _ in range(2):
            self.assertEqual(tracker.update(mixed_down, down_res, []), [])
        flips_down = tracker.update(mixed_down, down_res, [])
        self.assertEqual(len(flips_down), 1)
        self.assertEqual(flips_down[0][0], "flip_down")
        self.assertEqual(flips_down[0][1], "S01")
        self.assertEqual(flips_down[0][2], "car_1")
        self.assertTrue(flips_down[0][3].startswith("back_"))

    @unittest.skipUnless(PDF_16_PATH.is_file(), "Generated 16-card PDF not present")
    def test_upscale_recovers_small_tags_and_rescales_coordinates(self):
        back_board, _, _ = _render_16_grid_frames()
        small = cv2.resize(back_board, (960, 540), interpolation=cv2.INTER_AREA)
        locator = CardLocator()
        res_1x = locator.locate(small, upscale=1.0)
        res_2x = locator.locate(small, upscale=2.0)
        self.assertGreaterEqual(len(res_2x["back_cards"]), len(res_1x["back_cards"]))
        self.assertEqual(len(res_2x["back_cards"]), 16)
        self.assertEqual(res_2x["frame_size_px"], [960, 540])
        for card in res_2x["back_cards"]:
            cx, cy = card["center_px"]
            self.assertTrue(0 <= cx < 960 and 0 <= cy < 540)

    @unittest.skipUnless(PDF_16_PATH.is_file(), "Generated 16-card PDF not present")
    def test_dynamic_card_tag_board_tracker_incremental_and_movement(self):
        back_board, front_board, slot_rects = _render_16_grid_frames()
        locator = CardLocator()

        # Starts immediately with 0 pre-calibrated slots, but knows expected slot_count=16
        tracker = CardTagBoardTracker(back_board, count=16, rows=4, cols=4)
        self.assertEqual(tracker.slot_count, 16)
        self.assertEqual(len(tracker.slots), 0)
        self.assertEqual(MemoryGame(tracker.slot_count).goal, 8)

        # Frame 1-3: only first 12 cards visible (cards appear incrementally)
        partial = np.full_like(back_board, (45, 55, 65))
        for idx in range(12):
            _, dx, dy, cw, ch = slot_rects[idx]
            partial[dy:dy + ch, dx:dx + cw] = back_board[dy:dy + ch, dx:dx + cw]
        partial_res = locator.locate(partial)
        for _ in range(3):
            self.assertEqual(tracker.update(partial, partial_res, []), [])
        self.assertEqual(len(tracker.slots), 12)
        self.assertEqual(len({s.name for s in tracker.slots}), 12)

        # Flip car_1 (idx 0) face-up -> locks existing slot_id assignments
        flipped = partial.copy()
        _, dx0, dy0, cw0, ch0 = slot_rects[0]
        flipped[dy0:dy0 + ch0, dx0:dx0 + cw0] = front_board[dy0:dy0 + ch0, dx0:dx0 + cw0]
        flipped_res = locator.locate(flipped)
        self.assertEqual(tracker.update(flipped, flipped_res, []), [])
        self.assertEqual(tracker.update(flipped, flipped_res, []), [])
        up_events = tracker.update(flipped, flipped_res, [])
        self.assertEqual(len(up_events), 1)
        self.assertEqual(up_events[0][0], "flip_up")
        self.assertEqual(up_events[0][2], "car_1")
        car1_slot = up_events[0][1]

        # Remaining 4 cards appear later -> get unique unused slot_ids without disturbing car1_slot
        full_flipped = back_board.copy()
        full_flipped[dy0:dy0 + ch0, dx0:dx0 + cw0] = front_board[dy0:dy0 + ch0, dx0:dx0 + cw0]
        full_res = locator.locate(full_flipped)
        for _ in range(3):
            tracker.update(full_flipped, full_res, [])
        self.assertEqual(len(tracker.slots), 16)
        self.assertEqual(len({s.name for s in tracker.slots}), 16)
        self.assertEqual(tracker.cards["car_1"].name, car1_slot)

        # Slide/move car_1 by (+40 px right, +25 px down) while placing it face-down!
        moved_back = np.full_like(back_board, (45, 55, 65))
        for idx in range(1, 16):
            _, dx, dy, cw, ch = slot_rects[idx]
            moved_back[dy:dy + ch, dx:dx + cw] = back_board[dy:dy + ch, dx:dx + cw]
        new_dx, new_dy = dx0 + 40, dy0 + 25
        moved_back[new_dy:new_dy + ch0, new_dx:new_dx + cw0] = back_board[dy0:dy0 + ch0, dx0:dx0 + cw0]
        moved_res = locator.locate(moved_back)
        self.assertEqual(tracker.update(moved_back, moved_res, []), [])
        self.assertEqual(tracker.update(moved_back, moved_res, []), [])
        down_events = tracker.update(moved_back, moved_res, [])
        self.assertEqual(len(down_events), 1)
        self.assertEqual(down_events[0][0], "flip_down")
        self.assertEqual(down_events[0][1], car1_slot)
        self.assertEqual(down_events[0][2], "car_1")
        self.assertTrue(down_events[0][3].startswith("back_"))

        # Fingertip lookup tracks car_1 at its NEW shifted center
        hit = tracker.at((new_dx + cw0 / 2.0, new_dy + ch0 / 2.0))
        self.assertIsNotNone(hit)
        self.assertEqual(hit.card_id, "car_1")
        self.assertEqual(hit.name, car1_slot)

    @unittest.skipUnless(PDF_16_PATH.is_file(), "Generated 16-card PDF not present")
    def test_roi_locate_preserves_full_frame_coordinates(self):
        back_board, _, slot_rects = _render_16_grid_frames()
        locator = CardLocator()
        full_res = locator.locate(back_board)
        _, dx, dy, cw, ch = slot_rects[0]
        roi = (dx - 20, dy - 20, dx + cw + 20, dy + ch + 20)
        roi_res = locator.locate(back_board, roi=roi)
        self.assertEqual(roi_res["frame_size_px"], full_res["frame_size_px"])
        self.assertEqual(len(roi_res["back_cards"]), 1)
        self.assertEqual(roi_res["back_cards"][0]["card_id"], "car_1")
        full_car1 = next(c for c in full_res["back_cards"] if c["card_id"] == "car_1")
        self.assertAlmostEqual(roi_res["back_cards"][0]["center_px"][0], full_car1["center_px"][0], delta=1.5)
        self.assertAlmostEqual(roi_res["back_cards"][0]["center_px"][1], full_car1["center_px"][1], delta=1.5)


class RepeatDetectorTests(unittest.TestCase):
    def _run_rounds(self, detector: RepeatDetector, pairs):
        alerts = []
        t_ms = 1000
        for s1, c1, s2, c2 in pairs:
            alerts.extend(detector.update_from_events([("flip_up", s1, c1, "both_tags")], t_ms))
            t_ms += 800
            alerts.extend(detector.update_from_events([("flip_up", s2, c2, "both_tags")], t_ms))
            t_ms += 1200
            if c1.rsplit("_", 1)[0] != c2.rsplit("_", 1)[0]:
                alerts.extend(detector.update_from_events(
                    [("flip_down", s1, c1, "back_both_tags"), ("flip_down", s2, c2, "back_both_tags")],
                    t_ms,
                ))
                t_ms += 800
        return alerts

    def test_single_card_fixation_triggers_exact_prompt(self):
        det = RepeatDetector(rows=4, cols=4, model_path=DEFAULT_MODEL_PATH)
        rounds = [
            ("S01", "car_1", "S02", "bus_1"),
            ("S01", "car_1", "S05", "frog_1"),
            ("S01", "car_1", "S06", "lion_1"),
            ("S01", "car_1", "S02", "bus_1"),
        ]
        alerts = self._run_rounds(det, rounds)
        self.assertGreaterEqual(len(alerts), 1)
        self.assertEqual(alerts[0].prompt, PROMPT_TEXT)

    def test_regional_fixation_triggers_prompt(self):
        det = RepeatDetector(rows=4, cols=4, model_path=DEFAULT_MODEL_PATH)
        # Strictly confined to top-left 2x2 quadrant (S01, S02, S05, S06) on 4x4 board
        rounds = [
            ("S01", "car_1", "S02", "bus_1"),
            ("S05", "frog_1", "S06", "lion_1"),
            ("S01", "car_1", "S05", "frog_1"),
            ("S02", "bus_1", "S06", "lion_1"),
        ]
        alerts = self._run_rounds(det, rounds)
        self.assertGreaterEqual(len(alerts), 1)
        self.assertEqual(alerts[0].prompt, PROMPT_TEXT)

    def test_normal_exploration_does_not_trigger(self):
        det = RepeatDetector(rows=4, cols=4, model_path=DEFAULT_MODEL_PATH)
        rounds = [
            ("S01", "car_1", "S16", "bus_1"),
            ("S04", "frog_1", "S13", "lion_1"),
            ("S07", "kiwi_1", "S10", "orange_1"),
            ("S03", "elephant_1", "S12", "airplane_1"),
        ]
        alerts = self._run_rounds(det, rounds)
        self.assertEqual(alerts, [])

    def test_endgame_and_cooldown_guardrails(self):
        # 2x4 board: if all 8 slots have been revealed (unseen == 0), must NOT trigger
        det = RepeatDetector(rows=2, cols=4, model_path=DEFAULT_MODEL_PATH)
        # First 4 rounds reveal all 8 slots cleanly
        explore = [
            ("S01", "car_1", "S02", "bus_1"),
            ("S03", "frog_1", "S04", "lion_1"),
            ("S05", "kiwi_1", "S06", "orange_1"),
            ("S07", "elephant_1", "S08", "airplane_1"),
            # Now unseen == 0; repeating S01 shouldn't trigger endgame guardrail
            ("S01", "car_1", "S02", "bus_1"),
            ("S01", "car_1", "S03", "frog_1"),
        ]
        alerts = self._run_rounds(det, explore)
        self.assertEqual(alerts, [])

        # Cooldown guardrail: 6 repeated rounds on 4x4 should trigger at most once within 3 rounds
        det2 = RepeatDetector(rows=4, cols=4, model_path=DEFAULT_MODEL_PATH, cooldown_rounds=3)
        rep = [
            ("S01", "car_1", "S02", "bus_1"),
            ("S01", "car_1", "S05", "frog_1"),
            ("S01", "car_1", "S06", "lion_1"),
            ("S01", "car_1", "S02", "bus_1"),
            ("S01", "car_1", "S05", "frog_1"),
            ("S01", "car_1", "S06", "lion_1"),
        ]
        alerts2 = self._run_rounds(det2, rep)
        self.assertEqual(len(alerts2), 1)
        self.assertEqual(alerts2[0].round_id, 4)

    def test_offline_cli_on_sim_sessions_and_dataset_compat(self):
        repeat_dir = next((REPO_ROOT / "data" / "sim" / "repeat").iterdir())
        while not repeat_dir.is_dir():
            repeat_dir = next((REPO_ROOT / "data" / "sim" / "repeat").iterdir())
        infos, alerts = analyze_timeline(repeat_dir / "timeline.csv")
        self.assertGreater(len(infos), 0)
        self.assertGreaterEqual(len(alerts), 1)

        # Ensure prompt_repeat row in timeline.csv is ignored cleanly by build_dataset.py
        with tempfile.TemporaryDirectory() as tmp:
            sess = Path(tmp) / "sess"
            sess.mkdir()
            with open(sess / "timeline.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["frame", "time_s", "event", "slot_id", "card_id", "hand_track_id",
                            "handedness", "point_started_s", "point_last_seen_s", "duration_s", "evidence"])
                w.writerow([1, "1.000", "flip_up", "S01", "car_1", "", "", "", "", "", "both_tags"])
                w.writerow([2, "2.000", "flip_up", "S02", "car_2", "", "", "", "", "", "both_tags"])
                w.writerow([3, "2.500", "prompt_repeat", "", "", "", "", "", "", "", "score=0.9"])
            (sess / "meta.json").write_text('{"rows": 2, "cols": 4}', encoding="utf-8")

            class _Args:
                window = 4
                min_opportunities = 3
                min_skips = 2
                min_repeats = 1

            flips, rounds, _ = load_session(sess, _Args())
            self.assertEqual(len(flips), 2)
            self.assertEqual(len(rounds), 1)
            self.assertEqual(rounds[0]["matched"], 1)

    def test_game_panel_renders_prompt_and_new_card_labels(self):
        game = MemoryGame(16)
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        game.update([("flip_up", "S01", "car_1", "both_tags"),
                     ("flip_up", "S02", "elephant_1", "both_tags")], 1500, frame, [])
        game.set_prompt(PROMPT_TEXT, "單張牌4回合重複翻3次")
        panel_img = GamePanel(game).render(frame)
        self.assertEqual(panel_img.shape[0], 682)
        self.assertEqual(panel_img.ndim, 3)

        # Prompt clears after hold_turns
        game.update([("flip_down", "S01", "car_1", "back_both_tags"),
                     ("flip_down", "S02", "elephant_1", "back_both_tags")], 2000, frame, [])
        game.update([("flip_up", "S03", "kiwi_1", "both_tags"),
                     ("flip_up", "S04", "lion_1", "both_tags")], 3000, frame, [])
        self.assertEqual(game.active_prompt, PROMPT_TEXT)
        game.update([("flip_down", "S03", "kiwi_1", "back_both_tags"),
                     ("flip_down", "S04", "lion_1", "back_both_tags")], 3500, frame, [])
        game.update([("flip_up", "S05", "orange_1", "both_tags"),
                     ("flip_up", "S06", "frog_1", "both_tags")], 4000, frame, [])
        self.assertEqual(game.active_prompt, "")


if __name__ == "__main__":
    unittest.main()
