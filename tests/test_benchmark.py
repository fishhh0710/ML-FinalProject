"""benchmark/ 的切分、資料集與評估程式的單元測試，全部用自造資料。"""
import json
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "benchmark"))

import evaluate  # noqa: E402
import make_datasets  # noqa: E402
import make_splits  # noqa: E402


def make_session(root, scenario, name, player="P", deck="random16", source="sim_game (mouse)",
                 rounds=0):
    """rounds 個回合 → 2×rounds 筆 flip_up（只給切分估視窗數用）。"""
    folder = Path(root) / scenario / name
    folder.mkdir(parents=True)
    (folder / "timeline.csv").write_text(
        "frame,time_s,event\n" + "0,0,flip_up\n" * (2 * rounds), encoding="utf-8")
    (folder / "meta.json").write_text(json.dumps({
        "player": player, "scenario": scenario, "deck": deck, "rows": 4, "cols": 4,
        "source": source}), encoding="utf-8")
    return folder


class SplitTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = self.tmp.name
        for scenario in ("normal", "fast"):
            for i in range(10):
                make_session(root, scenario, f"A_{scenario}_{i}", player="A")
            make_session(root, scenario, f"B_{scenario}_0", player="B")
        make_session(root, "fast", "Bot_fast_0", player="Bot", source="sim_game (scripted bot)")
        make_session(root, "fast", "Bot_fast_1", player="Bot", source="sim_game (scripted bot)")
        self.root = Path(root)

    def tearDown(self):
        self.tmp.cleanup()

    def splits(self, separate_scripted=False, test_frac=0.3):
        sessions = make_splits.collect_sessions([self.root], separate_scripted)
        return {s["session_id"]: s
                for s in make_splits.split_by_session(sessions, test_frac, 0, folds=5)}

    def test_session_split_is_stratified_and_deterministic(self):
        first, again = self.splits(), self.splits()
        self.assertEqual({k: v["split"] for k, v in first.items()},
                         {k: v["split"] for k, v in again.items()})
        counts = Counter((s["player"], s["scenario"], s["split"]) for s in first.values())
        self.assertEqual(counts[("A", "normal", "test")], 3)
        self.assertEqual(counts[("A", "fast", "test")], 3)
        # 組內只有 1 局 → 留在訓練；2 局 → 各 1
        self.assertEqual(counts[("B", "fast", "test")], 0)
        self.assertEqual(counts[("Bot", "fast", "test")], 1)

    def test_population_all_human_by_default(self):
        s = self.splits()
        self.assertEqual(s["Bot_fast_0"]["population"], "human")
        self.assertEqual(s["Bot_fast_0"]["source"], "sim_game (scripted bot)")
        s = self.splits(separate_scripted=True)
        self.assertEqual(s["Bot_fast_0"]["population"], "scripted")
        self.assertEqual(s["A_fast_0"]["population"], "human")
        self.assertEqual(s["A_fast_0"]["board"], "4x4")

    def test_folds_cover_train_only_and_spread_each_group(self):
        s = self.splits(test_frac=0.2)
        for row in s.values():
            if row["split"] == "test":
                self.assertEqual(row["fold"], "")
            else:
                self.assertIn(row["fold"], range(5))
        # A 每個情境 10 局：2 測試，8 訓練分到 5 折 → 每折 1 或 2 局
        for scenario in ("normal", "fast"):
            folds = Counter(r["fold"] for r in s.values()
                            if r["player"] == "A" and r["scenario"] == scenario
                            and r["split"] == "train")
            self.assertEqual(sorted(folds.values()), [1, 1, 2, 2, 2])

    def test_test_sessions_balance_window_count(self):
        # 一局很長（100 回合）、九局很短：測試不該挑到長局，否則測試視窗遠超過 20%
        make_session(self.root, "repeat", "C_long", player="C", rounds=100)
        for i in range(9):
            make_session(self.root, "repeat", f"C_short_{i}", player="C", rounds=10)
        s = self.splits(test_frac=0.2)
        self.assertEqual(s["C_long"]["est_windows"], 97)
        test = [r for r in s.values() if r["player"] == "C" and r["split"] == "test"]
        self.assertEqual(len(test), 2)
        self.assertNotIn("C_long", {r["session_id"] for r in test})

    def test_split_by_player(self):
        sessions = make_splits.split_by_player(make_splits.collect_sessions([self.root]), ["B"])
        self.assertTrue(all(s["fold"] != "" for s in sessions if s["split"] == "train"))
        test = {s["session_id"] for s in sessions if s["split"] == "test"}
        self.assertEqual(test, {"B_normal_0", "B_fast_0"})
        with self.assertRaises(ValueError):
            make_splits.split_by_player(sessions, ["nobody"])

    def test_duplicate_session_id_rejected(self):
        make_session(self.root, "normal", "dup")
        make_session(self.root, "fast", "dup")
        with self.assertRaises(ValueError):
            make_splits.collect_sessions([self.root])


def split_row(scenario, population="human", split="test", deck="random16", player="P"):
    return {"split": split, "deck": deck, "scenario": scenario, "player": player,
            "population": population}


def pred_rows(rows):
    """模擬 csv.DictReader 讀出的列：全部是字串。"""
    return [dict(zip(evaluate.PRED_COLUMNS, map(str, r))) for r in rows]


class MetricTests(unittest.TestCase):
    def test_confusion_with_abstain(self):
        m = evaluate.binary_metrics([(True, 1, 0.9), (True, 0, 0.2), (True, None, None),
                                     (False, 1, 0.8), (False, 0, 0.1), (False, 0, 0.3)])
        self.assertEqual((m["tp"], m["fp"], m["fn"], m["tn"]), (1, 1, 1, 2))
        self.assertEqual((m["n_pos"], m["n_neg"], m["abstain_pos"]), (3, 3, 1))
        self.assertAlmostEqual(m["precision"], 0.5)
        self.assertAlmostEqual(m["recall"], 0.5)
        self.assertAlmostEqual(m["recall_all"], 1 / 3)
        self.assertAlmostEqual(m["fpr"], 1 / 3)
        self.assertAlmostEqual(m["f1"], 0.5)
        self.assertAlmostEqual(m["coverage"], 5 / 6)

    def test_no_positive_predictions(self):
        m = evaluate.binary_metrics([(True, 0, None), (False, 0, None)])
        self.assertIsNone(m["precision"])
        self.assertEqual(m["f1"], 0.0)
        self.assertIsNone(m["ap"])

    def test_average_precision(self):
        # 分數排序：正 0.9、負 0.8、正 0.7 → AP = 0.5×1 + 0.5×(2/3)
        items = [(True, 1, 0.9), (False, 1, 0.8), (True, 1, 0.7), (False, 0, 0.1)]
        self.assertAlmostEqual(evaluate.average_precision(items), 0.5 + 1 / 3)
        # 同分一起算：兩個同分的一正一負 → precision 0.5
        self.assertAlmostEqual(evaluate.average_precision([(True, 1, 0.5), (False, 1, 0.5)]), 0.5)


class EvaluateTests(unittest.TestCase):
    def setUp(self):
        self.splits = {
            "f1": split_row("fast"), "n1": split_row("normal"), "j1": split_row("jumpy"),
            "train": split_row("fast", split="train"),
            "other": split_row("fast", deck="random8"),
            "bot": split_row("fast", population="scripted", player="Bot"),
        }
        self.only = {"deck": "random16"}
        self.windows = {}
        for session in self.splits:
            for w in (1, 2):
                self.windows[(session, w)] = self.splits[session]["scenario"]
        rows = [("fast", "rule", s, w, "", 1 if self.splits[s]["scenario"] != "normal" else 0)
                for s, w in self.windows]
        rows[2] = ("fast", "rule", "n1", 1, "", 1)    # 一個誤報
        rows[3] = ("fast", "rule", "n1", 2, "", "")   # 一個資料不足
        self.preds = evaluate.parse_predictions(pred_rows(rows))

    def metric(self, result, level, group):
        return next(m for m in result["metrics"] if m["level"] == level and m["group"] == group)

    def test_filters_and_groups(self):
        result = evaluate.evaluate(self.preds, self.windows, self.splits, **self.only)
        self.assertEqual(result["n_selected"], 8)  # train 與其他牌組被排除
        human = self.metric(result, "window", "human")
        self.assertEqual((human["n_pos"], human["n_neg"]), (2, 2))  # jumpy 不算進主要成績
        self.assertEqual((human["tp"], human["fp"], human["abstain_neg"]), (2, 1, 1))
        self.assertEqual(self.metric(result, "window", "scripted")["n_pos"], 2)
        self.assertEqual([e["error"] for e in result["errors"]], ["FP"])

    def test_session_level(self):
        result = evaluate.evaluate(self.preds, self.windows, self.splits, **self.only)
        s = self.metric(result, "session", "human")
        # n1 只有一個被判斷的視窗且被標 → 比例 1.0 ≥ 0.5 → 這局誤報
        self.assertEqual((s["tp"], s["fp"]), (1, 1))
        strict = self.metric(evaluate.evaluate(self.preds, self.windows, self.splits,
                                               session_threshold=1.01, **self.only), "session", "human")
        self.assertEqual((strict["tp"], strict["fp"]), (0, 0))

    def test_cross_trigger(self):
        result = evaluate.evaluate(self.preds, self.windows, self.splits, **self.only)
        jumpy = next(c for c in result["cross"]
                     if c["group"] == "human" and c["true_label"] == "jumpy")
        self.assertEqual((jumpy["n"], jumpy["n_flagged"], jumpy["flag_rate"]), (2, 2, 1.0))

    def test_missing_prediction_counts_as_abstain(self):
        preds = {k: v for k, v in self.preds.items() if k[2:] != ("f1", 2)}
        human = self.metric(evaluate.evaluate(preds, self.windows, self.splits, **self.only), "window", "human")
        self.assertEqual((human["n_missing"], human["abstain_pos"]), (1, 1))

    def test_all_split_and_deck(self):
        result = evaluate.evaluate(self.preds, self.windows, self.splits, split="all", deck="all")
        self.assertEqual(result["n_selected"], 12)
        # 預設 deck=all：只排除訓練集
        self.assertEqual(evaluate.evaluate(self.preds, self.windows, self.splits)["n_selected"], 10)

    def test_unknown_window_rejected(self):
        preds = dict(self.preds)
        preds[("fast", "rule", "f1", 99)] = {"flag": 1, "score": None}
        with self.assertRaises(ValueError):
            evaluate.evaluate(preds, self.windows, self.splits, **self.only)

    def test_bad_prediction_rows(self):
        bad = [("slow", "rule", "f1", 1, "", 1),          # detector 不存在
               ("fast", "rule", "f1", 1, "", "yes")]      # flag 格式錯
        for row in bad:
            with self.assertRaises(ValueError):
                evaluate.parse_predictions(pred_rows([row]))
        with self.assertRaises(ValueError):
            evaluate.parse_predictions(pred_rows([("fast", "rule", "f1", 1, "", 1)] * 2))


def round_row(session, rid, pause, repeats=0, valid=1):
    return {"session_id": session, "round_id": str(rid), "round_valid": str(valid),
            "board_rows": "4", "board_cols": "4", "pairs_before": "0", "unseen_before": "16",
            "pause_s": "" if pause is None else str(pause), "confirmed_gap_s": "0.5",
            "second_look_s": "", "repeats_prev_round": str(repeats),
            "first_slot_prev_flips": "1", "second_slot_prev_flips": "0",
            "point_count": "1", "point_dwell_s": "0.5", "pointed_second_before_flip": "0"}


def window_row(session, wid, start, end, n=4):
    return {"session_id": session, "window_id": str(wid), "start_round_id": str(start),
            "end_round_id": str(end), "n_rounds": str(n), "known_opportunities": "2",
            "used_known": "1", "skipped_known": "1", "repeated_known_misses": "0",
            "new_card_flips": "6", "matches": "1", "distinct_slots": "7",
            "max_slot_repeat": "2", "flip_spread": "0.5", "unseen_available": "8"}


class DatasetTests(unittest.TestCase):
    def setUp(self):
        info = {"player": "P", "deck": "random16", "board": "4x4"}
        self.splits = {
            "F": {**info, "scenario": "fast", "split": "train", "fold": "0"},
            "N": {**info, "scenario": "normal", "split": "test", "fold": ""},
            "J": {**info, "scenario": "jumpy", "split": "train", "fold": "1"},
        }
        # F 的第 3 回合無效：視窗 1 = 回合 1,2,4,5
        self.rounds = ([round_row("F", 1, 0.2), round_row("F", 2, 0.4, repeats=1),
                        round_row("F", 3, 9.0, valid=0), round_row("F", 4, None),
                        round_row("F", 5, 0.3, repeats=2)] +
                       [round_row(s, i, 1.0) for s in ("N", "J") for i in range(1, 5)])
        self.windows = [window_row("F", 1, 1, 5), window_row("N", 1, 1, 4),
                        window_row("J", 1, 1, 4), window_row("X", 1, 1, 4)]

    def test_features_skip_invalid_rounds(self):
        rows, skipped = make_datasets.build_rows(self.rounds, self.windows, self.splits)
        self.assertEqual(skipped, {"X"})
        f = next(r for r in rows if r["session_id"] == "F")
        self.assertEqual(f["pause_n"], 3)  # 無效回合與缺停頓的回合不算
        self.assertAlmostEqual(f["pause_median"], 0.3)
        self.assertEqual((f["repeats_prev_sum"], f["rounds_with_repeat"]), (3, 2))
        self.assertAlmostEqual(f["skip_rate"], 0.5)
        self.assertEqual((f["n_cards"], f["split"], f["fold"]), (16, "train", "0"))

    def test_detector_rows_keep_only_target_and_normal(self):
        rows, _ = make_datasets.build_rows(self.rounds, self.windows, self.splits)
        fast = make_datasets.detector_rows(rows, "fast")
        self.assertEqual({(r["session_id"], r["y"]) for r in fast}, {("F", 1), ("N", 0)})
        jumpy = make_datasets.detector_rows(rows, "jumpy")
        self.assertEqual({(r["session_id"], r["y"]) for r in jumpy}, {("J", 1), ("N", 0)})
        repeat = make_datasets.detector_rows(rows, "repeat")
        self.assertEqual([(r["session_id"], r["y"]) for r in repeat], [("N", 0)])

    def test_sample_weight_equalizes_sessions(self):
        rows = [{"session_id": sid, "scenario": sc, "split": split, "window_id": i}
                for sid, sc, split, n in (("L", "fast", "train", 6), ("S", "normal", "train", 2),
                                          ("T", "fast", "test", 3))
                for i in range(n)]
        data = make_datasets.detector_rows(rows, "fast")
        total = Counter()
        for r in data:
            total[(r["split"], r["session_id"])] += r["sample_weight"]
        # 訓練 8 個視窗、2 局：每局總權重 4，長局每個視窗 4/6，短局 4/2
        self.assertAlmostEqual(total[("train", "L")], 4)
        self.assertAlmostEqual(total[("train", "S")], 4)
        train = [r["sample_weight"] for r in data if r["split"] == "train"]
        self.assertAlmostEqual(sum(train) / len(train), 1)
        self.assertTrue(all(r["sample_weight"] == 1 for r in data if r["split"] == "test"))

    def test_round_count_mismatch_rejected(self):
        windows = [window_row("F", 1, 1, 5, n=5)]
        with self.assertRaises(ValueError):
            make_datasets.build_rows(self.rounds, windows, self.splits)


if __name__ == "__main__":
    unittest.main()
