"""benchmark/make_splits.py 與 benchmark/evaluate.py 的單元測試，全部用自造資料。"""
import json
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "benchmark"))

import evaluate  # noqa: E402
import make_splits  # noqa: E402


def make_session(root, scenario, name, player="P", deck="random16", source="sim_game (mouse)"):
    folder = Path(root) / scenario / name
    folder.mkdir(parents=True)
    (folder / "timeline.csv").write_text("frame,time_s,event\n", encoding="utf-8")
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

    def splits(self, **kw):
        sessions = make_splits.collect_sessions([self.root])
        return {s["session_id"]: s for s in make_splits.split_by_session(sessions, 0.3, 0, **kw)}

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

    def test_population_from_source(self):
        s = self.splits()
        self.assertEqual(s["Bot_fast_0"]["population"], "scripted")
        self.assertEqual(s["A_fast_0"]["population"], "human")
        self.assertEqual(s["A_fast_0"]["board"], "4x4")

    def test_split_by_player(self):
        sessions = make_splits.split_by_player(make_splits.collect_sessions([self.root]), ["B"])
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
        result = evaluate.evaluate(self.preds, self.windows, self.splits)
        self.assertEqual(result["n_selected"], 8)  # train 與其他牌組被排除
        human = self.metric(result, "window", "human")
        self.assertEqual((human["n_pos"], human["n_neg"]), (2, 2))  # jumpy 不算進主要成績
        self.assertEqual((human["tp"], human["fp"], human["abstain_neg"]), (2, 1, 1))
        self.assertEqual(self.metric(result, "window", "scripted")["n_pos"], 2)
        self.assertEqual([e["error"] for e in result["errors"]], ["FP"])

    def test_session_level(self):
        result = evaluate.evaluate(self.preds, self.windows, self.splits)
        s = self.metric(result, "session", "human")
        # n1 只有一個被判斷的視窗且被標 → 比例 1.0 ≥ 0.5 → 這局誤報
        self.assertEqual((s["tp"], s["fp"]), (1, 1))
        strict = self.metric(evaluate.evaluate(self.preds, self.windows, self.splits,
                                               session_threshold=1.01), "session", "human")
        self.assertEqual((strict["tp"], strict["fp"]), (0, 0))

    def test_cross_trigger(self):
        result = evaluate.evaluate(self.preds, self.windows, self.splits)
        jumpy = next(c for c in result["cross"]
                     if c["group"] == "human" and c["true_label"] == "jumpy")
        self.assertEqual((jumpy["n"], jumpy["n_flagged"], jumpy["flag_rate"]), (2, 2, 1.0))

    def test_missing_prediction_counts_as_abstain(self):
        preds = {k: v for k, v in self.preds.items() if k[2:] != ("f1", 2)}
        human = self.metric(evaluate.evaluate(preds, self.windows, self.splits), "window", "human")
        self.assertEqual((human["n_missing"], human["abstain_pos"]), (1, 1))

    def test_all_split_and_deck(self):
        result = evaluate.evaluate(self.preds, self.windows, self.splits, split="all", deck="all")
        self.assertEqual(result["n_selected"], 12)

    def test_unknown_window_rejected(self):
        preds = dict(self.preds)
        preds[("fast", "rule", "f1", 99)] = {"flag": 1, "score": None}
        with self.assertRaises(ValueError):
            evaluate.evaluate(preds, self.windows, self.splits)

    def test_bad_prediction_rows(self):
        bad = [("slow", "rule", "f1", 1, "", 1),          # detector 不存在
               ("fast", "rule", "f1", 1, "", "yes")]      # flag 格式錯
        for row in bad:
            with self.assertRaises(ValueError):
                evaluate.parse_predictions(pred_rows([row]))
        with self.assertRaises(ValueError):
            evaluate.parse_predictions(pred_rows([("fast", "rule", "f1", 1, "", 1)] * 2))


if __name__ == "__main__":
    unittest.main()
