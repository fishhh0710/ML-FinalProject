"""benchmark/train_detectors.py 與 evaluate.py --separate-scripted 的測試，全部用自造資料。"""
import csv
import importlib.util
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "benchmark"))
sys.path.insert(0, str(ROOT / "sim_game"))

import evaluate  # noqa: E402
import game  # noqa: E402
import storage  # noqa: E402

HAS_SKLEARN = importlib.util.find_spec("sklearn") is not None
if HAS_SKLEARN:
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    import train_detectors
    from training import train_fast_model, train_repeat_model

SPLIT_COLUMNS = ["session_id", "player", "population", "source", "scenario", "deck", "board",
                 "est_windows", "split", "fold"]


def split_row(scenario, player="P", source="sim_game (mouse)"):
    return {"split": "test", "deck": "physical", "scenario": scenario, "player": player,
            "population": "human", "source": source}


class SeparateScriptedTests(unittest.TestCase):
    def test_scripted_sessions_get_own_group_and_all(self):
        splits = {"h": split_row("fast"), "hn": split_row("normal"),
                  "bot": split_row("fast", "Yu", "sim_game (scripted bot)")}
        windows = {(s, 1): splits[s]["scenario"] for s in splits}
        preds = evaluate.parse_predictions([
            {"detector": "fast", "method": "m", "session_id": s, "window_id": "1",
             "score": "", "flag": "1"} for s in splits])

        def groups(**kw):
            result = evaluate.evaluate(preds, windows, splits, **kw)
            return {m["group"]: m for m in result["metrics"] if m["level"] == "window"}

        merged = groups()
        self.assertNotIn("scripted", merged)
        self.assertEqual(merged["human"]["n_pos"], 2)
        separate = groups(separate_scripted=True)
        self.assertEqual(separate["human"]["n_pos"], 1)
        self.assertEqual(separate["scripted"]["n_pos"], 1)
        self.assertIn("scripted/Yu", separate)
        self.assertEqual((separate["all"]["n_pos"], separate["all"]["n_neg"]), (2, 1))


@unittest.skipUnless(HAS_SKLEARN, "需要 scikit-learn")
class HelperTests(unittest.TestCase):
    def test_session_weights_equalize_sessions(self):
        w = train_detectors.session_weights(["a", "a", "a", "b"])
        self.assertAlmostEqual(w[:3].sum(), w[3])
        self.assertAlmostEqual(w.mean(), 1.0)

    def test_best_threshold(self):
        threshold, f1 = train_detectors.best_threshold(
            np.array([0, 1, 0, 1]), np.array([-2.0, -0.5, 0.3, 1.5]), np.ones(4))
        self.assertEqual(threshold, -0.5)  # 抓到兩個正例、誤報一個
        self.assertAlmostEqual(f1, 0.8)

    def test_prediction_abstains_without_score(self):
        p = train_detectors.prediction("fast", "m", ("s", 3), None, None)
        self.assertEqual((p["score"], p["flag"], p["window_id"]), (None, None, 3))
        self.assertEqual(train_detectors.prediction("fast", "m", ("s", 3), 0.5, 0.5)["flag"], 1)

    def test_repeat_rule(self):
        feats = {"max_slot_repeat": 1, "distinct_slots": 8, "repeats_prev_sum": 0, "flip_spread": 0.6}
        self.assertEqual(train_detectors.repeat_rule(feats), 0)
        self.assertEqual(train_detectors.repeat_rule({**feats, "max_slot_repeat": 3}), 1)
        self.assertEqual(train_detectors.repeat_rule({**feats, "distinct_slots": 4}), 1)


def simulate(root, scenario, player, seed):
    """隨機玩一局 2×4：fast 每回合停頓 0.3 秒、其他 2 秒；repeat 每回合第一張都翻 S01。"""
    rng = random.Random(seed)
    board = game.Board.deal("physical", seed)
    g = game.MemoryGame(board)
    t, pause = 0.0, 0.3 if scenario == "fast" else 2.0
    slots = [f"S{i:02d}" for i in range(1, 9)]
    while len(g.matched) < 8 and len(g.turns) < 12:
        open_ = [s for s in slots if s not in g.matched]
        first = "S01" if scenario == "repeat" and "S01" in open_ else rng.choice(open_)
        second = rng.choice([s for s in open_ if s != first])
        t += 1.0
        g.click(first, t)
        t += pause
        g.click(second, t)
        if second not in g.matched:
            for slot in (first, second):
                t += 0.5
                g.click(slot, t)
    folder = storage.save_session(g, player=player, scenario=scenario, deck="physical", seed=seed,
                                  duration_s=t, root=root)
    return folder.rename(folder.with_name(f"{player}_{scenario}_{seed}"))


def tiny_specs(*_):
    return [("logreg", lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)))]


@unittest.skipUnless(HAS_SKLEARN, "需要 scikit-learn")
class EndToEndTests(unittest.TestCase):
    """自造三種情境的局，訓練後兩種偵測器的預測要對得上 behavior_windows 的每個視窗。"""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        data, out = root / "sim", root / "out"
        splits = []
        for scenario in ("normal", "fast", "repeat"):
            for i in range(6):  # 每情境 5 局訓練（各一折）+ 1 局測試
                folder = simulate(data, scenario, "P", seed=100 * len(splits) + i)
                splits.append({"session_id": folder.name, "player": "P", "population": "human",
                               "source": "sim_game (mouse)", "scenario": scenario,
                               "deck": "physical", "board": "2x4", "est_windows": "",
                               "split": "train" if i < 5 else "test",
                               "fold": str(i) if i < 5 else ""})
        cls.splits_path = root / "splits.csv"
        with open(cls.splits_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=SPLIT_COLUMNS)
            writer.writeheader()
            writer.writerows(splits)
        subprocess.run([sys.executable, str(ROOT / "training/build_dataset.py"), str(data),
                        "-o", str(out)], check=True, capture_output=True)
        cls.windows = {(r["session_id"], int(r["window_id"])): r["window_label"]
                       for r in train_detectors.read_csv(out / "behavior_windows.csv")}
        cls.split_rows = train_detectors.load_splits(cls.splits_path)
        folders = train_detectors.session_folders(data, cls.split_rows)
        cls.fast, cls.fast_bundle = cls._patched(
            train_fast_model, "specs",
            lambda: train_detectors.train_fast(cls.split_rows, folders, out / "behavior_windows.csv", 0))
        cls.repeat, cls.repeat_bundle = cls._patched(
            train_repeat_model, "candidate_specs",
            lambda: train_detectors.train_repeat(cls.split_rows, data))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    @staticmethod
    def _patched(module, name, run):
        original = getattr(module, name)
        setattr(module, name, tiny_specs)
        try:
            return run()
        finally:
            setattr(module, name, original)

    def check_alignment(self, preds, detector):
        keys = {(p["session_id"], p["window_id"]) for p in preds}
        self.assertEqual(keys, set(self.windows))
        self.assertEqual({p["detector"] for p in preds}, {detector})
        self.assertEqual(len({p["method"] for p in preds}), 2)  # 模型 + 規則
        parsed = evaluate.parse_predictions([{**p, "score": "" if p["score"] is None else str(p["score"]),
                                              "flag": "" if p["flag"] is None else str(p["flag"])}
                                             for p in preds])
        result = evaluate.evaluate(parsed, self.windows, self.split_rows, split="test")
        self.assertTrue(any(m["n_pos"] for m in result["metrics"]))

    def test_fast_predictions_cover_every_window(self):
        self.check_alignment(self.fast, "fast")
        self.assertEqual(self.fast_bundle["window_size"], 4)

    def test_fast_rule_separates_pause(self):
        rule = {(p["session_id"], p["window_id"]): p for p in self.fast if p["method"] == "rule_pause"}
        fast = [p["flag"] for k, p in rule.items() if self.windows[k] == "fast"]
        normal = [p["flag"] for k, p in rule.items() if self.windows[k] == "normal"]
        self.assertEqual((set(fast), set(normal)), ({1}, {0}))

    def test_repeat_predictions_cover_every_window(self):
        self.check_alignment(self.repeat, "repeat")
        self.assertEqual(self.repeat_bundle["features"][0], "distinct_slots")


if __name__ == "__main__":
    unittest.main()
