"""benchmark/train_svm.py 的單元測試。需要 scikit-learn 的測試在沒安裝時略過。"""
import importlib.util
import random
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "benchmark"))

import train_svm  # noqa: E402

HAS_SKLEARN = importlib.util.find_spec("sklearn") is not None


def row(i, split, fold, y, a, b, w=1.0):
    return {"session_id": f"s{i}", "player": "P", "window_id": "1", "scenario": "jumpy" if y else "normal",
            "split": split, "fold": fold, "y": str(y), "sample_weight": str(w), "a": str(a), "b": str(b)}


class PureTests(unittest.TestCase):
    def test_feature_names_default_skips_ids(self):
        self.assertEqual(train_svm.feature_names([row(0, "train", "0", 1, 1, 2)]), ["a", "b"])
        with self.assertRaises(ValueError):
            train_svm.feature_names([row(0, "train", "0", 1, 1, 2)], ["c"])

    def test_matrix_rejects_blanks(self):
        r = row(0, "train", "0", 1, 1, 2)
        r["a"] = ""
        with self.assertRaises(ValueError):
            train_svm.matrix([r], ["a", "b"])

    def test_weighted_f1_and_threshold(self):
        scores, y = [-2.0, -0.5, 0.3, 1.5], [0, 1, 0, 1]
        w = [1.0, 1.0, 1.0, 1.0]
        self.assertAlmostEqual(train_svm.weighted_f1(scores, y, w, 0.0), 2 / (2 + 1 + 1))
        t, f1 = train_svm.best_threshold(scores, y, w)
        # 門檻 -0.5：抓到兩個正例、誤報一個 → F1 = 4/5，是最好的
        self.assertEqual(t, -0.5)
        self.assertAlmostEqual(f1, 0.8)
        # 權重會改變選擇：負例 0.3 權重很大時，門檻改成 1.5
        t, _ = train_svm.best_threshold(scores, y, [1.0, 1.0, 10.0, 1.0])
        self.assertEqual(t, 1.5)


@unittest.skipUnless(HAS_SKLEARN, "需要 scikit-learn")
class TrainTests(unittest.TestCase):
    def setUp(self):
        rng = random.Random(0)
        self.rows = []
        for i in range(60):
            y = i % 2
            split = "test" if i >= 50 else "train"
            fold = "" if split == "test" else str(i % 5)
            self.rows.append(row(i, split, fold, y, rng.gauss(2 * y, 0.5), rng.gauss(0, 1)))

    def test_learns_separable_feature(self):
        small = [{"kernel": "linear", "C": 1}, {"kernel": "rbf", "C": 1, "gamma": "scale"}]
        model, threshold, report = train_svm.train(self.rows, ["a", "b"], grid=small)
        self.assertGreater(report["cv_ap"], 0.9)
        self.assertEqual(report["n_train"], 50)
        preds = train_svm.predict_rows(model, threshold, self.rows, ["a", "b"], "jumpy", "svm")
        test = [(p, r) for p, r in zip(preds, self.rows) if r["split"] == "test"]
        accuracy = sum(p["flag"] == int(r["y"]) for p, r in test) / len(test)
        self.assertGreaterEqual(accuracy, 0.8)
        self.assertEqual(set(preds[0]), {"detector", "method", "session_id", "window_id", "score", "flag"})

    def test_linear_weights_point_to_useful_feature(self):
        model, _, _ = train_svm.train(self.rows, ["a", "b"], grid=[{"kernel": "linear", "C": 1}])
        weights = train_svm.linear_weights(model, ["a", "b"])
        self.assertEqual(weights[0][0], "a")
        self.assertGreater(weights[0][1], 0)


if __name__ == "__main__":
    unittest.main()
