"""Guard Case 1 scope, held-out splits, and reproducibility of the evaluation."""
import csv
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "training"))
import run_case1


class Case1Tests(unittest.TestCase):
    def test_random_splits_are_disjoint_complete_and_repeatable(self):
        labels = np.array([0, 1] * 100)
        first = run_case1.split_indices(labels, 113062213)
        second = run_case1.split_indices(labels, 113062213)
        other = run_case1.split_indices(labels, 113062214)
        sets = [set(indices) for indices in first.values()]
        self.assertEqual(set.union(*sets), set(range(len(labels))))
        self.assertTrue(all(not sets[i] & sets[j] for i in range(3) for j in range(i)))
        self.assertEqual([len(v) for v in first.values()], [120, 40, 40])
        for name in first:
            np.testing.assert_array_equal(first[name], second[name])
            self.assertEqual(set(labels[first[name]]), {0, 1})
        self.assertNotEqual(set(first["test"]), set(other["test"]))

    def test_filter_keeps_original_labels_including_bot(self):
        base = {"session_id": "test", "round_id": "1", "player": "T", "scenario": "normal",
                "round_valid": "1", "pause_label": "normal", "pause_s": "0.1"}
        rows = [base, dict(base, round_id="2", scenario="fast", pause_label="fast", pause_s="2.0"),
                dict(base, scenario="jumpy"), dict(base, round_valid="0"),
                dict(base, pause_label="uncertain"), dict(base, pause_s="nan"),
                dict(base, pause_s="-0.1")]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "rounds.csv"
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(base))
                writer.writeheader()
                writer.writerows(rows)
            kept, excluded = run_case1.read_case1(path, {"test": "sim_game (scripted bot)"})
        self.assertEqual([(r["pause_s"], r["label"]) for r in kept], [(0.1, "normal"), (2.0, "fast")])
        self.assertTrue(all(r["source"] == "sim_game (scripted bot)" for r in kept))
        self.assertEqual(sum(excluded.values()), 4)

    def test_threshold_uses_validation_examples_and_handles_ties(self):
        threshold, _ = run_case1.choose_threshold(np.array([0.1, 0.2, 0.7, 0.9]),
                                                 np.array([1, 1, 0, 0]))
        self.assertAlmostEqual(threshold, 0.21)
        pred = (np.array([0.1, 0.2, 0.7, 0.9]) < threshold).astype(int)
        self.assertEqual(run_case1.score(np.array([1, 1, 0, 0]), pred)["f1"], 1.0)


if __name__ == "__main__":
    unittest.main()
