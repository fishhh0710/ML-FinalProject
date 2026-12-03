"""benchmark/rules.py（情境② 亂序翻牌規則）的單元測試，全部用自造回合。"""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "benchmark"))

import rules  # noqa: E402

LOOSE = {"min_opportunities": 1, "min_skip_rate": 0.5, "min_skipped": 0, "min_misses": 1,
         "recency": 0, "min_distinct": 0}


def rnd(rid, first, second, partner="", used="", miss=0, valid=1):
    """round_summary 的一列（字串，和讀 CSV 一樣）。"""
    return {"round_id": str(rid), "round_valid": str(valid), "first_slot_id": first,
            "second_slot_id": second, "known_partner_slot_before_second": partner,
            "used_known_partner": str(used), "repeated_known_miss": str(miss)}


class DeriveTests(unittest.TestCase):
    def test_partner_age_counts_rounds_since_last_reveal(self):
        rounds = [rnd(1, "S01", "S02"), rnd(2, "S03", "S04"), rnd(3, "S05", "S06"),
                  rnd(4, "S07", "S08", partner="S01", used=0)]
        d = rules.derive_rounds(rounds)
        self.assertEqual(d[3]["partner_age"], 3)
        # S01 在第 3 回合又被翻開過 → 距今 1 回合
        rounds[2] = rnd(3, "S01", "S06")
        self.assertEqual(rules.derive_rounds(rounds)[3]["partner_age"], 1)

    def test_windows_skip_invalid_rounds(self):
        rounds = [rnd(i, "S01", "S02", valid=int(i != 3)) for i in range(1, 7)]
        windows = rules.sliding_windows(rules.derive_rounds(rounds))
        self.assertEqual([w for w, _ in windows], [1, 2])
        self.assertEqual([r["round_id"] for r in windows[0][1]], [1, 2, 4, 5])


class JudgeTests(unittest.TestCase):
    def window(self, rounds):
        return rules.sliding_windows(rules.derive_rounds(rounds))[-1][1]

    def jumpy_rounds(self):
        # 第 1–2 回合翻開 S01–S04；第 3–4 回合配對牌都翻過卻略過，還重翻已知不合的牌
        return [rnd(1, "S01", "S02"), rnd(2, "S03", "S04"),
                rnd(3, "S05", "S02", partner="S03", used=0, miss=1),
                rnd(4, "S06", "S04", partner="S01", used=0, miss=1)]

    def test_flags_skipped_partners(self):
        j = rules.judge_window(self.window(self.jumpy_rounds()), LOOSE)
        self.assertEqual((j["opportunities"], j["skipped"], j["misses"], j["flag"]), (2, 2, 2, 1))
        self.assertAlmostEqual(j["score"], 1.0 + 2 / 4)
        self.assertIn("疑似", j["reason"])

    def test_insufficient_without_opportunities(self):
        rounds = [rnd(i, f"S0{i}", f"S1{i}") for i in range(1, 5)]
        j = rules.judge_window(self.window(rounds), LOOSE)
        self.assertIsNone(j["flag"])
        self.assertIsNone(j["score"])
        self.assertIn("資料不足", j["reason"])

    def test_used_partner_is_not_flagged(self):
        rounds = self.jumpy_rounds()
        rounds[2] = rnd(3, "S05", "S03", partner="S03", used=1)
        rounds[3] = rnd(4, "S06", "S01", partner="S01", used=1)
        self.assertEqual(rules.judge_window(self.window(rounds), LOOSE)["flag"], 0)

    def test_recency_drops_old_opportunities(self):
        rounds = [rnd(1, "S01", "S02"), rnd(2, "S03", "S04"), rnd(3, "S05", "S06"),
                  rnd(4, "S07", "S08", partner="S01", used=0, miss=1)]
        win = self.window(rounds)
        self.assertEqual(rules.judge_window(win, LOOSE)["flag"], 1)
        recent = dict(LOOSE, recency=2)  # S01 是 3 回合前翻的 → 不算機會
        self.assertIsNone(rules.judge_window(win, recent)["flag"])

    def test_concentrated_flips_are_left_to_scenario_3(self):
        win = self.window(self.jumpy_rounds())  # 4 回合只翻了 6 個不同格位
        j = rules.judge_window(win, dict(LOOSE, min_distinct=7))
        self.assertEqual(j["flag"], 0)
        self.assertIn("集中", j["reason"])

    def test_a_rule_matches_original_definition(self):
        # A 的規則要至少 3 次機會；只有 2 次 → 資料不足
        self.assertIsNone(rules.judge_window(self.window(self.jumpy_rounds()), rules.A_RULE)["flag"])

    def test_online_judge_uses_latest_window(self):
        self.assertIsNone(rules.judge(self.jumpy_rounds()[:3], LOOSE)["flag"])
        j = rules.judge(self.jumpy_rounds(), LOOSE)
        self.assertEqual((j["window_id"], j["flag"]), (1, 1))


class TuneTests(unittest.TestCase):
    def test_tune_prefers_rule_that_separates_labels(self):
        windows, labels = {}, {}
        for i in range(10):
            jumpy = i % 2 == 0
            rounds = [rnd(1, "S01", "S02"), rnd(2, "S03", "S04"),
                      rnd(3, "S05", "S02" if jumpy else "S03", partner="S03",
                          used=0 if jumpy else 1, miss=int(jumpy)),
                      rnd(4, "S06", "S04" if jumpy else "S01", partner="S01",
                          used=0 if jumpy else 1, miss=int(jumpy))]
            windows[(f"s{i}", 1)] = rules.sliding_windows(rules.derive_rounds(rounds))[0][1]
            labels[(f"s{i}", 1)] = (int(jumpy), str(i % 5), 1.0)
        result = rules.tune(windows, labels, [str(f) for f in range(5)])
        self.assertAlmostEqual(result["base"]["train_f1"], 1.0)
        self.assertEqual(result["base"]["params"]["recency"], 0)
        self.assertEqual(len(result["base"]["cv_f1"]), 5)

    def test_weighted_f1(self):
        self.assertAlmostEqual(rules.weighted_f1([(1, 1, 1.0), (0, 1, 1.0), (1, None, 2.0)]),
                               2 / (2 + 1 + 2))
        self.assertEqual(rules.weighted_f1([(0, 1, 1.0)]), 0.0)


if __name__ == "__main__":
    unittest.main()
