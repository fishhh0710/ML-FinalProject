"""即時提示（live_prompts.py）與實體版接線（live_session.py）的測試，全部用自造資料。"""
import csv
import importlib.util
import subprocess
import sys
import tempfile
import unittest
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "sim_game"))
sys.path.insert(0, str(ROOT / "benchmark"))

import game  # noqa: E402
import storage  # noqa: E402

HAS_SKLEARN = importlib.util.find_spec("sklearn") is not None
if HAS_SKLEARN:
    import joblib
    import make_datasets
    from live_prompts import JUMPY_MODEL, LivePrompter, Prompt, order_ratio, timeline_row
    from live_session import LiveSession, TimelineTap, speech_csv_path

# 上排 S01–S04、下排 S05–S08；每回合都失配，翻完蓋回
LAYOUT = {"S01": "lemon_1", "S02": "grape_1", "S03": "banana_1", "S04": "watermelon_1",
          "S05": "grape_2", "S06": "lemon_2", "S07": "watermelon_2", "S08": "banana_2"}
MISSES = [("S01", "S02"), ("S03", "S04"), ("S05", "S06"), ("S07", "S01"),
          ("S02", "S03"), ("S04", "S05"), ("S06", "S07"), ("S08", "S01"), ("S02", "S04")]


def play(pairs, pause):
    """照順序翻（每回合第一張到第二張間隔 pause 秒），失配就蓋回。回傳 MemoryGame。"""
    g = game.MemoryGame(game.Board(2, 4, dict(LAYOUT)))
    t = 0.0
    for a, b in pairs:
        t += 1.0
        g.click(a, t)
        t += pause
        g.click(b, t)
        if b not in g.matched:
            for slot in (a, b):
                t += 0.5
                g.click(slot, t)
    return g


def feed(prompter, events):
    prompts = []
    for ev in events:
        prompts += prompter.add(ev["event"], ev["slot_id"], ev["card_id"], ev["time_s"],
                                hand_id=ev.get("hand_track_id", ""), duration_s=ev.get("duration_s"))
    return prompts


@unittest.skipUnless(HAS_SKLEARN, "需要 scikit-learn")
class LivePrompterTests(unittest.TestCase):
    def test_fast_prompt_and_shared_cooldown(self):
        prompter = LivePrompter(2, 4, enabled=("fast", "no_strategy"))
        prompts = feed(prompter, play(MISSES, pause=0.2).events)
        self.assertEqual([(p.scenario, p.round_id) for p in prompts], [("fast", 4)])  # 同一句要隔 8 回合
        self.assertIn("平均停頓 0.20 秒", prompts[0].reason)
        # 情境④ 在冷卻內被擋下，過了冷卻才放行（冷卻四個情境共用）
        prompter.last_prompt_round = prompter.n_valid
        self.assertIsNone(prompter.offer("no_strategy", "說說看", "沒唸", 99.0))
        prompter.n_valid += 4
        self.assertEqual(prompter.offer("no_strategy", "說說看", "沒唸", 99.0).scenario, "no_strategy")

    def test_no_prompt_right_after_a_match(self):
        """第 4 回合翻對（S01/S06 檸檬）：情境① 照樣成立但不顯示、不佔冷卻，第 5 回合才提示。"""
        pairs = MISSES[:3] + [("S01", "S06"), ("S02", "S03"), ("S04", "S05"), ("S07", "S08")]
        prompter = LivePrompter(2, 4, enabled=("fast", "no_strategy"))
        events = play(pairs, pause=0.2).events
        flip4 = [i for i, ev in enumerate(events) if ev["event"] == "flip_up" and ev["slot_id"] == "S06"][1]
        self.assertEqual(feed(prompter, events[:flip4 + 1]), [])
        self.assertTrue(prompter.last_matched)
        self.assertEqual([(p.scenario, p.round_id) for p in prompter.suppressed], [("fast", 4)])
        self.assertEqual(prompter.judgments[-1]["flag"], 1)  # 判斷照算
        self.assertIsNone(prompter.offer("no_strategy", "說說看", "沒唸", 20.0))  # ④ 也不打斷
        prompts = feed(prompter, events[flip4 + 1:])
        self.assertEqual([(p.scenario, p.round_id) for p in prompts], [("fast", 5)])

    def test_slow_play_no_fast_prompt(self):
        prompter = LivePrompter(2, 4, enabled=("fast",))
        self.assertEqual(feed(prompter, play(MISSES, pause=2.0).events), [])
        self.assertEqual({j["flag"] for j in prompter.judgments}, {0})

    def test_priority(self):
        prompter = LivePrompter(2, 4, enabled=())
        prompter.n_valid = 4
        chosen = prompter._fire([Prompt("jumpy", "j", "", 4, 0.0), Prompt("repeat", "r", "", 4, 0.0),
                                 Prompt("fast", "f", "", 4, 0.0)])
        self.assertEqual(chosen.scenario, "repeat")

    def test_priority_puts_strategy_before_jumpy(self):
        prompter = LivePrompter(2, 4, enabled=())
        prompter.n_valid = 4
        chosen = prompter._fire([Prompt("jumpy", "j", "", 4, 0.0), Prompt("no_strategy", "n", "", 4, 0.0)])
        self.assertEqual(chosen.scenario, "no_strategy")

    def test_scenario4_judged_with_others_after_waiting_for_speech(self):
        """開語音：回合完成先等，3 秒後（或下一回合開始）四個情境一起比；④ 排在 ② 前面。"""
        pairs = [("S01", "S02"), ("S05", "S03"), ("S01", "S02"), ("S06", "S03"), ("S04", "S07")] * 2
        g = play(pairs, pause=1.0)  # 慢慢翻：① 不成立；有看過的配對牌卻不翻：②④ 都可能成立
        prompter = LivePrompter(2, 4, speech=True)
        shown = []
        for ev in g.events:
            shown += prompter.poll(ev["time_s"])
            shown += prompter.add(ev["event"], ev["slot_id"], ev["card_id"], ev["time_s"])
        jumpy4 = [j for j in prompter.judgments if j["round_id"] == 4 and j["scenario"] == "jumpy"]
        ns4 = [j for j in prompter.judgments if j["round_id"] == 4 and j["scenario"] == "no_strategy"]
        self.assertEqual((jumpy4[0]["flag"], ns4[0]["flag"]), (1, 1))  # 同一回合 ②④ 都成立
        self.assertEqual(shown[0].scenario, "no_strategy")
        self.assertEqual(shown[0].round_id, 4)

    def test_hover_before_click_is_not_pointing(self):
        """滑鼠先停在要點的牌上 0.5 秒再點（會記成 point_start）：是伸手翻牌，不算指認，④ 照樣成立。"""
        layout = {"S01": "lemon_1", "S05": "lemon_2", "S02": "grape_1", "S06": "grape_2",
                  "S03": "watermelon_1", "S07": "watermelon_2", "S04": "banana_1", "S08": "banana_2"}
        g = game.MemoryGame(game.Board(2, 4, dict(layout)))
        t = 0.0
        for a, b in [("S01", "S02"), ("S05", "S03"), ("S01", "S02"), ("S06", "S03"), ("S04", "S07")] * 2:
            for slot in (a, b):
                t += 1.2
                g.hover_enter(slot, t - 0.7)
                g.poll(t - 0.2)
                g.click(slot, t)
                g.hover_leave(t + 0.05)
            if b not in g.matched:
                for slot in (a, b):
                    t += 0.3
                    g.click(slot, t)
        self.assertGreater(sum(ev["event"] == "point_start" for ev in g.events), 10)
        prompter, shown = LivePrompter(2, 4, speech=True), []
        for ev in g.events:
            shown += prompter.poll(ev["time_s"])
            shown += prompter.add(ev["event"], ev["slot_id"], ev["card_id"], ev["time_s"],
                                  hand_id=ev.get("hand_track_id", ""), duration_s=ev.get("duration_s"))
        flags = [j["flag"] for j in prompter.judgments if j["scenario"] == "no_strategy"]
        self.assertTrue(flags and all(f == 1 for f in flags))
        self.assertEqual((shown[0].scenario, shown[0].round_id), ("no_strategy", 4))

    def test_naming_cards_clears_scenario4(self):
        pairs = [("S01", "S02"), ("S05", "S03"), ("S01", "S02"), ("S06", "S03"), ("S04", "S07")] * 2
        prompter = LivePrompter(2, 4, speech=True)
        for ev in play(pairs, pause=1.0).events:
            if ev["event"] == "flip_up":
                prompter.said(ev["time_s"] + 0.5)  # 每翻一張就唸出來（時間 = 開始說話）
            prompter.poll(ev["time_s"])
            prompter.add(ev["event"], ev["slot_id"], ev["card_id"], ev["time_s"])
        flags = {j["flag"] for j in prompter.judgments if j["scenario"] == "no_strategy"}
        self.assertEqual(flags, {0})
        self.assertNotIn("no_strategy", {p.scenario for p in prompter.prompts})

    def test_rotates_when_top_scenario_was_just_shown(self):
        prompter = LivePrompter(2, 4, enabled=(), cooldown_rounds=0, min_gap_s=0, backoff_rounds=0)
        prompter.n_valid = 4
        both = lambda: [Prompt("repeat", "r", "", 4, 0.0), Prompt("fast", "f", "", 4, 0.0)]
        self.assertEqual(prompter._fire(both()).scenario, "repeat")
        self.assertEqual(prompter._fire(both()).scenario, "fast")     # 上次是③，換①
        self.assertEqual(prompter._fire(both()).scenario, "repeat")   # 上次是①，回到③
        self.assertEqual(prompter._fire([Prompt("fast", "f", "", 4, 0.0)]).scenario, "fast")
        self.assertEqual(prompter._fire([Prompt("fast", "f", "", 4, 0.0)]).scenario, "fast")  # 只有一個就照提

    def test_jumpy_yields_to_repeat_and_fast_but_rotates_with_no_strategy(self):
        prompter = LivePrompter(2, 4, enabled=(), cooldown_rounds=0, min_gap_s=0, backoff_rounds=0)
        prompter.n_valid = 4
        self.assertEqual(prompter._fire([Prompt("jumpy", "j", "", 4, 0.0)]).scenario, "jumpy")
        # 上次是②，這次②③都成立：② 讓給 ③（不會因為輪流又跳回 ②）
        for _ in range(3):
            got = prompter._fire([Prompt("jumpy", "j", "", 4, 0.0), Prompt("repeat", "r", "", 4, 0.0)])
            self.assertEqual(got.scenario, "repeat")
        # ②④ 都是「沒用策略」：照優先順序先 ④，下一次輪到 ②
        both = lambda: [Prompt("jumpy", "j", "", 4, 0.0), Prompt("no_strategy", "n", "", 4, 0.0)]
        self.assertEqual([prompter._fire(both()).scenario for _ in range(3)],
                         ["no_strategy", "jumpy", "no_strategy"])

    def test_backoff_and_min_gap(self):
        """孩子一直沒改：同一句越說越少（4 → 8 → 12 回合），任何兩次提示至少隔 MIN_GAP_S 秒。"""
        prompter = LivePrompter(2, 4, enabled=())
        shown = []
        for n in range(1, 41):  # 每回合 6 秒，情境① 每回合都成立
            prompter.n_valid = n
            if prompter._fire([Prompt("fast", "f", "", n, 6.0 * n)]):
                shown.append(n)
        self.assertEqual(shown, [1, 9, 21, 33])
        prompter = LivePrompter(2, 4, enabled=())
        shown = []
        for n in range(1, 13):  # 每回合 2 秒：4 回合只有 8 秒，要等到 15 秒
            prompter.n_valid = n
            if prompter._fire([Prompt("fast", "f", "", n, 2.0 * n), Prompt("repeat", "r", "", n, 2.0 * n)]):
                shown.append(n)
        self.assertEqual(shown, [1, 9])

    def test_order_ratio(self):
        self.assertEqual(order_ratio(["S01", "S02", "S02", "S03", "S03", "S04"], 4), 1.0)  # 12、23、34
        self.assertEqual(order_ratio(["S01", "S05", "S02", "S06"], 4), 2 / 3)          # 上→下一欄一欄
        self.assertLess(order_ratio(["S01", "S07", "S03", "S08", "S02", "S06"], 4), 0.5)

    def test_left_to_right_is_not_jumpy(self):
        """由左往右翻（12 → 蓋回 → 23 → 蓋回 → 34…），完全不用記憶：SVM 會標②，但照順序翻不算亂翻。"""
        slots = sorted(LAYOUT)
        pairs = [(slots[i % 8], slots[(i + 1) % 8]) for i in range(12)]
        pairs = [(a, b) for a, b in pairs if game.kind_of(LAYOUT[a]) != game.kind_of(LAYOUT[b])]
        prompter = LivePrompter(2, 4, enabled=("jumpy",))
        self.assertEqual(feed(prompter, play(pairs, pause=1.0).events), [])
        jumpy = [j for j in prompter.judgments if j["scenario"] == "jumpy"]
        self.assertTrue(jumpy)
        self.assertTrue(all(j["flag"] == 0 for j in jumpy))
        self.assertTrue(any("照順序翻" in j["reason"] for j in jumpy))

    def test_missing_model_disables_scenario(self):
        prompter = LivePrompter(2, 4, jumpy_model=ROOT / "nope.joblib", repeat_model=ROOT / "nope")
        self.assertEqual(set(prompter.disabled), {"jumpy", "repeat", "no_strategy"})  # ④ 要開語音
        feed(prompter, play(MISSES, pause=2.0).events)
        self.assertEqual({j["scenario"] for j in prompter.judgments}, {"fast"})

    def test_camera_uses_confirmed_gap(self):
        prompter = LivePrompter(2, 4, source="camera", enabled=("fast",), fast_max_s=1.0)
        prompts = feed(prompter, play(MISSES, pause=0.6).events)
        self.assertEqual(prompts[0].scenario, "fast")
        self.assertIn("兩張翻開的間隔", prompts[0].reason)

    @unittest.skipUnless(JUMPY_MODEL.is_file() if HAS_SKLEARN else False, "沒有 svm.joblib")
    def test_live_matches_offline_tables(self):
        """同一局：即時的停頓、SVM 分數 = build_dataset 寫成 CSV 後再算的結果。"""
        g = play(MISSES, pause=0.8)
        prompter = LivePrompter(2, 4, enabled=("fast", "jumpy"), cooldown_rounds=10 ** 6)
        feed(prompter, g.events)
        with tempfile.TemporaryDirectory() as tmp:
            storage.save_session(g, player="T", scenario="normal", deck="physical", seed=0,
                                 duration_s=60.0, root=Path(tmp) / "sim")
            subprocess.run([sys.executable, str(ROOT / "training/build_dataset.py"),
                            str(Path(tmp) / "sim"), "-o", str(Path(tmp) / "out")],
                           check=True, capture_output=True)
            rounds = make_datasets.read_csv(Path(tmp) / "out/round_summary.csv")
            windows = make_datasets.read_csv(Path(tmp) / "out/behavior_windows.csv")
        with warnings.catch_warnings():  # 舊版 scikit-learn 存的模型
            warnings.simplefilter("ignore")
            svm = joblib.load(JUMPY_MODEL)
        ctx = make_datasets.round_context(rounds)
        live = {(j["scenario"], j["round_id"]): j for j in prompter.judgments}
        self.assertEqual(len(windows), len({k for k in live if k[0] == "fast"}))
        for w in windows:
            end = int(w["end_round_id"])
            in_window = [r for r in rounds if int(w["start_round_id"]) <= int(r["round_id"]) <= end]
            feats = make_datasets.window_features(w, in_window, ctx)
            self.assertAlmostEqual(-live[("fast", end)]["score"], feats["pause_mean"], places=3)
            x = [[0.0 if feats[f] is None else float(feats[f]) for f in svm["features"]]]
            self.assertAlmostEqual(live[("jumpy", end)]["score"],
                                   float(svm["model"].decision_function(x)[0]), places=3)

    def test_prompt_rows_do_not_change_rounds(self):
        g = play(MISSES, pause=0.2)
        plain = LivePrompter(2, 4, enabled=("fast",))
        feed(plain, g.events)
        with_prompts = LivePrompter(2, 4, enabled=("fast",))
        events = list(g.events)
        events.insert(10, timeline_row(Prompt("fast", "t", "r", 4, 9.0, -0.2)))
        feed(with_prompts, events)
        self.assertEqual(plain.judgments, with_prompts.judgments)


class FakeLink:
    def __init__(self, incoming=()):
        self.sent, self.incoming = [], list(incoming)
        self.offset, self.error, self.connected = 0.0, "", True

    def send(self, module, type_, payload):
        self.sent.append((type_, payload))

    def drain(self):
        out, self.incoming = self.incoming, []
        return out

    def stop(self):
        pass


@unittest.skipUnless(HAS_SKLEARN, "需要 scikit-learn")
class LiveSessionTests(unittest.TestCase):
    def rows(self, g):
        """MemoryGame 的事件 → EventTimeline 寫出的 tuple 列（hand_tracking 的格式）。"""
        for ev in g.events:
            yield (int(ev["time_s"] * 30), f"{ev['time_s']:.3f}", ev["event"], ev["slot_id"],
                   ev["card_id"], ev.get("hand_track_id", ""), "", "", "", ev.get("duration_s", ""), "")

    def test_tap_feeds_prompts_and_speech(self):
        shown, emitted, written = [], [], []

        class Writer:
            def writerow(self, row):
                written.append(row)

        session = LiveSession(2, 4, log=lambda text: None, on_prompt=shown.append,
                              emit=lambda *a: emitted.append(a))
        session.prompter.enabled = {"fast", "no_strategy"}
        session.link = FakeLink()
        tap = TimelineTap(Writer(), session.on_row)
        tap.writerow(("frame", "time_s"))  # 表頭不交給 on_row
        g = play(MISSES, pause=0.6)
        g.hover_enter("S03", 0.0)
        g.poll(0.5)
        for row in self.rows(g):
            tap.writerow(row)
        self.assertEqual(len(written), len(g.events) + 1)
        types = [t for t, _ in session.link.sent]
        self.assertEqual(types.count("game.flip"), 2 * len(MISSES))
        self.assertEqual(types.count("strategy"), 1)
        flip = next(p for t, p in session.link.sent if t == "game.flip")
        self.assertEqual((flip["card_id"], flip["name"], flip["row"], flip["col"]),
                         ("lemon", "檸檬", 0, 0))
        # 實體版的門檻用相機確認間隔：0.6 秒 ≤ 1.0 秒 → 第 4 回合提示（同一句要隔 8 回合才再說）
        self.assertEqual([p.round_id for p in shown], [4])
        self.assertEqual(emitted[0][2], "prompt_fast")

        session.link.incoming = [
            {"module": "speech", "type": "speech.label", "payload": {"label": "檸檬"}, "t": 1, "time_s": 30.0},
            {"module": "no_strategy", "type": "prompt", "t": 2, "time_s": 31.0,
             "payload": {"text": "唸出來", "scenario": "no_strategy", "reason": "沒唸"}}]
        n_shown = len(shown)
        session.poll(900)
        self.assertEqual(session.last_heard, "檸檬")
        # 語音模組送來的 prompt 不再直接顯示：情境④ 改在 LivePrompter 判斷，四個情境一起比
        self.assertEqual(len(shown), n_shown)
        with tempfile.TemporaryDirectory() as tmp:
            path = session.close(Path(tmp) / "speech.csv")
            with open(path, encoding="utf-8") as f:
                self.assertEqual([r["type"] for r in csv.DictReader(f)], ["speech.label", "prompt"])

    def test_speech_csv_path(self):
        self.assertEqual(speech_csv_path(Path("a/timeline.csv")), Path("a/speech.csv"))
        self.assertEqual(speech_csv_path(Path("a/run_timeline.csv")), Path("a/run_timeline_speech.csv"))


if __name__ == "__main__":
    unittest.main()
