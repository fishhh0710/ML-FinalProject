"""情境④ 全程未使用策略：判斷規則、即時提示、給 sim_game 用的 HTTP 介面。"""
import json
import pathlib

from fastapi.testclient import TestClient

from mcd.events import EventBus
from mcd.modules.no_strategy_prompt import NoStrategyPrompt
from mcd.no_strategy import NoStrategyTracker, Params, replay_session
from mcd.server import create_app
from mcd.speech.transcriber import MockTranscriber

CFG = json.loads((pathlib.Path(__file__).resolve().parent.parent / "config.json").read_text(encoding="utf-8"))

# 2×4：S01/S05 = 檸檬、S02/S06 = 葡萄、S03/S07 = 西瓜、S04/S08 = 香蕉
LAYOUT = {"S01": "lemon_1", "S05": "lemon_2", "S02": "grape_1", "S06": "grape_2",
          "S03": "watermelon_1", "S07": "watermelon_2", "S04": "banana_1", "S08": "banana_2"}
# 第 2 回合起，第一張的配對牌都翻過（S01↔S05 檸檬、S02↔S06 葡萄），第二張卻都沒翻它：3 次機會、0 次利用
IGNORE_KNOWN = [("S01", "S02"), ("S05", "S03"), ("S01", "S02"), ("S06", "S03"), ("S04", "S07")]


def play(tracker, flips, t0=0.0, step=1.0):
    results, t = [], t0
    for a, b in flips:
        for slot in (a, b):
            results.append(tracker.flip(slot, LAYOUT[slot], t))
            t += step
    return [r for r in results if r], t


def test_flags_silent_unpointed_window_that_ignores_known_cards():
    tr = NoStrategyTracker()
    results, _ = play(tr, IGNORE_KNOWN)
    assert len(results) == 1  # 第 5 回合第一張翻開時，結算第 1–4 回合
    w = results[0]
    assert (w["spoken"], w["pointing"], w["opportunities"], w["used"]) == (0, 0, 3, 0)
    assert w["flag"] == 1 and "沒有唸牌名" in w["reason"]


def test_naming_or_pointing_inside_window_clears_flag():
    for use in ("say", "point"):
        tr = NoStrategyTracker()
        getattr(tr, use)(2.5)  # 第 2 回合翻牌期間
        w = play(tr, IGNORE_KNOWN)[0][0]
        assert w["flag"] == 0, use


def test_naming_after_last_flip_counts_until_next_round():
    tr = NoStrategyTracker()
    play(tr, IGNORE_KNOWN[:4])  # 最後一張在 t=7
    tr.say(7.8)                # 翻開後才唸出來
    w = tr.flip("S05", LAYOUT["S05"], 8.0)
    assert w["spoken"] == 1 and w["flag"] == 0


def test_using_known_partner_clears_flag_and_no_opportunity_is_insufficient():
    tr = NoStrategyTracker()
    w = play(tr, [("S01", "S02"), ("S03", "S04"), ("S05", "S01"), ("S06", "S02"), ("S07", "S08")])[0][0]
    assert w["used"] == 2 and w["flag"] == 0
    tr = NoStrategyTracker()
    w = play(tr, [("S01", "S02"), ("S03", "S04"), ("S02", "S01"), ("S04", "S03"), ("S01", "S02")])[0][0]
    assert w["opportunities"] == 0 and w["flag"] is None


def test_finish_closes_last_window_once():
    tr = NoStrategyTracker(Params(window=2))
    results, t = play(tr, IGNORE_KNOWN[:3])
    assert [r["end_round"] for r in results] == [2]
    assert tr.finish(t)["end_round"] == 3
    assert tr.finish(t + 1) is None


def test_replay_session_reads_timeline_and_speech(tmp_path):
    rows = ["frame,time_s,event,slot_id,card_id"]
    t = 0.0
    for a, b in IGNORE_KNOWN:
        for slot in (a, b):
            rows.append(f"0,{t},flip_up,{slot},{LAYOUT[slot]}")
            t += 1
    (tmp_path / "timeline.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    (tmp_path / "speech.csv").write_text("time_s,type,label\n20.0,speech.label,檸檬\n", encoding="utf-8")
    windows = replay_session(tmp_path)
    assert windows[0]["flag"] == 1 and windows[-1]["spoken"] == 1


def test_plugin_prompts_with_scenario4_text_and_cooldown():
    clock = [0.0]
    bus = EventBus(clock=lambda: clock[0])
    NoStrategyPrompt(bus, CFG).start()
    bus.emit("game", "game.start", {"rows": 2, "cols": 4})
    for a, b in IGNORE_KNOWN * 2:  # 10 回合都不用策略
        for slot in (a, b):
            clock[0] += 1
            bus.emit("game", "game.flip", {"slot_id": slot, "card_id": LAYOUT[slot].split("_")[0]})
    bus.emit("game", "game.stop", {})
    windows = [e.payload for e in bus.history if e.type == "scenario.window"]
    prompts = [e for e in bus.history if e.type == "prompt"]
    assert len(windows) == 7
    assert prompts and prompts[0].payload["scenario"] == "no_strategy"
    assert prompts[0].payload["text"] == CFG["no_strategy"]["prompt_text"]
    ends = [w["end_round"] for w in windows if w["flag"] == 1]
    assert len(prompts) < len(ends)  # 冷卻：連續標記不會每回合都提示


def test_plugin_uses_row_col_when_slot_missing_and_counts_speech():
    clock = [0.0]
    bus = EventBus(clock=lambda: clock[0])
    NoStrategyPrompt(bus, CFG).start()
    bus.emit("game", "game.start", {})
    for a, b in IGNORE_KNOWN:
        for slot in (a, b):
            clock[0] += 1
            i = int(slot[1:]) - 1
            bus.emit("game", "game.flip", {"row": i // 4, "col": i % 4, "card_id": LAYOUT[slot].split("_")[0]})
            bus.emit("speech", "speech.label", {"label": "檸檬"})
    w = [e.payload for e in bus.history if e.type == "scenario.window"][0]
    assert w["opportunities"] == 3 and w["spoken"] > 0 and w["flag"] == 0


def test_http_reset_event_and_poll():
    c = TestClient(create_app(CFG, transcriber=MockTranscriber()))
    r = c.post("/api/reset", json={"rows": 2, "cols": 4, "source": "sim_game"}).json()
    got = c.get("/api/events?since=0").json()
    assert got["epoch"] == r["epoch"]
    assert got["events"][0]["type"] == "game.start" and got["events"][0]["payload"]["cols"] == 4
    c.post("/api/event", json={"module": "game", "type": "game.flip",
                               "payload": {"slot_id": "S01", "card_id": "lemon"}})
    later = c.get(f"/api/events?since={got['next']}").json()
    assert [e["type"] for e in later["events"]] == ["game.flip"]
    assert c.post("/api/reset", json={}).json()["epoch"] == r["epoch"] + 1


def test_pointing_at_the_card_about_to_be_flipped_is_reaching_not_pointing():
    """停在一張牌上、reach_s 秒內就翻開它 = 伸手翻牌；指著別張（或指了沒翻）才算指認。"""
    def run(point_slot):
        tr = NoStrategyTracker(Params())
        t, results = 0.0, []
        for a, b in IGNORE_KNOWN:
            for slot in (a, b):
                t += 1.0
                tr.point(t - 0.3, point_slot or slot)   # 翻之前 0.3 秒手指停在某張牌上
                results.append(tr.flip(slot, LAYOUT[slot], t))
        results.append(tr.finish(t + 1))
        return [r for r in results if r]
    reach = run(None)
    assert reach and all(w["pointing"] == 0 and w["flag"] == 1 for w in reach)
    other = run("S08")                                    # 一直指著 S08（這幾回合都沒翻它）
    assert other and all(w["pointing"] > 0 and w["flag"] == 0 for w in other)
