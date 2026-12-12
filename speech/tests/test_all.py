import json, pathlib, numpy as np
from fastapi.testclient import TestClient
from mcd.events import EventBus
from mcd.server import create_app
from mcd.speech.matcher import CardNameMatcher
from mcd.speech.module import SpeechModule
from mcd.speech.transcriber import MockTranscriber
from mcd.speech.vad import UtteranceSegmenter
from mcd.modules.flip_order import FlipOrderDetector
from mcd.modules.prompt_trigger import PromptTrigger
from mcd import timeline

CFG = json.loads((pathlib.Path(__file__).parent.parent / "config.json").read_text(encoding="utf-8"))
M = CardNameMatcher(CFG["cards"], 0.8)

from mcd.speech.judge import judge

# (sentence, expected labels in order) -- add your recorded sentences here
CASES = [
    ("這是一台車子", ["汽車"]),                          # 口語別名 -> 正式名稱
    ("我們坐巴士", ["公車"]),
    ("這不是巴士", ["非公車"]),
    ("我覺得這是檸檬", ["檸檬"]),
    ("我覺得這不像是葡萄", ["非葡萄"]),
    ("這不是西瓜", ["非西瓜"]),
    ("檸檬", ["檸檬"]),                                  # bare mention -> positive
    ("不是葡萄，是檸檬", ["非葡萄", "檸檬"]),
    ("不是葡萄是檸檬", ["非葡萄", "檸檬"]),
    ("不像葡萄也不像香蕉", ["非葡萄", "非香蕉"]),
    ("這是不是檸檬", ["檸檬"]),                          # question, not negation
    ("這是檸檬嗎", ["檸檬"]),
    ("這不是檸檬嗎", ["檸檬"]),                          # rhetorical -> positive (user decision)
    ("我覺得是柠檬", ["檸檬"]),                          # simplified
    ("這個沒有西瓜", ["非西瓜"]),
    ("我看到香蕉和西瓜", ["香蕉", "西瓜"]),
    ("今天天氣很好", []),
    # ---- all 24 kinds: fruit / animal / vehicle ----
    ("這是石榴", ["石榴"]), ("我看到香瓜", ["香瓜"]), ("好像是橘子", ["橘子"]),
    ("這是莓果", ["莓果"]), ("我覺得是奇異果", ["奇異果"]),
    ("這是袋鼠", ["袋鼠"]), ("無尾熊", ["無尾熊"]), ("這是青蛙", ["青蛙"]), ("我看到猴子", ["猴子"]),
    ("這是大象", ["大象"]), ("我覺得是獅子", ["獅子"]), ("斑馬", ["斑馬"]),
    ("這是汽車", ["汽車"]), ("我看到公車", ["公車"]), ("火車", ["火車"]), ("這是飛機", ["飛機"]),
    ("這是腳踏車", ["腳踏車"]), ("這是直升機", ["直升機"]),
    ("这是无尾熊", ["無尾熊"]), ("这是脚踏车", ["腳踏車"]),            # simplified
    ("我看到豬", ["豬"]), ("這是猪", ["豬"]),                      # 1-syllable name: literal match (+simplified 猪)
    ("我看到船", ["船"]), ("我們坐船", ["船"]),
    ("這不是大象", ["非大象"]), ("不是斑馬，是獅子", ["非斑馬", "獅子"]),
    ("我主要想吃飯", []), ("我要穿衣服", []),                        # zhu / chuan homophones must NOT hit 豬 / 船
    ("好像是紅色的", []),                                          # 象 alone is not a card
]

def labels(text):
    return [j.label for j in judge(text, M.find(text))]

def test_judgement_table():
    bad = [(t, labels(t), exp) for t, exp in CASES if labels(t) != exp]
    assert not bad, bad

def test_question_and_rhetorical_flags():
    j = judge("這是不是檸檬", M.find("這是不是檸檬"))[0]; assert j.question and not j.negated
    j = judge("這不是檸檬嗎", M.find("這不是檸檬嗎"))[0]; assert j.rhetorical and not j.negated

def test_mispronunciation_fuzzy():
    assert labels("我覺得是寧蒙") == ["檸檬"]   # near-homophone, ASR/child variant

def test_every_card_name_maps_to_itself():
    for c in CFG["cards"]:
        for v in [c["name"], *c.get("aliases", [])]:
            got = [m.card_id for m in M.find(v)]
            assert got == [c["id"]], (v, got)

def test_cards_match_sim_game_deck():
    """speech/config.json must stay in sync with the project's card list (single source of truth)."""
    deck = json.loads((pathlib.Path(__file__).resolve().parents[2] / "sim_game" / "assets" / "cards" / "cards.json")
                      .read_text(encoding="utf-8"))
    expected = {d["kind"]: (d["name_zh"], d["category"]) for d in deck}
    actual = {c["id"]: (c["name"], c["category"]) for c in CFG["cards"]}
    assert actual == expected

def test_cards_config_is_complete_and_valid():
    ids = [c["id"] for c in CFG["cards"]]
    assert len(ids) == len(set(ids)) == 24
    assert {c["category"] for c in CFG["cards"]} == set(CFG["categories"])
    counts = {k: sum(c["category"] == k for c in CFG["cards"]) for k in CFG["categories"]}
    assert counts == {"fruit": 9, "animal": 8, "vehicle": 7}

def test_no_cross_card_confusion():
    """A (child-)spoken name of one card must never be accepted as another card.
    Guards the fuzzy threshold: 西瓜/香瓜, 香蕉/香瓜, 公車/汽車/火車 are close in pinyin."""
    from mcd.speech.matcher import syllable_score, to_syllables
    th = CFG["speech"]["match"]["fuzzy_threshold"]
    variants = [(c["id"], v) for c in CFG["cards"] for v in [c["name"], *c.get("aliases", [])]]
    bad = []
    for ia, a in variants:
        for ib, b in variants:
            if ia == ib or len(a) < 2 or len(b) < 2:
                continue
            sa, sb = to_syllables(a), to_syllables(b)
            if len(sa) != len(sb):
                continue
            r = syllable_score(sa, sb)
            if r >= th:
                bad.append((a, b, round(r, 2)))
    assert not bad, bad

def test_pooled_wrong_answer_is_detected_as_the_other_card():
    # saying 西瓜 for a 香瓜 card must come out as 西瓜 (so a later check can mark it wrong)
    assert labels("這是西瓜") == ["西瓜"] and labels("這是香瓜") == ["香瓜"]

def tone(freq, s, amp=0.3):
    t = np.arange(int(16000 * s)) / 16000
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)

def test_vad_segments_two_utterances():
    seg = UtteranceSegmenter()
    audio = np.concatenate([np.zeros(8000, np.float32), tone(200, 1.0), np.zeros(16000, np.float32),
                            tone(300, 0.8), np.zeros(16000, np.float32)])
    out = []
    for i in range(0, len(audio), 3200):
        out += seg.push(audio[i:i + 3200])
    assert len(out) == 2
    assert 0.9 < len(out[0]) / 16000 < 2.2

def test_vad_ignores_short_click_and_silence():
    seg = UtteranceSegmenter()
    audio = np.concatenate([np.zeros(16000, np.float32), tone(200, 0.05), np.zeros(32000, np.float32)])
    assert seg.push(audio) == []

def make(script=None):
    bus = EventBus(clock=lambda: clock[0]); clock = None
    return bus

def test_speech_events_and_rehearsal():
    t = [0.0]
    bus = EventBus(clock=lambda: t[0])
    sp = SpeechModule(bus, CFG, CFG["cards"], MockTranscriber(["檸檬", "檸檬檸檬"]))
    sp.push_audio(np.concatenate([tone(200, 1.0), np.zeros(16000, np.float32)]))
    t[0] = 3.0
    sp.push_audio(np.concatenate([tone(200, 1.0), np.zeros(16000, np.float32)]))
    strat = [e for e in bus.history if e.type == "strategy"]
    assert [e.payload["strategy"] for e in strat][:2] == ["verbal_naming", "verbal_naming"]
    assert "rehearsal" in strat[1].payload["evidence"]
    assert strat[1].payload["confidence"] > strat[0].payload["confidence"]

def test_silence_produces_nothing():
    bus = EventBus()
    sp = SpeechModule(bus, CFG, CFG["cards"], MockTranscriber(["檸檬"]))
    sp.push_audio(np.zeros(48000, np.float32))
    assert bus.history == []

def test_prompt_trigger_after_idle_and_reset_by_strategy():
    t = [0.0]
    bus = EventBus(clock=lambda: t[0])
    pt = PromptTrigger(bus, CFG); pt.start()
    bus.emit("game", "game.start")
    t[0] = 19; pt.tick(); assert not [e for e in bus.history if e.type == "prompt"]
    bus.emit_strategy("speech", "verbal_naming", .8)           # activity resets the timer
    t[0] = 30; pt.tick(); assert not [e for e in bus.history if e.type == "prompt"]
    t[0] = 40; pt.tick(); assert len([e for e in bus.history if e.type == "prompt"]) == 1
    bus.emit("game", "game.stop"); t[0] = 100; pt.tick()
    assert len([e for e in bus.history if e.type == "prompt"]) == 1

def test_flip_order_row_sweep():
    bus = EventBus(); fo = FlipOrderDetector(bus, CFG); fo.start()
    for c in range(4):
        bus.emit("game", "game.flip", {"row": 1, "col": c})
    assert [e.payload["strategy"] for e in bus.history if e.type == "strategy"] == ["systematic_flip_order"]

def test_broken_plugin_does_not_kill_bus():
    bus = EventBus(); bus.subscribe(lambda e: 1 / 0)
    got = []; bus.subscribe(got.append)
    bus.emit("x", "y"); assert len(got) == 1

def test_exports_only_on_call():
    bus = EventBus(); bus.emit_strategy("speech", "verbal_naming", .9, "say 檸檬")
    assert "verbal_naming" in timeline.export_csv(bus)
    assert json.loads(timeline.export_json(bus))[0]["type"] == "strategy"

def test_server_ws_end_to_end():
    app = create_app(CFG, transcriber=MockTranscriber(["不是葡萄"]))
    with TestClient(app) as c:
        _ws_body(c)

def _ws_body(c):
    assert c.get("/").status_code == 200
    assert c.get("/api/config").json()["asr"] == "MockTranscriber"
    with c.websocket_connect("/ws") as ws:
        ws.send_text(json.dumps({"type": "say", "text": "我覺得這是檸檬"}))
        ws.send_text(json.dumps({"type": "inject", "event": {"module": "hand", "type": "strategy",
                   "payload": {"strategy": "finger_pointing", "confidence": .7, "evidence": "t"}}}))
        # real audio path through the same socket
        pcm = np.concatenate([tone(200, 1.0), np.zeros(16000, np.float32)])
        ws.send_bytes(pcm.tobytes())
        seen = []
        for _ in range(8):
            seen.append(json.loads(ws.receive_text()))
            if sum(e["type"] == "strategy" for e in seen) >= 3:
                break
    kinds = [(e["module"], e["payload"].get("strategy")) for e in seen if e["type"] == "strategy"]
    assert ("speech", "verbal_naming") in kinds and ("hand", "finger_pointing") in kinds
    assert len([k for k in kinds if k[0] == "speech"]) == 2     # typed + mic(mock) both detected
    labs = [e["payload"]["label"] for e in seen if e["type"] == "speech.label"]
    assert "檸檬" in labs and "非葡萄" in labs
    assert "strategy" in c.get("/api/export.csv").text


# ---- 唸對檢查（SayCheck）：翻出一張牌，看有沒有唸出來、唸對沒 ----
from mcd.modules.say_check import SayCheck


def _say_setup():
    t = [0.0]
    bus = EventBus(clock=lambda: t[0])
    sc = SayCheck(bus, CFG); sc.start()
    sp = SpeechModule(bus, CFG, CFG["cards"], MockTranscriber())
    return t, bus, sc, sp


def _results(bus):
    return [e.payload["result"] for e in bus.history if e.type == "say.check"]


def _flip(bus, kind):
    c = next(c for c in CFG["cards"] if c["id"] == kind)
    bus.emit("game", "game.flip", {"card_id": c["id"], "name": c["name"], "row": 0, "col": 0})


def test_say_check_correct():
    t, bus, sc, sp = _say_setup()
    _flip(bus, "elephant"); t[0] = 2; sp.handle_text("這是大象")
    assert _results(bus) == ["correct"]


def test_say_check_wrong_is_recorded():
    t, bus, sc, sp = _say_setup()
    _flip(bus, "elephant"); t[0] = 2; sp.handle_text("這是獅子")
    ev = [e for e in bus.history if e.type == "say.check"][0].payload
    assert ev["result"] == "wrong" and ev["expected_card_id"] == "elephant" and ev["heard_card_id"] == "lion"
    assert ev["heard_name"] == "獅子" and ev["latency_s"] == 2
    t[0] = 30; sc.tick()
    assert _results(bus) == ["wrong"]               # 已記錄錯誤，逾時不再重複記一筆


def test_say_check_wrong_then_corrected_keeps_both():
    t, bus, sc, sp = _say_setup()
    _flip(bus, "elephant"); t[0] = 2; sp.handle_text("獅子"); t[0] = 4; sp.handle_text("不對，是大象")
    assert _results(bus) == ["wrong", "correct"]


def test_say_check_no_answer_after_window():
    t, bus, sc, sp = _say_setup()
    _flip(bus, "elephant"); t[0] = 9; sc.tick(); assert _results(bus) == []
    t[0] = 11; sc.tick(); t[0] = 20; sc.tick()
    assert _results(bus) == ["no_answer"]


def test_say_check_spoke_but_no_card_name():
    t, bus, sc, sp = _say_setup()
    _flip(bus, "zebra"); t[0] = 2; sp.handle_text("這是白馬"); t[0] = 11; sc.tick()
    ev = [e for e in bus.history if e.type == "say.check"][0].payload
    assert ev["result"] == "unrecognized" and "白馬" in ev["heard_text"]


def test_say_check_ignores_negation_and_speech_before_flip():
    t, bus, sc, sp = _say_setup()
    sp.handle_text("大象")                              # 翻牌前說的，不算
    _flip(bus, "elephant"); t[0] = 2; sp.handle_text("這不是大象")
    assert _results(bus) == []


def test_say_check_next_flip_closes_previous_card():
    t, bus, sc, sp = _say_setup()
    _flip(bus, "elephant"); t[0] = 3; _flip(bus, "lion"); t[0] = 4; sp.handle_text("獅子")
    assert _results(bus) == ["correct"]               # 大象那張還在等可能晚到的語音
    t[0] = 3 + CFG["say_check"]["late_s"]; sc.tick()
    assert _results(bus) == ["correct", "no_answer"]


def test_say_check_uses_when_speech_started_not_when_asr_finished():
    """翻大象 → 開始說「這是大象」→ 0.8 秒後翻獅子 → Whisper 1.5 秒後才辨識完：算大象唸對。"""
    t, bus, sc, sp = _say_setup()
    _flip(bus, "elephant"); t[0] = 1.0                  # 1.0 秒開始說
    t[0] = 2.6; _flip(bus, "lion")                      # 說完 0.8 秒後翻下一張
    t[0] = 3.3; sp.handle_text("這是大象", t=1.0)        # 辨識完才送到
    ev = [e for e in bus.history if e.type == "say.check"]
    assert [(e.payload["expected_name"], e.payload["result"]) for e in ev] == [("大象", "correct")]
    assert ev[0].t == 1.0 and ev[0].payload["latency_s"] == 1.0
    t[0] = 20; sc.tick()
    assert _results(bus) == ["correct", "no_answer"]   # 獅子那張沒唸


def test_segment_reports_when_speech_started():
    t, bus, sc, sp = _say_setup()
    silence, voice = np.zeros(8000, np.float32), tone(200, 0.6)
    t[0] = 0.5; assert sp.segment(silence) == []        # 0–0.5 秒安靜
    t[0] = 1.1; assert sp.segment(voice) == []          # 0.5–1.1 秒說話
    t[0] = 2.1; out = sp.segment(np.zeros(16000, np.float32))
    assert len(out) == 1 and abs(out[0][0] - 0.5) < 0.05


def test_say_check_export_csv():
    t, bus, sc, sp = _say_setup()
    _flip(bus, "elephant"); t[0] = 2; sp.handle_text("獅子")
    rows = timeline.export_say_csv(bus).strip().splitlines()
    assert rows[0] == "t,flip_t,expected_card_id,result,heard_card_id,heard_name,heard_text,latency_s"
    assert rows[1].split(",")[2:5] == ["elephant", "wrong", "lion"]
    c = TestClient(create_app(CFG, asr="mock"))
    assert c.get("/api/export_say.csv").text.startswith("t,flip_t")
