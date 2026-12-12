"""內建語音（local_speech.py）：不開伺服器，聲音 → 切句 → 辨識 → 牌名；翻牌 → 情境④ 提示。
用 MockTranscriber 和合成的聲音，不需要麥克風也不載 Whisper。"""
import sys
import time
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

try:
    import local_speech
    from local_speech import SR, LocalSpeech, open_speech, resample
    from mcd.speech.transcriber import MockTranscriber
    from speech_link import SpeechLink
    HAS_SPEECH = True
except ImportError:  # 沒裝語音相關套件時整個跳過
    HAS_SPEECH = False

# 2×4：S01/S05 = 檸檬、S02/S06 = 葡萄、S03/S07 = 西瓜、S04/S08 = 香蕉
LAYOUT = {"S01": "lemon", "S05": "lemon", "S02": "grape", "S06": "grape",
          "S03": "watermelon", "S07": "watermelon", "S04": "banana", "S08": "banana"}
# 第 2 回合起都有看過的配對牌卻不翻（和 speech/tests/test_no_strategy.py 相同）
IGNORE_KNOWN = [("S01", "S02"), ("S05", "S03"), ("S01", "S02"), ("S06", "S03"), ("S04", "S07")]


def wait_for(speech, kind, timeout=5.0):
    """等背景執行緒送出某種事件；回傳到那時為止收到的全部事件。"""
    got, end = [], time.monotonic() + timeout
    while time.monotonic() < end:
        got += speech.drain()
        if any(ev["type"] == kind for ev in got):
            return got
        time.sleep(0.02)
    return got


@unittest.skipUnless(HAS_SPEECH, "需要 speech/ 的套件（numpy）")
class LocalSpeechTests(unittest.TestCase):
    def test_audio_to_card_name(self):
        speech = LocalSpeech(transcriber=MockTranscriber(["我看到大象"]), microphone=False)
        speech.start({"rows": 2, "cols": 4, "source": "test"})
        try:
            tone = 0.2 * np.sin(2 * np.pi * 220 * np.arange(int(0.6 * SR)) / SR)
            speech.push_audio(tone)
            speech.push_audio(np.zeros(SR))  # 1 秒安靜 → 一句結束
            events = wait_for(speech, "speech.label")
        finally:
            speech.stop()
        types = [ev["type"] for ev in events]
        self.assertEqual(types[0], "game.start")
        self.assertIn("speech.transcript", types)
        label = next(ev for ev in events if ev["type"] == "speech.label")
        self.assertEqual((label["payload"]["label"], label["payload"]["card_id"]), ("大象", "elephant"))
        self.assertAlmostEqual(label["time_s"], label["t"] + speech.offset)
        self.assertTrue(speech.connected)
        self.assertEqual(speech.error, "")

    def test_flips_without_strategy_prompt_scenario4(self):
        clock = [100.0]
        speech = LocalSpeech(lambda: clock[0], transcriber=MockTranscriber(), microphone=False)
        speech.start({"rows": 2, "cols": 4})
        try:
            self.assertEqual(speech.offset, 100.0)  # 遊戲時間 = 匯流排時間 + offset
            for a, b in IGNORE_KNOWN * 2:
                for slot in (a, b):
                    clock[0] += 1
                    i = int(slot[1:]) - 1
                    speech.send("game", "game.flip", {"slot_id": slot, "card_id": LAYOUT[slot],
                                                      "row": i // 4, "col": i % 4})
            speech.send("game", "game.stop", {})
            events = speech.drain()
        finally:
            speech.stop()
        prompts = [ev for ev in events if ev["type"] == "prompt"]
        self.assertTrue(prompts)
        self.assertEqual(prompts[0]["payload"]["scenario"], "no_strategy")
        self.assertAlmostEqual(prompts[0]["time_s"], prompts[0]["t"] + 100.0)
        self.assertTrue(any(ev["type"] == "scenario.window" for ev in events))

    def test_clock_not_read_before_start(self):
        """sim_game 先建 LocalSpeech、建好畫面才設時間原點；建構時讀時鐘會當掉（實際發生過）。"""
        state = {}
        speech = LocalSpeech(lambda: time.perf_counter() - state["t0"],
                             transcriber=MockTranscriber(), microphone=False)
        state["t0"] = time.perf_counter()
        speech.start({})
        speech.stop()
        self.assertEqual(speech.drain()[0]["type"], "game.start")

    def test_model_error_is_reported(self):
        speech = LocalSpeech(microphone=False)
        original = local_speech.whisper

        def broken(cfg):
            raise RuntimeError("沒有模型")
        local_speech.whisper = broken
        try:
            speech.start({})
            for _ in range(100):
                if speech.error:
                    break
                time.sleep(0.02)
        finally:
            local_speech.whisper = original
            speech.stop()
        self.assertIn("沒有模型", speech.error)
        self.assertFalse(speech.connected)
        self.assertFalse(speech.loading)

    def test_open_speech_and_resample(self):
        self.assertIsInstance(open_speech(), LocalSpeech)
        self.assertIsInstance(open_speech("http://127.0.0.1:9"), SpeechLink)
        pcm = np.linspace(-1, 1, 4800, dtype=np.float32)  # 0.1 秒 @ 48 kHz
        out = resample(pcm, 48000)
        self.assertEqual((len(out), out.dtype), (1600, np.float32))
        self.assertAlmostEqual(float(out[0]), -1.0)
        self.assertAlmostEqual(float(out[-1]), 1.0)


if __name__ == "__main__":
    unittest.main()
