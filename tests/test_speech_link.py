"""模擬遊戲接語音：SpeechLink 的 HTTP 往返、speech.csv 存檔、build_dataset 的唸牌欄位，
以及離線情境④ 判斷（speech/mcd/no_strategy.py）和 build_dataset 的視窗數字一致。"""
import argparse
import csv
import json
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "sim_game"))
sys.path.insert(0, str(ROOT / "training"))
sys.path.insert(0, str(ROOT / "speech"))

import build_dataset  # noqa: E402
import game  # noqa: E402
import storage  # noqa: E402
from mcd.no_strategy import replay_session  # noqa: E402
from speech_link import SpeechLink  # noqa: E402

LAYOUT = {"S01": "lemon_1", "S02": "grape_1", "S03": "banana_1", "S04": "watermelon_1",
          "S05": "grape_2", "S06": "lemon_2", "S07": "watermelon_2", "S08": "banana_2"}
BUILD_ARGS = argparse.Namespace(window=4, min_opportunities=3, min_skips=2, min_repeats=1)
# 第 2 回合起都有看過的配對牌卻不翻；每回合失配後蓋回
ROUNDS = [("S01", "S02"), ("S06", "S03"), ("S01", "S04"), ("S05", "S03"), ("S07", "S08")]


def play(speech_events, root, hover=None):
    """每張牌間隔 1 秒；hover = (格位, 時間) 時在那之前滑鼠停在該格 0.5 秒。"""
    g = game.MemoryGame(game.Board(2, 4, dict(LAYOUT)))
    t = 0.0
    for a, b in ROUNDS:
        for slot in (a, b):
            t += 1.0
            if hover and abs(hover[1] - t) < 1e-9:
                g.hover_enter(hover[0], t - 0.9)
                g.poll(t - 0.4)
                g.hover_leave(t - 0.3)
            g.click(slot, t)
        for slot in (a, b):
            t += 0.25
            g.click(slot, t)
    return storage.save_session(g, player="T", scenario="no_strategy", deck="physical",
                                seed=0, duration_s=t + 1, root=root,
                                speech_events=speech_events)


def label_event(time_s, label="檸檬"):
    return {"t": time_s - 0.5, "time_s": time_s, "module": "speech", "type": "speech.label",
            "payload": {"label": label, "card_id": "lemon", "text": f"這是{label}"}}


class StorageTests(unittest.TestCase):
    def test_speech_csv_only_when_speech_was_connected(self):
        with tempfile.TemporaryDirectory() as tmp:
            with_speech = play([label_event(2.2)], Path(tmp) / "a")
            without = play(None, Path(tmp) / "b")
            rows = build_dataset.read_csv(with_speech / "speech.csv")
            self.assertEqual(rows[0]["type"], "speech.label")
            self.assertEqual(rows[0]["time_s"], "2.200")
            self.assertEqual(json.loads(rows[0]["payload"])["label"], "檸檬")
            self.assertFalse((without / "speech.csv").exists())
            meta = json.loads((with_speech / "meta.json").read_text(encoding="utf-8"))
            self.assertTrue(meta["speech_logged"])


class BuildDatasetSpeechTests(unittest.TestCase):
    def load(self, folder):
        _, rounds, windows = build_dataset.load_session(folder, BUILD_ARGS)
        return rounds, windows

    def test_spoken_names_per_round_and_window(self):
        with tempfile.TemporaryDirectory() as tmp:
            # 第 1 回合從 t=1 開始、第 2 回合 t=3.5；t=3.2（蓋回後）唸的算第 1 回合
            # t=5.6 滑鼠停在 S08（之後很久才翻）= 指認
            folder = play([label_event(3.2), label_event(4.0)], Path(tmp) / "a", hover=("S08", 6.0))
            rounds, windows = self.load(folder)
            self.assertEqual([r["spoken_names"] for r in rounds], [1, 1, 0, 0, 0])
            self.assertEqual([(w["speech_logged"], w["spoken_names"], w["pointing"]) for w in windows],
                             [(1, 2, 1), (1, 1, 1)])
            # 停在 S01、t=6.0 就點下去翻開它 = 伸手翻牌，不算指認
            _, windows = self.load(play([label_event(3.2)], Path(tmp) / "b", hover=("S01", 6.0)))
            self.assertEqual([w["pointing"] for w in windows], [0, 0])

    def test_no_speech_file_leaves_spoken_blank(self):
        with tempfile.TemporaryDirectory() as tmp:
            rounds, windows = self.load(play(None, Path(tmp)))
            self.assertIsNone(rounds[0]["spoken_names"])
            self.assertEqual((windows[0]["speech_logged"], windows[0]["spoken_names"]), (0, None))

    def test_offline_detector_matches_dataset_windows(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = play([label_event(9.0)], Path(tmp), hover=("S04", 6.0))
            _, windows = self.load(folder)
            judged = replay_session(folder)
            self.assertEqual(
                [(w["spoken_names"], w["pointing"], w["known_opportunities"], w["used_known"])
                 for w in windows],
                [(j["spoken"], j["pointing"], j["opportunities"], j["used"]) for j in judged])
            silent = play([], Path(tmp) / "silent")
            self.assertTrue(all(j["flag"] == 1 for j in replay_session(silent)))


class FakeSpeechServer:
    """只實作 sim_game 用到的三個端點。"""

    def __init__(self):
        self.history, self.epoch, self.received = [], 0, []
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _reply(self, body):
                data = json.dumps(body).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])) or b"null")
                if self.path == "/api/reset":
                    owner.epoch += 1
                    owner.history = [{"t": 0.0, "module": "game", "type": "game.start",
                                      "payload": body or {}}]
                    self._reply({"ok": True, "epoch": owner.epoch})
                else:
                    owner.received.append(body)
                    owner.history.append({"t": 1.0, **body})
                    if body["type"] == "game.flip":  # 假裝立刻聽到孩子唸牌名
                        owner.history.append({"t": 1.5, "module": "speech", "type": "speech.label",
                                              "payload": {"label": "檸檬"}})
                    self._reply({"ok": True})

            def do_GET(self):
                since = int(self.path.split("since=")[1])
                self._reply({"epoch": owner.epoch, "next": len(owner.history),
                             "events": owner.history[since:]})

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


class SpeechLinkTests(unittest.TestCase):
    def setUp(self):
        self.server = FakeSpeechServer()
        self.addCleanup(self.server.close)

    def test_round_trip_with_time_offset(self):
        link = SpeechLink(self.server.url, clock=lambda: 10.0)
        link.start({"rows": 2, "cols": 4})
        link.send("game", "game.flip", {"slot_id": "S01", "card_id": "lemon"})
        link.stop()
        self.assertEqual(link.error, "")
        self.assertEqual(link.offset, 10.0)
        self.assertEqual(self.server.received[0]["payload"]["slot_id"], "S01")
        events = link.drain()
        self.assertEqual([e["type"] for e in events], ["game.start", "game.flip", "speech.label"])
        self.assertEqual(events[-1]["time_s"], 11.5)

    def test_reset_by_someone_else_stops_recording(self):
        link = SpeechLink(self.server.url, clock=lambda: 0.0)
        link.start({})
        while link.offset is None and not link.error:
            pass
        self.server.epoch += 1
        link.stop()
        self.assertIn("重設", link.error)

    def test_unreachable_server_reports_error(self):
        url = self.server.url
        self.server.close()
        link = SpeechLink(url)
        link.start({})
        link.stop(timeout=5)
        self.assertIn("連不到", link.error)
        self.assertFalse(link.connected)


if __name__ == "__main__":
    unittest.main()
