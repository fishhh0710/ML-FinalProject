"""遊戲 ↔ 語音伺服器（speech/，python -m mcd.server）。只用標準函式庫的 HTTP。
模擬遊戲（sim_game/app.py）和實體版（hand_tracking.py --speech）共用。

開局時重設伺服器，之後把翻牌、指認送過去，並在背景輪詢伺服器的事件（語音辨識出的牌名、
情境④ 的判斷與提示）。所有網路動作都在背景執行緒，遊戲畫面不會卡住；伺服器沒開時只記錯誤。

翻牌一送出就立刻傳（伺服器用收到的時間記 t），語音事件每 0.3 秒輪詢一次。
時間：伺服器的事件時間 t 從重設那一刻起算；送出重設前後的遊戲時間取中點當作對齊的偏移，
time_s = t + offset，和 timeline.csv 同一個時間軸。
"""
import csv
import json
import queue
import threading
import time
import urllib.error
import urllib.request

DEFAULT_URL = "http://127.0.0.1:8000"
POLL_S = 0.3
SPEECH_COLUMNS = ["time_s", "server_t", "module", "type", "label", "card_id", "text", "payload"]


def write_speech_csv(path, events):
    """伺服器送回的事件（SpeechLink.drain() 的結果，含 time_s）→ speech.csv。"""
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SPEECH_COLUMNS)
        writer.writeheader()
        for ev in events:
            p = ev.get("payload", {})
            writer.writerow({
                "time_s": f"{ev['time_s']:.3f}", "server_t": f"{ev['t']:.3f}",
                "module": ev["module"], "type": ev["type"], "label": p.get("label", ""),
                "card_id": p.get("card_id", ""), "text": p.get("text", ""),
                "payload": json.dumps(p, ensure_ascii=False)})


class SpeechLink:
    def __init__(self, url=DEFAULT_URL, clock=time.perf_counter):
        self.url = url.rstrip("/")
        self.clock = clock
        self.offset = None  # 遊戲時間 − 伺服器時間；重設成功才有
        self.error = ""
        self._outbox = queue.Queue()
        self._inbox = queue.Queue()
        self._stop = threading.Event()
        self._wake = threading.Event()  # 有事件要送就立刻醒來，不等下一次輪詢
        self._thread = None

    # ── 給遊戲用 ──
    def start(self, game_start_payload):
        """背景重設伺服器並開始輪詢。game_start_payload 例如 {rows, cols, source}。"""
        self._thread = threading.Thread(target=self._run, args=(game_start_payload,), daemon=True)
        self._thread.start()

    def send(self, module, type_, payload):
        self._outbox.put({"module": module, "type": type_, "payload": payload})
        self._wake.set()

    def drain(self):
        """取出到目前為止收到的事件（已換算 time_s）。"""
        out = []
        while True:
            try:
                out.append(self._inbox.get_nowait())
            except queue.Empty:
                return out

    def stop(self, timeout=2.0):
        """送完排隊中的事件、再收最後一批，然後停止。"""
        self._stop.set()
        self._wake.set()
        if self._thread:
            self._thread.join(timeout)

    @property
    def connected(self):
        return self.offset is not None and not self.error

    # ── 背景執行緒 ──
    def _request(self, path, body=None):
        data = None if body is None else json.dumps(body, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(self.url + path, data=data,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=2) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _run(self, payload):
        try:
            before = self.clock()
            epoch = self._request("/api/reset", payload)["epoch"]
            self.offset = (before + self.clock()) / 2
        except (urllib.error.URLError, OSError, ValueError, KeyError) as e:
            self.error = f"連不到語音伺服器 {self.url}（{e}）"
            return
        since = 0
        while True:
            stopping = self._stop.is_set()
            try:
                while not self._outbox.empty():
                    self._request("/api/event", self._outbox.get_nowait())
                got = self._request(f"/api/events?since={since}")
                if got["epoch"] != epoch:
                    self.error = "語音伺服器被別的程式重設，這局之後的語音沒有記到"
                    return
                since = got["next"]
                for ev in got["events"]:
                    self._inbox.put({**ev, "time_s": ev["t"] + self.offset})
                self.error = ""
            except (urllib.error.URLError, OSError, ValueError, KeyError) as e:
                self.error = f"語音伺服器斷線（{e}）"
            if stopping:
                return
            self._wake.wait(POLL_S)
            self._wake.clear()
