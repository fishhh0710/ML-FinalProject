"""內建語音：不用另外開語音伺服器和網頁，遊戲自己開麥克風、自己跑 Whisper。

模擬遊戲（sim_game/app.py）和實體版（hand_tracking.py --speech）共用。
用的是 speech/ 裡同一套程式（mcd.events.EventBus、SpeechModule、config.json 的 modules），
只是不經過 FastAPI：翻牌、指認直接丟進匯流排，聽到的牌名、情境④ 的判斷和提示直接從匯流排拿。
LocalSpeech 和 speech_link.SpeechLink 介面相同（start / send / drain / stop / connected /
error / offset），遊戲不用管是哪一種。

背景執行緒：
  listen  載入 Whisper（同一個程式只載一次）→ 開麥克風 → 切句 → 辨識 → 送進匯流排
  tick    每秒呼叫模組的 tick()（和伺服器一樣）
匯流排的時間 t 從 start() 那一刻起算；time_s = t + offset，和 timeline.csv 同一個時間軸。

需要 faster-whisper 和 sounddevice（根目錄 requirements.txt）。Whisper 模型第一次會下載
（base 約 150MB，存在 Hugging Face 快取，和語音伺服器共用）。
"""
import importlib
import json
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
SPEECH_DIR = ROOT / "speech"
if str(SPEECH_DIR) not in sys.path:
    sys.path.insert(0, str(SPEECH_DIR))

from mcd.events import EventBus  # noqa: E402
from mcd.speech.module import SpeechModule  # noqa: E402

SR = 16000  # Whisper 和切句都用 16 kHz 單聲道 float32
TICK_S = 1.0
_models = {}
_models_lock = threading.Lock()


def load_config():
    return json.loads((SPEECH_DIR / "config.json").read_text(encoding="utf-8"))


def load_class(path):
    module, name = path.split(":")
    return getattr(importlib.import_module(module), name)


def whisper(cfg):
    """依 config.json 的 speech 設定載入 Whisper；同一組設定在同一個程式只載一次。"""
    sc = cfg["speech"]
    bias = "、".join(c["name"] for c in cfg["cards"]) if sc.get("bias_with_card_names") else None
    key = (sc["model_size"], sc["device"], sc["compute_type"], sc["language"], bias,
           sc.get("cpu_threads", 0))
    with _models_lock:
        if key not in _models:
            from mcd.speech.transcriber import FasterWhisperTranscriber
            _models[key] = FasterWhisperTranscriber(*key)
        return _models[key]


def preload(cfg=None):
    """背景先載入 Whisper（例如開始畫面勾選語音時），開局就不用等。"""
    def run():
        try:
            whisper(cfg or load_config())
        except Exception:  # 開局時會再載一次並顯示錯誤
            pass
    threading.Thread(target=run, daemon=True).start()


def resample(pcm, rate):
    """線性內插重取樣到 16 kHz（麥克風不支援 16 kHz 時用）。"""
    if rate == SR or len(pcm) == 0:
        return pcm.astype(np.float32)
    n = max(1, round(len(pcm) * SR / rate))
    x = np.linspace(0, len(pcm) - 1, n)
    return np.interp(x, np.arange(len(pcm)), pcm).astype(np.float32)


class Microphone:
    """預設麥克風 → on_audio(16 kHz float32 片段)。在 sounddevice 的回呼執行緒呼叫。"""

    def __init__(self, on_audio, device=None):
        self.on_audio, self.device = on_audio, device
        self.stream, self.rate = None, SR

    def start(self):
        import sounddevice as sd
        try:
            self.stream = self._open(sd, SR)
        except Exception:  # 有些裝置不支援 16 kHz：用它的預設取樣率再自己轉
            rate = int(sd.query_devices(self.device, "input")["default_samplerate"])
            self.stream = self._open(sd, rate)
        self.stream.start()

    def _open(self, sd, rate):
        self.rate = rate
        return sd.InputStream(samplerate=rate, channels=1, dtype="float32",
                              blocksize=rate // 10, device=self.device, callback=self._callback)

    def _callback(self, indata, frames, time_info, status):
        self.on_audio(resample(indata[:, 0].copy(), self.rate))

    def stop(self):
        if self.stream is not None:
            self.stream.stop()
            self.stream.close()
            self.stream = None


class LocalSpeech:
    def __init__(self, clock=time.perf_counter, *, cfg=None, transcriber=None, microphone=True):
        """transcriber：測試用（例如 MockTranscriber）；None = 依 config 載 Whisper。
        microphone=False：不開麥克風，用 push_audio() 自己餵聲音（測試、播錄音檔）。"""
        self.clock = clock
        self.cfg = cfg or load_config()
        self._transcriber = transcriber
        self._use_mic = microphone
        self.offset = None  # 遊戲時間 − 匯流排時間；start() 後才有
        self.error = ""
        self.listening = False  # 模型載好、麥克風開了
        # 給畫面顯示用（背景執行緒寫、畫面只讀）
        self.level = 0.0  # 最近一段聲音的音量（RMS）
        self.hearing = False  # 正在收一句話（切句器判斷有人在說話）
        self.transcribing = False  # 一句話收完，Whisper 辨識中
        # 遊戲的時鐘可能要到 start() 才準備好（sim_game 的 t0 在建好畫面後才設），之前一律回 0
        self._clock_ready = False
        self.bus = EventBus(clock=lambda: self.clock() if self._clock_ready else 0.0)
        self.speech = SpeechModule(self.bus, self.cfg, self.cfg["cards"], transcriber)
        self.threshold = self.speech.seg.th  # 音量超過這個才算在說話
        self.plugins = []
        self._lock = threading.RLock()  # 匯流排只能同時一個執行緒用
        self._inbox = queue.Queue()
        self._audio = queue.Queue()
        self._stop = threading.Event()
        self._threads = []

    # ── 給遊戲用（和 SpeechLink 相同）──
    def start(self, game_start_payload):
        with self._lock:
            self.plugins = [load_class(p)(self.bus, self.cfg) for p in self.cfg["modules"]]
            for plugin in self.plugins:
                plugin.start()
            self.bus.subscribe(self._collect)
            self._clock_ready = True
            self.bus.reset()
            self.offset = self.clock() - self.bus.now()
            self.bus.emit("game", "game.start", game_start_payload or {})
        for target in (self._listen, self._tick):
            thread = threading.Thread(target=target, daemon=True)
            thread.start()
            self._threads.append(thread)

    def send(self, module, type_, payload):
        with self._lock:
            self.bus.emit(module, type_, payload)

    def drain(self):
        out = []
        while True:
            try:
                out.append(self._inbox.get_nowait())
            except queue.Empty:
                return out

    def stop(self, timeout=2.0):
        self._stop.set()
        for thread in self._threads:
            thread.join(timeout)

    @property
    def connected(self):
        return self.offset is not None and not self.error

    @property
    def loading(self):
        return self.connected and not self.listening and not self._stop.is_set()

    def push_audio(self, pcm):
        """餵一段 16 kHz float32 聲音（麥克風也是走這裡）。收到的當下記時間（這段最後一個樣本的
        匯流排時間），辨識完的句子才能標成「開始說話的時間」，不會被 Whisper 的延遲拖到下一張牌。"""
        pcm = np.asarray(pcm, dtype=np.float32)
        if len(pcm):
            self.level = float(np.sqrt(np.mean(pcm ** 2)))
        self._audio.put((pcm, self.bus.now()))

    # ── 背景執行緒 ──
    def _collect(self, ev):
        self._inbox.put({**ev.to_dict(), "time_s": ev.t + self.offset})

    def _listen(self):
        try:
            if self.speech.asr is None:
                self.speech.asr = whisper(self.cfg)
        except Exception as e:
            self.error = f"語音模型載入失敗（{e}）"
            return
        mic = None
        if self._use_mic:
            try:
                mic = Microphone(self.push_audio)
                mic.start()
            except Exception as e:
                self.error = f"打不開麥克風（{e}）"
                return
        self.listening = True
        try:
            while not self._stop.is_set():
                try:
                    pcm, t_end = self._audio.get(timeout=0.2)
                except queue.Empty:
                    continue
                utterances = self.speech.segment(pcm, t_end)
                self.hearing = bool(self.speech.seg._cur)
                for t_start, utterance in utterances:
                    self.transcribing = True
                    try:
                        text = self.speech.asr.transcribe(utterance)  # 慢，不鎖匯流排
                    finally:
                        self.transcribing = False
                    with self._lock:
                        self.speech.handle_text(text, source="mic", t=t_start)
        except Exception as e:
            self.error = f"語音辨識出錯（{e}）"
        finally:
            self.listening = False
            if mic is not None:
                mic.stop()

    def _tick(self):
        while not self._stop.wait(TICK_S):
            with self._lock:
                for plugin in self.plugins:
                    if hasattr(plugin, "tick"):
                        plugin.tick()


def open_speech(url=None, clock=time.perf_counter):
    """url 有給 → 連另外開的語音伺服器（SpeechLink）；沒給 → 內建語音（LocalSpeech）。"""
    if url:
        from speech_link import SpeechLink
        return SpeechLink(url, clock=clock)
    return LocalSpeech(clock)
