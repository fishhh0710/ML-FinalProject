"""實體版（hand_tracking.py）的即時提示與語音接線。

hand_tracking.py 每寫一列 timeline.csv（翻牌、手指停留），TimelineTap 就把同一列交給 LiveSession：
  - 餵 live_prompts.LivePrompter，判斷情境①②③（和離線 training/build_dataset.py 同一套回合規則）
  - --speech 時送到語音模組（內建 local_speech，或 --speech-url 的語音伺服器）：
    flip_up → game.flip、point_start → strategy finger_pointing
每一影格呼叫 poll(frame)：收語音模組的事件（唸出的牌名記下來、交給 LivePrompter 判斷情境④），
並在回合完成約 3 秒後決定要不要提示（四個情境一起比優先順序）。
提示寫回 timeline.csv（event = prompt_<情境>），並交給 on_prompt 顯示在遊戲面板。

順序：建立 LiveSession → 用 TimelineTap 建 EventTimeline → 設 emit → 時間原點定好後 start_speech(clock)。

所有方法都在 hand_tracking 的影像執行緒（持有 state_lock 時）呼叫，不另開鎖。
"""
from __future__ import annotations

import json
from pathlib import Path

from live_prompts import LivePrompter
from local_speech import open_speech
from speech_link import write_speech_csv

ROOT = Path(__file__).resolve().parent
TIMELINE_HEADER = "frame"


def card_names():
    """語音伺服器的牌名表（speech/config.json）：kind → 中文名。"""
    try:
        cfg = json.loads((ROOT / "speech/config.json").read_text(encoding="utf-8"))
        return {c["id"]: c["name"] for c in cfg.get("cards", [])}
    except (OSError, ValueError, KeyError):
        return {}


def kind_of(card_id):
    return card_id.rsplit("_", 1)[0] if "_" in card_id else card_id


class TimelineTap:
    """包住 csv.writer：照常寫檔，並把每一列交給 on_row（表頭不給）。"""

    def __init__(self, writer, on_row):
        self.writer, self.on_row = writer, on_row

    def writerow(self, row):
        self.writer.writerow(row)
        if row and row[0] != TIMELINE_HEADER:
            self.on_row(row)


class LiveSession:
    def __init__(self, rows, cols, *, prompts=True, speech=False, speech_url=None,
                 repeat_model=None, on_prompt=None, emit=None, log=print):
        """on_prompt(prompt)：顯示提示；emit(frame, ms, event, evidence)：寫一列到 timeline。"""
        self.rows, self.cols = int(rows), int(cols)
        kwargs = {"repeat_model": repeat_model} if repeat_model else {}
        self.prompter = (LivePrompter(rows, cols, source="camera", speech=speech, **kwargs)
                         if prompts else None)
        self.clock = None  # start_speech() 後才有；用來在回合完成後等語音再決定提示
        self.on_prompt, self.emit, self.log = on_prompt, emit, log
        self.names = card_names()
        self.speech, self.speech_url = speech, speech_url
        self.link = None
        self.speech_log = []
        self.last_heard = ""
        self.frame = 0  # 最近一列 timeline 的影格，提示事件沿用
        if self.prompter and self.prompter.disabled:
            for scenario, why in self.prompter.disabled.items():
                self.log(f"[prompt {scenario}] 停用：{why}")

    def start_speech(self, clock):
        """clock() = 和 timeline time_s 同一時間軸的秒數。"""
        self.clock = clock
        if self.speech:  # speech_url 沒給 = 內建語音（麥克風 + Whisper）；有給 = 連語音伺服器
            self.link = open_speech(self.speech_url, clock=clock)
            self.link.start({"rows": self.rows, "cols": self.cols, "source": "camera"})

    # ── timeline 的每一列 ──
    def on_row(self, row):
        frame, time_s, event, slot, card, hand_id, _, _, _, duration, _ = row
        if event.startswith("prompt_"):
            return
        self.frame = frame
        if self.prompter:
            for prompt in self.prompter.add(event, slot, card, float(time_s), hand_id=hand_id,
                                            duration_s=duration or None):
                self._fire(prompt)
        if not self.link or not slot:
            return
        if event == "flip_up":
            index = int(slot[1:]) - 1
            kind = kind_of(card)
            self.link.send("game", "game.flip", {
                "slot_id": slot, "card_id": kind, "name": self.names.get(kind, kind),
                "row": index // self.cols, "col": index % self.cols})
        elif event == "point_start":
            self.link.send("camera_hand", "strategy", {
                "strategy": "finger_pointing", "confidence": 1.0,
                "evidence": f"fingertip dwell on {slot}", "slot_id": slot})

    # ── 每一影格 ──
    def poll(self, frame=None):
        if frame is not None:
            self.frame = frame
        if self.link:
            self._drain_speech()
        if self.prompter and self.clock:  # 回合完成後等語音一下，再決定要不要提示
            for prompt in self.prompter.poll(self.clock()):
                self._fire(prompt)

    def _drain_speech(self):
        for ev in self.link.drain():
            if ev["type"].startswith("game.") or ev["module"] == "camera_hand":
                continue  # 自己送出去的，timeline.csv 已經有
            self.speech_log.append(ev)
            if ev["type"] == "speech.label":
                self.last_heard = ev["payload"].get("label", "")
                self.log(f"[語音] 聽到「{self.last_heard}」 t={ev['time_s']:.2f}s")
                if self.prompter:  # 情境④ 在 LivePrompter 判斷（時間 = 開始說話）
                    self.prompter.said(ev["time_s"])

    @property
    def speech_status(self):
        if not self.link:
            return ""
        if self.link.error:
            return "speech: " + self.link.error
        if getattr(self.link, "loading", False):
            return "speech: loading model"
        if self.link.connected:
            return "speech: connected" + (f" / heard {self.last_heard}" if self.last_heard else "")
        return "speech: connecting"

    def _fire(self, prompt):
        score = "" if prompt.score is None else f"score={prompt.score:.3f};"
        if self.emit:
            self.emit(self.frame, round(prompt.time_s * 1000), f"prompt_{prompt.scenario}",
                      score + prompt.reason)
        if self.on_prompt:
            self.on_prompt(prompt)
        self.log(f"[prompt {prompt.scenario}] t={prompt.time_s:.2f}s 第 {prompt.round_id} 回合"
                 f"（{prompt.reason}）：{prompt.text}")

    # ── 結束 ──
    def close(self, speech_path=None):
        """送 game.stop、收最後一批事件；有連上語音伺服器就寫 speech.csv，回傳路徑。"""
        if not self.link:
            return None
        self.link.send("game", "game.stop", {})
        self.link.stop()
        self.poll()
        if self.link.offset is None or speech_path is None:
            return None
        write_speech_csv(speech_path, self.speech_log)
        return speech_path


def speech_csv_path(timeline_path):
    """timeline.csv 旁邊放 speech.csv（build_dataset 會讀）；其他檔名用 <名稱>_speech.csv。"""
    timeline_path = Path(timeline_path)
    if timeline_path.name == "timeline.csv":
        return timeline_path.with_name("speech.csv")
    return timeline_path.with_name(timeline_path.stem + "_speech.csv")
