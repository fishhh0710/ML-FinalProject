"""Checks whether the child said the name of the card that was just flipped.

Listens to `game.flip` and `speech.label` / `speech.transcript`, emits one `say.check`
event per flipped card. result:
  correct       said the flipped card's name
  wrong         said another card's name (each wrong mention is recorded; a later correct one still counts)
  unrecognized  spoke, but no card name was found (e.g. ASR heard 白馬 for 斑馬)
  no_answer     silent for the whole window

Negated mentions ("這不是檸檬") are ignored. Time is the ASR result time, so it lags
the moment the child started speaking by the utterance length plus ASR time.
"""
from __future__ import annotations
from ..events import Event
from .base import Module

DEFAULT_WINDOW_S = 10.0


class SayCheck(Module):
    name = "say_check"

    def __init__(self, bus, cfg):
        super().__init__(bus, cfg)
        self.window = cfg.get("say_check", {}).get("window_s", DEFAULT_WINDOW_S)
        self.cur: dict | None = None

    def on_event(self, ev: Event) -> None:
        if ev.type in ("game.start", "game.stop"):
            self.cur = None
        elif ev.type == "game.flip":
            self._finish_pending()
            self.cur = {"card_id": ev.payload["card_id"], "name": ev.payload.get("name", ev.payload["card_id"]),
                        "t": ev.t, "texts": [], "resolved": False}
        elif ev.type == "speech.transcript" and self._active(ev.t):
            self.cur["texts"].append(ev.payload.get("text", ""))
        elif ev.type == "speech.label" and self._active(ev.t):
            p = ev.payload
            if p.get("negated"):
                return
            if p["card_id"] == self.cur["card_id"]:
                self._emit("correct", ev.t, p)
                self.cur["resolved"] = True
            else:
                self._emit("wrong", ev.t, p)

    def tick(self) -> None:
        """Called every second by the server."""
        if self.cur and not self.cur["resolved"] and self.bus.now() - self.cur["t"] >= self.window:
            self._finish_pending()

    def _active(self, t: float) -> bool:
        return bool(self.cur) and not self.cur["resolved"] and t - self.cur["t"] <= self.window

    def _finish_pending(self) -> None:
        c = self.cur
        if c and not c["resolved"] and not c.get("wrong"):
            self._emit("unrecognized" if c["texts"] else "no_answer", self.bus.now(), None)
        if c:
            c["resolved"] = True

    def _emit(self, result: str, t: float, label: dict | None) -> None:
        c = self.cur
        if result == "wrong":
            c["wrong"] = True
        self.bus.emit(self.name, "say.check", {
            "result": result,
            "expected_card_id": c["card_id"], "expected_name": c["name"], "flip_t": round(c["t"], 2),
            "heard_card_id": label["card_id"] if label else "",
            "heard_name": label["label"] if label else "",
            "heard_text": label["text"] if label else " / ".join(c["texts"]),
            "latency_s": round(t - c["t"], 2),
        }, t=t)
