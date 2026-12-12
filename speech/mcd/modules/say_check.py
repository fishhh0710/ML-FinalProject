"""Checks whether the child said the name of the card that was just flipped.

Listens to `game.flip` and `speech.label` / `speech.transcript`, emits one `say.check`
event per flipped card. result:
  correct       said the flipped card's name
  wrong         said another card's name (each wrong mention is recorded; a later correct one still counts)
  unrecognized  spoke, but no card name was found (e.g. ASR heard 白馬 for 斑馬)
  no_answer     silent for the whole window

Negated mentions ("這不是檸檬") are ignored.

Timing: speech events carry the time the child STARTED speaking (SpeechModule), and a name is
checked against the card that was showing at that moment, not the latest flip. ASR finishes
~1-2 s after the child stops, often after the next card is already flipped, so a card's check stays
open for `late_s` after the next flip before it is closed as no_answer / unrecognized.
latency_s = from the flip to when the child started speaking.
"""
from __future__ import annotations
from ..events import Event
from .base import Module

DEFAULT_WINDOW_S = 10.0
DEFAULT_LATE_S = 4.0  # keep a card open this long after the next flip, for slow ASR


class SayCheck(Module):
    name = "say_check"

    def __init__(self, bus, cfg):
        super().__init__(bus, cfg)
        c = cfg.get("say_check", {})
        self.window = c.get("window_s", DEFAULT_WINDOW_S)
        self.late = c.get("late_s", DEFAULT_LATE_S)
        self.checks: list[dict] = []  # flipped cards whose check is still open, oldest first

    def on_event(self, ev: Event) -> None:
        if ev.type in ("game.start", "game.stop"):
            # the last card is dropped as before; earlier ones were only waiting for late speech
            for c in self.checks[:-1]:
                self._finish(c)
            self.checks = []
        elif ev.type == "game.flip":
            if self.checks:
                self.checks[-1]["next_t"] = ev.t
            self.checks.append({"card_id": ev.payload["card_id"], "name": ev.payload.get("name", ev.payload["card_id"]),
                                "t": ev.t, "next_t": None, "texts": [], "resolved": False})
            self.tick()
        elif ev.type == "speech.transcript":
            c = self._owner(ev.t)
            if c:
                c["texts"].append(ev.payload.get("text", ""))
        elif ev.type == "speech.label":
            c, p = self._owner(ev.t), ev.payload
            if not c or p.get("negated"):
                return
            if p["card_id"] == c["card_id"]:
                self._emit(c, "correct", ev.t, p)
                c["resolved"] = True
            else:
                self._emit(c, "wrong", ev.t, p)

    def tick(self) -> None:
        """Called every second (server / local_speech) and on every flip."""
        now = self.bus.now()
        for c in self.checks:
            if c["next_t"] is not None and now - c["next_t"] >= self.late or now - c["t"] >= self.window:
                self._finish(c)
        self.checks = [c for c in self.checks if not c["resolved"]]

    def _owner(self, t: float) -> dict | None:
        """The card showing when speech at time t started: latest flip at or before t, within the window."""
        shown = [c for c in self.checks if c["t"] <= t]
        if not shown:
            return None
        c = shown[-1]
        return c if not c["resolved"] and t - c["t"] <= self.window else None

    def _finish(self, c: dict) -> None:
        if not c["resolved"] and not c.get("wrong"):
            self._emit(c, "unrecognized" if c["texts"] else "no_answer", self.bus.now(), None)
        c["resolved"] = True

    def _emit(self, c: dict, result: str, t: float, label: dict | None) -> None:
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
