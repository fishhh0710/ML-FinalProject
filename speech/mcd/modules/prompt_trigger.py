"""Stand-in for 陳柏余's prompt trigger: if no strategy for N seconds during a game -> prompt."""
from __future__ import annotations
from ..events import Event
from .base import Module


class PromptTrigger(Module):
    name = "prompt"

    def __init__(self, bus, cfg):
        super().__init__(bus, cfg)
        self.idle = cfg["session"]["prompt_idle_seconds"]
        self.text = cfg["session"]["prompt_text"]
        self.active = False
        self.last_activity = 0.0

    def on_event(self, ev: Event) -> None:
        if ev.type == "game.start":
            self.active, self.last_activity = True, ev.t
        elif ev.type == "game.stop":
            self.active = False
        elif ev.type == "strategy":
            self.last_activity = ev.t

    def tick(self) -> None:
        """Call periodically (server does it every second)."""
        now = self.bus.now()
        if self.active and now - self.last_activity >= self.idle:
            self.last_activity = now
            self.bus.emit(self.name, "prompt", {"text": self.text})
