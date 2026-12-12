"""Plugin contract for teammates.

class MyModule(Module):
    name = "hand"
    def start(self): self.bus.subscribe(self.on_event)   # optional
    ...  self.bus.emit("hand", "strategy", {...})        # or bus.emit_strategy(...)

Register it by adding "package.module:ClassName" to config.json -> "modules".
Constructor receives (bus, cfg). No other coupling to this repo is needed.
"""
from __future__ import annotations
from ..events import EventBus, Event


class Module:
    name = "module"

    def __init__(self, bus: EventBus, cfg: dict):
        self.bus, self.cfg = bus, cfg

    def start(self) -> None:
        self.bus.subscribe(self.on_event)

    def on_event(self, ev: Event) -> None:  # override
        pass
