"""Shared event contract. Every teammate's module only needs this file.

Event = {t, module, type, payload}
  t       seconds since session start (float)
  module  who emitted it ("speech", "hand", "head", "flip_order", "game", "prompt", ...)
  type    see EVENT TYPES below
  payload free-form dict

EVENT TYPES (contract between modules)
  game.flip        {card_id, name, row, col}                      <- game / flip logger
  game.start|stop  {}
  speech.transcript{text, final: bool}                            <- speech
  strategy         {strategy, confidence, evidence}               <- any detector
        strategy in STRATEGIES below
  prompt           {text}                                          <- prompt trigger
"""
from __future__ import annotations
import time
from dataclasses import dataclass, field, asdict
from typing import Any, Callable

STRATEGIES = ("finger_pointing", "verbal_naming", "repeated_looking", "systematic_flip_order")


@dataclass
class Event:
    t: float
    module: str
    type: str
    payload: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


class EventBus:
    """Synchronous in-process pub/sub. Subscribers must be quick and must not raise."""

    def __init__(self, clock: Callable[[], float] = time.monotonic):
        self._clock = clock
        self._t0 = clock()
        self._subs: list[Callable[[Event], None]] = []
        self.history: list[Event] = []

    def now(self) -> float:
        return self._clock() - self._t0

    def reset(self) -> None:
        self._t0 = self._clock()
        self.history.clear()

    def subscribe(self, fn: Callable[[Event], None]) -> None:
        self._subs.append(fn)

    def emit(self, module: str, type: str, payload: dict | None = None, t: float | None = None) -> Event:
        ev = Event(self.now() if t is None else t, module, type, payload or {})
        self.history.append(ev)
        for fn in list(self._subs):
            try:
                fn(ev)
            except Exception as e:  # a broken plugin must not kill the demo
                print(f"[bus] subscriber {fn!r} failed on {ev.type}: {e!r}")
        return ev

    def emit_strategy(self, module: str, strategy: str, confidence: float, evidence: str = "") -> Event:
        assert strategy in STRATEGIES, f"unknown strategy {strategy}"
        return self.emit(module, "strategy", {"strategy": strategy, "confidence": round(confidence, 2), "evidence": evidence})
