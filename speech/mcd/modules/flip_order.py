"""Stand-in for 吳軍皞's flip-order analysis (simple, replaceable).
Detects row-by-row / column-by-column sweeps in the last 4 flips."""
from __future__ import annotations
from ..events import Event
from .base import Module


class FlipOrderDetector(Module):
    name = "flip_order"

    def __init__(self, bus, cfg):
        super().__init__(bus, cfg)
        self.flips: list[tuple[int, int]] = []

    def on_event(self, ev: Event) -> None:
        if ev.type == "game.start":
            self.flips.clear()
        if ev.type != "game.flip":
            return
        self.flips.append((ev.payload["row"], ev.payload["col"]))
        last = self.flips[-4:]
        if len(last) < 4:
            return
        rows, cols = [p[0] for p in last], [p[1] for p in last]
        row_sweep = len(set(rows)) == 1 and all(b - a == 1 for a, b in zip(cols, cols[1:]))
        col_sweep = len(set(cols)) == 1 and all(b - a == 1 for a, b in zip(rows, rows[1:]))
        if row_sweep or col_sweep:
            self.bus.emit_strategy(self.name, "systematic_flip_order", 0.8,
                                   "row sweep" if row_sweep else "column sweep")
            self.flips.clear()
