"""情境④ 即時提示：把遊戲的翻牌、語音的牌名、手的指認餵給 NoStrategyTracker，
標記時送出 prompt。規則見 mcd/no_strategy.py，參數在 config.json 的 no_strategy。

  收：game.start {rows?, cols?}、game.flip {slot_id 或 row/col, card_id}、game.stop
      speech.label（唸出牌名）、strategy finger_pointing（指認）
  送：scenario.window {detector, window_id, score, flag, reason, ...}（每個視窗一筆）
      prompt {text, scenario: "no_strategy", reason}（標記且過了冷卻回合數才送）
"""
from __future__ import annotations

from ..events import Event
from ..no_strategy import PROMPT_TEXT, NoStrategyTracker, Params
from .base import Module


class NoStrategyPrompt(Module):
    name = "no_strategy"

    def __init__(self, bus, cfg):
        super().__init__(bus, cfg)
        c = dict(cfg.get("no_strategy", {}))
        self.text = c.pop("prompt_text", PROMPT_TEXT)
        self.cooldown = c.pop("cooldown_rounds", 4)
        self.tracker = NoStrategyTracker(Params(**c))
        self.cols = cfg.get("grid", {}).get("cols", 4)
        self.active = False
        self.last_prompt_round = None

    def on_event(self, ev: Event) -> None:
        p = ev.payload
        if ev.type == "game.start":
            self.tracker.reset()
            self.cols = p.get("cols", self.cfg.get("grid", {}).get("cols", 4))
            self.active, self.last_prompt_round = True, None
        elif not self.active:
            return
        elif ev.type == "game.flip":
            slot = p.get("slot_id") or f"S{p['row'] * self.cols + p['col'] + 1:02d}"
            self._judge(self.tracker.flip(slot, p.get("card_id", ""), ev.t))
        elif ev.type == "speech.label":
            self.tracker.say(ev.t)
        elif ev.type == "strategy" and p.get("strategy") == "finger_pointing":
            self.tracker.point(ev.t, p.get("slot_id", ""))
        elif ev.type == "game.stop":
            self._judge(self.tracker.finish(ev.t), allow_prompt=False)
            self.active = False

    def _judge(self, result: dict | None, allow_prompt: bool = True) -> None:
        if result is None:
            return
        self.bus.emit(self.name, "scenario.window", {"detector": "no_strategy", **result})
        cooled = (self.last_prompt_round is None
                  or result["end_round"] - self.last_prompt_round >= self.cooldown)
        if allow_prompt and result["flag"] == 1 and cooled:
            self.last_prompt_round = result["end_round"]
            self.bus.emit(self.name, "prompt",
                          {"text": self.text, "scenario": "no_strategy", "reason": result["reason"]})
