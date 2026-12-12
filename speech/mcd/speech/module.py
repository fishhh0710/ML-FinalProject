"""SpeechModule (Ray's part): audio -> VAD -> Whisper -> card-name spotting -> events."""
from __future__ import annotations
import numpy as np
from ..events import EventBus
from .matcher import CardNameMatcher
from .judge import judge
from .transcriber import Transcriber
from .vad import UtteranceSegmenter


class SpeechModule:
    name = "speech"

    def __init__(self, bus: EventBus, cfg: dict, cards: list[dict], transcriber: Transcriber):
        self.bus, self.cards, self.asr = bus, cards, transcriber
        sc = cfg["speech"]
        self.seg = UtteranceSegmenter(**sc["vad"])
        self.matcher = CardNameMatcher(cards, sc["match"]["fuzzy_threshold"])
        self.window = sc["match"]["rehearsal_window_s"]
        self._mentions: list[tuple[float, str]] = []  # (t, card_id)

    # --- inputs -------------------------------------------------------
    def push_audio(self, pcm16k: np.ndarray) -> None:
        for utt in self.seg.push(pcm16k):
            self.handle_text(self.asr.transcribe(utt), source="mic")

    def handle_text(self, text: str, source: str = "text") -> None:
        """Entry for ASR output (or typed text in the demo)."""
        text = (text or "").strip()
        if not text:
            return
        t = self.bus.now()
        self.bus.emit(self.name, "speech.transcript", {"text": text, "final": True, "source": source}, t=t)
        for j in judge(text, self.matcher.find(text)):
            self._mentions = [(tt, c) for tt, c in self._mentions if t - tt <= self.window]
            repeated = any(c == j.card_id for _, c in self._mentions)
            self._mentions.append((t, j.card_id))
            self.bus.emit(self.name, "speech.label",
                          {"label": j.label, "card_id": j.card_id, "negated": j.negated, "question": j.question,
                           "rhetorical": j.rhetorical, "heard": j.heard, "score": round(j.score, 2), "text": text}, t=t)
            if repeated:
                self.bus.emit_strategy(self.name, "verbal_naming", min(1.0, 0.7 + 0.3 * j.score),
                                       f"repeated '{j.label}' within {self.window:.0f}s (rehearsal)")
            else:
                self.bus.emit_strategy(self.name, "verbal_naming", 0.5 + 0.3 * j.score, f"said '{j.label}'")
