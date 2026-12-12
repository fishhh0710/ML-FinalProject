"""SpeechModule (Ray's part): audio -> VAD -> Whisper -> card-name spotting -> events.

Timing: speech events are stamped with when the child STARTED speaking, not when Whisper finished
(~1-2 s later, more on a busy laptop). Otherwise a name said for one card arrives after the next
card is flipped and gets checked against the wrong card. Each audio chunk is pushed with the bus
time of its last sample (t_end, default = now); the segmenter reports where an utterance starts in
samples, which maps back to a bus time.
"""
from __future__ import annotations
from collections import deque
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
        self._marks: deque[tuple[int, float]] = deque()  # (samples pushed so far, bus time of the last one)
        self._samples = 0

    def reset(self) -> None:
        self.seg.reset(); self._mentions.clear(); self._marks.clear(); self._samples = 0

    # --- inputs -------------------------------------------------------
    def push_audio(self, pcm16k: np.ndarray, t_end: float | None = None) -> None:
        for t, utt in self.segment(pcm16k, t_end):
            self.handle_text(self.asr.transcribe(utt), source="mic", t=t)

    def segment(self, pcm16k: np.ndarray, t_end: float | None = None, sr: int = 16000) -> list[tuple[float, np.ndarray]]:
        """Cut audio into utterances: [(bus time the utterance started, audio)]. No ASR here, so a
        caller can run the slow transcription outside its own locks (local_speech.py does)."""
        self._samples += len(pcm16k)
        self._marks.append((self._samples, self.bus.now() if t_end is None else t_end))
        out = []
        for start, utt in self.seg.push_timed(pcm16k):
            # first chunk that contains the start sample; its last sample was at that chunk's t_end
            n_end, t = next(((n, t) for n, t in self._marks if n > start), self._marks[-1])
            out.append((t - (n_end - start) / sr, utt))
        needed = self.seg._start if self.seg._cur else self.seg._done  # earliest sample a future utterance can start at
        while len(self._marks) > 1 and self._marks[0][0] <= needed:
            self._marks.popleft()
        while len(self._marks) > 2000:  # very long utterance: keep memory bounded
            self._marks.popleft()
        return out

    def handle_text(self, text: str, source: str = "text", t: float | None = None) -> None:
        """Entry for ASR output (or typed text in the demo). t = when the speech started (default now)."""
        text = (text or "").strip()
        if not text:
            return
        t = self.bus.now() if t is None else t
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
