"""Tiny energy VAD that segments a 16 kHz float32 stream into utterances."""
from __future__ import annotations
import numpy as np

FRAME = 480  # 30 ms @ 16k


class UtteranceSegmenter:
    def __init__(self, rms_threshold=0.015, end_silence_s=0.7, min_speech_s=0.3, max_utterance_s=8.0, sr=16000):
        self.th, self.sr = rms_threshold, sr
        self.end_frames = int(end_silence_s * sr / FRAME)
        self.min_frames = int(min_speech_s * sr / FRAME)
        self.max_frames = int(max_utterance_s * sr / FRAME)
        self._buf = np.zeros(0, np.float32)
        self._cur: list[np.ndarray] = []
        self._sil = 0
        self._speech_frames = 0
        self._done = 0      # samples already cut into frames
        self._start = 0     # sample index where the current utterance began

    def reset(self):
        self._buf = np.zeros(0, np.float32); self._cur = []; self._sil = 0; self._speech_frames = 0
        self._done = 0; self._start = 0

    def push(self, chunk: np.ndarray) -> list[np.ndarray]:
        """Feed samples; returns finished utterances (each a float32 array)."""
        return [audio for _, audio in self.push_timed(chunk)]

    def push_timed(self, chunk: np.ndarray) -> list[tuple[int, np.ndarray]]:
        """Like push(), but each utterance comes with the index of its first sample, counted
        from the first sample ever pushed (or since reset). Lets the caller stamp an utterance
        with when the child started speaking instead of when ASR finished."""
        self._buf = np.concatenate([self._buf, chunk.astype(np.float32)])
        out = []
        while len(self._buf) >= FRAME:
            fr, self._buf = self._buf[:FRAME], self._buf[FRAME:]
            loud = float(np.sqrt(np.mean(fr ** 2))) >= self.th
            if loud:
                if not self._cur:
                    self._start = self._done
                self._cur.append(fr); self._sil = 0; self._speech_frames += 1
            elif self._cur:
                self._cur.append(fr); self._sil += 1
            self._done += FRAME
            if self._cur and (self._sil >= self.end_frames or len(self._cur) >= self.max_frames):
                if self._speech_frames >= self.min_frames:
                    out.append((self._start, np.concatenate(self._cur)))
                self._cur = []; self._sil = 0; self._speech_frames = 0
        return out
