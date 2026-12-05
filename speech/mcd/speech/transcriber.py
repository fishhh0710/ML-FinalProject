from __future__ import annotations
import numpy as np
from typing import Protocol

# Whisper often hallucinates these on near-silence (esp. zh). Drop them.
HALLUCINATIONS = ("謝謝觀看", "谢谢观看", "請不吝點贊", "订阅", "訂閱", "字幕", "感謝收看", "谢谢大家", "謝謝大家", "Thank you")


class Transcriber(Protocol):
    def transcribe(self, audio: np.ndarray, sr: int = 16000) -> str: ...


class FasterWhisperTranscriber:
    """audio: mono float32 in [-1,1] at 16 kHz. Model downloads on first use."""

    def __init__(self, model_size="base", device="cpu", compute_type="int8", language="zh", bias_prompt: str | None = None):
        from faster_whisper import WhisperModel
        self.model = WhisperModel(model_size, device=device, compute_type=compute_type)
        self.language = language
        self.bias_prompt = bias_prompt

    def transcribe(self, audio: np.ndarray, sr: int = 16000) -> str:
        assert sr == 16000
        segs, _ = self.model.transcribe(
            audio.astype(np.float32), language=self.language, beam_size=1,
            initial_prompt=self.bias_prompt, vad_filter=False,
            condition_on_previous_text=False, temperature=0.0, without_timestamps=True)
        parts = []
        for s in segs:
            if s.no_speech_prob > 0.6 or s.avg_logprob < -1.2:
                continue
            parts.append(s.text.strip())
        text = "".join(parts).strip()
        if any(h in text for h in HALLUCINATIONS) or (self.bias_prompt and text == self.bias_prompt.strip()):
            return ""
        return text


class MockTranscriber:
    """Returns queued texts in order (or '' when empty). For tests / no-model demos."""

    def __init__(self, script: list[str] | None = None):
        self.script = list(script or [])
        self.calls = 0

    def transcribe(self, audio: np.ndarray, sr: int = 16000) -> str:
        self.calls += 1
        return self.script.pop(0) if self.script else ""
