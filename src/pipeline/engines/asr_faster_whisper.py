from collections.abc import Iterator

import numpy as np
from faster_whisper import WhisperModel
from src.pipeline.engines.base import BaseASREngine, SpeechSegment, TextSegment


class FasterWhisperEngine(BaseASREngine):
    def __init__(self, model_size: str = "medium", device: str = "auto", compute_type: str = "int8"):
        self._model = WhisperModel(model_size, device=device, compute_type=compute_type)

    def recognize(self, segment: SpeechSegment) -> TextSegment:
        audio_np = np.frombuffer(segment.audio, dtype=np.float32)
        segments, info = self._model.transcribe(audio_np, beam_size=5)
        text = " ".join(s.text for s in segments)
        return TextSegment(
            text=text.strip(),
            lang=info.language,
            start_time=segment.start_time,
            end_time=segment.end_time,
            confidence=info.avg_log_prob,
        )

    def recognize_stream(self, segments: Iterator[SpeechSegment]) -> Iterator[TextSegment]:
        for seg in segments:
            yield self.recognize(seg)

    @property
    def supported_languages(self) -> list[str]:
        return ["en", "zh", "ja", "ko", "fr", "de", "es", "ru", "pt", "ar"]

    @property
    def is_online(self) -> bool:
        return False
