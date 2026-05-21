import os
from collections.abc import Iterator

# 国内镜像源，用于下载/缓存 faster-whisper 模型
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import numpy as np
from faster_whisper import WhisperModel
from src.pipeline.engines.base import BaseASREngine, SpeechSegment, TextSegment


class FasterWhisperEngine(BaseASREngine):
    def __init__(self, model_size: str = "medium", device: str = "auto",
                 compute_type: str = "int8", language: str | None = None):
        self._model = WhisperModel(model_size, device=device, compute_type=compute_type)
        self._language = language  # None = auto-detect

    def recognize(self, segment: SpeechSegment) -> TextSegment:
        audio_np = np.frombuffer(segment.audio, dtype=np.float32)
        transcribe_opts = {
            "beam_size": 5,
            "vad_filter": True,
            "vad_parameters": {
                "threshold": 0.5,
                "min_speech_duration_ms": 250,
                "min_silence_duration_ms": 100,
                "speech_pad_ms": 400,
            },
        }
        if self._language:
            transcribe_opts["language"] = self._language
        segments, info = self._model.transcribe(audio_np, **transcribe_opts)

        # Filter out non-speech segments to avoid garbled TTS output
        texts = []
        for s in segments:
            if s.no_speech_prob < 0.6:
                texts.append(s.text)
        text = " ".join(texts).strip()

        return TextSegment(
            text=text,
            lang=info.language,
            start_time=segment.start_time,
            end_time=segment.end_time,
            confidence=info.language_probability,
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
