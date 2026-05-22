import logging
import os
from collections.abc import Iterator

import numpy as np
import sherpa_onnx

from src.pipeline.engines.base import BaseASREngine, SpeechSegment, TextSegment

logger = logging.getLogger("pipeline")

_MODEL_ALIASES_EN = {
    "tiny": "sherpa-onnx-whisper-tiny.en",
    "base": "sherpa-onnx-whisper-base.en",
    "small": "sherpa-onnx-whisper-small.en",
    "medium": "sherpa-onnx-whisper-medium.en",
    "distil-small": "sherpa-onnx-whisper-distil-small.en",
    "distil-medium": "sherpa-onnx-whisper-distil-medium.en",
}

# Multilingual models (99 langs, auto-detect). distil-* are English-only.
_MODEL_ALIASES_MULTI = {
    "tiny": "sherpa-onnx-whisper-tiny",
    "base": "sherpa-onnx-whisper-base",
    "small": "sherpa-onnx-whisper-small",
    "medium": "sherpa-onnx-whisper-medium",
    "large": "sherpa-onnx-whisper-large-v3",
}


class SherpaOnnxEngine(BaseASREngine):
    """Local Whisper ASR via sherpa-onnx with ONNX Runtime.

    Supports INT8 quantized models for faster inference.
    """

    def __init__(self, model_size: str = "distil-small",
                 language: str | None = None,
                 model_dir: str = "models"):
        self._model_size = model_size
        self._language = language
        self._model_dir = model_dir
        self._recognizer: sherpa_onnx.OfflineRecognizer | None = None
        self._loaded = False

    def _ensure_loaded(self):
        if self._loaded:
            return

        # .en models are English-only. For auto-detect or any non-English
        # language (ja/ko/zh/etc.), use the multilingual model.
        need_multilingual = self._language != "en"
        if need_multilingual:
            alias = _MODEL_ALIASES_MULTI.get(self._model_size)
            if alias is None:
                # distil-* models don't have multilingual variants, fall back to small
                logger.info("sherpa-onnx: no multilingual %s, falling back to small", self._model_size)
                alias = _MODEL_ALIASES_MULTI["small"]
        else:
            alias = _MODEL_ALIASES_EN.get(self._model_size)
            if alias is None:
                # No .en variant for this size (e.g., "large"), use multilingual
                alias = _MODEL_ALIASES_MULTI.get(self._model_size, self._model_size)

        model_path = os.path.join(self._model_dir, alias)

        # Resolve token/filename prefix: strip "sherpa-onnx-whisper-" then optionally ".en"
        _prefix = alias.removeprefix("sherpa-onnx-whisper-")

        tokens_path = os.path.join(model_path, f"{_prefix}-tokens.txt")
        encoder_path = os.path.join(model_path, f"{_prefix}-encoder.int8.onnx")
        decoder_path = os.path.join(model_path, f"{_prefix}-decoder.int8.onnx")

        # Fallback to FP32 if INT8 not available
        if not os.path.isfile(encoder_path):
            encoder_path = os.path.join(model_path, f"{_prefix}-encoder.onnx")
        if not os.path.isfile(decoder_path):
            decoder_path = os.path.join(model_path, f"{_prefix}-decoder.onnx")

        # Auto-detect tokens file
        candidates = [f for f in os.listdir(model_path) if f.endswith("-tokens.txt")] if os.path.isdir(model_path) else []
        if not os.path.isfile(tokens_path):
            if candidates:
                tokens_path = os.path.join(model_path, candidates[0])

        # Pass None for auto language detection (multilingual models only)
        lang = self._language
        logger.info("sherpa-onnx: loading encoder=%s decoder=%s tokens=%s lang=%s multilingual=%s",
                    os.path.basename(encoder_path), os.path.basename(decoder_path),
                    os.path.basename(tokens_path), lang or "auto", need_multilingual)

        self._recognizer = sherpa_onnx.OfflineRecognizer.from_whisper(
            encoder=encoder_path,
            decoder=decoder_path,
            tokens=tokens_path,
            language=lang or "",
            task="transcribe",
            num_threads=4,
            provider="cpu",
        )
        self._loaded = True
        logger.info("sherpa-onnx: model ready (%s)", self._model_size)

    def recognize(self, segment: SpeechSegment) -> TextSegment:
        self._ensure_loaded()

        audio_np = np.frombuffer(segment.audio, dtype=np.float32)
        if len(audio_np) == 0:
            return TextSegment(text="", lang="auto",
                               start_time=segment.start_time,
                               end_time=segment.end_time, confidence=0.0)

        stream = self._recognizer.create_stream()
        stream.accept_waveform(16000, audio_np)
        self._recognizer.decode_stream(stream)

        text = stream.result.text.strip()

        # sherpa-onnx Whisper may emit <|nospeech|> or similar tokens
        if text and text.startswith("<|") and text.endswith("|>"):
            text = ""

        # sherpa-onnx returns detected language in stream.result when using
        # multilingual models; fall back to configured language or "auto"
        detected_lang = getattr(stream.result, "lang", None) or self._language or "auto"
        return TextSegment(
            text=text,
            lang=detected_lang,
            start_time=segment.start_time,
            end_time=segment.end_time,
            confidence=0.9 if text else 0.0,
        )

    def recognize_stream(self, segments: Iterator[SpeechSegment]) -> Iterator[TextSegment]:
        for seg in segments:
            yield self.recognize(seg)

    @property
    def supported_languages(self) -> list[str]:
        if self._language is None:
            return ["auto"]  # multilingual model, 99+ languages
        return [self._language]

    @property
    def is_online(self) -> bool:
        return False
