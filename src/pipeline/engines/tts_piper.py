"""Piper TTS engine using ONNX VITS model."""

import logging
import threading
from pathlib import Path
from src.pipeline.engines.base import BaseTTSEngine, TranslatedSegment, AudioPlayback

logger = logging.getLogger("pipeline")

_MODEL_DIR = Path(__file__).parent.parent.parent.parent / "models" / "piper-zh"


class PiperTTSEngine(BaseTTSEngine):
    """Piper TTS engine using local ONNX VITS model via piper library."""

    def __init__(self, model_dir: str | Path | None = None):
        self._model_dir = Path(model_dir) if model_dir else _MODEL_DIR
        self._voice = None
        self._lock = threading.Lock()

    def _ensure_loaded(self):
        if self._voice is not None:
            return

        import time
        t0 = time.monotonic()
        from piper import PiperVoice

        model_path = self._model_dir / "model.onnx"
        if not model_path.exists():
            raise FileNotFoundError(f"Piper model not found: {model_path}")

        config_path = self._model_dir / "config.json"
        self._voice = PiperVoice.load(model_path, config_path=config_path)
        logger.info("Piper: model loaded in %.1fs from %s", time.monotonic() - t0, self._model_dir)

    def synthesize(self, segment: TranslatedSegment) -> AudioPlayback:
        text = segment.translated.strip()
        if not text:
            return AudioPlayback(audio=b"", text=text)

        with self._lock:
            self._ensure_loaded()
            chunks = list(self._voice.synthesize(text))
        if not chunks:
            return AudioPlayback(audio=b"", text=text)

        audio_bytes = b""
        sample_rate = self._voice.config.sample_rate
        for chunk in chunks:
            audio_bytes += chunk.audio_int16_bytes

        return AudioPlayback(
            audio=audio_bytes,
            text=text,
            sample_rate=sample_rate,
            channels=1,
        )

    def stop(self):
        pass

    @property
    def voices(self) -> list[str]:
        return ["zh_CN-huayan-medium"]

    @property
    def is_online(self) -> bool:
        return False
