import os
import tempfile
import threading
import pyttsx3
from src.pipeline.engines.base import BaseTTSEngine, TranslatedSegment, AudioPlayback


class Pyttsx3Engine(BaseTTSEngine):
    def __init__(self):
        self._rate = 180
        self._lock = threading.Lock()
        self._engine = None

    def _ensure_loaded(self):
        if self._engine is None:
            self._engine = pyttsx3.init()
            self._engine.setProperty("rate", self._rate)

    def synthesize(self, segment: TranslatedSegment) -> AudioPlayback:
        fd, temp_path = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        try:
            with self._lock:
                self._ensure_loaded()
                self._engine.save_to_file(segment.translated, temp_path)
                self._engine.runAndWait()
            with open(temp_path, "rb") as f:
                audio_data = f.read()
        finally:
            try:
                os.unlink(temp_path)
            except OSError:
                pass
        return AudioPlayback(audio=audio_data, text=segment.translated)

    def stop(self):
        with self._lock:
            if self._engine:
                self._engine.stop()

    @property
    def voices(self) -> list[str]:
        with self._lock:
            self._ensure_loaded()
            return [v.name for v in self._engine.getProperty("voices")]

    @property
    def is_online(self) -> bool:
        return False
