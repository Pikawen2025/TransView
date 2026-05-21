import os
import tempfile

import pyttsx3
from src.pipeline.engines.base import BaseTTSEngine, TranslatedSegment, AudioPlayback


class Pyttsx3Engine(BaseTTSEngine):
    def __init__(self):
        self._engine = pyttsx3.init()
        self._engine.setProperty("rate", 180)

    def synthesize(self, segment: TranslatedSegment) -> AudioPlayback:
        fd, temp_path = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        try:
            self._engine.save_to_file(segment.translated, temp_path)
            self._engine.runAndWait()
            with open(temp_path, "rb") as f:
                audio_data = f.read()
        finally:
            os.unlink(temp_path)
        return AudioPlayback(audio=audio_data, text=segment.translated)

    def stop(self):
        self._engine.stop()

    @property
    def voices(self) -> list[str]:
        return [v.name for v in self._engine.getProperty("voices")]

    @property
    def is_online(self) -> bool:
        return False
