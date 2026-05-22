"""System audio control for ducking original audio during TTS playback."""

import threading
import time

import numpy as np
import sounddevice as sd


class AudioController:
    """Controls system volume and plays TTS audio.

    On Windows, uses pycaw to duck the system volume during translation
    playback, then restores it when done.
    """

    def __init__(self):
        self._original_volume: float | None = None
        self._duck_ratio = 0.05  # reduce to 5% during TTS (near-mute)
        self._fade_duration = 0.15  # seconds for fade transition
        self._playback_stream: sd.OutputStream | None = None
        self._lock = threading.Lock()

    def _get_master_volume(self) -> float | None:
        try:
            from pycaw.pycaw import AudioUtilities
            return AudioUtilities.GetSpeakers().EndpointVolume.GetMasterVolumeLevelScalar()
        except ImportError:
            return None
        except Exception:
            return None

    def _set_master_volume(self, level: float) -> bool:
        """Set system master volume to *level* (0.0 to 1.0)."""
        try:
            from pycaw.pycaw import AudioUtilities
            AudioUtilities.GetSpeakers().EndpointVolume.SetMasterVolumeLevelScalar(
                max(0.0, min(1.0, level)), None)
            return True
        except Exception:
            return False

    def _fade_to(self, target: float, duration: float) -> None:
        """Smoothly fade volume to *target* over *duration* seconds."""
        current = self._get_master_volume()
        if current is None:
            return

        steps = 10
        step_time = duration / steps
        for i in range(1, steps + 1):
            level = current + (target - current) * (i / steps)
            self._set_master_volume(level)
            time.sleep(step_time)

    def duck(self) -> None:
        """Duck system volume to low level before TTS plays."""
        with self._lock:
            if self._original_volume is not None:
                return  # already ducked

            self._original_volume = self._get_master_volume()
            if self._original_volume is None:
                import logging
                logging.getLogger("pipeline").warning("Audio ducking: pycaw unavailable, cannot duck")
                return

            import logging
            logger = logging.getLogger("pipeline")
            target = self._original_volume * self._duck_ratio
            logger.debug("Audio ducking: %.0f%% → %.0f%%",
                         self._original_volume * 100, target * 100)
            self._fade_to(target, self._fade_duration)

    def restore(self) -> None:
        """Restore system volume to original level after TTS finishes."""
        with self._lock:
            if self._original_volume is None:
                return

            import logging
            logger = logging.getLogger("pipeline")
            logger.debug("Audio ducking: restoring to %.0f%%",
                         self._original_volume * 100)
            self._fade_to(self._original_volume, self._fade_duration)
            self._original_volume = None

    def play_audio(self, audio: bytes, sample_rate: int = 24000,
                   channels: int = 2) -> None:
        """Play synthesized TTS audio through speakers.

        System volume is NOT ducked — that would also attenuate the TTS
        output.  The VAD loop already pauses during TTS to prevent the
        feedback loop.
        """
        if not audio:
            return

        audio_np = np.frombuffer(audio, dtype=np.int16).astype(np.float32) / 32768.0
        if channels == 2:
            audio_np = audio_np.reshape(-1, 2)

        try:
            sd.play(audio_np, samplerate=sample_rate)
            sd.wait()
        except Exception:
            pass

    def play_audio_async(self, audio: bytes, sample_rate: int = 24000) -> threading.Thread:
        """Play audio in background thread, returns the thread."""
        t = threading.Thread(target=self.play_audio, args=(audio, sample_rate), daemon=True)
        t.start()
        return t
