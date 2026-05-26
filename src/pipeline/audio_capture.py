"""Capture system audio via Windows WASAPI loopback."""

from src.pipeline.wasapi_loopback import WasapiLoopbackCapture


class AudioCapture:
    """Captures system audio via WASAPI loopback.

    Simplified — loopback only, no microphone support.
    """

    def __init__(self):
        self._loopback = WasapiLoopbackCapture()
        self._running = False

    @staticmethod
    def find_loopback_device() -> bool:
        """Check if a loopback device is available."""
        try:
            import soundcard as sc
            mics = sc.all_microphones(include_loopback=True)
            return any(m.isloopback for m in mics)
        except Exception:
            return False

    def start(self, on_audio: callable, mode: str = "loopback",
              device: int | None = None) -> bool:
        """Start WASAPI loopback capture. Returns True if capture started."""
        if not self.find_loopback_device():
            return False
        self._running = True
        self._loopback.start(on_audio)
        return True

    def stop(self):
        self._running = False
        self._loopback.stop()

    @property
    def is_running(self) -> bool:
        return self._running
