import threading
import time

import numpy as np
import sounddevice as sd

from src.pipeline.engines.base import AudioChunk
from src.pipeline.wasapi_loopback import WasapiLoopbackCapture


class AudioCapture:
    """Captures system audio (WASAPI loopback) or microphone input.

    Uses soundcard for WASAPI loopback and sounddevice for microphone.
    """

    def __init__(self):
        self._loopback = WasapiLoopbackCapture()
        self._mic_stream: sd.InputStream | None = None
        self._mode: str = "loopback"  # "loopback" or "microphone"
        self._running = False
        self._callback = None

    @staticmethod
    def list_devices() -> list[dict]:
        devices = []
        for i, dev in enumerate(sd.query_devices()):
            if dev["max_input_channels"] > 0:
                devices.append({
                    "index": i,
                    "name": dev["name"],
                    "channels": dev["max_input_channels"],
                    "type": "microphone",
                })
        return devices

    @staticmethod
    def find_loopback_device() -> int | None:
        """Check if a loopback device is available (via soundcard)."""
        try:
            import soundcard as sc
            mics = sc.all_microphones(include_loopback=True)
            for mic in mics:
                if mic.isloopback:
                    return True  # loopback available
        except Exception:
            pass
        return None

    def start(self, on_audio: callable, mode: str = "loopback",
              device: int | None = None) -> bool:
        """Start audio capture. Returns True if capture started."""
        self._callback = on_audio
        self._mode = mode
        self._running = True

        if mode == "loopback":
            self._loopback.start(on_audio)
            return True

        elif mode == "microphone":
            dev = device
            if dev is None:
                dev = sd.default.device[0]

            if dev is None:
                print("Warning: No microphone device found.")
                self._running = False
                return False

            dev_info = sd.query_devices(dev)
            channels = min(dev_info["max_input_channels"], 2)
            native_rate = int(dev_info["default_samplerate"])

            sample_rates = [native_rate, 44100, 48000, 16000]
            for sr in sample_rates:
                try:
                    self._mic_stream = sd.InputStream(
                        samplerate=sr,
                        device=dev,
                        channels=channels,
                        callback=self._mic_callback,
                        blocksize=sr // 10,
                    )
                    self._mic_stream.start()
                    self._mic_sample_rate = sr
                    print(f"Microphone capture started on device {dev} "
                          f"({dev_info['name']}) at {sr} Hz, {channels}ch")
                    return True
                except Exception:
                    continue

            print(f"Warning: Could not open microphone device {dev}")
            self._running = False
            return False

        else:
            print(f"Warning: Unknown audio mode '{mode}'")
            self._running = False
            return False

    def _mic_callback(self, indata, frames, time_info, status):
        if not self._running or not self._callback:
            return
        if status:
            print(f"Mic status: {status}")
        chunk = AudioChunk(
            data=indata.flatten().tobytes(),
            timestamp=time_info.inputBufferAdcTime,
            sample_rate=self._mic_sample_rate,
        )
        self._callback(chunk)

    def switch_source(self, on_audio: callable, mode: str = "loopback",
                      device: int | None = None) -> bool:
        """Switch audio source without losing callback reference."""
        self.stop()
        return self.start(on_audio, mode, device)

    def stop(self):
        self._running = False
        if self._mode == "loopback":
            self._loopback.stop()
        elif self._mic_stream:
            self._mic_stream.stop()
            self._mic_stream.close()
            self._mic_stream = None

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def is_running(self) -> bool:
        return self._running
