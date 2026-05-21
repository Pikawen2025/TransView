"""Capture system audio via Windows WASAPI loopback using the soundcard library.

This module uses soundcard's built-in loopback support which
captures whatever audio is playing through the system speakers.
"""

import threading
import time

import numpy as np
import soundcard as sc

from src.pipeline.engines.base import AudioChunk


def find_loopback_device() -> dict | None:
    """Return the default loopback (speaker output) device or None."""
    try:
        mics = sc.all_microphones(include_loopback=True)
        for mic in mics:
            if mic.isloopback:
                return {"index": mic.id, "name": mic.name, "channels": mic.channels}
    except Exception:
        pass
    return None


def list_loopback_devices() -> list[dict]:
    """Return all available loopback devices."""
    devices = []
    try:
        for mic in sc.all_microphones(include_loopback=True):
            if mic.isloopback:
                devices.append({
                    "index": mic.id,
                    "name": mic.name,
                    "channels": mic.channels,
                })
    except Exception:
        pass
    return devices


class WasapiLoopbackCapture:
    """Captures system audio via WASAPI loopback using the soundcard library."""

    def __init__(self, sample_rate: int = 48000, channels: int = 2):
        self._sample_rate = sample_rate
        self._channels = channels
        self._running = False
        self._thread: threading.Thread | None = None
        self._on_audio: callable | None = None

    def start(self, on_audio: callable, device_id: str | None = None) -> bool:
        self._on_audio = on_audio
        self._running = True
        self._thread = threading.Thread(
            target=self._capture_loop,
            args=(device_id,),
            daemon=True,
            name="wasapi-loopback",
        )
        self._thread.start()
        return True

    def stop(self) -> None:
        self._running = False
        if self._thread:
            self._thread.join(timeout=3.0)
            self._thread = None

    @property
    def is_running(self) -> bool:
        return self._running

    def _capture_loop(self, device_id: str | None = None) -> None:
        import comtypes
        comtypes.CoInitialize()

        try:
            # Find the loopback microphone
            mic = None
            if device_id:
                for m in sc.all_microphones(include_loopback=True):
                    if m.id == device_id and m.isloopback:
                        mic = m
                        break
            if mic is None:
                mics = sc.all_microphones(include_loopback=True)
                loopback_mics = [m for m in mics if m.isloopback]
                if not loopback_mics:
                    print("WASAPI loopback: no loopback device available")
                    self._running = False
                    return
                # Prefer the actual system speaker (skip monitor/display devices)
                mic = loopback_mics[-1]
                for m in loopback_mics:
                    name_lower = m.name.lower()
                    if "monitor" in name_lower or "display" in name_lower:
                        continue
                    mic = m
                    break

            print(f"WASAPI loopback started: {mic.name} "
                  f"({self._sample_rate}Hz, {mic.channels}ch)")

            blocksize = self._sample_rate // 10  # 100ms blocks

            with mic.recorder(samplerate=self._sample_rate, blocksize=blocksize) as rec:
                while self._running:
                    data = rec.record(numframes=blocksize)
                    if len(data) == 0:
                        continue
                    # Mix stereo to mono if needed
                    if data.ndim == 2 and data.shape[1] > 1:
                        data = data.mean(axis=1).astype(np.float32)
                    else:
                        data = data.astype(np.float32).ravel()
                    # Apply gain — WASAPI loopback levels can be very low
                    data = np.clip(data * 15.0, -1.0, 1.0)
                    audio_bytes = data.tobytes()
                    if self._on_audio:
                        self._on_audio(
                            AudioChunk(
                                data=audio_bytes,
                                timestamp=time.time(),
                                sample_rate=self._sample_rate,
                            )
                        )

        except Exception as e:
            print(f"WASAPI loopback error: {type(e).__name__}: {e}")
            self._running = False
        finally:
            comtypes.CoUninitialize()
