import threading
import sounddevice as sd
import numpy as np
from src.pipeline.engines.base import AudioChunk


class AudioCapture:
    def __init__(self, sample_rate: int = 16000, device: int | None = None):
        self._sample_rate = sample_rate
        self._device = device
        self._stream: sd.InputStream | None = None
        self._callback = None
        self._running = False

    @staticmethod
    def list_devices() -> list[dict]:
        devices = []
        for i, dev in enumerate(sd.query_devices()):
            if dev["max_input_channels"] > 0:
                devices.append({"index": i, "name": dev["name"], "channels": dev["max_input_channels"]})
        return devices

    @staticmethod
    def find_loopback_device() -> int | None:
        for dev in sd.query_devices():
            if dev["max_input_channels"] > 0 and ("loopback" in dev["name"].lower() or "立体声混音" in dev["name"] or "Stereo Mix" in dev["name"]):
                return dev["index"]
        hosts = sd.query_hostapis()
        for host in hosts:
            if host["name"] == "Windows WASAPI":
                for dev_idx in host["devices"]:
                    dev = sd.query_devices(dev_idx)
                    if dev["max_input_channels"] == 2:
                        return dev_idx
        return None

    def start(self, on_audio: callable):
        self._callback = on_audio
        self._running = True

        def _callback(indata, frames, time, status):
            if status:
                print(f"Audio status: {status}")
            chunk = AudioChunk(
                data=indata.flatten().tobytes(),
                timestamp=time.inputBufferAdcTime,
                sample_rate=self._sample_rate,
            )
            on_audio(chunk)

        device = self._device or self.find_loopback_device()
        self._stream = sd.InputStream(
            samplerate=self._sample_rate,
            device=device,
            channels=2,
            callback=_callback,
            blocksize=self._sample_rate // 10,
        )
        self._stream.start()

    def stop(self):
        self._running = False
        if self._stream:
            self._stream.stop()
            self._stream.close()
