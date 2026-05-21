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

    def start(self, on_audio: callable) -> bool:
        """Start audio capture. Returns True if capture started, False if no device found."""
        self._callback = on_audio
        self._running = True

        device = self._device or self.find_loopback_device()
        if device is None:
            print("Warning: No loopback audio device found.")
            print("Audio capture not started. Enable Stereo Mix or install VB-Cable.")
            print("App will run with tray icon only — right-click to configure.")
            self._running = False
            return False

        # WASAPI devices rarely support 16000 Hz; use the device's native rate
        dev_info = sd.query_devices(device)
        native_rate = int(dev_info["default_samplerate"])
        self._sample_rate = native_rate
        blocksize = native_rate // 10

        def _callback(indata, frames, time, status):
            if status:
                print(f"Audio status: {status}")
            chunk = AudioChunk(
                data=indata.flatten().tobytes(),
                timestamp=time.inputBufferAdcTime,
                sample_rate=self._sample_rate,
            )
            on_audio(chunk)

        sample_rates = [native_rate, 44100, 48000]
        for sr in sample_rates:
            try:
                self._stream = sd.InputStream(
                    samplerate=sr,
                    device=device,
                    channels=2,
                    callback=_callback,
                    blocksize=sr // 10,
                )
                self._stream.start()
                self._sample_rate = sr
                print(f"Audio capture started on device {device} ({dev_info['name']}) at {sr} Hz")
                return True
            except Exception:
                continue

        print(f"Warning: Could not open audio device {device} at any supported rate")
        self._running = False
        return False

    def stop(self):
        self._running = False
        if self._stream:
            self._stream.stop()
            self._stream.close()
