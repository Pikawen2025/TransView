import queue
import threading

import numpy as np

from src.pipeline.engines.base import AudioChunk, SpeechSegment
from src.pipeline.vad import VoiceActivityDetector


class PipelineOrchestrator:
    """Orchestrates the real-time audio processing pipeline.

    Spawns daemon threads for each stage:
      VAD -> ASR -> Translation -> Output

    All stages communicate via bounded queue.Queue instances so that
    back-pressure keeps memory bounded and threads exit cleanly on stop().
    """

    def __init__(self, config: dict):
        self._config = config
        pipeline_cfg = config.get("pipeline", {})

        # ---- inter-stage queues ----
        self._audio_queue: queue.Queue = queue.Queue(maxsize=100)
        self._speech_queue: queue.Queue = queue.Queue(maxsize=50)
        self._text_queue: queue.Queue = queue.Queue(maxsize=50)
        self._translated_queue: queue.Queue = queue.Queue(maxsize=50)

        # Public-facing output – consumers poll this for subtitles / overlay
        self.subtitle_queue: queue.Queue = queue.Queue(maxsize=100)

        # ---- engines (created lazily via _select_* methods) ----
        vad_cfg = pipeline_cfg.get("vad", {})
        self._vad = VoiceActivityDetector(
            sensitivity=vad_cfg.get("sensitivity", 0.5),
            silence_duration=vad_cfg.get("silence_duration", 0.5),
        )
        self._asr = None
        self._translator = None

        tts_cfg = pipeline_cfg.get("tts", {})
        self._tts_enabled = tts_cfg.get("enabled", False)
        self._tts = None

        # ---- audio config ----
        self._sample_rate = 16000

        # ---- threading ----
        self._running = False
        self._threads: list[threading.Thread] = []

    # ------------------------------------------------------------------
    # public API
    # ------------------------------------------------------------------

    @property
    def is_running(self) -> bool:
        return self._running

    def start(self) -> None:
        """Launch all pipeline stage threads."""
        if self._running:
            return
        self._running = True

        self._threads = [
            threading.Thread(target=self._vad_loop, daemon=True, name="p-vad"),
            threading.Thread(target=self._asr_loop, daemon=True, name="p-asr"),
            threading.Thread(target=self._translate_loop, daemon=True, name="p-trans"),
            threading.Thread(target=self._output_loop, daemon=True, name="p-out"),
        ]
        for t in self._threads:
            t.start()

    def stop(self) -> None:
        """Signal all threads to stop and join them."""
        self._running = False
        for t in self._threads:
            t.join(timeout=5.0)
        self._threads.clear()

    def feed_audio(self, chunk: AudioChunk) -> None:
        """Push an incoming audio chunk into the pipeline."""
        self._audio_queue.put(chunk)

    # ------------------------------------------------------------------
    # audio helpers
    # ------------------------------------------------------------------

    def _resample(self, audio: np.ndarray, from_sr: int, to_sr: int) -> np.ndarray:
        """Resample audio from one sample rate to another.

        Uses simple linear interpolation when the rate ratio is a clean
        integer fraction, otherwise relies on decimation / repetition.
        """
        if from_sr == to_sr:
            return audio

        duration = len(audio) / from_sr
        target_len = int(duration * to_sr)

        if to_sr > from_sr:
            # Upsample via linear interpolation
            x_old = np.linspace(0, 1, len(audio))
            x_new = np.linspace(0, 1, target_len)
            return np.interp(x_new, x_old, audio)
        else:
            # Downsample by taking every Nth sample
            factor = from_sr // to_sr
            return audio[::factor][:target_len]

    def _extract_audio(
        self, buffer: "deque", start_time: float, end_time: float
    ) -> np.ndarray:
        """Extract audio samples between *start_time* and *end_time* from the
        deque buffer of ``(timestamp, np.ndarray)`` pairs."""
        pieces: list[np.ndarray] = []
        for ts, arr in buffer:
            chunk_start = ts
            chunk_end = ts + len(arr) / self._sample_rate

            if chunk_end <= start_time or chunk_start >= end_time:
                continue  # no overlap

            # Clip chunk to the requested window
            overlap_start = max(chunk_start, start_time)
            overlap_end = min(chunk_end, end_time)

            idx_start = int((overlap_start - chunk_start) * self._sample_rate)
            idx_end = int((overlap_end - chunk_start) * self._sample_rate)

            idx_start = max(0, idx_start)
            idx_end = min(len(arr), idx_end)

            if idx_end > idx_start:
                pieces.append(arr[idx_start:idx_end])

        if pieces:
            return np.concatenate(pieces)
        return np.array([], dtype=np.float32)

    # ------------------------------------------------------------------
    # engine selection
    # ------------------------------------------------------------------

    def _select_asr_engine(self):
        cfg = self._config["pipeline"]["asr"]
        if cfg["engine"] == "faster-whisper":
            from src.pipeline.engines.asr_faster_whisper import FasterWhisperEngine
            return FasterWhisperEngine(model_size=cfg["model"])
        elif cfg["engine"] == "aliyun":
            from src.pipeline.engines.asr_aliyun import AliyunASREngine
            keys = self._config["api_keys"]
            return AliyunASREngine(keys.get("aliyun_access_key", ""), keys.get("aliyun_app_key", ""))
        elif cfg["engine"] == "iflytek":
            from src.pipeline.engines.asr_iflytek import iFlytekASREngine
            keys = self._config["api_keys"]
            return iFlytekASREngine(keys.get("iflytek_app_id", ""), keys.get("iflytek_api_key", ""))
        elif cfg["engine"] == "auto":
            if self._check_network():
                keys = self._config["api_keys"]
                priority = cfg["online_priority"]
                if priority == "aliyun" and keys.get("aliyun_access_key"):
                    from src.pipeline.engines.asr_aliyun import AliyunASREngine
                    return AliyunASREngine(keys["aliyun_access_key"], keys["aliyun_app_key"])
                elif priority == "iflytek" and keys.get("iflytek_app_id"):
                    from src.pipeline.engines.asr_iflytek import iFlytekASREngine
                    return iFlytekASREngine(keys["iflytek_app_id"], keys["iflytek_api_key"])
            from src.pipeline.engines.asr_faster_whisper import FasterWhisperEngine
            return FasterWhisperEngine(model_size=cfg["model"])
        else:
            from src.pipeline.engines.asr_faster_whisper import FasterWhisperEngine
            return FasterWhisperEngine(model_size=cfg["model"])

    def _select_translate_engine(self):
        cfg = self._config["pipeline"]["translation"]
        if cfg["engine"] == "nllb":
            from src.pipeline.engines.translate_nllb import NLLBEngine
            return NLLBEngine()
        elif cfg["engine"] == "deepseek":
            from src.pipeline.engines.translate_deepseek import DeepSeekEngine
            return DeepSeekEngine(self._config["api_keys"].get("deepseek_api_key", ""))
        elif cfg["engine"] == "volcengine":
            from src.pipeline.engines.translate_volcengine import VolcengineTranslateEngine
            return VolcengineTranslateEngine(self._config["api_keys"].get("volcengine_access_key", ""))
        elif cfg["engine"] == "auto":
            if self._check_network():
                keys = self._config["api_keys"]
                priority = cfg["online_priority"]
                if priority == "deepseek" and keys.get("deepseek_api_key"):
                    from src.pipeline.engines.translate_deepseek import DeepSeekEngine
                    return DeepSeekEngine(keys["deepseek_api_key"])
                elif priority == "volcengine" and keys.get("volcengine_access_key"):
                    from src.pipeline.engines.translate_volcengine import VolcengineTranslateEngine
                    return VolcengineTranslateEngine(keys["volcengine_access_key"])
            from src.pipeline.engines.translate_nllb import NLLBEngine
            return NLLBEngine()
        else:
            from src.pipeline.engines.translate_nllb import NLLBEngine
            return NLLBEngine()

    def _select_tts_engine(self):
        if not self._config["pipeline"]["tts"]["enabled"]:
            return None
        cfg = self._config["pipeline"]["tts"]
        if cfg["engine"] == "edge-tts":
            from src.pipeline.engines.tts_edge import EdgeTTSEngine
            return EdgeTTSEngine(
                voice=cfg.get("voice", "zh-CN-XiaoxiaoNeural"),
                rate=cfg.get("rate", "+10%"),
                pitch=cfg.get("pitch", "+0Hz"),
            )
        elif cfg["engine"] == "pyttsx3":
            from src.pipeline.engines.tts_pyttsx3 import Pyttsx3Engine
            return Pyttsx3Engine()
        elif cfg["engine"] == "aliyun":
            from src.pipeline.engines.tts_aliyun import AliyunTTSEngine
            keys = self._config["api_keys"]
            return AliyunTTSEngine(keys.get("aliyun_access_key", ""), keys.get("aliyun_app_key", ""))
        elif cfg["engine"] == "iflytek":
            from src.pipeline.engines.tts_iflytek import iFlytekTTSEngine
            keys = self._config["api_keys"]
            return iFlytekTTSEngine(keys.get("iflytek_app_id", ""), keys.get("iflytek_api_key", ""))
        else:
            from src.pipeline.engines.tts_pyttsx3 import Pyttsx3Engine
            return Pyttsx3Engine()

    @staticmethod
    def _check_network() -> bool:
        try:
            import socket
            socket.create_connection(("8.8.8.8", 53), timeout=2)
            return True
        except OSError:
            return False

    # ------------------------------------------------------------------
    # stage loops (each runs in its own daemon thread)
    # ------------------------------------------------------------------

    def _vad_loop(self) -> None:
        from collections import deque

        audio_buffer: deque = deque()  # stores (timestamp, np.ndarray) pairs

        while self._running:
            try:
                chunk: AudioChunk = self._audio_queue.get(timeout=0.5)
            except queue.Empty:
                continue

            audio_np = np.frombuffer(chunk.data, dtype=np.float32)
            if chunk.sample_rate != self._sample_rate:
                audio_np = self._resample(audio_np, chunk.sample_rate, self._sample_rate)

            audio_buffer.append((chunk.timestamp, audio_np))

            # Prune old entries (keep last 30 seconds)
            cutoff = chunk.timestamp - 30.0
            while audio_buffer and audio_buffer[0][0] < cutoff:
                audio_buffer.popleft()

            for seg in self._vad.process(audio_np, self._sample_rate):
                seg_audio = self._extract_audio(audio_buffer, seg.start_time, seg.end_time)
                if len(seg_audio) > 0:
                    speech_seg = SpeechSegment(
                        audio=seg_audio.tobytes(),
                        start_time=seg.start_time,
                        end_time=seg.end_time,
                    )
                    self._speech_queue.put(speech_seg)

    def _asr_loop(self) -> None:
        while self._running:
            try:
                segment = self._speech_queue.get(timeout=0.5)
            except queue.Empty:
                continue

            try:
                if self._asr is None:
                    self._asr = self._select_asr_engine()
                text_segment = self._asr.recognize(segment)
                self._text_queue.put(text_segment)
            except Exception:
                # ASR may fail on empty / very-short audio – skip
                continue

    def _translate_loop(self) -> None:
        while self._running:
            try:
                segment = self._text_queue.get(timeout=0.5)
            except queue.Empty:
                continue

            try:
                if self._translator is None:
                    self._translator = self._select_translate_engine()
                translated = self._translator.translate(segment)
                self._translated_queue.put(translated)
            except Exception:
                continue

    def _output_loop(self) -> None:
        while self._running:
            try:
                segment = self._translated_queue.get(timeout=0.5)
            except queue.Empty:
                continue

            self.subtitle_queue.put(segment)

            if self._tts_enabled:
                if self._tts is None:
                    self._tts = self._select_tts_engine()
                if self._tts is not None:
                    try:
                        playback = self._tts.synthesize(segment)
                        if playback.audio:
                            threading.Thread(
                                target=self._play_with_ducking,
                                args=(playback.audio,),
                                daemon=True,
                            ).start()
                    except Exception:
                        pass

    def _play_with_ducking(self, audio: bytes) -> None:
        """Play TTS audio while ducking system volume, restore when done."""
        try:
            from src.pipeline.audio_controller import AudioController
            ctrl = AudioController()
            ctrl.play_audio(audio)
        except Exception:
            pass
