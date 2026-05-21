import queue
import threading

import numpy as np

from src.pipeline.engines.base import AudioChunk
from src.pipeline.engines.asr_faster_whisper import FasterWhisperEngine
from src.pipeline.engines.translate_nllb import NLLBEngine
from src.pipeline.engines.tts_pyttsx3 import Pyttsx3Engine
from src.pipeline.vad import VoiceActivityDetector


class PipelineOrchestrator:
    """Orchestrates the real-time audio processing pipeline.

    Spawns daemon threads for each stage:
      VAD -> ASR -> Translation -> Output

    All stages communicate via bounded queue.Queue instances so that
    back-pressure keeps memory bounded and threads exit cleanly on stop().
    """

    def __init__(self, config: dict):
        pipeline_cfg = config.get("pipeline", {})

        # ---- inter-stage queues ----
        self._audio_queue: queue.Queue = queue.Queue(maxsize=100)
        self._speech_queue: queue.Queue = queue.Queue(maxsize=50)
        self._text_queue: queue.Queue = queue.Queue(maxsize=50)
        self._translated_queue: queue.Queue = queue.Queue(maxsize=50)

        # Public-facing output – consumers poll this for subtitles / overlay
        self.subtitle_queue: queue.Queue = queue.Queue(maxsize=100)

        # ---- engines (local-only for now) ----
        vad_cfg = pipeline_cfg.get("vad", {})
        self._vad = VoiceActivityDetector(
            sensitivity=vad_cfg.get("sensitivity", 0.5),
            silence_duration=vad_cfg.get("silence_duration", 0.5),
        )
        self._asr = FasterWhisperEngine(model_size="tiny")
        self._translator = NLLBEngine()

        tts_cfg = pipeline_cfg.get("tts", {})
        self._tts_enabled = tts_cfg.get("enabled", False)
        self._tts = None
        if self._tts_enabled:
            try:
                self._tts = Pyttsx3Engine()
            except Exception:
                self._tts_enabled = False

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
    # stage loops (each runs in its own daemon thread)
    # ------------------------------------------------------------------

    def _vad_loop(self) -> None:
        while self._running:
            try:
                chunk: AudioChunk = self._audio_queue.get(timeout=0.5)
            except queue.Empty:
                continue

            audio_np = np.frombuffer(chunk.data, dtype=np.float32)
            for segment in self._vad.process(audio_np, chunk.sample_rate):
                self._speech_queue.put(segment)

    def _asr_loop(self) -> None:
        while self._running:
            try:
                segment = self._speech_queue.get(timeout=0.5)
            except queue.Empty:
                continue

            try:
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

            if self._tts_enabled and self._tts is not None:
                try:
                    self._tts.synthesize(segment)
                except Exception:
                    pass
