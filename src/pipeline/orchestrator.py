import logging
import queue
import re
import sys
import threading

import numpy as np

from src.pipeline.engines.base import AudioChunk, SpeechSegment
from src.pipeline.vad import VoiceActivityDetector

# Patterns for non-speech content that should not be translated/TTS'd
_NON_SPEECH_RE = re.compile(
    r"^\s*[\(\[（【].*?[\)\]）】]\s*$"  # entire text is in brackets, e.g. "(music)", "[noise]"
    r"|^\s*[\(\[（【]"  # starts with open bracket
    r"|[\)\]）】]\s*$"  # ends with close bracket
    r"|^\s*\[?\s*BLANK\s*\]?\s*$",  # [BLANK] or BLANK
    re.IGNORECASE,
)
_NON_SPEECH_KEYWORDS = {
    "music", "noise", "silence", "applause", "laughter", "cheering",
    "静寂", "音乐", "噪音", "掌声", "笑声", "欢呼",
    "eerie", "background", "ambient", "soundtrack",
    "blank", "birds", "chirping", "crinkling", "running",
}

logger = logging.getLogger("pipeline")
logger.setLevel(logging.DEBUG)
_handler = logging.StreamHandler(sys.stdout)
_handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
logger.addHandler(_handler)
_file_handler = logging.FileHandler("pipeline.log", encoding="utf-8")
_file_handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
logger.addHandler(_file_handler)


class PipelineOrchestrator:
    """Orchestrates the real-time audio processing pipeline.

    Spawns daemon threads for each stage:
    VAD -> ASR -> Translation -> Output
    """

    def __init__(self, config: dict):
        self._config = config
        pipeline_cfg = config.get("pipeline", {})

        self._audio_queue: queue.Queue = queue.Queue(maxsize=100)
        self._speech_queue: queue.Queue = queue.Queue(maxsize=50)
        self._text_queue: queue.Queue = queue.Queue(maxsize=50)
        self._translated_queue: queue.Queue = queue.Queue(maxsize=50)
        self.subtitle_queue: queue.Queue = queue.Queue(maxsize=100)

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

        self._sample_rate = 16000
        self._running = False
        self._threads: list[threading.Thread] = []
        self._tts_playing = threading.Event()  # set during TTS to pause VAD

    @property
    def is_running(self) -> bool:
        return self._running

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        logger.info("Pipeline starting with config: asr=%s, translate=%s, tts=%s",
                     self._config["pipeline"]["asr"]["engine"],
                     self._config["pipeline"]["translation"]["engine"],
                     self._config["pipeline"]["tts"]["engine"])

        # Pre-load engines in background to avoid cold-start latency
        threading.Thread(target=self._preload_engines, daemon=True, name="p-preload").start()

        self._threads = [
            threading.Thread(target=self._vad_loop, daemon=True, name="p-vad"),
            threading.Thread(target=self._asr_loop, daemon=True, name="p-asr"),
            threading.Thread(target=self._translate_loop, daemon=True, name="p-trans"),
            threading.Thread(target=self._output_loop, daemon=True, name="p-out"),
        ]
        for t in self._threads:
            t.start()
        logger.info("Pipeline started — 4 threads running")

    def _preload_engines(self) -> None:
        """Pre-load ASR/translate/TTS engines in background to eliminate cold-start latency."""
        import time
        try:
            t0 = time.monotonic()
            if self._asr is None:
                self._asr = self._select_asr_engine()
                logger.info("Preloaded ASR: %s (%.1fs)", type(self._asr).__name__, time.monotonic() - t0)
            t1 = time.monotonic()
            if self._translator is None:
                self._translator = self._select_translate_engine()
                logger.info("Preloaded translate: %s (%.1fs)", type(self._translator).__name__, time.monotonic() - t1)
            if self._tts_enabled and self._tts is None:
                t2 = time.monotonic()
                self._tts = self._select_tts_engine()
                if self._tts:
                    logger.info("Preloaded TTS: %s (%.1fs)", type(self._tts).__name__, time.monotonic() - t2)
            logger.info("All engines preloaded in %.1fs", time.monotonic() - t0)
        except Exception as e:
            logger.error("Preload failed: %s", e)

    def stop(self) -> None:
        self._running = False
        for t in self._threads:
            t.join(timeout=5.0)
        self._threads.clear()
        logger.info("Pipeline stopped")

    def feed_audio(self, chunk: AudioChunk) -> None:
        try:
            self._audio_queue.put_nowait(chunk)
        except queue.Full:
            pass  # drop chunk if queue is full

    # --- audio helpers ---

    def _resample(self, audio: np.ndarray, from_sr: int, to_sr: int) -> np.ndarray:
        if from_sr == to_sr:
            return audio
        duration = len(audio) / from_sr
        target_len = int(duration * to_sr)
        if to_sr > from_sr:
            x_old = np.linspace(0, 1, len(audio))
            x_new = np.linspace(0, 1, target_len)
            return np.interp(x_new, x_old, audio)
        else:
            factor = from_sr // to_sr
            return audio[::factor][:target_len]

    def _extract_audio(self, buffer, start_time: float, end_time: float) -> np.ndarray:
        pieces: list[np.ndarray] = []
        for ts, arr in buffer:
            chunk_start = ts
            chunk_end = ts + len(arr) / self._sample_rate
            if chunk_end <= start_time or chunk_start >= end_time:
                continue
            overlap_start = max(chunk_start, start_time)
            overlap_end = min(chunk_end, end_time)
            idx_start = max(0, int((overlap_start - chunk_start) * self._sample_rate))
            idx_end = min(len(arr), int((overlap_end - chunk_start) * self._sample_rate))
            if idx_end > idx_start:
                pieces.append(arr[idx_start:idx_end])
        return np.concatenate(pieces) if pieces else np.array([], dtype=np.float32)

    # --- engine selection ---

    def _select_asr_engine(self):
        cfg = self._config["pipeline"]["asr"]
        engine_name = cfg["engine"]
        logger.info("Selecting ASR engine: %s", engine_name)

        if engine_name == "faster-whisper":
            from src.pipeline.engines.asr_faster_whisper import FasterWhisperEngine
            lang = cfg.get("language", "auto")
            logger.info("Loading faster-whisper model: %s (lang=%s)", cfg["model"], lang)
            return FasterWhisperEngine(
                model_size=cfg["model"],
                language=None if lang == "auto" else lang,
            )
        elif engine_name == "sherpa-onnx":
            from src.pipeline.engines.asr_sherpa_onnx import SherpaOnnxEngine
            lang = cfg.get("language", "auto")
            model_dir = cfg.get("model_dir", "models")
            logger.info("Loading sherpa-onnx model: %s (lang=%s, dir=%s)",
                        cfg.get("model", "distil-small"), lang, model_dir)
            return SherpaOnnxEngine(
                model_size=cfg.get("model", "distil-small"),
                language=None if lang == "auto" else lang,
                model_dir=model_dir,
            )
        elif engine_name == "aliyun":
            from src.pipeline.engines.asr_aliyun import AliyunASREngine
            keys = self._config["api_keys"]
            return AliyunASREngine(
                access_key_id=keys.get("aliyun_app_key", ""),
                access_key_secret=keys.get("aliyun_access_key", ""),
                app_key=keys.get("aliyun_app_key", ""),
            )
        elif engine_name == "iflytek":
            from src.pipeline.engines.asr_iflytek import iFlytekASREngine
            keys = self._config["api_keys"]
            return iFlytekASREngine(keys.get("iflytek_app_id", ""), keys.get("iflytek_api_key", ""))
        elif engine_name == "auto":
            if self._check_network():
                keys = self._config["api_keys"]
                priority = cfg["online_priority"]
                if priority == "aliyun" and keys.get("aliyun_access_key"):
                    logger.info("Auto-selecting Aliyun ASR (online)")
                    from src.pipeline.engines.asr_aliyun import AliyunASREngine
                    return AliyunASREngine(
                        access_key_id=keys.get("aliyun_app_key", ""),
                        access_key_secret=keys["aliyun_access_key"],
                        app_key=keys.get("aliyun_app_key", ""),
                    )
                elif priority == "iflytek" and keys.get("iflytek_app_id"):
                    logger.info("Auto-selecting iFlytek ASR (online)")
                    from src.pipeline.engines.asr_iflytek import iFlytekASREngine
                    return iFlytekASREngine(keys["iflytek_app_id"], keys["iflytek_api_key"])
            logger.info("Auto-selecting sherpa-onnx (local fallback)")
            from src.pipeline.engines.asr_sherpa_onnx import SherpaOnnxEngine
            lang = cfg.get("language", "auto")
            model_dir = cfg.get("model_dir", "models")
            return SherpaOnnxEngine(
                model_size=cfg.get("model", "distil-small"),
                language=None if lang == "auto" else lang,
                model_dir=model_dir,
            )
        else:
            from src.pipeline.engines.asr_sherpa_onnx import SherpaOnnxEngine
            lang = cfg.get("language", "auto")
            model_dir = cfg.get("model_dir", "models")
            return SherpaOnnxEngine(
                model_size=cfg.get("model", "distil-small"),
                language=None if lang == "auto" else lang,
                model_dir=model_dir,
            )

    def _select_translate_engine(self):
        cfg = self._config["pipeline"]["translation"]
        engine_name = cfg["engine"]
        logger.info("Selecting translation engine: %s", engine_name)

        if engine_name == "nllb":
            from src.pipeline.engines.translate_nllb import NLLBEngine
            return NLLBEngine()
        elif engine_name == "deepseek":
            from src.pipeline.engines.translate_deepseek import DeepSeekEngine
            key = self._config["api_keys"].get("deepseek_api_key", "")
            logger.info("Using DeepSeek translate (key: %s...)", key[:10] if key else "NONE")
            return DeepSeekEngine(key)
        elif engine_name == "volcengine":
            from src.pipeline.engines.translate_volcengine import VolcengineTranslateEngine
            return VolcengineTranslateEngine(self._config["api_keys"].get("volcengine_access_key", ""))
        elif engine_name == "auto":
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
        engine_name = cfg["engine"]
        if engine_name == "edge-tts":
            from src.pipeline.engines.tts_edge import EdgeTTSEngine
            return EdgeTTSEngine(
                voice=cfg.get("voice", "zh-CN-XiaoxiaoNeural"),
                rate=cfg.get("rate", "+10%"),
                pitch=cfg.get("pitch", "+0Hz"),
            )
        elif engine_name == "pyttsx3":
            from src.pipeline.engines.tts_pyttsx3 import Pyttsx3Engine
            return Pyttsx3Engine()
        elif engine_name == "piper":
            from src.pipeline.engines.tts_piper import PiperTTSEngine
            return PiperTTSEngine()
        elif engine_name == "aliyun":
            from src.pipeline.engines.tts_aliyun import AliyunTTSEngine
            keys = self._config["api_keys"]
            return AliyunTTSEngine(keys.get("aliyun_access_key", ""), keys.get("aliyun_app_key", ""))
        elif engine_name == "iflytek":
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

    @staticmethod
    def _is_non_speech(text: str) -> bool:
        text = text.strip()
        if not text:
            return True
        if _NON_SPEECH_RE.match(text):
            return True
        words = set(re.findall(r"[\w一-鿿]+", text.lower()))
        if words and words <= _NON_SPEECH_KEYWORDS:
            return True
        return False

    # --- stage loops ---

    def _vad_loop(self) -> None:
        from collections import deque
        audio_buffer: deque = deque()
        audio_received = 0
        rel_start: float | None = None
        was_skipping = False  # track TTS gap for VAD/buffer reset

        self._vad.reset()

        while self._running:
            try:
                chunk: AudioChunk = self._audio_queue.get(timeout=0.5)
            except queue.Empty:
                continue

            # Skip audio during TTS playback to prevent feedback loop
            if self._tts_playing.is_set():
                was_skipping = True
                continue

            # After TTS gap, reset VAD and buffer so time domains stay aligned.
            # During the gap, VAD's _elapsed didn't advance but buffer timestamps
            # (wall-clock relative) jumped forward by the TTS duration.
            # Resetting both ensures VAD._elapsed and buffer timestamps share
            # the same relative reference starting from the next chunk.
            if was_skipping:
                was_skipping = False
                audio_buffer.clear()
                audio_received = 0
                rel_start = None  # next chunk will set new reference
                self._vad.reset()
                logger.debug("VAD: reset after TTS gap")

            audio_received += 1
            if audio_received == 1:
                logger.info("VAD: first audio chunk received (rate=%d, len=%d)",
                            chunk.sample_rate, len(chunk.data))
                rel_start = chunk.timestamp

            audio_np = np.frombuffer(chunk.data, dtype=np.float32)

            if audio_received % 200 == 0:
                rms = float(np.sqrt(np.mean(audio_np.astype(np.float64) ** 2)))
                peak = float(np.abs(audio_np).max())
                logger.info("VAD: %d chunks, rms=%.4f peak=%.4f threshold=%.4f",
                            audio_received, rms, peak, self._vad._threshold)
            if chunk.sample_rate != self._sample_rate:
                audio_np = self._resample(audio_np, chunk.sample_rate, self._sample_rate)

            # Use relative time (seconds since first chunk) so VAD and buffer use same time domain
            rel_time = chunk.timestamp - rel_start if rel_start else 0.0
            audio_buffer.append((rel_time, audio_np))
            cutoff = rel_time - 30.0
            while audio_buffer and audio_buffer[0][0] < cutoff:
                audio_buffer.popleft()

            speech_count = 0
            for seg in self._vad.process(audio_np, self._sample_rate):
                seg_audio = self._extract_audio(audio_buffer, seg.start_time, seg.end_time)
                if len(seg_audio) > 0:
                    rms = float(np.sqrt(np.mean(seg_audio.astype(np.float64) ** 2)))
                    # Skip near-silent segments — Whisper hallucinates on silence
                    if rms < 0.005 and len(seg_audio) < self._sample_rate * 1:
                        continue
                    speech_seg = SpeechSegment(
                        audio=seg_audio.tobytes(),
                        start_time=seg.start_time,
                        end_time=seg.end_time,
                    )
                    self._speech_queue.put(speech_seg)
                    speech_count += 1
                    if speech_count == 1:
                        logger.info("VAD: seg dur=%.2fs, audio_samples=%d, audio_rms=%.4f",
                                    seg.end_time - seg.start_time, len(seg_audio),
                                    float(np.sqrt(np.mean(seg_audio.astype(np.float64)**2))))
            if speech_count > 0:
                logger.info("VAD: detected %d speech segment(s)", speech_count)

    def _asr_loop(self) -> None:
        import time
        empty_count = 0
        error_count = 0
        _fallback_tried = False
        last_network_check = time.time()
        while self._running:
            try:
                segment = self._speech_queue.get(timeout=0.5)
            except queue.Empty:
                continue

            try:
                if self._asr is None:
                    self._asr = self._select_asr_engine()
                    logger.info("ASR engine loaded: %s", type(self._asr).__name__)

                # Periodically recheck network to switch back to online engines
                now = time.time()
                if (self._config["pipeline"]["asr"]["engine"] == "auto"
                        and not self._asr.is_online
                        and now - last_network_check > 60):
                    last_network_check = now
                    if self._check_network():
                        logger.info("ASR: network available, attempting online engine")
                        self._asr = None
                        _fallback_tried = False
                        empty_count = 0
                t0 = time.monotonic()
                text_segment = self._asr.recognize(segment)
                elapsed = time.monotonic() - t0
                error_count = 0  # reset on success
                if text_segment.text.strip():
                    if self._is_non_speech(text_segment.text):
                        logger.debug("ASR: skipped non-speech %r", text_segment.text[:60])
                    else:
                        logger.info("ASR (%.2fs): text=%r lang=%s conf=%.2f",
                                    elapsed, text_segment.text[:80], text_segment.lang, text_segment.confidence)
                        self._text_queue.put(text_segment)
                    empty_count = 0
                else:
                    empty_count += 1
                    logger.debug("ASR: empty recognition result, skipped (%d)", empty_count)
                    if (empty_count >= 3 and not _fallback_tried
                            and self._asr is not None and self._asr.is_online):
                        logger.warning("ASR: online engine failing, falling back to local sherpa-onnx")
                        from src.pipeline.engines.asr_sherpa_onnx import SherpaOnnxEngine
                        cfg = self._config["pipeline"]["asr"]
                        lang = cfg.get("language", "auto")
                        self._asr = SherpaOnnxEngine(
                            model_size=cfg.get("model", "distil-small"),
                            language=None if lang == "auto" else lang,
                            model_dir=cfg.get("model_dir", "models"),
                        )
                        _fallback_tried = True
                        empty_count = 0
                        logger.info("ASR engine loaded: %s", type(self._asr).__name__)
            except Exception as e:
                error_count += 1
                logger.error("ASR error (%d consecutive): %s: %s", error_count, type(e).__name__, e)
                if error_count >= 5:
                    logger.warning("ASR: too many errors, resetting engine")
                    self._asr = None
                    error_count = 0
                    _fallback_tried = False  # allow fallback on next attempt

    def _translate_loop(self) -> None:
        import time
        error_count = 0
        last_network_check = time.time()
        while self._running:
            try:
                segment = self._text_queue.get(timeout=0.5)
            except queue.Empty:
                continue

            try:
                if self._translator is None:
                    self._translator = self._select_translate_engine()
                    logger.info("Translation engine loaded: %s", type(self._translator).__name__)

                # Periodically recheck network for auto mode
                now = time.time()
                if (self._config["pipeline"]["translation"]["engine"] == "auto"
                        and not self._translator.is_online
                        and now - last_network_check > 60):
                    last_network_check = now
                    if self._check_network():
                        logger.info("Translation: network available, attempting online engine")
                        self._translator = None
                        error_count = 0
                t0 = time.monotonic()
                translated = self._translator.translate(segment)
                elapsed = time.monotonic() - t0
                error_count = 0  # reset on success
                logger.info("Translate (%.2fs): %r → %r", elapsed, segment.text[:60], translated.translated[:60])
                self._translated_queue.put(translated)
            except Exception as e:
                error_count += 1
                logger.error("Translation error (%d consecutive): %s: %s", error_count, type(e).__name__, e)
                if error_count >= 5:
                    logger.warning("Translation: too many errors, resetting engine")
                    self._translator = None
                    error_count = 0

    def _output_loop(self) -> None:
        while self._running:
            try:
                segment = self._translated_queue.get(timeout=0.5)
            except queue.Empty:
                continue

            logger.info("Output: subtitle → %r", segment.translated[:60])
            self.subtitle_queue.put(segment)

            if self._tts_enabled:
                if self._tts is None:
                    self._tts = self._select_tts_engine()
                    if self._tts:
                        logger.info("TTS engine loaded: %s", type(self._tts).__name__)
                if self._tts is not None:
                    t = threading.Thread(target=self._tts_worker, args=(segment,), daemon=True)
                    t.start()

    def _tts_worker(self, segment) -> None:
        import time
        try:
            self._tts_playing.set()  # pause VAD before synthesis+playback
            t0 = time.monotonic()
            playback = self._tts.synthesize(segment)
            synth_time = time.monotonic() - t0
            if playback.audio:
                logger.info("TTS (%.2fs synth): playing %d bytes PCM (%d Hz, %d ch)",
                            synth_time, len(playback.audio), playback.sample_rate, playback.channels)
                if self._config["pipeline"]["tts"].get("duck_original", True):
                    self._duck_system_audio()
                self._get_audio_ctrl().play_audio(playback.audio,
                               sample_rate=playback.sample_rate,
                               channels=playback.channels)
            else:
                logger.warning("TTS: empty audio for %r", segment.translated[:40])
        except Exception as e:
            logger.error("TTS error: %s: %s", type(e).__name__, e)
        finally:
            self._restore_system_audio()
            self._tts_playing.clear()

    def _get_audio_ctrl(self):
        if not hasattr(self, '_audio_ctrl'):
            from src.pipeline.audio_controller import AudioController
            self._audio_ctrl = AudioController()
        return self._audio_ctrl

    def _duck_system_audio(self) -> None:
        try:
            self._get_audio_ctrl().duck()
        except Exception as e:
            logger.warning("Audio ducking failed: %s", e)

    def _restore_system_audio(self) -> None:
        try:
            if hasattr(self, '_audio_ctrl'):
                self._audio_ctrl.restore()
        except Exception as e:
            logger.warning("Audio restore failed: %s", e)

    def _play_with_ducking(self, playback) -> None:
        try:
            self._get_audio_ctrl().play_audio(playback.audio,
                           sample_rate=playback.sample_rate,
                           channels=playback.channels)
        except Exception as e:
            logger.error("Audio playback error: %s: %s", type(e).__name__, e)
        finally:
            self._restore_system_audio()
            self._tts_playing.clear()
