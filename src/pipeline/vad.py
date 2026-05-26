import logging
import numpy as np
from src.pipeline.engines.base import SpeechSegment

logger = logging.getLogger("pipeline")


def _highpass_filter(audio: np.ndarray, sample_rate: int, cutoff: float = 100.0) -> np.ndarray:
    """First-order high-pass filter to remove low-frequency background noise (music, rumble)."""
    try:
        from scipy.signal import lfilter, butter
        b, a = butter(1, cutoff / (sample_rate / 2), btype='high')
        return lfilter(b, a, audio).astype(np.float32)
    except ImportError:
        # Vectorized FIR high-pass: subtract moving average (removes DC/low-freq)
        window = max(3, int(sample_rate / cutoff))
        if window % 2 == 0:
            window += 1
        kernel = np.ones(window, dtype=np.float64) / window
        smoothed = np.convolve(audio.astype(np.float64), kernel, mode='same')
        return (audio - smoothed).astype(np.float32)


class VoiceActivityDetector:
    """Energy-based voice activity detector for streaming audio.

    Processes audio in frames, tracks speech/silence state transitions,
    and yields SpeechSegment objects when complete utterances are detected.
    """

    FRAME_SIZE: int = 512  # ~32ms at 16kHz

    def __init__(self, sensitivity: float = 0.5, silence_duration: float = 0.5):
        self.sensitivity = sensitivity
        self.silence_duration = silence_duration
        self._threshold = 0.003 + (1.0 - sensitivity) * 0.010
        self._sample_rate = 16000
        self._elapsed: float = 0.0
        self._speech_start: float | None = None
        self._speech_end: float = 0.0
        self._silence_accum: float = 0.0

    def process(self, audio: np.ndarray, sample_rate: int = 16000):
        """Process an audio chunk and yield completed SpeechSegments.

        Yields a segment when trailing silence of sufficient duration
        is detected after speech.

        Parameters
        ----------
        audio : np.ndarray
            Mono float32 audio samples in [-1, 1].
        sample_rate : int
            Sample rate of the audio (default 16000).

        Yields
        ------
        SpeechSegment
            A detected speech segment with start_time and end_time.
        """
        if sample_rate != self._sample_rate:
            logger.warning("VAD: expected sample_rate=%d, got=%d (caller should resample)",
                           self._sample_rate, sample_rate)

        # High-pass filter: remove low-frequency background noise (music, rumble)
        # 100Hz cutoff preserves speech (male fundamental ~85Hz) while cutting bass-heavy music
        audio = _highpass_filter(audio, sample_rate, cutoff=100.0)

        frame_size = self.FRAME_SIZE
        i = 0
        while i < len(audio):
            frame = audio[i:i + frame_size]
            frame_duration = len(frame) / sample_rate
            energy = np.sqrt(np.mean(frame.astype(np.float64) ** 2))

            is_speech = energy > self._threshold

            if is_speech:
                if self._speech_start is None:
                    self._speech_start = self._elapsed
                self._speech_end = self._elapsed + frame_duration
                self._silence_accum = 0.0
            elif self._speech_start is not None:
                self._silence_accum += frame_duration
                if self._silence_accum >= self.silence_duration:
                    if self._speech_end - self._speech_start > 0.15:
                        yield SpeechSegment(
                            audio=audio[:0].tobytes(),
                            start_time=self._speech_start,
                            end_time=self._speech_end,
                        )
                    self._speech_start = None
                    self._silence_accum = 0.0

            self._elapsed += frame_duration
            i += frame_size

        # End of chunk: only yield if max duration reached to prevent unbounded buffering.
        max_speech_dur = 4.0
        if self._speech_start is not None and (self._elapsed - self._speech_start) > max_speech_dur:
            yield SpeechSegment(
                audio=audio[:0].tobytes(),
                start_time=self._speech_start,
                end_time=self._elapsed,
            )
            self._speech_start = None
            self._silence_accum = 0.0

    def flush(self):
        """Flush any pending speech segment at end of stream.

        Yields
        ------
        SpeechSegment
            The final pending speech segment, if any.
        """
        if self._speech_start is not None and (self._elapsed - self._speech_start) > 0.2:
            yield SpeechSegment(
                audio=b"",
                start_time=self._speech_start,
                end_time=self._elapsed,
            )
            self._speech_start = None
            self._silence_accum = 0.0

    def reset(self) -> None:
        """Reset internal state for a new stream."""
        self._elapsed = 0.0
        self._speech_start = None
        self._speech_end = 0.0
        self._silence_accum = 0.0
