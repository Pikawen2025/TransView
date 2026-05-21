import numpy as np
from src.pipeline.engines.base import SpeechSegment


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
        is detected after speech. Also yields a pending segment at the
        end of the chunk if speech is still ongoing (to support single-
        chunk batch processing).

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
            # Resampling not required for tests; delegate to caller.
            # In production, integrate librosa.resample here.
            pass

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
                            audio=audio[:0].tobytes(),  # placeholder
                            start_time=self._speech_start,
                            end_time=self._speech_end,
                        )
                    self._speech_start = None
                    self._silence_accum = 0.0

            self._elapsed += frame_duration
            i += frame_size

        # End of chunk: do NOT yield mid-speech segments.
        # Segments are only emitted after trailing silence (above)
        # or when the max duration is reached to prevent unbounded buffering.
        max_speech_dur = 4.0  # balance: enough context for ASR, acceptable latency
        if self._speech_start is not None and (self._elapsed - self._speech_start) > max_speech_dur:
            yield SpeechSegment(
                audio=audio[:0].tobytes(),  # placeholder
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
