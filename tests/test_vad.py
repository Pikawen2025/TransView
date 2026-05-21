import numpy as np
from src.pipeline.vad import VoiceActivityDetector


def test_vad_detects_speech():
    np.random.seed(42)
    detector = VoiceActivityDetector(sensitivity=0.5, silence_duration=0.3)
    sr = 16000
    speech = (np.random.randn(sr * 2) * 0.3).astype(np.float32)
    segments = list(detector.process(speech, sr))
    assert len(segments) >= 1


def test_vad_ignores_silence():
    detector = VoiceActivityDetector(sensitivity=0.5, silence_duration=0.3)
    sr = 16000
    silence = (np.random.randn(sr * 2) * 0.01).astype(np.float32)
    segments = list(detector.process(silence, sr))
    assert len(segments) == 0


def test_vad_timestamps_monotonic():
    detector = VoiceActivityDetector(sensitivity=0.5, silence_duration=0.3)
    sr = 16000
    audio = np.concatenate([
        np.zeros(sr // 2),
        (np.random.randn(sr) * 0.4).astype(np.float32),
        np.zeros(sr // 2),
        (np.random.randn(sr) * 0.4).astype(np.float32),
    ])
    segments = list(detector.process(audio, sr))
    for i in range(len(segments) - 1):
        assert segments[i].end_time <= segments[i + 1].start_time
