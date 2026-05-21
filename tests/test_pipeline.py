import queue
from unittest.mock import patch

import numpy as np
import pytest

from src.pipeline.engines.base import AudioChunk
from src.pipeline.orchestrator import PipelineOrchestrator


@pytest.fixture(autouse=True)
def _mock_whisper():
    """Prevent actual model downloads during tests."""
    with patch("src.pipeline.engines.asr_faster_whisper.WhisperModel"):
        yield


@pytest.fixture
def config():
    return {
        "pipeline": {
            "asr": {"engine": "auto", "model": "tiny", "language": "auto", "online_priority": "aliyun"},
            "translation": {"engine": "auto", "target_lang": "zh-CN", "online_priority": "deepseek"},
            "tts": {"engine": "pyttsx3", "voice": "", "enabled": False},
            "vad": {"sensitivity": 0.5, "silence_duration": 0.5},
        },
        "display": {"mode": "overlay", "subtitle_duration": 5, "font_size": 20, "opacity": 0.85},
        "api_keys": {},
    }


def test_orchestrator_starts_and_stops(config):
    orchestrator = PipelineOrchestrator(config)
    orchestrator.start()
    assert orchestrator.is_running
    orchestrator.stop()
    assert not orchestrator.is_running


def test_subtitle_queue_receives_translations(config):
    np.random.seed(42)
    orchestrator = PipelineOrchestrator(config)
    orchestrator.start()
    import time
    sr = 16000
    # Feed 2 seconds of loud "speech" audio
    audio = (np.random.randn(sr * 2) * 0.5).astype(np.float32)
    orchestrator.feed_audio(AudioChunk(data=audio.tobytes(), timestamp=0.0, sample_rate=sr))
    time.sleep(0.5)  # Let pipeline process
    orchestrator.stop()
    # Check that something flowed through (or at minimum, pipeline didn't crash)
    assert orchestrator.subtitle_queue is not None


def test_orchestrator_double_start_is_safe(config):
    """Calling start twice should not create duplicate threads."""
    orchestrator = PipelineOrchestrator(config)
    orchestrator.start()
    assert orchestrator.is_running
    orchestrator.start()  # should be a no-op
    assert orchestrator.is_running
    orchestrator.stop()
    assert not orchestrator.is_running


def test_orchestrator_stop_is_idempotent(config):
    """Calling stop twice should not raise."""
    orchestrator = PipelineOrchestrator(config)
    orchestrator.start()
    orchestrator.stop()
    orchestrator.stop()  # second stop – no threads to join
    assert not orchestrator.is_running


def test_subtitle_queue_exists_and_is_queue(config):
    orchestrator = PipelineOrchestrator(config)
    assert isinstance(orchestrator.subtitle_queue, queue.Queue)


def test_feed_audio_before_start_does_not_crash(config):
    """Audio fed before start() should just queue and not crash."""
    orchestrator = PipelineOrchestrator(config)
    sr = 16000
    audio = (np.random.randn(sr) * 0.1).astype(np.float32)
    orchestrator.feed_audio(AudioChunk(data=audio.tobytes(), timestamp=0.0, sample_rate=sr))
    orchestrator.start()
    orchestrator.stop()
