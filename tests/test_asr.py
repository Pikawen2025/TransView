from unittest.mock import patch

import numpy as np
import pytest
from src.pipeline.engines.base import SpeechSegment
from src.pipeline.engines.asr_faster_whisper import FasterWhisperEngine


@pytest.fixture
def engine():
    with patch("src.pipeline.engines.asr_faster_whisper.WhisperModel"):
        return FasterWhisperEngine(model_size="tiny")


def test_engine_creation(engine):
    assert engine.is_online is False
    assert "en" in engine.supported_languages


@pytest.mark.skip(reason="model download required")
def test_recognize_english_speech(engine):
    sr = 16000
    duration = 2
    audio = (np.random.randn(sr * duration) * 0.1).astype(np.float32)
    segment = SpeechSegment(
        audio=audio.tobytes(),
        start_time=0.0,
        end_time=duration,
    )
    result = engine.recognize(segment)
    assert isinstance(result.text, str)
    assert result.lang in engine.supported_languages
    assert result.confidence >= 0.0
