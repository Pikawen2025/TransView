from unittest.mock import patch, MagicMock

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


def test_recognize_english_speech(engine):
    sr = 16000
    duration = 2
    audio = (np.random.randn(sr * duration) * 0.1).astype(np.float32)
    segment = SpeechSegment(
        audio=audio.tobytes(),
        start_time=0.0,
        end_time=duration,
    )

    mock_seg = MagicMock()
    mock_seg.text = "hello world"
    mock_seg.no_speech_prob = 0.1
    mock_info = MagicMock()
    mock_info.language = "en"
    mock_info.language_probability = 0.95
    engine._model.transcribe.return_value = ([mock_seg], mock_info)

    result = engine.recognize(segment)
    assert isinstance(result.text, str)
    assert result.text == "hello world"
    assert result.lang == "en"
    assert result.confidence == 0.95
