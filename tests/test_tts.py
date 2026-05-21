import pytest
from src.pipeline.engines.base import TranslatedSegment
from src.pipeline.engines.tts_pyttsx3 import Pyttsx3Engine


def test_pyttsx3_engine_creation():
    engine = Pyttsx3Engine()
    assert engine.is_online is False
    assert len(engine.voices) > 0


def test_pyttsx3_synthesize():
    engine = Pyttsx3Engine()
    segment = TranslatedSegment(
        original="hello", translated="你好",
        lang_from="en", lang_to="zh",
        start_time=0.0, end_time=1.0,
    )
    result = engine.synthesize(segment)
    assert len(result.audio) > 0
    assert result.is_complete
    assert result.text == "你好"


def test_pyttsx3_synthesize_returns_bytes():
    engine = Pyttsx3Engine()
    segment = TranslatedSegment(
        original="test", translated="テスト",
        lang_from="en", lang_to="ja",
        start_time=0.0, end_time=1.0,
    )
    result = engine.synthesize(segment)
    assert isinstance(result.audio, bytes)
    assert len(result.audio) > 0
