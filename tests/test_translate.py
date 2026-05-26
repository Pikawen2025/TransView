from unittest.mock import patch, MagicMock
import numpy as np
import pytest
from src.pipeline.engines.base import TextSegment
from src.pipeline.engines.translate_nllb import NLLBEngine


def test_nllb_engine_creation():
    engine = NLLBEngine()
    assert engine.is_online is False
    assert ("en", "zh") in engine.supported_pairs
    assert ("ja", "zh") in engine.supported_pairs
    assert ("ko", "zh") in engine.supported_pairs
    assert ("fr", "zh") in engine.supported_pairs
    assert ("de", "zh") in engine.supported_pairs


def test_nllb_language_code_mapping():
    engine = NLLBEngine()
    assert engine._get_nllb_code("en") == "eng_Latn"
    assert engine._get_nllb_code("zh") == "zho_Hans"
    assert engine._get_nllb_code("ja") == "jpn_Jpan"
    assert engine._get_nllb_code("ko") == "kor_Hang"
    assert engine._get_nllb_code("fr") == "fra_Latn"
    assert engine._get_nllb_code("de") == "deu_Latn"
    assert engine._get_nllb_code("unknown") == "eng_Latn"


def test_nllb_translate_batch_trivial():
    """Test batch translation without loading the model (mock)."""
    engine = NLLBEngine()
    segments = [
        TextSegment(text="hello", lang="en", start_time=0.0, end_time=1.0),
        TextSegment(text="world", lang="en", start_time=1.0, end_time=2.0),
    ]

    with patch.object(engine, "translate", return_value=type("obj", (object,), {
        "original": "hello",
        "translated": "你好",
        "lang_from": "en",
        "lang_to": "zh",
        "start_time": 0.0,
        "end_time": 1.0,
    })) as mock_translate:
        results = engine.translate_batch(segments)
        assert len(results) == 2
        assert mock_translate.call_count == 2


def test_nllb_english_to_chinese():
    engine = NLLBEngine()
    segment = TextSegment(text="hello world", lang="en", start_time=0.0, end_time=1.0)

    mock_tokenizer = MagicMock()
    mock_tokenizer.src_lang = None
    mock_tokenizer.return_value = {"input_ids": MagicMock()}
    mock_tokenizer.convert_tokens_to_ids.return_value = 256048

    mock_model = MagicMock()
    mock_model.generate.return_value = np.array([[256048, 5, 6]])

    engine._model = mock_model
    engine._tokenizer = mock_tokenizer
    mock_tokenizer.decode.return_value = "你好世界"

    result = engine.translate(segment)
    assert result.lang_to == "zh"
    assert result.translated == "你好世界"
    assert result.original == "hello world"
