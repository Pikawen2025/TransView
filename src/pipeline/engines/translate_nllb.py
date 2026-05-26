import os
import logging
import torch
from src.pipeline.engines.base import BaseTranslateEngine, TextSegment, TranslatedSegment

logger = logging.getLogger("pipeline")

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


class NLLBEngine(BaseTranslateEngine):
    def __init__(self, model_name: str = "facebook/nllb-200-distilled-600M"):
        self._model_name = model_name
        self._model = None
        self._tokenizer = None

    def _ensure_loaded(self):
        if self._model is not None:
            return
        import time
        t0 = time.monotonic()
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        logger.info("NLLB: loading model %s...", self._model_name)
        self._tokenizer = AutoTokenizer.from_pretrained(self._model_name)
        self._model = AutoModelForSeq2SeqLM.from_pretrained(
            self._model_name,
            dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        )
        self._model.eval()
        if torch.cuda.is_available():
            self._model = self._model.cuda()
            logger.info("NLLB: using GPU (float16)")
        # torch.compile for faster inference (PyTorch 2.0+)
        try:
            self._model = torch.compile(self._model, mode="reduce-overhead")
            logger.info("NLLB: torch.compile enabled")
        except Exception as e:
            logger.debug("NLLB: torch.compile unavailable: %s", e)
        logger.info("NLLB: model ready (%.1fs)", time.monotonic() - t0)

    def _get_nllb_code(self, lang: str) -> str:
        codes = {"en": "eng_Latn", "zh": "zho_Hans", "ja": "jpn_Jpan",
                 "ko": "kor_Hang", "fr": "fra_Latn", "de": "deu_Latn"}
        return codes.get(lang, "eng_Latn")

    def translate(self, segment: TextSegment) -> TranslatedSegment:
        self._ensure_loaded()
        src_code = self._get_nllb_code(segment.lang)
        self._tokenizer.src_lang = src_code
        inputs = self._tokenizer(segment.text, return_tensors="pt")
        if torch.cuda.is_available():
            inputs = {k: v.cuda() for k, v in inputs.items()}
        with torch.no_grad():
            translated_tokens = self._model.generate(
                **inputs, forced_bos_token_id=self._tokenizer.convert_tokens_to_ids("zho_Hans"),
                max_length=256
            )
        translated = self._tokenizer.decode(translated_tokens[0], skip_special_tokens=True)
        return TranslatedSegment(
            original=segment.text, translated=translated,
            lang_from=segment.lang, lang_to="zh",
            start_time=segment.start_time, end_time=segment.end_time,
        )

    def translate_batch(self, segments: list[TextSegment]) -> list[TranslatedSegment]:
        if not segments:
            return []
        self._ensure_loaded()
        src_code = self._get_nllb_code(segments[0].lang)
        self._tokenizer.src_lang = src_code
        texts = [s.text for s in segments]
        inputs = self._tokenizer(texts, return_tensors="pt", padding=True, truncation=True)
        if torch.cuda.is_available():
            inputs = {k: v.cuda() for k, v in inputs.items()}
        with torch.no_grad():
            translated_tokens = self._model.generate(
                **inputs, forced_bos_token_id=self._tokenizer.convert_tokens_to_ids("zho_Hans"),
                max_length=256
            )
        translations = self._tokenizer.batch_decode(translated_tokens, skip_special_tokens=True)
        return [
            TranslatedSegment(
                original=seg.text, translated=trans,
                lang_from=seg.lang, lang_to="zh",
                start_time=seg.start_time, end_time=seg.end_time,
            )
            for seg, trans in zip(segments, translations)
        ]

    @property
    def supported_pairs(self) -> list[tuple[str, str]]:
        return [("en", "zh"), ("ja", "zh"), ("ko", "zh"), ("fr", "zh"), ("de", "zh")]

    @property
    def is_online(self) -> bool:
        return False
