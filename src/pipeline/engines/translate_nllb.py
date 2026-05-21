from src.pipeline.engines.base import BaseTranslateEngine, TextSegment, TranslatedSegment


class NLLBEngine(BaseTranslateEngine):
    def __init__(self, model_name: str = "facebook/nllb-200-distilled-600M"):
        self._model_name = model_name
        self._model = None
        self._tokenizer = None

    def _ensure_loaded(self):
        if self._model is None:
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
            self._model = AutoModelForSeq2SeqLM.from_pretrained(self._model_name)
            self._tokenizer = AutoTokenizer.from_pretrained(self._model_name)

    def _get_nllb_code(self, lang: str) -> str:
        codes = {"en": "eng_Latn", "zh": "zho_Hans", "ja": "jpn_Jpan",
                 "ko": "kor_Hang", "fr": "fra_Latn", "de": "deu_Latn"}
        return codes.get(lang, "eng_Latn")

    def translate(self, segment: TextSegment) -> TranslatedSegment:
        self._ensure_loaded()
        src_code = self._get_nllb_code(segment.lang)
        self._tokenizer.src_lang = src_code
        inputs = self._tokenizer(segment.text, return_tensors="pt")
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
        return [self.translate(seg) for seg in segments]

    @property
    def supported_pairs(self) -> list[tuple[str, str]]:
        return [("en", "zh"), ("ja", "zh"), ("ko", "zh"), ("fr", "zh"), ("de", "zh")]

    @property
    def is_online(self) -> bool:
        return False
