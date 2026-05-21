import requests
from src.pipeline.engines.base import BaseTranslateEngine, TextSegment, TranslatedSegment


class VolcengineTranslateEngine(BaseTranslateEngine):
    def __init__(self, access_key: str, secret_key: str = ""):
        self._access_key = access_key
        self._secret_key = secret_key
        self._endpoint = "https://translate.volcengineapi.com/"

    def translate(self, segment: TextSegment) -> TranslatedSegment:
        payload = {
            "SourceLanguage": segment.lang,
            "TargetLanguage": "zh",
            "TextList": [segment.text],
        }
        resp = requests.post(
            self._endpoint,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self._access_key}",
            },
            json=payload,
            timeout=10,
        )
        data = resp.json()
        translated = data.get("TranslationList", [{}])[0].get("Translation", "")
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
        return True
