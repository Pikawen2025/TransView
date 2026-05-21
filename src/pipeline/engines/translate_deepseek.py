import requests
from src.pipeline.engines.base import BaseTranslateEngine, TextSegment, TranslatedSegment


class DeepSeekEngine(BaseTranslateEngine):
    def __init__(self, api_key: str):
        self._api_key = api_key
        self._endpoint = "https://api.deepseek.com/v1/chat/completions"

    def translate(self, segment: TextSegment) -> TranslatedSegment:
        prompt = f"Translate the following text from {segment.lang} to Simplified Chinese. Output only the translation, no explanation.\n\n{segment.text}"
        resp = requests.post(
            self._endpoint,
            headers={"Authorization": f"Bearer {self._api_key}", "Content-Type": "application/json"},
            json={
                "model": "deepseek-chat",
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.1,
                "max_tokens": 512,
            },
            timeout=15,
        )
        translated = resp.json()["choices"][0]["message"]["content"].strip()
        return TranslatedSegment(
            original=segment.text, translated=translated,
            lang_from=segment.lang, lang_to="zh",
            start_time=segment.start_time, end_time=segment.end_time,
        )

    def translate_batch(self, segments: list[TextSegment]) -> list[TranslatedSegment]:
        return [self.translate(seg) for seg in segments]

    @property
    def supported_pairs(self) -> list[tuple[str, str]]:
        return [("en", "zh"), ("ja", "zh"), ("ko", "zh"), ("fr", "zh"), ("de", "zh"), ("es", "zh")]

    @property
    def is_online(self) -> bool:
        return True
