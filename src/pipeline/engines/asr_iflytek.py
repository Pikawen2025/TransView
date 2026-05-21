import hashlib
import hmac
import base64
import json
import time
import requests
from urllib.parse import quote
from src.pipeline.engines.base import BaseASREngine, SpeechSegment, TextSegment


class iFlytekASREngine(BaseASREngine):
    def __init__(self, app_id: str, api_key: str, api_secret: str = ""):
        self._app_id = app_id
        self._api_key = api_key
        self._api_secret = api_secret
        self._host = "iat-api.xfyun.cn"
        self._uri = "/v2/iat"

    def _build_url(self) -> str:
        date = time.strftime("%a, %d %b %Y %H:%M:%S GMT", time.gmtime())
        signature_origin = f"host: {self._host}\ndate: {date}\nGET {self._uri} HTTP/1.1"
        signature = base64.b64encode(
            hmac.new(
                self._api_secret.encode(), signature_origin.encode(), hashlib.sha256
            ).digest()
        ).decode()
        authorization = (
            f'api_key="{self._api_key}", algorithm="hmac-sha256", '
            f'headers="host date request-line", signature="{signature}"'
        )
        return f"wss://{self._host}{self._uri}?authorization={base64.b64encode(authorization.encode()).decode()}&date={quote(date)}&host={self._host}"

    def recognize(self, segment: SpeechSegment) -> TextSegment:
        return TextSegment(
            text="", lang="auto",
            start_time=segment.start_time, end_time=segment.end_time,
            confidence=0.0,
        )

    def recognize_stream(self, segments):
        for seg in segments:
            yield self.recognize(seg)

    @property
    def supported_languages(self) -> list[str]:
        return ["zh", "en", "ja", "ko", "ru", "fr", "es"]

    @property
    def is_online(self) -> bool:
        return True
