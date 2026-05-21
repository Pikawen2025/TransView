import json
import time
import requests
import hashlib
import hmac
import base64
import uuid
from src.pipeline.engines.base import BaseASREngine, SpeechSegment, TextSegment


class AliyunASREngine(BaseASREngine):
    def __init__(self, access_key: str, app_key: str):
        self._access_key = access_key
        self._app_key = app_key
        self._endpoint = "https://nls-gateway-cn-shanghai.aliyuncs.com/stream/v1/asr"

    def _build_token(self) -> str:
        ts = str(int(time.time()))
        sign_str = f"{self._access_key}{ts}"
        sign = hmac.new(
            self._access_key.encode(), sign_str.encode(), hashlib.sha1
        ).digest()
        return base64.b64encode(sign).decode()

    def recognize(self, segment: SpeechSegment) -> TextSegment:
        token = self._build_token()
        task_id = str(uuid.uuid4())
        headers = {
            "X-NLS-Token": token,
            "Content-Type": "application/octet-stream",
        }
        url = f"{self._endpoint}?appkey={self._app_key}&task_id={task_id}"
        resp = requests.post(url, data=segment.audio, headers=headers, timeout=10)
        result = resp.json()
        text = result.get("result", "")
        return TextSegment(
            text=text, lang="auto",
            start_time=segment.start_time, end_time=segment.end_time,
            confidence=0.9,
        )

    def recognize_stream(self, segments):
        for seg in segments:
            yield self.recognize(seg)

    @property
    def supported_languages(self) -> list[str]:
        return ["zh", "en", "ja", "ko", "yue", "ru", "fr"]

    @property
    def is_online(self) -> bool:
        return True
