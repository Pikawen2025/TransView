import json
import time
import requests
import hashlib
import hmac
import base64
import uuid
from src.pipeline.engines.base import BaseTTSEngine, TranslatedSegment, AudioPlayback


class AliyunTTSEngine(BaseTTSEngine):
    def __init__(self, access_key: str, app_key: str, voice: str = "xiaoyun"):
        self._access_key = access_key
        self._app_key = app_key
        self._voice = voice
        self._endpoint = "https://nls-gateway-cn-shanghai.aliyuncs.com/stream/v1/tts"

    def synthesize(self, segment: TranslatedSegment) -> AudioPlayback:
        token = self._build_token()
        task_id = str(uuid.uuid4())
        headers = {"X-NLS-Token": token, "Content-Type": "application/json"}
        body = {
            "appkey": self._app_key,
            "text": segment.translated,
            "token": token,
            "format": "wav",
            "voice": self._voice,
            "task_id": task_id,
        }
        url = f"{self._endpoint}?appkey={self._app_key}&task_id={task_id}"
        resp = requests.post(url, json=body, headers=headers, timeout=10)
        return AudioPlayback(audio=resp.content, text=segment.translated)

    def _build_token(self) -> str:
        ts = str(int(time.time()))
        sign = hmac.new(
            self._access_key.encode(), ts.encode(), hashlib.sha1
        ).digest()
        return base64.b64encode(sign).decode()

    def stop(self):
        pass

    @property
    def voices(self) -> list[str]:
        return ["xiaoyun", "xiaogang", "ruoxi", "siyue"]

    @property
    def is_online(self) -> bool:
        return True
