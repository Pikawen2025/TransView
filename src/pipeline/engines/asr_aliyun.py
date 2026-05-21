import json
import time
import logging
import urllib.parse
import numpy as np
import requests
import hashlib
import hmac
import base64
import uuid
from src.pipeline.engines.base import BaseASREngine, SpeechSegment, TextSegment

logger = logging.getLogger("pipeline")


class AliyunASREngine(BaseASREngine):
    """Aliyun NLS file recognition ASR engine.

    Obtains a token via the NLS meta API using Aliyun OpenAPI signing,
    then POSTs PCM 16-bit 16kHz mono audio to the file transcription endpoint.
    """

    META_ENDPOINT = "https://nls-meta.cn-shanghai.aliyuncs.com"
    GATEWAY = "https://nls-gateway-cn-shanghai.aliyuncs.com/stream/v1/asr"

    def __init__(self, access_key_id: str, access_key_secret: str,
                 app_key: str = ""):
        self._ak_id = access_key_id
        self._ak_secret = access_key_secret
        self._app_key = app_key
        self._token: str | None = None
        self._token_expiry: float = 0.0

    def _sign_request(self, method: str, params: dict) -> str:
        """Compute Aliyun OpenAPI HMAC-SHA1 signature."""
        sorted_params = sorted(params.items(), key=lambda x: x[0])
        canonical_qs = urllib.parse.urlencode(sorted_params)
        string_to_sign = f"{method}&%2F&" + urllib.parse.quote(
            canonical_qs, safe='')
        key = self._ak_secret + "&"
        sig = hmac.new(key.encode(), string_to_sign.encode(), hashlib.sha1)
        return base64.b64encode(sig.digest()).decode()

    def _fetch_token(self) -> str:
        """Obtain an NLS access token from the meta API.

        Tokens are cached until 60 s before expiry.
        """
        if self._token and time.time() < self._token_expiry - 60:
            return self._token

        params = {
            "AccessKeyId": self._ak_id,
            "Action": "CreateToken",
            "Format": "JSON",
            "RegionId": "cn-shanghai",
            "SignatureMethod": "HMAC-SHA1",
            "SignatureNonce": str(uuid.uuid4()),
            "SignatureVersion": "1.0",
            "Timestamp": time.strftime(
                "%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "Version": "2019-02-28",
        }
        params["Signature"] = self._sign_request("GET", params)

        url = self.META_ENDPOINT + "/?" + urllib.parse.urlencode(params)
        resp = requests.get(url, timeout=10)
        body = resp.json()
        logger.debug("Aliyun token response: %s",
                      json.dumps(body, ensure_ascii=False)[:300])

        token_info = body.get("Token", {})
        self._token = token_info.get("Id", "")
        if not self._token:
            raise RuntimeError(
                f"Failed to get Aliyun NLS token: {body}")

        expire_ts = token_info.get("ExpireTime", 0)
        self._token_expiry = expire_ts / 1000.0 if expire_ts > 1e10 else expire_ts
        logger.info("Aliyun NLS token obtained, expires at %s",
                     time.strftime("%H:%M:%S",
                                   time.localtime(self._token_expiry)))
        return self._token

    def _convert_audio(self, raw_bytes: bytes) -> bytes:
        """Convert float32 audio bytes to PCM 16-bit little-endian."""
        arr = np.frombuffer(raw_bytes, dtype=np.float32)
        arr = np.clip(arr * 32767, -32768, 32767)
        return arr.astype(np.int16).tobytes()

    def recognize(self, segment: SpeechSegment) -> TextSegment:
        try:
            token = self._fetch_token()
        except Exception as e:
            logger.error("Aliyun token error: %s", e)
            return TextSegment(
                text="", lang="auto",
                start_time=segment.start_time, end_time=segment.end_time,
                confidence=0.0,
            )

        task_id = str(uuid.uuid4())
        headers = {
            "X-NLS-Token": token,
            "Content-Type": "application/octet-stream",
        }
        pcm_audio = self._convert_audio(segment.audio)
        url = f"{self.GATEWAY}?appkey={self._app_key}&task_id={task_id}&sample_rate=16000&format=pcm"
        logger.debug("Aliyun ASR: sending %d bytes PCM to %s",
                      len(pcm_audio), url[:100])
        resp = requests.post(url, data=pcm_audio, headers=headers, timeout=15)
        result = resp.json()
        logger.debug("Aliyun ASR response status=%d body=%s",
                      resp.status_code,
                      json.dumps(result, ensure_ascii=False)[:300])
        text = result.get("result", "")
        if not text:
            msg = result.get("message", result.get("error_msg", ""))
            if msg:
                logger.error("Aliyun ASR error: %s", msg)
        return TextSegment(
            text=text, lang="auto",
            start_time=segment.start_time, end_time=segment.end_time,
            confidence=0.9 if text else 0.0,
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
