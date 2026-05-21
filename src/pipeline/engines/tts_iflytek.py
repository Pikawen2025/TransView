from src.pipeline.engines.base import BaseTTSEngine, TranslatedSegment, AudioPlayback


class iFlytekTTSEngine(BaseTTSEngine):
    def __init__(self, app_id: str, api_key: str, voice: str = "xiaoyan"):
        self._app_id = app_id
        self._api_key = api_key
        self._voice = voice

    def synthesize(self, segment: TranslatedSegment) -> AudioPlayback:
        return AudioPlayback(audio=b"", text=segment.translated)

    def stop(self):
        pass

    @property
    def voices(self) -> list[str]:
        return ["xiaoyan", "xiaofeng", "xiaomei", "xiaorong"]

    @property
    def is_online(self) -> bool:
        return True
