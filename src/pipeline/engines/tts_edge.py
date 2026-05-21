import asyncio
import io
from src.pipeline.engines.base import BaseTTSEngine, TranslatedSegment, AudioPlayback


class EdgeTTSEngine(BaseTTSEngine):
    def __init__(self, voice: str = "zh-CN-XiaoxiaoNeural"):
        self._voice = voice

    def synthesize(self, segment: TranslatedSegment) -> AudioPlayback:
        return asyncio.run(self._async_synthesize(segment))

    async def _async_synthesize(self, segment: TranslatedSegment) -> AudioPlayback:
        import edge_tts
        communicate = edge_tts.Communicate(segment.translated, self._voice)
        buf = io.BytesIO()
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                buf.write(chunk["data"])
        return AudioPlayback(audio=buf.getvalue(), text=segment.translated)

    def stop(self):
        pass

    @property
    def voices(self) -> list[str]:
        return ["zh-CN-XiaoxiaoNeural", "zh-CN-YunxiNeural", "zh-CN-YunyangNeural"]

    @property
    def is_online(self) -> bool:
        return True
