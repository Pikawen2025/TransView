import asyncio
import io
import re
from src.pipeline.engines.base import BaseTTSEngine, TranslatedSegment, AudioPlayback


class EdgeTTSEngine(BaseTTSEngine):
    """Microsoft Edge TTS engine with SSML support for natural-sounding speech.

    SSML features used:
    - <prosody rate> for natural speaking speed (slightly faster than default)
    - <prosody pitch> for varied intonation
    - <break> for natural pauses between sentences
    - Sentence-aware text processing
    """

    def __init__(self, voice: str = "zh-CN-XiaoxiaoNeural", rate: str = "+10%", pitch: str = "+0Hz"):
        self._voice = voice
        self._rate = rate
        self._pitch = pitch

    def synthesize(self, segment: TranslatedSegment) -> AudioPlayback:
        return asyncio.run(self._async_synthesize(segment))

    async def _async_synthesize(self, segment: TranslatedSegment) -> AudioPlayback:
        import edge_tts

        ssml = self._build_ssml(segment.translated)
        communicate = edge_tts.Communicate(ssml, self._voice)
        buf = io.BytesIO()
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                buf.write(chunk["data"])
        return AudioPlayback(audio=buf.getvalue(), text=segment.translated)

    def _build_ssml(self, text: str) -> str:
        """Wrap text in SSML for natural, human-like speech delivery.

        Key adjustments for naturalness:
        - Rate +10% for fluent, not-too-slow delivery
        - Slight pitch variation for expressiveness
        - 300ms breaks between sentences (natural pause)
        - 150ms breaks after commas (breathing pause)
        """
        escaped = self._escape_xml(text)

        # Add natural pauses: 300ms between sentences, 150ms after commas
        escaped = re.sub(r"([。！？!?])", r"\1<break time='300ms'/>", escaped)
        escaped = re.sub(r"([，,])", r"\1<break time='150ms'/>", escaped)

        return (
            f"<speak version='1.0' xmlns='http://www.w3.org/2001/10/synthesis' xml:lang='zh-CN'>"
            f"<voice name='{self._voice}'>"
            f"<prosody rate='{self._rate}' pitch='{self._pitch}'>"
            f"{escaped}"
            f"</prosody>"
            f"</voice>"
            f"</speak>"
        )

    @staticmethod
    def _escape_xml(text: str) -> str:
        return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")

    def stop(self):
        pass

    @property
    def voices(self) -> list[str]:
        return [
            "zh-CN-XiaoxiaoNeural",   # 活泼女声
            "zh-CN-YunxiNeural",       # 温柔男声
            "zh-CN-YunyangNeural",     # 新闻男声
            "zh-CN-XiaoyiNeural",      # 可爱女声
            "zh-CN-YunjianNeural",     # 自然男声
        ]

    @property
    def is_online(self) -> bool:
        return True
