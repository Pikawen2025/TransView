import asyncio
import io
import logging
import miniaudio
from src.pipeline.engines.base import BaseTTSEngine, TranslatedSegment, AudioPlayback

logger = logging.getLogger("pipeline")


class EdgeTTSEngine(BaseTTSEngine):
    """Microsoft Edge TTS engine.

    Decodes the MP3 stream from Edge TTS into raw PCM int16 for playback.
    Uses plain text (not SSML) — SSML causes Edge TTS to produce absurdly
    long silences, inflating audio duration by 2.5x–10x.
    """

    def __init__(self, voice: str = "zh-CN-XiaoxiaoNeural", rate: str = "+10%", pitch: str = "+0Hz"):
        self._voice = voice
        self._rate = rate
        self._pitch = pitch

    def synthesize(self, segment: TranslatedSegment) -> AudioPlayback:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        if loop and loop.is_running():
            # Cannot use asyncio.run() when a loop is already running (e.g. Qt main loop).
            # Run in a new thread with its own event loop.
            import concurrent.futures
            def _run():
                new_loop = asyncio.new_event_loop()
                try:
                    return new_loop.run_until_complete(self._async_synthesize(segment))
                finally:
                    new_loop.close()
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                return pool.submit(_run).result()
        return asyncio.run(self._async_synthesize(segment))

    async def _async_synthesize(self, segment: TranslatedSegment) -> AudioPlayback:
        import edge_tts

        communicate = edge_tts.Communicate(segment.translated, self._voice)
        mp3_buf = io.BytesIO()
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                mp3_buf.write(chunk["data"])

        mp3_data = mp3_buf.getvalue()
        if not mp3_data:
            return AudioPlayback(audio=b"", text=segment.translated)

        # Decode MP3 → PCM int16
        decoded = miniaudio.decode(mp3_data)
        pcm = memoryview(decoded.samples).tobytes()
        logger.debug("TTS: %d bytes MP3 → %d bytes PCM (%d Hz, %d ch)",
                      len(mp3_data), len(pcm),
                      decoded.sample_rate, decoded.nchannels)
        return AudioPlayback(
            audio=pcm,
            text=segment.translated,
            sample_rate=decoded.sample_rate,
            channels=decoded.nchannels,
        )

    def stop(self):
        pass

    @property
    def voices(self) -> list[str]:
        return [
            "zh-CN-XiaoxiaoNeural",
            "zh-CN-YunxiNeural",
            "zh-CN-YunyangNeural",
            "zh-CN-XiaoyiNeural",
            "zh-CN-YunjianNeural",
        ]

    @property
    def is_online(self) -> bool:
        return True
