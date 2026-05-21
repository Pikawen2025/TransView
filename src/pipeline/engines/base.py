from dataclasses import dataclass
from abc import ABC, abstractmethod
from typing import Iterator


@dataclass
class AudioChunk:
    data: bytes
    timestamp: float
    sample_rate: int = 16000


@dataclass
class SpeechSegment:
    audio: bytes
    start_time: float
    end_time: float
    lang_hint: str = ""


@dataclass
class TextSegment:
    text: str
    lang: str
    start_time: float
    end_time: float
    confidence: float = 1.0


@dataclass
class TranslatedSegment:
    original: str
    translated: str
    lang_from: str
    lang_to: str
    start_time: float
    end_time: float


@dataclass
class AudioPlayback:
    audio: bytes
    text: str
    is_complete: bool = True
    sample_rate: int = 24000
    channels: int = 1


class BaseASREngine(ABC):
    @abstractmethod
    def recognize(self, segment: SpeechSegment) -> TextSegment:
        ...

    @abstractmethod
    def recognize_stream(self, segments: Iterator[SpeechSegment]) -> Iterator[TextSegment]:
        ...

    @property
    @abstractmethod
    def supported_languages(self) -> list[str]:
        ...

    @property
    @abstractmethod
    def is_online(self) -> bool:
        ...


class BaseTranslateEngine(ABC):
    @abstractmethod
    def translate(self, segment: TextSegment) -> TranslatedSegment:
        ...

    @abstractmethod
    def translate_batch(self, segments: list[TextSegment]) -> list[TranslatedSegment]:
        ...

    @property
    @abstractmethod
    def supported_pairs(self) -> list[tuple[str, str]]:
        ...

    @property
    @abstractmethod
    def is_online(self) -> bool:
        ...


class BaseTTSEngine(ABC):
    @abstractmethod
    def synthesize(self, segment: TranslatedSegment) -> AudioPlayback:
        ...

    @abstractmethod
    def stop(self) -> None:
        ...

    @property
    @abstractmethod
    def voices(self) -> list[str]:
        ...

    @property
    @abstractmethod
    def is_online(self) -> bool:
        ...
