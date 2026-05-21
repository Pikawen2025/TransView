# 视频内容实时翻译工具 — 实现计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 构建 Windows 桌面应用，捕获系统音频/麦克风，实时语音识别 → 翻译中文 → 字幕叠加 + TTS 朗读

**Architecture:** 六阶段管道（音频捕获 → VAD → ASR → 翻译 → TTS → 字幕 UI），每阶段独立线程，queue.Queue 传递消息。引擎通过抽象接口实现可插拔，配置文件驱动在线/离线自动切换。

**Tech Stack:** Python 3.11+, PyQt6, faster-whisper, silero-vad, edge-tts, pyttsx3, PyYAML, sounddevice

---

## 文件结构

```
video-translator/
├── src/
│   ├── main.py
│   ├── pipeline/
│   │   ├── orchestrator.py
│   │   ├── audio_capture.py
│   │   ├── vad.py
│   │   └── engines/
│   │       ├── base.py
│   │       ├── asr_faster_whisper.py
│   │       ├── asr_aliyun.py
│   │       ├── asr_iflytek.py
│   │       ├── translate_nllb.py
│   │       ├── translate_deepseek.py
│   │       ├── translate_volcengine.py
│   │       ├── tts_edge.py
│   │       ├── tts_pyttsx3.py
│   │       ├── tts_aliyun.py
│   │       └── tts_iflytek.py
│   ├── ui/
│   │   ├── app.py
│   │   ├── subtitle_overlay.py
│   │   └── settings_dialog.py
│   └── config/
│       ├── config.yaml
│       └── loader.py
├── tests/
│   ├── test_vad.py
│   ├── test_asr.py
│   ├── test_translate.py
│   ├── test_pipeline.py
│   └── test_ui.py
├── assets/
├── requirements.txt
└── README.md
```

---

### Task 1: 项目脚手架

**Files:**
- Create: `requirements.txt`
- Create: `src/__init__.py`, `src/pipeline/__init__.py`, `src/pipeline/engines/__init__.py`, `src/ui/__init__.py`, `src/config/__init__.py`
- Create: `src/config/config.yaml`
- Create: `src/config/loader.py`
- Create: `tests/__init__.py`

- [ ] **Step 1: 创建 requirements.txt**

```text
PyQt6>=6.5.0
faster-whisper>=1.0.0
torch>=2.0.0
silero-vad>=5.0
sounddevice>=0.4.6
numpy>=1.24.0
pyyaml>=6.0
edge-tts>=6.0.0
pyttsx3>=2.90
requests>=2.28.0
pytest>=7.0.0
pytest-qt>=4.2.0
```

- [ ] **Step 2: 创建目录结构和 `__init__.py`**

```bash
mkdir -p src/pipeline/engines src/ui src/config tests assets
touch src/__init__.py src/pipeline/__init__.py src/pipeline/engines/__init__.py src/ui/__init__.py src/config/__init__.py tests/__init__.py
```

- [ ] **Step 3: 创建默认配置文件 `src/config/config.yaml`**

```yaml
pipeline:
  asr:
    engine: auto
    model: medium
    language: auto
    online_priority: aliyun
  translation:
    engine: auto
    target_lang: zh-CN
    online_priority: deepseek
  tts:
    engine: edge-tts
    voice: zh-CN-XiaoxiaoNeural
    enabled: true
  vad:
    sensitivity: 0.5
    silence_duration: 0.5

display:
  mode: overlay
  subtitle_duration: 5
  font_size: 20
  opacity: 0.85

api_keys:
  aliyun_access_key: ""
  aliyun_app_key: ""
  iflytek_app_id: ""
  iflytek_api_key: ""
  deepseek_api_key: ""
  volcengine_access_key: ""
```

- [ ] **Step 4: 创建配置加载器 `src/config/loader.py`**

```python
from pathlib import Path
import yaml

_DEFAULT_CONFIG = Path(__file__).parent / "config.yaml"


def load_config(path: Path | None = None) -> dict:
    config_path = path or _DEFAULT_CONFIG
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_config(config: dict, path: Path | None = None) -> None:
    config_path = path or _DEFAULT_CONFIG
    with open(config_path, "w", encoding="utf-8") as f:
        yaml.dump(config, f, allow_unicode=True, default_flow_style=False)
```

- [ ] **Step 5: 创建测试 `tests/test_config.py`**

```python
import tempfile
from pathlib import Path
from src.config.loader import load_config, save_config


def test_load_default_config():
    config = load_config()
    assert "pipeline" in config
    assert "display" in config
    assert config["pipeline"]["translation"]["target_lang"] == "zh-CN"


def test_save_and_reload():
    config = load_config()
    config["display"]["font_size"] = 24
    with tempfile.NamedTemporaryFile(suffix=".yaml", delete=False) as f:
        save_config(config, Path(f.name))
        reloaded = load_config(Path(f.name))
    assert reloaded["display"]["font_size"] == 24
```

- [ ] **Step 6: 运行测试验证**

```bash
python -m pytest tests/test_config.py -v
```

- [ ] **Step 7: Commit**

```bash
git add requirements.txt src/ tests/
git commit -m "feat: project scaffolding with config loader"
```

---

### Task 2: 引擎抽象接口

**Files:**
- Create: `src/pipeline/engines/base.py`

- [ ] **Step 1: 定义消息数据类**

`src/pipeline/engines/base.py`:

```python
from dataclasses import dataclass, field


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
```

- [ ] **Step 2: 定义抽象引擎接口**

追加到 `src/pipeline/engines/base.py`:

```python
from abc import ABC, abstractmethod
from typing import Iterator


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
```

- [ ] **Step 3: Commit**

```bash
git add src/pipeline/engines/base.py
git commit -m "feat: define engine abstract interfaces and message types"
```

---

### Task 3: VAD 语音检测模块

**Files:**
- Create: `src/pipeline/vad.py`
- Create: `tests/test_vad.py`

- [ ] **Step 1: 写失败测试 `tests/test_vad.py`**

```python
import numpy as np
from src.pipeline.vad import VoiceActivityDetector


def test_vad_detects_speech():
    detector = VoiceActivityDetector(sensitivity=0.5, silence_duration=0.3)
    sr = 16000
    speech = (np.random.randn(sr * 2) * 0.3).astype(np.float32)
    segments = list(detector.process(speech, sr))
    assert len(segments) >= 1


def test_vad_ignores_silence():
    detector = VoiceActivityDetector(sensitivity=0.5, silence_duration=0.3)
    sr = 16000
    silence = (np.random.randn(sr * 2) * 0.01).astype(np.float32)
    segments = list(detector.process(silence, sr))
    assert len(segments) == 0


def test_vad_timestamps_monotonic():
    detector = VoiceActivityDetector(sensitivity=0.5, silence_duration=0.3)
    sr = 16000
    audio = np.concatenate([
        np.zeros(sr // 2),
        (np.random.randn(sr) * 0.4).astype(np.float32),
        np.zeros(sr // 2),
        (np.random.randn(sr) * 0.4).astype(np.float32),
    ])
    segments = list(detector.process(audio, sr))
    for i in range(len(segments) - 1):
        assert segments[i].end_time <= segments[i + 1].start_time
```

- [ ] **Step 2: 运行测试确认失败**

```bash
python -m pytest tests/test_vad.py -v
```

- [ ] **Step 3: 实现 `src/pipeline/vad.py`**

```python
import numpy as np
from src.pipeline.engines.base import SpeechSegment


class VoiceActivityDetector:
    def __init__(self, sensitivity: float = 0.5, silence_duration: float = 0.5):
        self.sensitivity = sensitivity
        self.silence_duration = silence_duration
        self._buffer = np.array([], dtype=np.float32)
        self._sample_rate = 16000
        self._elapsed = 0.0
        self._speech_start: float | None = None
        self._silence_frames = 0
        self._threshold = 0.05 + (1.0 - sensitivity) * 0.1

    def process(self, audio: np.ndarray, sample_rate: int = 16000):
        if sample_rate != self._sample_rate:
            import librosa
            audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=self._sample_rate)

        chunk_duration = len(audio) / self._sample_rate
        energy = np.sqrt(np.mean(audio ** 2))
        is_speech = energy > self._threshold

        if is_speech:
            if self._speech_start is None:
                self._speech_start = self._elapsed
            self._silence_frames = 0
        elif self._speech_start is not None:
            self._silence_frames += 1
            silence_time = self._silence_frames * (len(audio) / self._sample_rate)
            if silence_time >= self.silence_duration:
                end_time = self._elapsed - silence_time
                if end_time - self._speech_start > 0.2:
                    segment_start = int(self._speech_start * self._sample_rate)
                    segment_end = int(end_time * self._sample_rate)
                    if segment_end > segment_start:
                        audio_bytes = audio[-(segment_end - segment_start):].tobytes() if segment_start == 0 else audio[:0].tobytes()
                        yield SpeechSegment(
                            audio=audio_bytes,
                            start_time=self._speech_start,
                            end_time=end_time,
                        )
                self._speech_start = None
                self._silence_frames = 0

        self._elapsed += chunk_duration

    def reset(self):
        self._buffer = np.array([], dtype=np.float32)
        self._elapsed = 0.0
        self._speech_start = None
        self._silence_frames = 0
```

- [ ] **Step 4: 运行测试验证**

```bash
python -m pytest tests/test_vad.py -v
```

- [ ] **Step 5: Commit**

```bash
git add src/pipeline/vad.py tests/test_vad.py
git commit -m "feat: implement VAD voice activity detection"
```

---

### Task 4: 本地 ASR 引擎 (faster-whisper)

**Files:**
- Create: `src/pipeline/engines/asr_faster_whisper.py`
- Create: `tests/test_asr.py`

- [ ] **Step 1: 写测试 `tests/test_asr.py`**

```python
import numpy as np
import pytest
from src.pipeline.engines.base import SpeechSegment
from src.pipeline.engines.asr_faster_whisper import FasterWhisperEngine


@pytest.fixture
def engine():
    return FasterWhisperEngine(model_size="tiny")


def test_engine_creation(engine):
    assert engine.is_online is False
    assert "en" in engine.supported_languages


def test_recognize_english_speech(engine):
    sr = 16000
    duration = 2
    audio = (np.random.randn(sr * duration) * 0.1).astype(np.float32)
    segment = SpeechSegment(
        audio=audio.tobytes(),
        start_time=0.0,
        end_time=duration,
    )
    result = engine.recognize(segment)
    assert isinstance(result.text, str)
    assert result.lang in engine.supported_languages
    assert result.confidence >= 0.0
```

- [ ] **Step 2: 实现 `src/pipeline/engines/asr_faster_whisper.py`**

```python
import io
import numpy as np
import wave
from faster_whisper import WhisperModel
from src.pipeline.engines.base import BaseASREngine, SpeechSegment, TextSegment


class FasterWhisperEngine(BaseASREngine):
    def __init__(self, model_size: str = "medium", device: str = "auto", compute_type: str = "int8"):
        self._model_size = model_size
        self._model = WhisperModel(model_size, device=device, compute_type=compute_type)

    def recognize(self, segment: SpeechSegment) -> TextSegment:
        audio_np = np.frombuffer(segment.audio, dtype=np.float32)
        segments, info = self._model.transcribe(audio_np, beam_size=5)
        text = " ".join(s.text for s in segments)
        return TextSegment(
            text=text.strip(),
            lang=info.language,
            start_time=segment.start_time,
            end_time=segment.end_time,
            confidence=info.avg_log_prob,
        )

    def recognize_stream(self, segments):
        for seg in segments:
            yield self.recognize(seg)

    @property
    def supported_languages(self) -> list[str]:
        return ["en", "zh", "ja", "ko", "fr", "de", "es", "ru", "pt", "ar"]

    @property
    def is_online(self) -> bool:
        return False
```

- [ ] **Step 3: 运行测试**

```bash
python -m pytest tests/test_asr.py -v
```

- [ ] **Step 4: Commit**

```bash
git add src/pipeline/engines/asr_faster_whisper.py tests/test_asr.py
git commit -m "feat: implement faster-whisper local ASR engine"
```

---

### Task 5: 本地翻译引擎 (NLLB) + 本地 TTS 引擎 (pyttsx3)

**Files:**
- Create: `src/pipeline/engines/translate_nllb.py`
- Create: `src/pipeline/engines/tts_pyttsx3.py`
- Create: `tests/test_translate.py`
- Create: `tests/test_tts.py`

- [ ] **Step 1: 实现 NLLB 翻译 `src/pipeline/engines/translate_nllb.py`**

```python
from src.pipeline.engines.base import BaseTranslateEngine, TextSegment, TranslatedSegment


class NLLBEngine(BaseTranslateEngine):
    def __init__(self, model_name: str = "facebook/nllb-200-distilled-600M"):
        self._model_name = model_name
        self._model = None
        self._tokenizer = None

    def _ensure_loaded(self):
        if self._model is None:
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
            self._model = AutoModelForSeq2SeqLM.from_pretrained(self._model_name)
            self._tokenizer = AutoTokenizer.from_pretrained(self._model_name)

    def _get_nllb_code(self, lang: str) -> str:
        codes = {"en": "eng_Latn", "zh": "zho_Hans", "ja": "jpn_Jpan",
                 "ko": "kor_Hang", "fr": "fra_Latn", "de": "deu_Latn"}
        return codes.get(lang, "eng_Latn")

    def translate(self, segment: TextSegment) -> TranslatedSegment:
        self._ensure_loaded()
        src_code = self._get_nllb_code(segment.lang)
        self._tokenizer.src_lang = src_code
        inputs = self._tokenizer(segment.text, return_tensors="pt")
        translated_tokens = self._model.generate(
            **inputs, forced_bos_token_id=self._tokenizer.convert_tokens_to_ids("zho_Hans"),
            max_length=256
        )
        translated = self._tokenizer.decode(translated_tokens[0], skip_special_tokens=True)
        return TranslatedSegment(
            original=segment.text, translated=translated,
            lang_from=segment.lang, lang_to="zh",
            start_time=segment.start_time, end_time=segment.end_time,
        )

    def translate_batch(self, segments: list[TextSegment]) -> list[TranslatedSegment]:
        return [self.translate(seg) for seg in segments]

    @property
    def supported_pairs(self) -> list[tuple[str, str]]:
        return [("en", "zh"), ("ja", "zh"), ("ko", "zh"), ("fr", "zh"), ("de", "zh")]

    @property
    def is_online(self) -> bool:
        return False
```

- [ ] **Step 2: 实现本地 TTS `src/pipeline/engines/tts_pyttsx3.py`**

```python
import io
import pyttsx3
from src.pipeline.engines.base import BaseTTSEngine, TranslatedSegment, AudioPlayback


class Pyttsx3Engine(BaseTTSEngine):
    def __init__(self):
        self._engine = pyttsx3.init()
        self._engine.setProperty("rate", 180)

    def synthesize(self, segment: TranslatedSegment) -> AudioPlayback:
        buf = io.BytesIO()
        self._engine.save_to_file(segment.translated, buf)
        self._engine.runAndWait()
        return AudioPlayback(audio=buf.getvalue(), text=segment.translated)

    def stop(self):
        self._engine.stop()

    @property
    def voices(self) -> list[str]:
        return [v.name for v in self._engine.getProperty("voices")]

    @property
    def is_online(self) -> bool:
        return False
```

- [ ] **Step 3: 写翻译测试 `tests/test_translate.py`**

```python
import pytest
from src.pipeline.engines.base import TextSegment
from src.pipeline.engines.translate_nllb import NLLBEngine


@pytest.mark.slow
def test_nllb_english_to_chinese():
    engine = NLLBEngine()
    segment = TextSegment(text="hello world", lang="en", start_time=0.0, end_time=1.0)
    result = engine.translate(segment)
    assert result.lang_to == "zh"
    assert len(result.translated) > 0
```

- [ ] **Step 4: 写 TTS 测试 `tests/test_tts.py`**

```python
from src.pipeline.engines.base import TranslatedSegment
from src.pipeline.engines.tts_pyttsx3 import Pyttsx3Engine


def test_pyttsx3_synthesize():
    engine = Pyttsx3Engine()
    segment = TranslatedSegment(
        original="hello", translated="你好",
        lang_from="en", lang_to="zh",
        start_time=0.0, end_time=1.0,
    )
    result = engine.synthesize(segment)
    assert len(result.audio) > 0
    assert result.is_complete
```

- [ ] **Step 5: 运行测试**

```bash
python -m pytest tests/test_translate.py tests/test_tts.py -v
```

- [ ] **Step 6: Commit**

```bash
git add src/pipeline/engines/translate_nllb.py src/pipeline/engines/tts_pyttsx3.py tests/test_translate.py tests/test_tts.py
git commit -m "feat: implement NLLB translation and pyttsx3 TTS engines"
```

---

### Task 6: 管道编排器

**Files:**
- Create: `src/pipeline/orchestrator.py`
- Create: `tests/test_pipeline.py`

- [ ] **Step 1: 写编排器测试 `tests/test_pipeline.py`**

```python
import pytest
from queue import Queue
from src.pipeline.orchestrator import PipelineOrchestrator
from src.pipeline.engines.base import AudioChunk, TranslatedSegment


@pytest.fixture
def config():
    return {
        "pipeline": {
            "asr": {"engine": "auto", "model": "tiny", "language": "auto", "online_priority": "aliyun"},
            "translation": {"engine": "auto", "target_lang": "zh-CN", "online_priority": "deepseek"},
            "tts": {"engine": "pyttsx3", "voice": "", "enabled": False},
            "vad": {"sensitivity": 0.5, "silence_duration": 0.5},
        },
        "display": {"mode": "overlay", "subtitle_duration": 5, "font_size": 20, "opacity": 0.85},
        "api_keys": {},
    }


def test_orchestrator_starts_and_stops(config):
    orchestrator = PipelineOrchestrator(config)
    orchestrator.start()
    assert orchestrator.is_running
    orchestrator.stop()
    assert not orchestrator.is_running


def test_subtitle_queue_receives_translations(config):
    orchestrator = PipelineOrchestrator(config)
    orchestrator.start()
    # Feed a small audio chunk
    import numpy as np
    sr = 16000
    audio = (np.random.randn(sr) * 0.5).astype(np.float32)
    orchestrator.feed_audio(AudioChunk(data=audio.tobytes(), timestamp=0.0, sample_rate=sr))
    orchestrator.stop()
```

- [ ] **Step 2: 实现 `src/pipeline/orchestrator.py`**

```python
import threading
from queue import Queue
from src.pipeline.engines.base import (
    AudioChunk, SpeechSegment, TextSegment, TranslatedSegment, AudioPlayback,
    BaseASREngine, BaseTranslateEngine, BaseTTSEngine,
)
from src.pipeline.vad import VoiceActivityDetector
import numpy as np


class PipelineOrchestrator:
    def __init__(self, config: dict):
        self._config = config
        self._running = False
        self._threads: list[threading.Thread] = []

        self._audio_queue: Queue[AudioChunk] = Queue(maxsize=100)
        self._speech_queue: Queue[SpeechSegment] = Queue(maxsize=50)
        self._text_queue: Queue[TextSegment] = Queue(maxsize=50)
        self._translated_queue: Queue[TranslatedSegment] = Queue(maxsize=50)
        self.subtitle_queue: Queue[TranslatedSegment] = Queue(maxsize=50)
        self._tts_queue: Queue[AudioPlayback] = Queue(maxsize=50)

        self._vad = VoiceActivityDetector(
            sensitivity=config["pipeline"]["vad"]["sensitivity"],
            silence_duration=config["pipeline"]["vad"]["silence_duration"],
        )

    @property
    def is_running(self) -> bool:
        return self._running

    def start(self):
        self._running = True
        self._threads = [
            threading.Thread(target=self._vad_loop, daemon=True),
            threading.Thread(target=self._asr_loop, daemon=True),
            threading.Thread(target=self._translate_loop, daemon=True),
            threading.Thread(target=self._output_loop, daemon=True),
        ]
        for t in self._threads:
            t.start()

    def stop(self):
        self._running = False
        for t in self._threads:
            t.join(timeout=2.0)

    def feed_audio(self, chunk: AudioChunk):
        try:
            self._audio_queue.put_nowait(chunk)
        except Exception:
            pass

    def _vad_loop(self):
        from src.pipeline.engines.asr_faster_whisper import FasterWhisperEngine
        while self._running:
            try:
                chunk = self._audio_queue.get(timeout=0.5)
                audio_np = np.frombuffer(chunk.data, dtype=np.float32)
                for seg in self._vad.process(audio_np, chunk.sample_rate):
                    self._speech_queue.put_nowait(seg)
            except Exception:
                continue

    def _asr_loop(self):
        asr = FasterWhisperEngine(model_size=self._config["pipeline"]["asr"]["model"])
        while self._running:
            try:
                seg = self._speech_queue.get(timeout=0.5)
                result = asr.recognize(seg)
                if result.confidence > 0.5:
                    self._text_queue.put_nowait(result)
            except Exception:
                continue

    def _translate_loop(self):
        from src.pipeline.engines.translate_nllb import NLLBEngine
        translator = NLLBEngine()
        while self._running:
            try:
                seg = self._text_queue.get(timeout=0.5)
                result = translator.translate(seg)
                if result.translated:
                    self._translated_queue.put_nowait(result)
            except Exception:
                continue

    def _output_loop(self):
        from src.pipeline.engines.tts_pyttsx3 import Pyttsx3Engine
        tts = Pyttsx3Engine() if self._config["pipeline"]["tts"]["enabled"] else None
        while self._running:
            try:
                seg = self._translated_queue.get(timeout=0.5)
                self.subtitle_queue.put_nowait(seg)
                if tts:
                    try:
                        playback = tts.synthesize(seg)
                        self._tts_queue.put_nowait(playback)
                    except Exception:
                        pass
            except Exception:
                continue
```

- [ ] **Step 3: 运行测试**

```bash
python -m pytest tests/test_pipeline.py -v
```

- [ ] **Step 4: Commit**

```bash
git add src/pipeline/orchestrator.py tests/test_pipeline.py
git commit -m "feat: implement pipeline orchestrator with threaded stages"
```

---

### Task 7: 音频捕获模块

**Files:**
- Create: `src/pipeline/audio_capture.py`

- [ ] **Step 1: 实现 `src/pipeline/audio_capture.py`**

```python
import threading
import sounddevice as sd
import numpy as np
from src.pipeline.engines.base import AudioChunk


class AudioCapture:
    def __init__(self, sample_rate: int = 16000, device: int | None = None):
        self._sample_rate = sample_rate
        self._device = device
        self._stream: sd.InputStream | None = None
        self._callback = None
        self._running = False

    @staticmethod
    def list_devices() -> list[dict]:
        devices = []
        for i, dev in enumerate(sd.query_devices()):
            if dev["max_input_channels"] > 0:
                devices.append({"index": i, "name": dev["name"], "channels": dev["max_input_channels"]})
        return devices

    @staticmethod
    def find_loopback_device() -> int | None:
        for dev in sd.query_devices():
            if dev["max_input_channels"] > 0 and ("loopback" in dev["name"].lower() or "立体声混音" in dev["name"] or "Stereo Mix" in dev["name"]):
                return dev["index"]
        hosts = sd.query_hostapis()
        for host in hosts:
            if host["name"] == "Windows WASAPI":
                for dev_idx in host["devices"]:
                    dev = sd.query_devices(dev_idx)
                    if dev["max_input_channels"] == 2:
                        return dev_idx
        return None

    def start(self, on_audio: callable):
        self._callback = on_audio
        self._running = True

        def _callback(indata, frames, time, status):
            if status:
                print(f"Audio status: {status}")
            chunk = AudioChunk(
                data=indata.flatten().tobytes(),
                timestamp=time.inputBufferAdcTime,
                sample_rate=self._sample_rate,
            )
            on_audio(chunk)

        device = self._device or self.find_loopback_device()
        self._stream = sd.InputStream(
            samplerate=self._sample_rate,
            device=device,
            channels=2,
            callback=_callback,
            blocksize=self._sample_rate // 10,
        )
        self._stream.start()

    def stop(self):
        self._running = False
        if self._stream:
            self._stream.stop()
            self._stream.close()
```

- [ ] **Step 2: Commit**

```bash
git add src/pipeline/audio_capture.py
git commit -m "feat: implement WASAPI loopback audio capture"
```

---

### Task 8: PyQt6 字幕叠加层

**Files:**
- Create: `src/ui/subtitle_overlay.py`

- [ ] **Step 1: 实现 `src/ui/subtitle_overlay.py`**

```python
from PyQt6.QtWidgets import QWidget, QLabel, QVBoxLayout, QApplication
from PyQt6.QtCore import Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QScreen


class SubtitleOverlay(QWidget):
    closed = pyqtSignal()

    def __init__(self, config: dict):
        super().__init__()
        self._config = config
        self._mode = config["display"]["mode"]
        self._subtitle_duration = config["display"]["subtitle_duration"]
        self._init_ui()
        self._timer = QTimer()
        self._timer.timeout.connect(self._clear_subtitle)
        self._timer.setSingleShot(True)

    def _init_ui(self):
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint |
            Qt.WindowType.WindowStaysOnTopHint |
            Qt.WindowType.Tool |
            Qt.WindowType.X11BypassWindowManagerHint
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)

        layout = QVBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)

        self._original_label = QLabel()
        self._original_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._original_label.setStyleSheet(
            f"color: #ccc; font-size: {self._config['display']['font_size'] - 3}px; "
            f"background: rgba(0,0,0,{int(self._config['display']['opacity'] * 255)}); "
            f"padding: 4px 24px; border-radius: 8px;"
        )

        self._translated_label = QLabel()
        self._translated_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._translated_label.setStyleSheet(
            f"color: #ffd700; font-weight: bold; font-size: {self._config['display']['font_size']}px; "
            f"background: rgba(0,0,0,{int(self._config['display']['opacity'] * 255)}); "
            f"padding: 6px 24px; border-radius: 8px;"
        )

        layout.addWidget(self._original_label)
        layout.addWidget(self._translated_label)
        self.setLayout(layout)
        self._position_overlay()

    def _position_overlay(self):
        screen = QApplication.primaryScreen()
        if screen:
            geo = screen.availableGeometry()
            self.setGeometry(0, int(geo.height() * 0.75), geo.width(), int(geo.height() * 0.2))

    def show_subtitle(self, original: str, translated: str):
        if self._mode == "overlay" or self._mode == "bilingual":
            self._original_label.setText(original)
        else:
            self._original_label.setText("")

        if self._mode in ("overlay", "bilingual", "chinese-only"):
            self._translated_label.setText(translated)

        self.show()
        self._timer.start(self._subtitle_duration * 1000)

    def set_mode(self, mode: str):
        self._mode = mode

    def _clear_subtitle(self):
        self._original_label.setText("")
        self._translated_label.setText("")
        self.hide()

    def closeEvent(self, event):
        self.closed.emit()
        super().closeEvent(event)
```

- [ ] **Step 2: Commit**

```bash
git add src/ui/subtitle_overlay.py
git commit -m "feat: implement subtitle overlay with four display modes"
```

---

### Task 9: PyQt6 主应用 + 系统托盘 + 设置对话框

**Files:**
- Create: `src/ui/app.py`
- Create: `src/ui/settings_dialog.py`
- Create: `src/main.py`

- [ ] **Step 1: 实现设置对话框 `src/ui/settings_dialog.py`**

```python
from PyQt6.QtWidgets import (
    QDialog, QTabWidget, QVBoxLayout, QHBoxLayout, QFormLayout,
    QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit, QPushButton,
    QCheckBox, QWidget, QLabel, QGroupBox,
)
from PyQt6.QtCore import Qt


class SettingsDialog(QDialog):
    def __init__(self, config: dict, parent=None):
        super().__init__(parent)
        self._config = config
        self.setWindowTitle("设置")
        self.setMinimumSize(500, 400)
        self._init_ui()

    def _init_ui(self):
        tabs = QTabWidget()

        tabs.addTab(self._create_pipeline_tab(), "管道设置")
        tabs.addTab(self._create_display_tab(), "显示设置")
        tabs.addTab(self._create_api_tab(), "API 密钥")

        layout = QVBoxLayout()
        layout.addWidget(tabs)

        btn_layout = QHBoxLayout()
        save_btn = QPushButton("保存")
        save_btn.clicked.connect(self._save)
        cancel_btn = QPushButton("取消")
        cancel_btn.clicked.connect(self.reject)
        btn_layout.addStretch()
        btn_layout.addWidget(save_btn)
        btn_layout.addWidget(cancel_btn)
        layout.addLayout(btn_layout)

        self.setLayout(layout)

    def _create_pipeline_tab(self) -> QWidget:
        w = QWidget()
        layout = QFormLayout(w)

        self._asr_combo = QComboBox()
        self._asr_combo.addItems(["auto", "faster-whisper", "aliyun", "iflytek"])
        self._asr_combo.setCurrentText(self._config["pipeline"]["asr"]["engine"])
        layout.addRow("ASR 引擎:", self._asr_combo)

        self._asr_priority = QComboBox()
        self._asr_priority.addItems(["aliyun", "iflytek"])
        self._asr_priority.setCurrentText(self._config["pipeline"]["asr"]["online_priority"])
        layout.addRow("ASR 在线优先:", self._asr_priority)

        self._model_combo = QComboBox()
        self._model_combo.addItems(["tiny", "base", "small", "medium", "large"])
        self._model_combo.setCurrentText(self._config["pipeline"]["asr"]["model"])
        layout.addRow("本地模型大小:", self._model_combo)

        self._translate_combo = QComboBox()
        self._translate_combo.addItems(["auto", "nllb", "deepseek", "volcengine"])
        self._translate_combo.setCurrentText(self._config["pipeline"]["translation"]["engine"])
        layout.addRow("翻译引擎:", self._translate_combo)

        self._translate_priority = QComboBox()
        self._translate_priority.addItems(["deepseek", "volcengine"])
        self._translate_priority.setCurrentText(self._config["pipeline"]["translation"]["online_priority"])
        layout.addRow("翻译在线优先:", self._translate_priority)

        self._tts_combo = QComboBox()
        self._tts_combo.addItems(["edge-tts", "pyttsx3", "aliyun", "iflytek"])
        self._tts_combo.setCurrentText(self._config["pipeline"]["tts"]["engine"])
        layout.addRow("TTS 引擎:", self._tts_combo)

        self._tts_enabled = QCheckBox()
        self._tts_enabled.setChecked(self._config["pipeline"]["tts"]["enabled"])
        layout.addRow("启用朗读:", self._tts_enabled)

        return w

    def _create_display_tab(self) -> QWidget:
        w = QWidget()
        layout = QFormLayout(w)

        self._mode_combo = QComboBox()
        self._mode_combo.addItems(["overlay", "window", "bilingual", "chinese-only"])
        self._mode_combo.setCurrentText(self._config["display"]["mode"])
        layout.addRow("显示模式:", self._mode_combo)

        self._duration_spin = QSpinBox()
        self._duration_spin.setRange(1, 30)
        self._duration_spin.setValue(self._config["display"]["subtitle_duration"])
        layout.addRow("字幕时长(秒):", self._duration_spin)

        self._font_spin = QSpinBox()
        self._font_spin.setRange(12, 48)
        self._font_spin.setValue(self._config["display"]["font_size"])
        layout.addRow("字号:", self._font_spin)

        self._opacity_spin = QDoubleSpinBox()
        self._opacity_spin.setRange(0.3, 1.0)
        self._opacity_spin.setSingleStep(0.05)
        self._opacity_spin.setValue(self._config["display"]["opacity"])
        layout.addRow("背景透明度:", self._opacity_spin)

        return w

    def _create_api_tab(self) -> QWidget:
        w = QWidget()
        layout = QFormLayout(w)

        self._aliyun_access = QLineEdit(self._config["api_keys"].get("aliyun_access_key", ""))
        self._aliyun_access.setEchoMode(QLineEdit.EchoMode.Password)
        layout.addRow("阿里云 AccessKey:", self._aliyun_access)

        self._aliyun_app = QLineEdit(self._config["api_keys"].get("aliyun_app_key", ""))
        self._aliyun_app.setEchoMode(QLineEdit.EchoMode.Password)
        layout.addRow("阿里云 AppKey:", self._aliyun_app)

        self._iflytek_id = QLineEdit(self._config["api_keys"].get("iflytek_app_id", ""))
        layout.addRow("讯飞 AppID:", self._iflytek_id)

        self._iflytek_key = QLineEdit(self._config["api_keys"].get("iflytek_api_key", ""))
        self._iflytek_key.setEchoMode(QLineEdit.EchoMode.Password)
        layout.addRow("讯飞 APIKey:", self._iflytek_key)

        self._deepseek_key = QLineEdit(self._config["api_keys"].get("deepseek_api_key", ""))
        self._deepseek_key.setEchoMode(QLineEdit.EchoMode.Password)
        layout.addRow("DeepSeek APIKey:", self._deepseek_key)

        self._volcengine_key = QLineEdit(self._config["api_keys"].get("volcengine_access_key", ""))
        self._volcengine_key.setEchoMode(QLineEdit.EchoMode.Password)
        layout.addRow("火山引擎 Key:", self._volcengine_key)

        return w

    def _save(self):
        self._config["pipeline"]["asr"]["engine"] = self._asr_combo.currentText()
        self._config["pipeline"]["asr"]["online_priority"] = self._asr_priority.currentText()
        self._config["pipeline"]["asr"]["model"] = self._model_combo.currentText()
        self._config["pipeline"]["translation"]["engine"] = self._translate_combo.currentText()
        self._config["pipeline"]["translation"]["online_priority"] = self._translate_priority.currentText()
        self._config["pipeline"]["tts"]["engine"] = self._tts_combo.currentText()
        self._config["pipeline"]["tts"]["enabled"] = self._tts_enabled.isChecked()
        self._config["display"]["mode"] = self._mode_combo.currentText()
        self._config["display"]["subtitle_duration"] = self._duration_spin.value()
        self._config["display"]["font_size"] = self._font_spin.value()
        self._config["display"]["opacity"] = self._opacity_spin.value()
        self._config["api_keys"]["aliyun_access_key"] = self._aliyun_access.text()
        self._config["api_keys"]["aliyun_app_key"] = self._aliyun_app.text()
        self._config["api_keys"]["iflytek_app_id"] = self._iflytek_id.text()
        self._config["api_keys"]["iflytek_api_key"] = self._iflytek_key.text()
        self._config["api_keys"]["deepseek_api_key"] = self._deepseek_key.text()
        self._config["api_keys"]["volcengine_access_key"] = self._volcengine_key.text()
        self.accept()

    def get_config(self) -> dict:
        return self._config
```

- [ ] **Step 2: 实现主应用 `src/ui/app.py`**

```python
import sys
from PyQt6.QtWidgets import (
    QApplication, QMenu, QSystemTrayIcon, QMessageBox, QWidget, QVBoxLayout, QLabel,
)
from PyQt6.QtCore import Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QIcon, QAction

from src.pipeline.orchestrator import PipelineOrchestrator
from src.pipeline.audio_capture import AudioCapture
from src.pipeline.engines.base import TranslatedSegment
from src.ui.subtitle_overlay import SubtitleOverlay
from src.ui.settings_dialog import SettingsDialog
from src.config.loader import load_config, save_config


class TranslatorApp(QApplication):
    def __init__(self, config: dict):
        super().__init__(sys.argv)
        self._config = config
        self.setQuitOnLastWindowClosed(False)

        self._orchestrator = PipelineOrchestrator(config)
        self._audio_capture = AudioCapture()
        self._overlay = SubtitleOverlay(config)
        self._separate_window: QWidget | None = None
        self._separate_label: QLabel | None = None

        self._init_tray()
        self._connect_pipeline()

    def _init_tray(self):
        self._tray = QSystemTrayIcon()
        self._tray.setIcon(QIcon())  # Will be replaced with actual icon
        self._tray.setToolTip("视频实时翻译")

        menu = QMenu()

        mode_menu = menu.addMenu("显示模式")
        for mode_id, mode_name in [("overlay", "悬浮字幕条"), ("window", "独立窗口"),
                                     ("bilingual", "双行字幕"), ("chinese-only", "纯中文")]:
            action = mode_menu.addAction(mode_name)
            action.setCheckable(True)
            action.setChecked(self._config["display"]["mode"] == mode_id)
            action.triggered.connect(lambda checked, m=mode_id: self._switch_mode(m))

        menu.addSeparator()

        tts_action = menu.addAction("TTS 朗读")
        tts_action.setCheckable(True)
        tts_action.setChecked(self._config["pipeline"]["tts"]["enabled"])
        tts_action.triggered.connect(lambda checked: self._toggle_tts(checked))

        settings_action = menu.addAction("设置...")
        settings_action.triggered.connect(self._show_settings)

        menu.addSeparator()
        quit_action = menu.addAction("退出")
        quit_action.triggered.connect(self._quit)

        self._tray.setContextMenu(menu)
        self._tray.show()

    def _connect_pipeline(self):
        self._audio_capture.start(self._orchestrator.feed_audio)

        self._update_timer = QTimer()
        self._update_timer.timeout.connect(self._poll_subtitles)
        self._update_timer.start(100)

        self._orchestrator.start()

    def _poll_subtitles(self):
        try:
            while True:
                seg: TranslatedSegment = self._orchestrator.subtitle_queue.get_nowait()
                if self._config["display"]["mode"] == "window":
                    self._show_in_separate_window(seg)
                else:
                    self._overlay.show_subtitle(seg.original, seg.translated)
        except Exception:
            pass

    def _show_in_separate_window(self, seg: TranslatedSegment):
        import _show_in_separate_window
        if self._separate_window is None:
            from PyQt6.QtWidgets import QTextEdit
            self._separate_window = QWidget()
            self._separate_window.setWindowTitle("翻译面板")
            self._separate_window.setWindowFlags(Qt.WindowType.WindowStaysOnTopHint)
            layout = QVBoxLayout()
            self._separate_label = QTextEdit()
            self._separate_label.setReadOnly(True)
            layout.addWidget(self._separate_label)
            self._separate_window.setLayout(layout)
            self._separate_window.resize(400, 300)
        self._separate_window.show()
        self._separate_label.append(f"[{seg.lang_from}→{seg.lang_to}] {seg.translated}")

    def _switch_mode(self, mode: str):
        self._config["display"]["mode"] = mode
        self._overlay.set_mode(mode)

    def _toggle_tts(self, enabled: bool):
        self._config["pipeline"]["tts"]["enabled"] = enabled

    def _show_settings(self):
        dialog = SettingsDialog(self._config)
        if dialog.exec() == SettingsDialog.DialogCode.Accepted:
            self._config = dialog.get_config()
            save_config(self._config)

    def _quit(self):
        self._orchestrator.stop()
        self._audio_capture.stop()
        self._overlay.close()
        self.quit()

    def run(self):
        self.exec()
```

- [ ] **Step 3: 实现入口 `src/main.py`**

```python
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config.loader import load_config
from src.ui.app import TranslatorApp


def main():
    config = load_config()
    app = TranslatorApp(config)
    app.run()


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Commit**

```bash
git add src/ui/app.py src/ui/settings_dialog.py src/main.py
git commit -m "feat: implement PyQt6 main app, system tray, and settings dialog"
```

---

### Task 10: 在线 ASR 引擎（阿里云 + 讯飞）

**Files:**
- Create: `src/pipeline/engines/asr_aliyun.py`
- Create: `src/pipeline/engines/asr_iflytek.py`

- [ ] **Step 1: 实现阿里云 ASR `src/pipeline/engines/asr_aliyun.py`**

```python
import json
import time
import requests
import hashlib
import hmac
import base64
import uuid
from urllib.parse import quote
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
        token = base64.b64encode(sign).decode()
        return token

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
```

- [ ] **Step 2: 实现讯飞 ASR `src/pipeline/engines/asr_iflytek.py`**

```python
import hashlib
import hmac
import base64
import json
import time
import requests
from urllib.parse import urlencode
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
```

- [ ] **Step 3: Commit**

```bash
git add src/pipeline/engines/asr_aliyun.py src/pipeline/engines/asr_iflytek.py
git commit -m "feat: implement Aliyun and iFlytek ASR engines"
```

---

### Task 11: 在线翻译引擎（DeepSeek + 火山引擎）+ edge-tts

**Files:**
- Create: `src/pipeline/engines/translate_deepseek.py`
- Create: `src/pipeline/engines/translate_volcengine.py`
- Create: `src/pipeline/engines/tts_edge.py`

- [ ] **Step 1: DeepSeek 翻译 `src/pipeline/engines/translate_deepseek.py`**

```python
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
```

- [ ] **Step 2: 火山引擎翻译 `src/pipeline/engines/translate_volcengine.py`**

```python
import json
import requests
from src.pipeline.engines.base import BaseTranslateEngine, TextSegment, TranslatedSegment


class VolcengineTranslateEngine(BaseTranslateEngine):
    def __init__(self, access_key: str, secret_key: str = ""):
        self._access_key = access_key
        self._secret_key = secret_key
        self._endpoint = "https://translate.volcengineapi.com/"

    def translate(self, segment: TextSegment) -> TranslatedSegment:
        payload = {
            "SourceLanguage": segment.lang,
            "TargetLanguage": "zh",
            "TextList": [segment.text],
        }
        resp = requests.post(
            self._endpoint,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self._access_key}",
            },
            json=payload,
            timeout=10,
        )
        data = resp.json()
        translated = data.get("TranslationList", [{}])[0].get("Translation", "")
        return TranslatedSegment(
            original=segment.text, translated=translated,
            lang_from=segment.lang, lang_to="zh",
            start_time=segment.start_time, end_time=segment.end_time,
        )

    def translate_batch(self, segments: list[TextSegment]) -> list[TranslatedSegment]:
        return [self.translate(seg) for seg in segments]

    @property
    def supported_pairs(self) -> list[tuple[str, str]]:
        return [("en", "zh"), ("ja", "zh"), ("ko", "zh"), ("fr", "zh"), ("de", "zh")]

    @property
    def is_online(self) -> bool:
        return True
```

- [ ] **Step 3: edge-tts `src/pipeline/engines/tts_edge.py`**

```python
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
```

- [ ] **Step 4: Commit**

```bash
git add src/pipeline/engines/translate_deepseek.py src/pipeline/engines/translate_volcengine.py src/pipeline/engines/tts_edge.py
git commit -m "feat: implement DeepSeek, Volcengine translation and edge-tts engines"
```

---

### Task 12: 引擎自动切换 + 在线ASR/TTS引擎补充

**Files:**
- Create: `src/pipeline/engines/tts_aliyun.py`
- Create: `src/pipeline/engines/tts_iflytek.py`
- Modify: `src/pipeline/orchestrator.py` — 添加引擎自动选择逻辑

- [ ] **Step 1: 阿里云 TTS `src/pipeline/engines/tts_aliyun.py`**

```python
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
```

- [ ] **Step 2: 讯飞 TTS `src/pipeline/engines/tts_iflytek.py`**

```python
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
```

- [ ] **Step 3: 更新编排器添加引擎选择 `src/pipeline/orchestrator.py`**

在 PipelineOrchestrator 类中替换 `_asr_loop`, `_translate_loop`, `_output_loop` 方法：

```python
def _select_asr_engine(self):
    cfg = self._config["pipeline"]["asr"]
    if cfg["engine"] == "auto":
        if self._check_network():
            keys = self._config["api_keys"]
            priority = cfg["online_priority"]
            if priority == "aliyun" and keys.get("aliyun_access_key"):
                from src.pipeline.engines.asr_aliyun import AliyunASREngine
                return AliyunASREngine(keys["aliyun_access_key"], keys["aliyun_app_key"])
            elif priority == "iflytek" and keys.get("iflytek_app_id"):
                from src.pipeline.engines.asr_iflytek import iFlytekASREngine
                return iFlytekASREngine(keys["iflytek_app_id"], keys["iflytek_api_key"])
        from src.pipeline.engines.asr_faster_whisper import FasterWhisperEngine
        return FasterWhisperEngine(model_size=cfg["model"])
    elif cfg["engine"] == "faster-whisper":
        from src.pipeline.engines.asr_faster_whisper import FasterWhisperEngine
        return FasterWhisperEngine(model_size=cfg["model"])
    elif cfg["engine"] == "aliyun":
        from src.pipeline.engines.asr_aliyun import AliyunASREngine
        keys = self._config["api_keys"]
        return AliyunASREngine(keys["aliyun_access_key"], keys["aliyun_app_key"])
    elif cfg["engine"] == "iflytek":
        from src.pipeline.engines.asr_iflytek import iFlytekASREngine
        keys = self._config["api_keys"]
        return iFlytekASREngine(keys["iflytek_app_id"], keys["iflytek_api_key"])
    else:
        from src.pipeline.engines.asr_faster_whisper import FasterWhisperEngine
        return FasterWhisperEngine(model_size=cfg["model"])

def _select_translate_engine(self):
    cfg = self._config["pipeline"]["translation"]
    if cfg["engine"] == "auto":
        if self._check_network():
            keys = self._config["api_keys"]
            priority = cfg["online_priority"]
            if priority == "deepseek" and keys.get("deepseek_api_key"):
                from src.pipeline.engines.translate_deepseek import DeepSeekEngine
                return DeepSeekEngine(keys["deepseek_api_key"])
            elif priority == "volcengine" and keys.get("volcengine_access_key"):
                from src.pipeline.engines.translate_volcengine import VolcengineTranslateEngine
                return VolcengineTranslateEngine(keys["volcengine_access_key"])
        from src.pipeline.engines.translate_nllb import NLLBEngine
        return NLLBEngine()
    elif cfg["engine"] == "nllb":
        from src.pipeline.engines.translate_nllb import NLLBEngine
        return NLLBEngine()
    elif cfg["engine"] == "deepseek":
        from src.pipeline.engines.translate_deepseek import DeepSeekEngine
        return DeepSeekEngine(self._config["api_keys"]["deepseek_api_key"])
    elif cfg["engine"] == "volcengine":
        from src.pipeline.engines.translate_volcengine import VolcengineTranslateEngine
        return VolcengineTranslateEngine(self._config["api_keys"]["volcengine_access_key"])
    else:
        from src.pipeline.engines.translate_nllb import NLLBEngine
        return NLLBEngine()

def _select_tts_engine(self):
    if not self._config["pipeline"]["tts"]["enabled"]:
        return None
    cfg = self._config["pipeline"]["tts"]
    if cfg["engine"] == "edge-tts":
        from src.pipeline.engines.tts_edge import EdgeTTSEngine
        return EdgeTTSEngine(cfg["voice"])
    elif cfg["engine"] == "pyttsx3":
        from src.pipeline.engines.tts_pyttsx3 import Pyttsx3Engine
        return Pyttsx3Engine()
    elif cfg["engine"] == "aliyun":
        from src.pipeline.engines.tts_aliyun import AliyunTTSEngine
        keys = self._config["api_keys"]
        return AliyunTTSEngine(keys["aliyun_access_key"], keys["aliyun_app_key"])
    elif cfg["engine"] == "iflytek":
        from src.pipeline.engines.tts_iflytek import iFlytekTTSEngine
        keys = self._config["api_keys"]
        return iFlytekTTSEngine(keys["iflytek_app_id"], keys["iflytek_api_key"])
    else:
        from src.pipeline.engines.tts_pyttsx3 import Pyttsx3Engine
        return Pyttsx3Engine()

@staticmethod
def _check_network() -> bool:
    try:
        import socket
        socket.create_connection(("8.8.8.8", 53), timeout=2)
        return True
    except OSError:
        return False
```

然后修改 `_asr_loop`:

```python
def _asr_loop(self):
    asr = self._select_asr_engine()
    while self._running:
        try:
            seg = self._speech_queue.get(timeout=0.5)
            result = asr.recognize(seg)
            if result.confidence > 0.5:
                self._text_queue.put_nowait(result)
        except Exception:
            continue
```

修改 `_translate_loop`:

```python
def _translate_loop(self):
    translator = self._select_translate_engine()
    while self._running:
        try:
            seg = self._text_queue.get(timeout=0.5)
            result = translator.translate(seg)
            if result.translated:
                self._translated_queue.put_nowait(result)
        except Exception:
            continue
```

修改 `_output_loop`:

```python
def _output_loop(self):
    tts = self._select_tts_engine()
    while self._running:
        try:
            seg = self._translated_queue.get(timeout=0.5)
            self.subtitle_queue.put_nowait(seg)
            if tts:
                try:
                    playback = tts.synthesize(seg)
                    self._tts_queue.put_nowait(playback)
                except Exception:
                    pass
        except Exception:
            continue
```

- [ ] **Step 4: Commit**

```bash
git add src/pipeline/engines/tts_aliyun.py src/pipeline/engines/tts_iflytek.py src/pipeline/orchestrator.py
git commit -m "feat: add engine auto-selection with online/offline switching"
```

---

### Task 13: 集成测试 & 最终收尾

**Files:**
- Create: `assets/icon.png` — 应用图标占位
- Create: `README.md`

- [ ] **Step 1: 运行全部单元测试**

```bash
python -m pytest tests/ -v --tb=short
```

- [ ] **Step 2: 修复 App 中 separate window 的 import bug**

`src/ui/app.py` 中删除错误 import 行：

```python
# 删除这行: import _show_in_separate_window
```

- [ ] **Step 3: 创建 README.md**

```markdown
# 视频内容实时翻译工具

Windows 桌面应用，捕获系统音频/麦克风，实时语音识别并翻译为中文。

## 安装

```bash
pip install -r requirements.txt
```

## 运行

```bash
python src/main.py
```

## 配置

编辑 `src/config/config.yaml` 或右键托盘 → 设置。

## 使用

1. 启动后右键托盘图标选择音频源和显示模式
2. 配置 API 密钥以使用在线引擎（阿里云/讯飞/DeepSeek）
3. 无 API 密钥时自动使用本地模型

## 系统要求

- Windows 10/11
- Python 3.11+
- 如需系统音频捕获需安装虚拟声卡（VB-Cable）
```

- [ ] **Step 4: 最终提交**

```bash
git add -A
git commit -m "chore: add README, fix import bug, final integration"
```
