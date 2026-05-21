# 视频内容实时翻译工具 — 设计文档

**日期**: 2026-05-21
**状态**: 待实现

---

## 1. 概述

Windows 桌面应用，捕获任意音频源（系统音频/麦克风），实时语音识别并翻译为中文，以字幕叠加层显示，同时可选 TTS 朗读译文。

- **源语言**：自动检测
- **目标语言**：简体中文
- **平台**：Windows 10/11
- **技术栈**：Python + PyQt6

---

## 2. 系统架构

### 2.1 管道式设计

```
[系统音频/Mic] → [VAD语音检测] → [ASR识别] → [翻译引擎] → [TTS朗读] → [字幕叠加]
      ↑               ↑              ↑              ↑              ↑
  WASAPI捕获      Silero VAD    可插拔引擎    可插拔引擎     可插拔引擎
```

- 每个阶段独立线程，通过 `queue.Queue` 传递带时间戳的消息
- PyQt6 主线程专注 UI 渲染和事件处理
- 各阶段通过统一抽象接口实现可插拔

### 2.2 消息格式

| 阶段 | 输出类型 | 字段 |
|------|---------|------|
| 音频捕获 | `AudioChunk` | `data: bytes, timestamp: float, sample_rate: int` |
| VAD | `SpeechSegment` | `audio: bytes, start_time: float, end_time: float, lang_hint: str` |
| ASR | `TextSegment` | `text: str, lang: str, start_time: float, end_time: float, confidence: float` |
| 翻译 | `TranslatedSegment` | `original: str, translated: str, lang_from: str, lang_to: str, start_time: float, end_time: float` |
| TTS | `AudioPlayback` | `audio: bytes, text: str, is_complete: bool` |

### 2.3 时序控制

- VAD 检测到语音结束后延迟 **0.5s** 发出段，减少抖动
- 队列最大长度 50，超出丢弃最旧段（背压保护）
- 字幕默认显示 **5 秒**后消失，可配置
- TTS 新翻译到达时中断当前朗读，立即播放新内容

---

## 3. 引擎配置

### 3.1 ASR 语音识别

| 引擎 | 类型 | 优先级 | 说明 |
|------|------|--------|------|
| FasterWhisperEngine | 本地 | fallback | faster-whisper，支持 tiny/base/small/medium/large |
| AliyunASREngine | 在线 | 第一优先 | 阿里云语音识别，实时流式 |
| iFlytekASREngine | 在线 | 第二优先 | 讯飞语音识别，多语种 |

### 3.2 翻译

| 引擎 | 类型 | 优先级 | 说明 |
|------|------|--------|------|
| NLLBEngine | 本地 | fallback | Meta NLLB-200 |
| DeepSeekEngine | 在线 | 第一优先 | DeepSeek 大模型翻译 |
| VolcengineTranslateEngine | 在线 | 第二优先 | 火山引擎翻译 |

### 3.3 TTS 朗读

| 引擎 | 类型 | 优先级 | 说明 |
|------|------|--------|------|
| Pyttsx3Engine | 本地 | fallback | 系统自带 TTS |
| EdgeTTSEngine | 在线(免费) | 第一优先 | Microsoft Edge TTS |
| AliyunTTSEngine | 在线 | 可选 | 阿里云语音合成 |
| iFlytekTTSEngine | 在线 | 可选 | 讯飞语音合成 |

### 3.4 在线/离线自动切换

```
启动 → 检查网络 → 在线 → 使用在线引擎
                  → 离线 → 降级本地模型
运行中网络恢复 → 自动切回在线
API 连续失败 3 次 → 临时降级，5 分钟后重试
```

### 3.5 降级链

```
ASR:  阿里云 → 讯飞 → 本地 faster-whisper
翻译: DeepSeek → 火山引擎 → 本地 NLLB
TTS:  edge-tts → pyttsx3 → 静默
```

---

## 4. UI 设计

### 4.1 四种显示模式（可切换）

1. **悬浮字幕条**：窗口底部半透明黑底 + 毛玻璃，始终置顶
2. **独立翻译窗口**：可拖拽面板，与视频窗口分离
3. **双行字幕**：原文（灰色）在上，译文（金色高亮）在下
4. **纯中文字幕**：仅显示中文翻译，最简洁

### 4.2 系统托盘

右键托盘图标弹出菜单：
- 切换显示模式
- 切换音频源（系统音频 / 麦克风）
- 在线/离线模式
- TTS 朗读开关
- 详细设置
- 退出

### 4.3 设置窗口（独立对话框）

- ASR 引擎选择和 API key 配置
- 翻译引擎选择和 API key 配置
- TTS 引擎选择、音色、开关
- 显示设置（模式、字号、透明度、字幕时长）
- VAD 灵敏度调节

---

## 5. 配置文件

`config.yaml`：

```yaml
pipeline:
  asr:
    engine: auto
    model: medium
    language: auto
    online_priority: aliyun  # aliyun | iflytek
  translation:
    engine: auto
    target_lang: zh-CN
    online_priority: deepseek  # deepseek | volcengine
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

---

## 6. 异常处理

| 场景 | 处理 |
|------|------|
| 无音频设备 | 启动时检测，弹窗提示安装虚拟声卡 |
| 设备被占用 | 自动重试 3 次 |
| 持续噪音超 15s | 强制切分 |
| ASR 置信度 < 0.5 | 丢弃该段 |
| API 调用失败 | 降级到下一优先级引擎 |
| 翻译结果空 | 丢弃不显示 |
| TTS 失败 | 静默跳过 |
| CPU > 80% | 自动使用更小的 ASR 模型 |
| 系统休眠 | 暂停管道，唤醒后恢复 |
| 无语音输入超 30s | 待机状态 |

---

## 7. 项目结构规划

```
video-translator/
├── src/
│   ├── main.py              # 入口，启动 UI
│   ├── pipeline/
│   │   ├── orchestrator.py  # 管道总控，创建/管理各阶段线程
│   │   ├── audio_capture.py # WASAPI 系统音频捕获
│   │   ├── vad.py           # Silero VAD 语音检测
│   │   └── engines/
│   │       ├── base.py          # 抽象接口定义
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
│   │   ├── app.py           # PyQt6 主应用 + 托盘
│   │   ├── subtitle_overlay.py  # 字幕叠加层（四种模式）
│   │   └── settings_dialog.py    # 设置对话框
│   └── config/
│       ├── config.yaml       # 默认配置
│       └── loader.py         # 配置加载
├── tests/
│   ├── test_vad.py
│   ├── test_asr.py
│   ├── test_translate.py
│   ├── test_pipeline.py
│   └── test_ui.py
├── assets/                   # 图标等资源
├── requirements.txt
└── README.md
```

---

## 8. 关键依赖

```
PyQt6>=6.5
faster-whisper>=1.0
torch>=2.0
silero-vad>=5.0
pyaudio>=0.2  (或 sounddevice)
edge-tts>=6.0
pyttsx3>=2.90
numpy>=1.24
pyyaml>=6.0
sounddevice>=0.4  (WASAPI loopback)
```

## 9. 测试策略

- **单元测试**：VAD 检测、消息队列行为、引擎接口 mock、字幕状态
- **集成测试**：预录多语言视频片段，完整管道端到端验证
- **手动测试**：浏览器视频、本地播放器、麦克风模式、四种显示模式、TTS、休眠恢复

---

## 10. 扩展预留

管道架构支持后期无缝插入：
- **上下文感知翻译**：翻译阶段加入滑动窗口缓存历史翻译
- **说话人分离**：在 VAD 和 ASR 之间插入 Diarization 阶段
- **字幕历史面板**：滚动查看过去的翻译记录
