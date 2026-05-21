# 视频内容实时翻译工具

Windows 桌面应用，捕获系统音频/麦克风，实时语音识别并翻译为中文。

## 功能

- 系统音频或麦克风实时采集
- 语音活动检测（VAD）自动分割句子
- 语音识别（ASR）：本地 faster-whisper / 阿里云 / 讯飞
- 翻译：本地 NLLB / DeepSeek / 火山引擎
- TTS 朗读：edge-tts / pyttsx3 / 阿里云 / 讯飞
- 四种字幕显示模式：悬浮条 / 独立窗 / 双行 / 纯中文
- 在线/离线自动切换

## 安装

```bash
pip install -r requirements.txt
```

## 运行

```bash
python src/main.py
```

## 配置

编辑 `src/config/config.yaml` 或右键托盘图标 → 设置。

### 在线引擎（可选）

配置 API 密钥以获得更高质量的识别和翻译：

- 阿里云语音识别：https://ai.aliyun.com/nls/asr
- 讯飞语音识别：https://www.xfyun.cn/services/voicedictation
- DeepSeek 翻译：https://platform.deepseek.com/
- 火山引擎翻译：https://www.volcengine.com/product/translate

无 API 密钥时自动使用本地模型。

## 系统要求

- Windows 10/11
- Python 3.11+
- 系统音频捕获需安装虚拟声卡（如 VB-Cable）
