# 实时翻译系统 NPU 优化 — 进度文档

**日期**: 2026-05-22  
**当前分支**: master (领先 origin/master 14 commits)

---

## 总体进度: 第1阶段完成，待推送

### 第1阶段: 管线质量修复 ✅

修复了5个严重影响稳定性的 Bug：

| Commit | 描述 |
|--------|------|
| `b78d30c` | **TTS 同步播放** — 移除 SSML (导致音频膨胀 2.5-10x)、MP3→PCM 解码、同步播放防止回音 |
| `b78d30c` | **阿里云 ASR 重写** — 正确的 OpenAPI HMAC-SHA1 签名、Token 管理、float32→PCM 转换 |
| `b78d30c` | **VAD 调优** — 最小语音 0.15s、最大 4s 防止无界缓冲 |
| `b78d30c` | **faster-whisper 增强** — HF 国内镜像、内部 VAD 过滤、no_speech_prob 过滤 |
| `6a8d520` | **WASAPI loopback** — 15x 增益、纯回环模式 |

### 第2阶段: NPU 准备与本地 ASR ✅

**硬件确认**:
- Intel Core Ultra 7 270K Plus (Arrow Lake)
- NPU: Intel AI Boost 已检测 (~13 TOPS)
- OpenVINO 2026.1.0 已安装，NPU 设备可见

**ASR 引擎实现** (`src/pipeline/engines/asr_sherpa_onnx.py`):
- 基于 sherpa-onnx 1.13.2 + Whisper distil-small.en INT8
- **RTF: 0.037** — 比实时快 27 倍
- 5 秒音频在 0.18 秒内识别完毕
- 懒加载、INT8/FP32 自动检测
- 模型存放于 `models/` (已 gitignore)

**端到端延迟基准** (6.6s 语音段):

| 阶段 | 耗时 | 引擎 |
|------|------|------|
| ASR | 0.2–0.9s | sherpa-onnx (本地) |
| 翻译 | ~1.0s | DeepSeek API (在线) |
| TTS | ~2.0s | Edge TTS (在线) / ~0.1s pyttsx3 (本地) |
| **合计** | **~3.2s** | 顺序管线 |

### 第3阶段: 安全加固 ✅

- API 密钥已从 `config.yaml` 移至 `config.local.yaml` (gitignored)
- Config loader 支持 deep-merge 本地覆盖
- 全部 38 个 commit 的 git 历史已重写，密钥已清除

---

## 推送状态

- **本地**: 14 commits 待推送，历史已清理
- **远程**: 由于 GitHub (`github.com:443`) 连接超时，需要用代理/VPN 推送
- 推送命令: `git push --force origin master`

---

## 安装指南 (新环境)

```bash
# 依赖
pip install openvino onnxruntime-openvino sherpa-onnx scipy

# 模型 (433MB)
mkdir -p models
curl -L -o models/whisper-distil-small-en.tar.bz2 \
  "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-whisper-distil-small.en.tar.bz2"
cd models && tar xf whisper-distil-small-en.tar.bz2

# 密钥配置 (从 config.yaml.example 复制)
cp src/config/config.yaml.example src/config/config.local.yaml
# 填入真实 API 密钥

# 启动
python src/main.py
```

---

## 后续优化方向

### 达到 <1s 延迟需要:

1. **本地翻译模型** (节省 ~1s)
   - 安装 transformers + NLLB-200 蒸馏模型
   - 或使用较小的翻译模型 (如 Helsinki-NLP OPUS)
   - 预计可达 0.1-0.3s

2. **本地 TTS** (节省 ~1.9s)
   - pyttsx3 仅需 0.1s (中文质量待验证)
   - 或 piper-tts (更好的中文支持)

3. **流式/并行管线架构**
   - 说话同时进行 ASR (streaming ASR)
   - ASR 部分结果流式送入翻译
   - 翻译部分结果流式送入 TTS
   - 预期可降延迟至 <0.5s

4. **NPU 加速 ASR encoder** (收益有限)
   - Whisper encoder 可在 NPU 上编译成功 (静态 shape 需要 48s 首次编译)
   - 但 decoder 的动态 shape 不支持 NPU
   - CPU 上的 RTF 0.04 已远低于实际需要
   - NPU 加速优先级:**低**
