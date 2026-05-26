from PyQt6.QtWidgets import (
    QDialog, QTabWidget, QVBoxLayout, QHBoxLayout, QFormLayout,
    QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit, QPushButton,
    QCheckBox, QWidget,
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
        self._asr_combo.addItems(["auto", "sherpa-onnx", "faster-whisper", "aliyun", "iflytek"])
        self._asr_combo.setCurrentText(self._config["pipeline"]["asr"]["engine"])
        layout.addRow("ASR 引擎:", self._asr_combo)

        self._asr_priority = QComboBox()
        self._asr_priority.addItems(["aliyun", "iflytek"])
        self._asr_priority.setCurrentText(self._config["pipeline"]["asr"]["online_priority"])
        layout.addRow("ASR 在线优先:", self._asr_priority)

        self._asr_lang_combo = QComboBox()
        self._asr_lang_combo.addItems(["auto", "en", "zh", "ja", "ko", "de", "fr"])
        self._asr_lang_combo.setCurrentText(self._config["pipeline"]["asr"].get("language", "auto"))
        layout.addRow("ASR 语言:", self._asr_lang_combo)

        self._model_combo = QComboBox()
        self._model_combo.addItems(["distil-small", "distil-medium", "tiny", "base", "small", "medium", "large"])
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
        self._tts_combo.addItems(["edge-tts", "pyttsx3", "piper", "aliyun", "iflytek"])
        self._tts_combo.setCurrentText(self._config["pipeline"]["tts"]["engine"])
        layout.addRow("TTS 引擎:", self._tts_combo)

        self._tts_enabled = QCheckBox()
        self._tts_enabled.setChecked(self._config["pipeline"]["tts"]["enabled"])
        layout.addRow("启用朗读:", self._tts_enabled)

        self._duck_original = QCheckBox()
        self._duck_original.setChecked(self._config["pipeline"]["tts"].get("duck_original", True))
        layout.addRow("朗读时压低原声:", self._duck_original)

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
        self._config["pipeline"]["asr"]["language"] = self._asr_lang_combo.currentText()
        self._config["pipeline"]["asr"]["online_priority"] = self._asr_priority.currentText()
        self._config["pipeline"]["asr"]["model"] = self._model_combo.currentText()
        self._config["pipeline"]["translation"]["engine"] = self._translate_combo.currentText()
        self._config["pipeline"]["translation"]["online_priority"] = self._translate_priority.currentText()
        self._config["pipeline"]["tts"]["engine"] = self._tts_combo.currentText()
        self._config["pipeline"]["tts"]["enabled"] = self._tts_enabled.isChecked()
        self._config["pipeline"]["tts"]["duck_original"] = self._duck_original.isChecked()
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
