import pytest
import sys


@pytest.mark.skipif(not hasattr(sys, 'argv'), reason="UI test requires display")
def test_settings_dialog_creation():
    from PyQt6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication(sys.argv)
    from src.ui.settings_dialog import SettingsDialog
    config = {
        "pipeline": {
            "asr": {"engine": "auto", "model": "tiny", "language": "auto", "online_priority": "aliyun"},
            "translation": {"engine": "auto", "target_lang": "zh-CN", "online_priority": "deepseek"},
            "tts": {"engine": "pyttsx3", "voice": "", "enabled": False},
            "vad": {"sensitivity": 0.5, "silence_duration": 0.5},
        },
        "display": {"mode": "overlay", "subtitle_duration": 5, "font_size": 20, "opacity": 0.85},
        "api_keys": {},
    }
    dialog = SettingsDialog(config)
    assert dialog.windowTitle() == "设置"
    result = dialog.get_config()
    assert result == config
