import sys
from PyQt6.QtWidgets import (
    QApplication, QMenu, QSystemTrayIcon, QWidget, QVBoxLayout, QTextEdit,
)
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QIcon, QAction, QPixmap, QColor, QPainter, QPainterPath

from src.pipeline.orchestrator import PipelineOrchestrator
from src.pipeline.audio_capture import AudioCapture
from src.pipeline.engines.base import TranslatedSegment
from src.ui.subtitle_overlay import SubtitleOverlay
from src.ui.settings_dialog import SettingsDialog
from src.config.loader import load_config, save_config


def _create_fallback_icon() -> QIcon:
    """Create a small coloured pixmap as a fallback tray icon."""
    pixmap = QPixmap(64, 64)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setBrush(QColor("#4A90D9"))
    painter.setPen(Qt.PenStyle.NoPen)
    mask = QPainterPath()
    mask.addRoundedRect(4, 4, 56, 56, 12, 12)
    painter.drawPath(mask)
    painter.end()
    return QIcon(pixmap)


class TranslatorApp(QApplication):
    def __init__(self, config: dict):
        super().__init__(sys.argv)
        self._config = config
        self.setQuitOnLastWindowClosed(False)

        self._orchestrator = PipelineOrchestrator(config)
        self._audio_capture = AudioCapture()
        self._overlay = SubtitleOverlay(config)
        self._separate_window: QWidget | None = None
        self._separate_label: QTextEdit | None = None

        self._init_tray()
        self._connect_pipeline()

    def _init_tray(self):
        self._tray = QSystemTrayIcon()
        self._tray.setIcon(_create_fallback_icon())
        self._tray.setToolTip("视频实时翻译")

        menu = QMenu()

        mode_menu = menu.addMenu("显示模式")
        for mode_id, mode_name in [
            ("overlay", "悬浮字幕条"), ("window", "独立窗口"),
            ("bilingual", "双行字幕"), ("chinese-only", "纯中文")
        ]:
            action = mode_menu.addAction(mode_name)
            action.setCheckable(True)
            action.setChecked(self._config["display"]["mode"] == mode_id)
            action.triggered.connect(lambda checked, m=mode_id: self._switch_mode(m))

        menu.addSeparator()

        menu.addSeparator()

        audio_menu = menu.addMenu("音频源")
        loopback_action = audio_menu.addAction("系统音频 (Loopback)")
        loopback_action.setCheckable(True)
        loopback_action.setChecked(True)
        loopback_action.triggered.connect(lambda: self._switch_audio_source("loopback"))
        mic_action = audio_menu.addAction("麦克风")
        mic_action.setCheckable(True)
        mic_action.triggered.connect(lambda: self._switch_audio_source("microphone"))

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

        # Show startup notification
        self._tray.showMessage(
            "TransView 已启动",
            "等待系统音频...\n右键托盘图标切换音频源",
            QSystemTrayIcon.MessageIcon.Information,
            2000,
        )

    def _connect_pipeline(self):
        # Default: try loopback first, fall back to microphone
        mode = "loopback" if self._audio_capture.find_loopback_device() else "microphone"
        started = self._audio_capture.start(self._orchestrator.feed_audio, mode=mode)
        if not started:
            print("Audio capture failed — pipeline running without audio input.")
            print("Right-click tray icon to configure audio source.")

        # Show the overlay immediately so user knows app is running
        self._overlay.show_subtitle("TransView 已启动", "等待音频...")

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
        if self._separate_window is None:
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
        self._separate_label.append(f"[{seg.lang_from}->{seg.lang_to}] {seg.translated}")

    def _switch_mode(self, mode: str):
        self._config["display"]["mode"] = mode
        self._overlay.set_mode(mode)

    def _switch_audio_source(self, source: str):
        self._audio_capture.stop()
        if source == "loopback":
            if not self._audio_capture.find_loopback_device():
                print("No loopback device available")
                return
            started = self._audio_capture.start(self._orchestrator.feed_audio, mode="loopback")
        else:
            import sounddevice as sd
            device = sd.default.device[0]  # default input (microphone)
            started = self._audio_capture.start(self._orchestrator.feed_audio, mode="microphone", device=device)

        if not started:
            print(f"Failed to switch to {source}")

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
