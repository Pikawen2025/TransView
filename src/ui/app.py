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
        self._active = False

        self._init_tray()
        self._connect_pipeline()

    def _init_tray(self):
        self._tray = QSystemTrayIcon()
        self._tray.setIcon(_create_fallback_icon())
        self._tray.setToolTip("实时翻译 - 已启用")

        menu = QMenu()

        self._active_action = menu.addAction("暂停翻译")
        self._active_action.setCheckable(True)
        self._active_action.setChecked(self._active)
        self._active_action.triggered.connect(self._toggle_active)

        menu.addSeparator()

        mode_menu = menu.addMenu("显示模式")
        self._mode_actions: dict[str, QAction] = {}
        for mode_id, mode_name in [
            ("overlay", "悬浮字幕条"), ("window", "独立窗口"),
            ("bilingual", "双行字幕"), ("chinese-only", "纯中文")
        ]:
            action = mode_menu.addAction(mode_name)
            action.setCheckable(True)
            action.setChecked(self._config["display"]["mode"] == mode_id)
            action.triggered.connect(lambda checked, m=mode_id: self._switch_mode(m))
            self._mode_actions[mode_id] = action

        tts_action = menu.addAction("TTS 朗读")
        tts_action.setCheckable(True)
        tts_action.setChecked(self._config["pipeline"]["tts"]["enabled"])
        tts_action.triggered.connect(lambda checked: self._toggle_tts(checked))

        self._duck_action = menu.addAction("朗读时压低原声")
        self._duck_action.setCheckable(True)
        self._duck_action.setChecked(self._config["pipeline"]["tts"].get("duck_original", True))
        self._duck_action.triggered.connect(lambda checked: self._toggle_duck(checked))

        menu.addSeparator()

        self._startup_action = menu.addAction("开机自启")
        self._startup_action.setCheckable(True)
        self._startup_action.setChecked(self._is_startup_enabled())
        self._startup_action.triggered.connect(self._toggle_startup)

        settings_action = menu.addAction("设置...")
        settings_action.triggered.connect(self._show_settings)

        menu.addSeparator()
        quit_action = menu.addAction("退出")
        quit_action.triggered.connect(self._quit)

        self._tray.setContextMenu(menu)
        self._tray.show()

        self._update_tray_state()

        # Show startup notification
        self._tray.showMessage(
            "实时翻译已启动",
            "正在捕获系统音频...\n右键托盘图标进行设置",
            QSystemTrayIcon.MessageIcon.Information,
            2000,
        )

    def _connect_pipeline(self):
        started = self._audio_capture.start(self._orchestrator.feed_audio, mode="loopback")
        if not started:
            self._overlay.show_subtitle("音频捕获失败", "未检测到系统音频回环设备")
            self._tray.showMessage("启动失败", "未检测到 WASAPI 回环设备",
                                   QSystemTrayIcon.MessageIcon.Warning, 5000)
            return
        self._active = True
        self._update_tray_state()

        self._overlay.show_subtitle("实时翻译已启动", "等待系统音频...")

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

    def _toggle_active(self, checked: bool = None):
        if checked is not None:
            if checked:
                self._activate()
            else:
                self._deactivate()
        elif self._active:
            self._deactivate()
        else:
            self._activate()

    def _activate(self):
        self._active = True
        self._audio_capture.start(self._orchestrator.feed_audio, mode="loopback")
        self._orchestrator.start()
        self._update_tray_state()
        self._overlay.show_subtitle("实时翻译已启用", "正在捕获系统音频...")

    def _deactivate(self):
        self._active = False
        self._orchestrator.stop()
        self._audio_capture.stop()
        self._update_tray_state()
        self._overlay.show_subtitle("实时翻译已暂停", "")

    def _update_tray_state(self):
        if self._active:
            self._active_action.setText("暂停翻译")
            self._tray.setToolTip("实时翻译 - 已启用")
        else:
            self._active_action.setText("启用翻译")
            self._tray.setToolTip("实时翻译 - 已暂停")

    def _is_startup_enabled(self) -> bool:
        import os
        startup_dir = os.path.join(os.environ["APPDATA"],
                                   "Microsoft", "Windows", "Start Menu",
                                   "Programs", "Startup")
        shortcut = os.path.join(startup_dir, "TransView.lnk")
        return os.path.isfile(shortcut)

    def _toggle_startup(self, enabled: bool):
        import os
        startup_dir = os.path.join(os.environ["APPDATA"],
                                   "Microsoft", "Windows", "Start Menu",
                                   "Programs", "Startup")
        shortcut = os.path.join(startup_dir, "TransView.lnk")

        if enabled:
            import pythoncom
            from win32com.client import Dispatch
            try:
                shell = Dispatch("WScript.Shell")
                sc = shell.CreateShortcut(shortcut)
                sc.TargetPath = sys.executable
                sc.Arguments = f'"{os.path.abspath("src/main.py")}"'
                sc.WorkingDirectory = os.path.abspath(".")
                sc.Description = "实时翻译系统"
                sc.Save()
            except Exception:
                # Fallback: create a .bat file
                bat = os.path.join(startup_dir, "TransView.bat")
                with open(bat, "w") as f:
                    f.write(f'@echo off\ncd /d "{os.path.abspath(".")}"\n'
                            f'"{sys.executable}" "{os.path.abspath("src/main.py")}"\n')
        else:
            for fname in [shortcut, os.path.join(startup_dir, "TransView.bat")]:
                try:
                    os.remove(fname)
                except OSError:
                    pass

    def _switch_mode(self, mode: str):
        self._config["display"]["mode"] = mode
        self._overlay.set_mode(mode)

    def _toggle_tts(self, enabled: bool):
        self._config["pipeline"]["tts"]["enabled"] = enabled

    def _toggle_duck(self, enabled: bool):
        self._config["pipeline"]["tts"]["duck_original"] = enabled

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
