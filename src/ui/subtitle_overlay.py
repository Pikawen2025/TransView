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
        # Keep subtitle visible — cleared by next show_subtitle call or long timeout
        self._timer.start(15000)  # 15s fallback clear

    def set_mode(self, mode: str):
        self._mode = mode

    def _clear_subtitle(self):
        self._original_label.setText("")
        self._translated_label.setText("")
        self.hide()

    def closeEvent(self, event):
        self.closed.emit()
        super().closeEvent(event)
