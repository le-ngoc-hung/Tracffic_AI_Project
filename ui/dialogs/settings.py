from typing import Optional

from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
)

from core.voice_provider import verify_gemini_api_key
from core.voice_settings import AISettings, save_ai_settings


class SettingsDialog(QDialog):
    """
    Cửa sổ Cài đặt hệ thống:
      - Chọn ngôn ngữ giao diện (Tiếng Việt mặc định / English)
      - Chọn ngôn ngữ giọng đọc AI (Tiếng Việt mặc định / English)
      - Chọn tốc độ đọc lỗi (0.75x - 2.00x) giúp đọc nhanh khi nhiều xe vi phạm
      - Cấu hình bật/tắt tự động đọc, thời gian chống lặp & Google AI Studio API Key
    """

    SPEED_PRESETS = [
        ("0.85x — Chậm (Slow)", 0.85),
        ("1.00x — Bình thường (Normal)", 1.00),
        ("1.25x — Nhanh (Fast)", 1.25),
        ("1.50x — Rất nhanh (Very Fast)", 1.50),
        ("1.75x — Cấp tốc (Rapid)", 1.75),
        ("2.00x — Tối đa (Max)", 2.00),
    ]

    def __init__(self, settings: AISettings, parent=None):
        super().__init__(parent)
        self.settings = settings
        self.saved_settings: Optional[AISettings] = None
        is_en = str(settings.ui_language).lower() == "en"

        self.setWindowTitle("System & AI Voice Settings" if is_en else "⚙️ Cài Đặt Hệ Thống & Giọng Đọc AI")
        self.resize(520, 420)
        self.setStyleSheet(
            """
            QDialog, QWidget { background-color: #161b22; color: #e6edf3; font-family: 'Segoe UI'; font-size: 12px; }
            QLineEdit, QComboBox, QDoubleSpinBox {
                background-color: #0d1117; border: 1px solid #30363d; border-radius: 4px; padding: 5px 8px; color: #e6edf3;
            }
            QPushButton {
                background-color: #21262d; border: 1px solid #30363d; border-radius: 6px; padding: 7px 14px; color: #e6edf3; font-weight: bold;
            }
            QPushButton:hover { background-color: #30363d; border-color: #58a6ff; }
            """
        )

        layout = QVBoxLayout(self)

        # Group 1: Language Options
        lang_group = QGroupBox("🌐 NGÔN NGỮ HỆ THỐNG && GIỌNG ĐỌC" if not is_en else "🌐 SYSTEM && VOICE LANGUAGE")
        lg = QGridLayout(lang_group)

        lg.addWidget(QLabel("Ngôn ngữ giao diện hệ thống:" if not is_en else "System UI Language:"), 0, 0)
        self.combo_ui_lang = QComboBox()
        self.combo_ui_lang.addItem("Tiếng Việt (Mặc định)", "vi")
        self.combo_ui_lang.addItem("English", "en")
        self.combo_ui_lang.setCurrentIndex(1 if str(settings.ui_language).lower() == "en" else 0)
        lg.addWidget(self.combo_ui_lang, 0, 1)

        lg.addWidget(QLabel("Ngôn ngữ giọng đọc lỗi:" if not is_en else "Violation Voice Language:"), 1, 0)
        self.combo_voice_lang = QComboBox()
        self.combo_voice_lang.addItem("Tiếng Việt (Mặc định)", "vi")
        self.combo_voice_lang.addItem("English", "en")
        self.combo_voice_lang.setCurrentIndex(1 if str(settings.voice_language).lower() == "en" else 0)
        lg.addWidget(self.combo_voice_lang, 1, 1)

        layout.addWidget(lang_group)

        # Group 2: Speech Speed & AI Options
        voice_group = QGroupBox("🔊 TỐC ĐỘ ĐỌC LỖI && CẤU HÌNH AI" if not is_en else "🔊 READING SPEED && AI CONFIG")
        vg = QGridLayout(voice_group)

        vg.addWidget(QLabel("Tốc độ đọc nhanh/chậm:" if not is_en else "Speech Reading Speed:"), 0, 0)
        speed_row = QHBoxLayout()
        self.combo_speed_preset = QComboBox()
        for label, val in self.SPEED_PRESETS:
            self.combo_speed_preset.addItem(label, val)
        self.spin_speed = QDoubleSpinBox()
        self.spin_speed.setRange(0.75, 2.00)
        self.spin_speed.setSingleStep(0.05)
        self.spin_speed.setSuffix("x")
        cur_rate = float(getattr(settings, "speech_rate", 1.0))
        self.spin_speed.setValue(cur_rate)

        # Match closest preset
        best_idx = min(range(len(self.SPEED_PRESETS)), key=lambda i: abs(self.SPEED_PRESETS[i][1] - cur_rate))
        self.combo_speed_preset.setCurrentIndex(best_idx)
        self.combo_speed_preset.currentIndexChanged.connect(self._on_preset_changed)

        speed_row.addWidget(self.combo_speed_preset, stretch=1)
        speed_row.addWidget(self.spin_speed)
        vg.addLayout(speed_row, 0, 1)

        hint = QLabel(
            "💡 Tăng tốc độ (1.25x - 1.75x) giúp đọc kịp khi nhiều xe mắc lỗi liên tiếp."
            if not is_en
            else "💡 Higher speed (1.25x - 1.75x) helps read alerts faster during heavy violations."
        )
        hint.setStyleSheet("color: #8b949e; font-size: 11px;")
        vg.addWidget(hint, 1, 0, 1, 2)

        self.chk_voice_enabled = QCheckBox(
            "Tự động đọc thành tiếng khi phát hiện vi phạm mới"
            if not is_en
            else "Automatically speak aloud when new violations occur"
        )
        self.chk_voice_enabled.setChecked(bool(settings.voice_enabled))
        vg.addWidget(self.chk_voice_enabled, 2, 0, 1, 2)

        self.chk_ai_polish = QCheckBox(
            "Dùng AI Gemini chuẩn hóa câu && đọc giọng tự nhiên (Google AI Studio)"
            if not is_en
            else "Use Gemini AI sentence polish && neural TTS (Google AI Studio)"
        )
        self.chk_ai_polish.setChecked(bool(settings.use_ai_text_polish))
        vg.addWidget(self.chk_ai_polish, 3, 0, 1, 2)

        vg.addWidget(QLabel("Khoảng chống lặp (giây):" if not is_en else "Alert Cooldown (sec):"), 4, 0)
        self.spin_cooldown = QDoubleSpinBox()
        self.spin_cooldown.setRange(1.0, 60.0)
        self.spin_cooldown.setSingleStep(1.0)
        self.spin_cooldown.setValue(float(settings.cooldown_seconds))
        vg.addWidget(self.spin_cooldown, 4, 1)

        vg.addWidget(QLabel("Google AI Studio Key (.env):"), 5, 0)
        api_row = QHBoxLayout()
        api_row.setSpacing(6)
        self.edit_api_key = QLineEdit(settings.google_ai_api_key)
        self.edit_api_key.setPlaceholderText(
            "Paste Gemini API Key (saved to .env)..."
            if is_en
            else "Dán Google AI Studio Key (lưu tự động vào .env)..."
        )
        self.edit_api_key.setEchoMode(QLineEdit.EchoMode.PasswordEchoOnEdit)
        api_row.addWidget(self.edit_api_key, stretch=1)

        self.btn_test_api = QPushButton("🔍 Test" if is_en else "🔍 Kiểm tra")
        self.btn_test_api.setToolTip(
            "Verify connection to Google AI Studio with the entered key"
            if is_en
            else "Kiểm tra nhanh kết nối Google AI Studio với key vừa nhập"
        )
        self.btn_test_api.clicked.connect(self._test_api_key)
        api_row.addWidget(self.btn_test_api)
        vg.addLayout(api_row, 5, 1)

        has_key = bool((settings.google_ai_api_key or "").strip())
        self.lbl_api_status = QLabel(
            (
                "🟢 API Key configured (.env). Paste a new key above anytime to replace it."
                if is_en
                else "🟢 Đã có API Key (từ .env). Bạn có thể dán key mới bất kỳ lúc nào rồi bấm Lưu."
            )
            if has_key
            else (
                "⚪ No API Key yet — paste your Google AI Studio Key above and click Save to enable Gemini AI."
                if is_en
                else "⚪ Chưa có API Key — dán Google AI Studio Key vào ô trên rồi bấm Lưu để kích hoạt AI Gemini."
            )
        )
        self.lbl_api_status.setWordWrap(True)
        self.lbl_api_status.setStyleSheet(
            f"color: {'#3fb950' if has_key else '#d29922'}; font-size: 11px;"
        )
        vg.addWidget(self.lbl_api_status, 6, 0, 1, 2)

        layout.addWidget(voice_group)

        btn_row = QHBoxLayout()
        btn_row.addStretch()
        btn_cancel = QPushButton("Cancel" if is_en else "Hủy")
        btn_cancel.clicked.connect(self.reject)
        btn_row.addWidget(btn_cancel)

        btn_save = QPushButton("💾 Save Settings" if is_en else "💾 Lưu Cài Đặt")
        btn_save.setStyleSheet("background-color: #238636; border-color: #2ea043; color: white;")
        btn_save.clicked.connect(self._save)
        btn_row.addWidget(btn_save)
        layout.addLayout(btn_row)

    def _on_preset_changed(self, idx: int) -> None:
        val = self.combo_speed_preset.itemData(idx)
        if val is not None:
            self.spin_speed.setValue(float(val))

    def _test_api_key(self) -> None:
        lang = str(self.combo_ui_lang.currentData() or "vi")
        key_val = self.edit_api_key.text().strip()
        self.btn_test_api.setEnabled(False)
        self.lbl_api_status.setText("⏳ Đang kiểm tra kết nối..." if lang != "en" else "⏳ Testing connection...")
        self.lbl_api_status.setStyleSheet("color: #60a5fa; font-size: 11px;")
        QApplication.processEvents()
        ok, msg = verify_gemini_api_key(key_val, lang=lang)
        self.lbl_api_status.setText(msg)
        self.lbl_api_status.setStyleSheet(
            f"color: {'#3fb950' if ok and '429' not in msg else ('#d29922' if ok else '#f85149')}; font-size: 11px;"
        )
        self.btn_test_api.setEnabled(True)

    def _save(self) -> None:
        updated = AISettings(
            google_ai_api_key=self.edit_api_key.text().strip(),
            text_model=self.settings.text_model,
            tts_model=self.settings.tts_model,
            tts_voice=self.settings.tts_voice,
            voice_enabled=self.chk_voice_enabled.isChecked(),
            use_ai_text_polish=self.chk_ai_polish.isChecked(),
            use_ai_tts_audio=self.chk_ai_polish.isChecked(),
            cooldown_seconds=float(self.spin_cooldown.value()),
            ui_language=str(self.combo_ui_lang.currentData() or "vi"),
            voice_language=str(self.combo_voice_lang.currentData() or "vi"),
            speech_rate=round(float(self.spin_speed.value()), 2),
        )
        save_ai_settings(updated)
        self.saved_settings = updated
        self.accept()
