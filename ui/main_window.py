import time
from typing import Dict, Optional

import numpy as np
from PyQt6.QtGui import QKeyEvent
from PyQt6.QtWidgets import (
    QDialog,
    QMessageBox,
)

from core.ai_voice_narrator import ViolationVoiceWorker
from core.config_manager import ConfigManager
from core.database import ViolationDatabase, ViolationRecord
from core.detector import UnifiedTrafficDetector
from core.plate_anpr import LicensePlateANPR
from core.voice_settings import load_ai_settings
from ui.camera_controls import CameraControlsMixin
from ui.dialogs.camera import AddCameraDialog
from ui.dialogs.registry import VehicleRegistryDialog
from ui.dialogs.review import EvidenceAndReviewDialog
from ui.dialogs.settings import SettingsDialog
from ui.inference_worker import VideoInferenceWorker
from ui.options import DIRECTION_MODE_ITEMS, VERIFICATION_STATUSES
from ui.playback import Playback
from ui.violation_panel import ViolationPanelMixin
from ui.window_layout import MonitoringLayout

# Keep the original public imports available to existing callers.
__all__ = [
    "TrafficMonitoringWindow",
    "SettingsDialog",
    "AddCameraDialog",
    "VehicleRegistryDialog",
    "EvidenceAndReviewDialog",
    "DIRECTION_MODE_ITEMS",
    "VERIFICATION_STATUSES",
]


class TrafficMonitoringWindow(CameraControlsMixin, ViolationPanelMixin, MonitoringLayout):
    """
    Main PyQt6 Application Window for Smart Urban Traffic Monitoring System (DACN2).
    - Runs AI inference in a dedicated background QThread (VideoInferenceWorker)
    - Honest ANPR with confidence & UNREADABLE marking
    - Multi-frame confirmation & manual verification workflow
    - Search/filter & full CSV export
    """

    def __init__(self, initial_cam_key: str = "3"):
        super().__init__()
        self.setWindowTitle("Hệ Thống Giám Sát Giao Thông Đô Thị Thông Minh - AI Core & Honest ANPR (DACN2)")
        self._apply_dark_theme()

        self.config_mgr = ConfigManager("configs/camera_configs.json")
        self.db = ViolationDatabase()
        self.anpr = LicensePlateANPR("violations")
        self.detector = UnifiedTrafficDetector()
        self.ai_settings = load_ai_settings()

        self.current_cam_key = initial_cam_key
        self.is_paused: bool = False
        self._last_canvas_frame: Optional[np.ndarray] = None
        self._violations_by_row: Dict[int, ViolationRecord] = {}

        self._build_ui()
        self._apply_ui_language()
        self._fit_window_to_screen()
        if not (self.ai_settings.google_ai_api_key or "").strip():
            self.status_banner.setText(
                "💡 Chưa có Google AI Studio API Key — mở '⚙️ Cài đặt' để dán key (tự lưu vào .env); hiện dùng giọng dự phòng."
            )

        self.voice_worker = ViolationVoiceWorker(self.ai_settings, self)
        self.voice_worker.select_camera(initial_cam_key)
        self.voice_worker.narration_ready.connect(self._on_voice_narration_ready)
        self.voice_worker.start()

        initial_cfg = self.config_mgr.get_config(self.current_cam_key)
        self._sync_ui_controls_from_config(initial_cfg)
        self._refresh_violation_table()

        # Start background inference thread
        self.worker = VideoInferenceWorker(
            detector=self.detector,
            anpr=self.anpr,
            db=self.db,
            initial_config=initial_cfg,
            parent=self,
        )
        self._next_telemetry = 0.0
        self.playback = Playback(self.worker, self._on_worker_frame_ready)
        self.worker.violations_ready.connect(self._on_violations)
        self.worker.alert_started.connect(self._on_live_alert)
        self.worker.alert_finished.connect(self._finish_live_alert)
        self.worker.stream_error.connect(self._on_worker_stream_error)
        self.worker.status_message.connect(self._on_worker_status_message)
        self.worker.start()

        for k, btn in self.cam_buttons.items():
            btn.setChecked(k == self.current_cam_key)

    def _on_worker_frame_ready(
        self,
        annotated_canvas: np.ndarray,
        raw_canvas: np.ndarray,
        telemetry: dict,
    ) -> None:
        self._last_canvas_frame = raw_canvas
        self.video_canvas.update_frame(annotated_canvas)
        now = time.monotonic()
        if now >= self._next_telemetry:
            self._update_telemetry_labels(telemetry)
            self._next_telemetry = now + 0.2

    def _on_worker_stream_error(self, err_msg: str) -> None:
        self.status_banner.setText(f"❌ LỖI NGUỒN VIDEO: {err_msg}")

    def _on_worker_status_message(self, msg: str) -> None:
        self.status_banner.setText(msg)

    def _update_telemetry_labels(self, telemetry: dict) -> None:
        is_congested = telemetry.get("traffic_status") == "CONGESTED"
        in_roi = telemetry.get("vehicles_in_roi", 0)
        thresh = telemetry.get("congestion_threshold", 9)
        is_en = str(getattr(self.ai_settings, "ui_language", "vi")).lower() == "en"

        if is_congested:
            txt = f"⚠️ CONGESTED ({in_roi}/{thresh} ROI)" if is_en else f"⚠️ KẸT XE ({in_roi}/{thresh} xe ROI)"
            self.lbl_traffic_status.setText(txt)
            self.lbl_traffic_status.setStyleSheet(
                "background-color: #491217; color: #ff7b72; border: 1px solid #f85149; "
                "border-radius: 12px; padding: 2px 10px;"
            )
        else:
            txt = f"✅ NORMAL ({in_roi}/{thresh} ROI)" if is_en else f"✅ THÔNG THOÁNG ({in_roi}/{thresh} xe ROI)"
            self.lbl_traffic_status.setText(txt)
            self.lbl_traffic_status.setStyleSheet(
                "background-color: #123d24; color: #3fb950; border: 1px solid #2ea043; "
                "border-radius: 12px; padding: 2px 10px;"
            )

        counts = telemetry.get("counts", {})
        for v_type in ("Car", "Motorbike", "Bus", "Truck"):
            self.lbl_counts[v_type].setText(str(counts.get(v_type, 0)))

        if hasattr(self, "lbl_stream_badge") and not self.is_paused:
            is_live = bool(telemetry.get("is_live", False))
            health = telemetry.get("stream_health", "ONLINE")
            if health == "RECONNECTING":
                self.lbl_stream_badge.setText("🟡 RECONNECTING")
                self.lbl_stream_badge.setStyleSheet(
                    "background-color: #3d2e12; color: #d29922; border: 1px solid #d29922; "
                    "border-radius: 13px; padding: 2px 12px; font-weight: bold; font-size: 11px;"
                )
            elif is_live:
                self.lbl_stream_badge.setText("🔴 LIVE RTSP")
                self.lbl_stream_badge.setStyleSheet(
                    "background-color: #491217; color: #ff7b72; border: 1px solid #f85149; "
                    "border-radius: 13px; padding: 2px 12px; font-weight: bold; font-size: 11px;"
                )
            else:
                self.lbl_stream_badge.setText("🟢 VIDEO ONLINE")
                self.lbl_stream_badge.setStyleSheet(
                    "background-color: #123d24; color: #3fb950; border: 1px solid #2ea043; "
                    "border-radius: 13px; padding: 2px 12px; font-weight: bold; font-size: 11px;"
                )

        avg_spd = telemetry.get("avg_speed_kmh", 0.0)
        is_cal = telemetry.get("is_speed_calibrated", False)
        prefix = "" if is_cal else "~"
        self.lbl_counts["AvgSpeed"].setText(f"{prefix}{avg_spd:.1f} km/h")
        self.lbl_counts["InROI"].setText(f"{in_roi}/{thresh}")

    def keyPressEvent(self, event: QKeyEvent) -> None:
        key_text = event.text().lower()
        if key_text in self.config_mgr.configs:
            self.switch_camera(key_text)
        elif key_text == "q":
            self.close()
        else:
            super().keyPressEvent(event)

    def _open_settings_dialog(self) -> None:
        dlg = SettingsDialog(self.ai_settings, self)
        if dlg.exec() == QDialog.DialogCode.Accepted and dlg.saved_settings is not None:
            self.ai_settings = dlg.saved_settings
            if hasattr(self, "voice_worker"):
                self.voice_worker.update_settings(self.ai_settings)
            self._apply_ui_language()
            v_lang = "EN" if self.ai_settings.voice_language == "en" else "VI"
            if str(self.ai_settings.ui_language).lower() == "en":
                self.status_banner.setText(
                    f"⚙️ Settings saved: UI=EN | Voice={v_lang} | Speed={self.ai_settings.speech_rate:.2f}x"
                )
            else:
                self.status_banner.setText(
                    f"⚙️ Đã lưu cài đặt: Giao diện=VI | Giọng đọc={v_lang} | Tốc độ={self.ai_settings.speech_rate:.2f}x"
                )

    def _apply_ui_language(self) -> None:
        is_en = str(getattr(self.ai_settings, "ui_language", "vi")).lower() == "en"
        rate_tag = f"{float(getattr(self.ai_settings, 'speech_rate', 1.0)):.2f}x"
        self.setWindowTitle(
            "Smart Urban Traffic Monitoring & Reliable ANPR (DACN2)"
            if is_en
            else "Hệ Thống Giám Sát Giao Thông Đô Thị Thông Minh - AI Core & Honest ANPR (DACN2)"
        )
        self.title_lbl.setText(
            "🚦 SMART TRAFFIC MONITORING & ENFORCEMENT"
            if is_en
            else "🚦 HỆ THỐNG GIÁM SÁT GIAO THÔNG & PHẠT NGUỘI"
        )
        self.btn_add_cam.setText("➕ Add Cam" if is_en else "➕ Thêm Cam Mới")
        self.btn_del_cam.setText("🗑️ Delete Cam" if is_en else "🗑️ Xóa Cam")
        self.btn_settings.setText("⚙️ Settings" if is_en else "⚙️ Cài đặt")
        self.btn_reset_state.setText("🔁 Reset Tracker" if is_en else "🔁 Reset Bộ Đếm")
        self.btn_pause.setText(
            ("▶ Resume" if self.is_paused else "⏸ Pause")
            if is_en
            else ("▶ Tiếp tục" if self.is_paused else "⏸ Tạm dừng")
        )
        self.btn_voice_ai.setChecked(self.ai_settings.voice_enabled)
        if is_en:
            self.btn_voice_ai.setText(
                f"🔊 Voice AI ({rate_tag}): ON" if self.ai_settings.voice_enabled else "🔇 Voice AI: OFF"
            )
        else:
            self.btn_voice_ai.setText(
                f"🔊 Đọc lỗi ({rate_tag}): BẬT" if self.ai_settings.voice_enabled else "🔇 Đọc lỗi: TẮT"
            )

        self.btn_draw_line.setText("✏️ Draw Line" if is_en else "✏️ Vẽ Vạch Đếm")
        self.btn_draw_roi.setText("⬠ Draw ROI" if is_en else "⬠ Vẽ Vùng ROI")
        self.btn_draw_divider.setText("🛣️ Draw Divider" if is_en else "🛣️ Vẽ Phân Làn")
        self.btn_auto_lane.setText("🪄 Auto Lane" if is_en else "🪄 Tự Định Làn & Chiều")
        self.btn_reset_cfg.setText("🔄 Default Cam" if is_en else "🔄 Mặc định Cam")

        self.lbl_telemetry_title.setText(
            "📊 LIVE TRAFFIC TELEMETRY & STATUS"
            if is_en
            else "📊 THỐNG KÊ LƯU LƯỢNG & TRẠNG THÁI"
        )
        card_map = {
            "Car": ("🚗 Car", "🚗 Ô tô (Car)"),
            "Motorbike": ("🛵 Motorbike", "🛵 Xe máy (Motor)"),
            "Bus": ("🚌 Bus", "🚌 Xe buýt (Bus)"),
            "Truck": ("🚛 Truck", "🚛 Xe tải (Truck)"),
            "AvgSpeed": ("⚡ Avg Speed", "⚡ Tốc độ TB"),
            "InROI": ("📍 Vehicles in ROI", "📍 Xe trong ROI"),
        }
        for k, (en_t, vi_t) in card_map.items():
            if k in self.lbl_card_titles:
                self.lbl_card_titles[k].setText(en_t if is_en else vi_t)

        self.lbl_rules_header.setText(
            "⚙️ TRAFFIC RULES, SPEED CALIBRATION & THRESHOLDS"
            if is_en
            else "⚙️ CẤU HÌNH LUẬT, HIỆU CHUẨN TỐC ĐỘ && NGƯỠNG XÁC NHẬN"
        )
        self.lbl_speed_limit_txt.setText("Speed limit (km/h):" if is_en else "Tốc độ tối đa (km/h):")
        self.lbl_cong_txt.setText("Jam threshold (ROI):" if is_en else "Ngưỡng kẹt xe (ROI):")
        self.lbl_dir_txt.setText("Road direction:" if is_en else "Chiều làn đường:")
        self.chk_calibrated.setText("Homography calibrated (m)" if is_en else "Đã hiệu chuẩn Homography (m)")
        if hasattr(self, "auto_box"):
            self.auto_box.setTitle("🛡️ AI CAMERA AUTO-ENFORCEMENT" if is_en else "🛡️ GIÁM SÁT TỰ ĐỘNG BẰNG AI (CAMERA AUTO-ENFORCEMENT)")
        if hasattr(self, "lbl_auto_signs_info"):
            self.lbl_auto_signs_info.setText(
                "• 🚸 <b>No-left-turn signs (P.123a, P.103c, P.137):</b> Auto-enforced when sign is detected.<br>"
                "• 🚛 <b>No-truck sign (P.106a):</b> Auto-detects trucks entering restricted roads.<br>"
                "• 🚫 <b>No-parking signs (P.130, P.131a):</b> Auto-detects stationary vehicles in no-parking zones.<br>"
                "• ⚡ <b>Speed limit sign (P.127):</b> Auto-syncs speed limit when detected.<br>"
                "• 🔄 <b>Wrong-way / Lane violation:</b> Auto-enforced based on configured road direction."
                if is_en else
                "• 🚸 <b>Biển cấm rẽ (P.123a, P.103c, P.137):</b> Tự động bật bắt lỗi khi phát hiện biển.<br>"
                "• 🚛 <b>Biển cấm xe tải (P.106a):</b> Tự động phát hiện xe tải đi vào tuyến cấm.<br>"
                "• 🚫 <b>Biển cấm dừng/đỗ (P.130, P.131a):</b> Tự động phát hiện xe dừng đỗ trái phép.<br>"
                "• ⚡ <b>Biển giới hạn tốc độ (P.127):</b> Tự động đồng bộ ngưỡng phạt theo biển thực tế.<br>"
                "• 🔄 <b>Đi ngược chiều / Lấn làn:</b> Tự động giám sát theo chiều làn đường đã cấu hình."
            )

        self.edit_search.setPlaceholderText(
            "🔍 Search plate, vehicle type, violation..."
            if is_en
            else "🔍 Tìm biển số, loại xe, lỗi vi phạm..."
        )
        self.table_violations.setHorizontalHeaderLabels(
            ["Time", "Cam", "Vehicle", "Plate", "Conf", "Speed", "Status / Violation"]
            if is_en
            else ["Giờ", "Cam", "Xe", "Biển số", "Conf", "Tốc độ", "Xác minh / Lỗi"]
        )
        self.btn_view_evidence.setText("🔍 Review Evidence" if is_en else "🔍 Duyệt / Bằng chứng")
        self.btn_speak_selected.setText("🔊 Read Alert (AI)" if is_en else "🔊 Đọc lỗi (AI)")
        self.btn_export_pdf.setText("📄 Fine PDF" if is_en else "📄 Giấy Phạt PDF")
        self.btn_export_csv.setText("📥 CSV" if is_en else "📥 CSV")
        self.btn_vehicle_registry.setText("🚗 Owners" if is_en else "🚗 Chủ xe")
        if hasattr(self, "right_tabs"):
            self.right_tabs.setTabText(0, "🚨 Violations && ANPR" if is_en else "🚨 Vi phạm && Duyệt ANPR")
            self.right_tabs.setTabText(1, "⚙️ Rules && Calibration" if is_en else "⚙️ Luật && Hiệu chuẩn")
        if hasattr(self, "lbl_rule_hint"):
            self.lbl_rule_hint.setText(
                "💡 Tips:\n"
                "• Changes are automatically saved per selected Camera.\n"
                "• Use 'Draw Line', 'Draw ROI', 'Draw Divider' below the video to adjust zones visually."
                if is_en
                else "💡 Mẹo vận hành:\n"
                "• Các thay đổi thông số được lưu tự động cho riêng Camera đang chọn.\n"
                "• Dùng các nút 'Vẽ Vạch Đếm', 'Vẽ Vùng ROI', 'Vẽ Phân Làn' bên dưới khung hình để chỉnh nhanh bằng chuột."
            )

    def _toggle_voice_ai(self, checked: bool) -> None:
        is_en = str(getattr(self.ai_settings, "ui_language", "vi")).lower() == "en"
        rate_tag = f"{float(getattr(self.ai_settings, 'speech_rate', 1.0)):.2f}x"
        if is_en:
            self.btn_voice_ai.setText(f"🔊 Voice AI ({rate_tag}): ON" if checked else "🔇 Voice AI: OFF")
        else:
            self.btn_voice_ai.setText(f"🔊 Đọc lỗi ({rate_tag}): BẬT" if checked else "🔇 Đọc lỗi: TẮT")
        if hasattr(self, "voice_worker"):
            self.voice_worker.set_enabled(checked)
        self.status_banner.setText(
            "🔊 Đã bật đọc cảnh báo lỗi bằng AI Google Studio."
            if checked
            else "🔇 Đã tắt tự động đọc lỗi AI (vẫn có thể bấm 'Đọc lỗi (AI)')."
        )

    def _speak_selected_violation(self) -> None:
        row = self.table_violations.currentRow()
        rec = self._violations_by_row.get(row)
        if rec is None and self._violations_by_row:
            rec = self._violations_by_row.get(0)
        if rec is None:
            QMessageBox.information(
                self, "Thông báo", "Chưa có sự kiện vi phạm nào để đọc."
            )
            return
        if rec.camera_id != f"CAM {self.current_cam_key}":
            self.status_banner.setText(f"Hãy chuyển sang {rec.camera_id} để nghe hồ sơ này.")
            return
        if hasattr(self, "voice_worker"):
            self.status_banner.setText("⏳ AI Google Studio đang tạo câu đọc lỗi...")
            self.voice_worker.enqueue(rec, force=True)

    def _on_voice_narration_ready(self, sentence: str, source: str, cancelled) -> None:
        if cancelled.is_set():
            return
        tag = "AI Gemini" if source == "gemini" else "Offline"
        self.status_banner.setText(f"🔊 [{tag}] {sentence}")

    def closeEvent(self, event) -> None:
        self.playback.timer.stop()
        if self.worker.isRunning():
            event.ignore()
            if not getattr(self, "_closing", False):
                self._closing = True
                self.setEnabled(False)
                self.status_banner.setText("Đang hoàn tất xử lý và lưu bằng chứng…")
                self.worker.finished.connect(self.close)
                self.worker.stop_worker(wait=False)
            return
        if hasattr(self, "voice_worker"):
            self.voice_worker.stop()
        super().closeEvent(event)
