import os

from PyQt6.QtWidgets import (
    QApplication,
    QDialog,
    QMessageBox,
    QPushButton,
)

from core.config_manager import CameraConfig
from core.renderer import render_annotated_canvas
from ui.dialogs.camera import AddCameraDialog
from ui.options import DIRECTION_MODE_ITEMS


class CameraControlsMixin:
    """Handle camera selection, calibration and drawing on the monitoring canvas."""

    def _rebuild_camera_buttons(self) -> None:
        """Dynamically builds top-bar Camera buttons and updates the Camera Filter dropdown."""
        while self.cam_buttons_layout.count():
            item = self.cam_buttons_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        self.cam_buttons.clear()

        short_Builtin = {
            "1": "📹 CAM 1",
            "2": "📹 CAM 2",
            "3": "📹 CAM 3",
            "4": "📹 CAM 4",
            "5": "📹 CAM 5",
        }
        sorted_keys = sorted(
            self.config_mgr.configs.keys(),
            key=lambda k: (0, int(k)) if k.isdigit() else (1, k),
        )
        for key in sorted_keys:
            cfg = self.config_mgr.configs[key]
            btn_label = short_Builtin.get(key, f"📹 CAM {key}")
            btn = QPushButton(btn_label)
            btn.setCheckable(True)
            btn.setChecked(key == self.current_cam_key)
            btn.setToolTip(f"{cfg.name}\nNguồn: {cfg.video_path}\nPhím tắt: [{key}]")
            btn.clicked.connect(lambda checked, k=key: self.switch_camera(k))
            self.cam_buttons[key] = btn
            self.cam_buttons_layout.addWidget(btn)

        # Update camera filter dropdown
        if hasattr(self, "combo_filter_cam"):
            prev_filter = self.combo_filter_cam.currentText()
            self.combo_filter_cam.blockSignals(True)
            self.combo_filter_cam.clear()
            self.combo_filter_cam.addItem("ALL")
            for key in sorted_keys:
                self.combo_filter_cam.addItem(f"CAM {key}")
            if prev_filter in [self.combo_filter_cam.itemText(i) for i in range(self.combo_filter_cam.count())]:
                self.combo_filter_cam.setCurrentText(prev_filter)
            self.combo_filter_cam.blockSignals(False)

        if hasattr(self, "btn_del_cam"):
            self.btn_del_cam.setEnabled(self.current_cam_key not in ("1", "2", "3", "4"))

    def switch_camera(self, cam_key: str) -> None:
        self.voice_worker.select_camera(cam_key)
        self._live_alerts.clear()
        self.live_banner.hide()
        self.current_cam_key = cam_key
        for k, btn in self.cam_buttons.items():
            btn.setChecked(k == cam_key)
        if hasattr(self, "btn_del_cam"):
            self.btn_del_cam.setEnabled(cam_key not in ("1", "2", "3", "4"))

        cfg = self.config_mgr.get_config(cam_key)
        self._sync_ui_controls_from_config(cfg)
        if hasattr(self, "worker"):
            self.worker.request_camera_switch(cfg)

    def _open_add_camera_dialog(self) -> None:
        next_key = self.config_mgr.get_next_cam_key()
        dlg = AddCameraDialog(next_key, self)
        if dlg.exec() == QDialog.DialogCode.Accepted and dlg.created_config is not None:
            new_cfg = self.config_mgr.add_camera(dlg.created_config)
            self._rebuild_camera_buttons()
            self.switch_camera(new_cfg.cam_key)
            self.status_banner.setText(
                f"✅ Đã thêm thành công [{new_cfg.name}] (Phím tắt [{new_cfg.cam_key}]) từ file: {new_cfg.video_path}"
            )

    def _delete_current_camera(self) -> None:
        if self.current_cam_key in ("1", "2", "3", "4"):
            QMessageBox.information(
                self, "Không thể xóa", "CAM 1..4 là 4 kênh tiêu chuẩn của hệ thống. Chỉ có thể xóa các Camera thêm mới (CAM 5+)."
            )
            return

        cfg = self.config_mgr.get_config(self.current_cam_key)
        ans = QMessageBox.question(
            self,
            "Xác nhận xóa Camera",
            f"Bạn có chắc chắn muốn xóa '{cfg.name}' khỏi danh sách kênh Camera?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if ans == QMessageBox.StandardButton.Yes:
            removed_name = cfg.name
            self.config_mgr.remove_camera(self.current_cam_key)
            self.current_cam_key = "1"
            self._rebuild_camera_buttons()
            self.switch_camera("1")
            self.status_banner.setText(f"🗑️ Đã xóa kênh '{removed_name}' và chuyển về CAM 1.")

    def _reset_tracking_state(self) -> None:
        if hasattr(self, "worker"):
            self.worker.request_state_reset()
            self.status_banner.setText("🔁 Đã yêu cầu reset bộ đếm và trạng thái ByteTrack cho Camera hiện tại.")

    def _sync_ui_controls_from_config(self, cfg: CameraConfig) -> None:
        self._updating_ui = True
        if hasattr(self, "lbl_active_cam_name"):
            self.lbl_active_cam_name.setText(f"• {cfg.name}")
            self.lbl_active_cam_name.setToolTip(f"{cfg.name}\n{cfg.video_path}")
        self.spin_speed_limit.setValue(cfg.speed_limit_kmh)
        self.spin_congestion.setValue(cfg.congestion_threshold)

        idx = 0
        for i, (_, mode_val) in enumerate(DIRECTION_MODE_ITEMS):
            if mode_val == cfg.direction_mode:
                idx = i
                break
        self.combo_direction.setCurrentIndex(idx)
        self.chk_calibrated.setChecked(cfg.is_speed_calibrated)
        self._updating_ui = False

    def _on_rule_param_changed(self) -> None:
        if getattr(self, "_updating_ui", False):
            return
        cfg = self.config_mgr.get_config(self.current_cam_key)
        cfg.speed_limit_kmh = float(self.spin_speed_limit.value())
        cfg.congestion_threshold = int(self.spin_congestion.value())
        cfg.direction_mode = str(self.combo_direction.currentData())
        cfg.is_speed_calibrated = self.chk_calibrated.isChecked()
        ok, msg = cfg.validate()
        if not ok:
            QMessageBox.warning(self, "Cấu hình không hợp lệ", msg)
            return
        self.config_mgr.save()

    def _toggle_pause(self, checked: bool) -> None:
        self.is_paused = checked
        is_en = str(getattr(self.ai_settings, "ui_language", "vi")).lower() == "en"
        self.btn_pause.setText(("▶ Resume" if checked else "⏸ Pause") if is_en else ("▶ Tiếp tục" if checked else "⏸ Tạm dừng"))
        if checked and hasattr(self, "lbl_stream_badge"):
            self.lbl_stream_badge.setText("⏸ PAUSED")
            self.lbl_stream_badge.setStyleSheet(
                "background-color: #3d2e12; color: #d29922; border: 1px solid #d29922; "
                "border-radius: 13px; padding: 2px 12px; font-weight: bold; font-size: 11px;"
            )
        if hasattr(self, "worker"):
            self.worker.set_paused(checked)
            self.playback.set_paused(checked)
            self._next_telemetry = 0.0

    def _activate_draw_mode(self, mode: str) -> None:
        self.btn_draw_line.setChecked(mode == "DRAW_LINE")
        self.btn_draw_roi.setChecked(mode == "DRAW_ROI")
        self.btn_draw_divider.setChecked(mode == "DRAW_DIVIDER")
        self.video_canvas.set_draw_mode(mode)
        if mode == "DRAW_LINE":
            self.status_banner.setText("✏️ Kéo thả chuột trái trên video để vẽ Vạch đếm mới (Chuột phải để hủy).")
        elif mode == "DRAW_ROI":
            self.status_banner.setText("⬠ Click chuột trái chọn các đỉnh đa giác ROI, sau đó click CHUỘT PHẢI để chốt.")
        elif mode == "DRAW_DIVIDER":
            self.status_banner.setText("🛣️ Kéo thả chuột trái dọc theo vạch phân làn giữa 2 chiều đường.")

    def _on_mouse_line_updated(self, points: list) -> None:
        cfg = self.config_mgr.get_config(self.current_cam_key)
        old_line = list(cfg.counting_line)
        cfg.counting_line = points
        ok, msg = cfg.validate()
        if not ok:
            cfg.counting_line = old_line
            QMessageBox.warning(self, "Vạch đếm không hợp lệ", msg)
            return
        self.config_mgr.save()
        self._rerender_paused_canvas()

    def _on_mouse_roi_updated(self, points: list) -> None:
        cfg = self.config_mgr.get_config(self.current_cam_key)
        old_roi = list(cfg.roi_polygon)
        cfg.roi_polygon = points
        ok, msg = cfg.validate()
        if not ok:
            cfg.roi_polygon = old_roi
            QMessageBox.warning(self, "Vùng ROI không hợp lệ", msg)
            return
        self.config_mgr.save()
        self._rerender_paused_canvas()

    def _on_mouse_divider_updated(self, points: list) -> None:
        cfg = self.config_mgr.get_config(self.current_cam_key)
        cfg.divider_line = points
        self.config_mgr.save()
        self._rerender_paused_canvas()

    def _on_draw_mode_finished(self, msg: str) -> None:
        self.btn_draw_line.setChecked(False)
        self.btn_draw_roi.setChecked(False)
        self.btn_draw_divider.setChecked(False)
        self.status_banner.setText(f"✅ {msg} (Đã kiểm tra hợp lệ & lưu vào configs/camera_configs.json)")

    def _auto_detect_lane_and_direction(self) -> None:
        cfg = self.config_mgr.get_config(self.current_cam_key)
        video_src = cfg.video_path
        if not video_src or not os.path.exists(video_src):
            QMessageBox.warning(self, "Không tìm thấy video", f"Không tìm thấy file video của Camera {self.current_cam_key}: {video_src}")
            return

        self.status_banner.setText("⏳ Đang phân tích luồng di chuyển và vạch phân làn từ video...")
        QApplication.processEvents()

        from core.road_profile import auto_detect_road_profile
        try:
            profile = auto_detect_road_profile(video_src, max_frames=45)
            mode = profile.get("direction_mode", "ANY")
            div_line = profile.get("divider_line", [[427, 150], [427, 470]])
            reason = profile.get("reason", "")

            cfg.direction_mode = mode
            cfg.divider_line = div_line
            if hasattr(self, "worker") and self.worker.engine is not None:
                self.worker.engine.config = cfg
            self.config_mgr.save()

            self._sync_ui_controls_from_config(cfg)
            self._rerender_paused_canvas()

            self.status_banner.setText(f"✅ Tự động định làn thành công: [{mode}] — {reason}")
            QMessageBox.information(
                self,
                "Tự Động Định Làn & Chiều Đường",
                f"Đã phân tích xong luồng giao thông cho CAM {self.current_cam_key}:\n\n"
                f"• Chiều đường đề xuất: {mode}\n"
                f"• Vạch phân làn đề xuất: {div_line}\n"
                f"• Căn cứ phân tích: {reason}\n\n"
                f"Cấu hình đã được lưu và áp dụng tự động!"
            )
        except Exception as e:
            QMessageBox.warning(self, "Lỗi phân tích", f"Không thể tự động phân tích luồng đường: {e}")

    def _reset_current_cam_config(self) -> None:
        cfg = self.config_mgr.reset_camera_to_default(self.current_cam_key)
        if hasattr(self, "worker") and self.worker.engine is not None:
            self.worker.engine.config = cfg
        self._sync_ui_controls_from_config(cfg)
        self._rerender_paused_canvas()
        self.status_banner.setText("🔄 Đã khôi phục cấu hình Vạch đếm & ROI mặc định cho Camera này.")

    def _rerender_paused_canvas(self) -> None:
        if self._last_canvas_frame is not None and hasattr(self, "worker") and self.worker.engine is not None:
            annotated = render_annotated_canvas(
                self._last_canvas_frame, self.worker.engine, self.worker.engine.config
            )
            self.video_canvas.update_frame(annotated)
