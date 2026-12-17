import os
import shutil
from typing import Optional

import cv2
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
)

from core.config_manager import CameraConfig
from core.logger import get_app_logger
from core.stream_reader import is_live_stream, parse_video_source
from ui.options import DIRECTION_MODE_ITEMS

logger = get_app_logger("MainWindow")


class AddCameraDialog(QDialog):
    """
    Dialog to register a new video source as a permanent Camera channel (e.g., CAM 5, CAM 6...)
    just like the built-in CAM 1..4 channels, with live thumbnail preview and optional copy to videos/.
    """

    def __init__(self, next_cam_key: str, parent=None):
        super().__init__(parent)
        self.next_cam_key = next_cam_key
        self.selected_video_path: str = ""
        self.created_config: Optional[CameraConfig] = None

        self.setWindowTitle(f"➕ Thêm Kênh Camera Mới (CAM {next_cam_key})")
        self.resize(620, 520)
        self.setStyleSheet(
            """
            QDialog, QWidget { background-color: #161b22; color: #e6edf3; font-family: 'Segoe UI'; font-size: 12px; }
            QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {
                background-color: #0d1117; border: 1px solid #30363d; border-radius: 4px; padding: 5px; color: #e6edf3;
            }
            QPushButton {
                background-color: #21262d; border: 1px solid #30363d; border-radius: 6px; padding: 7px 14px; color: #e6edf3; font-weight: bold;
            }
            QPushButton:hover { background-color: #30363d; border-color: #58a6ff; }
            """
        )

        layout = QVBoxLayout(self)

        # 1. Video File / Live RTSP Source Picker & Preview
        file_group = QGroupBox(f"📹 1. CHỌN FILE VIDEO HOẶC LUỒNG RTSP / WEBCAM CHO CAM {next_cam_key}")
        fg_layout = QVBoxLayout(file_group)

        pick_row = QHBoxLayout()
        self.edit_file_path = QLineEdit()
        self.edit_file_path.setPlaceholderText("Nhập URL RTSP (rtsp://...) / ID Webcam (0) hoặc chọn file video (.mp4)...")
        pick_row.addWidget(self.edit_file_path, stretch=1)

        btn_browse = QPushButton("📂 Chọn File...")
        btn_browse.setStyleSheet("background-color: #1f6feb; color: white;")
        btn_browse.clicked.connect(self._browse_video)
        pick_row.addWidget(btn_browse)

        btn_test_stream = QPushButton("🔗 Thử Kết Nối")
        btn_test_stream.clicked.connect(self._preview_entered_source)
        pick_row.addWidget(btn_test_stream)
        fg_layout.addLayout(pick_row)

        self.lbl_preview = QLabel("Khung xem trước video sẽ hiển thị tại đây sau khi chọn file")
        self.lbl_preview.setFixedHeight(190)
        self.lbl_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_preview.setStyleSheet(
            "background-color: #0d1117; border: 1px dashed #30363d; border-radius: 6px; color: #8b949e;"
        )
        fg_layout.addWidget(self.lbl_preview)

        self.chk_copy_to_videos = QCheckBox("Sao chép file video vào thư mục 'videos/' của dự án để lưu trữ cố định")
        self.chk_copy_to_videos.setChecked(True)
        fg_layout.addWidget(self.chk_copy_to_videos)

        layout.addWidget(file_group)

        # 2. Camera Info & Initial Rules
        cfg_group = QGroupBox("⚙️ 2. THÔNG TIN & CẤU HÌNH BAN ĐẦU CỦA CAMERA")
        grid = QGridLayout(cfg_group)

        grid.addWidget(QLabel("Tên hiển thị Camera:"), 0, 0)
        self.edit_cam_name = QLineEdit(f"CAM {next_cam_key}: Kênh Giám Sát Mới")
        grid.addWidget(self.edit_cam_name, 0, 1, 1, 3)

        grid.addWidget(QLabel("Tốc độ tối đa (km/h):"), 1, 0)
        self.spin_speed = QDoubleSpinBox()
        self.spin_speed.setRange(20.0, 160.0)
        self.spin_speed.setValue(60.0)
        self.spin_speed.setSingleStep(5.0)
        grid.addWidget(self.spin_speed, 1, 1)

        grid.addWidget(QLabel("Ngưỡng báo kẹt xe (ROI):"), 1, 2)
        self.spin_cong = QSpinBox()
        self.spin_cong.setRange(3, 50)
        self.spin_cong.setValue(9)
        grid.addWidget(self.spin_cong, 1, 3)

        grid.addWidget(QLabel("Chiều làn đường:"), 2, 0)
        self.combo_dir = QComboBox()
        for label_txt, mode_val in DIRECTION_MODE_ITEMS:
            self.combo_dir.addItem(label_txt, mode_val)
        grid.addWidget(self.combo_dir, 2, 1, 1, 3)

        info_lbl = QLabel("💡 <i>Các quy tắc biển cấm (rẽ trái, cấm tải, cấm dừng đỗ) sẽ do AI tự động nhận diện từ video.</i>")
        info_lbl.setStyleSheet("color: #8b949e; font-size: 11px;")
        grid.addWidget(info_lbl, 3, 0, 1, 4)

        layout.addWidget(cfg_group)

        # 3. Dialog Action Buttons
        btn_row = QHBoxLayout()
        btn_row.addStretch()

        btn_cancel = QPushButton("Hủy")
        btn_cancel.clicked.connect(self.reject)
        btn_row.addWidget(btn_cancel)

        btn_confirm = QPushButton(f"✅ Thêm vào Hệ Thống (CAM {next_cam_key})")
        btn_confirm.setStyleSheet("background-color: #238636; border-color: #2ea043; color: white;")
        btn_confirm.clicked.connect(self._confirm_add_camera)
        btn_row.addWidget(btn_confirm)

        layout.addLayout(btn_row)

    def _browse_video(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Chọn file Video cho Camera mới",
            "",
            "Video Files (*.mp4 *.avi *.mkv *.mov)",
        )
        if not file_path:
            return
        self.edit_file_path.setText(file_path)
        self._load_source_preview(file_path)

    def _preview_entered_source(self) -> None:
        source_txt = self.edit_file_path.text().strip()
        if not source_txt:
            QMessageBox.warning(self, "Thiếu nguồn", "Hãy nhập URL RTSP / ID Webcam hoặc chọn file video trước.")
            return
        self._load_source_preview(source_txt)

    def _load_source_preview(self, source_txt: str) -> None:
        live = is_live_stream(source_txt)
        cap = cv2.VideoCapture(parse_video_source(source_txt))
        ret, frame = cap.read()
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()

        if not ret or frame is None:
            QMessageBox.warning(
                self, "Lỗi đọc Video / Stream", f"Không thể đọc khung hình từ nguồn:\n{source_txt}"
            )
            return

        self.selected_video_path = source_txt
        if live:
            self.chk_copy_to_videos.setChecked(False)
            self.chk_copy_to_videos.setEnabled(False)
            self.edit_cam_name.setText(f"CAM {self.next_cam_key}: IP Camera Live")
            badge_name = "LIVE STREAM"
        else:
            self.chk_copy_to_videos.setEnabled(True)
            base_stem = os.path.splitext(os.path.basename(source_txt))[0]
            self.edit_cam_name.setText(f"CAM {self.next_cam_key}: {base_stem}")
            badge_name = os.path.basename(source_txt)

        # Show preview thumbnail with resolution & FPS badge
        preview = cv2.resize(frame, (480, 270))
        cv2.rectangle(preview, (0, 0), (480, 28), (20, 22, 30), -1)
        cv2.putText(
            preview,
            f"Preview: {badge_name} ({w}x{h} @ {fps:.0f} FPS)",
            (10, 19),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )
        rgb = cv2.cvtColor(preview, cv2.COLOR_BGR2RGB)
        qimg = QImage(rgb.data, 480, 270, 3 * 480, QImage.Format.Format_RGB888)
        self.lbl_preview.setPixmap(
            QPixmap.fromImage(qimg).scaled(
                self.lbl_preview.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )

    def _confirm_add_camera(self) -> None:
        source_txt = self.edit_file_path.text().strip() or self.selected_video_path
        live = is_live_stream(source_txt)
        if not source_txt or (not live and not os.path.exists(source_txt)):
            QMessageBox.warning(
                self,
                "Thiếu thông tin",
                "Vui lòng chọn file video tồn tại hoặc nhập URL RTSP/HTTP/Webcam hợp lệ trước khi thêm Camera!",
            )
            return

        cam_name = self.edit_cam_name.text().strip() or f"CAM {self.next_cam_key}: Custom"
        target_video_path = source_txt

        if not live and self.chk_copy_to_videos.isChecked():
            os.makedirs("videos", exist_ok=True)
            ext = os.path.splitext(source_txt)[1].lower() or ".mp4"
            safe_stem = "".join(
                c if c.isalnum() or c in ("_", "-") else "_"
                for c in os.path.splitext(os.path.basename(source_txt))[0]
            )[:24]
            dest_rel = f"videos/cam{self.next_cam_key}_{safe_stem}{ext}"
            try:
                if os.path.abspath(source_txt) != os.path.abspath(dest_rel):
                    shutil.copy2(source_txt, dest_rel)
                target_video_path = dest_rel
            except Exception as e:
                logger.warning(f"Không thể copy file vào videos/, dùng đường dẫn gốc: {e}")

        self.created_config = CameraConfig(
            cam_key=self.next_cam_key,
            name=cam_name,
            video_path=target_video_path,
            direction_mode=str(self.combo_dir.currentData()),
            speed_limit_kmh=float(self.spin_speed.value()),
            congestion_threshold=int(self.spin_cong.value()),
            is_speed_calibrated=False,
            enable_no_truck_rule=True,
            enable_speed_rule=True,
            enable_wrong_way_rule=True,
            enable_illegal_parking_rule=False,
            enable_no_left_turn_rule=True,
        )
        self.accept()
