import os
from typing import Optional

from PyQt6.QtCore import Qt, QUrl
from PyQt6.QtGui import QDesktopServices, QPixmap
from PyQt6.QtWidgets import (
    QComboBox,
    QDialog,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QTabWidget,
    QVBoxLayout,
)

from core.database import ViolationDatabase, ViolationRecord
from core.ticket_pdf import generate_violation_ticket_pdf
from ui.dialogs.registry import VehicleRegistryDialog
from ui.options import VERIFICATION_STATUSES


class EvidenceAndReviewDialog(QDialog):
    """
    Modal dialog to inspect:
    1. Full composite violation report image
    2. 3-frame Before / During / After timeline progression strip
    3. Full audit metadata + relational Owner & Fine Tariff lookup
    4. Manual verification & editing of license plate, violation type, confirmation status, and PDF ticket export
    """

    def __init__(self, record: ViolationRecord, db: ViolationDatabase, parent=None):
        super().__init__(parent)
        self.record = record
        self.db = db
        self.updated_record: Optional[ViolationRecord] = None

        self.setWindowTitle(
            f"Hồ Sơ Bằng Chứng & Xác Minh Vi Phạm #{record.id} - {record.camera_id} (Track #{record.track_id})"
        )
        self.resize(1180, 760)
        self.setStyleSheet(
            """
            QDialog, QWidget { background-color: #161b22; color: #e6edf3; font-family: 'Segoe UI'; }
            QLineEdit, QComboBox { background-color: #0d1117; border: 1px solid #30363d; border-radius: 4px; padding: 5px; color: #e6edf3; }
            QPushButton { background-color: #238636; border: 1px solid #2ea043; border-radius: 6px; padding: 7px 12px; color: white; font-weight: bold; }
            QPushButton:hover { background-color: #2ea043; }
            """
        )

        layout = QVBoxLayout(self)

        # Tabs for Composite Report vs Before-During-After Timeline
        tabs = QTabWidget()
        tabs.setStyleSheet(
            "QTabBar::tab { background: #21262d; padding: 8px 16px; border-radius: 4px; margin-right: 4px; } "
            "QTabBar::tab:selected { background: #1f6feb; color: white; font-weight: bold; }"
        )

        lbl_composite = QLabel()
        lbl_composite.setAlignment(Qt.AlignmentFlag.AlignCenter)
        if os.path.exists(record.image_path):
            pix = QPixmap(record.image_path)
            lbl_composite.setPixmap(
                pix.scaled(1100, 390, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
            )
        else:
            lbl_composite.setText(f"Không tìm thấy ảnh biên bản: {record.image_path}")
        tabs.addTab(lbl_composite, "📸 1. Ảnh Biên Bản Tổng Hợp (Full HD Crop + ANPR)")

        lbl_timeline = QLabel()
        lbl_timeline.setAlignment(Qt.AlignmentFlag.AlignCenter)
        if record.timeline_path and os.path.exists(record.timeline_path):
            pix_tl = QPixmap(record.timeline_path)
            lbl_timeline.setPixmap(
                pix_tl.scaled(1100, 390, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
            )
        else:
            lbl_timeline.setText("Không có ảnh chuỗi Trước - Trong - Sau sự kiện cho bản ghi cũ này.")
        tabs.addTab(lbl_timeline, "🎞️ 2. Chuỗi Khung Hình Trước - Trong - Sau Sự Kiện (Before / During / After)")

        layout.addWidget(tabs, stretch=1)

        # Audit Metadata Box
        speed_cal_str = "Đã hiệu chuẩn (Homography BEV)" if record.is_speed_calibrated else "Ước tính (~Chưa hiệu chuẩn)"
        hash_short = record.evidence_hash[:16] + "..." if record.evidence_hash else "Chưa tạo (bản ghi cũ)"
        clip_label = os.path.basename(record.clip_path) if record.clip_path else "Không có"
        audit_box = QLabel(
            f"<b>🔍 Truy vết hệ thống (Audit Trail & Pháp lý):</b><br>"
            f"• <b>Thời điểm:</b> {record.timestamp} | <b>Camera:</b> {record.camera_id} | <b>Model:</b> {record.model_version}<br>"
            f"• <b>Độ tin cậy AI:</b> Xe ({record.vehicle_type}): <b>{record.vehicle_conf*100:.1f}%</b> | "
            f"Biển báo: <b>{record.sign_conf*100:.1f}%</b> | "
            f"Biển số ANPR: <b>{record.plate_conf*100:.1f}%</b> (Trạng thái đọc: <b>{record.plate_status}</b>)<br>"
            f"• <b>Tốc độ ghi nhận:</b> {record.speed_kmh:.1f} km/h ({speed_cal_str}) | <b>Clip:</b> {clip_label} | <b>SHA-256:</b> <code>{hash_short}</code><br>"
            f"• <b>Lý do tạo cảnh báo:</b> <span style='color:#79c0ff;'>{record.trigger_reason}</span>"
        )
        audit_box.setWordWrap(True)
        audit_box.setStyleSheet(
            "background-color: #0d1117; border: 1px solid #30363d; border-radius: 6px; padding: 9px; font-size: 12px;"
        )
        layout.addWidget(audit_box)

        # Relational Owner + Fine Tariff Info Box
        self.owner_box = QLabel()
        self.owner_box.setWordWrap(True)
        self.owner_box.setStyleSheet(
            "background-color: #0d1522; border: 1px solid #1f6feb; border-radius: 6px; padding: 9px; font-size: 12px;"
        )
        layout.addWidget(self.owner_box)

        # Manual Review & Edit Form
        edit_group = QGroupBox("✏️ KIỂM TRA && XÁC NHẬN THỦ CÔNG (HUMAN-IN-THE-LOOP)")
        edit_vbox = QVBoxLayout(edit_group)
        edit_row1 = QHBoxLayout()

        edit_row1.addWidget(QLabel("Biển số xe:"))
        self.edit_plate = QLineEdit(record.plate_number)
        self.edit_plate.setMinimumWidth(140)
        self.edit_plate.textChanged.connect(self._refresh_relational_info)
        edit_row1.addWidget(self.edit_plate)

        btn_reg_owner = QPushButton("➕ Lưu Chủ xe")
        btn_reg_owner.setStyleSheet("background-color: #30363d; border-color: #484f58;")
        btn_reg_owner.setToolTip("Mở danh bạ để đăng ký/cập nhật chủ xe cho biển số này")
        btn_reg_owner.clicked.connect(self._open_registry_for_plate)
        edit_row1.addWidget(btn_reg_owner)

        edit_row1.addWidget(QLabel("Loại vi phạm:"))
        self.edit_violation = QLineEdit(record.violation_type)
        self.edit_violation.setMinimumWidth(180)
        self.edit_violation.textChanged.connect(self._refresh_relational_info)
        edit_row1.addWidget(self.edit_violation)

        edit_row1.addWidget(QLabel("Trạng thái:"))
        self.combo_status = QComboBox()
        for st in VERIFICATION_STATUSES:
            self.combo_status.addItem(st)
        if record.verification_status in VERIFICATION_STATUSES:
            self.combo_status.setCurrentText(record.verification_status)
        edit_row1.addWidget(self.combo_status)
        edit_vbox.addLayout(edit_row1)

        edit_row2 = QHBoxLayout()
        btn_clip = QPushButton("🎬 Mở Clip MP4")
        btn_clip.setStyleSheet("background-color: #1f6feb; border-color: #388bfd;")
        btn_clip.setEnabled(bool(record.clip_path and os.path.exists(record.clip_path)))
        btn_clip.clicked.connect(self._open_evidence_clip)
        edit_row2.addWidget(btn_clip)

        btn_pdf = QPushButton("📄 Xuất Giấy Phạt (PDF)")
        btn_pdf.setStyleSheet("background-color: #9e6a03; border-color: #d29922;")
        btn_pdf.clicked.connect(self._export_ticket_pdf)
        edit_row2.addWidget(btn_pdf)

        edit_row2.addStretch()

        btn_save = QPushButton("💾 Lưu Xác Nhận")
        btn_save.clicked.connect(self._save_manual_review)
        edit_row2.addWidget(btn_save)

        btn_reject = QPushButton("🚫 Đánh Dấu Báo Nhầm")
        btn_reject.setStyleSheet("background-color: #da3633; border-color: #f85149;")
        btn_reject.clicked.connect(self._mark_false_positive)
        edit_row2.addWidget(btn_reject)
        edit_vbox.addLayout(edit_row2)

        layout.addWidget(edit_group)
        self._refresh_relational_info()

    def _refresh_relational_info(self) -> None:
        plate_txt = self.edit_plate.text().strip()
        viol_txt = self.edit_violation.text().strip() or self.record.violation_type
        owner = self.db.lookup_vehicle_owner(plate_txt)
        tariff = self.db.lookup_fine_tariff(viol_txt, self.record.vehicle_type)

        if owner is not None:
            owner_html = (
                f"<b>👤 Chủ phương tiện (CSDL Đăng ký xe):</b> "
                f"<span style='color:#3fb950; font-weight:bold;'>{owner.owner_name}</span> | "
                f"<b>CCCD/MST:</b> {owner.cccd or '---'} | <b>SĐT:</b> {owner.phone or '---'}<br>"
                f"• <b>Xe:</b> {owner.vehicle_brand or '---'} ({owner.vehicle_color or '---'}) | "
                f"<b>Địa chỉ:</b> {owner.address or '---'}"
            )
        else:
            owner_html = (
                f"<b>👤 Chủ phương tiện (CSDL Đăng ký xe):</b> "
                f"<span style='color:#ffa657;'>Chưa có dữ liệu đăng ký cho biển số '{plate_txt}'.</span> "
                f"(Bấm <i>'➕ Lưu Chủ xe'</i> để thêm vào CSDL)"
            )

        if tariff is not None:
            tariff_html = (
                f"<br><b>⚖️ Mức phạt tham khảo:</b> <span style='color:#ffea00; font-weight:bold;'>{tariff.fine_display}</span> "
                f"<i>({tariff.legal_clause})</i>"
            )
        else:
            tariff_html = "<br><b>⚖️ Mức phạt tham khảo:</b> <i>Theo Nghị định 168/2024/NĐ-CP</i>"

        self.owner_box.setText(owner_html + tariff_html)

    def _open_registry_for_plate(self) -> None:
        dlg = VehicleRegistryDialog(self.db, prefill_plate=self.edit_plate.text().strip(), parent=self)
        dlg.exec()
        self._refresh_relational_info()

    def _export_ticket_pdf(self) -> None:
        plate_txt = self.edit_plate.text().strip() or self.record.plate_number
        viol_txt = self.edit_violation.text().strip() or self.record.violation_type
        status_txt = self.combo_status.currentText()
        if self.record.id is not None:
            self.updated_record = self.db.update_violation_manual(
                self.record.id, plate_txt, viol_txt, status_txt
            )
            if self.updated_record is not None:
                self.record = self.updated_record

        safe_plate = "".join(c if c.isalnum() else "_" for c in plate_txt)
        default_name = f"violations/giay_phat_{self.record.id or 0}_{safe_plate}.pdf"
        save_path, _ = QFileDialog.getSaveFileName(
            self,
            "Xuất Biên Bản Phạt Nguội (PDF)",
            default_name,
            "PDF Files (*.pdf)",
        )
        if not save_path:
            return
        owner = self.db.lookup_vehicle_owner(self.record.plate_number)
        tariff = self.db.lookup_fine_tariff(self.record.violation_type, self.record.vehicle_type)
        generate_violation_ticket_pdf(save_path, self.record, owner=owner, tariff=tariff)
        reply = QMessageBox.question(
            self,
            "Xuất Giấy Phạt Thành Công",
            f"Đã tạo Biên bản Phạt nguội PDF tại:\n{save_path}\n\nBạn có muốn mở file PDF ngay bây giờ không?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if reply == QMessageBox.StandardButton.Yes:
            QDesktopServices.openUrl(QUrl.fromLocalFile(os.path.abspath(save_path)))

    def _open_evidence_clip(self) -> None:
        if self.record.clip_path and os.path.exists(self.record.clip_path):
            QDesktopServices.openUrl(QUrl.fromLocalFile(os.path.abspath(self.record.clip_path)))
        else:
            QMessageBox.information(self, "Thông báo", "Không tìm thấy video clip bằng chứng cho bản ghi này.")

    def _save_manual_review(self) -> None:
        if self.record.id is None:
            return
        new_plate = self.edit_plate.text().strip() or "KHÔNG ĐỌC ĐƯỢC"
        new_viol = self.edit_violation.text().strip() or self.record.violation_type
        new_status = self.combo_status.currentText()
        if new_status == "CẦN KIỂM TRA THỦ CÔNG":
            new_status = "ĐÃ XÁC NHẬN THỦ CÔNG"
        self.updated_record = self.db.update_violation_manual(
            self.record.id, new_plate, new_viol, new_status
        )
        self.accept()

    def _mark_false_positive(self) -> None:
        if self.record.id is None:
            return
        new_plate = self.edit_plate.text().strip() or self.record.plate_number
        new_viol = self.edit_violation.text().strip() or self.record.violation_type
        self.updated_record = self.db.update_violation_manual(
            self.record.id, new_plate, new_viol, "BÁO NHẦM (ĐÃ HỦY)"
        )
        self.accept()
