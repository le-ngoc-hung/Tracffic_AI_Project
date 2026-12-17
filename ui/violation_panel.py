import os
from typing import List

from PyQt6.QtCore import Qt, QUrl
from PyQt6.QtGui import QColor, QDesktopServices, QFont, QPixmap
from PyQt6.QtWidgets import (
    QDialog,
    QFileDialog,
    QMessageBox,
    QTableWidgetItem,
)

from core.records import ViolationRecord
from core.ticket_pdf import generate_violation_ticket_pdf
from core.voice_phrases import live_phrase
from ui.dialogs.registry import VehicleRegistryDialog
from ui.dialogs.review import EvidenceAndReviewDialog


class ViolationPanelMixin:
    """Handle pending alerts, persisted rows, previews and report actions."""

    def _on_live_alert(self, alert, selection):
        if selection != self.worker.selection_id:
            return
        self.voice_worker.enqueue(alert)
        self._live_alerts[id(alert)] = alert
        self._update_live_banner()

    def _finish_live_alert(self, alert):
        self._live_alerts.pop(id(alert), None)
        self._update_live_banner()

    def _update_live_banner(self):
        if not self._live_alerts:
            self.live_banner.hide()
            return
        alert = next(reversed(self._live_alerts.values()))
        lang = self.ai_settings.ui_language
        pending = "Processing" if lang == "en" else "Đang xử lý"
        _, phrase = live_phrase(alert, lang)
        self.live_banner.setText(f"{alert.camera_id} #{alert.track_id} · {phrase} · {pending} ({len(self._live_alerts)})")
        self.live_banner.show()

    def _on_violations(self, new_violations: List[ViolationRecord], selection: int) -> None:
        if new_violations:
            self._refresh_violation_table(select_top=True)

    def _refresh_violation_table(self, select_top: bool = False) -> None:
        cam_filter = self.combo_filter_cam.currentText() if hasattr(self, "combo_filter_cam") else "ALL"
        status_filter = (
            str(self.combo_filter_status.currentData()) if hasattr(self, "combo_filter_status") else "ALL"
        )
        search_txt = self.edit_search.text() if hasattr(self, "edit_search") else ""

        records = self.db.query_violations(
            camera_filter=cam_filter,
            status_filter=status_filter,
            search_text=search_txt,
            limit=120,
        )

        self.table_violations.setRowCount(0)
        self._violations_by_row.clear()
        if hasattr(self, "lbl_viol_count"):
            is_en = str(getattr(self.ai_settings, "ui_language", "vi")).lower() == "en"
            self.lbl_viol_count.setText(f"{len(records)} events" if is_en else f"{len(records)} sự kiện")

        for row_idx, rec in enumerate(records):
            self.table_violations.insertRow(row_idx)
            self._violations_by_row[row_idx] = rec

            time_short = rec.timestamp.split(" ")[-1] if " " in rec.timestamp else rec.timestamp
            spd_prefix = "" if rec.is_speed_calibrated else "~"
            conf_str = f"{rec.plate_conf*100:.0f}%" if rec.plate_conf > 0 else "N/A"
            status_short = (
                "✅ Tự động"
                if rec.verification_status == "TỰ ĐỘNG XÁC NHẬN"
                else (
                    "☑️ Đã duyệt"
                    if rec.verification_status == "ĐÃ XÁC NHẬN THỦ CÔNG"
                    else ("🚫 Đã hủy" if "HỦY" in rec.verification_status else "⚠️ Cần KT")
                )
            )
            veh_short = "Motor" if rec.vehicle_type == "Motorbike" else rec.vehicle_type
            plate_display = "Chưa đọc" if rec.plate_number == "KHÔNG ĐỌC ĐƯỢC" else rec.plate_number
            cells = [
                time_short,
                rec.camera_id,
                f"{veh_short} #{rec.track_id}",
                plate_display,
                conf_str,
                f"{spd_prefix}{rec.speed_kmh:.1f} km/h",
                f"{status_short} | {rec.violation_type}",
            ]
            row_tooltip = (
                f"{rec.timestamp} | {rec.camera_id} | {rec.vehicle_type} #{rec.track_id}\n"
                f"Biển số: {rec.plate_number} ({conf_str})\n"
                f"Trạng thái: {rec.verification_status}\n"
                f"Lý do: {rec.trigger_reason}"
            )
            for col, text in enumerate(cells):
                item = QTableWidgetItem(text)
                item.setToolTip(row_tooltip)
                item.setTextAlignment(
                    Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
                    if col == 6
                    else Qt.AlignmentFlag.AlignCenter
                )
                if col == 3:
                    if rec.plate_number == "KHÔNG ĐỌC ĐƯỢC":
                        item.setForeground(QColor("#8b949e"))
                    else:
                        item.setForeground(QColor("#ffea00"))
                        item.setFont(QFont("Segoe UI", 10, QFont.Weight.Bold))
                elif col == 6:
                    if "HỦY" in rec.verification_status:
                        item.setForeground(QColor("#8b949e"))
                    elif "CẦN KIỂM TRA" in rec.verification_status:
                        item.setForeground(QColor("#ffa657"))
                    else:
                        item.setForeground(QColor("#3fb950"))
                self.table_violations.setItem(row_idx, col, item)

        if select_top and self.table_violations.rowCount() > 0:
            self.table_violations.selectRow(0)
            self._show_violation_preview(records[0])

    def _on_violation_row_selected(self) -> None:
        row = self.table_violations.currentRow()
        if row in self._violations_by_row:
            self._show_violation_preview(self._violations_by_row[row])

    def _show_violation_preview(self, rec: ViolationRecord) -> None:
        spd_note = "Đã hiệu chuẩn" if rec.is_speed_calibrated else "Ước tính (~)"
        reason_short = rec.trigger_reason if len(rec.trigger_reason) <= 60 else rec.trigger_reason[:57] + "..."
        owner = self.db.lookup_vehicle_owner(rec.plate_number)
        tariff = self.db.lookup_fine_tariff(rec.violation_type, rec.vehicle_type)
        owner_str = (
            f"<span style='color:#3fb950;'>{owner.owner_name}</span>"
            if owner is not None
            else "<span style='color:#8b949e;'>Chưa có trong CSDL</span>"
        )
        fine_str = tariff.fine_display if tariff is not None else "NĐ 168/2024"
        self.lbl_anpr_details.setText(
            f"<b>Biển số:</b> <span style='color:#ffea00;'>{rec.plate_number}</span> "
            f"<span style='color:#8b949e;'>({rec.plate_conf*100:.0f}% | {rec.plate_status})</span> "
            f"| <b>Chủ xe:</b> {owner_str}<br>"
            f"<b>Xác minh:</b> <span style='color:#60a5fa;'>{rec.verification_status}</span> "
            f"| <b>Tốc độ:</b> {rec.speed_kmh:.1f} km/h ({spd_note}) | <b>Phạt:</b> {fine_str}<br>"
            f"<b>Lý do:</b> <span style='color:#cbd5e1;'>{reason_short}</span>"
        )
        self.lbl_anpr_details.setToolTip(rec.trigger_reason)
        if rec.plate_crop_path and os.path.exists(rec.plate_crop_path):
            pix = QPixmap(rec.plate_crop_path)
            self.lbl_plate_thumb.setPixmap(
                pix.scaled(
                    self.lbl_plate_thumb.size(),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )
        elif os.path.exists(rec.image_path):
            pix = QPixmap(rec.image_path)
            self.lbl_plate_thumb.setPixmap(
                pix.scaled(
                    self.lbl_plate_thumb.size(),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )

    def _open_selected_evidence_dialog(self) -> None:
        row = self.table_violations.currentRow()
        if row in self._violations_by_row:
            dlg = EvidenceAndReviewDialog(self._violations_by_row[row], self.db, self)
            if dlg.exec() == QDialog.DialogCode.Accepted and dlg.updated_record is not None:
                self._refresh_violation_table()
                self._show_violation_preview(dlg.updated_record)
                self.status_banner.setText(
                    f"✅ Đã cập nhật thủ công sự kiện #{dlg.updated_record.id}: Biển số '{dlg.updated_record.plate_number}' ({dlg.updated_record.verification_status})"
                )
        else:
            QMessageBox.information(
                self, "Thông báo", "Hãy chọn một sự kiện trong bảng để xem bằng chứng và duyệt thủ công."
            )

    def _export_selected_pdf(self) -> None:
        row = self.table_violations.currentRow()
        if row not in self._violations_by_row:
            QMessageBox.information(
                self, "Thông báo", "Hãy chọn một sự kiện vi phạm trong bảng để xuất Biên bản Phạt nguội PDF."
            )
            return
        rec = self._violations_by_row[row]
        safe_plate = "".join(c if c.isalnum() else "_" for c in rec.plate_number)
        default_name = f"violations/giay_phat_{rec.id or 0}_{safe_plate}.pdf"
        save_path, _ = QFileDialog.getSaveFileName(
            self,
            "Xuất Biên Bản Phạt Nguội (PDF)",
            default_name,
            "PDF Files (*.pdf)",
        )
        if not save_path:
            return
        owner = self.db.lookup_vehicle_owner(rec.plate_number)
        tariff = self.db.lookup_fine_tariff(rec.violation_type, rec.vehicle_type)
        generate_violation_ticket_pdf(save_path, rec, owner=owner, tariff=tariff)
        reply = QMessageBox.question(
            self,
            "Xuất Giấy Phạt Thành Công",
            f"Đã tạo Biên bản Phạt nguội PDF tại:\n{save_path}\n\nBạn có muốn mở file PDF ngay bây giờ không?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if reply == QMessageBox.StandardButton.Yes:
            QDesktopServices.openUrl(QUrl.fromLocalFile(os.path.abspath(save_path)))

    def _open_vehicle_registry(self) -> None:
        row = self.table_violations.currentRow()
        prefill = ""
        if row in self._violations_by_row:
            prefill = self._violations_by_row[row].plate_number
        dlg = VehicleRegistryDialog(self.db, prefill_plate=prefill, parent=self)
        dlg.exec()
        if row in self._violations_by_row:
            self._show_violation_preview(self._violations_by_row[row])

    def _export_csv_report(self) -> None:
        save_path, _ = QFileDialog.getSaveFileName(
            self,
            "Xuất Báo Cáo Vi Phạm CSV",
            "violations/bao_cao_phat_nguoi.csv",
            "CSV Files (*.csv)",
        )
        if save_path:
            # Export currently filtered records
            filtered_records = [self._violations_by_row[r] for r in sorted(self._violations_by_row.keys())]
            count = self.db.export_to_csv(save_path, records=list(reversed(filtered_records)))
            QMessageBox.information(
                self,
                "Xuất Báo Cáo Thành Công",
                f"Đã xuất {count} bản ghi sự kiện ra file:\n{save_path}",
            )
