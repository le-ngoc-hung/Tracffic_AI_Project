from typing import List

from PyQt6.QtWidgets import (
    QDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from core.database import VehicleOwner, ViolationDatabase


class VehicleRegistryDialog(QDialog):
    """Manage the relational vehicle_registry table (plate -> owner info)."""

    def __init__(self, db: ViolationDatabase, prefill_plate: str = "", parent=None):
        super().__init__(parent)
        self.db = db
        self.setWindowTitle("🚗 Cơ Sở Dữ Liệu Đăng Ký Xe & Chủ Phương Tiện")
        self.resize(920, 540)
        self.setStyleSheet(
            """
            QDialog, QWidget { background-color: #161b22; color: #e6edf3; font-family: 'Segoe UI'; font-size: 12px; }
            QLineEdit { background-color: #0d1117; border: 1px solid #30363d; border-radius: 4px; padding: 5px; color: #e6edf3; }
            QTableWidget { background-color: #0d1117; gridline-color: #263042; border: 1px solid #30363d; }
            QHeaderView::section { background-color: #21262d; color: #cbd5e1; padding: 5px; border: none; font-weight: bold; }
            QPushButton { background-color: #21262d; border: 1px solid #30363d; border-radius: 6px; padding: 6px 12px; color: #e6edf3; font-weight: bold; }
            QPushButton:hover { background-color: #30363d; }
            """
        )

        layout = QVBoxLayout(self)

        search_row = QHBoxLayout()
        self.edit_search = QLineEdit()
        self.edit_search.setPlaceholderText("🔍 Tìm theo biển số, tên chủ xe, SĐT...")
        self.edit_search.textChanged.connect(self._refresh_table)
        search_row.addWidget(self.edit_search, stretch=1)
        layout.addLayout(search_row)

        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(
            ["Biển số", "Chủ phương tiện", "CCCD / MST", "SĐT", "Nhãn hiệu", "Màu sắc", "Địa chỉ"]
        )
        hdr = self.table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(5, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(6, QHeaderView.ResizeMode.Stretch)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.itemSelectionChanged.connect(self._on_row_selected)
        layout.addWidget(self.table, stretch=1)

        form_box = QGroupBox("➕ Thêm / Cập nhật Thông tin Chủ xe")
        form_grid = QGridLayout(form_box)
        self.inp_plate = QLineEdit(prefill_plate if prefill_plate != "KHÔNG ĐỌC ĐƯỢC" else "")
        self.inp_plate.setPlaceholderText("VD: 51F-123.45")
        self.inp_owner = QLineEdit()
        self.inp_owner.setPlaceholderText("Họ và tên chủ xe / Doanh nghiệp")
        self.inp_cccd = QLineEdit()
        self.inp_cccd.setPlaceholderText("Số CCCD hoặc MST")
        self.inp_phone = QLineEdit()
        self.inp_phone.setPlaceholderText("Số điện thoại")
        self.inp_brand = QLineEdit()
        self.inp_brand.setPlaceholderText("VD: Toyota Vios / Honda SH")
        self.inp_color = QLineEdit()
        self.inp_color.setPlaceholderText("VD: Trắng / Đen")
        self.inp_address = QLineEdit()
        self.inp_address.setPlaceholderText("Địa chỉ thường trú / đăng ký xe")

        form_grid.addWidget(QLabel("Biển số *:"), 0, 0)
        form_grid.addWidget(self.inp_plate, 0, 1)
        form_grid.addWidget(QLabel("Chủ xe *:"), 0, 2)
        form_grid.addWidget(self.inp_owner, 0, 3)
        form_grid.addWidget(QLabel("CCCD / MST:"), 0, 4)
        form_grid.addWidget(self.inp_cccd, 0, 5)

        form_grid.addWidget(QLabel("SĐT:"), 1, 0)
        form_grid.addWidget(self.inp_phone, 1, 1)
        form_grid.addWidget(QLabel("Nhãn hiệu:"), 1, 2)
        form_grid.addWidget(self.inp_brand, 1, 3)
        form_grid.addWidget(QLabel("Màu sắc:"), 1, 4)
        form_grid.addWidget(self.inp_color, 1, 5)

        form_grid.addWidget(QLabel("Địa chỉ:"), 2, 0)
        form_grid.addWidget(self.inp_address, 2, 1, 1, 5)

        btn_row = QHBoxLayout()
        btn_save = QPushButton("💾 Lưu Chủ xe")
        btn_save.setStyleSheet("background-color: #238636; border-color: #2ea043; color: white;")
        btn_save.clicked.connect(self._save_owner)
        btn_row.addWidget(btn_save)

        btn_del = QPushButton("🗑️ Xóa dòng chọn")
        btn_del.setStyleSheet("background-color: #da3633; border-color: #f85149; color: white;")
        btn_del.clicked.connect(self._delete_owner)
        btn_row.addWidget(btn_del)

        btn_row.addStretch()
        btn_close = QPushButton("Đóng")
        btn_close.clicked.connect(self.accept)
        btn_row.addWidget(btn_close)
        form_grid.addLayout(btn_row, 3, 0, 1, 6)

        layout.addWidget(form_box)
        self._owners: List[VehicleOwner] = []
        self._refresh_table()

    def _refresh_table(self) -> None:
        self._owners = self.db.list_vehicle_owners(self.edit_search.text())
        self.table.setRowCount(len(self._owners))
        for idx, o in enumerate(self._owners):
            vals = [o.plate_display, o.owner_name, o.cccd, o.phone, o.vehicle_brand, o.vehicle_color, o.address]
            for c, val in enumerate(vals):
                self.table.setItem(idx, c, QTableWidgetItem(val))

    def _on_row_selected(self) -> None:
        row = self.table.currentRow()
        if 0 <= row < len(self._owners):
            o = self._owners[row]
            self.inp_plate.setText(o.plate_display)
            self.inp_owner.setText(o.owner_name)
            self.inp_cccd.setText(o.cccd)
            self.inp_phone.setText(o.phone)
            self.inp_brand.setText(o.vehicle_brand)
            self.inp_color.setText(o.vehicle_color)
            self.inp_address.setText(o.address)

    def _save_owner(self) -> None:
        plate = self.inp_plate.text().strip()
        owner = self.inp_owner.text().strip()
        if not plate or not owner:
            QMessageBox.warning(self, "Thiếu thông tin", "Vui lòng nhập Biển số và Tên chủ phương tiện.")
            return
        self.db.upsert_vehicle_owner(
            plate_display=plate,
            owner_name=owner,
            cccd=self.inp_cccd.text(),
            phone=self.inp_phone.text(),
            address=self.inp_address.text(),
            vehicle_brand=self.inp_brand.text(),
            vehicle_color=self.inp_color.text(),
        )
        self._refresh_table()

    def _delete_owner(self) -> None:
        row = self.table.currentRow()
        if 0 <= row < len(self._owners):
            o = self._owners[row]
            self.db.delete_vehicle_owner(o.plate_key)
            self._refresh_table()
