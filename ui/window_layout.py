from pathlib import Path
from typing import Dict

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ui.options import DIRECTION_MODE_ITEMS, VERIFICATION_STATUSES
from ui.video_canvas import InteractiveVideoCanvas


class MonitoringLayout(QMainWindow):
    """Build the monitoring window and connect controls to its event handlers."""

    def _fit_window_to_screen(self) -> None:
        """Adapts window size to fit the user's screen resolution and Windows DPI scaling."""
        self.setMinimumSize(1000, 600)
        screen = QApplication.primaryScreen()
        if screen is not None:
            avail = screen.availableGeometry()
            target_w = min(int(avail.width() * 0.96), 1460)
            target_h = min(int(avail.height() * 0.92), 850)
            self.resize(max(1000, target_w), max(600, target_h))
            # Center window inside available desktop area
            x = avail.x() + (avail.width() - self.width()) // 2
            y = avail.y() + (avail.height() - self.height()) // 2
            self.move(max(avail.x(), x), max(avail.y(), y))
        else:
            self.resize(1280, 720)

    def _apply_dark_theme(self) -> None:
        theme = Path(__file__).with_name("dark.qss")
        self.setStyleSheet(theme.read_text(encoding="utf-8"))

    def _build_ui(self) -> None:
        central = QWidget(self)
        self.setCentralWidget(central)
        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(10, 8, 10, 8)
        root_layout.setSpacing(7)

        self._build_header(root_layout)

        # 2. MAIN SPLIT CONTENT (User-resizable horizontal splitter)
        main_splitter = QSplitter(Qt.Orientation.Horizontal)
        main_splitter.setChildrenCollapsible(False)
        main_splitter.setHandleWidth(5)

        self._build_video_panel(main_splitter)

        # --- RIGHT PANEL: Live Telemetry + Tabbed Workspace (Violations vs Rules) ---
        right_widget = QWidget()
        right_col = QVBoxLayout(right_widget)
        right_col.setContentsMargins(2, 0, 0, 0)
        right_col.setSpacing(7)

        self._build_telemetry(right_col)
        self.right_tabs = QTabWidget()
        self._build_violation_tab()
        self._build_rules_tab()

        right_col.addWidget(self.right_tabs, stretch=1)
        main_splitter.addWidget(right_widget)
        main_splitter.setStretchFactor(0, 53)
        main_splitter.setStretchFactor(1, 47)
        main_splitter.setSizes([680, 600])

        root_layout.addWidget(main_splitter, stretch=1)

        self._rebuild_camera_buttons()

    def _build_header(self, root_layout: QVBoxLayout) -> None:
        # 1. HEADER BAR + DEDICATED CAMERA SWITCHER STRIP
        header_card = QFrame()
        header_card.setStyleSheet(
            "QFrame { background-color: #131922; border: 1px solid #263042; border-radius: 8px; }"
        )
        header_v = QVBoxLayout(header_card)
        header_v.setContentsMargins(10, 6, 10, 6)
        header_v.setSpacing(6)

        top_bar = QHBoxLayout()
        top_bar.setSpacing(8)
        self.title_lbl = QLabel("🚦 HỆ THỐNG GIÁM SÁT GIAO THÔNG & PHẠT NGUỘI")
        self.title_lbl.setFont(QFont("Segoe UI", 13, QFont.Weight.Bold))
        self.title_lbl.setStyleSheet("color: #60a5fa; border: none; background: transparent;")
        self.title_lbl.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.title_lbl.setMinimumWidth(260)
        top_bar.addWidget(self.title_lbl, stretch=1)

        self.lbl_stream_badge = QLabel("● READY")
        self.lbl_stream_badge.setFixedHeight(28)
        self.lbl_stream_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_stream_badge.setStyleSheet(
            "background-color: #123d24; color: #3fb950; border: 1px solid #2ea043; "
            "border-radius: 14px; padding: 2px 12px; font-weight: bold; font-size: 11px;"
        )
        top_bar.addWidget(self.lbl_stream_badge)

        self.btn_voice_ai = QPushButton(
            "🔊 Đọc lỗi AI: BẬT" if self.ai_settings.voice_enabled else "🔇 Đọc lỗi AI: TẮT"
        )
        self.btn_voice_ai.setCheckable(True)
        self.btn_voice_ai.setChecked(self.ai_settings.voice_enabled)
        self.btn_voice_ai.setToolTip("Bật/Tắt tự động đọc lỗi vi phạm qua AI Google Studio")
        self.btn_voice_ai.clicked.connect(self._toggle_voice_ai)
        top_bar.addWidget(self.btn_voice_ai)

        self.btn_settings = QPushButton("⚙️ Cài đặt")
        self.btn_settings.setToolTip("Cài đặt tốc độ đọc, ngôn ngữ hệ thống & giọng đọc")
        self.btn_settings.clicked.connect(self._open_settings_dialog)
        top_bar.addWidget(self.btn_settings)

        self.btn_reset_state = QPushButton("🔁 Reset Bộ Đếm")
        self.btn_reset_state.setToolTip("Reset bộ đếm phương tiện và trạng thái theo dõi ByteTrack")
        self.btn_reset_state.clicked.connect(self._reset_tracking_state)
        top_bar.addWidget(self.btn_reset_state)

        self.btn_pause = QPushButton("⏸ Tạm dừng")
        self.btn_pause.setCheckable(True)
        self.btn_pause.setToolTip("Tạm dừng / Tiếp tục xử lý luồng video hiện tại")
        self.btn_pause.clicked.connect(self._toggle_pause)
        top_bar.addWidget(self.btn_pause)

        header_v.addLayout(top_bar)

        # Subtle horizontal divider between title bar and camera switcher
        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.HLine)
        sep.setFixedHeight(1)
        sep.setStyleSheet("background-color: #202938; border: none;")
        header_v.addWidget(sep)

        cam_strip_layout = QHBoxLayout()
        cam_strip_layout.setContentsMargins(0, 0, 0, 0)
        cam_strip_layout.setSpacing(6)

        self.cam_buttons: Dict[str, QPushButton] = {}
        self.cam_buttons_layout = QHBoxLayout()
        self.cam_buttons_layout.setSpacing(5)
        cam_strip_layout.addLayout(self.cam_buttons_layout)

        self.lbl_active_cam_name = QLabel("")
        self.lbl_active_cam_name.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.lbl_active_cam_name.setStyleSheet(
            "color: #93c5fd; font-size: 11px; font-weight: 600; padding: 0 8px; border: none; background: transparent;"
        )
        cam_strip_layout.addWidget(self.lbl_active_cam_name, stretch=1)

        self.btn_add_cam = QPushButton("➕ Thêm Cam Mới")
        self.btn_add_cam.setStyleSheet("background-color: #238636; border-color: #2ea043; color: white;")
        self.btn_add_cam.setToolTip("Thêm nguồn video MP4 hoặc luồng camera RTSP/Webcam mới")
        self.btn_add_cam.clicked.connect(self._open_add_camera_dialog)
        cam_strip_layout.addWidget(self.btn_add_cam)

        self.btn_del_cam = QPushButton("🗑️ Xóa Cam")
        self.btn_del_cam.setStyleSheet("background-color: #6e2020; border-color: #f85149; color: #ffdfdb;")
        self.btn_del_cam.clicked.connect(self._delete_current_camera)
        cam_strip_layout.addWidget(self.btn_del_cam)

        header_v.addLayout(cam_strip_layout)
        root_layout.addWidget(header_card)

    def _build_video_panel(self, main_splitter: QSplitter) -> None:
        # --- LEFT PANEL: Video Canvas & Interactive Mouse Drawing Toolbar ---
        left_widget = QWidget()
        left_col = QVBoxLayout(left_widget)
        left_col.setContentsMargins(0, 0, 2, 0)
        left_col.setSpacing(6)

        self.video_canvas = InteractiveVideoCanvas(self)
        self.video_canvas.line_updated.connect(self._on_mouse_line_updated)
        self.video_canvas.roi_updated.connect(self._on_mouse_roi_updated)
        self.video_canvas.divider_updated.connect(self._on_mouse_divider_updated)
        self.video_canvas.mode_finished.connect(self._on_draw_mode_finished)
        left_col.addWidget(self.video_canvas, stretch=1)

        draw_bar = QHBoxLayout()
        draw_bar.setSpacing(6)
        self.btn_draw_line = QPushButton("✏️ Vẽ Vạch Đếm")
        self.btn_draw_line.setCheckable(True)
        self.btn_draw_line.setToolTip("Kéo thả chuột trái trên video để vẽ Vạch đếm mới (Chuột phải để hủy)")
        self.btn_draw_line.setStyleSheet("background-color: #163b25; border-color: #2ea043;")
        self.btn_draw_line.clicked.connect(lambda: self._activate_draw_mode("DRAW_LINE"))
        draw_bar.addWidget(self.btn_draw_line)

        self.btn_draw_roi = QPushButton("⬠ Vẽ Vùng ROI")
        self.btn_draw_roi.setCheckable(True)
        self.btn_draw_roi.setToolTip("Click chuột trái chọn các đỉnh vùng ROI, click chuột phải để hoàn tất")
        self.btn_draw_roi.setStyleSheet("background-color: #3a204d; border-color: #8957e5;")
        self.btn_draw_roi.clicked.connect(lambda: self._activate_draw_mode("DRAW_ROI"))
        draw_bar.addWidget(self.btn_draw_roi)

        self.btn_draw_divider = QPushButton("🛣️ Vẽ Phân Làn")
        self.btn_draw_divider.setCheckable(True)
        self.btn_draw_divider.setToolTip("Kéo thả chuột trái dọc theo vạch phân làn giữa 2 chiều đường")
        self.btn_draw_divider.clicked.connect(lambda: self._activate_draw_mode("DRAW_DIVIDER"))
        draw_bar.addWidget(self.btn_draw_divider)

        self.btn_auto_lane = QPushButton("🪄 Tự Định Làn & Chiều")
        self.btn_auto_lane.setToolTip("Tự động phân tích luồng di chuyển của phương tiện để định dạng chiều đường và vạch phân làn chuẩn xác")
        self.btn_auto_lane.setStyleSheet("background-color: #1f3a2d; border-color: #2ea043; color: #56d364; font-weight: bold;")
        self.btn_auto_lane.clicked.connect(self._auto_detect_lane_and_direction)
        draw_bar.addWidget(self.btn_auto_lane)

        self.btn_reset_cfg = QPushButton("🔄 Mặc định Cam")
        self.btn_reset_cfg.setToolTip("Khôi phục Vạch đếm, ROI & luật mặc định của Camera đang chọn")
        self.btn_reset_cfg.clicked.connect(self._reset_current_cam_config)
        draw_bar.addWidget(self.btn_reset_cfg)

        left_col.addLayout(draw_bar)

        self.status_banner = QLabel(
            "💡 Hệ thống chạy đa luồng (QThread AI Worker) — Không sinh biển số giả; hỗ trợ kiểm tra & xác nhận thủ công."
        )
        self.status_banner.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.status_banner.setFixedHeight(28)
        self.status_banner.setStyleSheet(
            "background-color: #131922; border: 1px solid #263042; border-radius: 6px; "
            "color: #9da7b3; font-size: 11px; padding: 3px 10px;"
        )
        left_col.addWidget(self.status_banner)
        main_splitter.addWidget(left_widget)

    def _build_telemetry(self, right_col: QVBoxLayout) -> None:
        # CARD A: Live Telemetry (Clean single-header Card + 6 Accent KPI Cards)
        self.telemetry_group = QFrame()
        self.telemetry_group.setStyleSheet(
            "QFrame#telemetryCard { background-color: #131922; border: 1px solid #263042; border-radius: 8px; }"
        )
        self.telemetry_group.setObjectName("telemetryCard")
        tel_layout = QVBoxLayout(self.telemetry_group)
        tel_layout.setContentsMargins(10, 8, 10, 9)
        tel_layout.setSpacing(7)

        tel_hdr = QHBoxLayout()
        tel_hdr.setSpacing(8)
        self.lbl_telemetry_title = QLabel("📊 THỐNG KÊ LƯU LƯỢNG & TRẠNG THÁI")
        self.lbl_telemetry_title.setStyleSheet(
            "color: #60a5fa; font-weight: bold; font-size: 11px; border: none; background: transparent;"
        )
        tel_hdr.addWidget(self.lbl_telemetry_title)
        tel_hdr.addStretch()

        self.lbl_traffic_status = QLabel("✅ THÔNG THOÁNG (NORMAL)")
        self.lbl_traffic_status.setFixedHeight(24)
        self.lbl_traffic_status.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_traffic_status.setFont(QFont("Segoe UI", 9, QFont.Weight.Bold))
        self.lbl_traffic_status.setStyleSheet(
            "background-color: #123d24; color: #3fb950; border: 1px solid #2ea043; "
            "border-radius: 12px; padding: 2px 10px;"
        )
        tel_hdr.addWidget(self.lbl_traffic_status)
        tel_layout.addLayout(tel_hdr)

        grid_counts = QGridLayout()
        grid_counts.setSpacing(6)
        self.lbl_counts: Dict[str, QLabel] = {}
        self.lbl_card_titles: Dict[str, QLabel] = {}
        cards_meta = [
            ("Car", "🚗 Ô tô (Car)", "#3fb950", 0, 0),
            ("Motorbike", "🛵 Xe máy (Motor)", "#eab308", 0, 1),
            ("Bus", "🚌 Xe buýt (Bus)", "#bc8cff", 0, 2),
            ("Truck", "🚛 Xe tải (Truck)", "#f0883e", 1, 0),
            ("AvgSpeed", "⚡ Tốc độ TB", "#60a5fa", 1, 1),
            ("InROI", "📍 Xe trong ROI", "#f87171", 1, 2),
        ]
        for key, title, color, r, c in cards_meta:
            frame = QFrame()
            frame.setMinimumHeight(48)
            frame.setStyleSheet(
                f"QFrame {{ background-color: #0d121b; border: 1px solid #222c3c; "
                f"border-left: 3px solid {color}; border-radius: 6px; }}"
            )
            fl = QVBoxLayout(frame)
            fl.setContentsMargins(9, 4, 8, 4)
            fl.setSpacing(1)
            t_lbl = QLabel(title)
            t_lbl.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            t_lbl.setStyleSheet("color: #8b949e; font-size: 11px; border: none; background: transparent;")
            v_lbl = QLabel("0")
            v_lbl.setFont(QFont("Segoe UI", 14, QFont.Weight.Bold))
            v_lbl.setStyleSheet(f"color: {color}; border: none; background: transparent;")
            fl.addWidget(t_lbl)
            fl.addWidget(v_lbl)
            self.lbl_card_titles[key] = t_lbl
            self.lbl_counts[key] = v_lbl
            grid_counts.addWidget(frame, r, c)

        tel_layout.addLayout(grid_counts)
        right_col.addWidget(self.telemetry_group)

    def _build_violation_tab(self) -> None:
        # TAB 0: Searchable Violation Log & Manual Verification (No redundant nested QGroupBox)
        tab_viol = QWidget()
        tab_viol.setStyleSheet("background-color: transparent;")
        viol_layout = QVBoxLayout(tab_viol)
        viol_layout.setContentsMargins(9, 9, 9, 9)
        viol_layout.setSpacing(7)

        # Search & Filter bar
        filter_bar = QHBoxLayout()
        filter_bar.setSpacing(6)
        self.combo_filter_cam = QComboBox()
        self.combo_filter_cam.setMaximumWidth(82)
        self.combo_filter_cam.addItems(["ALL", "CAM 1", "CAM 2", "CAM 3", "CAM 4"])
        self.combo_filter_cam.currentIndexChanged.connect(self._refresh_violation_table)
        filter_bar.addWidget(self.combo_filter_cam)

        self.combo_filter_status = QComboBox()
        self.combo_filter_status.setMaximumWidth(145)
        self.combo_filter_status.addItem("Tất cả trạng thái", "ALL")
        for st in VERIFICATION_STATUSES:
            self.combo_filter_status.addItem(st, st)
        self.combo_filter_status.currentIndexChanged.connect(self._refresh_violation_table)
        filter_bar.addWidget(self.combo_filter_status)

        self.edit_search = QLineEdit()
        self.edit_search.setPlaceholderText("🔍 Tìm biển số, loại xe, lỗi vi phạm...")
        self.edit_search.textChanged.connect(self._refresh_violation_table)
        filter_bar.addWidget(self.edit_search, stretch=1)

        self.lbl_viol_count = QLabel("0")
        self.lbl_viol_count.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_viol_count.setToolTip("Số sự kiện khớp bộ lọc hiện tại")
        self.lbl_viol_count.setStyleSheet(
            "background-color: #1b2330; color: #93c5fd; border: 1px solid #2b3648; "
            "border-radius: 5px; padding: 4px 8px; font-weight: bold; font-size: 11px;"
        )
        filter_bar.addWidget(self.lbl_viol_count)

        viol_layout.addLayout(filter_bar)
        self._live_alerts = {}
        self.live_banner = QLabel()
        self.live_banner.setStyleSheet("color: #ffbe74; font-weight: bold;")
        self.live_banner.hide()
        viol_layout.addWidget(self.live_banner)

        self.table_violations = QTableWidget(0, 7)
        self.table_violations.setHorizontalHeaderLabels(
            ["Giờ", "Cam", "Xe", "Biển số", "Conf", "Tốc độ", "Xác minh / Lỗi"]
        )
        hdr = self.table_violations.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(5, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(6, QHeaderView.ResizeMode.Stretch)
        hdr.setMinimumSectionSize(38)
        self.table_violations.setWordWrap(False)
        self.table_violations.verticalHeader().setVisible(False)
        self.table_violations.verticalHeader().setDefaultSectionSize(29)
        self.table_violations.setAlternatingRowColors(True)
        self.table_violations.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table_violations.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table_violations.itemSelectionChanged.connect(self._on_violation_row_selected)
        self.table_violations.doubleClicked.connect(self._open_selected_evidence_dialog)
        viol_layout.addWidget(self.table_violations, stretch=1)

        # ANPR Plate Zoom & Action Bar (Dynamic height so details never clip vertically!)
        anpr_box = QFrame()
        anpr_box.setMinimumHeight(88)
        anpr_box.setStyleSheet(
            "QFrame { background-color: #0d121b; border: 1px solid #263042; border-radius: 7px; }"
        )
        anpr_layout = QHBoxLayout(anpr_box)
        anpr_layout.setContentsMargins(8, 7, 8, 7)
        anpr_layout.setSpacing(8)

        self.lbl_plate_thumb = QLabel("Chưa chọn\nsự kiện")
        self.lbl_plate_thumb.setFixedSize(148, 68)
        self.lbl_plate_thumb.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_plate_thumb.setStyleSheet(
            "background-color: #131922; border: 1px solid #b4821c; border-radius: 5px; color: #8b949e; font-size: 11px;"
        )
        anpr_layout.addWidget(self.lbl_plate_thumb, alignment=Qt.AlignmentFlag.AlignVCenter)

        self.lbl_anpr_details = QLabel(
            "<b>Biển số ANPR:</b> ---<br>"
            "<b>Xác minh:</b> Chọn 1 dòng để xem bằng chứng & duyệt thủ công"
        )
        self.lbl_anpr_details.setWordWrap(True)
        self.lbl_anpr_details.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self.lbl_anpr_details.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.MinimumExpanding)
        self.lbl_anpr_details.setStyleSheet("font-size: 11px; border: none; background: transparent;")
        anpr_layout.addWidget(self.lbl_anpr_details, stretch=1)

        btn_col = QVBoxLayout()
        btn_col.setSpacing(4)
        self.btn_view_evidence = QPushButton("🔍 Duyệt / Bằng chứng")
        self.btn_view_evidence.setFixedWidth(154)
        self.btn_view_evidence.setStyleSheet("background-color: #1f6feb; border-color: #388bfd; color: white;")
        self.btn_view_evidence.clicked.connect(self._open_selected_evidence_dialog)
        btn_col.addWidget(self.btn_view_evidence)

        self.btn_speak_selected = QPushButton("🔊 Đọc lỗi (AI)")
        self.btn_speak_selected.setFixedWidth(154)
        self.btn_speak_selected.clicked.connect(self._speak_selected_violation)
        btn_col.addWidget(self.btn_speak_selected)

        self.btn_export_pdf = QPushButton("📄 Giấy Phạt PDF")
        self.btn_export_pdf.setFixedWidth(154)
        self.btn_export_pdf.setStyleSheet("background-color: #9e6a03; border-color: #d29922; color: white;")
        self.btn_export_pdf.clicked.connect(self._export_selected_pdf)
        btn_col.addWidget(self.btn_export_pdf)

        row_tools = QHBoxLayout()
        row_tools.setSpacing(4)
        self.btn_export_csv = QPushButton("📥 CSV")
        self.btn_export_csv.setFixedWidth(75)
        self.btn_export_csv.clicked.connect(self._export_csv_report)
        row_tools.addWidget(self.btn_export_csv)

        self.btn_vehicle_registry = QPushButton("🚗 Chủ xe")
        self.btn_vehicle_registry.setFixedWidth(75)
        self.btn_vehicle_registry.clicked.connect(self._open_vehicle_registry)
        row_tools.addWidget(self.btn_vehicle_registry)
        btn_col.addLayout(row_tools)

        anpr_layout.addLayout(btn_col)
        viol_layout.addWidget(anpr_box)
        self.right_tabs.addTab(tab_viol, "🚨 Vi phạm && Duyệt ANPR")

    def _build_rules_tab(self) -> None:
        # TAB 1: Traffic Rules & Calibration Config
        tab_rules = QWidget()
        tab_rules.setStyleSheet("background-color: transparent;")
        tab_rules_layout = QVBoxLayout(tab_rules)
        tab_rules_layout.setContentsMargins(10, 10, 10, 10)
        tab_rules_layout.setSpacing(10)

        self.lbl_rules_header = QLabel("⚙️ CẤU HÌNH LUẬT, HIỆU CHUẨN TỐC ĐỘ && NGƯỠNG XÁC NHẬN")
        self.lbl_rules_header.setStyleSheet(
            "color: #60a5fa; font-weight: bold; font-size: 11px; padding-bottom: 4px; border-bottom: 1px solid #263042;"
        )
        tab_rules_layout.addWidget(self.lbl_rules_header)

        rules_layout = QGridLayout()
        rules_layout.setVerticalSpacing(10)
        rules_layout.setHorizontalSpacing(10)

        self.lbl_speed_limit_txt = QLabel("Tốc độ tối đa (km/h):")
        rules_layout.addWidget(self.lbl_speed_limit_txt, 0, 0)
        self.spin_speed_limit = QDoubleSpinBox()
        self.spin_speed_limit.setRange(20.0, 160.0)
        self.spin_speed_limit.setSingleStep(5.0)
        self.spin_speed_limit.valueChanged.connect(self._on_rule_param_changed)
        rules_layout.addWidget(self.spin_speed_limit, 0, 1)

        self.lbl_cong_txt = QLabel("Ngưỡng kẹt xe (ROI):")
        rules_layout.addWidget(self.lbl_cong_txt, 0, 2)
        self.spin_congestion = QSpinBox()
        self.spin_congestion.setRange(3, 50)
        self.spin_congestion.valueChanged.connect(self._on_rule_param_changed)
        rules_layout.addWidget(self.spin_congestion, 0, 3)

        self.lbl_dir_txt = QLabel("Chiều làn đường:")
        rules_layout.addWidget(self.lbl_dir_txt, 1, 0)
        self.combo_direction = QComboBox()
        for label_txt, mode_val in DIRECTION_MODE_ITEMS:
            self.combo_direction.addItem(label_txt, mode_val)
        self.combo_direction.currentIndexChanged.connect(self._on_rule_param_changed)
        rules_layout.addWidget(self.combo_direction, 1, 1, 1, 3)

        self.chk_calibrated = QCheckBox("Đã hiệu chuẩn Homography (m)")
        self.chk_calibrated.stateChanged.connect(self._on_rule_param_changed)
        rules_layout.addWidget(self.chk_calibrated, 2, 0, 1, 4)

        tab_rules_layout.addLayout(rules_layout)

        self.auto_box = QGroupBox("🛡️ GIÁM SÁT TỰ ĐỘNG BẰNG AI (CAMERA AUTO-ENFORCEMENT)")
        self.auto_box.setStyleSheet(
            "QGroupBox { font-weight: bold; color: #38bdf8; border: 1px solid #1e293b; "
            "border-radius: 6px; margin-top: 6px; padding: 10px; background-color: #0b1120; }"
            "QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 4px; }"
        )
        auto_layout = QVBoxLayout(self.auto_box)
        auto_layout.setSpacing(6)

        self.lbl_auto_signs_info = QLabel(
            "• 🚸 <b>Biển cấm rẽ (P.123a, P.103c, P.137):</b> Tự động bật bắt lỗi khi phát hiện biển.<br>"
            "• 🚛 <b>Biển cấm xe tải (P.106a):</b> Tự động phát hiện xe tải đi vào tuyến cấm.<br>"
            "• 🚫 <b>Biển cấm dừng/đỗ (P.130, P.131a):</b> Tự động phát hiện xe dừng đỗ trái phép.<br>"
            "• ⚡ <b>Biển giới hạn tốc độ (P.127):</b> Tự động đồng bộ ngưỡng phạt theo biển thực tế.<br>"
            "• 🔄 <b>Đi ngược chiều / Lấn làn:</b> Tự động giám sát theo chiều làn đường đã cấu hình."
        )
        self.lbl_auto_signs_info.setTextFormat(Qt.TextFormat.RichText)
        self.lbl_auto_signs_info.setStyleSheet("color: #94a3b8; font-size: 11px;")
        auto_layout.addWidget(self.lbl_auto_signs_info)
        tab_rules_layout.addWidget(self.auto_box)

        self.lbl_rule_hint = QLabel(
            "💡 Mẹo vận hành:\n"
            "• Các thay đổi thông số được lưu tự động cho riêng Camera đang chọn.\n"
            "• Dùng các nút 'Vẽ Vạch Đếm', 'Vẽ Vùng ROI', 'Vẽ Phân Làn' bên dưới khung hình để chỉnh nhanh bằng chuột."
        )
        self.lbl_rule_hint.setWordWrap(True)
        self.lbl_rule_hint.setStyleSheet(
            "background-color: #0d121b; border: 1px dashed #2b3648; border-radius: 6px; padding: 10px; color: #8b949e; font-size: 11px;"
        )
        tab_rules_layout.addWidget(self.lbl_rule_hint)
        tab_rules_layout.addStretch()
        self.right_tabs.addTab(tab_rules, "⚙️ Luật && Hiệu chuẩn")
