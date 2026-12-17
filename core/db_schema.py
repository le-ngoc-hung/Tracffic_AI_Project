"""SQLite schema, migrations and initial reference data."""
import sqlite3
from datetime import datetime


def initialize_schema(db_path: str) -> None:
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS violations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                camera_id TEXT NOT NULL,
                track_id INTEGER NOT NULL,
                vehicle_type TEXT NOT NULL,
                plate_number TEXT NOT NULL,
                plate_conf REAL DEFAULT 0.0,
                plate_status TEXT DEFAULT 'UNREADABLE',
                vehicle_conf REAL DEFAULT 0.0,
                sign_conf REAL DEFAULT 0.0,
                speed_kmh REAL NOT NULL,
                is_speed_calibrated INTEGER DEFAULT 0,
                violation_type TEXT NOT NULL,
                verification_status TEXT DEFAULT 'CẦN KIỂM TRA THỦ CÔNG',
                trigger_reason TEXT DEFAULT '',
                model_version TEXT DEFAULT 'YOLOv8s+VN_Veh+VN_Sign+RapidOCR',
                config_snapshot TEXT DEFAULT '',
                image_path TEXT NOT NULL,
                plate_crop_path TEXT DEFAULT '',
                timeline_path TEXT DEFAULT '',
                clip_path TEXT DEFAULT '',
                evidence_hash TEXT DEFAULT ''
            )
            """
        )
        # Migrate existing tables if older schema is present
        cursor = conn.execute("PRAGMA table_info(violations)")
        existing_cols = {row[1] for row in cursor.fetchall()}
        new_columns = [
            ("plate_conf", "REAL DEFAULT 0.0"),
            ("plate_status", "TEXT DEFAULT 'UNREADABLE'"),
            ("vehicle_conf", "REAL DEFAULT 0.0"),
            ("sign_conf", "REAL DEFAULT 0.0"),
            ("is_speed_calibrated", "INTEGER DEFAULT 0"),
            ("verification_status", "TEXT DEFAULT 'CẦN KIỂM TRA THỦ CÔNG'"),
            ("trigger_reason", "TEXT DEFAULT ''"),
            ("model_version", "TEXT DEFAULT 'YOLOv8s+VN_Veh+VN_Sign+RapidOCR'"),
            ("config_snapshot", "TEXT DEFAULT ''"),
            ("timeline_path", "TEXT DEFAULT ''"),
            ("clip_path", "TEXT DEFAULT ''"),
            ("evidence_hash", "TEXT DEFAULT ''"),
        ]
        for col_name, col_def in new_columns:
            if col_name not in existing_cols:
                conn.execute(f"ALTER TABLE violations ADD COLUMN {col_name} {col_def}")

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS vehicle_registry (
                plate_key TEXT PRIMARY KEY,
                plate_display TEXT NOT NULL,
                owner_name TEXT NOT NULL,
                cccd TEXT DEFAULT '',
                phone TEXT DEFAULT '',
                address TEXT DEFAULT '',
                vehicle_brand TEXT DEFAULT '',
                vehicle_color TEXT DEFAULT '',
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS fine_tariffs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                violation_keyword TEXT NOT NULL,
                vehicle_category TEXT NOT NULL DEFAULT 'ALL',
                fine_min INTEGER NOT NULL,
                fine_max INTEGER NOT NULL,
                fine_display TEXT NOT NULL,
                legal_clause TEXT NOT NULL
            )
            """
        )
        _seed_default_tariffs(conn)
        _seed_sample_registry(conn)
        conn.commit()


def _seed_default_tariffs(conn: sqlite3.Connection) -> None:
    count = conn.execute("SELECT COUNT(*) FROM fine_tariffs").fetchone()[0]
    if count > 0:
        return
    tariffs = [
        ("ĐỖ XE TRÁI PHÉP", "Car", 800000, 1000000, "800.000 - 1.000.000 VNĐ", "Nghị định 168/2024/NĐ-CP (Điều 6)"),
        ("ĐỖ XE TRÁI PHÉP", "Truck", 800000, 1000000, "800.000 - 1.000.000 VNĐ", "Nghị định 168/2024/NĐ-CP (Điều 6)"),
        ("ĐỖ XE TRÁI PHÉP", "Bus", 800000, 1000000, "800.000 - 1.000.000 VNĐ", "Nghị định 168/2024/NĐ-CP (Điều 6)"),
        ("ĐỖ XE TRÁI PHÉP", "Motorbike", 400000, 600000, "400.000 - 600.000 VNĐ", "Nghị định 168/2024/NĐ-CP (Điều 7)"),
        ("DỪNG ĐỖ", "ALL", 600000, 1000000, "600.000 - 1.000.000 VNĐ", "Nghị định 168/2024/NĐ-CP"),
        ("QUÁ TỐC ĐỘ", "Car", 4000000, 6000000, "4.000.000 - 6.000.000 VNĐ", "Nghị định 168/2024/NĐ-CP (Điều 6)"),
        ("QUÁ TỐC ĐỘ", "Truck", 4000000, 6000000, "4.000.000 - 6.000.000 VNĐ", "Nghị định 168/2024/NĐ-CP (Điều 6)"),
        ("QUÁ TỐC ĐỘ", "Motorbike", 800000, 1000000, "800.000 - 1.000.000 VNĐ", "Nghị định 168/2024/NĐ-CP (Điều 7)"),
        ("NGƯỢC CHIỀU", "Car", 18000000, 20000000, "18.000.000 - 20.000.000 VNĐ", "Nghị định 168/2024/NĐ-CP (Điều 6)"),
        ("NGƯỢC CHIỀU", "Motorbike", 4000000, 6000000, "4.000.000 - 6.000.000 VNĐ", "Nghị định 168/2024/NĐ-CP (Điều 7)"),
        ("CẤM RẼ", "Car", 4000000, 6000000, "4.000.000 - 6.000.000 VNĐ", "Nghị định 168/2024/NĐ-CP (Điều 6)"),
        ("CẤM RẼ", "Motorbike", 400000, 600000, "400.000 - 600.000 VNĐ", "Nghị định 168/2024/NĐ-CP (Điều 7)"),
        ("XE TẢI", "Truck", 4000000, 6000000, "4.000.000 - 6.000.000 VNĐ", "Nghị định 168/2024/NĐ-CP (Đi vào đường cấm)"),
        ("LẤN LÀN", "Car", 4000000, 6000000, "4.000.000 - 6.000.000 VNĐ", "Nghị định 168/2024/NĐ-CP (Điều 6)"),
        ("LẤN LÀN", "Motorbike", 600000, 800000, "600.000 - 800.000 VNĐ", "Nghị định 168/2024/NĐ-CP (Điều 7)"),
    ]
    conn.executemany(
        """
        INSERT INTO fine_tariffs (
            violation_keyword, vehicle_category, fine_min, fine_max, fine_display, legal_clause
        ) VALUES (?, ?, ?, ?, ?, ?)
        """,
        tariffs,
    )


def _seed_sample_registry(conn: sqlite3.Connection) -> None:
    count = conn.execute("SELECT COUNT(*) FROM vehicle_registry").fetchone()[0]
    if count > 0:
        return
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    samples = [
        ("51F12345", "51F-123.45", "Nguyễn Văn An", "079090***123", "0903***456", "124 Nguyễn Thị Minh Khai, Q.3, TP.HCM", "Toyota Vios", "Trắng", now),
        ("51G67890", "51G-678.90", "Trần Thị Minh Châu", "079192***456", "0918***789", "45 Điện Biên Phủ, Bình Thạnh, TP.HCM", "Mazda CX-5", "Đỏ", now),
        ("59C23456", "59C-234.56", "Công ty Vận tải Phương Nam", "MST: 0312***890", "0283***112", "KCN Tân Bình, Q.Tân Phú, TP.HCM", "Hyundai Porter H150", "Xanh", now),
        ("59P156789", "59P1-567.89", "Lê Hoàng Nam", "079201***789", "0937***234", "88 Võ Văn Ngân, TP.Thủ Đức, TP.HCM", "Honda AirBlade 150", "Đen nhám", now),
    ]
    conn.executemany(
        """
        INSERT INTO vehicle_registry (
            plate_key, plate_display, owner_name, cccd, phone, address, vehicle_brand, vehicle_color, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        samples,
    )
