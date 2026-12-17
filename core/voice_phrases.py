"""Vietnamese and English phrases for live alerts and saved records."""
from __future__ import annotations

from typing import Dict, Tuple

from core.records import ViolationRecord

VEHICLE_VI_MAP: Dict[str, str] = {
    "Car": "ô tô",
    "car": "ô tô",
    "Motorbike": "máy",
    "motorbike": "máy",
    "Motorcycle": "máy",
    "motorcycle": "máy",
    "Bus": "buýt",
    "bus": "buýt",
    "Truck": "tải",
    "truck": "tải",
}

VIOLATION_VI_RULES: Tuple[Tuple[str, str], ...] = (
    ("P.123", "vi phạm rẽ trái tại nơi có biển cấm rẽ"),
    ("Cam re trai", "vi phạm rẽ trái tại nơi có biển cấm rẽ"),
    ("P.106a", "đi vào đường cấm xe tải P.106a"),
    ("Cam xe tai", "đi vào đường cấm xe tải"),
    ("P.102", "đi vào đường cấm P.102"),
    ("Di nguoc chieu", "đi ngược chiều"),
    ("Qua toc do", "chạy quá tốc độ quy định"),
    ("Vuot toc do", "chạy quá tốc độ quy định"),
    ("Dung do", "dừng đỗ trái phép"),
    ("Vuot den do", "vượt đèn đỏ"),
)

VEHICLE_EN_MAP: Dict[str, str] = {
    "Car": "car",
    "car": "car",
    "Motorbike": "motorbike",
    "motorbike": "motorbike",
    "Motorcycle": "motorbike",
    "motorcycle": "motorbike",
    "Bus": "bus",
    "bus": "bus",
    "Truck": "truck",
    "truck": "truck",
}

VIOLATION_EN_RULES: Tuple[Tuple[str, str], ...] = (
    ("P.123", "made an illegal left turn at no-left-turn sign"),
    ("Cam re trai", "made an illegal left turn"),
    ("P.106a", "entered no-truck zone P.106a"),
    ("Cam xe tai", "entered no-truck zone"),
    ("P.102", "entered restricted road P.102"),
    ("Di nguoc chieu", "drove the wrong way"),
    ("Qua toc do", "exceeded the speed limit"),
    ("Vuot toc do", "exceeded the speed limit"),
    ("Dung do", "parked illegally"),
    ("Vuot den do", "ran a red light"),
)


def live_phrase(alert, language):
    for prefix, key, vi, en in (
        ("Qua toc do", "speed", "Phát hiện xe quá tốc độ", "Speeding detected"),
        ("Dung do", "parking", "Phát hiện xe dừng đỗ trái phép", "Illegal parking detected"),
        ("Cam xe tai", "truck", "Phát hiện xe tải vào đường cấm", "Truck in restricted zone"),
        ("Cam re trai", "left", "Phát hiện xe rẽ trái tại nơi cấm rẽ", "Illegal left turn detected"),
        ("Di nguoc chieu", "wrongway", "Phát hiện xe đi ngược chiều", "Wrong way driving detected"),
    ):
        if alert.violation_type.startswith(prefix):
            return key, en if language == "en" else vi
    return None, alert.violation_type


def translate_vehicle_type(vehicle_type: str, lang: str = "vi") -> str:
    clean = (vehicle_type or "").strip()
    if lang == "en":
        return VEHICLE_EN_MAP.get(clean, clean.lower() or "vehicle")
    mapped = VEHICLE_VI_MAP.get(clean, clean.lower() or "phương tiện")
    if mapped.startswith("xe "):
        mapped = mapped[3:].strip()
    return mapped


def format_plate_for_reading(plate_number: str, lang: str = "vi") -> str:
    clean = (plate_number or "").strip()
    if not clean or clean.upper() in {"KHÔNG ĐỌC ĐƯỢC", "KHONG DOC DUOC", "UNKNOWN", "UNREADABLE"}:
        return "unreadable" if lang == "en" else "không đọc được"
    return clean


def translate_violation_phrase(record: ViolationRecord, lang: str = "vi") -> str:
    vtype = (record.violation_type or "").strip()
    lower = vtype.lower()

    if lang == "en":
        matched = ""
        for token, phrase in VIOLATION_EN_RULES:
            if token.lower() in lower:
                matched = phrase
                break
        if not matched:
            matched = f"committed violation {vtype}" if vtype else "committed a traffic violation"
        if "speed" in matched and record.speed_kmh > 0:
            if record.is_speed_calibrated:
                matched = f"{matched} ({record.speed_kmh:.0f} km/h)"
            else:
                matched = f"{matched} (estimated {record.speed_kmh:.0f} km/h)"
        return matched

    matched = ""
    for token, phrase in VIOLATION_VI_RULES:
        if token.lower() in lower:
            matched = phrase
            break

    if not matched:
        matched = f"vi phạm {vtype}" if vtype else "vi phạm giao thông"

    if "quá tốc độ" in matched and record.speed_kmh > 0:
        if record.is_speed_calibrated:
            matched = f"{matched} ({record.speed_kmh:.0f} km/h)"
        else:
            matched = f"{matched} (ước tính {record.speed_kmh:.0f} km/h)"
    return matched


def format_violation_offline(record: ViolationRecord, voice_language: str = "vi") -> str:
    """
    Tạo câu đọc chuẩn xác theo ngôn ngữ:
      - Tiếng Việt: xe '<loại xe>' biển số <biển số> <lỗi của xe đó>
      - Tiếng Anh : vehicle <type> license plate <plate> <violation>
    """
    lang = "en" if str(voice_language).lower() == "en" else "vi"
    veh = translate_vehicle_type(record.vehicle_type, lang)
    plate = format_plate_for_reading(record.plate_number, lang)
    err = translate_violation_phrase(record, lang)
    if lang == "en":
        return f"vehicle {veh} license plate {plate} {err}".strip()
    return f"xe {veh} biển số {plate} {err}".strip()
