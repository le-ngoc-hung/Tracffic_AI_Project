"""Shared record types and plate key normalization."""
import re
from dataclasses import dataclass
from typing import Optional


def normalize_plate_key(plate: str) -> str:
    """Normalize a license plate string for reliable relational lookup (e.g. '51F-123.45' -> '51F12345')."""
    if not plate:
        return ""
    cleaned = re.sub(r"[^A-Z0-9]", "", plate.upper())
    return cleaned


@dataclass
class VehicleOwner:
    """Registered vehicle owner record mapped by normalized license plate."""
    plate_key: str
    plate_display: str
    owner_name: str
    cccd: str = ""
    phone: str = ""
    address: str = ""
    vehicle_brand: str = ""
    vehicle_color: str = ""
    updated_at: str = ""


@dataclass
class FineTariff:
    """Administrative fine tariff entry (per Decree 168/2024/ND-CP)."""
    id: Optional[int]
    violation_keyword: str
    vehicle_category: str
    fine_min: int
    fine_max: int
    fine_display: str
    legal_clause: str


@dataclass
class LiveAlert:
    camera_id: str
    track_id: int
    violation_type: str


@dataclass
class ViolationRecord:
    """Comprehensive audit model for a traffic violation event."""
    id: Optional[int]
    timestamp: str
    camera_id: str
    track_id: int
    vehicle_type: str
    plate_number: str
    plate_conf: float
    plate_status: str
    vehicle_conf: float
    sign_conf: float
    speed_kmh: float
    is_speed_calibrated: bool
    violation_type: str
    verification_status: str
    trigger_reason: str
    model_version: str
    config_snapshot: str
    image_path: str
    plate_crop_path: str = ""
    timeline_path: str = ""
    clip_path: str = ""
    evidence_hash: str = ""
