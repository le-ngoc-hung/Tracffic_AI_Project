import json
from collections import deque
from copy import copy
from dataclasses import dataclass, field
from datetime import datetime
from functools import partial
from typing import Deque, Dict, List, Optional, Set, Tuple

import cv2
import numpy as np

from core.config_manager import CameraConfig
from core.database import ViolationDatabase, ViolationRecord
from core.detector import DetectedSign, DetectedVehicle, compute_iou
from core.logger import get_app_logger
from core.motion_analysis import MotionAnalysisMixin
from core.plate_anpr import LicensePlateANPR
from core.road_profile import auto_detect_road_profile as auto_detect_road_profile

logger = get_app_logger("TrackerAnalytics")

MODEL_VERSION_TAG = "YOLOv8s+VN_Veh+VN_Sign+RapidOCR_v2.0"


@dataclass
class EnrichedVehicle:
    """Vehicle state enriched with calibrated/estimated speed, confidence, ANPR status, and audit trail."""
    x1: int
    y1: int
    x2: int
    y2: int
    cx: int
    cy: int
    track_id: int
    vehicle_type: str
    conf: float = 0.0
    speed_kmh: float = 0.0
    is_speed_calibrated: bool = False
    direction_label: str = ""
    is_violated: bool = False
    verification_status: str = ""
    violation_reasons: List[str] = field(default_factory=list)
    plate_number: str = ""
    plate_conf: float = 0.0
    plate_status: str = "UNREADABLE"
    trail: List[Tuple[int, int]] = field(default_factory=list)


def _ccw(A: Tuple[float, float], B: Tuple[float, float], C: Tuple[float, float]) -> bool:
    return (C[1] - A[1]) * (B[0] - A[0]) > (B[1] - A[1]) * (C[0] - A[0])


def segments_intersect(
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    q1: Tuple[float, float],
    q2: Tuple[float, float],
) -> bool:
    """Returns True if line segment p1->p2 intersects line segment q1->q2."""
    return (_ccw(p1, q1, q2) != _ccw(p2, q1, q2)) and (_ccw(p1, p2, q1) != _ccw(p1, p2, q2))


class TrafficAnalyticsEngine(MotionAnalysisMixin):
    """
    Stateful per-camera traffic analytics engine with:
    - Homography-calibrated Bird's-Eye-View speed measurement + fallback estimation flag
    - Multi-frame violation confirmation decoupled from single-frame detection
    - Before/During/After frame ring buffer for verifiable event evidence
    - Automatic stale-track memory cleanup
    """

    MAX_TRACK_AGE_FRAMES = 180

    def __init__(
        self,
        cam_config: CameraConfig,
        anpr: LicensePlateANPR,
        db: ViolationDatabase,
        fps: float = 30.0,
    ):
        self.submit_evidence = None
        self.config = cam_config
        self.anpr = anpr
        self.db = db
        self.fps = max(15.0, min(fps, 60.0))
        self._homography_matrix: Optional[np.ndarray] = None
        self.reset_state()

    def reset_state(self) -> None:
        self._update_homography()
        self.counts: Dict[str, int] = {"Car": 0, "Motorbike": 0, "Bus": 0, "Truck": 0}
        self.counted_ids: Set[int] = set()
        self.violation_ids: Set[int] = set()
        # track_id -> (reason, plate_text, plate_conf, plate_status, verification_status)
        self.violation_details: Dict[int, Tuple[str, str, float, str, str]] = {}
        # History per track_id: deque of (frame_idx, cx, cy, bottom_y, conf, timestamp_sec)
        self.track_history: Dict[int, Deque[Tuple[int, int, int, int, float, float]]] = {}
        self.smoothed_speeds: Dict[int, float] = {}
        self.overspeed_streaks: Dict[int, int] = {}
        self.wrong_way_streaks: Dict[int, int] = {}
        self.no_truck_streaks: Dict[int, int] = {}
        self.left_turn_streaks: Dict[int, int] = {}
        self.stationary_since = {}
        self._last_seen = set()
        self._last_sign = {}
        self._sign_hits = {}
        self._sign_misses = {}
        self._confirmed = {}
        self._instant_speed = {}

        # Sign multi-frame confirmation
        self.sign_confirm_count: int = 0
        self.max_sign_conf: float = 0.0
        self.rule_no_truck_detected: bool = False
        self.rule_no_left_turn_detected: bool = False
        self.rule_no_parking_detected: bool = False
        self.active_signs: List[DetectedSign] = []

        # Ring buffers for Before/During/After timeline & short MP4 evidence clips
        self.frame_ring_buffer: Deque[np.ndarray] = deque(maxlen=12)
        self.clip_ring_buffer: Deque[np.ndarray] = deque(maxlen=45)

        self.traffic_status: str = "NORMAL"
        self.frame_idx: int = 0
        self.vehicles_in_roi: int = 0
        self.avg_speed_kmh: float = 0.0
        self.last_enriched_vehicles: List[EnrichedVehicle] = []
        self.new_violations: List[ViolationRecord] = []

    def update_signs(self, signs: List[DetectedSign]) -> None:
        """Count once per scan, even when both full frame and crop see a sign."""
        groups = {
            "truck": {"106", "106A"},
            "left": {"123", "123A", "103C", "124C", "137"},
            "park": {"130", "131", "131A", "131B", "131C"},
        }
        for key, codes in groups.items():
            best = max((s for s in signs if
                        s.sign_code.upper().strip().replace(".", "").removeprefix("P") in codes
                        and s.conf >= min(0.18, self.config.min_sign_conf)),
                       key=lambda s: s.conf, default=None)
            previous = self._last_sign.get(key)
            same_place = best is not None and previous is not None and compute_iou(
                (previous.x1, previous.y1, previous.x2, previous.y2),
                (best.x1, best.y1, best.x2, best.y2)
            ) >= 0.5
            # A weaker reading may sustain an already confirmed fixed sign.
            if best is None or (best.conf < self.config.min_sign_conf
                                and not (same_place and key in self._confirmed)):
                self._sign_hits[key] = 0
                self._sign_misses[key] = self._sign_misses.get(key, 0) + 1
                if self._sign_misses[key] >= 2:
                    self._confirmed.pop(key, None)
                continue
            if not same_place:
                self._sign_hits[key] = 0
                self._confirmed.pop(key, None)
            self._last_sign[key] = best
            self._sign_misses[key] = 0
            self._sign_hits[key] = self._sign_hits.get(key, 0) + 1
            if self._sign_hits[key] >= 2 or key in self._confirmed:
                self._confirmed[key] = best
        self.active_signs = list(self._confirmed.values())
        self.rule_no_truck_detected = "truck" in self._confirmed
        self.rule_no_left_turn_detected = "left" in self._confirmed
        self.rule_no_parking_detected = "park" in self._confirmed
        self.sign_confirm_count = self._sign_hits["truck"]
        self.max_sign_conf = self._confirmed["truck"].conf if self.rule_no_truck_detected else 0.0

    def _cleanup_stale_tracks(self) -> None:
        """Removes tracks not seen for MAX_TRACK_AGE_FRAMES to bound memory usage."""
        stale_ids = [
            tid
            for tid, hist in self.track_history.items()
            if not hist or (self.frame_idx - hist[-1][0]) > self.MAX_TRACK_AGE_FRAMES
        ]
        for tid in stale_ids:
            self.track_history.pop(tid, None)
            self.stationary_since.pop(tid, None)
            self._instant_speed.pop(tid, None)
            self.smoothed_speeds.pop(tid, None)
            self.overspeed_streaks.pop(tid, None)
            self.wrong_way_streaks.pop(tid, None)
            self.no_truck_streaks.pop(tid, None)
            self.left_turn_streaks.pop(tid, None)

    def _reset_evidence(self, tid):
        for mapping in (self.no_truck_streaks, self.left_turn_streaks,
                        self.overspeed_streaks, self.wrong_way_streaks, self.stationary_since):
            mapping.pop(tid, None)

    def _evaluate_violation(
        self, v: DetectedVehicle, *, in_roi: bool, crossed: bool, congested: bool,
        mean_veh_conf: float, speed_kmh: float, is_calibrated: bool,
    ) -> Tuple[Optional[str], str]:
        """Update consecutive observations and return the highest-priority matching rule."""
        tid = v.track_id
        hist = self.track_history[tid]
        obs_count = len(hist)
        current_ts = hist[-1][5]
        no_truck_active = self.config.enable_no_truck_rule and self.rule_no_truck_detected
        no_left_turn_active = self.config.enable_no_left_turn_rule and self.rule_no_left_turn_detected
        parking_zone = self.config.enable_illegal_parking_rule or self.rule_no_parking_detected

        # Evidence must be continuous and belong to this zone.
        reliable = in_roi and v.conf >= self.config.min_vehicle_conf
        eligible = reliable and mean_veh_conf >= self.config.min_vehicle_conf

        if reliable and v.vehicle_type == "Truck":
            self.no_truck_streaks[tid] = self.no_truck_streaks.get(tid, 0) + 1
        else:
            self.no_truck_streaks.pop(tid, None)

        # Anchor to the first ground contact, so slow creeping cannot accumulate.
        stopped_sec = 0.0
        if reliable and parking_zone and not congested:
            x, y, since = self.stationary_since.setdefault(tid, (v.cx, v.y2, current_ts))
            if np.hypot(v.cx - x, v.y2 - y) > 6:
                self.stationary_since[tid] = (v.cx, v.y2, current_ts)
            else:
                stopped_sec = current_ts - since
        else:
            self.stationary_since.pop(tid, None)

        if not no_left_turn_active:
            self.left_turn_streaks.pop(tid, None)
        if not eligible:
            self._reset_evidence(tid)
            return None, ""
        if tid in self.violation_ids or obs_count < self.config.min_observation_frames:
            return None, ""

        violation_reason: Optional[str] = None
        trigger_detail: str = ""

        # Rule A: Forbidden Truck Sign (P.106a) - requires truck observed >= min_violation_frames & crossing line
        if (
            no_truck_active
            and v.vehicle_type == "Truck"
            and crossed
            and self.no_truck_streaks.get(tid, 0) >= self.config.min_violation_frames
        ):
            violation_reason = "Cam xe tai (P.106a)"
            trigger_detail = (
                f"Quan sat {obs_count} chu ky; cat vach tai frame #{self.frame_idx}; "
                f"Truck conf={mean_veh_conf:.2f}; Sign P.106a conf={self.max_sign_conf:.2f} ({self.sign_confirm_count} lan)"
            )

        # Rule B: Forbidden Left Turn Sign (P.123a / P.137)
        elif in_roi and no_left_turn_active and self._check_turning_left(tid, hist):
            violation_reason = f"Cam re trai ({self._confirmed['left'].sign_code})"
            trigger_detail = (
                f"Quy dao re trai tai giao lo ({self.left_turn_streaks.get(tid, 0)} chu ky); "
                f"Sign {self._confirmed['left'].sign_code}; Veh conf={mean_veh_conf:.2f}"
            )

        # Rule C: Wrong-Way Driving - requires >= min_violation_frames consecutive wrong-way steps
        elif in_roi and self._check_wrong_way(tid, hist):
            violation_reason = "Di nguoc chieu / Lan lan"
            dy_val = hist[-1][2] - hist[0][2]
            trigger_detail = (
                f"Di nguoc chieu {self.wrong_way_streaks.get(tid, 0)} chu ky lien tiep (dy={dy_val}px) "
                f"trong che do {self.config.direction_mode}; Veh conf={mean_veh_conf:.2f}"
            )

        # Rule D: Overspeeding - requires >= min_violation_frames consecutive overspeed steps
        elif (self.config.enable_speed_rule and speed_kmh > self.config.speed_limit_kmh
              and self._instant_speed.get(tid, 0) > self.config.speed_limit_kmh):
            self.overspeed_streaks[tid] = self.overspeed_streaks.get(tid, 0) + 1
            if self.overspeed_streaks[tid] >= self.config.min_violation_frames:
                est_str = "" if is_calibrated else " ~Uoc tinh"
                violation_reason = f"Qua toc do ({speed_kmh:.0f}/{self.config.speed_limit_kmh:.0f} km/h{est_str})"
                trigger_detail = (
                    f"Vuot nguong {self.config.speed_limit_kmh:.0f}km/h trong "
                    f"{self.overspeed_streaks[tid]} chu ky ({speed_kmh:.1f}km/h, "
                    f"calibrated={is_calibrated}); Veh conf={mean_veh_conf:.2f}"
                )

        # This is a demo dwell threshold, not a legal parking duration.
        elif stopped_sec >= self.config.parking_min_seconds:
            violation_reason = "Dung do trai phep"
            zone = self._confirmed["park"].sign_code if self.rule_no_parking_detected else "ROI cau hinh"
            trigger_detail = (
                f"Dung trong {zone} {stopped_sec:.1f}s; dich chuyen <= 6px; "
                f"Veh conf={mean_veh_conf:.2f}"
            )
        else:
            self.overspeed_streaks[tid] = 0

        return violation_reason, trigger_detail

    def process_detections(
        self,
        vehicles: List[DetectedVehicle],
        raw_frame: np.ndarray,
        canvas_frame: np.ndarray,
        frame_time_sec: Optional[float] = None,
    ) -> List[EnrichedVehicle]:
        """
        Processes detections with multi-frame confirmation, Homography speed calibration,
        honest ANPR, and Before/During/After + MP4 clip + SHA-256 audit logging.
        """
        self.new_violations.clear()
        if self.frame_idx % 60 == 0:
            self._cleanup_stale_tracks()
        current_ts = float(frame_time_sec) if frame_time_sec is not None else (self.frame_idx / max(self.fps, 1.0))

        roi_poly = np.array(self.config.roi_polygon, dtype=np.int32)
        line_pts = self.config.counting_line
        l_p1 = (float(line_pts[0][0]), float(line_pts[0][1]))
        l_p2 = (float(line_pts[1][0]), float(line_pts[1][1]))

        enriched_list: List[EnrichedVehicle] = []
        # Different class heads sometimes return the same physical box twice.
        unique = []
        for candidate in sorted(vehicles, key=lambda v: v.conf, reverse=True):
            if any(compute_iou((candidate.x1, candidate.y1, candidate.x2, candidate.y2),
                               (other.x1, other.y1, other.x2, other.y2)) >= 0.88
                   for other in unique):
                continue
            unique.append(candidate)
        vehicles = unique
        inside = [cv2.pointPolygonTest(roi_poly, (float(v.cx), float(v.cy)), False) >= 0
                  for v in vehicles]
        vehicles_in_roi = sum(inside)
        congested = vehicles_in_roi >= self.config.congestion_threshold
        active_speeds: List[float] = []
        seen = {v.track_id for v in vehicles if v.track_id < 7000}
        for tid in self._last_seen - seen:
            self._reset_evidence(tid)
        self._last_seen = seen
        for v, in_roi in zip(vehicles, inside):
            tid = v.track_id
            speed_kmh = 0.0
            is_calibrated = self.config.is_speed_calibrated
            direction_str = ""
            trail_pts: List[Tuple[int, int]] = []

            if tid < 7000:
                if tid not in self.track_history:
                    self.track_history[tid] = deque(maxlen=24)
                hist = self.track_history[tid]

                if hist and not 0 < current_ts - hist[-1][5] <= max(0.5, 3 / self.fps):
                    self._reset_evidence(tid)
                    hist.clear()
                    self.smoothed_speeds.pop(tid, None)
                prev_pt: Optional[Tuple[float, float]] = None
                if len(hist) > 0:
                    prev_pt = (float(hist[-1][1]), float(hist[-1][2]))

                hist.append((self.frame_idx, v.cx, v.cy, v.y2, v.conf, current_ts))
                trail_pts = [(pt[1], pt[2]) for pt in hist]
                obs_count = len(hist)
                mean_veh_conf = float(np.mean([pt[4] for pt in hist]))

                # 1. Estimate speed (km/h) with calibration status
                speed_kmh, is_calibrated = self._estimate_speed_kmh(tid, hist)
                if speed_kmh > 3.0:
                    active_speeds.append(speed_kmh)

                if obs_count >= 2:
                    dy_total = hist[-1][2] - hist[0][2]
                    if dy_total > 4:
                        direction_str = "v"
                    elif dy_total < -4:
                        direction_str = "^"

                # 2. Check Line Crossing (requires >= 2 observations)
                crossed = False
                if prev_pt is not None:
                    curr_pt = (float(v.cx), float(v.cy))
                    crossed = segments_intersect(prev_pt, curr_pt, l_p1, l_p2)

                if crossed and tid not in self.counted_ids:
                    self.counted_ids.add(tid)
                    self.counts[v.vehicle_type] = self.counts.get(v.vehicle_type, 0) + 1

                violation_reason, trigger_detail = self._evaluate_violation(
                    v, in_roi=in_roi, crossed=crossed, congested=congested,
                    mean_veh_conf=mean_veh_conf, speed_kmh=speed_kmh, is_calibrated=is_calibrated,
                )
                if violation_reason is not None:
                    self.violation_ids.add(tid)
                    # Snapshot the trigger before the tracker advances or changes camera.
                    sign_key = {"Cam xe tai (P.106a)": "truck", "Dung do trai phep": "park"}.get(violation_reason)
                    if violation_reason.startswith("Cam re trai"):
                        sign_key = "left"
                    sign = self._confirmed.get(sign_key)
                    job = partial(
                        self._save_violation, copy(self.config), copy(v), tid,
                        raw_frame, canvas_frame, sign.conf if sign else 0.0, mean_veh_conf,
                        is_calibrated, speed_kmh, violation_reason, trigger_detail,
                        self.frame_ring_buffer[0] if self.frame_ring_buffer else canvas_frame,
                        list(self.clip_ring_buffer) + [canvas_frame.copy()], datetime.now(),
                    )
                    if self.submit_evidence is None:
                        rec, self.violation_details[tid] = job()
                        self.new_violations.append(rec)
                    else:
                        self.violation_details[tid] = (violation_reason, "", 0.0, "PENDING", "")
                        self.submit_evidence(job, self.violation_details, tid)

            is_violated = tid in self.violation_ids
            reasons: List[str] = []
            plate_num = ""
            plate_conf = 0.0
            plate_status = "UNREADABLE"
            ver_status = ""
            if is_violated and tid in self.violation_details:
                reason_str, plate_num, plate_conf, plate_status, ver_status = self.violation_details[tid]
                reasons.append(reason_str)

            enriched_list.append(
                EnrichedVehicle(
                    x1=v.x1,
                    y1=v.y1,
                    x2=v.x2,
                    y2=v.y2,
                    cx=v.cx,
                    cy=v.cy,
                    track_id=tid,
                    vehicle_type=v.vehicle_type,
                    conf=v.conf,
                    speed_kmh=speed_kmh,
                    is_speed_calibrated=is_calibrated,
                    direction_label=direction_str,
                    is_violated=is_violated,
                    verification_status=ver_status,
                    violation_reasons=reasons,
                    plate_number=plate_num,
                    plate_conf=plate_conf,
                    plate_status=plate_status,
                    trail=trail_pts,
                )
            )

        frame_copy = canvas_frame.copy()
        self.frame_ring_buffer.append(frame_copy)
        self.clip_ring_buffer.append(frame_copy)
        self.vehicles_in_roi = vehicles_in_roi
        self.traffic_status = (
            "CONGESTED" if vehicles_in_roi >= self.config.congestion_threshold else "NORMAL"
        )
        self.avg_speed_kmh = float(np.mean(active_speeds)) if active_speeds else 0.0
        self.last_enriched_vehicles = enriched_list
        return enriched_list

    def _save_violation(
        self, cfg, v, tid, raw_frame, canvas_frame, sign_conf, mean_veh_conf,
        is_calibrated, speed_kmh, violation_reason, trigger_detail, before_f,
        clip_frames, detected_at,
    ):
        anpr_res = self.anpr.recognize_plate(
            raw_frame=raw_frame,
            box_canvas=(v.x1, v.y1, v.x2, v.y2),
            canvas_size=(canvas_frame.shape[1], canvas_frame.shape[0]),
            cam_key=cfg.cam_key,
            track_id=tid,
            vehicle_type=v.vehicle_type,
            min_plate_conf=cfg.min_plate_conf,
        )

        # Determine verification status based on evidence quality
        is_high_conf = (
            anpr_res.plate_status == "READ"
            and mean_veh_conf >= cfg.min_vehicle_conf
            and violation_reason != "Dung do trai phep"
            and (is_calibrated or "Qua toc do" not in violation_reason)
        )
        ver_status = (
            "TỰ ĐỘNG XÁC NHẬN" if is_high_conf else "CẦN KIỂM TRA THỦ CÔNG"
        )
        ver_code = "AUTO_CONFIRMED" if is_high_conf else "NEEDS_REVIEW"

        details = (
            violation_reason,
            anpr_res.plate_text,
            anpr_res.plate_conf,
            anpr_res.plate_status,
            ver_status,
        )

        ev_path, pl_path, strip_path, clip_path, ev_hash = self.anpr.save_violation_evidence(
            annotated_canvas=canvas_frame,
            anpr_res=anpr_res,
            cam_key=cfg.cam_key,
            track_id=tid,
            vehicle_type=v.vehicle_type,
            speed_kmh=speed_kmh,
            is_speed_calibrated=is_calibrated,
            violation_label=violation_reason,
            verification_status=ver_code,
            trigger_reason=trigger_detail,
            box_canvas=(v.x1, v.y1, v.x2, v.y2),
            before_frame=before_f,
            after_frame=canvas_frame,
            clip_frames=clip_frames,
            detected_at=detected_at,
            clip_fps=max(8.0, self.fps / 3.0),
        )

        cfg_snap = json.dumps(
            {
                "cam": cfg.cam_key,
                "speed_limit": cfg.speed_limit_kmh,
                "calibrated": is_calibrated,
                "direction_mode": cfg.direction_mode,
                "min_obs": cfg.min_observation_frames,
            },
            ensure_ascii=False,
        )

        rec = self.db.insert_violation(
            camera_id=f"CAM {cfg.cam_key}",
            track_id=tid,
            vehicle_type=v.vehicle_type,
            plate_number=anpr_res.plate_text,
            plate_conf=anpr_res.plate_conf,
            plate_status=anpr_res.plate_status,
            vehicle_conf=mean_veh_conf,
            sign_conf=sign_conf,
            speed_kmh=speed_kmh,
            is_speed_calibrated=is_calibrated,
            violation_type=violation_reason,
            verification_status=ver_status,
            trigger_reason=trigger_detail,
            model_version=MODEL_VERSION_TAG,
            config_snapshot=cfg_snap,
            image_path=ev_path,
            plate_crop_path=pl_path,
            timeline_path=strip_path,
            clip_path=clip_path,
            evidence_hash=ev_hash,
            detected_at=detected_at,
        )

        logger.info(
            f"[VIOLATION] {rec.camera_id} | {v.vehicle_type} #{tid} | "
            f"Plate: {anpr_res.plate_text} ({anpr_res.plate_status}, conf={anpr_res.plate_conf:.2f}) | "
            f"Status: {ver_status} | Reason: {trigger_detail}"
        )
        return rec, details

    def extrapolate_skipped_frame(self) -> None:
        """
        Nội suy mượt mà vị trí bounding box của các phương tiện trên các khung hình
        không chạy AI hoặc đang chờ AI nền, giúp loại bỏ hoàn toàn hiện tượng giật/đứng hình hộp xe.
        """
        for v in self.last_enriched_vehicles:
            hist = self.track_history.get(v.track_id)
            if hist and len(hist) >= 2:
                dx_step = hist[-1][1] - hist[-2][1]
                dy_step = hist[-1][2] - hist[-2][2]
                df_step = max(1, hist[-1][0] - hist[-2][0])
                dx = int(round(dx_step / df_step))
                dy = int(round(dy_step / df_step))
                dx = max(-25, min(25, dx))
                dy = max(-25, min(25, dy))
                v.x1 += dx
                v.x2 += dx
                v.y1 += dy
                v.y2 += dy
                v.cx += dx
                v.cy += dy
                if v.trail:
                    v.trail.append((v.cx, v.cy))
                    if len(v.trail) > 24:
                        v.trail.pop(0)
