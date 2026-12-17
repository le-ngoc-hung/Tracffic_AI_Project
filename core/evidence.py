"""Write evidence images, timeline strips and video clips for a violation."""
import hashlib
import os
from dataclasses import dataclass
from datetime import datetime
from typing import List, Optional, Tuple

import cv2
import numpy as np

from core.logger import get_app_logger

logger = get_app_logger("ANPR")


@dataclass
class ANPRResult:
    """Structured result from the ANPR pipeline without any synthetic fallback."""
    plate_text: str            # Actual OCR string or "KHÔNG ĐỌC ĐƯỢC"
    plate_conf: float          # Confidence in [0.0, 1.0]
    plate_status: str          # "READ" | "LOW_CONFIDENCE" | "UNREADABLE"
    vehicle_crop: np.ndarray   # High-res crop of the vehicle
    plate_crop: np.ndarray     # High-res crop of the plate region with OCR status strip


class EvidenceWriter:
    """Persist the files produced from one ANPR result."""

    def __init__(self, output_dir: str):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    @staticmethod
    def compute_file_sha256(file_path: str) -> str:
        if not file_path or not os.path.exists(file_path):
            return ""
        h = hashlib.sha256()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()

    def save_violation_evidence(
        self,
        annotated_canvas: np.ndarray,
        anpr_res: ANPRResult,
        cam_key: str,
        track_id: int,
        vehicle_type: str,
        speed_kmh: float,
        is_speed_calibrated: bool,
        violation_label: str,
        verification_status: str,
        trigger_reason: str,
        box_canvas: Tuple[int, int, int, int],
        before_frame: Optional[np.ndarray] = None,
        after_frame: Optional[np.ndarray] = None,
        clip_frames: Optional[List[np.ndarray]] = None,
        clip_fps: float = 12.0,
        detected_at: Optional[datetime] = None,
    ) -> Tuple[str, str, str, str, str]:
        """
        Saves:
        1. Composite Violation Report image (Scene + HD crop + ANPR crop + Audit metadata)
        2. Cropped plate image
        3. Before/During/After 3-stage progression strip image
        4. Short MP4 evidence clip (when clip_frames is available)
        5. Computes SHA-256 integrity hash of the saved report image
        Returns (evidence_path, plate_path, strip_path, clip_path, evidence_hash).
        """
        detected_at = detected_at or datetime.now()
        time_str = detected_at.strftime("%Y%m%d_%H%M%S")
        display_time = detected_at.strftime("%Y-%m-%d %H:%M:%S")
        base_name = f"cam{cam_key}_{vehicle_type.lower()}_id{track_id}_{time_str}"

        evidence_path = os.path.join(self.output_dir, f"{base_name}.jpg")
        plate_path = os.path.join(self.output_dir, f"{base_name}_plate.jpg")
        strip_path = os.path.join(self.output_dir, f"{base_name}_timeline.jpg")
        clip_path = ""

        # Export short MP4 evidence clip if buffered frames exist
        if clip_frames and len(clip_frames) >= 2:
            candidate_clip = os.path.join(self.output_dir, f"{base_name}_clip.mp4")
            try:
                ch, cw = clip_frames[0].shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(candidate_clip, fourcc, max(4.0, min(clip_fps, 30.0)), (cw, ch))
                if writer.isOpened():
                    for cf in clip_frames:
                        if cf.shape[0] != ch or cf.shape[1] != cw:
                            cf = cv2.resize(cf, (cw, ch))
                        writer.write(cf)
                    writer.release()
                    clip_path = candidate_clip
                else:
                    writer.release()
            except Exception as exc:
                logger.warning("Không thể xuất video clip bằng chứng: %s", exc)

        scene = annotated_canvas.copy()
        x1, y1, x2, y2 = box_canvas
        cv2.rectangle(scene, (x1, y1), (x2, y2), (0, 0, 255), 3)

        ascii_plate = "UNREADABLE" if anpr_res.plate_status == "UNREADABLE" else anpr_res.plate_text
        speed_tag = f"{speed_kmh:.0f}km/h" if is_speed_calibrated else f"~{speed_kmh:.0f}km/h(Est)"
        cv2.putText(
            scene,
            f"VIOLATION #{track_id} | {ascii_plate} | {speed_tag}",
            (max(10, x1), max(25, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.54,
            (0, 0, 255),
            2,
        )

        # Build composite report (854 + 346 = 1200 x 480)
        sh, sw = scene.shape[:2]
        panel_w = 346
        composite = np.full((sh, sw + panel_w, 3), (24, 26, 34), dtype=np.uint8)
        composite[:, :sw] = scene

        header_color = (20, 110, 40) if verification_status == "AUTO_CONFIRMED" else (20, 75, 175)
        cv2.rectangle(composite, (sw, 0), (sw + panel_w, 42), header_color, -1)
        cv2.putText(
            composite,
            f"HO SO VI PHAM ({verification_status})",
            (sw + 12, 27),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (255, 255, 255),
            2,
        )

        # Vehicle crop thumbnail (316 x 150)
        veh_thumb = cv2.resize(anpr_res.vehicle_crop, (316, 150), interpolation=cv2.INTER_AREA)
        composite[52 : 52 + 150, sw + 15 : sw + 15 + 316] = veh_thumb
        cv2.rectangle(composite, (sw + 15, 52), (sw + 331, 202), (100, 180, 255), 1)

        # License Plate crop thumbnail (220 x 72)
        plate_thumb = cv2.resize(anpr_res.plate_crop, (220, 72), interpolation=cv2.INTER_LANCZOS4)
        px_offset = sw + 63
        composite[214 : 214 + 72, px_offset : px_offset + 220] = plate_thumb
        cv2.rectangle(composite, (px_offset, 214), (px_offset + 220, 286), (0, 255, 255), 2)

        # Audit metadata lines
        plate_line = (
            "Bien so: KHONG DOC DUOC (Can KT thu cong)"
            if anpr_res.plate_status == "UNREADABLE"
            else f"Bien so: {anpr_res.plate_text} (Conf: {anpr_res.plate_conf*100:.0f}%)"
        )
        speed_line = (
            f"Toc do: {speed_kmh:.1f} km/h (Da hieu chuan)"
            if is_speed_calibrated
            else f"Toc do: ~{speed_kmh:.1f} km/h (Uoc tinh)"
        )
        info_lines = [
            (plate_line, (0, 255, 255) if anpr_res.plate_status == "READ" else (120, 180, 255), 0.46, 1),
            (f"Vi pham: {violation_label}", (80, 120, 255), 0.46, 1),
            (f"Trang thai: {verification_status}", (120, 255, 120) if verification_status == "AUTO_CONFIRMED" else (0, 210, 255), 0.45, 1),
            (f"Phuong tien: {vehicle_type} (Track #{track_id})", (230, 230, 230), 0.44, 1),
            (speed_line, (200, 230, 200), 0.44, 1),
            (f"Ly do: {trigger_reason[:44]}", (180, 180, 195), 0.40, 1),
            (f"Cam {cam_key} | {display_time}", (150, 150, 165), 0.40, 1),
        ]

        y_txt = 310
        for text, color, scale, thickness in info_lines:
            cv2.putText(
                composite, text, (sw + 14, y_txt), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA
            )
            y_txt += 23

        cv2.imwrite(evidence_path, composite)
        cv2.imwrite(plate_path, plate_thumb)
        evidence_hash = self.compute_file_sha256(evidence_path)

        # Save 3-frame Before / During / After timeline strip
        f_before = before_frame if before_frame is not None else annotated_canvas
        f_after = after_frame if after_frame is not None else scene
        t1 = cv2.resize(f_before, (380, 214))
        t2 = cv2.resize(scene, (380, 214))
        t3 = cv2.resize(f_after, (380, 214))
        for img_t, title in ((t1, "1. TRUOC SU KIEN (BEFORE)"), (t2, "2. THOI DIEM VI PHAM (EVENT)"), (t3, "3. SAU SU KIEN (AFTER)")):
            cv2.rectangle(img_t, (0, 0), (380, 26), (20, 20, 25), -1)
            cv2.putText(img_t, title, (10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 255), 1, cv2.LINE_AA)
        timeline_strip = np.hstack([t1, t2, t3])
        cv2.imwrite(strip_path, timeline_strip)

        return evidence_path, plate_path, strip_path, clip_path, evidence_hash
