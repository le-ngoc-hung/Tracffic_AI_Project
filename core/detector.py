import os

# Ensure Ultralytics writes cache/settings locally instead of Roaming AppData
os.environ.setdefault("YOLO_CONFIG_DIR", os.path.abspath("models"))

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np
from ultralytics import YOLO


@dataclass
class DetectedVehicle:
    """Represents a single tracked or supplemental detected vehicle."""
    x1: int
    y1: int
    x2: int
    y2: int
    cx: int
    cy: int
    track_id: int
    vehicle_type: str
    conf: float = 0.0


@dataclass
class DetectedSign:
    """Represents a detected Vietnamese traffic sign."""
    x1: int
    y1: int
    x2: int
    y2: int
    sign_code: str
    conf: float


def compute_iou(boxA: Tuple[int, int, int, int], boxB: Tuple[int, int, int, int]) -> float:
    """Computes Intersection over Union (IoU) between two bounding boxes."""
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    inter_area = max(0, xB - xA) * max(0, yB - yA)
    if inter_area == 0:
        return 0.0
    areaA = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    areaB = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    return inter_area / float(areaA + areaB - inter_area)


class UnifiedTrafficDetector:
    """
    Multi-model AI inference engine combining:
    1. YOLOv8s (COCO international vehicles: Car, Motorbike, Bus, Truck) + ByteTrack
    2. Custom VN Vehicle Model (models/vehicle_model.pt) for distant/dense motorbikes
    3. Custom VN Traffic Sign Model (models/sign_model.pt) for traffic rules (P.106a, P.102, P.127...)
    """

    COCO_MAP: Dict[int, str] = {
        2: "Car",
        3: "Motorbike",
        5: "Bus",
        7: "Truck",
    }

    @staticmethod
    def _resolve_accelerated_model(pt_path: str) -> str:
        """Auto-selects TensorRT (.engine) or ONNX (.onnx) beside .pt when available and runtime is installed."""
        stem, _ = os.path.splitext(pt_path)
        has_onnx = False
        try:
            import onnxruntime
            has_onnx = True
        except ImportError:
            pass

        import torch
        is_cuda = torch.cuda.is_available()

        for ext in (".engine", ".onnx"):
            if ext == ".engine" and not is_cuda:
                continue
            if ext == ".onnx":
                if not has_onnx:
                    continue
                # On CPU without CUDA, yolov8n.pt with PyTorch runs ~30x faster than yolov8n.onnx
                if not is_cuda and "yolov8n" in stem.lower():
                    continue
            candidate = f"{stem}{ext}"
            if os.path.exists(candidate):
                return candidate
        return pt_path

    def __init__(
        self,
        base_model_path: str = "yolov8s.pt",
        vn_model_path: str = "models/vehicle_model.pt",
        sign_model_path: str = "models/sign_model.pt",
        prefer_accelerated: bool = True,
    ):
        print("[AI Core] Đang nạp hệ thống mô hình AI đa năng...")
        b_path = self._resolve_accelerated_model(base_model_path) if prefer_accelerated else base_model_path
        v_path = self._resolve_accelerated_model(vn_model_path) if prefer_accelerated else vn_model_path
        s_path = self._resolve_accelerated_model(sign_model_path) if prefer_accelerated else sign_model_path
        self.base_model = YOLO(b_path)
        self.vn_model = YOLO(v_path)
        self.sign_model = YOLO(s_path)
        self._vehicle_predictor = None
        if (str(b_path).endswith(".onnx") and str(v_path).endswith(".onnx")
                and os.getenv("TRAFFIC_INTEL_GPU", "1") != "0"):
            try:
                import torch
                from core.intel_inference import IntelPredictor, ov
                if not torch.cuda.is_available() and "GPU" in ov.Core().available_devices:
                    self._vehicle_predictor = IntelPredictor
            except (ImportError, AttributeError, RuntimeError, OSError) as exc:
                print(f"[AI Core] Using default runtime: {exc}")
        self._sign_predictor = self._vehicle_predictor if str(s_path).endswith(".onnx") else None
        self.backend_summary = f"base={os.path.basename(b_path)}, vn={os.path.basename(v_path)}, sign={os.path.basename(s_path)}"
        print(f"[AI Core] Đã nạp thành công 3 mô hình ({self.backend_summary})!")

    def reset_tracker(self) -> None:
        """Resets ByteTrack state when switching between cameras."""
        if hasattr(self.base_model, "predictor") and self.base_model.predictor is not None:
            if hasattr(self.base_model.predictor, "trackers"):
                for tracker in self.base_model.predictor.trackers:
                    tracker.reset()

    def detect_signs(
        self, frame: np.ndarray, conf: float = 0.18, raw_frame: Optional[np.ndarray] = None
    ) -> List[DetectedSign]:
        """Scans frame for Vietnamese traffic signs with supplemental high-res patch scan for sidewalk signs."""
        results = self.sign_model.predict(frame, conf=conf, verbose=False, predictor=self._sign_predictor)
        signs: List[DetectedSign] = []
        if results:
            for box in results[0].boxes:
                cls_idx = int(box.cls[0])
                sign_code = str(results[0].names[cls_idx])
                sx1, sy1, sx2, sy2 = map(int, box.xyxy[0])
                s_conf = float(box.conf[0])
                signs.append(DetectedSign(sx1, sy1, sx2, sy2, sign_code, s_conf))

        # Supplemental scan on high-resolution sidewalk regions (bottom-right / side quadrant)
        # to ensure small roadside signs (like P.123a / P.103c / P.106a) are never lost during downscaling
        src_for_patch = raw_frame if raw_frame is not None else frame
        if src_for_patch is not None and src_for_patch.shape[0] >= 360 and src_for_patch.shape[1] >= 480:
            sh, sw = src_for_patch.shape[:2]
            ch, cw = frame.shape[:2]
            # Scan sidewalk pole zone (y: 25% - 95%, x: 60% - 100%)
            y_start, y_end = int(sh * 0.25), int(sh * 0.95)
            x_start, x_end = int(sw * 0.60), sw
            patch = src_for_patch[y_start:y_end, x_start:x_end]
            patch_res = self.sign_model.predict(patch, conf=max(0.12, conf * 0.7), verbose=False,
                                                predictor=self._sign_predictor)
            if patch_res:
                for pbox in patch_res[0].boxes:
                    p_cls = int(pbox.cls[0])
                    p_code = str(patch_res[0].names[p_cls])
                    p_conf = float(pbox.conf[0])
                    px1, py1, px2, py2 = map(int, pbox.xyxy[0])
                    # Map to canvas coordinates
                    raw_x1 = x_start + px1
                    raw_y1 = y_start + py1
                    raw_x2 = x_start + px2
                    raw_y2 = y_start + py2
                    cx1 = int(raw_x1 * cw / sw)
                    cy1 = int(raw_y1 * ch / sh)
                    cx2 = int(raw_x2 * cw / sw)
                    cy2 = int(raw_y2 * ch / sh)

                    # Deduplicate with canvas detections
                    is_dup = any(
                        compute_iou((cx1, cy1, cx2, cy2), (s.x1, s.y1, s.x2, s.y2)) > 0.35
                        for s in signs
                    )
                    if not is_dup:
                        signs.append(DetectedSign(cx1, cy1, cx2, cy2, p_code, p_conf))

        return signs

    def detect_and_track_vehicles(self, frame: np.ndarray) -> List[DetectedVehicle]:
        """
        Runs primary ByteTrack tracking with base_model and supplements distant
        motorbikes using vn_model with IoU deduplication.
        """
        results = self.base_model.track(
            frame,
            predictor=self._vehicle_predictor,
            persist=True,
            tracker="bytetrack.yaml",
            classes=[2, 3, 5, 7],
            conf=0.22,
            imgsz=640,
            iou=0.45,
            verbose=False,
        )

        vehicles: List[DetectedVehicle] = []
        base_boxes: List[Tuple[int, int, int, int]] = []

        if results and results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy().astype(int)
            track_ids = results[0].boxes.id.cpu().numpy().astype(int)
            cls_ids = results[0].boxes.cls.cpu().numpy().astype(int)
            confs = results[0].boxes.conf.cpu().numpy().astype(float)

            for box, track_id, cls_id, conf in zip(boxes, track_ids, cls_ids, confs):
                x1, y1, x2, y2 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
                cx = int((x1 + x2) / 2)
                cy = int((y1 + y2) / 2)
                v_type = self.COCO_MAP.get(int(cls_id), "Car")
                base_boxes.append((x1, y1, x2, y2))
                vehicles.append(
                    DetectedVehicle(x1, y1, x2, y2, cx, cy, int(track_id), v_type, float(conf))
                )

        # Supplemental scan for small/distant motorbikes using VN model
        vn_res = self.vn_model.predict(frame, conf=0.15, imgsz=640, verbose=False,
                                       predictor=self._vehicle_predictor)
        extra_id_counter = 7000

        if vn_res:
            for vbox in vn_res[0].boxes:
                v_cls = int(vbox.cls[0])
                v_raw_name = str(self.vn_model.names[v_cls]).lower()
                vx1, vy1, vx2, vy2 = map(int, vbox.xyxy[0])
                v_conf = float(vbox.conf[0])

                if "motor" in v_raw_name or "xe" in v_raw_name or v_cls == 6:
                    is_duplicate = any(
                        compute_iou((vx1, vy1, vx2, vy2), b) > 0.20 for b in base_boxes
                    )
                    if not is_duplicate:
                        extra_id_counter += 1
                        cx = int((vx1 + vx2) / 2)
                        cy = int((vy1 + vy2) / 2)
                        vehicles.append(
                            DetectedVehicle(
                                vx1, vy1, vx2, vy2, cx, cy, extra_id_counter, "Motorbike", v_conf
                            )
                        )

        return vehicles
