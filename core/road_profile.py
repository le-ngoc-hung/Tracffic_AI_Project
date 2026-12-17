import os
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np

from core.logger import get_app_logger

logger = get_app_logger("TrackerAnalytics")


def auto_detect_road_profile(video_source: str, max_frames: int = 45) -> Dict[str, Any]:
    """
    Phân tích tự động luồng giao thông và xác định vạch phân làn / chiều di chuyển của đường:
    1. Đọc và theo dõi phương tiện qua max_frames khung hình.
    2. Phân tích vector vận tốc (dx, dy) và cụm tọa độ x của các luồng xe.
    3. Trả về cấu hình tối ưu: direction_mode ("UP" | "DOWN" | "URBAN_2WAY" | "HIGHWAY_2WAY" | "ANY")
       và divider_line tương ứng.
    """
    from ultralytics import YOLO

    cap = cv2.VideoCapture(video_source)
    if not cap.isOpened():
        return {
            "direction_mode": "ANY",
            "divider_line": [[427, 150], [427, 470]],
            "confidence": 0.0,
            "reason": "Không thể mở nguồn video",
        }

    model_path = "models/vehicle_model.pt" if os.path.exists("models/vehicle_model.pt") else "yolov8s.pt"
    try:
        model = YOLO(model_path)
    except Exception as e:
        cap.release()
        return {
            "direction_mode": "ANY",
            "divider_line": [[427, 150], [427, 470]],
            "confidence": 0.0,
            "reason": f"Lỗi nạp model: {e}",
        }

    tracks: Dict[int, List[Tuple[float, float]]] = {}
    f = 0
    while f < max_frames:
        ret, frame = cap.read()
        if not ret or frame is None:
            break
        frame = cv2.resize(frame, (854, 480))
        results = model.track(frame, persist=True, conf=0.35, verbose=False)
        if results and results[0].boxes and results[0].boxes.id is not None:
            ids = results[0].boxes.id.cpu().numpy().astype(int)
            boxes = results[0].boxes.xyxy.cpu().numpy()
            for tid, box in zip(ids, boxes):
                cx = float((box[0] + box[2]) / 2.0)
                cy = float((box[1] + box[3]) / 2.0)
                if tid not in tracks:
                    tracks[tid] = []
                tracks[tid].append((cx, cy))
        f += 1
    cap.release()

    up_xs: List[float] = []
    down_xs: List[float] = []

    for tid, pts in tracks.items():
        if len(pts) >= 5:
            dy = pts[-1][1] - pts[0][1]
            dx = pts[-1][0] - pts[0][0]
            mean_x = float(np.mean([p[0] for p in pts]))
            if abs(dy) >= 12.0 and abs(dy) >= abs(dx) * 0.50:
                if dy < -12.0:
                    up_xs.append(mean_x)
                elif dy > 12.0:
                    down_xs.append(mean_x)

    n_up = len(up_xs)
    n_down = len(down_xs)
    total = n_up + n_down

    if total == 0:
        return {
            "direction_mode": "ANY",
            "divider_line": [[427, 150], [427, 470]],
            "confidence": 0.5,
            "reason": "Không đủ phương tiện di chuyển trong mẫu để xác định",
        }

    if n_up >= total * 0.80:
        return {
            "direction_mode": "UP",
            "divider_line": [[310, 160], [180, 470]],
            "confidence": round(n_up / total, 2),
            "reason": f"Phát hiện {n_up}/{total} ({n_up*100//total}%) phương tiện di chuyển theo chiều đi LÊN (Xa camera)",
        }

    if n_down >= total * 0.80:
        return {
            "direction_mode": "DOWN",
            "divider_line": [[427, 150], [427, 470]],
            "confidence": round(n_down / total, 2),
            "reason": f"Phát hiện {n_down}/{total} ({n_down*100//total}%) phương tiện di chuyển theo chiều đi XUỐNG (Về phía camera)",
        }

    mean_up_x = float(np.mean(up_xs))
    mean_down_x = float(np.mean(down_xs))
    div_x = int(np.clip((mean_up_x + mean_down_x) / 2.0, 150, 700))

    if mean_up_x > mean_down_x:
        return {
            "direction_mode": "URBAN_2WAY",
            "divider_line": [[div_x, 150], [div_x, 470]],
            "confidence": 0.85,
            "reason": f"Đường đô thị 2 chiều (Làn trái xuống: x~{mean_down_x:.0f}, Làn phải lên: x~{mean_up_x:.0f})",
        }
    else:
        return {
            "direction_mode": "HIGHWAY_2WAY",
            "divider_line": [[div_x, 150], [div_x, 470]],
            "confidence": 0.85,
            "reason": f"Đường cao tốc 2 chiều (Làn trái lên: x~{mean_up_x:.0f}, Làn phải xuống: x~{mean_down_x:.0f})",
        }
