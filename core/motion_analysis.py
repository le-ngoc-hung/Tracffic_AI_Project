from typing import Deque, Dict, Tuple

import cv2
import numpy as np

from core.config_manager import CameraConfig
from core.logger import get_app_logger

logger = get_app_logger("TrackerAnalytics")


class MotionAnalysisMixin:
    """Evaluate motion using the active camera and the engine's per-track history."""

    config: CameraConfig
    fps: float
    smoothed_speeds: Dict[int, float]
    _instant_speed: Dict[int, float]
    wrong_way_streaks: Dict[int, int]
    left_turn_streaks: Dict[int, int]

    def _update_homography(self) -> None:
        """Computes 3x3 Homography matrix from 4 road calibration points to real-world meters."""
        self._homography_matrix = None
        if len(self.config.calibration_quad) == 4:
            try:
                src = np.array(self.config.calibration_quad, dtype=np.float32)
                w_m = float(max(2.0, self.config.real_world_width_m))
                l_m = float(max(5.0, self.config.real_world_length_m))
                dst = np.array(
                    [[0.0, 0.0], [w_m, 0.0], [w_m, l_m], [0.0, l_m]], dtype=np.float32
                )
                self._homography_matrix = cv2.getPerspectiveTransform(src, dst)
            except Exception as e:
                logger.warning(f"Không thể tính ma trận Homography: {e}")

    def _estimate_speed_kmh(
        self, track_id: int, history: Deque[Tuple[int, int, int, int, float, float]]
    ) -> Tuple[float, bool]:
        """
        Computes vehicle speed in km/h using real frame timestamps (supports variable FPS RTSP).
        Uses preset road geometry even before verification. Falls back to a
        perspective-compensated pixel approximation.
        """
        self._instant_speed[track_id] = 0.0
        if len(history) < 2:
            return 0.0, self.config.is_speed_calibrated

        p_now = history[-1]
        t_now = float(p_now[5]) if len(p_now) > 5 else (int(p_now[0]) / max(self.fps, 1.0))

        # Look back for an observation point with stable temporal baseline (0.30s - 0.70s)
        p_old = None
        for i in range(len(history) - 2, -1, -1):
            cand = history[i]
            t_cand = float(cand[5]) if len(cand) > 5 else (int(cand[0]) / max(self.fps, 1.0))
            if (t_now - t_cand) >= 0.30:
                p_old = cand
                break

        if p_old is None:
            # Fall back to oldest available point if baseline is at least 0.18s
            cand = history[0]
            t_cand = float(cand[5]) if len(cand) > 5 else (int(cand[0]) / max(self.fps, 1.0))
            if (t_now - t_cand) >= 0.18:
                p_old = cand
            else:
                # Still warming up history - return previous smoothed speed
                return self.smoothed_speeds.get(track_id, 0.0), self.config.is_speed_calibrated

        f_old, x_old, by_old = int(p_old[0]), int(p_old[1]), int(p_old[3])
        f_now, x_now, by_now = int(p_now[0]), int(p_now[1]), int(p_now[3])
        t_old = float(p_old[5]) if len(p_old) > 5 else (f_old / max(self.fps, 1.0))
        df = f_now - f_old
        if df <= 0:
            return self.smoothed_speeds.get(track_id, 0.0), self.config.is_speed_calibrated

        dt = t_now - t_old if t_now > t_old else df / self.fps
        if dt < 0.06:
            return self.smoothed_speeds.get(track_id, 0.0), self.config.is_speed_calibrated

        pixel_move = float(np.hypot(x_now - x_old, by_now - by_old))
        if pixel_move / max(df, 1) < 0.28:
            # Stationary vehicle
            prev = self.smoothed_speeds.get(track_id, 0.0)
            smoothed = 0.5 * prev
            self.smoothed_speeds[track_id] = smoothed
            return smoothed, False

        meters = 0.0
        used_homography = False

        if self._homography_matrix is not None and all(
            cv2.pointPolygonTest(np.asarray(self.config.calibration_quad, np.float32), point, False) >= 0
            for point in ((x_old, by_old), (x_now, by_now))
        ):
            pts = np.array([[[float(x_old), float(by_old)], [float(x_now), float(by_now)]]], dtype=np.float32)
            projected = cv2.perspectiveTransform(pts, self._homography_matrix)[0]
            hm_dist = float(np.hypot(projected[1][0] - projected[0][0], projected[1][1] - projected[0][1]))
            # Guard against extreme vanishing-point distortion outside the road quad
            if 0.05 <= hm_dist <= 60.0:
                meters = hm_dist
                used_homography = True

        if not used_homography:
            dx = float(x_now - x_old)
            dy = float(by_now - by_old)
            mean_y = max(140.0, min(460.0, (by_old + by_now) / 2.0))
            perspective_factor = 1.0 + 0.65 * ((460.0 - mean_y) / 320.0)
            pixel_dist = np.hypot(dx * 0.75, dy * perspective_factor)
            meters = pixel_dist * self.config.meters_per_pixel

        raw_kmh = (meters / dt) * 3.6
        raw_kmh = float(np.clip(raw_kmh, 0.0, 120.0))
        # A single jump (e.g. an occlusion) can affect several overlapping
        # speed windows. Require distributed motion before using one as evidence.
        window = [p for p in history if p[0] >= f_old]
        steps = np.diff([(p[1], p[3]) for p in window], axis=0)
        if len(steps) >= 2 and np.linalg.norm(steps, axis=1).max() <= 0.75 * pixel_move:
            self._instant_speed[track_id] = raw_kmh
        prev_speed = self.smoothed_speeds.get(track_id, raw_kmh)
        # Smooth EMA (75% history, 25% instant) for jitter-free real-time readout
        smoothed = 0.75 * prev_speed + 0.25 * raw_kmh
        self.smoothed_speeds[track_id] = smoothed
        return smoothed, (self.config.is_speed_calibrated and used_homography)

    def _get_divider_x_at_y(self, y: int) -> float:
        div = self.config.divider_line
        if len(div) < 2:
            return 427.0
        (x1, y1), (x2, y2) = div[0], div[1]
        if abs(y2 - y1) < 1:
            return float(x1)
        t = (y - y1) / float(y2 - y1)
        return x1 + t * (x2 - x1)

    def _get_divider_side_and_dist(self, x: float, y: float) -> Tuple[float, float]:
        """
        Calculates horizontal offset (dx) and perpendicular distance from (x, y)
        to the directed lane divider line P1 -> P2.
        Returns:
            delta_x: x - line_x(y) (positive = right of line, negative = left of line)
            perp_dist: signed perpendicular distance to line
        """
        div = self.config.divider_line
        if len(div) < 2:
            return (x - 427.0), (x - 427.0)
        (x1, y1), (x2, y2) = div[0], div[1]
        if y1 > y2:
            (x1, y1), (x2, y2) = (x2, y2), (x1, y1)

        line_len = float(np.hypot(x2 - x1, y2 - y1))
        if line_len < 1.0:
            return (x - float(x1)), (x - float(x1))

        if abs(y2 - y1) < 1.0:
            line_x = float(x1)
        else:
            t = (y - y1) / float(y2 - y1)
            line_x = x1 + t * (x2 - x1)

        delta_x = x - line_x
        cross = (x2 - x1) * (y - y1) - (y2 - y1) * (x - x1)
        perp_dist = cross / line_len
        return delta_x, perp_dist

    def _check_wrong_way(
        self, track_id: int, history: Deque[Tuple[int, int, int, int, float, float]]
    ) -> bool:
        """
        Thuật toán chuẩn xác định phương tiện Đi Ngược Chiều / Lấn Làn (Wrong-Way Driving):
        1. Yêu cầu chuyển động thực: Vận tốc >= 6.0 km/h, quãng đường dịch chuyển >= 18px.
           Loại trừ 100% xe dừng chờ đèn đỏ, xe đỗ hoặc rung lắc bounding box.
        2. Vector hướng di chuyển (dx, dy): Phải chủ yếu di chuyển dọc theo chiều đường,
           loại trừ xe rẽ ngang qua đường hoặc sang đường.
        3. Phân làn chính xác theo vạch phân làn có hướng với dải đệm an toàn (margin = 18px).
        4. Kiểm tra đúng luật giao thông theo từng mode (UP, DOWN, URBAN_2WAY, HIGHWAY_2WAY, ANY).
        5. Xác nhận qua chuỗi streak >= min_violation_frames liên tiếp.
        """
        if not self.config.enable_wrong_way_rule or len(history) < max(4, self.config.min_observation_frames):
            return False

        mode = getattr(self.config, "direction_mode", "ANY")
        if mode == "ANY":
            return False

        # 1. Kiểm tra vận tốc và quãng đường dịch chuyển
        cur_speed = self.smoothed_speeds.get(track_id, 0.0)
        x_old, y_old = float(history[0][1]), float(history[0][2])
        x_now, y_now = float(history[-1][1]), float(history[-1][2])
        dx = x_now - x_old
        dy = y_now - y_old
        total_disp = float(np.hypot(dx, dy))

        # Phải đang chuyển động thực sự (quãng đường >= 22px và vận tốc >= 6.5 km/h nếu đã có vận tốc)
        if total_disp < 22.0 or (cur_speed > 0 and cur_speed < 6.5):
            self.wrong_way_streaks[track_id] = 0
            return False

        # Phải di chuyển chủ đạo dọc theo trục đường (|dy| >= 20px và |dy| >= |dx| * 1.10)
        # Loại trừ hoàn toàn xe cắt ngang ngã tư, xe chuyển hướng hoặc tạt đầu
        if abs(dy) < 20.0 or abs(dy) < abs(dx) * 1.10:
            self.wrong_way_streaks[track_id] = 0
            return False

        # 2. Vị trí so với vạch phân làn (nếu là đường 2 chiều)
        if mode in ("URBAN_2WAY", "HIGHWAY_2WAY"):
            # Do not extrapolate a lane boundary across an unmarked intersection.
            top, bottom = sorted(pt[1] for pt in self.config.divider_line[:2])
            if not (top <= y_now <= bottom and top <= y_old <= bottom):
                self.wrong_way_streaks[track_id] = 0
                return False
        delta_x, _ = self._get_divider_side_and_dist(x_now, y_now)
        margin = 18.0  # Dải đệm an toàn quanh vạch phân làn (pixel)

        is_wrong = False
        if mode == "DOWN":
            # Một chiều đi xuống (về phía camera, dy > 0): xe đi lên (dy < -18) là ngược chiều
            is_wrong = (dy < -18.0)
        elif mode == "UP":
            # Một chiều đi lên (xa camera, dy < 0): xe đi xuống (dy > 18) là ngược chiều
            is_wrong = (dy > 18.0)
        elif mode == "URBAN_2WAY":
            # Đô thị 2 làn: Phải Lên (dy < 0) / Trái Xuống (dy > 0)
            # Chỉ xét trong phạm vi lòng đường xe chạy (loại trừ vỉa hè / ngõ ngách bên rìa)
            if margin < delta_x < 420.0 and x_now < 680.0:
                # Ở làn bên PHẢI: Được đi LÊN (dy < 0). Đi XUỐNG là ngược chiều
                is_wrong = (dy > 18.0)
            elif -350.0 < delta_x < -margin and x_now > 25.0:
                # Ở làn bên TRÁI: Được đi XUỐNG (dy > 0). Đi LÊN là ngược chiều
                is_wrong = (dy < -18.0)
            else:
                # Trong dải đệm ranh giới vạch hoặc ngoài lòng đường: không bắt lỗi ngược chiều
                is_wrong = False
        elif mode == "HIGHWAY_2WAY":
            # Cao tốc: Trái Lên (dy < 0) / Phải Xuống (dy > 0)
            if delta_x < -margin and x_now > 25.0:
                # Ở làn bên TRÁI: Được đi LÊN. Đi XUỐNG là ngược chiều
                is_wrong = (dy > 18.0)
            elif margin < delta_x < 450.0 and x_now < 780.0:
                # Ở làn bên PHẢI: Được đi XUỐNG. Đi LÊN là ngược chiều
                is_wrong = (dy < -18.0)
            else:
                is_wrong = False

        if is_wrong:
            self.wrong_way_streaks[track_id] = self.wrong_way_streaks.get(track_id, 0) + 1
        else:
            self.wrong_way_streaks[track_id] = 0

        return self.wrong_way_streaks.get(track_id, 0) >= self.config.min_violation_frames

    def _check_turning_left(
        self, track_id: int, history: Deque[Tuple[int, int, int, int, float, float]]
    ) -> bool:
        """
        Detects genuine left turn maneuvers based on trajectory vector heading deflection:
        Converts screen coords to Cartesian (Y up) so that any left turn (counter-clockwise)
        has angle in [+50 deg, +135 deg], regardless of approach angle.
        Distinguishes genuine left turns from vehicles travelling straight along diagonal or horizontal roads.
        """
        if len(history) < 8:
            self.left_turn_streaks[track_id] = 0
            return False

        hist_list = list(history)
        n = len(hist_list)
        p_start = (float(hist_list[0][1]), float(hist_list[0][2]))
        p_mid1 = (float(hist_list[n // 3][1]), float(hist_list[n // 3][2]))
        p_mid2 = (float(hist_list[(2 * n) // 3][1]), float(hist_list[(2 * n) // 3][2]))
        p_end = (float(hist_list[-1][1]), float(hist_list[-1][2]))

        # A vehicle entering from another road may have completed its turn
        # before it reached the area covered by the sign.
        zone = np.asarray(self.config.roi_polygon, dtype=np.int32)
        if any(cv2.pointPolygonTest(zone, point, False) < 0 for point in (p_start, p_mid1, p_mid2)):
            self.left_turn_streaks[track_id] = 0
            return False

        v_in = (p_mid1[0] - p_start[0], p_mid1[1] - p_start[1])
        v_out = (p_end[0] - p_mid2[0], p_end[1] - p_mid2[1])

        len_in = float(np.hypot(v_in[0], v_in[1]))
        len_out = float(np.hypot(v_out[0], v_out[1]))

        # Must have significant displacement along both entry and exit segments
        if len_in < 10.0 or len_out < 10.0:
            self.left_turn_streaks[track_id] = 0
            return False

        # Convert to standard Cartesian coordinates (Y points UP) for consistent vehicle-relative turning angle
        u_in = (v_in[0], -v_in[1])
        u_out = (v_out[0], -v_out[1])

        # Heading angle deflection: counter-clockwise (left turn) is positive
        cross = u_in[0] * u_out[1] - u_in[1] * u_out[0]
        dot = u_in[0] * u_out[0] + u_in[1] * u_out[1]
        angle_deg = float(np.degrees(np.arctan2(cross, dot)))

        is_turning = (50.0 <= angle_deg <= 135.0)

        if is_turning:
            self.left_turn_streaks[track_id] = self.left_turn_streaks.get(track_id, 0) + 1
        else:
            self.left_turn_streaks[track_id] = 0

        return self.left_turn_streaks.get(track_id, 0) >= self.config.min_violation_frames
