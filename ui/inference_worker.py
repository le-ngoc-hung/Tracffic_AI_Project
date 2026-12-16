import time
import sys
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from typing import Optional
import cv2
import torch
from statistics import median
from PyQt6.QtCore import QMutex, QMutexLocker, QThread, pyqtSignal

from core.config_manager import CameraConfig
from core.database import LiveAlert, ViolationDatabase
from core.detector import UnifiedTrafficDetector
from core.health_monitor import cleanup_expired_evidence, inspect_system_health
from core.logger import get_app_logger
from core.plate_anpr import LicensePlateANPR
from core.renderer import render_annotated_canvas
from core.stream_reader import ResilientVideoStream
from core.tracker_analytics import TrafficAnalyticsEngine

logger = get_app_logger("InferenceWorker")


def _prepare_evidence_thread(anpr):
    """Warm up the plate model before the first burst of violations."""
    if sys.platform == "win32":
        import ctypes
        kernel = ctypes.windll.kernel32
        kernel.SetThreadPriority(kernel.GetCurrentThread(), -1)  # BELOW_NORMAL
    model = getattr(anpr, "plate_detector", None)
    if model is not None:
        try:
            import numpy as np
            model.predict(np.zeros((320, 320, 3), dtype=np.uint8), conf=0.28, verbose=False)
        except Exception:
            logger.warning("ANPR warm-up failed; will retry on first crop", exc_info=True)


class VideoInferenceWorker(QThread):
    """
    Background QThread that decouples video decoding, YOLO multi-model inference,
    ByteTrack tracking, and RapidOCR ANPR from the PyQt6 UI thread.
    Ensures the GUI never freezes during heavy inference.
    """

    violations_ready = pyqtSignal(list, int)
    alert_started = pyqtSignal(object, int)
    alert_finished = pyqtSignal(object)
    stream_error = pyqtSignal(str)
    status_message = pyqtSignal(str)

    SKIP_FRAMES = 1

    def __init__(
        self,
        detector: UnifiedTrafficDetector,
        anpr: LicensePlateANPR,
        db: ViolationDatabase,
        initial_config: CameraConfig,
        parent=None,
    ):
        super().__init__(parent)
        self.detector = detector
        self.anpr = anpr
        self.db = db
        self._mutex = QMutex()
        self.frames = deque(maxlen=4)
        self._pending_evidence = deque()
        self.selection_id = 0
        self._stream_selection = 0

        self._running = True
        self._paused = False
        self._pending_config: Optional[CameraConfig] = initial_config
        self._reset_requested = False

        self.stream: Optional[ResilientVideoStream] = None
        self.engine: Optional[TrafficAnalyticsEngine] = None
        self.current_config: CameraConfig = initial_config
        self._last_health_check: float = 0.0

    def request_camera_switch(self, new_config: CameraConfig) -> None:
        with QMutexLocker(self._mutex):
            self.selection_id += 1
            self._pending_config = new_config
            self.frames.clear()

    def request_state_reset(self) -> None:
        with QMutexLocker(self._mutex):
            self._reset_requested = True
            self.frames.clear()

    def set_paused(self, paused: bool) -> None:
        with QMutexLocker(self._mutex):
            self._paused = paused

    def stop_worker(self, wait=True) -> None:
        with QMutexLocker(self._mutex):
            self._running = False
        if wait:
            self.wait()

    def _submit_evidence(self, job, details, tid):
        alert = LiveAlert(f"CAM {self.engine.config.cam_key}", tid, details[tid][0])
        self.alert_started.emit(alert, self._stream_selection)
        # Absorb a burst across camera changes without dropping evidence.
        # Consecutive jobs share the same ring-buffer frames.
        if len(self._pending_evidence) >= 12:
            self._collect_evidence(wait=True)
        self._pending_evidence.append((self._executor.submit(job), details, tid, self._stream_selection, alert))

    def _collect_evidence(self, wait=False):
        while self._pending_evidence:
            future, details, tid, selection, alert = self._pending_evidence[0]
            if not wait and not future.done():
                return
            self._pending_evidence.popleft()
            try:
                record, result = future.result()
            except Exception as exc:
                logger.exception("Evidence processing failed")
                self.stream_error.emit(f"Lỗi lưu bằng chứng: {exc}")
            else:
                # This dictionary belongs to the original camera and playback loop.
                details[tid] = result
                self.violations_ready.emit([record], selection)
            finally:
                self.alert_finished.emit(alert)
            wait = False

    def _init_stream(self, cfg: CameraConfig) -> bool:
        if self.stream is not None:
            try:
                self.stream.close()
            except Exception:
                pass

        self.current_config = cfg
        self.stream = ResilientVideoStream(cfg.video_path)
        if not self.stream.open():
            msg = f"Không thể mở nguồn video/RTSP: '{cfg.video_path}'. Vui lòng kiểm tra kết nối hoặc đường dẫn."
            logger.error(msg)
            self.stream_error.emit(msg)
            return False

        fps = self.stream.fps
        self.detector.reset_tracker()
        self.engine = TrafficAnalyticsEngine(cfg, self.anpr, self.db, fps=fps)
        self.engine.submit_evidence = self._submit_evidence
        kind_tag = "LIVE STREAM" if self.stream.is_live else "VIDEO FILE"
        info = f"--> Đã nạp thành công [{kind_tag}]: {cfg.name} ({cfg.video_path} | {fps:.0f} FPS)"
        logger.info(info)
        self.status_message.emit(info)
        return True

    def run(self) -> None:
        # Leave CPU capacity for ONNX, OCR and the Qt event loop.
        if not torch.cuda.is_available():
            torch.set_num_threads(min(2, torch.get_num_threads()))
        # A single consumer keeps OCR voting and database writes in trigger order.
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="Evidence") as executor:
            self._executor = executor
            executor.submit(_prepare_evidence_thread, self.anpr)
            self._process_stream()
        self._collect_evidence()

    def _process_stream(self) -> None:
        stream_ok = False
        last_detection = None
        periods = deque(maxlen=5)
        try:
            cleanup_expired_evidence(self.db.db_path, self.anpr.output_dir)
        except Exception as exc:
            logger.debug("Retention startup check skipped: %s", exc)

        while True:
            self._collect_evidence()
            with QMutexLocker(self._mutex):
                if not self._running:
                    break
                pending_cfg = self._pending_config
                if pending_cfg is not None:
                    self._stream_selection = self.selection_id
                self._pending_config = None
                do_reset = self._reset_requested
                self._reset_requested = False
                is_paused = self._paused

            if pending_cfg is not None:
                stream_ok = self._init_stream(pending_cfg)
            if pending_cfg is not None or do_reset or is_paused:
                last_detection = None
                periods.clear()

            if do_reset and self.engine is not None:
                self.detector.reset_tracker()
                self.engine.reset_state()
                logger.info(f"Đã reset trạng thái bộ đếm & tracker cho {self.current_config.name}")

            if not stream_ok or is_paused or self.stream is None or self.engine is None:
                time.sleep(0.03)
                continue

            try:
                # Keep every file frame. Live streams favour the most recent preview.
                if not self.stream.is_live and len(self.frames) == self.frames.maxlen:
                    waiting = time.monotonic()
                    self.msleep(4)
                    # Waiting for the GUI is not inference time.
                    if last_detection is not None:
                        last_detection += time.monotonic() - waiting
                    continue
                ret, raw_frame, frame_ts, did_loop = self.stream.read()
                if did_loop:
                    last_detection = None
                    periods.clear()
                    self.detector.reset_tracker()
                    self.engine.reset_state()
                    logger.info(f"Video '{self.current_config.video_path}' kết thúc, tự động phát lặp lại và reset tracker.")
                    continue
                if not ret or raw_frame is None:
                    if self.stream.is_live and self.stream.health_state == "RECONNECTING":
                        self.status_message.emit(
                            f"⚠️ Mất kết nối RTSP '{self.current_config.name}', đang thử kết nối lại (lần #{self.stream.reconnect_attempts})..."
                        )
                    time.sleep(0.02)
                    continue

                self.engine.frame_idx += 1
                canvas_frame = cv2.resize(raw_frame, (854, 480))

                if self.engine.frame_idx % 20 == 0 or self.engine.frame_idx == 1:
                    signs = self.detector.detect_signs(canvas_frame, conf=0.18, raw_frame=raw_frame)
                    self.engine.update_signs(signs)

                if self.engine.frame_idx % (self.SKIP_FRAMES + 1) == 0 or self.engine.frame_idx == 1:
                    vehicles = self.detector.detect_and_track_vehicles(canvas_frame)
                    self.engine.process_detections(vehicles, raw_frame, canvas_frame, frame_time_sec=frame_ts)
                else:
                    self.engine.extrapolate_skipped_frame()

                now = time.monotonic()
                if now - self._last_health_check >= 60.0:
                    self._last_health_check = now
                    health = inspect_system_health(self.anpr.output_dir)
                    if health.low_disk_warning:
                        self.status_message.emit(
                            f"⚠️ Cảnh báo ổ đĩa còn trống {health.disk_free_gb:.1f} GB (Bằng chứng: {health.evidence_dir_mb:.0f} MB)"
                        )

                annotated = render_annotated_canvas(canvas_frame, self.engine, self.engine.config)
                telemetry = {
                    "traffic_status": self.engine.traffic_status,
                    "vehicles_in_roi": self.engine.vehicles_in_roi,
                    "congestion_threshold": self.engine.config.congestion_threshold,
                    "counts": dict(self.engine.counts),
                    "avg_speed_kmh": self.engine.avg_speed_kmh,
                    "is_speed_calibrated": self.engine.config.is_speed_calibrated and all(
                        v.is_speed_calibrated for v in self.engine.last_enriched_vehicles if v.speed_kmh > 3
                    ),
                    "total_violations": len(self.engine.violation_ids),
                    "stream_health": self.stream.health_state,
                    "is_live": self.stream.is_live,
                }
                # Measure whole inference cycles, including the extrapolated frames.
                stride = self.SKIP_FRAMES + 1
                if self.engine.frame_idx == 1 and stride > 1:
                    # Seed the first pair without counting model warm-up.
                    last_detection = time.monotonic()
                if self.engine.frame_idx % stride == 0:
                    completed = time.monotonic()
                    if last_detection is not None:
                        sample = (completed - last_detection) / stride
                        periods.append(sample)
                    last_detection = completed
                # A single slow OCR job should not slow down subsequent playback.
                period = median(periods) if periods else 0.0
                interval = max(1 / self.stream.fps, min(period, 0.5))
                with QMutexLocker(self._mutex):
                    if self._pending_config is None and not self._reset_requested:
                        self.frames.append((annotated, canvas_frame, telemetry, interval))

            except Exception as e:
                logger.exception(f"Lỗi trong luồng xử lý AI: {e}")
                self.stream_error.emit(f"Lỗi xử lý khung hình: {e}")
                time.sleep(0.1)

        if self.stream is not None:
            self.stream.close()
