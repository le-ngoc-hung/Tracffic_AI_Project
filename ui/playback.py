import time

from PyQt6.QtCore import QTimer, Qt


class Playback:
    """Pace annotated frames on the GUI thread without changing source timestamps."""

    def __init__(self, worker, display):
        self.worker = worker
        self.display = display
        self._period = None
        self._waiting_since = None
        self._stream = None
        self.timer = QTimer()
        self.timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self._tick)
        self.timer.start(0)

    def _tick(self):
        frames = self.worker.frames
        if self.worker.stream is not self._stream:
            self._stream = self.worker.stream
            self._period = None
            self._waiting_since = None
        # Start with a full inference pair in reserve for local video files.
        if self._period is None and 0 < len(frames) < 3 and not frames[0][2]["is_live"]:
            now = time.monotonic()
            if self._waiting_since is None:
                self._waiting_since = now
            if now - self._waiting_since < 0.6:
                self.timer.start(8)
                return
        try:
            annotated, raw, stats, interval = frames.popleft()
        except IndexError:
            self.timer.start(8)
            return
        # File inference produces frames in bursts. Keep a small reserve for
        # sign scans and OCR. Never delay live video to build a reserve.
        depth = len(frames)
        if not stats["is_live"]:
            if self._period is None or (self._waiting_since is not None and interval > 2 * self._period):
                self._period = frames[0][3] if depth else interval
            else:
                self._period += 0.20 * (interval - self._period)
                self._waiting_since = None
            factor = (1.14, 1.08, 1.02, 0.96)[min(depth, 3)]
            interval = max(1 / self.worker.stream.fps, self._period * factor)
        elif depth >= frames.maxlen - 1:
            interval = max(1 / self.worker.stream.fps, interval * 0.9)
        self.timer.start(max(1, round(interval * 1000)))
        self.display(annotated, raw, stats)

    def set_paused(self, paused):
        if paused:
            self.timer.stop()
        else:
            self._period = None
            self._waiting_since = None
            self.timer.start(0)
