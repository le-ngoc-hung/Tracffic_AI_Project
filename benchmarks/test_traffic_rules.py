"""Deterministic rule regressions. No model inference or persistent database writes."""
import unittest
import numpy as np
from core.config_manager import CameraConfig
from core.detector import DetectedSign, DetectedVehicle
from core.tracker_analytics import TrafficAnalyticsEngine


def car(x=400, y=320, tid=1, kind="Car", confidence=.9):
    return DetectedVehicle(x-15, y-15, x+15, y+15, x, y, tid, kind, confidence)


class Rules(unittest.TestCase):
    def setUp(self):
        self.cfg = CameraConfig("test", "test", "", enable_speed_rule=False)
        self.engine = TrafficAnalyticsEngine(self.cfg, None, None, fps=20)
        self.events = []
        self.engine.submit_evidence = lambda job, details, tid: self.events.append(details[tid][0])
        self.frame = np.zeros((4, 4, 3), np.uint8)

    def step(self, *vehicles):
        self.engine.frame_idx += 2
        return self.engine.process_detections(list(vehicles), self.frame, self.frame)

    def sign(self, code, confidence=.8, x=10):
        s = DetectedSign(x, 10, x+30, 40, code, confidence)
        self.engine.update_signs([s, s])

    def test_sign_requires_distinct_scans_and_expires(self):
        self.sign("P.106a")
        self.assertFalse(self.engine.rule_no_truck_detected)
        self.sign("P.106a", x=150)
        self.assertFalse(self.engine.rule_no_truck_detected)
        self.sign("P.106a", x=150)
        self.assertTrue(self.engine.rule_no_truck_detected)
        for _ in range(2):
            self.engine.update_signs([])
        self.assertFalse(self.engine.rule_no_truck_detected)

    def test_wrong_sign_or_weak_detection(self):
        for _ in range(3):
            self.sign("P.123b")
        self.assertFalse(self.engine.rule_no_left_turn_detected)
        for _ in range(3):
            self.sign("P.131a", .2)
        self.assertFalse(self.engine.rule_no_parking_detected)

    def test_truck_once(self):
        for _ in range(2):
            self.sign("P.106a")
        for y in (300, 310, 320, 330, 345, 356, 348, 355):
            self.step(car(y=y, kind="Truck"))
        self.assertEqual(self.events, ["Cam xe tai (P.106a)"])
        self.assertEqual(self.engine.counts["Truck"], 1)

    def test_truck_class_flicker(self):
        for _ in range(2):
            self.sign("P.106a")
        for y in (300, 310, 320, 330, 345, 356):
            self.step(car(y=y, kind="Car" if y == 345 else "Truck"))
        self.assertFalse(self.events)

    def test_parking_timer_lost_track_and_queue(self):
        self.cfg.enable_illegal_parking_rule = True
        self.cfg.congestion_threshold = 2
        for _ in range(25):
            self.step(car())
        self.step()
        for _ in range(20):
            self.step(car())
        for _ in range(40):
            self.step(car(), car(x=500, tid=2))
        for _ in range(29):
            self.step(car())
        self.assertFalse(self.events)
        for _ in range(5):
            self.step(car())
        self.assertEqual(self.events, ["Dung do trai phep"])

    def test_creeping_and_duplicate_boxes(self):
        self.cfg.enable_illegal_parking_rule = True
        for i in range(45):
            self.step(car(x=400+i), car(x=400+i, tid=2, kind="Truck", confidence=.5))
        self.assertEqual(self.engine.vehicles_in_roi, 1)
        self.assertFalse(self.events)

    def test_turn(self):
        for _ in range(2):
            self.sign("P.123a")
        for i in range(18):
            self.step(car(x=400-max(0, i-8)*8, y=350-min(i, 8)*9))
        self.assertEqual(self.events, ["Cam re trai (P.123a)"])

    def test_lane_change(self):
        for _ in range(2):
            self.sign("P.123a")
        for i in range(18):
            self.step(car(x=400-min(5, max(0, i-6))*4, y=350-i*8))
        self.assertFalse(self.events)

    def test_speed_samples_must_be_consecutive(self):
        self.cfg.enable_speed_rule = True
        def speed(tid, history):
            self.engine._instant_speed[tid] = self.current
            return 72., False
        self.engine._estimate_speed_kmh = speed
        for self.current in (40, 40, 40, 72, 72, 30, 72, 72):
            self.step(car())
        self.assertFalse(self.events)
        self.step(car())
        self.assertTrue(self.events[0].startswith("Qua toc do"))

    def test_wrong_way_within_divider(self):
        self.cfg.direction_mode = "URBAN_2WAY"
        for i in range(14):
            self.step(car(x=300, y=360-6*i))
        self.assertEqual(self.events, ["Di nguoc chieu / Lan lan"])

    def test_outside_divider(self):
        self.cfg.direction_mode = "URBAN_2WAY"
        self.cfg.divider_line = [[427, 160], [427, 230]]
        for i in range(14):
            self.step(car(x=300, y=360-6*i))
        self.assertFalse(self.events)

    def test_turn_entering_from_outside(self):
        self.cfg.roi_polygon = [[100, 160], [750, 160], [750, 450], [100, 450]]
        for _ in range(2):
            self.sign("P.123a")
        for i in range(18):
            self.step(car(x=300+max(0, i-8)*8, y=110+min(i, 8)*9))
        self.assertFalse(self.events)

    def test_speed_jump(self):
        self.cfg.enable_speed_rule = True
        self.cfg.speed_limit_kmh = 20
        for y in [250]*7 + [380]*8:
            self.step(car(y=y))
        self.assertFalse(self.events)

    def test_sustained_speed(self):
        self.cfg.enable_speed_rule = True
        self.cfg.speed_limit_kmh = 20
        for i in range(12):
            self.step(car(y=210+i*15))
        self.assertEqual(len(self.events), 1)
        self.assertIn("~Uoc tinh", self.events[0])


if __name__ == "__main__":
    unittest.main()
