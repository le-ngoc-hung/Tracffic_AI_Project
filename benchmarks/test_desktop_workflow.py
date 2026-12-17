"""Smoke tests for the desktop workflow using only temporary records and no camera."""
import gc
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PyQt6.QtWidgets import QApplication

from core.ai_voice_narrator import AISettings
from core.config_manager import ConfigManager
from core.database import ViolationDatabase
from core.evidence import ANPRResult, EvidenceWriter
from core.ticket_pdf import generate_violation_ticket_pdf
from ui import main_window


class DesktopWorkflow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        # SQLite connections may be collected later than their transaction on Windows.
        self.addCleanup(gc.collect)
        self.root = Path(directory.name)
        self.db = ViolationDatabase(str(self.root / "test.db"), str(self.root / "test.csv"))

    def create_record(self):
        frame = np.zeros((480, 854, 3), dtype=np.uint8)
        result = ANPRResult("00-A1 888.88", 0.95, "READ", frame[:120, :200], frame[:40, :120])
        writer = EvidenceWriter(str(self.root))
        image, plate, timeline, _, digest = writer.save_violation_evidence(
            frame, result, "1", 3, "Motorbike", 12, False, "Cam re trai",
            "NEEDS_REVIEW", "test", (0, 0, 200, 120),
        )
        self.assertTrue(Path(image).is_file())
        self.assertEqual(writer.compute_file_sha256(image), digest)
        return self.db.insert_violation(
            camera_id="CAM 1", track_id=3, vehicle_type="Motorbike",
            plate_number=result.plate_text, plate_conf=result.plate_conf,
            plate_status=result.plate_status, vehicle_conf=0.9, sign_conf=0.8,
            speed_kmh=12, is_speed_calibrated=False, violation_type="Cam re trai",
            verification_status="NEEDS_REVIEW", trigger_reason="test",
            model_version="test", config_snapshot="{}", image_path=image,
            plate_crop_path=plate, timeline_path=timeline, evidence_hash=digest,
        )

    def test_lookup_and_exports_after_reopening(self):
        record = self.create_record()
        db = ViolationDatabase(self.db.db_path, self.db.csv_path)
        found = db.lookup_violations_by_plate("00A188888")
        self.assertEqual([r.id for r in found], [record.id])
        self.assertEqual(db.export_to_csv(str(self.root / "report.csv")), 1)
        pdf = self.root / "ticket.pdf"
        generate_violation_ticket_pdf(str(pdf), found[0])
        self.assertTrue(pdf.read_bytes().startswith(b"%PDF"))

    def test_window_camera_selection_and_dialogs(self):
        record = self.create_record()
        config = ConfigManager(str(self.root / "cameras.json"))
        settings = AISettings(google_ai_api_key="", voice_enabled=False)
        with (
            patch.object(main_window, "ConfigManager", return_value=config),
            patch.object(main_window, "ViolationDatabase", return_value=self.db),
            patch.object(main_window, "load_ai_settings", return_value=settings),
            patch.object(main_window, "UnifiedTrafficDetector"),
            patch.object(main_window, "LicensePlateANPR"),
            patch.object(main_window.VideoInferenceWorker, "start"),
            patch.object(main_window.ViolationVoiceWorker, "start"),
        ):
            window = main_window.TrafficMonitoringWindow()
            self.addCleanup(window.close)
            self.assertIn("QMainWindow", window.styleSheet())
            self.assertEqual(window.right_tabs.count(), 2)
            window.cam_buttons["1"].click()
            self.assertEqual(window.current_cam_key, "1")
            self.assertEqual(window.table_violations.rowCount(), 1)
            window.table_violations.selectRow(0)
            for dialog in (
                main_window.AddCameraDialog("7", window),
                main_window.SettingsDialog(settings, window),
                main_window.VehicleRegistryDialog(self.db, parent=window),
                main_window.EvidenceAndReviewDialog(record, self.db, window),
            ):
                self.assertTrue(dialog.windowTitle())
                dialog.close()
