import unittest
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch
from core.ai_voice_narrator import AISettings, ViolationVoiceWorker, ViolationNarrator


def record(cam, tid):
    return SimpleNamespace(camera_id=f"CAM {cam}", track_id=tid, violation_type="test")


class CameraSpeech(unittest.TestCase):
    def setUp(self):
        self.worker = ViolationVoiceWorker(AISettings(google_ai_api_key=""))
        self.worker.select_camera("1")
        self.worker.narrator = Mock()
        self.worker.narrator.generate_sentence.side_effect = lambda r: (str(r.track_id), "test")
        self.addCleanup(self.worker.stop)

    def test_cancel_active_and_queued(self):
        started, stopped, done = Event(), Event(), Event()
        played = []
        def play(wav, text, cancelled, **kwargs):
            played.append(text)
            if text == "1":
                started.set()
                if cancelled.wait(2):
                    stopped.set()
            else:
                done.set()
            return "test"
        w = self.worker
        w.narrator.play_audio.side_effect = play
        w.enqueue(record(1, 1))
        w.enqueue(record(1, 2))
        w.start()
        self.assertTrue(started.wait(2))
        w.select_camera("2")
        self.assertTrue(stopped.wait(1))
        w.enqueue(record(1, 3), force=True)
        w.enqueue(record(2, 4))
        self.assertTrue(done.wait(2))
        self.assertEqual(played, ["1", "4"])

    def test_return_before_synthesis_completes(self):
        started, resume, done = Event(), Event(), Event()
        def generate(text):
            started.set()
            resume.wait(2)
            return b"wav"
        w = self.worker
        w.narrator.synthesize_wav.side_effect = generate
        w.narrator.play_audio.side_effect = lambda *a, **kw: done.set()
        w.enqueue(record(1, 1))
        w.start()
        self.assertTrue(started.wait(2))
        w.select_camera("2")
        w.select_camera("1")
        resume.set()
        w.enqueue(record(1, 2))
        self.assertTrue(done.wait(2))
        self.assertEqual(w.narrator.play_audio.call_count, 1)
        self.assertEqual(w.narrator.play_audio.call_args.args[1], "2")

    def test_cancel_audio_closes_device_without_fallback(self):
        for wav in (True, False):
            cancel = Event()
            def command(cmd, *args):
                if cmd.startswith("play "):
                    cancel.set()
                return 0
            with patch("ctypes.windll.winmm.mciSendStringW", side_effect=command) as send,                  patch("core.ai_voice_narrator.change_wav_speed", return_value=b"wav"),                  patch("subprocess.Popen") as popen:
                result = ViolationNarrator.play_audio(b"wav" if wav else None, "test",
                                                       mp3_bytes=None if wav else b"mp3", cancelled=cancel)
                self.assertEqual(result, "cancelled")
                self.assertTrue(send.call_args.args[0].startswith("close "))
                popen.assert_not_called()

    def test_old_result_refreshes_table_without_voice(self):
        from ui.main_window import TrafficMonitoringWindow
        ui = Mock()
        ui.worker.selection_id = 2
        rec = record(1, 1)
        TrafficMonitoringWindow._on_violations(ui, [rec], 0)
        ui._refresh_violation_table.assert_called_once()
        ui.voice_worker.enqueue.assert_not_called()
        ui._live_alerts = {}
        TrafficMonitoringWindow._on_live_alert(ui, rec, 0)
        ui.voice_worker.enqueue.assert_not_called()
        TrafficMonitoringWindow._on_live_alert(ui, rec, 2)
        ui.voice_worker.enqueue.assert_called_once_with(rec)
        TrafficMonitoringWindow._on_violations(ui, [rec], 2)
        TrafficMonitoringWindow._finish_live_alert(ui, rec)
        self.assertFalse(ui._live_alerts)
        ui.voice_worker.enqueue.assert_called_once_with(rec)

    def test_live_alert_plays_local_audio_without_network(self):
        from core.database import LiveAlert
        w = self.worker
        done = Event()
        w.narrator.play_audio.side_effect = lambda *args, **kwargs: done.set()
        w.enqueue(LiveAlert("CAM 1", 7, "Qua toc do (55/40 km/h)"))
        w.start()
        self.assertTrue(done.wait(1))
        self.assertTrue(w.narrator.play_audio.call_args.kwargs["mp3_bytes"])
        w.narrator.generate_sentence.assert_not_called()
        w.narrator.synthesize_wav.assert_not_called()
        w.narrator.synthesize_google_translate_mp3.assert_not_called()

    def test_alert_precedes_evidence_completion(self):
        from concurrent.futures import Future
        from ui.inference_worker import VideoInferenceWorker
        cfg = SimpleNamespace(cam_key="4")
        worker = VideoInferenceWorker(None, None, None, cfg)
        worker.engine = SimpleNamespace(config=cfg)
        future = Future()
        worker._executor = Mock()
        worker._executor.submit.return_value = future
        started, finished = [], []
        worker.alert_started.connect(lambda alert, selection: started.append(alert))
        worker.alert_finished.connect(finished.append)
        worker._submit_evidence(Mock(), {3: ("Qua toc do",)}, 3)
        self.assertEqual(started[0].camera_id, "CAM 4")
        self.assertFalse(finished)
        future.set_result((record(4, 3), ()))
        worker._collect_evidence()
        self.assertIs(finished[0], started[0])
