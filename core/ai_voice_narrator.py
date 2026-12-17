"""Windows audio playback and the camera-aware speech queue."""
from __future__ import annotations

import base64
import ctypes
import io
import os
import queue
import subprocess
import tempfile
import time
import wave
from pathlib import Path
from threading import Event
from typing import Dict, Optional, Tuple

import numpy as np
from PyQt6.QtCore import QThread, pyqtSignal

from core.logger import get_app_logger
from core.records import LiveAlert, ViolationRecord
from core.voice_phrases import (
    format_plate_for_reading,
    format_violation_offline,
    live_phrase,
    translate_vehicle_type,
    translate_violation_phrase,
)
from core.voice_provider import (
    GEMINI_API_BASE,
    SpeechProvider,
    pcm_l16_to_wav_bytes,
    verify_gemini_api_key,
)
from core.voice_settings import (
    AI_SETTINGS_PATH,
    DEFAULT_GOOGLE_AI_API_KEY,
    ENV_FILE_PATH,
    AISettings,
    load_ai_settings,
    save_ai_settings,
    save_api_key_to_env,
)

# Keep the original public imports available to existing callers.
__all__ = [
    "ViolationNarrator",
    "ViolationVoiceWorker",
    "change_wav_speed",
    "format_plate_for_reading",
    "format_violation_offline",
    "live_phrase",
    "translate_vehicle_type",
    "translate_violation_phrase",
    "GEMINI_API_BASE",
    "pcm_l16_to_wav_bytes",
    "verify_gemini_api_key",
    "AI_SETTINGS_PATH",
    "DEFAULT_GOOGLE_AI_API_KEY",
    "ENV_FILE_PATH",
    "AISettings",
    "load_ai_settings",
    "save_ai_settings",
    "save_api_key_to_env",
]

logger = get_app_logger("ai_narrator")


def change_wav_speed(wav_bytes: bytes, speed: float) -> bytes:
    """
    Thay đổi tốc độ đọc của dữ liệu WAV bằng Overlap-Add (Hanning window)
    nhằm giữ nguyên cao độ giọng nói khi tăng tốc độ (VD: 1.25x, 1.5x, 1.75x).
    """
    speed = float(max(0.75, min(2.25, speed)))
    if not wav_bytes or abs(speed - 1.0) < 0.03:
        return wav_bytes

    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            n_channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            framerate = wf.getframerate()
            raw_frames = wf.readframes(wf.getnframes())

        if sampwidth != 2 or n_channels != 1 or len(raw_frames) < 400:
            return wav_bytes

        samples = np.frombuffer(raw_frames, dtype=np.int16).astype(np.float32)
        win_len = max(256, int(0.045 * framerate))
        if win_len % 2 != 0:
            win_len += 1
        if len(samples) <= win_len * 2:
            return wav_bytes

        syn_hop = win_len // 2
        ana_hop = max(1, int(round(syn_hop * speed)))
        window = np.hanning(win_len).astype(np.float32)

        num_frames = max(1, (len(samples) - win_len) // ana_hop + 1)
        out_len = (num_frames - 1) * syn_hop + win_len
        out = np.zeros(out_len, dtype=np.float32)
        norm = np.zeros(out_len, dtype=np.float32)

        for idx in range(num_frames):
            in_pos = idx * ana_hop
            out_pos = idx * syn_hop
            seg = samples[in_pos : in_pos + win_len]
            if len(seg) < win_len:
                break
            out[out_pos : out_pos + win_len] += seg * window
            norm[out_pos : out_pos + win_len] += window

        valid = norm > 1e-4
        out[valid] /= norm[valid]
        out_int16 = np.clip(out, -32768.0, 32767.0).astype(np.int16)

        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf_out:
            wf_out.setnchannels(1)
            wf_out.setsampwidth(2)
            wf_out.setframerate(framerate)
            wf_out.writeframes(out_int16.tobytes())
        return buf.getvalue()
    except Exception as exc:
        logger.debug("Bỏ qua time-scale WAV (%s), phát nguyên bản.", exc)
        return wav_bytes


class ViolationNarrator(SpeechProvider):
    """Synthesize and play violation announcements on Windows."""

    @staticmethod
    def _play_winmm(data: bytes, cancelled: Event, speech_rate: float = 1.0, wav=False) -> bool:
        """Play asynchronously so a camera change can interrupt either format."""
        tmp_path = ""
        opened = False
        alias = f"traffic_tts_{int(time.time() * 1000) % 100000}"
        try:
            with tempfile.NamedTemporaryFile(suffix=".wav" if wav else ".mp3", delete=False) as tf:
                tf.write(data)
                tmp_path = tf.name

            winmm = ctypes.windll.winmm
            buf = ctypes.create_unicode_buffer(256)
            kind = "waveaudio" if wav else "mpegvideo"
            err = winmm.mciSendStringW(f'open "{tmp_path}" type {kind} alias {alias}', buf, 255, 0)
            if err != 0:
                return False
            opened = True
            if not wav:
                mci_speed = max(750, min(2000, int(round(float(speech_rate) * 1000.0))))
                winmm.mciSendStringW(f"set {alias} speed {mci_speed}", buf, 255, 0)
            if cancelled.is_set() or winmm.mciSendStringW(f"play {alias}", buf, 255, 0):
                return False
            while not cancelled.wait(0.03):
                if winmm.mciSendStringW(f"status {alias} mode", buf, 255, 0):
                    return False
                if buf.value.lower() != "playing":
                    return True
            return False
        except Exception as exc:
            logger.warning("Lỗi phát audio qua winmm: %s", exc)
            return False
        finally:
            if opened:
                winmm.mciSendStringW(f"close {alias}", None, 0, 0)
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass

    @staticmethod
    def play_audio(
        wav_bytes: Optional[bytes],
        fallback_text: str,
        speech_rate: float = 1.0,
        voice_language: str = "vi",
        mp3_bytes: Optional[bytes] = None,
        cancelled: Optional[Event] = None,
    ) -> str:
        """
        Thứ tự ưu tiên phát âm thanh:
          1. Gemini TTS WAV (qua WinMM + tăng tốc OLA)
          2. Google TTS MP3 chuẩn tiếng Việt/Anh (qua winmm + set speed)
          3. Windows SAPI (CHỈ khi Windows có cài sẵn voice đúng ngôn ngữ VI/EN)
        """
        cancelled = cancelled or Event()
        if cancelled.is_set():
            return "cancelled"
        if wav_bytes:
            try:
                adjusted_wav = change_wav_speed(wav_bytes, speech_rate)
                if ViolationNarrator._play_winmm(adjusted_wav, cancelled, wav=True):
                    return "gemini_tts"
            except Exception as exc:
                logger.warning("Không phát được WAV qua WinMM (%s).", exc)

        if mp3_bytes and ViolationNarrator._play_winmm(mp3_bytes, cancelled, speech_rate):
            return f"google_tts_{voice_language}"
        if cancelled.is_set():
            return "cancelled"

        # Tier 3: Windows SAPI offline — chỉ dùng nếu có giọng đúng ngôn ngữ (tránh giọng EN đọc tiếng Việt)
        lang = "en" if str(voice_language).lower() == "en" else "vi"
        target_culture = "en-US" if lang == "en" else "vi-VN"
        try:
            safe_b64 = base64.b64encode(fallback_text.encode("utf-8")).decode("ascii")
            sapi_rate = max(-4, min(8, int(round((float(speech_rate) - 1.0) * 6.0))))
            ps_cmd = (
                "Add-Type -AssemblyName System.Speech; "
                "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                f"$v = $s.GetInstalledVoices() | Where-Object {{ $_.VoiceInfo.Culture.Name -like '{target_culture[:2]}*' }} | Select-Object -First 1; "
                "if (-not $v) { exit 2 }; "
                "$s.SelectVoice($v.VoiceInfo.Name); "
                f"$s.Rate = {sapi_rate}; "
                f"$t = [System.Text.Encoding]::UTF8.GetString([Convert]::FromBase64String('{safe_b64}')); "
                "$s.Speak($t)"
            )
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            with subprocess.Popen(
                ["powershell", "-NoProfile", "-Command", ps_cmd],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=creationflags,
            ) as proc:
                deadline = time.monotonic() + 12
                while proc.poll() is None:
                    if cancelled.wait(0.03) or time.monotonic() >= deadline:
                        proc.terminate()
                        return "cancelled" if cancelled.is_set() else "text_only"
            if proc.returncode == 0:
                return "windows_sapi"
            logger.warning(
                "Windows chưa cài giọng SAPI '%s' và không tải được TTS trực tuyến — chỉ hiển thị cảnh báo chữ.",
                target_culture,
            )
            return "text_only"
        except Exception as exc:
            logger.warning("Fallback Windows SAPI thất bại: %s", exc)
            return "text_only"


class ViolationVoiceWorker(QThread):
    """QThread đọc lỗi vi phạm tuần tự ở nền, không làm đơ UI hay gián đoạn video."""

    narration_ready = pyqtSignal(str, str, object)

    def __init__(self, settings: Optional[AISettings] = None, parent=None):
        super().__init__(parent)
        self.settings = settings or load_ai_settings()
        self.narrator = ViolationNarrator(self.settings)
        self._queue: queue.Queue[Tuple[ViolationRecord | LiveAlert, bool, Event]] = queue.Queue()
        self._camera_id = None
        self._cancelled = Event()
        self._running = True
        self._last_spoken_at: Dict[Tuple[str, int, str], float] = {}

    def select_camera(self, cam_key: str) -> None:
        camera_id = f"CAM {cam_key}"
        if camera_id == self._camera_id:
            return
        self._camera_id = camera_id
        self._cancelled.set()
        self._cancelled = Event()
        self._last_spoken_at.clear()
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break

    def update_settings(self, new_settings: AISettings) -> None:
        old_key = (self.settings.google_ai_api_key or "").strip() if self.settings else ""
        new_key = (new_settings.google_ai_api_key or "").strip()
        self.settings = new_settings
        self.narrator.settings = new_settings
        if new_key and new_key != old_key:
            self.narrator._text_429_until = 0.0
            self.narrator._tts_429_until = 0.0
        save_ai_settings(new_settings)

    def set_enabled(self, enabled: bool) -> None:
        self.settings.voice_enabled = bool(enabled)
        save_ai_settings(self.settings)

    def set_api_key(self, api_key: str) -> None:
        clean = (api_key or "").strip()
        if clean:
            self.settings.google_ai_api_key = clean
            self.narrator.settings = self.settings
            self.narrator._text_429_until = 0.0
            self.narrator._tts_429_until = 0.0
            save_ai_settings(self.settings)

    def enqueue(self, record: ViolationRecord | LiveAlert, force: bool = False) -> None:
        if not self._running or record.camera_id != self._camera_id:
            return
        if not force and not self.settings.voice_enabled:
            return

        now = time.time()
        dedup_key = (record.camera_id, int(record.track_id), record.violation_type)
        if not force:
            last = self._last_spoken_at.get(dedup_key, 0.0)
            if now - last < float(self.settings.cooldown_seconds):
                return
        self._last_spoken_at[dedup_key] = now

        while self._queue.qsize() >= 4:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        self._queue.put((record, force, self._cancelled))

    def stop(self) -> None:
        self._running = False
        self._cancelled.set()
        self.wait(1500)

    def run(self) -> None:
        while self._running:
            try:
                record, force, cancelled = self._queue.get(timeout=0.3)
            except queue.Empty:
                continue

            if not self._running:
                break
            if cancelled.is_set() or (not force and not self.settings.voice_enabled):
                continue

            live = isinstance(record, LiveAlert)
            mp3_bytes = None
            if live:
                lang = "en" if self.settings.voice_language == "en" else "vi"
                key, sentence = live_phrase(record, lang)
                text_src = "local"
                if key:
                    try:
                        mp3_bytes = (Path(__file__).resolve().parents[1] / "assets" / "alerts" / f"{lang}_{key}.mp3").read_bytes()
                    except OSError:
                        logger.warning("Missing audio for %s", key)
            else:
                sentence, text_src = self.narrator.generate_sentence(record)
            if cancelled.is_set():
                continue
            self.narration_ready.emit(sentence, text_src, cancelled)

            if self._running and (force or self.settings.voice_enabled):
                wav_bytes = None if mp3_bytes else self.narrator.synthesize_wav(sentence)
                if cancelled.is_set():
                    continue
                if not wav_bytes and not mp3_bytes:
                    mp3_bytes = self.narrator.synthesize_google_translate_mp3(sentence)
                if cancelled.is_set():
                    continue
                audio_src = self.narrator.play_audio(
                    wav_bytes,
                    sentence,
                    speech_rate=float(getattr(self.settings, "speech_rate", 1.0)),
                    voice_language=str(getattr(self.settings, "voice_language", "vi")),
                    mp3_bytes=mp3_bytes,
                    cancelled=cancelled,
                )
                if cancelled.is_set():
                    continue
                logger.info(
                    "Đã đọc lỗi [%s/%s | %.2fx | %s]: %s",
                    text_src,
                    audio_src,
                    float(getattr(self.settings, "speech_rate", 1.0)),
                    getattr(self.settings, "voice_language", "vi"),
                    sentence,
                )
