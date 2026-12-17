"""Remote text and audio synthesis, including service fallback and caching."""
from __future__ import annotations

import base64
import hashlib
import io
import re
import time
import wave
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import requests

from core.logger import get_app_logger
from core.records import ViolationRecord
from core.voice_phrases import (
    format_plate_for_reading,
    format_violation_offline,
    translate_vehicle_type,
    translate_violation_phrase,
)
from core.voice_settings import AISettings, load_ai_settings

logger = get_app_logger("ai_narrator")

GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta"


def pcm_l16_to_wav_bytes(pcm_bytes: bytes, mime_type: str) -> bytes:
    """Đóng gói audio/L16 PCM từ Gemini TTS thành bytes WAV chuẩn để phát qua WinMM."""
    if mime_type and "wav" in mime_type.lower() and pcm_bytes[:4] == b"RIFF":
        return pcm_bytes

    rate = 24000
    match = re.search(r"rate=(\d+)", mime_type or "")
    if match:
        try:
            rate = int(match.group(1))
        except ValueError:
            rate = 24000

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)  # 16-bit signed linear PCM
        wf.setframerate(rate)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


class SpeechProvider:
    """Client gọi Google AI Studio (Gemini) tạo câu đọc lỗi & giọng đọc TTS."""

    def __init__(self, settings: Optional[AISettings] = None, timeout_sec: float = 12.0):
        self.settings = settings or load_ai_settings()
        self.timeout_sec = float(timeout_sec)
        self._text_429_until: float = 0.0
        self._tts_429_until: float = 0.0

    def _headers(self) -> Dict[str, str]:
        return {
            "x-goog-api-key": self.settings.google_ai_api_key.strip(),
            "Content-Type": "application/json",
        }

    def _normalize_model_path(self, model_name: str) -> str:
        clean = (model_name or "").strip()
        if not clean.startswith("models/"):
            clean = f"models/{clean}"
        return clean

    def generate_sentence(self, record: ViolationRecord) -> Tuple[str, str]:
        """
        Trả về (câu đọc theo đúng ngôn ngữ & mẫu chuẩn, nguồn 'gemini' hoặc 'offline').
        """
        lang = "en" if str(self.settings.voice_language).lower() == "en" else "vi"
        fallback = format_violation_offline(record, voice_language=lang)
        if (
            not self.settings.use_ai_text_polish
            or not self.settings.google_ai_api_key.strip()
            or time.monotonic() < self._text_429_until
        ):
            return fallback, "offline"

        veh = translate_vehicle_type(record.vehicle_type, lang)
        plate = format_plate_for_reading(record.plate_number, lang)
        err = translate_violation_phrase(record, lang)

        if lang == "en":
            prompt = (
                "Write EXACTLY 1 short English sentence following the template: "
                "vehicle <type> license plate <plate> <violation>. "
                f"Data: vehicle='{veh}', plate='{plate}', "
                f"violation='{record.violation_type}', detail='{record.trigger_reason or err}'. "
                "No markdown, no quotes, must start with 'vehicle '."
            )
        else:
            prompt = (
                "Viết ĐÚNG 1 câu tiếng Việt theo mẫu: xe <loại xe> biển số <biển số> <lỗi của xe đó>. "
                f"Dữ liệu: loại xe='{veh}', biển số='{plate}', "
                f"vi phạm='{record.violation_type}', chi tiết='{record.trigger_reason or err}'. "
                "Không markdown, không dấu ngoặc kép, bắt đầu bằng 'xe '."
            )

        model_path = self._normalize_model_path(self.settings.text_model)
        url = f"{GEMINI_API_BASE}/{model_path}:generateContent"
        payload: Dict[str, Any] = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": 0.1,
                "maxOutputTokens": 256,
                "thinkingConfig": {"thinkingBudget": 0},
            },
        }
        try:
            resp = requests.post(url, headers=self._headers(), json=payload, timeout=self.timeout_sec)
            if resp.status_code != 200:
                if resp.status_code == 429:
                    self._text_429_until = time.monotonic() + 120.0
                    logger.warning("Gemini text hết hạn mức (HTTP 429), tạm chuyển chuẩn hóa cục bộ 120s.")
                else:
                    logger.warning("Gemini text HTTP %s: %s", resp.status_code, resp.text[:180])
                return fallback, "offline"

            data = resp.json()
            candidates = data.get("candidates") or []
            if not candidates:
                return fallback, "offline"
            parts = (candidates[0].get("content") or {}).get("parts") or []
            text = " ".join(str(p.get("text", "")).strip() for p in parts if p.get("text")).strip()
            text = re.sub(r"[*_`\"'\r\n]+", " ", text)
            text = re.sub(r"\s+", " ", text).strip()

            lower = text.lower()
            if lang == "en":
                plate_ok = (plate == "unreadable" and "unreadable" in lower) or (plate.lower() in lower)
                if lower.startswith("vehicle ") and "license plate" in lower and plate_ok:
                    return text, "gemini"
            else:
                plate_ok = (plate == "không đọc được" and "không đọc được" in lower) or (plate.lower() in lower)
                if lower.startswith("xe ") and "biển số" in lower and plate_ok:
                    return text, "gemini"

            logger.info("Câu Gemini trả về lệch mẫu ('%s'), dùng bản chuẩn hóa offline.", text)
            return fallback, "offline"
        except Exception as exc:
            logger.warning("Lỗi gọi Gemini text (%s), fallback offline.", exc)
            return fallback, "offline"

    def synthesize_wav(self, sentence: str) -> Optional[bytes]:
        """Gọi Gemini TTS để sinh bytes WAV giọng đọc cho câu vi phạm (có cache đĩa tối đa 50 file)."""
        if (
            not self.settings.use_ai_tts_audio
            or not self.settings.google_ai_api_key.strip()
            or time.monotonic() < self._tts_429_until
        ):
            return None

        lang = "en" if str(self.settings.voice_language).lower() == "en" else "vi"
        cache_dir = Path("configs/tts_cache")
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_key = hashlib.sha256(f"{self.settings.tts_voice}:{lang}:{sentence}".encode("utf-8")).hexdigest()[:20]
        cache_file = cache_dir / f"{cache_key}.wav"
        if cache_file.exists():
            try:
                return cache_file.read_bytes()
            except OSError:
                pass

        model_path = self._normalize_model_path(self.settings.tts_model)
        url = f"{GEMINI_API_BASE}/{model_path}:generateContent"
        if lang == "en":
            tts_prompt = f"Read this traffic alert clearly in English: {sentence}"
        else:
            tts_prompt = f"Đọc rõ ràng bằng tiếng Việt thông báo sau: {sentence}"
        payload = {
            "contents": [{"parts": [{"text": tts_prompt}]}],
            "generationConfig": {
                "responseModalities": ["AUDIO"],
                "speechConfig": {
                    "voiceConfig": {
                        "prebuiltVoiceConfig": {"voiceName": self.settings.tts_voice or "Aoede"}
                    }
                },
            },
        }
        try:
            resp = requests.post(url, headers=self._headers(), json=payload, timeout=max(self.timeout_sec, 18.0))
            if resp.status_code != 200:
                if resp.status_code == 429:
                    self._tts_429_until = time.monotonic() + 120.0
                    logger.warning("Gemini TTS hết hạn mức (HTTP 429), chuyển sang giọng Google TTS tiếng %s.", lang.upper())
                else:
                    logger.warning("Gemini TTS HTTP %s: %s", resp.status_code, resp.text[:180])
                return None

            data = resp.json()
            candidates = data.get("candidates") or []
            if not candidates:
                return None
            parts = (candidates[0].get("content") or {}).get("parts") or []
            for part in parts:
                inline = part.get("inlineData") or {}
                b64 = inline.get("data")
                if b64:
                    raw = base64.b64decode(b64)
                    mime = inline.get("mimeType", "audio/L16;codec=pcm;rate=24000")
                    wav_data = pcm_l16_to_wav_bytes(raw, mime)
                    try:
                        cache_file.write_bytes(wav_data)
                        cached_files = sorted(cache_dir.glob("*.wav"), key=lambda p: p.stat().st_mtime)
                        for stale in cached_files[:-50]:
                            stale.unlink(missing_ok=True)
                    except OSError:
                        pass
                    return wav_data
            return None
        except Exception as exc:
            logger.warning("Lỗi gọi Gemini TTS (%s), fallback Google TTS.", exc)
            return None

    def synthesize_google_translate_mp3(self, sentence: str) -> Optional[bytes]:
        """
        Fallback giọng đọc chuẩn tiếng Việt (tl=vi) hoặc tiếng Anh (tl=en) qua Google Translate TTS,
        tránh tình trạng Windows không có giọng vi-VN đọc nhầm thành giọng tiếng Anh.
        """
        lang = "en" if str(self.settings.voice_language).lower() == "en" else "vi"
        cache_dir = Path("configs/tts_cache")
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_key = hashlib.sha256(f"gtrans:{lang}:{sentence}".encode("utf-8")).hexdigest()[:20]
        cache_file = cache_dir / f"{cache_key}.mp3"
        if cache_file.exists():
            try:
                return cache_file.read_bytes()
            except OSError:
                pass

        try:
            resp = requests.get(
                "https://translate.google.com/translate_tts",
                params={"ie": "UTF-8", "q": sentence[:200], "tl": lang, "client": "tw-ob"},
                headers={"User-Agent": "Mozilla/5.0"},
                timeout=8.0,
            )
            if resp.status_code == 200 and len(resp.content) > 512:
                try:
                    cache_file.write_bytes(resp.content)
                    cached_mp3 = sorted(cache_dir.glob("*.mp3"), key=lambda p: p.stat().st_mtime)
                    for stale in cached_mp3[:-50]:
                        stale.unlink(missing_ok=True)
                except OSError:
                    pass
                return resp.content
            logger.warning("Google Translate TTS HTTP %s", resp.status_code)
            return None
        except Exception as exc:
            logger.warning("Không gọi được Google Translate TTS (%s).", exc)
            return None


def verify_gemini_api_key(api_key: str, lang: str = "vi", timeout_sec: float = 6.0) -> Tuple[bool, str]:
    """
    Kiểm tra nhanh Google AI Studio API Key bằng endpoint /models?pageSize=1
    (không tiêu tốn token sinh văn bản/TTS).
    Trả về (is_valid, status_message).
    """
    clean = (api_key or "").strip()
    is_en = str(lang).lower() == "en"
    if not clean:
        return False, (
            "Please enter a Google AI Studio API Key first."
            if is_en
            else "Vui lòng nhập Google AI Studio API Key trước khi kiểm tra."
        )
    try:
        resp = requests.get(
            f"{GEMINI_API_BASE}/models?pageSize=1",
            headers={"x-goog-api-key": clean},
            timeout=timeout_sec,
        )
        if resp.status_code == 200:
            return True, (
                "✅ API Key is valid and connected to Google AI Studio!"
                if is_en
                else "✅ API Key hợp lệ! Đã kết nối thành công Google AI Studio."
            )
        if resp.status_code == 429:
            return True, (
                "⚠️ API Key is valid but quota exceeded (HTTP 429) — fallback voice stays active."
                if is_en
                else "⚠️ API Key hợp lệ nhưng đang hết hạn mức (HTTP 429) — hệ thống tự dùng giọng dự phòng."
            )
        if resp.status_code in (400, 401, 403):
            return False, (
                f"❌ Invalid or unauthorized API Key (HTTP {resp.status_code})."
                if is_en
                else f"❌ API Key không hợp lệ hoặc bị từ chối (HTTP {resp.status_code})."
            )
        return False, f"⚠️ HTTP {resp.status_code}: {resp.text[:100]}"
    except Exception as exc:
        return False, (
            f"❌ Connection failed: {exc}"
            if is_en
            else f"❌ Lỗi kết nối Google AI Studio: {exc}"
        )
