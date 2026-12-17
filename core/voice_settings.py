"""Configuration and local persistence for speech settings."""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict

from core.logger import get_app_logger

logger = get_app_logger("ai_narrator")

DEFAULT_GOOGLE_AI_API_KEY = os.environ.get("GOOGLE_AI_API_KEY", "").strip()
ENV_FILE_PATH = ".env"
AI_SETTINGS_PATH = "configs/ai_settings.json"


@dataclass
class AISettings:
    google_ai_api_key: str = DEFAULT_GOOGLE_AI_API_KEY
    text_model: str = "models/gemini-3.5-flash"
    tts_model: str = "models/gemini-2.5-flash-preview-tts"
    tts_voice: str = "Aoede"
    voice_enabled: bool = True
    use_ai_text_polish: bool = True
    use_ai_tts_audio: bool = True
    cooldown_seconds: float = 8.0
    ui_language: str = "vi"
    voice_language: str = "vi"
    speech_rate: float = 1.0


def _read_api_key_from_env_file(env_path: str = ENV_FILE_PATH) -> str:
    """Đọc GEMINI_API_KEY hoặc GOOGLE_AI_API_KEY từ file .env."""
    p = Path(env_path)
    if not p.exists():
        return ""
    try:
        candidates: Dict[str, str] = {}
        for raw_line in p.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            key_name = k.strip()
            if key_name in ("GEMINI_API_KEY", "GOOGLE_AI_API_KEY"):
                clean_val = v.strip().strip("\"'")
                if clean_val and clean_val != "your_google_ai_studio_api_key_here":
                    candidates[key_name] = clean_val
        return candidates.get("GEMINI_API_KEY") or candidates.get("GOOGLE_AI_API_KEY") or ""
    except Exception as exc:
        logger.warning("Không đọc được %s (%s).", env_path, exc)
        return ""


def save_api_key_to_env(api_key: str, env_path: str = ENV_FILE_PATH) -> None:
    """Lưu API Key vào file .env (thay thế GEMINI_API_KEY hoặc thêm mới, giữ nguyên dòng khác)."""
    clean_key = (api_key or "").strip()
    p = Path(env_path)
    lines = p.read_text(encoding="utf-8").splitlines() if p.exists() else []
    out_lines = []
    replaced = False
    for raw_line in lines:
        stripped = raw_line.strip()
        if stripped.startswith("GEMINI_API_KEY="):
            if not replaced:
                out_lines.append(f"GEMINI_API_KEY={clean_key}")
                replaced = True
        elif stripped.startswith("GOOGLE_AI_API_KEY="):
            continue
        else:
            out_lines.append(raw_line)
    if not replaced:
        if not out_lines:
            out_lines.append("# Google AI Studio (Gemini) API Key — KHÔNG commit file này lên Git (đã nằm trong .gitignore)")
        out_lines.append(f"GEMINI_API_KEY={clean_key}")
    p.write_text("\n".join(out_lines).rstrip() + "\n", encoding="utf-8")
    if clean_key:
        os.environ["GEMINI_API_KEY"] = clean_key
    else:
        os.environ.pop("GEMINI_API_KEY", None)
        os.environ.pop("GOOGLE_AI_API_KEY", None)


def load_ai_settings(path: str = AI_SETTINGS_PATH, env_path: str = ENV_FILE_PATH) -> AISettings:
    """Đọc cấu hình từ configs/ai_settings.json và lấy API Key từ .env / biến môi trường."""
    settings = AISettings()
    file_path = Path(path)
    if file_path.exists():
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            if isinstance(raw, dict):
                for key, val in raw.items():
                    if hasattr(settings, key):
                        setattr(settings, key, val)
        except Exception as exc:
            logger.warning("Không đọc được %s (%s), dùng mặc định.", path, exc)
    else:
        save_ai_settings(settings, path, env_path=env_path)

    dot_env_key = _read_api_key_from_env_file(env_path)
    env_key = os.environ.get("GEMINI_API_KEY", "").strip() or os.environ.get("GOOGLE_AI_API_KEY", "").strip()
    if dot_env_key:
        settings.google_ai_api_key = dot_env_key
    elif env_key:
        settings.google_ai_api_key = env_key
    elif not settings.google_ai_api_key:
        settings.google_ai_api_key = DEFAULT_GOOGLE_AI_API_KEY
    return settings


def save_ai_settings(settings: AISettings, path: str = AI_SETTINGS_PATH, env_path: str = ENV_FILE_PATH) -> None:
    """Lưu cấu hình AI xuống JSON (tách API Key sang .env để không lộ key trong file JSON)."""
    api_key = (settings.google_ai_api_key or "").strip()
    if api_key or Path(env_path).exists():
        save_api_key_to_env(api_key, env_path=env_path)

    payload = asdict(settings)
    payload["google_ai_api_key"] = ""
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
