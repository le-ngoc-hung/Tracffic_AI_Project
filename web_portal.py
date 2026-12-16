from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import os
import re
import subprocess
from functools import lru_cache
import tempfile
from concurrent.futures import Future
from queue import SimpleQueue
from urllib.parse import parse_qs, quote, unquote, urlparse

from jinja2 import Environment, FileSystemLoader, select_autoescape

from core.database import ViolationDatabase, normalize_plate_key
from core.logger import get_app_logger
from core.ticket_pdf import generate_violation_ticket_pdf

logger = get_app_logger("WebPortal")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TEMPLATE_DIR = os.path.join(BASE_DIR, "templates")
VIOLATIONS_DIR = os.path.realpath(os.path.join(BASE_DIR, "violations"))

jinja_env = Environment(
    loader=FileSystemLoader(TEMPLATE_DIR),
    autoescape=select_autoescape(["html", "xml"]),
)

_qt_app = None


def _ensure_qt_app():
    global _qt_app
    # On Windows the native Qt plugin provides access to system fonts.
    if os.name != "nt":
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt6.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        _qt_app = QApplication([])
        return _qt_app
    return app


def _to_evidence_url(file_path: str) -> str:
    if not file_path:
        return ""
    abs_path = os.path.realpath(os.path.join(BASE_DIR, file_path) if not os.path.isabs(file_path) else file_path)
    if not abs_path.startswith(VIOLATIONS_DIR + os.sep) or not os.path.exists(abs_path):
        return ""
    rel = os.path.relpath(abs_path, VIOLATIONS_DIR).replace("\\", "/")
    return "/evidence/" + quote(rel)


@lru_cache(maxsize=4)
def _web_clip(path: str, modified_ns: int) -> bytes:
    # Cache only the browser copy. The original is part of the evidence hash.
    with tempfile.TemporaryDirectory() as folder:
        output = os.path.join(folder, "preview.mp4")
        subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-i", path,
             "-map", "0:v:0", "-c:v", "libx264", "-preset", "veryfast",
             "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-pix_fmt", "yuv420p",
             "-movflags", "+faststart", output],
            check=True, timeout=60, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        with open(output, "rb") as stream:
            return stream.read()


class PortalServer(ThreadingHTTPServer):
    # Qt's font and printer objects must stay on the QApplication thread.
    def __init__(self, *args):
        super().__init__(*args)
        self.pdf_jobs = SimpleQueue()

    def service_actions(self):
        _qt_app.processEvents()
        if self.pdf_jobs.empty():
            return
        result, rec, owner, tariff = self.pdf_jobs.get()
        try:
            with tempfile.TemporaryDirectory() as folder:
                path = os.path.join(folder, "ticket.pdf")
                generate_violation_ticket_pdf(path, rec, owner=owner, tariff=tariff)
                with open(path, "rb") as pdf:
                    data = pdf.read()
            result.set_result(data)
        except Exception as exc:
            result.set_exception(exc)


class PortalRequestHandler(BaseHTTPRequestHandler):
    db = ViolationDatabase()

    def log_message(self, format: str, *args) -> None:
        logger.info("%s - %s", self.address_string(), format % args)

    def _send_bytes(self, status: int, content_type: str, data: bytes, extra_headers: dict | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)

    def _send_json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
        self._send_bytes(status, "application/json; charset=utf-8", body)

    def _build_lookup_items(self, plate: str) -> tuple:
        records = self.db.lookup_violations_by_plate(plate)
        owner = self.db.lookup_vehicle_owner(plate)
        items = []
        for rec in records:
            tariff = self.db.lookup_fine_tariff(rec.violation_type, rec.vehicle_type)
            items.append(
                {
                    "record": rec,
                    "fine_display": tariff.fine_display if tariff else "Theo quy định NĐ 168/2024",
                    "legal_clause": tariff.legal_clause if tariff else "Nghị định 168/2024/NĐ-CP",
                    "image_url": _to_evidence_url(rec.image_path),
                    "plate_crop_url": _to_evidence_url(rec.plate_crop_path),
                    "timeline_url": _to_evidence_url(rec.timeline_path),
                    "clip_url": _to_evidence_url(rec.clip_path),
                }
            )
        return owner, items

    def _send_clip(self, target: str) -> None:
        try:
            data = _web_clip(target, os.stat(target).st_mtime_ns)
        except (OSError, subprocess.SubprocessError):
            logger.exception("Cannot prepare video preview")
            self._send_json(500, {"error": "Không thể tạo bản xem video. Kiểm tra FFmpeg và tệp gốc."})
            return
        size = len(data)
        headers = {"Accept-Ranges": "bytes", "Cache-Control": "private, no-cache"}
        match = re.fullmatch(r"bytes=(\d{0,20})-(\d{0,20})", self.headers.get("Range", ""))
        if not match or not any(match.groups()):
            self._send_bytes(200, "video/mp4", data, headers)
            return
        first, last = match.groups()
        start = int(first) if first else max(0, size - int(last))
        end = min(size - 1, int(last)) if first and last else size - 1
        if start > end:
            headers["Content-Range"] = f"bytes */{size}"
            self._send_bytes(416, "video/mp4", b"", headers)
            return
        headers["Content-Range"] = f"bytes {start}-{end}/{size}"
        self._send_bytes(206, "video/mp4", data[start:end + 1], headers)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)

        if path == "/":
            plate = (qs.get("plate", [""])[0] or "").strip().upper()
            stats = self.db.get_portal_summary_stats()
            owner = None
            results = []
            if plate:
                owner, results = self._build_lookup_items(plate)
            tmpl = jinja_env.get_template("lookup.html")
            html_out = tmpl.render(
                query=plate,
                stats=stats,
                owner=owner,
                results=results,
            ).encode("utf-8")
            self._send_bytes(HTTPStatus.OK, "text/html; charset=utf-8", html_out)
            return

        if path == "/api/stats":
            self._send_json(HTTPStatus.OK, self.db.get_portal_summary_stats())
            return

        if path == "/api/lookup":
            plate = (qs.get("plate", [""])[0] or "").strip()
            if not plate:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Thiếu tham số ?plate="})
                return
            owner, items = self._build_lookup_items(plate)
            self._send_json(
                HTTPStatus.OK,
                {
                    "query": plate,
                    "normalized_key": normalize_plate_key(plate),
                    "owner": {
                        "plate_display": owner.plate_display,
                        "owner_name": owner.owner_name,
                        "vehicle_brand": owner.vehicle_brand,
                        "vehicle_color": owner.vehicle_color,
                        "address": owner.address,
                    }
                    if owner
                    else None,
                    "count": len(items),
                    "violations": [
                        {
                            "id": it["record"].id,
                            "timestamp": it["record"].timestamp,
                            "camera_id": it["record"].camera_id,
                            "vehicle_type": it["record"].vehicle_type,
                            "plate_number": it["record"].plate_number,
                            "speed_kmh": it["record"].speed_kmh,
                            "violation_type": it["record"].violation_type,
                            "verification_status": it["record"].verification_status,
                            "trigger_reason": it["record"].trigger_reason,
                            "fine_display": it["fine_display"],
                            "legal_clause": it["legal_clause"],
                            "evidence_hash": it["record"].evidence_hash,
                            "image_url": it["image_url"],
                            "plate_crop_url": it["plate_crop_url"],
                            "timeline_url": it["timeline_url"],
                            "clip_url": it["clip_url"],
                            "pdf_url": f"/api/ticket/{it['record'].id}/pdf",
                        }
                        for it in items
                    ],
                },
            )
            return

        if path.startswith("/api/ticket/") and path.endswith("/pdf"):
            parts = path.strip("/").split("/")
            if len(parts) == 4 and parts[2].isdigit():
                record_id = int(parts[2])
                recs = self.db.query_violations(record_id=record_id, limit=1)
                if not recs or recs[0].verification_status == "BÁO NHẦM (ĐÃ HỦY)":
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Không tìm thấy hồ sơ vi phạm hợp lệ."})
                    return
                rec = recs[0]
                owner = self.db.lookup_vehicle_owner(rec.plate_number)
                tariff = self.db.lookup_fine_tariff(rec.violation_type, rec.vehicle_type)
                result = Future()
                self.server.pdf_jobs.put((result, rec, owner, tariff))
                try:
                    pdf_bytes = result.result(timeout=30)
                except Exception:
                    logger.exception("PDF generation failed")
                    self._send_json(500, {"error": "Không thể tạo giấy phạt."})
                    return
                filename = f"giay_phat_{rec.id}.pdf"
                self._send_bytes(
                    HTTPStatus.OK,
                    "application/pdf",
                    pdf_bytes,
                    extra_headers={"Content-Disposition": f'inline; filename="{filename}"'},
                )
                return

        if path.startswith("/evidence/"):
            rel_path = unquote(path[len("/evidence/") :])
            target = os.path.realpath(os.path.join(VIOLATIONS_DIR, rel_path))
            if not target.startswith(VIOLATIONS_DIR + os.sep) or not os.path.isfile(target):
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Không tìm thấy tệp bằng chứng."})
                return
            if target.lower().endswith(".mp4"):
                self._send_clip(target)
                return
            mime, _ = mimetypes.guess_type(target)
            with open(target, "rb") as f:
                data = f.read()
            self._send_bytes(HTTPStatus.OK, mime or "application/octet-stream", data)
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Endpoint không tồn tại."})


def run_portal(host: str = "127.0.0.1", port: int = 8000) -> None:
    global _qt_app
    _qt_app = _ensure_qt_app()
    server = PortalServer((host, port), PortalRequestHandler)
    print(f"[WebPortal] Cong Tra Cuu Phat Nguoi dang chay tai: http://{host}:{port}")
    try:
        server.serve_forever(poll_interval=0.1)
    except KeyboardInterrupt:
        print("\n[WebPortal] Dang dung server...")
        server.server_close()


if __name__ == "__main__":
    run_portal()
