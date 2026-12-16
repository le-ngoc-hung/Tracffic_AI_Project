import base64
from datetime import datetime
import html
import os
from typing import Optional

from PyQt6.QtCore import QMarginsF
from PyQt6.QtGui import QPageLayout, QPageSize, QTextDocument
from PyQt6.QtPrintSupport import QPrinter

from core.database import FineTariff, VehicleOwner, ViolationRecord


def _image_to_data_uri(path: str) -> str:
    """Read an image file and encode it as an inline data URI for QTextDocument PDF rendering."""
    if not path or not os.path.exists(path):
        return ""
    ext = os.path.splitext(path)[1].lower().lstrip(".")
    mime = "png" if ext == "png" else "jpeg"
    try:
        with open(path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode("ascii")
        return f"data:image/{mime};base64,{b64}"
    except OSError:
        return ""


def generate_violation_ticket_pdf(
    output_path: str,
    record: ViolationRecord,
    owner: Optional[VehicleOwner] = None,
    tariff: Optional[FineTariff] = None,
    camera_location: str = "",
) -> str:
    """
    Generate an A4 administrative violation notice (Biên bản / Thông báo phạt nguội) PDF
    combining AI detection telemetry, mapped vehicle owner details, fine tariff, and evidence images.
    """
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    esc = html.escape
    now_str = datetime.now().strftime("%d/%m/%Y %H:%M")
    case_code = f"PN-{record.id or 0:05d}-{record.camera_id.replace(' ', '')}"

    loc_text = camera_location.strip() or f"Camera giám sát {record.camera_id}"
    speed_note = "Đã hiệu chuẩn BEV" if record.is_speed_calibrated else "Ước tính (~)"
    hash_display = record.evidence_hash if record.evidence_hash else "Chưa tạo mã băm"

    if owner is not None:
        owner_block = f"""
        <table class="info-table">
            <tr><td class="lbl">Chủ phương tiện:</td><td><b>{esc(owner.owner_name)}</b></td>
                <td class="lbl">CCCD / MST:</td><td>{esc(owner.cccd or '---')}</td></tr>
            <tr><td class="lbl">Số điện thoại:</td><td>{esc(owner.phone or '---')}</td>
                <td class="lbl">Nhãn hiệu / Màu:</td><td>{esc(owner.vehicle_brand or '---')} ({esc(owner.vehicle_color or '---')})</td></tr>
            <tr><td class="lbl">Địa chỉ đăng ký:</td><td colspan="3">{esc(owner.address or '---')}</td></tr>
        </table>
        """
    else:
        owner_block = """
        <div class="notice-muted">
            Chưa có dữ liệu chủ phương tiện khớp với biển số này trong CSDL Đăng ký xe (<code>vehicle_registry</code>).
            Cán bộ có thể tra cứu bổ sung hoặc đăng ký mẫu trong mục <b>CSDL Chủ xe</b>.
        </div>
        """

    fine_amount = tariff.fine_display if tariff else "Theo quy định hiện hành (Cần đối chiếu)"
    legal_clause = tariff.legal_clause if tariff else "Nghị định 168/2024/NĐ-CP"

    main_img_uri = _image_to_data_uri(record.image_path)
    plate_img_uri = _image_to_data_uri(record.plate_crop_path)
    timeline_img_uri = _image_to_data_uri(record.timeline_path)

    evidence_html = ""
    if main_img_uri or plate_img_uri:
        evidence_html += "<table class='img-table' style='page-break-inside: avoid;'><tr>"
        if main_img_uri:
            evidence_html += (
                f"<td style='width:66%; vertical-align:top;'>"
                f"<div class='img-cap'>1. Ảnh toàn cảnh thời điểm vi phạm</div>"
                f"<img src='{main_img_uri}' width='355'/>"
                f"</td>"
            )
        if plate_img_uri:
            evidence_html += (
                f"<td style='width:34%; vertical-align:top;'>"
                f"<div class='img-cap'>2. Ảnh cắt biển số (ANPR)</div>"
                f"<img src='{plate_img_uri}' width='175'/>"
                f"<div class='plate-badge'>{esc(record.plate_number)}</div>"
                f"</td>"
            )
        evidence_html += "</tr></table>"

    if timeline_img_uri:
        evidence_html += (
            f"<div style='margin-top:6px; page-break-inside: avoid;'>"
            f"<div class='img-cap'>3. Chuỗi khung hình Trước - Trong - Sau vi phạm (Before / During / After)</div>"
            f"<img src='{timeline_img_uri}' width='580'/>"
            f"</div>"
        )

    html_doc = f"""
    <!DOCTYPE html>
    <html>
    <head>
    <meta charset="utf-8"/>
    <style>
        body {{
            font-family: 'Segoe UI', Arial, sans-serif;
            font-size: 9.5pt;
            color: #111111;
            line-height: 1.3;
        }}
        .header-table {{
            width: 100%;
            border-collapse: collapse;
            margin-bottom: 6px;
        }}
        .header-left {{
            width: 46%;
            text-align: center;
            vertical-align: top;
            font-size: 9pt;
            padding-right: 14px;
        }}
        .header-right {{
            width: 54%;
            text-align: center;
            vertical-align: top;
            font-size: 9pt;
            padding-left: 14px;
        }}
        .title-box {{
            text-align: center;
            margin: 5px 0 8px 0;
            padding: 6px;
            border-top: 1.5px solid #111111;
            border-bottom: 1.5px solid #111111;
            background-color: #ffffff;
        }}
        .title-main {{
            font-size: 12.5pt;
            font-weight: bold;
            color: #111111;
            margin: 0;
        }}
        .title-sub {{
            font-size: 9pt;
            color: #333333;
            margin-top: 2px;
        }}
        .sec-title {{
            font-size: 10pt;
            font-weight: bold;
            color: #111111;
            background-color: #f2f2f2;
            padding: 3px 8px;
            margin-top: 7px;
            margin-bottom: 4px;
            border-left: 3px solid #111111;
        }}
        .info-table {{
            width: 100%;
            border-collapse: collapse;
            margin-bottom: 4px;
        }}
        .info-table td {{
            border: 1px solid #888888;
            padding: 3.5px 6px;
            font-size: 9pt;
        }}
        .info-table td.lbl {{
            width: 21%;
            background-color: #f7f7f7;
            color: #111111;
            font-weight: bold;
        }}
        .violation-highlight {{
            color: #111111;
            font-weight: bold;
        }}
        .fine-highlight {{
            color: #111111;
            font-weight: bold;
        }}
        .notice-muted {{
            border: 1px dashed #666666;
            background-color: #fafafa;
            padding: 8px;
            color: #333333;
            font-size: 9pt;
        }}
        .img-table {{
            width: 100%;
            border-collapse: collapse;
        }}
        .img-table td {{
            padding: 4px;
            text-align: center;
            border: 1px solid #999999;
        }}
        .img-cap {{
            font-size: 8.5pt;
            font-weight: bold;
            color: #111111;
            margin-bottom: 4px;
        }}
        .plate-badge {{
            margin-top: 6px;
            display: inline-block;
            padding: 3px 10px;
            border: 1.5px solid #111111;
            background-color: #f5f5f5;
            color: #111111;
            font-weight: bold;
            font-size: 11pt;
        }}
        .footer-audit {{
            margin-top: 10px;
            padding: 6px 8px;
            background-color: #f7f7f7;
            border: 1px solid #999999;
            font-size: 8pt;
            color: #222222;
        }}
        .sign-table {{
            width: 100%;
            margin-top: 12px;
        }}
        .sign-table td {{
            width: 50%;
            text-align: center;
            vertical-align: top;
            font-size: 9.5pt;
        }}
    </style>
    </head>
    <body>
        <table class="header-table">
            <tr>
                <td class="header-left">
                    <b>TRUNG TÂM GIÁM SÁT GIAO THÔNG AI</b><br/>
                    <span>Hệ thống Phát hiện &amp; Xử lý Phạt nguội</span><br/>
                    <span>Số hồ sơ: <b>{esc(case_code)}</b></span>
                </td>
                <td class="header-right">
                    <b>CỘNG HÒA XÃ HỘI CHỦ NGHĨA VIỆT NAM</b><br/>
                    <b><u>Độc lập - Tự do - Hạnh phúc</u></b><br/>
                    <i>Ngày lập biên bản: {esc(now_str)}</i>
                </td>
            </tr>
        </table>

        <div class="title-box">
            <div class="title-main">THÔNG BÁO VI PHẠM HÀNH CHÍNH VỀ TRẬT TỰ AN TOÀN GIAO THÔNG</div>
            <div class="title-sub">(Trích xuất từ hệ thống camera giám sát AI &amp; nhận diện biển số ANPR)</div>
        </div>

        <div class="sec-title">I. THÔNG TIN CHỦ PHƯƠNG TIỆN (ÁNH XẠ TỪ CSDL ĐĂNG KÝ XE)</div>
        {owner_block}

        <div class="sec-title">II. THÔNG TIN VI PHẠM &amp; MỨC PHẠT DỰ KIẾN</div>
        <table class="info-table">
            <tr>
                <td class="lbl">Biển số xe:</td>
                <td><b>{esc(record.plate_number)}</b> ({esc(record.plate_status)} - {record.plate_conf*100:.1f}%)</td>
                <td class="lbl">Loại phương tiện:</td>
                <td>{esc(record.vehicle_type)} (Track #{record.track_id})</td>
            </tr>
            <tr>
                <td class="lbl">Thời gian vi phạm:</td>
                <td>{esc(record.timestamp)}</td>
                <td class="lbl">Vị trí / Camera:</td>
                <td>{esc(loc_text)}</td>
            </tr>
            <tr>
                <td class="lbl">Hành vi vi phạm:</td>
                <td class="violation-highlight">{esc(record.violation_type)}</td>
                <td class="lbl">Tốc độ ghi nhận:</td>
                <td>{record.speed_kmh:.1f} km/h ({esc(speed_note)})</td>
            </tr>
            <tr>
                <td class="lbl">Căn cứ pháp lý:</td>
                <td>{esc(legal_clause)}</td>
                <td class="lbl">Mức phạt dự kiến:</td>
                <td class="fine-highlight">{esc(fine_amount)}</td>
            </tr>
            <tr>
                <td class="lbl">Lý do kích hoạt AI:</td>
                <td colspan="3">{esc(record.trigger_reason or '---')}</td>
            </tr>
            <tr>
                <td class="lbl">Trạng thái duyệt:</td>
                <td colspan="3"><b>{esc(record.verification_status)}</b></td>
            </tr>
        </table>

        <div class="sec-title">III. HÌNH ẢNH BẰNG CHỨNG XÁC THỰC</div>
        {evidence_html or '<div class="notice-muted">Không có hình ảnh đính kèm.</div>'}

        <div class="footer-audit">
            <b>Chứng thực toàn vẹn dữ liệu (Digital Audit Trail):</b><br/>
            • <b>Model AI:</b> {esc(record.model_version)}<br/>
            • <b>Mã băm toàn vẹn (SHA-256):</b> <code>{esc(hash_display)}</code>
        </div>

        <table class="sign-table">
            <tr>
                <td>
                    <b>CÁN BỘ KIỂM DUYỆT HỒ SƠ</b><br/>
                    <i>(Ký, ghi rõ họ tên)</i>
                </td>
                <td>
                    <b>XÁC NHẬN CỦA CHỦ PHƯƠNG TIỆN</b><br/>
                    <i>(Khi đến giải quyết vi phạm)</i>
                </td>
            </tr>
        </table>
    </body>
    </html>
    """

    printer = QPrinter(QPrinter.PrinterMode.HighResolution)
    printer.setOutputFormat(QPrinter.OutputFormat.PdfFormat)
    printer.setOutputFileName(output_path)
    layout = QPageLayout(
        QPageSize(QPageSize.PageSizeId.A4),
        QPageLayout.Orientation.Portrait,
        QMarginsF(10, 10, 10, 10),
        QPageLayout.Unit.Millimeter,
    )
    printer.setPageLayout(layout)

    doc = QTextDocument()
    doc.setHtml(html_doc)
    doc.print(printer)
    return output_path
