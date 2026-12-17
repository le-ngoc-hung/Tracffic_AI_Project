# 🚦 Hệ Thống Giám Sát Giao Thông Thông Minh, Nhận Diện Biển Số ANPR & Xử Lý Phạt Nguội (DACN2)

Hệ thống AI giám sát giao thông đa kịch bản sử dụng **Multi-model YOLOv8 + ONNX Runtime + ByteTrack**, tích hợp nhận diện biển số thực tế bằng **RapidOCR (PaddleOCR ONNX)**, hiệu chuẩn tốc độ **Homography (km/h)**, tự động hóa bắt lỗi theo **biển báo giao thông Việt Nam**, cơ sở dữ liệu quan hệ **SQLite**, xuất **Biên bản Phạt nguội PDF (A4)** và **Cổng Tra cứu Phạt nguội Trực tuyến** chạy song song với ứng dụng Desktop **PyQt6**.

---

## 🏗️ Kiến trúc thư mục dự án

```text
Traffic_AI_Project/
├── benchmarks/
│   ├── test_*.py                         # Kiểm thử luật giao thông, giọng đọc và giao diện
│   ├── evaluate_system.py                # Bộ kiểm thử & đo lường chất lượng 7 tiêu chí độc lập
│   ├── evaluation_results.json           # Kết quả đo lường định lượng (JSON)
│   └── BAO_CAO_DANH_GIA_CHAT_LUONG.md    # Báo cáo đối chiếu KPI mục tiêu vs Kết quả thực tế
├── configs/
│   ├── ai_settings.json                  # Ngôn ngữ và giọng đọc, khóa API lưu riêng trong .env
│   └── camera_configs.json               # Cấu hình Vạch đếm, ROI, Homography Quad, chiều làn đường
├── core/
│   ├── ai_voice_narrator.py              # Hàng đợi cảnh báo, phát và dừng âm thanh
│   ├── voice_phrases.py                  # Nội dung cảnh báo tiếng Việt và tiếng Anh
│   ├── voice_provider.py                 # Tạo câu đọc và âm thanh qua Gemini hoặc Google TTS
│   ├── voice_settings.py                 # Đọc và lưu cài đặt giọng nói
│   ├── config_manager.py                 # Quản lý & kiểm tra hợp lệ cấu hình từng Camera
│   ├── records.py                        # Kiểu dữ liệu và chuẩn hóa biển số
│   ├── db_schema.py                      # Tạo bảng, cập nhật cấu trúc và dữ liệu ban đầu
│   ├── database.py                       # SQLite quan hệ (violations, vehicle_registry, fine_tariffs) & CSV
│   ├── detector.py                       # YOLO nhận diện xe, biển báo và ByteTrack theo dõi xe
│   ├── intel_inference.py                # Suy luận với OpenVINO
│   ├── health_monitor.py                 # Giám sát dung lượng ổ đĩa & tự động dọn bằng chứng hết hạn
│   ├── logger.py                         # Ghi log xoay vòng (RotatingFileHandler) tại logs/
│   ├── plate_anpr.py                     # Định vị, đọc biển số và tổng hợp kết quả OCR
│   ├── evidence.py                       # Lưu ảnh, chuỗi ảnh, clip và mã SHA-256
│   ├── renderer.py                       # Vẽ HUD, phân biệt tốc độ đã hiệu chuẩn vs ước tính (~)
│   ├── stream_reader.py                  # Đọc video MP4 / luồng RTSP/HTTP/Webcam thời gian thực
│   ├── ticket_pdf.py                     # Xuất Biên bản / Thông báo Phạt nguội PDF khổ A4
│   ├── motion_analysis.py                # Hiệu chỉnh phối cảnh, tốc độ, hướng đi và góc rẽ
│   ├── road_profile.py                   # Ước lượng làn và hướng từ video
│   └── tracker_analytics.py              # Theo dõi lịch sử, đếm xe, xét luật và tạo sự kiện
├── scripts/
│   └── export_models_onnx.py             # Chuyển đổi trọng số YOLOv8 (.pt -> .onnx) tối ưu CPU
├── templates/
│   └── lookup.html                       # Giao diện Web Cổng Tra cứu Phạt nguội cho người dân
├── ui/
│   ├── inference_worker.py               # Luồng xử lý AI chạy ngầm (QThread) chống đơ giao diện
│   ├── video_canvas.py                   # Widget hiển thị video & vẽ Vạch đếm / Vùng ROI / Phân làn bằng chuột
│   ├── playback.py                       # Điều phối nhịp phát khung hình
│   ├── dialogs/                          # camera.py, registry.py, review.py, settings.py
│   ├── window_layout.py                  # Dựng thanh công cụ, khung video, bảng và các tab
│   ├── dark.qss                          # Kiểu hiển thị chung của Qt
│   ├── options.py                        # Lựa chọn hướng xe và trạng thái duyệt
│   ├── camera_controls.py                # Chuyển camera, vẽ vùng và hiệu chỉnh
│   ├── violation_panel.py                # Cảnh báo, danh sách, xem trước và xuất hồ sơ
│   └── main_window.py                    # Khởi tạo, kết nối tín hiệu, ngôn ngữ và đóng ứng dụng
├── main.py                               # Điểm khởi chạy ứng dụng Desktop (PyQt6)
├── web_portal.py                         # Máy chủ Web & REST API Cổng Tra cứu Phạt nguội (cổng 8000)
├── requirements.txt                      # Danh sách thư viện phụ thuộc
└── run_app.bat                           # Script chạy nhanh ứng dụng trên Windows
```

---

## ✨ Các tính năng nổi bật

1. **Suy luận AI đa mô hình & Tối ưu CPU (`ONNX Runtime`):**
   * Kết hợp mô hình phát hiện phương tiện chuẩn (`yolov8s.onnx`), phương tiện đặc thù Việt Nam (`vehicle_model`), biển báo đường bộ Việt Nam (`sign_model`) và định vị biển số (`plate_model`).
   * Theo dõi đa đối tượng bằng **ByteTrack** (Kalman Filter + ghép nối 2 bước IoU) giúp giữ ổn định mã định danh `Track ID` qua các khung hình.
2. **Tự động hóa giám sát theo Biển báo AI & Hiệu chuẩn Homography:**
   * Tự động kích hoạt bắt lỗi khi phát hiện biển báo thực tế trên video:
     * **Cấm rẽ trái / rẽ phải** (`P.123a`, `P.103c`, `P.137`).
     * **Cấm xe tải** đi vào tuyến đường cấm (`P.106a`).
     * **Dừng, đỗ xe trái phép** trong vùng cấm (`P.130`, `P.131a/b/c`).
     * **Giới hạn tốc độ** (`P.127`) và **Đi ngược chiều / Lấn làn** theo chiều đường đã cấu hình.
   * Hiệu chuẩn tốc độ thực tế (`km/h`) thông qua ma trận phối cảnh **Homography** 4 điểm mặt đường; tự động gắn nhãn `~` cho tốc độ ước tính khi chưa hiệu chuẩn.
3. **ANPR trung thực & Quy trình Kiểm duyệt thủ công (Human-in-the-loop):**
   * Dùng **RapidOCR (PaddleOCR ONNX)** đọc biển số 1 dòng và 2 dòng, lưu độ tin cậy (`plate_conf`) và đánh dấu `KHÔNG ĐỌC ĐƯỢC` (`UNREADABLE`) khi ảnh mờ/quá xa.
   * Lưu đầy đủ bằng chứng gồm: ảnh toàn cảnh, ảnh cắt biển số, chuỗi khung hình **Before – During – After**, đoạn clip `.mp4` và mã toàn vẹn **SHA-256**.
   * Hỗ trợ cán bộ kiểm duyệt sửa lại biển số, loại lỗi, xác nhận vi phạm hoặc đánh dấu báo nhầm trực tiếp trên giao diện.
4. **Cơ sở dữ liệu quan hệ & Xuất Biên bản Phạt nguội PDF (A4):**
   * CSDL SQLite (`violations/traffic_violations.db`) gồm 3 bảng quan hệ:
     * `violations`: Hồ sơ vi phạm & truy vết kiểm toán.
     * `vehicle_registry`: Danh bạ đăng ký phương tiện giả lập (ánh xạ từ biển số chuẩn hóa ra thông tin chủ xe, kèm giao diện CRUD `🚗 Chủ xe`).
     * `fine_tariffs`: Bảng mức tiền phạt và căn cứ pháp lý tham khảo theo **Nghị định 168/2024/NĐ-CP**.
   * Xuất trực tiếp **Thông báo Vi phạm Hành chính (PDF khổ A4)** đính kèm thông tin chủ xe, mức phạt, 3 ảnh bằng chứng và mã băm SHA-256.
5. **Cổng Web Tra cứu Phạt nguội Trực tuyến (`web_portal.py`):**
   * Đọc chung trực tiếp CSDL SQLite với ứng dụng Desktop.
   * Hỗ trợ người dân tra cứu theo biển số xe (tự chuẩn hóa dấu gạch ngang/dấu chấm), xem ảnh/video bằng chứng và tải trực tiếp Biên bản PDF.
   * Cung cấp các endpoint REST JSON (`/api/lookup?plate=...`, `/api/stats`, `/api/ticket/<id>/pdf`).

---

## 🚀 Hướng dẫn cài đặt và chạy (Windows PowerShell)

### 1. Cài đặt thư viện
```powershell
python -m pip install -r requirements.txt
```

### 2. Chạy ứng dụng Desktop (Trạm giám sát AI & Cán bộ kiểm duyệt)
```powershell
python main.py
```
*(Nếu dùng virtual environment riêng, thay `python` bằng đường dẫn tới `python.exe` trong `.venv` hoặc chạy `run_app.bat`).*

### 3. Chạy Cổng Web Tra cứu Phạt nguội
Mở một terminal tại thư mục dự án và chạy:
```powershell
python web_portal.py
```
Sau đó mở trình duyệt truy cập: **`http://127.0.0.1:8000`**

### 4. Chạy song song cả App Desktop và Web Tra cứu trong 1 lệnh PowerShell
```powershell
Start-Process "python" -ArgumentList "web_portal.py" -WorkingDirectory "$PWD"; python main.py
```

### Kiểm thử nhanh sau khi sửa mã

Bộ kiểm thử dùng dữ liệu tạm và không cần mở camera. Lệnh sau chạy từ thư mục gốc với môi trường Python của dự án đã kích hoạt.

```powershell
python -m unittest discover -s benchmarks -p "test_*.py"
```

### 5. Chạy bộ kiểm thử & đo lường chất lượng (Benchmark Suite)
```powershell
python benchmarks/evaluate_system.py
```
Xem chi tiết kết quả đánh giá tại [benchmarks/BAO_CAO_DANH_GIA_CHAT_LUONG.md](benchmarks/BAO_CAO_DANH_GIA_CHAT_LUONG.md).
