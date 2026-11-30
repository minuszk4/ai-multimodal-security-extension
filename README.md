# Tiện ích AI phát hiện Deepfake và phishing

Tiện ích Chromium này kết hợp hai mô-đun phân tích riêng: phát hiện Deepfake trên ảnh/video và nhận diện trang phishing. Extension chỉ thu thập dữ liệu khi người dùng bắt đầu quét; backend FastAPI xử lý model, trả trạng thái từng nhánh và bằng chứng giải thích.

## Model được tích hợp

- **Deepfake:** checkpoint seed 42 `xception_frequency_v2_selected.weights.h5` từ gói `archive.zip` được xuất thành `xception_frequency_v2_selected.onnx`. Backend suy luận đầu ra `fused` bằng ONNX Runtime; mỗi crop mặt có kích thước 380 × 380 và ngưỡng ứng dụng 0,5. Điểm này chưa được hiệu chuẩn theo miền web. H5 chỉ làm nguồn xuất model và dựng Grad-CAM tham chiếu. Ảnh không có mặt sẽ trả `NO_DATA`, không bị xem là ảnh thật.
- **Phát hiện mặt:** YuNet chạy trong popup bằng ONNX Runtime Web để loại nhanh frame video không có mặt. Backend dùng RetinaFace bằng ONNX Runtime để chấm riêng tối đa 10 khuôn mặt có hộp phát hiện lớn nhất trong một ảnh/frame, mở rộng từng hộp 30% và tạo crop. Điểm ảnh là điểm cao nhất trong số mặt đã xử lý. Nếu ảnh có hơn 10 mặt, các mặt nhỏ hơn có thể bị bỏ qua; ảnh đám đông chưa được đánh giá đầy đủ. Thời gian lọc client và số frame qua/lọc được ghi trong kết quả video; mục tiêu dưới 25 ms/frame cần được đo trên thiết bị đích trước khi báo cáo như kết quả.
- **Phishing:** `tfidf_full.joblib` phân tích URL cùng HTML đã lọc. Khi HTML thiếu hoặc không dùng được, adapter dùng model URL dự phòng. Heuristic riêng đối chiếu URL với snapshot OpenPhish Community trên máy; chỉ khớp chính xác hostname/đường dẫn/tham số mới được coi là hit, không suy rộng theo tên miền. Những dấu hiệu yếu như URL dài hay từ khóa có trọng số thấp và bị giới hạn theo nhóm. Feed quá 36 giờ được bỏ qua. Điểm heuristic luôn tách khỏi điểm model và không phải xác suất.
- **XAI:** Deepfake dựng Grad-CAM từ graph Keras của checkpoint H5 cho từng mặt nếu tạo được gradient; ONNX vẫn là đường lấy điểm. Bản đồ nhiệt cho thấy vùng ảnh ảnh hưởng tương đối đến điểm model, không phải bằng chứng nhân quả. Phishing trả các đặc trưng đóng góp lớn nhất. Kết quả `MOCK` được đánh dấu riêng và không phải dự đoán model.
- **Quét media:** thao tác bắt đầu từ popup sẽ chuyển sang tab scanner riêng trước khi gửi ảnh/video. Với ảnh, có thể chọn nút **Chọn vùng**, kéo khung như Snipping Tool rồi quét riêng phần đã khoanh; nếu không chọn vùng, model nhận toàn ảnh. Kết quả từng media được lưu theo tab nguồn và hiển thị trong khung kết quả, không phụ thuộc vòng đời của popup.
- **Hợp nhất:** Full Scan chạy hai nhánh song song. Điểm Fusion vẫn tắt vì chưa có tập dữ liệu ghép cặp Deepfake–Phishing để kiểm định và hiệu chuẩn; giao diện hiển thị trạng thái và kết quả từng nhánh, không tự cộng hai điểm.

## Cài đặt backend

Yêu cầu Python 3.11. Từ thư mục `backend`, cài môi trường và chạy API:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
.\.venv\Scripts\python.exe -m uvicorn main:app --reload --port 8000
```

Đặt checkpoint nguồn và artifact suy luận Deepfake tại:

```text
moduleDeepfake/weights/xception_frequency_v2_selected.weights.h5
moduleDeepfake/weights/xception_frequency_v2_selected.onnx
```

Gói Phishing đã nằm trong `modulePhishing/bundle/`. Khi khởi động lần đầu, RetinaFace có thể cần tải model ONNX detector về cache của thư viện. API mặc định chạy cục bộ tại `http://localhost:8000`; không mở backend ra Internet nếu chưa cấu hình xác thực và giới hạn truy cập.

Để bật đối chiếu URL đã được công khai, từ thư mục gốc chạy `backend/.venv/Scripts/python.exe backend/scripts/update_phishing_feed.py`. Snapshot được lưu cục bộ trong `modulePhishing/data/` và bị loại khỏi Git. [OpenPhish Community Feed](https://openphish.com/phishing_feeds.html) cập nhật mỗi 12 giờ; chỉ dùng cho nghiên cứu học thuật/cá nhân theo [điều khoản nguồn](https://www.openphish.com/terms.html) và không phân phối lại dữ liệu. Khi snapshot đã cũ, đối chiếu tự tắt; backend không gửi URL đang quét tới OpenPhish và không mở trang đó. URL gửi tới backend đã được lọc một số giá trị query nhạy cảm, nên các hit cần đúng giá trị đó có thể không khớp.

## Cài extension

1. Mở `chrome://extensions` hoặc `edge://extensions`.
2. Bật Developer mode và chọn **Load unpacked**.
3. Chọn thư mục `extension/`.
4. Mở trang cần quét và bấm nút quét. Nếu API không chạy trên máy cục bộ, extension hỏi xác nhận trước khi gửi dữ liệu trang hoặc media tới endpoint từ xa.

Extension dùng JavaScript thuần, không cần bước build. ONNX Runtime Web và model YuNet được đóng gói cục bộ trong `extension/vendor/`.

## Quyền riêng tư và giới hạn

- HTML snapshot giữ cấu trúc và văn bản cần cho model nhưng bỏ script nội tuyến, thuộc tính sự kiện, giá trị input/textarea/select, cookie và một số giá trị query nhạy cảm. Collector không đọc giá trị người dùng nhập.
- Backend không tải URL trang để chạy JavaScript. Phân tích dựa trên URL và snapshot do extension gửi.
- Video được sàng lọc trong extension; tối đa 10 frame ứng viên được gửi cho một yêu cầu, trên đoạn không quá 120 giây.
- Ngưỡng Deepfake hiện là ngưỡng ứng dụng tạm thời; điểm Deepfake là `MODEL_SCORE_UNCALIBRATED`. Phishing trả `CALIBRATED_PROBABILITY` trong phạm vi cohort nguồn đã ghi trong metadata.

## Tài liệu dự án

- [Tổng quan trạng thái và luồng xử lý](PROJECT_OVERVIEW.md)
- [Phạm vi test, cách chạy và giới hạn đánh giá](TESTING.md)
- [Kiến trúc backend và hợp đồng API](backend/ARCHITECTURE.md)
- [Hướng dẫn model Deepfake](moduleDeepfake/MODEL_ADAPTER_GUIDE.md)
- [Hướng dẫn model Phishing](modulePhishing/MODEL_ADAPTER_GUIDE.md)
