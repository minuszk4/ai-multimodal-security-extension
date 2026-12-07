# Backend phân tích nội dung web

FastAPI cung cấp API cho hai adapter đã cấu hình trong repository:

- Deepfake: mặc định dùng adapter DINOv2 ViT-B/14 + block-DCT với checkpoint Keras tại ../moduleDeepfake/weights/dinov2_frequency_selected.keras. Đặt checkpoint và sidecar .json theo đường dẫn DINOV2_CHECKPOINT_PATH; mã SHA-256 trong sidecar được kiểm tra khi nạp. Ngưỡng mặc định 0.9680013656616211 được chọn bằng Youden J trên validation của checkpoint; DEEPFAKE_THRESHOLD có thể ghi đè và giá trị hiệu lực được trả trong metadata. Điểm sigmoid vẫn là MODEL_SCORE_UNCALIBRATED. Trọng số không nằm trong Git. Có thể chọn model đã khai báo trong /health từ phần Cài đặt của extension.
  Để khôi phục checkpoint từ output Kaggle, chạy `python ../moduleDeepfake/extract_dinov2_checkpoint.py --archive <output.zip>` từ thư mục backend; script xác minh SHA-256 và sinh sidecar provenance.
- Ảnh có nhiều mặt: RetinaFace chấm riêng tối đa 10 khuôn mặt có hộp phát hiện lớn nhất; điểm ảnh là điểm cao nhất trong số mặt đã chấm. API trả bbox, điểm, nhãn và heatmap theo từng mặt nếu Grad-CAM khả dụng. Nếu có hơn 10 mặt, các mặt nhỏ hơn có thể bị bỏ qua; ảnh đám đông chưa được đánh giá.
- Phishing: model chính `tfidf_full_vn_6x.joblib` cùng URL fallback `tfidf_url.joblib`, được chọn/calibrate trong `../modulePhishing/bundle/runtime.json`.
- Heuristic Phishing đối chiếu chính xác URL với snapshot OpenPhish Community ở `../modulePhishing/data/openphish_community.txt`. Tải/cập nhật snapshot bằng `python scripts/update_phishing_feed.py` từ thư mục `backend`. File snapshot bị `.gitignore` loại khỏi Git; feed quá 36 giờ không được dùng. Đối chiếu cục bộ không truy cập URL đang quét. Một số giá trị query nhạy cảm bị lọc trước khi gửi API, nên feed entry phụ thuộc vào giá trị bị lọc có thể không khớp.

## Khởi chạy

Tạo môi trường Python 3.11, cài thư viện và chạy từ thư mục này:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
.\.venv\Scripts\python.exe -m uvicorn main:app --reload --port 8000
```

Lệnh Uvicorn ở trên chỉ lắng nghe loopback; tài liệu API ở `http://localhost:8000/docs`, trạng thái adapter ở `http://localhost:8000/health`. Nếu chạy `python main.py`, đặt `HOST=127.0.0.1` để chỉ mở trên máy cục bộ. `backend/.env.example` để `ALLOWED_ORIGINS=*` cho môi trường phát triển extension unpacked; cấu hình origin cụ thể trước khi triển khai. Không bind `0.0.0.0` hoặc để CORS mở trên mạng không tin cậy nếu chưa có xác thực và giới hạn truy cập.

## Chạy test

Từ thư mục `backend`, chạy:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Test API dùng adapter giả; test artifact nạp model ONNX và bundle Phishing thật trong workspace. Lần chạy ngày 05/12/2026 có 42 test đạt, gồm route Phishing `tfidf_full_vn_6x` và `url_fallback`; đây là kiểm tra kỹ thuật, không đo độ chính xác trên dữ liệu web. Xem [TESTING.md](../TESTING.md) để biết phạm vi, artifact cần khôi phục và giới hạn đánh giá.

## Trạng thái và Fusion

`/health` báo riêng trạng thái Deepfake và Phishing. Model không nạp được, thiếu ảnh/mặt hoặc lỗi suy luận phải giữ trạng thái phù hợp; các trường hợp đó không được đổi thành nhãn “an toàn”. Nhánh Phishing dùng ngưỡng và calibration trong bundle; kết quả có phạm vi cohort nguồn.

Full Scan trả thêm multimodal_fusion: bộ luật ON-4C đối chiếu cảnh báo Phishing, kết quả Deepfake theo từng ảnh, quan hệ ảnh–hành động trong DOM và tùy chọn logit ảnh–chữ từ SigLIP2. Đây là nhãn hội tụ bằng chứng, không phải xác suất. SigLIP2 là tùy chọn; đặt preset cục bộ bằng SIGLIP2_MODEL_DIR hoặc tải preset bằng python scripts/download_siglip2.py. Backend giới hạn tối đa hai phép so khớp ảnh–chữ mỗi lượt.

`FUSION_STRATEGY=disabled` vẫn là cấu hình mặc định cho điểm rủi ro vô hướng của `FusionEngine`; ON-4C tiếp tục trả mức hội tụ bằng chứng dạng phân loại, không phải xác suất. Một artifact thử nghiệm có sẵn tại `models/fusion/paired_fusion_controlled.json`, cùng các dòng điểm đã ghép tại `data/paired_fusion_controlled.csv`. Bộ này ghép độc lập snapshot Phish360 với dự đoán ảnh HiDF để phủ bốn tổ hợp nhãn; nó không khẳng định ảnh có mặt trên trang tương ứng và không đại diện cho tỷ lệ ngoài thực tế. Artifact được giữ ở `READY_FOR_REVIEW`, chưa được bật làm điểm rủi ro đã hiệu chuẩn. Để tạo artifact từ dữ liệu ghép cặp phù hợp với môi trường triển khai, dùng `scripts/train_paired_fusion.py` theo giao thức trong [ARCHITECTURE.md](ARCHITECTURE.md).

Xem [ARCHITECTURE.md](ARCHITECTURE.md) để biết luồng xử lý, hợp đồng API và giới hạn triển khai.
