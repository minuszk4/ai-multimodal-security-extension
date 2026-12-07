# Thử nghiệm detector Hugging Face ngoài phạm vi đồ án

Gói này đưa `prithivMLmods/Deep-Fake-Detector-v2-Model` vào API backend để có thể chọn model trong extension và so sánh với detector DINOv2. Đây là nhánh thử nghiệm độc lập; báo cáo đồ án tiếp tục trình bày DINOv2 ViT-B/14 + block-DCT làm mô hình Deepfake.

Model trên Hugging Face là bộ phân loại ảnh ViT-Base/16, kích thước vào 224 × 224, có hai nhãn `Realism` và `Deepfake`. Model card công bố checkpoint khoảng 343 MB và giấy phép Apache-2.0. Gói này khóa revision và kiểm tra SHA-256 để tránh tải nhầm phiên bản.

## Cài đặt và tải model

Chạy các lệnh từ thư mục `backend`:

```powershell
# Cài PyTorch theo cấu hình CPU/CUDA của máy từ trang hướng dẫn chính thức.
python -m pip install -r requirements-hf-trial.txt
python scripts/download_hf_deepfake_v2_trial.py
```

Trọng số được lưu trong `moduleDeepfake/weights/hf_deepfake_v2_trial/` và cố ý không đưa vào Git. Nếu đang dùng môi trường CPU/CUDA riêng, xác nhận PyTorch phù hợp trước khi khởi động backend.

## Bật lựa chọn model trong extension

Sao chép nội dung `backend/configs/hf-trial.env.example` vào `backend/.env`, khởi động lại backend, sau đó chọn detector trong phần cài đặt extension. DINOv2 vẫn là mặc định; HF chỉ được dùng khi người thử chọn `hf_deepfake_v2_trial`.

## Giới hạn của lần thử

- Ngưỡng 0,5 là ngưỡng chạy thử, chưa được hiệu chuẩn trên tập triển khai.
- Điểm softmax được trả về như điểm model chưa hiệu chuẩn, không phải xác suất ảnh là deepfake.
- Adapter dùng RetinaFace để lấy crop khuôn mặt và gộp nhiều mặt bằng điểm lớn nhất; mỗi mặt vẫn được trả về riêng.
- Adapter không sinh Grad-CAM.
- Hiệu năng của model cần được đo riêng trên cùng tập test và protocol với DINOv2 trước khi đưa ra kết luận so sánh.
- Thử nghiệm này không được dùng làm bằng chứng kết quả trong báo cáo đồ án.

Nguồn model: [Hugging Face model card](https://huggingface.co/prithivMLmods/Deep-Fake-Detector-v2-Model).
