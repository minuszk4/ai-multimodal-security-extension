# Kiểm thử dự án

Tài liệu này phân biệt kiểm thử kỹ thuật của mã nguồn với đánh giá chất lượng mô hình. Một bài test API chạy đúng chỉ xác nhận hợp đồng và luồng xử lý; nó không chứng minh bộ phân loại nhận diện đúng trên dữ liệu thực tế.

## Chạy bộ test tự động

Tạo môi trường và cài các thư viện backend theo [backend/README.md](backend/README.md). Sau đó chạy từ thư mục `backend`:

```powershell
Set-Location backend
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Bộ test dùng `unittest`, `FastAPI TestClient` và Node.js (`node --check`) nếu Node có sẵn. Test API thay adapter bằng adapter giả để kết quả lặp lại được và không gọi mạng. Test artifact dùng ONNX Runtime cùng model Phishing thật trong workspace.

## Phạm vi hiện được kiểm tra

| Nhóm | Nội dung |
|---|---|
| URL và dữ liệu Phishing | Chuẩn hóa URL, đặc trưng URL/DOM/text, giới hạn payload, loại query/user-info nhạy cảm, ngưỡng heuristic và tách riêng điểm heuristic với điểm model. Feed OpenPhish và giới hạn tuổi snapshot chưa được kiểm thử tự động. |
| API và nhiều khuôn mặt | Health check; Phishing trả đúng loại điểm và không lộ query secret; Deepfake trả điểm không hiệu chuẩn; từ chối scheme sai, media video ở endpoint ảnh và yêu cầu quá 10 ảnh. Kiểm thử adapter mô phỏng hai mặt, chấm riêng và lấy điểm rủi ro cao nhất; chưa kiểm tra ảnh có hơn 10 mặt. |
| Trạng thái và Fusion | Lỗi/thiếu model, `NO_DATA`, `MOCK`, XAI, nhánh bị thiếu và việc không tạo điểm Fusion khi chưa được kiểm định. |
| Artifact thật | Nạp model ONNX Deepfake trên CPU, kiểm tra shape `[1, 380, 380, 3]` và đầu ra hữu hạn; nạp bundle Phishing và kiểm tra cả đường `tfidf_full` lẫn `url_fallback`. |
| Extension | Đường dẫn file trong manifest và popup, các runtime asset cục bộ, cú pháp JavaScript của popup/content script/service worker. Việc quét media chuyển sang tab riêng và lưu kết quả cần kiểm tra lại thủ công trên trình duyệt sau thay đổi giao diện. |

Test ONNX đưa tensor toàn số 0 vào graph để kiểm tra khả năng nạp và hợp đồng đầu vào/đầu ra. Giá trị tạo ra từ tensor này không có ý nghĩa phân loại. Test bundle Phishing chỉ kiểm tra model nạp được, chọn đúng route, trả loại điểm và score trong miền hợp lệ; không chấm nhãn đúng/sai.

Đối chiếu OpenPhish Community Feed hiện chưa có ca tự động riêng. Snapshot đã được tải về máy, nhưng việc khớp URL và xử lý feed quá hạn chưa được kiểm tra. Cần đánh giá thêm trên bộ URL công khai có nhãn và đối chứng URL sạch; một hit trong feed cũng không thay thế quy trình xác minh nguồn.

## Kết quả gần nhất

Ngày 30/11/2026, trước khi tích hợp feed công khai và giảm trọng số heuristic, **42 test tự động** chạy qua trong 4,2 giây trên Python 3.11 của môi trường dự án; Node.js có mặt nên các file JavaScript của extension cũng được parser kiểm tra. Kết quả khi đó là `OK`, nhưng chưa phải kết quả kiểm thử của phiên bản tài liệu/mã nguồn hiện tại. Khi chạy có các cảnh báo Pydantic về tên trường `model_*` và cảnh báo API `registered_domain` đã deprecated; hiện chúng không làm test thất bại.

Trong phép gọi trực tiếp bundle Phishing, HTML ngắn của trang minh họa `Example Domain` được trả `PHISHING` với score 93,73/100. Đây là fixture HTML tối giản, không phải bản chụp trang đầy đủ, nên chưa đủ để kết luận tỷ lệ false positive; tuy nhiên đây là ca cần kiểm tra tiếp bằng bộ trang lành tính có gán nhãn và snapshot đầy đủ. Test chỉ kiểm tra hợp đồng đầu ra, không đóng dấu dự đoán đó là đúng.

## Kiểm tra thủ công trên website

Ngày 30/11/2026, extension được chạy trên Brave với backend local. Nhánh Phishing trả `LEGITIMATE` trên 7 trang công khai: Wikipedia 33,6; Mozilla 9,1; GOV.UK 6,5; W3C 0,8; NASA 0,2; Cloudflare 44,3; NPR 0,1 (điểm trên thang hiển thị 0–100). BBC không tải được và bị loại khỏi mẫu. Cloudflare có điểm cao nhất nhưng vẫn dưới ngưỡng hiện tại.

Đợt chạy này diễn ra trước khi feed công khai được nối vào heuristic, nên không kiểm tra trạng thái feed hoặc kết quả matching.

Đây là smoke test thuận tiện, không phải tập kiểm định độc lập: số trang ít, không có nhãn do người đánh giá độc lập gán, không tính accuracy/precision/recall/F1/AUC hay tỷ lệ false positive. Luồng Deepfake và Full Scan cũng đã được chạy cục bộ; ảnh thử không có nhãn ground truth, nên kết quả chỉ xác nhận luồng xử lý.

## Việc chưa được kiểm chứng

- Đánh giá model Deepfake trên tập web mới có nhãn, tách theo nguồn video/người để tránh rò rỉ.
- Đánh giá Phishing trên một tập website có nhãn độc lập, cân bằng theo loại trang và có snapshot HTML đại diện.
- Kiểm tra riêng ảnh có hơn 10 khuôn mặt; adapter hiện chỉ chấm tối đa 10 mặt có hộp phát hiện lớn nhất.
- Kiểm tra chéo Chrome/Edge, iframe cross-origin, DRM, video chưa tải và các kích thước màn hình.
- Kiểm tra thao tác khoanh vùng ảnh trong scanner: tọa độ crop trên ảnh hiển thị, xác nhận request chỉ chứa crop, và kiểm tra ảnh có URL cần xác thực/cross-origin.
- Chạy lại thủ công luồng Media Scanner trên trình duyệt sau khi chuyển tác vụ sang tab riêng; xác nhận popup đóng không hủy request và kết quả/XAI vẫn hiện sau khi quét xong.
- Benchmark tối thiểu 100 trang và 50 video, có CPU/RAM, p50/p95, thời gian truyền và thời gian xử lý trên thiết bị đích.
- Hiệu chuẩn ngưỡng Deepfake theo miền web và xây tập dữ liệu ghép cặp trước khi bật điểm Fusion.

## Artifact cần có ở workspace

Các file model lớn có đuôi `.onnx`, `.h5` và `.joblib` đang bị `.gitignore` loại khỏi Git. Ngoài ra, các thư mục `modulePhishing/bundle/` và `extension/vendor/` hiện có file chưa được track trong workspace. Bộ test chạy được tại workspace này, nhưng checkout mới cần nhận đủ các file sau qua kho artifact hoặc gói phát hành:

- `moduleDeepfake/weights/xception_frequency_v2_selected.onnx` và checkpoint H5 tương ứng.
- `modulePhishing/bundle/models/tfidf_full.joblib`, `tfidf_url.joblib` cùng manifest/runtime/preprocess/parser của bundle.
- `modulePhishing/data/openphish_community.txt` nếu muốn đối chiếu feed; tải lại bằng `backend/scripts/update_phishing_feed.py`. File này bị `.gitignore` loại khỏi Git và feed quá hạn sẽ tự bị bỏ qua.
- `extension/vendor/ort/` gồm ONNX Runtime Web và WASM, cùng `extension/vendor/face_detection_yunet_2026may.onnx`.

Test artifact và extension sẽ báo lỗi nếu các file bắt buộc không hiện diện. Không nên đưa checkpoint lớn hoặc dữ liệu trang người dùng vào Git chỉ để làm test xanh; lưu artifact trong kho được kiểm soát và khôi phục đúng đường dẫn trước khi kiểm tra.
