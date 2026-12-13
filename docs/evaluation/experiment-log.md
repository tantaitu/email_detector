# Phiếu ghi nhận một lần huấn luyện và đánh giá

[Trang tài liệu](../README.md) · [Phương pháp](methodology.md) · [Ví dụ đã đo](baseline-results.md)

Sao chép phiếu này cho mỗi cấu hình. Ghi giả thuyết và tiêu chí chọn trước khi xem kết quả. Chỉ lưu số liệu tổng hợp hoặc mã mẫu đã ẩn danh. Các tệp trong `models/` được Git bỏ qua, vì vậy hãy lưu báo cáo và môi trường cùng mã lần chạy tại nơi nhóm có quyền truy cập.

## 1. Mục đích và điều kiện

| Trường | Nội dung cần ghi |
| --- | --- |
| Nhận diện | Mã lần chạy, ngày, người thực hiện, commit và thay đổi chưa commit |
| Giả thuyết | Biến sẽ thay đổi, cấu hình đối chứng, chỉ số kỳ vọng thay đổi |
| Tiêu chí chọn | Giới hạn báo nhầm ham, khả năng rà soát cảnh báo, cách chọn nếu bằng điểm |
| Dữ liệu | Mã băm CSV, nguồn, quyền sử dụng, cách tách nhóm, số mẫu từng lớp, giao nhau giữa các tập |
| Môi trường | Python, thư viện, CPU/GPU, bộ nhớ, chế độ FP16, thời gian toàn bộ lệnh |
| Huấn luyện | Lệnh đầy đủ, seed, tăng cường, cách tách từ thực tế, phiên bản mô hình gốc, giới hạn số thư và token |
| Đầu ra | Thư mục riêng, tệp mô hình, đường dẫn báo cáo JSON, tiêu chí và vòng được giữ hoặc alpha |
| Suy luận | Cột đầu vào, cách lấy URL, luật/RF/kết hợp, trọng số, ngưỡng, số thư thử độ bền |

Các lệnh sau in thông tin để điền phiếu từ thư mục gốc. Rà soát đường dẫn cục bộ hay địa chỉ nguồn cài đặt trước khi chia sẻ danh sách thư viện.

```bash
git rev-parse HEAD
git status --short
python --version
python -m pip freeze
python -c "import hashlib, pathlib; [print(p.name, hashlib.sha256(p.read_bytes()).hexdigest()) for p in sorted(pathlib.Path('data').glob('*.csv'))]"
```

## 2. Kết quả

Mỗi dòng chỉ dùng một tập và một quy tắc ra quyết định. Thay dấu gạch ngang bằng kết quả hoặc ghi “chưa đo”. Ghi tử số và mẫu số cùng với tỷ lệ. Đính kèm ma trận nhầm lẫn có thứ tự nhãn.

| Tập / cấu hình | n | Macro-F1 | Precision phishing | Recall phishing | Phishing bỏ sót | Ham → phishing | Spam → phishing |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Val, chỉ văn bản | — | — | — | — | — | — | — |
| Val, cấu hình đã chọn | — | — | — | — | — | — | — |
| Test, chỉ văn bản | — | — | — | — | — | — | — |
| Test, cấu hình đã chọn | — | — | — | — | — | — | — |
| Thư thật độc lập, nếu có | — | — | — | — | — | — | — |

- **Theo nhóm** — Ghi số thư, lỗi theo nguồn, loại kịch bản và nhóm có/không có URL.
- **Độ bền** — Ghi số thư, macro-F1 gốc, từng biến thể, mức giảm lớn nhất và cách tạo đầu vào.
- **URL độc lập** — Ghi số URL, ngưỡng, số phát hiện đúng, bỏ sót, báo nhầm và tỷ lệ miền đã thấy.
- **Chi phí** — Tách thời gian toàn bộ lệnh khỏi `train_time_sec`. Với LR/NB trường này chỉ tính giai đoạn huấn luyện từng mô hình. Với PhoBERT nó gồm cả đánh giá theo epoch và lưu bản tốt nhất, chưa tính báo cáo cuối.

## 3. Phân tích lỗi và quyết định

| Mã mẫu ẩn danh | Nhãn thật → dự đoán | Bằng chứng đã kiểm tra | Nhóm lỗi | Hành động tiếp theo |
| --- | --- | --- | --- | --- |
| — | — | — | Nhãn, tiền xử lý, văn bản, URL hoặc ngưỡng | — |

Ghi kết luận về giả thuyết, sai số chấp nhận được, nhóm còn thiếu dữ liệu và điều kiện cần kiểm tra thêm. Nếu đã xem test để sửa cấu hình, đánh dấu kết quả là thăm dò và mô tả tập độc lập sẽ dùng để xác nhận.
