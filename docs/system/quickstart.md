# Chạy thử và kiểm tra ứng dụng

[Trang tài liệu](../README.md) · [Kiến trúc](architecture.md) · [Phân tích thư mẫu](../security/email-triage.md)

## Chạy thử trên CPU

Mở terminal tại thư mục chứa [app.py](../../app.py). Dùng Python 3.10–3.12. Trên Linux hoặc macOS, tạo và kích hoạt môi trường bằng hai lệnh sau.

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Trên Windows PowerShell, dùng hai lệnh tương ứng.

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Cài các thư viện cho Logistic Regression (LR), Naive Bayes (NB), RandomForest và giao diện. Chạy lần lượt trong môi trường vừa kích hoạt.

```bash
python -m pip install "numpy>=1.24" "pandas>=2.0" "scikit-learn>=1.3" "joblib>=1.3" "tqdm>=4.66" "matplotlib>=3.7" "streamlit>=1.35"
python train_baselines.py
python tests/test_core.py
python -m streamlit run app.py
```

- Lệnh huấn luyện ghi mô hình và báo cáo vào [models/](../../models/). Chạy lại sẽ ghi đè các tệp cùng tên. Muốn giữ kết quả cũ, xem [cách đổi thư mục đầu ra](../training/baseline.md).
- Bộ kiểm thử [tests/test_core.py](../../tests/test_core.py) có **23 kiểm tra cơ bản** (tiền xử lý, URL, defang IOC, đọc `.eml`, trạng thái SPF/DKIM gốc, đánh giá mức độ đe dọa SOC), cộng thêm **3 kiểm tra LR** khi có `models/lr_text.joblib` và **3 kiểm tra PhoBERT** khi có `models/phobert/` (tổng **29 kiểm tra** khi đã huấn luyện đủ).
- Mở địa chỉ Streamlit in trong terminal, thường là `http://localhost:8501`. Nếu chỉ muốn thử **Kiểm tra URL**, có thể bỏ qua bước huấn luyện và chọn **Chỉ luật**. Khi đó thanh bên vẫn báo thiếu mô hình email.

## Kiểm tra nhanh trên giao diện

| Thao tác | Kết quả cần quan sát |
| --- | --- |
| Trong **Phân tích email**, chọn **Ham (thư công việc)** rồi bấm **Phân tích** | Thư không có URL. Kết quả chỉ dùng điểm văn bản và ngưỡng cảnh báo. |
| Chọn **Tải tệp từ máy**, mở [phishing_vcb.eml](../../samples/phishing_vcb.eml) rồi bấm **Phân tích** | Mục **Liên kết** có 2 URL. Mục **Kỹ thuật** có 4 cảnh báo về Reply-To, SPF, DKIM và đích liên kết. |
| Trong **Hàng loạt**, tải riêng [mau_hang_loat.csv](../../samples/mau_hang_loat.csv), chọn `subject` và `body`, bấm **Chạy phân tích** | 45 thư từ tập test, mỗi lớp 15 thư. Kéo xuống dưới bảng để xem chỉ số và ma trận nhầm lẫn. |
| Trong **Kiểm tra URL**, chọn **Chỉ luật** và nhập `https://example.org` | Điểm luật là 0.00. Ứng dụng chỉ phân tích chuỗi URL. |
| Trong **Đánh giá mô hình**, chọn LR rồi NB | Cả hai có báo cáo. Chỉ LR có đường cong huấn luyện trong hai mô hình này. |

Sau khi đổi thư, ngưỡng hoặc mô hình, **bấm phân tích lại**. Giao diện giữ kết quả trước đó trong phiên. Sau khi thay tệp mô hình, dừng Streamlit bằng `Ctrl+C` rồi chạy lại để xóa bộ nhớ đệm.

## Khi dùng thư thật

Tệp được xử lý trên máy chạy tiến trình Streamlit. Nếu ứng dụng chạy trên máy chủ khác, nội dung tải lên cũng đến máy chủ đó. Lịch sử và CSV xuất ra có thể chứa tiêu đề hoặc phần đầu thư. Hãy dùng thư mẫu khi trình diễn và ẩn thông tin riêng tư trước khi chia sẻ kết quả.

Dữ liệu đi kèm gồm thư sinh theo mẫu và thư dịch máy. Điểm mô hình dùng để tham khảo khi kiểm tra thư. Điểm URL thấp cũng không bảo đảm trang đích an toàn. Xem [hướng dẫn bảo vệ dữ liệu và mô hình](../security/threat-model.md).
