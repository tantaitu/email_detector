# Kiểm tra email và xử lý cảnh báo

[Trang tài liệu](../README.md) · [Mô hình đe dọa](threat-model.md) · [Chạy ứng dụng](../system/quickstart.md)

## Thực hành với hai thư mẫu

Sau khi [huấn luyện baseline](../training/baseline.md) ở đường dẫn mặc định, chọn **Logistic Regression**, **Chỉ luật**, bật kết hợp URL, đặt trọng số 0,30 và ngưỡng 0,50. Vào **Phân tích email → Tải tệp từ máy**. Chỉ phân tích nội dung tệp. Không mở liên kết trong thư.

| Quan sát | [Thư công việc](../../samples/ham_cong_viec.eml) | [Thư giả danh ngân hàng](../../samples/phishing_vcb.eml) |
| --- | --- | --- |
| Mục đích | Thông báo lịch họp dự án | Yêu cầu xác thực vì tài khoản bị tạm khóa |
| URL trích được | 0 | 2 chuỗi khác nhau, một từ phần văn bản và một đích trong HTML |
| Cảnh báo kỹ thuật | 0 | 4 cảnh báo về Reply-To, SPF, DKIM và liên kết |
| Nhãn quan sát với LR mặc định | ham | phishing |

Trong thư giả danh, miền Reply-To khác miền From. Header mẫu ghi `spf=fail` và `dkim=none`. Tên miền người đọc thấy trong HTML khác đích liên kết. Hai URL đều có điểm luật 1,00. Dù hai địa chỉ có chung máy chủ, đường dẫn kèm tham số khiến chúng là hai chuỗi riêng khi trích xuất.

**Tách bằng chứng để kiểm tra.** Tắt kết hợp URL rồi bấm **Phân tích** lại. Trong lần chạy [baseline](../evaluation/baseline-results.md), LR đã cho điểm phishing khoảng 0,9931 ở nhánh văn bản. Bật lại kết hợp cho điểm `0,7 × 0,9931 + 0,3 × 1 ≈ 0,9952`. Nhãn giữ nguyên. Bốn cảnh báo kỹ thuật vẫn hiện ở cả hai lần.

**Đối chiếu với nhập tay.** Dán riêng phần chữ của thư. Khi thiếu header và đích liên kết trong HTML, bằng chứng kỹ thuật có thể mất. Với thư có cả hai phần MIME, trình đọc ưu tiên `text/plain`, sau đó bổ sung các đích liên kết HTML còn thiếu. Thân thư phân tích có thể không chứa mọi câu từ bản HTML.

Có thể kiểm tra phần đọc tệp từ thư mục gốc mà không cần huấn luyện.

```python
from pathlib import Path
from core.common import build_text, parse_email_bytes
from core.urls import extract_urls, rule_score

for name in ("ham_cong_viec.eml", "phishing_vcb.eml"):
    mail = parse_email_bytes(name, (Path("samples") / name).read_bytes())
    urls = extract_urls(build_text(mail["subject"], mail["body"]))
    print(name, "số URL", len(urls), "cờ kỹ thuật", len(mail["header_flags"]),
          "điểm luật", [rule_score(url)[0] for url in urls])
```

## Rà soát một cảnh báo thực tế

1. **Xác định yêu cầu.** Người gửi muốn người nhận đọc thông tin, đăng nhập, cung cấp mã hay đổi tài khoản thanh toán? So với hoạt động mà người nhận đã chủ động thực hiện.
2. **Đánh giá mức đầy đủ của thư.** Kiểm tra tiêu đề, nội dung đọc được, dữ liệu bị thiếu, URL, phần định dạng và tình trạng tệp đính kèm. Nếu yêu cầu chỉ nằm trong ảnh hoặc tệp đính kèm, ghi nhận thiếu bằng chứng.
3. **Đối chiếu kết quả.** Xem điểm văn bản, điểm sau khi trộn, ngưỡng, từng liên kết và các cờ kỹ thuật. Phần trăm giao diện hiển thị là điểm dự đoán. Dự án chưa đo mức hiệu chỉnh của điểm này trên thư thực tế.
4. **Xác minh độc lập.** Nếu yêu cầu liên quan đến tiền, tài khoản hoặc dữ liệu nhạy cảm, tạm dừng thao tác và dùng ứng dụng chính thức hoặc số liên hệ đã biết từ trước. Tránh dùng liên kết, tệp đính kèm hay số điện thoại trong thư nghi vấn. Xem [hướng dẫn nhận biết và xử lý phishing của FTC](https://consumer.ftc.gov/articles/how-recognize-avoid-phishing-scams).
5. **Ghi nhận và chuyển xử lý.** Dùng kênh báo cáo nội bộ được phép. Nếu đã cung cấp thông tin hoặc chuyển tiền, báo ngay cho bộ phận phụ trách và đơn vị cung cấp dịch vụ qua kênh chính thức. Lưu bằng chứng gốc tại nơi được kiểm soát.

| Nếu gặp tình huống này | Hành động phù hợp |
| --- | --- |
| Nhãn ham nhưng có yêu cầu chuyển tiền bất thường | Xác minh với người yêu cầu qua kênh độc lập, kể cả khi thư không có URL. |
| Nhãn spam nhưng có yêu cầu cung cấp thông tin bí mật | Chuyển rà soát nghi vấn phishing. Ghi nhận lỗi nếu xác minh là thư lừa đảo. |
| Nhãn phishing trên thư cảnh báo bảo mật hợp lệ | Kiểm tra ngữ cảnh phủ định, hoạt động liên quan và nguồn gửi. Chỉ ghi nhận báo nhầm sau khi xác minh. |
| Điểm URL thấp nhưng đích đến chưa rõ | Giữ trạng thái chưa xác minh. Bộ chấm điểm không theo chuyển hướng hoặc kiểm tra trang đích. |

## Phản hồi cho nhóm huấn luyện

Lưu mã mẫu ẩn danh, nguồn, loại tình huống, nhãn dự đoán, nhãn đã kiểm chứng, phương pháp URL, ngưỡng và loại lỗi trong [phiếu thực nghiệm](../evaluation/experiment-log.md). Tách lỗi đọc thư, lỗi lấy URL, lỗi mô hình và lỗi do ngưỡng. Có thể dùng thư đã rà soát cho phiên bản dữ liệu tiếp theo sau khi kiểm tra quyền sử dụng và trùng lặp. Giữ riêng tập kiểm tra cuối.
