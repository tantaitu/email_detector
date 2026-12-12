# Phát hiện email/URL lừa đảo tiếng Việt bằng xử lý ngôn ngữ tự nhiên

**Câu hỏi nghiên cứu** là liệu mô hình có phát hiện được thư lừa đảo tiếng Việt mà vẫn hạn chế cảnh báo nhầm thư hợp lệ, nhất là thông báo giao dịch và thư hỗ trợ kỹ thuật.

Dự án phân loại email thành `ham` (hợp lệ), `spam` (thư rác) và `phishing` (lừa đảo). Mô hình văn bản học từ tiêu đề và nội dung. Nhánh URL chấm điểm từng liên kết bằng luật, Random Forest hoặc cả hai. Ứng dụng Streamlit cho phép kiểm tra dự đoán, xem bằng chứng và thử các ngưỡng cảnh báo.

**Đọc nhanh** · [Kết quả đã đo](evaluation/baseline-results.md) · [Chạy trên CPU](system/quickstart.md) · [Phân tích một thư nghi vấn](security/email-triage.md)

## Cấu trúc tài liệu

| Thư mục | Tài liệu | Mục tiêu |
| --- | --- | --- |
| `training/` | [Dữ liệu](training/data.md) · [Baseline và Random Forest](training/baseline.md) · [PhoBERT](training/phobert.md) | Kiểm tra các tập dữ liệu, chuẩn bị đầu vào, chọn mô hình và lưu kết quả. |
| `evaluation/` | [Phương pháp](evaluation/methodology.md) · [Kết quả baseline](evaluation/baseline-results.md) · [Phiếu thực nghiệm](evaluation/experiment-log.md) | So sánh cùng điều kiện, đo bỏ sót và báo nhầm, ghi lại thí nghiệm để tái lập. |
| `security/` | [Mô hình đe dọa](security/threat-model.md) · [Kiểm tra email và xử lý cảnh báo](security/email-triage.md) | Xác định rủi ro, đọc bằng chứng trong thư, bảo vệ dữ liệu và quyết định khi nào cần xác minh. |
| `system/` | [Chạy thử](system/quickstart.md) · [Kiến trúc và cách ra quyết định](system/architecture.md) | Từ tệp email tới nhãn cuối cùng, cách giải thích và vị trí mã nguồn tương ứng. |

## Từ dữ liệu đến cảnh báo

```mermaid
flowchart TD
    Email["4.261 email train"] --> Aug["Tăng cường dữ liệu train"]
    Aug --> Vec["TF-IDF"]
    Aug --> Tok["Tách từ và mã hóa token"]
    Vec --> Classic["Logistic Regression và Naive Bayes"]
    Tok --> Pho["PhoBERT"]
    Classic --> Val["Chọn mô hình trên 1.131 thư val"]
    Pho --> Val
    Val --> Test["Đánh giá văn bản trên 1.129 thư test"]
    Val --> App["Phân tích thư mới trong Streamlit"]
    URLs["2.235 URL train"] --> RF["Random Forest"]
    RF --> Check["Đánh giá trên 463 URL val"]
    RF --> Scoring["Chấm URL theo cấu hình"]
    Rules["Luật URL"] --> Scoring
    Scoring --> App
    App --> Review["Nhãn, điểm và bằng chứng để rà soát"]
```

Sơ đồ mô tả quy trình được hỗ trợ. Khi đánh giá văn bản, script chọn lớp có điểm cao nhất. Với một thư mới, ứng dụng có thể trộn thêm điểm URL và áp dụng ngưỡng cảnh báo. [Kiến trúc](system/architecture.md) giải thích chi tiết hai bước này.

## Ba phép so sánh chính

1. **Mô hình văn bản.** So sánh Logistic Regression (LR), Multinomial Naive Bayes (NB) và PhoBERT trên cùng tập thư. Đọc macro-F1 cùng số thư phishing bị bỏ sót và số thư ham bị báo nhầm.
2. **Tiếng Việt có dấu và không dấu.** Huấn luyện có và không tăng cường dữ liệu. Đo mức giảm macro-F1 khi bỏ dấu trên cùng các thư kiểm tra.
3. **Đóng góp của URL.** So sánh cùng một mô hình trước và sau khi trộn điểm URL trên cùng nhóm thư có liên kết. Báo cáo riêng kết quả phân loại từng URL và kết quả trên thư không có liên kết.

## Phạm vi kết luận

Bộ dữ liệu có **6.521 email** sinh theo mẫu hoặc dịch từ tiếng Anh và **3.200 URL** tổng hợp. Trong 410 thư phishing của tập test, **222 thư có danh sách URL trống**. Vì vậy, đánh giá chỉ trên thư có liên kết sẽ bỏ qua hơn một nửa số thư phishing trong tập này.

[Kết quả đã đo](evaluation/baseline-results.md) bao gồm đầy đủ so sánh đối chứng giữa **Logistic Regression**, **Multinomial Naive Bayes**, **PhoBERT chuẩn**, **PhoBERT huấn luyện đối kháng (Adversarial Training + Label Smoothing)** và nhánh **URL (Luật + Random Forest)** trên cùng bộ dữ liệu, cùng phân tích độ bền trước 5 kỹ thuật tấn công né tránh. Cần bổ sung tập thư tiếng Việt thực tế có nhãn độc lập trước khi tự động chặn thư trên môi trường vận hành.

[README dự án](../README.md) có hướng dẫn VS Code và cách xử lý lỗi thường gặp.
