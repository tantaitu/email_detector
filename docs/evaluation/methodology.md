# Thiết kế thí nghiệm và đọc báo cáo

[Trang tài liệu](../README.md) · [Kết quả baseline](baseline-results.md) · [Phiếu thực nghiệm](experiment-log.md)

## Chọn tiêu chí trước khi xem test

Mỗi email có một nhãn thật. Hai sai số quan trọng là **bỏ sót phishing** (dự đoán ham hoặc spam) và **báo nhầm ham thành phishing**. Khi cảnh báo dẫn tới kiểm tra thủ công, còn cần đếm spam bị đẩy vào hàng chờ. Một mô hình có accuracy cao vẫn có thể làm gián đoạn nhiều thư giao dịch.

| Câu hỏi | Thay đổi | Giữ cố định | Báo cáo |
| --- | --- | --- | --- |
| Mô hình nào phân biệt ba lớp tốt hơn? | [LR, NB](../training/baseline.md), [PhoBERT](../training/phobert.md) | Cùng ID train/val/test, tỷ lệ tăng cường, chỉ văn bản, chọn lớp điểm cao nhất | Macro-F1, precision và recall phishing, hai loại lỗi, thời gian |
| Tăng cường có giúp đọc thư không dấu? | `--aug_frac 0` và `0.15` | Cùng thuật toán, tham số khác và 600 thư thử độ bền | Macro-F1 gốc, bỏ dấu và độ giảm của từng cấu hình |
| URL có giúp phân loại email? | Trọng số `w`, sau đó thử từng cách chấm URL | Cùng mô hình văn bản, cùng thư có URL và cùng ngưỡng | Chênh lệch so với `w=0`, số dự đoán đúng chuyển thành sai và ngược lại |
| Quy tắc cảnh báo tác động thế nào? | Ngưỡng trên **val** | Cùng đầu vào, mô hình, phương pháp và trọng số URL | Phishing bị bỏ sót, ham và spam bị cảnh báo, tổng số thư phải rà soát |

Tách dữ liệu trước khi học từ vựng hoặc tăng cường. Chọn tham số và ngưỡng trên val rồi cố định cấu hình trước khi báo cáo test. Hai script luôn tính test sau mỗi lần chạy. Nếu nhóm đã dùng các điểm này để điều chỉnh mô hình, cần tập kiểm tra độc lập mới để xác nhận. Xem [hướng dẫn tránh rò rỉ dữ liệu của scikit-learn](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage).

Với PhoBERT, ghi rõ từng seed và biến động giữa các lần chạy nếu có. Mặc định PhoBERT dùng 10% tăng cường và 400 thư thử độ bền, còn baseline dùng 15% và 600 thư. Khi so sánh theo mặc định, kết quả phản ánh cả sự khác biệt cấu hình. Với cùng thứ tự test và `--robust_rows 600`, hai script lấy cùng mẫu qua `random_state=0`.

## Đọc báo cáo

Tab **Đánh giá mô hình** đọc các tệp `metrics_*.json` do [core/evaluation.py](../../core/evaluation.py) tạo. Thay đổi thanh bên không tính lại các báo cáo này.

| Mục JSON | Câu hỏi cần trả lời |
| --- | --- |
| `val`, `test` | Khi chỉ dùng văn bản và chọn lớp có điểm lớn nhất, mô hình đúng bao nhiêu thư? Xem `accuracy` và `macro_f1` (trung bình F1 của ba lớp với trọng số bằng nhau). |
| `test.per_class.phishing.recall` | Trong số thư phishing thật, tỷ lệ phát hiện đúng là bao nhiêu? |
| `test.per_class.phishing.precision` | Trong tất cả thư bị cảnh báo phishing, bao nhiêu là phishing thật? Mẫu số bao gồm cả ham và spam bị cảnh báo nhầm. |
| `test.fpr_ham_as_phishing` | Trong số thư ham thật, tỷ lệ bị báo nhầm là phishing là bao nhiêu? `fpr_ham_as_any_bad` tính cả thư ham bị gán spam. |
| `test.confusion`, `test.labels` | Hàng là nhãn thật, cột là dự đoán. Đọc theo thứ tự `labels`. Ô hàng ham, cột phishing là số thư hợp lệ bị báo lừa đảo. |
| `test.per_source_accuracy` | Mô hình có hoạt động đồng đều trên từng nguồn dữ liệu không? Kiểm tra cả số mẫu `n`. |
| `robustness` | So macro-F1 của `clean` với năm biến thể trên cùng mẫu thư gồm bỏ dấu, thay ký tự, chèn khoảng cách hoặc ký tự, viết hoa và thêm câu vô hại. LR/NB dùng tối đa 600 thư, PhoBERT mặc định 400. |
| `url_fusion` | Trên những thư test có URL, kết quả thay đổi ra sao khi trộn **điểm luật** với trọng số 0, 0.1, 0.2, 0.3 và 0.5? Mốc so sánh là `w=0.0` trên cùng nhóm thư. |

Phép thử `url_fusion` dùng 485 thư khi chạy toàn bộ tập test đi kèm. Nó chọn nhãn có điểm cao nhất sau khi trộn. Hai trường `url_only_*` đánh giá riêng quy tắc gán phishing nếu điểm URL cao nhất đạt 0,5. Muốn đo cấu hình **Luật + RandomForest** với ngưỡng tùy chọn, dùng tab **Hàng loạt** với [CSV có nhãn](../training/data.md).

Trong phép thử độ bền, `clean` lấy từ `text_masked` có sẵn. Các biến thể được tạo từ `text` rồi che lại. Khi hai cách tạo đầu vào khác nhau, độ giảm có thể bao gồm ảnh hưởng của tiền xử lý. Hãy kiểm tra chênh lệch này trước khi quy toàn bộ thay đổi cho biến thể tiếng Việt.

## Tính sai số từ ma trận nhầm lẫn

Ví dụ LR trên test có 405 thư phishing được phát hiện, 2 thư phishing bị gán ham và 3 thư bị gán spam. Mô hình cũng gán phishing cho 10 thư spam và 0 thư ham.

| Chỉ số | Cách tính | Ý nghĩa |
| --- | --- | --- |
| Recall phishing | `405 / (405 + 2 + 3) = 98,78%` | Bỏ sót 5 trong 410 thư lừa đảo. |
| Precision phishing | `405 / (405 + 10 + 0) = 97,59%` | Trong 415 cảnh báo có 10 cảnh báo sai. |
| Tỷ lệ ham → phishing | `0 / 374 = 0%` | Mẫu số chỉ gồm thư hợp lệ. |
| Tỷ lệ dương tính giả khi gộp ham và spam | `10 / (374 + 345) = 1,39%` | Mẫu số gồm tất cả thư ngoài lớp phishing. |

Với từng lớp, `F1 = 2 × precision × recall / (precision + recall)`. Macro-F1 lấy trung bình cộng F1 của ba lớp. [compute_metrics](../../core/evaluation.py) đặt các tỷ số không xác định về 0. Nếu tập con không có một lớp, ghi rõ số mẫu của lớp đó. Ví dụ, không thể suy ra mức báo nhầm từ một lô không có thư ham.

## Chọn ngưỡng cảnh báo có thể kiểm chứng

1. Xác định trước mức báo nhầm ham và số cảnh báo mà nhóm có thể kiểm tra. Đưa `val.csv` vào **Hàng loạt** với `subject` và `body` để đo toàn bộ luồng ứng dụng. Khi so sánh, giữ nguyên cách dựng đầu vào.
2. Thử các ngưỡng định trước, ví dụ 0,30, 0,40 và 0,50. Bấm chạy lại sau mỗi thay đổi. [Ứng dụng](../system/architecture.md) luôn chọn phishing nếu điểm lớp này đứng đầu, kể cả khi dưới ngưỡng. Vì vậy, tăng ngưỡng trên 0,50 không loại bỏ được các cảnh báo đã đứng đầu.
3. Dùng ma trận để đếm cả hai loại cảnh báo nhầm. Trong các cấu hình đáp ứng mức giới hạn, ưu tiên recall phishing cao nhất. Nếu không có cấu hình phù hợp, ghi lại giới hạn đó và rà soát dữ liệu hay quy tắc ra quyết định.
4. Cố định phương án và đo lại trên test theo đúng luồng đã dùng cho val. Tách nhóm có URL, không có URL, thư giao dịch, hỗ trợ kỹ thuật và thư theo nguồn. Báo cáo cả tử số và mẫu số của từng nhóm.

Khi trình bày nghiên cứu liên quan, [VNSED](https://vjst.vast.vn/jcc/article/view/22392) nghiên cứu phát hiện spam tiếng Việt. Bài toán ba nhãn ở đây tách riêng phishing. Chỉ xếp hạng trực tiếp các mô hình khi chúng dùng chung nhãn, tập đánh giá và cách tính chỉ số.
