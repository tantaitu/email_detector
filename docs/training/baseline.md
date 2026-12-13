# Huấn luyện Logistic Regression, Naive Bayes và Random Forest

[Trang tài liệu](../README.md) · [Dữ liệu](data.md) · [PhoBERT](phobert.md) · [Kết quả](../evaluation/baseline-results.md)

Hai mô hình văn bản làm mốc so sánh cho PhoBERT. Logistic Regression (LR) học trọng số của từng đặc trưng cho ba lớp. Multinomial Naive Bayes (NB) ước lượng phân bố đặc trưng theo lớp. Random Forest (RF) học một bài toán riêng trên URL.

Chạy các lệnh từ thư mục gốc trong môi trường Python đã kích hoạt. Cả hai script huấn luyện đọc `train.csv`, `val.csv` và `test.csv` từ `--data_dir` (mặc định `data`). Tập train dùng để học, val dùng để chọn mô hình và test dùng để báo cáo.

## Huấn luyện trên CPU

Sau khi [cài các thư viện cho CPU](../system/quickstart.md), chạy lệnh mặc định hoặc xem các tham số hỗ trợ.

```bash
python train_baselines.py --help
python train_baselines.py
```

## Từ email tới ma trận TF-IDF

1. [train_baselines.py](../../train_baselines.py) đọc `text_masked` cho các thư gốc. [augment_df](../../core/common.py) lấy mẫu 15% tập train (`--aug_frac 0.15`, seed 42) rồi tạo thêm 639 bản từ `text`. Mỗi đoạn ngoài URL được viết thường, có xác suất 0,7 được bỏ dấu. Hàm giữ URL trong bước biến đổi rồi gọi `mask_text` để tạo lại đầu vào. Tổng cộng có 4.900 mẫu huấn luyện.
2. Hai mô hình dùng chung `TfidfVectorizer`. Hàm chuyển chữ thường, tách các chuỗi ký tự khớp `\w+` và lấy cả một lẫn hai đơn vị liên tiếp. Ví dụ, “tài khoản” có thể tạo ba đặc trưng `tài`, `khoản`, `tài khoản`. Nhánh này không chạy PyVi.
3. Từ vựng và trọng số IDF chỉ học trên train đã tăng cường. Đặc trưng phải xuất hiện trong ít nhất 2 mẫu và không quá 90% số mẫu. `sublinear_tf=True` giảm ảnh hưởng của từ lặp nhiều lần. `--max_features 150000` là giới hạn trên. Lần chạy mặc định trong [báo cáo thực nghiệm](../evaluation/baseline-results.md) có 51.036 đặc trưng.

## Chọn mô hình và lưu kết quả

| Mô hình | Cách huấn luyện và chọn kết quả | Tệp ghi vào `models/` |
| --- | --- | --- |
| Logistic Regression | SAGA, cân bằng trọng số lớp, `--C 10`. Tối đa 60 epoch, giữ bản có log loss trên val thấp nhất theo mức cải thiện tối thiểu `1e-4`. Dừng sau 5 epoch liên tiếp không cải thiện. | `lr_text.joblib`, `metrics_lr.json` |
| Multinomial Naive Bayes | Thử `alpha` bằng 0.01, 0.03, 0.1, 0.3 và 1.0. Giữ giá trị có macro-F1 trên val cao nhất. | `nb_text.joblib`, `metrics_nb.json` |
| Random Forest | Chỉ chạy khi có `urls.csv`. Tăng từ 10 lên 200 cây, mỗi lần thêm 10 cây. Ghi accuracy trên val vào mục `url_model` của hai báo cáo trên. | `url_model.joblib` |

LR dùng `warm_start=True`, mỗi vòng gọi `fit` với `max_iter=1`. Vòng sau khởi tạo từ hệ số vòng trước. `params.epochs_run` đếm cả các vòng chờ dừng sớm. Xem `history` để tìm vòng được giữ theo điều kiện `val_loss < best_loss - 1e-4`. Tăng `--C` làm giảm mức phạt hệ số. `--max_epochs` và `--patience` chỉ áp dụng cho LR. LR và RF đặt `random_state=0`.

RF dùng 23 đặc trưng trong [FEATURE_NAMES](../../core/urls.py), gồm đặc điểm của tên miền, đường dẫn, giao thức và dấu hiệu mạo danh. Nhãn dương là `phishing`, nhãn âm gộp `legit` và `spam_site`. Số cây cuối được cố định ở 200 với `min_samples_leaf=2`. Accuracy trên val được tính sau khi huấn luyện. Nếu thay thứ tự hay định nghĩa đặc trưng, cần huấn luyện lại RF trước khi dùng với mã mới.

## Thí nghiệm có đối chứng

Để kiểm tra tác dụng của tăng cường dữ liệu, chạy hai lệnh sau. Giữ nguyên các tập và mọi tham số khác. Các tệp cùng tên trong mỗi thư mục đích sẽ bị ghi đè.

```bash
python train_baselines.py --models_dir models/aug15 --aug_frac 0.15
python train_baselines.py --models_dir models/aug00 --aug_frac 0
```

Đối chiếu `val.macro_f1`, `test.per_class.phishing.recall` và mức giảm từ `robustness.clean` đến `robustness.no_diacritics` trong từng cặp `metrics_lr.json` và `metrics_nb.json`. Các script luôn xuất cả test. Dùng val để quyết định tham số cho lần chạy chính thức.

Để chạy thử mà vẫn giữ nguyên mô hình ứng dụng đang dùng, chọn thư mục đầu ra riêng. Ví dụ sau giới hạn LR ở ba epoch.

```bash
python train_baselines.py --models_dir models/experiment --max_epochs 3
```

[app.py](../../app.py) chỉ tìm các tên tệp quy định trực tiếp dưới `models/` và thư mục `models/phobert/`. Kết quả trong `models/experiment/` sẽ không tự xuất hiện trên giao diện. [Bộ kiểm thử](../../tests/test_core.py) cũng chỉ nạp LR tại `models/lr_text.joblib`.

Nếu bỏ `urls.csv`, script bỏ qua RF nhưng vẫn chạy phép thử luật trên cột `urls` của email test. Tệp RF cũ trong thư mục đầu ra vẫn còn nếu đã tồn tại. Dùng thư mục mới để tránh ghép nhầm các lần chạy.
