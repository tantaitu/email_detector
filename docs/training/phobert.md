# Tinh chỉnh PhoBERT cho email tiếng Việt

[Trang tài liệu](../README.md) · [Dữ liệu](data.md) · [Baseline](baseline.md) · [Đánh giá](../evaluation/methodology.md)

[PhoBERT của Nguyen và Nguyen (2020)](https://aclanthology.org/2020.findings-emnlp.92/) là mô hình ngôn ngữ tiền huấn luyện cho tiếng Việt. Trong đề tài này, một câu hỏi đáng thử là khả năng phân biệt lời cảnh báo “không cung cấp OTP” với yêu cầu cung cấp OTP. Đánh giá riêng các thư có cùng từ khóa và khác mục đích để kiểm tra giả thuyết đó.

## Chuẩn bị và chạy

Từ thư mục gốc, kích hoạt [môi trường Python](../system/quickstart.md) và cài đầy đủ [requirements.txt](../../requirements.txt). Script dùng mặc định mô hình nền kiến trúc PhoBERT `bkai-foundation-models/vietnamese-bi-encoder` (cùng kiến trúc RoBERTa 64.001 token BPE + tách từ PyVi, mở công khai trên Hugging Face). Nếu muốn dùng `vinai/phobert-base` hoặc `vinai/phobert-base-v2`, cần đăng nhập Hugging Face (`hf auth login`) do hai kho này hiện đặt chế độ yêu cầu xác thực (*gated repo*).

```bash
python -m pip install -r requirements.txt
python train_phobert.py --help
python -c "from pyvi import ViTokenizer; print(ViTokenizer.tokenize('Thông báo tài khoản'))"
```

Để thử với ít dữ liệu hơn, dùng lệnh sau thay cho lệnh huấn luyện mặc định. Thư mục đầu ra riêng giúp tránh ghi đè cả mô hình lẫn báo cáo đầy đủ.

```bash
python train_phobert.py --out_dir models/experiment/phobert --epochs 2 --batch_size 8 --max_len 128 --train_limit 2000 --eval_limit 400 --robust_rows 100
```

Để huấn luyện đầy đủ theo cấu hình vô địch đã kiểm chứng trên GPU (kết hợp **huấn luyện đối kháng** và **label smoothing** cho bài toán an ninh mạng), chạy lệnh mặc định:

```bash
python train_phobert.py
```

Cấu hình mặc định áp dụng `--aug_frac 0.15 --adv_aug 0.15 --label_smoothing 0.05 --epochs 5 --lr 2e-5 --robust_rows 600 --seed 42`, đồng bộ trực tiếp 15% tăng cường bỏ dấu và 600 mẫu kiểm thử độ bền với [baseline](baseline.md).

## Quy trình tinh chỉnh

1. [train_phobert.py](../../train_phobert.py) ưu tiên CUDA (bật tự động FP16 `autocast`), sau đó MPS rồi CPU. Cấu hình mặc định lấy 4.261 thư train gốc, thêm 15% bản bỏ dấu/viết thường (`--aug_frac 0.15`, 639 mẫu) và 15% bản **tăng cường đối kháng** (`--adv_aug 0.15`, gồm 7,5% `uppercase` và 7,5% `leetspeak`, tổng 640 mẫu), tạo thành **5.540 mẫu train**. Tập val và test giữ nguyên tuyệt đối để tránh rò rỉ dữ liệu.
2. [segment_vi](../../core/common.py) dùng PyVi trước khi tokenizer chia văn bản thành các đơn vị con. [Tác giả PhoBERT khuyến nghị RDRSegmenter](https://github.com/VinAIResearch/PhoBERT#notes) như khi tiền huấn luyện. Repo hỗ trợ PyVi và chế độ bỏ tách từ. Nếu PyVi không nạp được, hàm có thể trả lại nguyên văn dù cấu hình ghi `pyvi`. Kiểm tra khả năng nạp PyVi ở cả máy huấn luyện và máy chạy ứng dụng. Với PyVi 0.1.1, ví dụ trên cho kết quả `Thông_báo tài_khoản`.
3. Tokenizer đệm theo batch và cắt chuỗi theo `max_len` (256 token cho kiến trúc PhoBERT). Đơn vị là token của tokenizer, khác số từ đếm theo khoảng trắng. Với thư dài, kiểm tra xem phần yêu cầu hành động có nằm ngoài đoạn được giữ lại hay không.
4. Mô hình cập nhật cả bộ mã hóa và đầu phân loại ba lớp. Với lớp có `n_c` mẫu trong `N` mẫu train, trọng số trong cross-entropy là `N / (3 × max(n_c, 1))`, kết hợp **`label_smoothing=0.05`** để giảm hiện tượng quá tự tin (*overconfidence*) và giúp xác suất hiệu chỉnh tốt hơn khi trộn điểm URL. AdamW dùng lịch tăng rồi giảm tuyến tính tốc độ học (`warmup=0.1`). Chuẩn gradient được giới hạn ở 1,0.
5. Cuối mỗi epoch, script đo loss, accuracy và macro-F1 trên val. Khi macro-F1 tăng, mô hình và tokenizer được lưu lại. Sau khi dừng, script nạp lại bản tốt nhất bằng [PhoBERTModel](../../core/models.py) để chạy báo cáo đầy đủ (val, test, 5 biến thể tấn công né tránh trên 600 mẫu và ablation URL).

## Tham số và bộ nhớ

| Tham số | Mặc định | Ý nghĩa khi điều chỉnh |
| --- | --- | --- |
| `--data_dir`, `--out_dir` | `data`, `models/phobert` | Thư mục chứa CSV đầu vào và thư mục lưu trọng số/tokenizer (báo cáo JSON ghi ở thư mục cha của `--out_dir`). |
| `--model_name` | `bkai-foundation-models/vietnamese-bi-encoder` | Mô hình nền kiến trúc PhoBERT trên Hugging Face (có thể đổi sang `vinai/phobert-base` / `vinai/phobert-base-v2` nếu đã đăng nhập HF). |
| `--epochs`, `--patience` | 5, 3 | Số epoch tối đa và số epoch chờ cải thiện trên val trước khi dừng sớm. |
| `--batch_size`, `--grad_accum`, `--max_len` | 16, 1, 256 | Giảm batch hoặc chiều dài chuỗi khi thiếu bộ nhớ. Tăng tích lũy gradient để gộp nhiều batch nhỏ cho một lần cập nhật. |
| `--lr`, `--weight_decay`, `--warmup` | 2e-5, 0.01, 0.1 | Tốc độ học, hệ số giảm trọng số và tỷ lệ bước khởi động. |
| `--seg` | `pyvi` | Dùng `none` để bỏ tách từ. Nếu không nhập được PyVi, `segment_vi` giữ nguyên văn bản. Giữ môi trường tách từ nhất quán khi huấn luyện và dự đoán. |
| `--aug_frac`, `--adv_aug`, `--seed` | 0.15, 0.15, 42 | Tỷ lệ tăng cường bỏ dấu (`aug_frac`), tỷ lệ tăng cường đối kháng `uppercase`/`leetspeak` (`adv_aug`) và seed cố định. |
| `--label_smoothing` | 0.05 | Làm mượt nhãn trong cross-entropy, hạn chế quá khớp và tăng khả năng hiệu chỉnh xác suất. |
| `--train_limit`, `--eval_limit` | 0, 0 | 0 dùng toàn bộ. Khi giới hạn, train được lấy mẫu sau tăng cường, còn val và test lấy **các dòng đầu tiên**. |
| `--robust_rows`, `--no_amp` | 600, tắt | Đặt số dòng bằng 0 để bỏ đánh giá độ bền. Thêm `--no_amp` để tắt tính toán hỗn hợp FP16 trên CUDA. |

Khi thiếu bộ nhớ lúc huấn luyện, thử `--batch_size 8 --grad_accum 2` để mỗi bước cập nhật đủ hai batch vẫn xử lý 16 mẫu. Tăng `grad_accum` một mình không giảm kích thước batch. Lượt đánh giá cuối dùng `PhoBERTModel(..., batch_size=32)` riêng. Nếu chỉ lỗi ở bước này, kiểm tra cấu hình đánh giá và độ dài token trước khi chạy lại.

## Tệp đầu ra và điều kiện so sánh

Thư mục mặc định `models/phobert/` chứa trọng số, tokenizer và `app_config.json` ghi nhãn, chiều dài tối đa, chế độ tách từ và tên mô hình gốc. `metrics_phobert.json` nằm ở **thư mục cha** của `--out_dir`. Hai thư mục mô hình cùng cấp có thể ghi đè báo cáo của nhau.

Đối chiếu `params`, `history[].val_macro_f1`, `val.n` và `test.n` với [phiếu thực nghiệm](../evaluation/experiment-log.md) và [kết quả đã đo](../evaluation/baseline-results.md). Lần chạy đầy đủ có 1.131 thư val và 1.129 thư test; cấu hình mặc định trên GPU RTX 5060 đạt **Test Accuracy 98,05%**, **Test Macro-F1 98,03%**, **FPR ham→phishing 0,53%** và nâng độ bền trước tấn công `leetspeak` từ 54,89% lên **87,98%**.
