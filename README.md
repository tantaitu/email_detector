# Phát hiện email / URL lừa đảo tiếng Việt (ham – spam – phishing)

Đề tài 8: *Phát hiện email/URL lừa đảo bằng NLP* — baseline **Logistic Regression** (và Naive Bayes) so với **PhoBERT**, có nhánh **URL**, đánh giá độ bền và **app Streamlit** có giải thích kết quả.

## Cấu trúc
```
app.py                  # ứng dụng Streamlit
train_baselines.py      # huấn luyện LR + Naive Bayes + mô hình URL (có thanh tiến độ)
train_phobert.py        # fine-tune PhoBERT (có thanh tiến độ theo epoch/batch)
core/                   # lõi: tiền xử lý, URL, mô hình + giải thích, đánh giá
data/                   # train.csv, val.csv, test.csv (email), urls.csv
samples/                # .eml/.txt/.csv mẫu để thử chức năng tải tệp
tests/test_core.py      # kiểm thử nhanh
.vscode/                # cấu hình chạy/debug sẵn (F5)
models/                 # nơi lưu mô hình sau khi huấn luyện
```

## 1. Cài đặt trong VS Code
1. Cài **Python 3.10 – 3.12** và VS Code (extension *Python*).
2. `File → Open Folder…` chọn thư mục này.
3. Mở Terminal (`Ctrl+``) rồi tạo môi trường:
   ```bash
   python -m venv .venv
   # Windows (PowerShell):  .venv\Scripts\Activate.ps1      (nếu bị chặn: Set-ExecutionPolicy -Scope Process Bypass)
   # macOS / Linux:         source .venv/bin/activate
   pip install -r requirements.txt
   ```
   *Có GPU NVIDIA:* cài torch bản CUDA trước (lệnh lấy ở https://pytorch.org/get-started/locally/), sau đó mới `pip install -r requirements.txt`.
4. `Ctrl+Shift+P → Python: Select Interpreter →` chọn `.venv`.

## 2. Huấn luyện (có thanh loading)
Mở tab **Run and Debug** (`Ctrl+Shift+D`), chọn cấu hình rồi bấm ▶ (F5); hoặc chạy lệnh trong terminal:

| Bước | Cấu hình VS Code | Lệnh | Thời gian |
|---|---|---|---|
| 1 | *1. Train Logistic Regression + Naive Bayes + URL* | `python train_baselines.py` | ~1 phút (CPU) |
| 2 (GPU) | *2a. Train PhoBERT (GPU)* | `python train_phobert.py` | vài phút/epoch trên GPU 8GB+ |
| 2 (CPU) | *2b. Train PhoBERT (CPU, cấu hình nhẹ)* | `python train_phobert.py --epochs 2 --batch_size 8 --max_len 128 --train_limit 2000 --eval_limit 400 --robust_rows 100` | vài chục phút |

Thanh tiến độ hiển thị: tổng tiến độ, từng epoch, từng batch kèm `loss`, `lr`, `val_acc`, `macro-F1`. Mô hình tốt nhất (theo macro-F1 trên val) được lưu tự động; có dừng sớm khi val không cải thiện.
> PhoBERT tải từ Hugging Face lần đầu (~500MB), cần Internet. Hết bộ nhớ GPU → giảm `--batch_size` (hoặc dùng `--grad_accum 2`) hoặc `--max_len 128`.

Sau khi train, thư mục `models/` có `lr_text.joblib`, `nb_text.joblib`, `url_model.joblib`, `phobert/`, và `metrics_*.json` (dùng cho tab *Đánh giá mô hình*).

## 3. Chạy app
F5 với cấu hình *3. Chạy app (Streamlit)*, hoặc:
```bash
python -m streamlit run app.py
```
Trình duyệt mở tại http://localhost:8501. App chạy được ngay với LR/NB; PhoBERT sẽ hiện "chưa huấn luyện" cho tới khi chạy bước 2.

### Chức năng
- **Phân tích email:** dán nội dung hoặc **tải tệp từ máy** (`.eml`, `.txt`, `.html`; thử file trong `samples/`). Có 4 email mẫu bấm là chạy.
- **Giải thích tại sao có nhãn đó:** tóm tắt lý do bằng tiếng Việt; nội dung email được tô màu theo đóng góp của từng từ; bảng từ/cụm từ quan trọng; dấu hiệu nội dung (đòi OTP, thúc giục, giả danh…); phân tích từng URL (mạo danh thương hiệu, IP, TLD lạ…); dấu hiệu kỹ thuật của `.eml` (Reply-To lệch, SPF/DKIM fail, liên kết hiển thị khác liên kết thật).
- **Hàng loạt:** nhiều `.eml/.txt` hoặc một CSV; tải kết quả CSV. Nếu CSV có cột `label` (ham/spam/phishing) app tính accuracy, F1, ma trận nhầm lẫn **trên dữ liệu thật của bạn**.
- **Kiểm tra URL** độc lập.
- **Đánh giá mô hình:** so sánh LR/NB/PhoBERT, ma trận nhầm lẫn, độ chính xác theo nguồn, độ bền (bỏ dấu, leetspeak, chèn ký tự…), ablation nhánh URL, đường cong huấn luyện.
- **Thanh bên:** chọn mô hình, bật/tắt nhánh URL + trọng số, ngưỡng cảnh báo phishing, giải thích chi tiết, số từ khóa; so sánh nhiều mô hình cùng lúc; **Lịch sử** phiên và tải về.

## 4. Cách giải thích hoạt động
- **LR / Naive Bayes:** điểm của mỗi từ/cụm 2 từ = TF-IDF × (trọng số lớp được dự đoán − trung bình các lớp khác). Chính xác và tức thì.
- **PhoBERT:** *occlusion* — bỏ từng cụm từ, đo xác suất nhãn giảm bao nhiêu (xấp xỉ; mỗi cụm là một lần suy luận nên chậm hơn, nhất là trên CPU).
- **Nhánh URL:** điểm luật (có lý do) và/hoặc RandomForest; trộn muộn `P'(phishing) = (1−w)·P(văn bản) + w·điểm URL` khi thư có URL.

## 5. Hạn chế (nên nêu trong báo cáo)
1. **Dữ liệu không có email Việt thật:** gồm email tiếng Việt *sinh theo mẫu* + email tiếng Anh (Nazario, SpamAssassin, Enron…) *dịch máy*. Điểm cao (~95%+) trên `test.csv` phần lớn do dữ liệu dễ và mỗi nguồn gần như một nhãn; **không đại diện hiệu năng thực tế**. Hãy tự thu thập 100–200 email Việt thật, lưu CSV có cột `label`, rồi đánh giá ở tab *Hàng loạt*.
2. Mô hình URL huấn luyện trên URL tổng hợp; ưu tiên đọc phần "Lý do" của luật. Điểm thấp không bảo đảm URL an toàn.
3. `pyvi` chỉ là bộ tách từ xấp xỉ cho PhoBERT (bản gốc dùng VnCoreNLP/RDRSegmenter).
4. Công cụ hỗ trợ, không thay thế việc tự kiểm tra: đừng bấm link hay đưa OTP khi chưa chắc.

## 6. Lỗi thường gặp
| Triệu chứng | Cách xử lý |
|---|---|
| `No module named core` | Chạy lệnh từ **thư mục gốc dự án** (VS Code: mở đúng thư mục này) |
| `pyvi` không cài được | Bỏ qua và chạy PhoBERT với `--seg none` (kém hơn một chút) |
| `CUDA out of memory` | `--batch_size 8` hoặc `--max_len 128` hoặc `--grad_accum 2` |
| Thanh tiến độ hiện ký tự lạ (Windows) | Dùng Terminal của VS Code (đã đặt `PYTHONUTF8=1`) |
| App báo "chưa huấn luyện" | Chạy bước 1/2 ở mục 2 rồi bấm *Rerun* trong app |
| Kiểm thử | `python tests/test_core.py` |
