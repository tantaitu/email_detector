# Kết quả thực nghiệm & Đánh giá An ninh mạng

[Trang tài liệu](../README.md) · [Phương pháp](methodology.md) · [Huấn luyện baseline](../training/baseline.md) · [Tinh chỉnh PhoBERT](../training/phobert.md)

**Trên 1.129 thư test, PhoBERT kết hợp huấn luyện đối kháng (Adversarial Training + Label Smoothing) đạt kết quả tốt nhất toàn diện: Accuracy 98,05%, Macro-F1 98,03%, Recall phishing 98,78% và tỷ lệ báo nhầm ham→phishing chỉ 0,53% (2/374 thư).** Đồng thời trên tập validation, PhoBERT đạt Macro-F1 cao nhất (**92,92%**) và giảm cảnh báo nhầm ham so với cả LR và Naive Bayes.

## Điều kiện tái lập

- **Phần cứng & môi trường:** CPU Intel Core i7-14650HX, GPU NVIDIA GeForce RTX 5060 Laptop (8 GB VRAM, CUDA 12.8, FP16), Python 3.12.3, PyTorch 2.11.0+cu128, Transformers 5.27.1, PyVi 0.1.1, scikit-learn 1.10.0, NumPy 2.5.5, pandas 3.1.2, joblib 1.6.0.
- **Baselines (`python train_baselines.py`):** TF-IDF 1–2 gram (51.036 đặc trưng, `--aug_frac 0.15`), LR (`C=10`, dừng sớm ở vòng 8, giữ vòng 3), NB (`alpha=0.01`), URL RandomForest (200 cây, 23 đặc trưng).
- **PhoBERT (`python train_phobert.py`):** Mô hình nền kiến trúc PhoBERT `bkai-foundation-models/vietnamese-bi-encoder` (RoBERTa 64.001 BPE + tách từ PyVi, `max_len=256`, `batch_size=16`, `lr=2e-5`, `seed=42`). So sánh 3 cấu hình:
  1. **PhoBERT chuẩn:** `--aug_frac 0.15 --adv_aug 0 --label_smoothing 0` (chọn epoch 2 trên val).
  2. **PhoBERT đối kháng (Vô địch, lưu tại `models/phobert/`):** `--epochs 5 --aug_frac 0.15 --adv_aug 0.15 --label_smoothing 0.05` (chọn epoch 5 trên val).
  3. **PhoBERT 7-epoch đối chứng:** `--epochs 7 --lr 2.5e-5 --aug_frac 0.20 --adv_aug 0.20 --label_smoothing 0.05`.

## 1. So sánh tổng thể các mô hình (Nhánh văn bản)

Mỗi thư nhận nhãn có xác suất văn bản cao nhất (`argmax`), chưa trộn điểm URL hay điều chỉnh ngưỡng giao diện.

| Tập | Mô hình | Accuracy | Macro-F1 | Precision phishing | Recall phishing | Bỏ sót phishing | Ham → phishing |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| val | LR (TF-IDF) | 88,95% | 88,52% | 84,62% | 99,05% | 4/422 | 67/369 (18,16%) |
| val | NB (TF-IDF) | 91,25% | 91,20% | 84,23% | 100,00% | 0/422 | 68/369 (18,43%) |
| val | PhoBERT (chuẩn) | 92,13% | 92,24% | 84,90% | 98,58% | 6/422 | 64/369 (17,34%) |
| **val** | **PhoBERT (+Adv +LS, vô địch)** | **92,84%** | **92,92%** | **86,34%** | **98,82%** | **5/422** | **57/369 (15,45%)** |
| test | LR (TF-IDF) | 96,37% | 96,25% | 97,59% | 98,78% | 5/410 | 0/374 (0,00%) |
| test | NB (TF-IDF) | 96,55% | 96,47% | 96,00% | 99,51% | 2/410 | 7/374 (1,87%) |
| test | PhoBERT (chuẩn) | 97,70% | 97,68% | 97,11% | 98,29% | 7/410 | 3/374 (0,80%) |
| **test** | **PhoBERT (+Adv +LS, vô địch)** | **98,05%** | **98,03%** | **97,59%** | **98,78%** | **5/410** | **2/374 (0,53%)** |

### Ma trận nhầm lẫn trên tập test (`n = 1.129`)

Hàng là nhãn thật, cột là nhãn dự đoán.

| Nhãn thật | LR (ham / spam / phish) | NB (ham / spam / phish) | PhoBERT vô địch (ham / spam / phish) |
| --- | ---: | ---: | ---: |
| **ham (374)** | 359 / 15 / 0 | 355 / 12 / 7 | **369 / 3 / 2** |
| **spam (345)** | 11 / 324 / 10 | 8 / 327 / 10 | **4 / 333 / 8** |
| **phishing (410)** | 2 / 3 / 405 | 2 / 0 / 408 | **3 / 2 / 405** |

**Nhận xét an ninh mạng về lỗi khó (Hard Ham & BEC không URL):**
- Trên `val`, phần lớn cảnh báo nhầm ham rơi vào hai nhóm có từ khóa bảo mật/tài chính là `it` (*"Cảnh báo email lừa đảo... đừng bấm vào liên kết"*) và `transaction` (*"Biên lai thanh toán hóa đơn"*). LR báo nhầm 67 thư (`it: 32, transaction: 31, enron_ham: 4`), NB báo nhầm 68 thư (`it: 32, transaction: 31, enron_ham: 5`), còn **PhoBERT vô địch giảm xuống 57 thư** (`0 enron_ham`, giảm 6 cảnh báo nhầm ở `it`).
- Khi kiểm thử mẫu cảnh báo IT nội bộ có phủ định (*"đừng bấm vào liên kết và không cung cấp mã OTP"*), LR dự đoán `phishing` (67%), NB dự đoán `phishing` (98%), trong khi **PhoBERT nhận diện đúng ngữ cảnh phủ định và hạ `P(phishing)` xuống chỉ còn 5%**.
- Trên **222 thư phishing không có URL** của tập test (tương tự kịch bản BEC / lừa đảo thuần văn bản), LR bắt được **218/222** (98,20%), **PhoBERT bắt được 219/222 (98,65%)**, NB bắt được **220/222** (99,10%). Trên **188 thư phishing có URL**, PhoBERT đạt 186/188 (chỉ văn bản), LR đạt 187/188 và NB đạt 188/188.

## 2. Độ bền trước tấn công né tránh (Adversarial Evasion Robustness)

Đo Macro-F1 trên cùng **600 thư test** (`random_state=0`) dưới 5 kỹ thuật né tránh bộ lọc email tiếng Việt phổ biến.

| Mô hình | Gốc (Clean) | Bỏ dấu (`no_diacritics`) | Thay ký tự (`leetspeak`) | Chèn khoảng trắng (`spacing`) | Viết hoa (`uppercase`) | Chèn câu vô hại (`benign_padding`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LR (TF-IDF, aug 15%) | 96,30% | 93,73% | 86,53% | 96,30% | 96,30% | 94,34% |
| NB (TF-IDF, aug 15%) | 96,17% | 93,27% | 87,52% | 95,85% | 96,17% | 96,42% |
| PhoBERT (chuẩn, không Adv) | 97,32% | 92,45% | **54,89%** | 97,31% | **65,28%** | 96,46% |
| **PhoBERT (+Adv 15% +LS 0.05)** | **98,01%** | 91,69% | **87,98%** | **98,18%** | **88,48%** | **98,18%** |

**Phát hiện quan trọng cho An ninh mạng:**
1. **Lỗ hổng né tránh của Transformer phân biệt hoa/thường:** PhoBERT huấn luyện thông thường dù đạt 97,70% trên dữ liệu sạch nhưng bị kẻ tấn công vượt qua nghiêm trọng khi đổi ký tự kiểu `leetspeak` (tụt **−42,43 điểm** xuống 54,89%) hoặc viết hoa toàn bộ `uppercase` (tụt **−32,04 điểm** xuống 65,28%).
2. **Hiệu quả của Huấn luyện Đối kháng (Adversarial Training):** Chỉ bổ sung 15% mẫu tăng cường đối kháng (`uppercase`, `leetspeak`) trên tập train kết hợp `label_smoothing=0.05` không những **tăng độ chính xác trên dữ liệu sạch** (97,70% → **98,05%**) mà còn đẩy độ bền `leetspeak` tăng **+33,09 điểm** (lên **87,98%**, vượt cả LR lẫn NB) và `uppercase` tăng **+23,20 điểm** (lên **88,48%**), đồng thời giữ `spacing` và `benign_padding` ở mức **98,18%**.

### Tác dụng của tăng cường bỏ dấu trên Baseline (đối chứng 0% vs 15%)

| Mô hình | Tăng cường | Val Macro-F1 | Test Macro-F1 | 600 thư gốc | 600 thư bỏ dấu | Mức giảm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LR | 0% | 89,10% | 95,52% | 96,29% | 82,25% | −14,04 |
| LR | 15% | 88,52% | 96,25% | 96,30% | 93,73% | −2,57 |
| NB | 0% | 91,44% | 96,56% | 96,17% | 85,68% | −10,49 |
| NB | 15% | 91,20% | 96,47% | 96,17% | 93,27% | −2,90 |

## 3. Đóng góp của nhánh URL (Late Fusion Ablation)

Đánh giá trên **485 thư test có URL** (86 ham, 211 spam, 188 phishing), trộn điểm **luật URL** với trọng số `w=0` (chỉ văn bản) so với `w=0,30`.

| Mô hình | Trọng số URL (`w`) | Macro-F1 | Accuracy | Recall phishing | Ham → phishing |
| --- | ---: | ---: | ---: | ---: | ---: |
| LR | 0,00 | 98,75% | 98,97% | 99,47% (187/188) | 0,00% (0/86) |
| LR | 0,30 | 98,92% | 99,18% | 100,00% (188/188) | 0,00% (0/86) |
| NB | 0,00 | 97,73% | 98,35% | 100,00% (188/188) | 4,65% (4/86) |
| NB | 0,30 | 98,61% | 98,97% | 100,00% (188/188) | 1,16% (1/86) |
| **PhoBERT (+Adv +LS)** | **0,00 / 0,30** | **99,00%** | **99,18%** | **98,94% (186/188)** | **1,16% (1/86)** |

Chỉ dùng luật URL (ngưỡng ≥ 0,50) phát hiện **151/188** (80,32%) thư phishing có liên kết và không báo nhầm ham (0%). Với LR, trộn URL giúp phát hiện thêm 1 thư phishing (lên 100%); với NB, trộn URL giúp cắt giảm 3/4 cảnh báo nhầm ham.

## 4. Phân loại 502 URL độc lập (`data/urls.csv`, `split=test`)

Random Forest đạt accuracy **100,00%** trên 463 URL validation và **100,00%** trên 502 URL test (254 phishing, 124 legit, 124 spam_site) tại ngưỡng 0,50.

| Phương pháp | Phát hiện đúng | Bỏ sót (FN) | Báo nhầm (FP) | Accuracy |
| --- | ---: | ---: | ---: | ---: |
| Chỉ luật (Heuristic Rules) | 233 | 21 | 9 | 94,02% |
| Random Forest (23 đặc trưng) | 254 | 0 | 0 | 100,00% |
| Luật + Random Forest (`combined`) | 251 | 3 | 9 | 97,61% |

Lưu ý: Cả 9 URL báo nhầm của bộ luật thuộc lớp `spam_site`. Do tập `urls.csv` sinh theo quy tắc và 152/502 dòng test có miền gốc đã xuất hiện trong train, điểm 100% của RF không đại diện trực tiếp cho URL tấn công zero-day ngoài thực tế — trong vận hành SOC luôn ưu tiên đọc lý do giải thích từ luật kết hợp kiểm tra tên miền.

## Đối chiếu khi lập báo cáo

Bản thảo Word `Bao_cao_phat_hien_email_lua_dao.docx` ghi 2.400 URL train ở Bảng 2.3 và accuracy LR/NB lần lượt là 96,55% và 96,63% ở Bảng 3.4. Phiên bản dữ liệu hiện tại có 2.235 URL train và đầy đủ số liệu tái lập cho cả **LR, NB, PhoBERT (+Adv +LS) và URL** ở các tệp `models/metrics_*.json`. Khi trình bày báo cáo, lấy đồng bộ toàn bộ bảng và ma trận từ cùng lần chạy này và lưu vết bằng [phiếu thực nghiệm](experiment-log.md).
