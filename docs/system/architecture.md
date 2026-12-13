# Kiến trúc và cách ra quyết định

[Trang tài liệu](../README.md) · [Chạy thử](quickstart.md) · [Dữ liệu](../training/data.md) · [Mô hình đe dọa](../security/threat-model.md)

Ứng dụng có hai giai đoạn. Các script huấn luyện ghi mô hình và báo cáo xuống đĩa. Khi người dùng phân tích thư, Streamlit nạp mô hình từ `models/` và tính kết quả cho đầu vào mới.

## Một email đi qua những bước nào?

```mermaid
flowchart TD
    File["Tệp email"] --> Parse["parse_email_bytes"]
    Parse --> Build["build_text"]
    Input["Tiêu đề và nội dung nhập tay hoặc từ CSV"] --> Build
    Build --> Mask["mask_text"]
    Mask --> Model["LR, NB hoặc PhoBERT"]
    Model --> Decision["Giữ điểm văn bản hoặc trộn điểm URL"]
    Build --> URLs["extract_urls và analyze_urls"]
    URLs --> Max["Điểm URL cao nhất"]
    Max --> Decision
    Decision --> Label["Chọn nhãn theo điểm và ngưỡng phishing"]
    Label --> Result["Kết quả"]
    Build --> Cues["find_cues"]
    Parse --> Flags["Cảnh báo kỹ thuật"]
    Cues --> Result
    Flags --> Result
    URLs --> Result
```

1. **Đọc thư.** [core/common.py](../../core/common.py) nhận diện tệp `.eml` theo phần mở rộng hoặc các dòng header MIME ở đầu tệp, ưu tiên phần `text/plain` trong thư MIME. Nếu có thêm bản HTML, hàm đọc cả các đích liên kết chưa xuất hiện trong văn bản. Với thư chỉ có HTML, hàm bỏ nội dung `script` và `style`, lấy chữ và bổ sung các địa chỉ liên kết. Với văn bản thuần, hàm thử lần lượt bảng mã `utf-8-sig`, `utf-16`, `cp1258`, `latin-1` và tách dòng tiêu đề mở đầu bằng `Subject:`, `Tiêu đề:` hoặc `Chủ đề:`. Tệp đính kèm nằm ngoài phạm vi phân tích.
2. **Tách hai đầu vào.** `build_text` ghép tiêu đề với nội dung và thu gọn khoảng trắng. Mô hình văn bản nhận bản đã thay URL và số điện thoại khớp mẫu bằng `[URL]` và `[PHONE]`. Nhánh URL và hàm dò dấu hiệu nhận bản trước khi che.
3. **Dự đoán.** Các lớp trong [core/models.py](../../core/models.py) trả về một hàng xác suất cho mỗi thư qua `predict_proba`. Thứ tự mặc định là `ham`, `spam`, `phishing`. Mã xử lý tra vị trí lớp theo `model.labels`.
4. **Chọn nhãn.** Hàm `analyze` trong [app.py](../../app.py) áp dụng cấu hình ở thanh bên. `tab_batch` thực hiện lại quy tắc này cho từng dòng sau khi dự đoán văn bản theo lô tối đa 32 thư. Khi sửa quy tắc, cần đối chiếu cả hai nơi.

## Điểm URL tác động thế nào?

[core/urls.py](../../core/urls.py) trích các URL bắt đầu bằng `http://`, `https://` hoặc `www.`, bỏ dấu câu ở cuối và loại bản trùng theo thứ tự xuất hiện. Tab **Kiểm tra URL** nhận từng dòng trực tiếp. `parse_url` thêm `http://` nếu thiếu giao thức. Mã chấm điểm dựa trên chuỗi URL, không truy cập trang đích hay theo chuyển hướng.

Gọi `r` là điểm luật giới hạn trong khoảng 0–1 và `m` là xác suất phishing từ RandomForest trên 23 đặc trưng. Danh sách đặc trưng và thứ tự đầu vào nằm trong `FEATURE_NAMES`.

| Chế độ ở thanh bên | Điểm của từng URL |
| --- | --- |
| Chỉ luật (`rules`) | `r` |
| Chỉ RandomForest (`model`) | `m` nếu nạp được mô hình, nếu thiếu thì dùng `r` |
| Luật + RandomForest (`combined`, mặc định) | `max(r, (r + m) / 2)` nếu có mô hình, nếu thiếu thì dùng `r` |

Mỗi thẻ URL hiển thị lý do từ luật, kể cả khi chọn **Chỉ RandomForest**. Mức thấp ứng với điểm dưới 0,30, trung bình từ 0,30 đến dưới 0,60 và cao từ 0,60 trở lên.

Khi bật **Kết hợp điểm URL vào kết quả** và thư chứa URL, `fuse_url` lấy điểm cao nhất `s` trong thư và tính lại điểm phishing với trọng số `w` (mặc định 0,30).

```text
phishing_mới = (1 − w) × phishing_văn_bản + w × s
```

Hai lớp còn lại chia phần điểm còn dư theo tỷ lệ ban đầu. Nếu cả hai cùng bằng 0, mỗi lớp nhận một nửa phần còn dư. Điểm URL có thể làm tăng hoặc giảm điểm phishing. Tắt kết hợp vẫn cho phép xem các thẻ URL.

## Vì sao nhãn có thể khác bảng so sánh?

Ứng dụng gán `phishing` khi điểm cuối của lớp này **lớn hơn hoặc bằng ngưỡng** (mặc định 0,50). Dưới ngưỡng, ứng dụng lấy lớp có điểm cao nhất trong cả ba lớp. Vì thế, nâng ngưỡng lên 0,90 vẫn có thể cho kết quả `phishing` nếu lớp đó đứng đầu.

Ví dụ minh họa với điểm URL 0,90 và trọng số 0,30.

| Bước | ham | spam | phishing | Nhãn |
| --- | ---: | ---: | ---: | --- |
| Chỉ văn bản | 0,60 | 0,20 | 0,20 | ham |
| Sau khi trộn, ngưỡng 0,50 | 0,4425 | 0,1475 | 0,41 | ham |
| Giữ điểm đã trộn, hạ ngưỡng xuống 0,40 | 0,4425 | 0,1475 | 0,41 | phishing |

Bảng **So sánh các mô hình** luôn dùng dòng đầu trong ví dụ này cho mô hình tương ứng. Kết luận chính phản ánh cả hai tùy chọn của người dùng. Muốn đối chiếu trực tiếp với bảng, tắt kết hợp URL, đặt ngưỡng 0,50 và bấm **Phân tích** lại.

## Đọc phần giải thích

- **LR và NB.** `SklearnTextModel.explain` nhân TF-IDF với chênh lệch giữa trọng số của lớp đang giải thích và trung bình các lớp còn lại. LR dùng hệ số hồi quy, NB dùng log xác suất đặc trưng. Bảng xếp theo trị tuyệt đối của điểm. Khi tô màu, mỗi cụm hai từ chia đều đóng góp cho hai từ.
- **PhoBERT.** `PhoBERTModel.explain` chia văn bản thành tối đa 48 nhóm theo mặc định, lần lượt bỏ từng nhóm và đo mức giảm xác suất của lớp cần giải thích. Đây là phép xấp xỉ, cần nhiều lượt suy luận. Có thể tắt **Giải thích chi tiết** để chạy nhanh hơn.
- **Dấu hiệu nội dung và kỹ thuật.** `find_cues` dò 10 nhóm cụm từ (7 nhóm phishing, 3 nhóm spam) trên bản viết thường, bỏ dấu. `parse_email_bytes` so miền người gửi với Reply-To, đọc kết quả xác thực đã ghi trong header và đối chiếu chữ hiển thị với đích liên kết. Các cảnh báo này chỉ xuất hiện trong phần giải thích. Ứng dụng không tự xác minh chữ ký email.

Điểm từ khóa chỉ giải thích nhánh văn bản cho nhãn cuối cùng. Khi URL hoặc ngưỡng làm đổi nhãn, hãy xem cả mục **Chỉ văn bản** và **Liên kết**.

## Công cụ hỗ trợ phân tích & Kiểm thử trên giao diện SOC

Ứng dụng Streamlit ([app.py](../../app.py)) cung cấp 6 tab chuyên biệt cho quy trình phân tích và kiểm thử chất lượng (QA):

- **🛡️ Phân tích Email:** Chấm điểm nguy cơ và mức độ đe dọa SOC (`CRITICAL` / `HIGH` / `MEDIUM` / `LOW` / `SAFE`), tô sáng XAI, đối chiếu đồng thuận đồng thời giữa PhoBERT, LR và NB, hiển thị nhãn trạng thái xác thực gốc `SPF`/`DKIM`/`DMARC` (RFC 8601), tự động **defang** URL (`hxxps://...[.]...`) và xuất báo cáo **IOC (JSON)**.
- **📂 Quét Hàng loạt & QA:** Nạp tệp `.eml`/`.txt`/`.csv` hoặc bộ kiểm thử sẵn (`samples/mau_hang_loat.csv`, `data/val.csv`, `data/test.csv`), tính chỉ số QA, ma trận nhầm lẫn và cung cấp **Trình soi lỗi** tách riêng Bỏ sót Phishing (FN) và Báo nhầm Ham → Phishing (FP).
- **🔗 Kiểm tra URL:** Phân tích tĩnh URL và hiển thị chi tiết bảng **23 đặc trưng** (`FEATURE_LABELS_VI`) cùng lý do từ bộ luật.
- **🧪 Kiểm thử Né tránh (Adversarial QA Lab):** Mô phỏng trực tiếp 5 kỹ thuật né tránh (`no_diacritics`, `leetspeak`, `spacing`, `uppercase`, `benign_padding`) trên bất kỳ email nào và đo mức độ giữ vững dự đoán trên từng mô hình.
- **📊 Đánh giá Mô hình & 🕘 Nhật ký SOC:** Theo dõi telemetry từ `models/metrics_*.json`, so sánh độ bền đa mô hình và xuất nhật ký phiên.

## Vị trí cần tìm khi chỉnh sửa

| Công việc | Điểm bắt đầu |
| --- | --- |
| Thay cách đọc tệp, che thông tin, trích IOC, mức độ đe dọa SOC hoặc tăng cường dữ liệu | [core/common.py](../../core/common.py) và [tests/test_core.py](../../tests/test_core.py) |
| Thêm đặc trưng URL, defang IOC hoặc nhãn mô tả | [core/urls.py](../../core/urls.py), sau đó huấn luyện lại RandomForest bằng [train_baselines.py](../../train_baselines.py) để khớp thứ tự cột |
| Đổi cách lưu hoặc nạp mô hình | [train_baselines.py](../../train_baselines.py), [train_phobert.py](../../train_phobert.py) và các hàm `available_models`, `load_model`, `load_url_model` trong [core/models.py](../../core/models.py) |
| Thêm chỉ số báo cáo | `full_report` trong [core/evaluation.py](../../core/evaluation.py) và `tab_metrics` trong [app.py](../../app.py) |
| Đổi giao diện SOC hoặc luồng kiểm thử QA | `sidebar`, `tab_single`, `tab_batch`, `tab_url`, `tab_adversarial`, `tab_metrics`, `tab_history_and_playbook` trong [app.py](../../app.py) và [.streamlit/config.toml](../../.streamlit/config.toml) |

Streamlit dùng `st.cache_resource` cho mô hình và `st.session_state` cho kết quả gần nhất (`last`, `batch`, `batch_preset`) cùng lịch sử (`history`). **Xóa nhật ký phiên** chỉ đặt lại `history`. Mỗi lần chạy hàng loạt, lịch sử nhận tối đa 200 dòng đầu tiên.
