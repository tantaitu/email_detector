# Dữ liệu email và URL

[Trang tài liệu](../README.md) · [Baseline](baseline.md) · [PhoBERT](phobert.md) · [Đánh giá](../evaluation/methodology.md)

## Nguồn và quy ước nhãn

Trong 6.521 thư, 3.204 thư do kịch bản tiếng Việt tạo ra (`synthetic`), 3.317 thư được dịch từ tiếng Anh (`translated_*`). Repo có các CSV đã chia tập. Các bước tạo kịch bản, thu thập và dịch không có script đi kèm để tái chạy từ dữ liệu thô.

| Nhãn | Tiêu chí gợi ý khi gán nhãn mới | Nguồn thư dịch trong CSV |
| --- | --- | --- |
| `ham` | Thư được mong đợi, kể cả thông báo bảo mật chính đáng. | Enron ham, SpamAssassin ham |
| `spam` | Quảng cáo hoặc thư hàng loạt không mong muốn, chưa có bằng chứng về hành vi lừa đảo. | Enron spam, SpamAssassin spam |
| `phishing` | Dùng thủ đoạn gian dối để lấy thông tin, chiếm quyền tài khoản hoặc yêu cầu chuyển tiền. | Nazario, Nigerian Fraud |

Mỗi giá trị `translated_*` gắn với đúng một nhãn. Ngay cả khi không đưa cột `source` vào mô hình, cách viết, độ dài thư hay dấu vết dịch máy vẫn có thể giúp dự đoán nguồn. Hãy xem riêng lỗi của từng nguồn. Với dữ liệu mới, nên để hai người đọc độc lập, lưu căn cứ gán nhãn và tách các trường hợp chưa thống nhất khỏi tập đánh giá cho đến khi được rà soát.

## Dữ liệu huấn luyện email

Hai script đọc ba tệp riêng trong [data/](../../data/). Bảng dưới đếm bản ghi CSV ở phiên bản `3192966`. Một thư có thể chứa nhiều dòng văn bản, vì vậy đếm dòng bằng `wc -l` sẽ cho số lớn hơn.

| Tệp | ham | spam | phishing | Tổng thư | Có URL trong cột `urls` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `train.csv` | 1.396 | 1.211 | 1.654 | 4.261 | 1.558 |
| `val.csv` | 369 | 340 | 422 | 1.131 | 391 |
| `test.csv` | 374 | 345 | 410 | 1.129 | 485 |
| **Tổng** | **2.139** | **1.896** | **2.486** | **6.521** | **2.434** |

| Cột | Cách mã nguồn sử dụng |
| --- | --- |
| `label` | Ánh xạ `ham → 0`, `spam → 1`, `phishing → 2` theo [core/common.py](../../core/common.py). Giữ đủ ba lớp trong tập train. |
| `text` | Văn bản trước khi che. Dùng để tăng cường tập train và tạo biến thể thử độ bền trên test. |
| `text_masked` | Đầu vào có sẵn cho mô hình văn bản khi huấn luyện và đánh giá. |
| `source` | Nhóm kết quả theo nguồn trên val và test. |
| `urls` | Chuỗi JSON chứa danh sách URL dùng trong phép so sánh nhánh URL trên test. Ghi `[]` nếu không có URL. |
| `subject`, `body` | Tiêu đề và nội dung ban đầu. Hai script không tự ghép lại hai cột này khi đọc CSV. |
| `id`, `category`, `template_id`, `split`, `n_urls`, `has_diacritics`, `lang`, `text_en` | Thông tin bổ sung. Với email, tên tệp quyết định tập dữ liệu. |

### Kiểm tra trước khi huấn luyện

Trong ba tệp hiện tại, không có hai tập nào dùng chung `id`, `template_id`, chuỗi `text` hoặc `text_masked` giống hệt nhau. Phần tổng hợp có 66 mẫu kịch bản train, 22 mẫu val và 22 mẫu test. Phép so khớp chính xác vẫn có thể bỏ qua thư gần trùng hay các thư cùng chiến dịch.

Chạy đoạn Python sau từ thư mục gốc để kiểm tra lại sau khi đổi dữ liệu. So sánh các chuỗi nguyên gốc, kể cả dấu câu và khoảng trắng.

```python
import csv
import json
from collections import Counter
from itertools import combinations
from core.common import LABELS, build_text, model_text
from core.urls import extract_urls

splits = {}
for split in ("train", "val", "test"):
    with open(f"data/{split}.csv", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    splits[split] = rows
    assert len({r["id"] for r in rows}) == len(rows)
    assert {r["label"] for r in rows} == set(LABELS)
    assert all(r["split"] == split and r["text_masked"].strip() for r in rows)
    urls = [json.loads(r["urls"]) for r in rows]
    assert all(isinstance(u, list) and len(u) == int(r["n_urls"]) for u, r in zip(urls, rows))
    rebuilt = [build_text(r["subject"], r["body"]) for r in rows]
    diff = sum(model_text(r["subject"], r["body"]) != r["text_masked"] for r in rows)
    print(split, len(rows), Counter(r["label"] for r in rows), "khác chuỗi", diff)
    print("Có URL theo CSV / dựng lại", sum(map(bool, urls)),
          sum(bool(extract_urls(t)) for t in rebuilt))
    print("Phân bố", Counter((r["source"], r["label"]) for r in rows))

for a, b in combinations(splits, 2):
    for col in ("id", "template_id", "text", "text_masked"):
        shared = {r[col] for r in splits[a]} & {r[col] for r in splits[b]}
        print(a, b, col, "số giá trị chung", len(shared))
```

### Chuẩn bị dữ liệu mới

Chỉ sử dụng thư được phép xử lý. Loại dữ liệu nhận dạng theo [hướng dẫn bảo vệ dữ liệu](../security/threat-model.md). Gom bản sao, bản dịch, thư cùng luồng và cùng chiến dịch vào một tập trước khi tăng cường. Nếu mục tiêu là nhận diện chiến dịch mới, dành giai đoạn muộn hơn cho test và kiểm tra giao nhau giữa các nhóm.

Tạo các cột đầu vào bằng hàm của ứng dụng. Ví dụ này minh họa một dòng. Bổ sung `id`, `split` và `template_id` hoặc mã nhóm để kiểm tra cách chia tập.

```python
import json
from core.common import build_text, mask_text
from core.urls import extract_urls

subject = "Lịch họp"
body = "Xem thông báo tại https://example.org/meeting"
text = build_text(subject, body)
urls = extract_urls(text)
row = {
    "label": "ham", "subject": subject, "body": body, "source": "demo",
    "text": text, "text_masked": mask_text(text),
    "urls": json.dumps(urls, ensure_ascii=False), "n_urls": len(urls),
}
```

### Vì sao tab Hàng loạt có thể khác báo cáo?

Đánh giá ngoại tuyến đọc thẳng `text_masked` và `urls`. Giao diện dựng lại văn bản và tìm URL từ các cột được chọn. Với `subject` và `body`, đoạn kiểm tra trên cho kết quả sau.

| Tập | Chuỗi khác `text_masked` | Thư có URL theo CSV | Thư có URL khi dựng lại |
| --- | ---: | ---: | ---: |
| train | 789 | 1.558 | 1.620 |
| val | 256 | 391 | 406 |
| test | 240 | 485 | 497 |

Chuỗi khác nhau chưa chắc làm thay đổi nhãn. Khi so sánh, ghi rõ cách tạo đầu vào, cách chấm URL và ngưỡng. Nếu sửa quy trình tiền xử lý, tạo phiên bản dữ liệu mới cho cả ba tập rồi huấn luyện và đánh giá lại.

## Dữ liệu huấn luyện URL

[data/urls.csv](../../data/urls.csv) có 3.200 bản ghi với các cột `id`, `url`, `label`, `source`, `split`. Random Forest học bài toán **nhị phân**. Trong dữ liệu kèm theo, 1.600 URL `phishing` là lớp 1, còn 800 URL `legit` và 800 URL `spam_site` cùng thuộc lớp 0.

| Tập | phishing | legit | spam_site | Tổng |
| --- | ---: | ---: | ---: | ---: |
| train | 1.110 | 564 | 561 | 2.235 |
| val | 236 | 112 | 115 | 463 |
| test | 254 | 124 | 124 | 502 |

[train_baselines.py](../../train_baselines.py) dùng cột `split` để chọn train và val. Script không tính chỉ số riêng cho 502 URL test. Xem [phép đo bổ sung](../evaluation/baseline-results.md). Mục `url_fusion` trong báo cáo lấy URL từ thư trong `test.csv`. Một URL thuộc `spam_site` vẫn có thể đáng ngờ dù nằm trong lớp âm của bài toán nhị phân.

## Đưa thư vào ứng dụng

**Một thư.** Dán tiêu đề hoặc nội dung, hoặc tải một tệp `.eml`, `.txt`, `.html`, `.htm`. Với văn bản thuần, đặt `Subject:`, `Tiêu đề:` hoặc `Chủ đề:` ở dòng đầu nếu muốn tách tiêu đề. Để xem các cảnh báo về người gửi và xác thực, hãy dùng tệp `.eml` có header gốc.

**Nhiều thư.** Tải nhiều tệp `.eml` hoặc `.txt` cùng lúc, hoặc tải **đúng một CSV**. Giao diện chỉ mở trình chọn cột khi CSV là tệp duy nhất. Cả 45 dòng của [mau_hang_loat.csv](../../samples/mau_hang_loat.csv) đều trùng với thư test theo bộ ba `subject`, `body`, `label`. Chỉ dùng tệp này để thử chức năng. Có thể lưu mẫu sau dưới dạng UTF-8.

```csv
subject,body,label
Lịch họp,"Mời cả nhóm họp lúc 9 giờ, phòng 302.",ham
Khuyến mãi cuối tuần,Giảm giá 30% cho đơn hàng đầu tiên.,spam
Thông báo tài khoản,Yêu cầu gửi mã OTP để mở khóa tài khoản.,phishing
```

- **Nội dung** cần một cột văn bản. Ứng dụng ưu tiên lần lượt `body`, `text`, `content`, `noi_dung`, sau đó đến cột đầu tiên. Bạn có thể chọn cột khác.
- **Tiêu đề** mặc định là `subject` nếu có. Nếu cột nội dung đã chứa tiêu đề, hãy chọn **(không có)** để tránh lặp.
- **Nhãn thật** là tùy chọn. Để tính chỉ số, tên cột phải là `label`, giá trị phải khớp chính xác `ham`, `spam` hoặc `phishing`. Dòng trống nhãn, sai chữ hoa hoặc có khoảng trắng thừa vẫn được dự đoán nhưng bị loại khi tính chỉ số.

Nút **Tải kết quả (CSV)** xuất `ket_qua_phan_tich.csv` cho toàn bộ lô, kể cả các dòng bị ẩn bởi bộ lọc. Tệp chứa tên tệp hoặc số thứ tự, tối đa 70 ký tự đầu của tiêu đề hoặc thư, dự đoán, điểm ba lớp, số URL, điểm URL cao nhất và tối đa ba dấu hiệu nội dung. Giữ lại CSV ban đầu để đối chiếu nhãn thật vì cột này được bỏ khi xuất.
