# Mô hình đe dọa và giới hạn phát hiện

[Trang tài liệu](../README.md) · [Kiểm tra email](email-triage.md) · [Kiến trúc](../system/architecture.md) · [Đánh giá](../evaluation/methodology.md)

## Phạm vi phòng thủ

Hệ thống hỗ trợ người nhận và người phân tích nhận diện thư đáng ngờ trước khi thực hiện yêu cầu trong thư. Tài sản cần bảo vệ gồm tài khoản, mã xác thực, tiền, thông tin cá nhân và nội dung trao đổi nội bộ. Quyết định xác minh hay báo cáo sự cố vẫn do người dùng hoặc nhóm phụ trách đưa ra.

Giả định người gửi có thể kiểm soát tiêu đề, văn bản, HTML, địa chỉ hiển thị và URL. Tệp do người dùng tải lên có thể thiếu thông tin xác thực đáng tin cậy. Ứng dụng không kết nối hộp thư, không tự cách ly hay xóa thư và không quét tệp đính kèm.

## Tình huống cần đánh giá

| Tình huống | Điều cần kiểm tra | Tín hiệu dự án có thể cung cấp | Sai số cần theo dõi |
| --- | --- | --- | --- |
| Giả danh ngân hàng, ví điện tử hoặc dịch vụ công | Yêu cầu tiết lộ thông tin, yêu cầu đăng nhập bất ngờ, đích liên kết | Điểm văn bản, lý do của luật URL, chênh lệch giữa chữ hiển thị và đích HTML | Phishing bị gán ham hoặc spam |
| Giả danh lãnh đạo, đối tác để yêu cầu thanh toán (BEC) | Thay đổi tài khoản nhận tiền, yêu cầu chuyển gấp, người nhận phản hồi | Ngữ cảnh văn bản, dấu hiệu chuyển khoản, miền Reply-To nếu có | Recall phishing riêng trên thư không URL |
| Thông báo giao dịch, thư hỗ trợ IT hợp lệ | Thông báo có khớp hoạt động đã biết không? Thư cảnh báo giữ bí mật hay yêu cầu tiết lộ? | Cụm từ đóng góp, kiểu yêu cầu, thông tin người gửi | Ham → phishing theo từng nhóm `transaction`, `it` |
| Quảng cáo kèm liên kết | Nội dung chào hàng hay có mục đích chiếm đoạt? | Nhãn spam, điểm URL, thay đổi nhãn sau khi trộn | Spam → phishing và số cảnh báo phải rà soát |
| Thư chứa ảnh, mã QR hoặc tệp đính kèm, rất ít chữ | Có đủ nội dung đọc được để kết luận không? | Phần chữ và liên kết trích được, nếu có | Số thư thiếu bằng chứng cần chuyển người phân tích |

Với tập test hiện tại, có 222/410 thư phishing không có URL trong cột `urls`. Báo cáo riêng nhóm này giúp phát hiện vấn đề mà chỉ số trên thư có liên kết không thể hiện. Các tình huống trên là kế hoạch kiểm tra. Dữ liệu hiện tại chưa đủ để kết luận cho mọi tình huống.

## Tín hiệu nào quyết định nhãn?

| Thành phần | Tác động đến dự đoán | Giới hạn |
| --- | --- | --- |
| LR, NB hoặc PhoBERT | Tạo điểm cho ba lớp từ văn bản đã che URL và số điện thoại khớp mẫu. | Dữ liệu dịch và kịch bản có thể để lại dấu vết nguồn. PhoBERT có thể cắt phần cuối thư dài. |
| Luật URL và Random Forest | Khi bật kết hợp và có URL, điểm cao nhất có thể tăng hoặc giảm điểm phishing. | [Mã chấm URL](../../core/urls.py) chỉ xét chuỗi. Không xác minh quyền sở hữu tên miền, chứng chỉ, nội dung trang hay đích sau chuyển hướng. Cách tách miền gốc là quy tắc gần đúng. |
| Ngưỡng phishing | Có thể nâng một nhãn khác thành phishing. | Nếu phishing đứng đầu, tăng ngưỡng vẫn có thể cho cùng nhãn. Xem [ví dụ số](../system/architecture.md). |
| Từ khóa và dấu hiệu kỹ thuật | Cung cấp thêm thông tin để người đọc kiểm chứng. Các cờ này không cộng điểm trực tiếp. | Từ “OTP” có thể nằm trong câu khuyên bảo mật. Miền Reply-To khác người gửi cũng có thể xuất hiện khi dùng dịch vụ gửi thư. |

Một liên kết lấy từ HTML có thể được thêm vào nội dung và tham gia chấm điểm. **Cờ cảnh báo** về sự khác nhau giữa đích và chữ hiển thị lại chỉ có vai trò giải thích.

### Hiểu đúng các trường xác thực & Trích xuất IOC

[parse_email_bytes](../../core/common.py) đọc `Authentication-Results` và `Received-SPF`, giữ nguyên trạng thái gốc vào trường `auth_status` (`pass`, `fail`, `softfail`, `none`, `permerror`, `not_found`) để hiển thị trực quan trên giao diện SOC, đồng thời tạo cờ cảnh báo khi gặp trạng thái không đạt. Nhờ giữ trạng thái gốc, chuyên viên có thể phân biệt `dkim=none` (chưa ký) với `dkim=fail` (chữ ký sai).

Hàm `extract_iocs` kết hợp `defang_url` tự động chuyển các liên kết trích được sang định dạng an toàn (`hxxps://ten-mien[.]top/...`) và gom nhóm tên miền, registered domain, IPv4, email, số điện thoại để xuất báo cáo JSON phục vụ chặn lọc tại SEG/Firewall mà không gây rủi ro bấm nhầm.

Ứng dụng không tự thực hiện kiểm tra SPF, DKIM, DMARC hay xác định máy chủ nào đã ghi kết quả. Với tệp rời, cần đối chiếu nguồn header trong hệ thống thư tin cậy nếu có quyền truy cập. [RFC 8601, mục 7.1](https://www.rfc-editor.org/rfc/rfc8601.html#section-7.1) mô tả rủi ro khi tin trường xác thực giả mạo.

### Phòng thủ trước tấn công né tránh (Adversarial Evasion)

Kẻ tấn công thường biến đổi văn bản email bằng cách bỏ dấu tiếng Việt, thay chữ bằng số/ký hiệu (`leetspeak`: `o→0`, `i→1`, `a→@`), viết hoa toàn bộ (`uppercase`), chèn ký tự xen giữa từ (`spacing`) hoặc chèn đoạn văn vô hại (`benign_padding`) nhằm vượt qua bộ lọc NLP. Thực nghiệm trong [kết quả đánh giá](../evaluation/baseline-results.md) cho thấy PhoBERT tiêu chuẩn tụt mạnh trước `leetspeak` (54,89%) và `uppercase` (65,28%). Việc bổ sung **huấn luyện đối kháng (`--adv_aug 0.15`)** và **Label Smoothing (`0.05`)** giúp nâng độ bền `leetspeak` lên **87,98%** và `uppercase` lên **88,48%**, đồng thời có thể kiểm thử trực tiếp từng kịch bản trên tab **Kiểm thử Né tránh** của ứng dụng.

## Bảo vệ dữ liệu và mô hình

| Giai đoạn | Thực hành đề xuất |
| --- | --- |
| Thu thập | Xác định quyền sử dụng, mục đích, người được truy cập và thời hạn lưu. Giữ thư gốc trong nơi lưu trữ được kiểm soát. Dùng bản đã ẩn danh để nghiên cứu. |
| Tiền xử lý | Rà soát tên, địa chỉ email, mã khách hàng, số tài khoản, bí mật và tham số định danh trong URL. `mask_text` chỉ thay URL và một số dạng số điện thoại trong đầu vào văn bản. Các cột nguồn và bản xuất vẫn cần xử lý riêng. |
| Huấn luyện | Giữ thư thật và tệp xuất chứa dữ liệu cá nhân ngoài Git. Lưu mã băm dữ liệu, phiên bản thư viện, nguồn mô hình và người phê duyệt nhãn. Rà soát mẫu mới trước khi đưa vào train. |
| Nạp mô hình | [core/models.py](../../core/models.py) dùng `joblib.load`. Chỉ nạp tệp tự tạo hoặc đã xác minh nguồn. [Tài liệu scikit-learn](https://scikit-learn.org/stable/model_persistence.html) nêu rủi ro thực thi mã khi nạp mô hình từ nguồn không tin cậy. |
| Chạy ứng dụng | Dữ liệu tải lên đến máy chạy Streamlit. Ưu tiên môi trường cục bộ cho demo. Xác minh quyền truy cập và nơi lưu dữ liệu trước khi dùng máy chủ chung. |
| Xuất và chia sẻ | Kiểm tra tiêu đề, đầu thư, tên tệp, URL trong ảnh chụp và CSV. Nút **Xóa lịch sử** chỉ xóa `history`, còn kết quả gần nhất nằm ở `last` và `batch` trong phiên. |

**Điều kiện để cân nhắc triển khai** gồm kiểm tra trên dữ liệu độc lập, thống nhất mức cảnh báo nhầm chấp nhận được, có người rà soát trường hợp thiếu bằng chứng và theo dõi chất lượng theo thời gian. Các con số trên dữ liệu tổng hợp chưa đủ để tự động chặn thư.
