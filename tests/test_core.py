"""Kiểm thử nhanh (không cần pytest):  python tests/test_core.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from core.common import PERTURBATIONS, URL_RE, find_cues, mask_text, parse_email_bytes, perturb, strip_diacritics
from core.urls import extract_urls, fuse_url, registered_domain, rule_score

ROOT = Path(__file__).resolve().parents[1]
ok = 0
def check(cond, msg):
    global ok
    assert cond, "THẤT BẠI: " + msg
    ok += 1; print("  ok -", msg)

print("Tiền xử lý")
check(strip_diacritics("Tài khoản Đỗ") == "Tai khoan Do", "bỏ dấu tiếng Việt")
check("[URL]" in mask_text("vào https://a.top/x ngay") and "[PHONE]" in mask_text("gọi 0912 345 678"), "che URL và SĐT")
for k in PERTURBATIONS:
    t = "Tài khoản bị khóa, xác thực tại https://x.top/a?b=1 ngay"
    check(URL_RE.findall(perturb(t, k)) == URL_RE.findall(t) or k == "uppercase", f"biến đổi '{k}' giữ nguyên URL")
check(any("OTP" in m.upper() or "otp" in m for _, _, ms in find_cues("Cung cấp mã OTP ngay lập tức") for m in ms), "dò dấu hiệu OTP")

print("URL")
check(rule_score("https://www.vietcombank.com.vn/")[0] == 0.0, "miền chính thức không bị phạt")
check(rule_score("https://vietcombank.com.vn.xacthuc-77.top/verify")[0] >= 0.6, "mạo danh subdomain bị bắt")
check(rule_score("http://103.5.6.7/momo/login.php")[0] >= 0.6, "URL dùng IP bị bắt")
check(registered_domain("a.b.vietcombank.com.vn") == "vietcombank.com.vn", "tách miền gốc com.vn")
check(extract_urls("xem https://a.com/x. và www.b.com!") == ["https://a.com/x", "www.b.com"], "trích URL")
p = fuse_url(np.array([.1, .2, .7]), 0.9, 0.3, ["ham", "spam", "phishing"])
check(abs(p.sum() - 1) < 1e-9 and p[2] > 0.7, "trộn URL giữ tổng xác suất = 1")

print("Đọc email")
for f, subj in [("phishing_vcb.eml", "Vietcombank"), ("ham_cong_viec.eml", "Lịch họp"), ("spam_khuyen_mai.txt", "SALE")]:
    r = parse_email_bytes(f, (ROOT / "samples" / f).read_bytes())
    check(subj in r["subject"] and "�" not in r["body"], f"đọc {f} đúng tiếng Việt")
check(len(parse_email_bytes("phishing_vcb.eml", (ROOT / "samples/phishing_vcb.eml").read_bytes())["header_flags"]) >= 3, "phát hiện Reply-To/SPF/liên kết giả")

print("Mô hình (cần chạy train_baselines.py trước)")
from core.models import available_models, load_model
av = available_models(ROOT / "models")
if av["lr"][1]:
    m = load_model("lr", ROOT / "models")
    pr = m.predict_proba([mask_text("Tài khoản bị khóa, nhập mã OTP tại https://vcb-xacthuc.top ngay"), mask_text("Lịch họp dự án vào 9h30 ngày mai tại phòng họp")])
    check(m.labels[pr[0].argmax()] == "phishing", "LR nhận ra phishing")
    check(m.labels[pr[1].argmax()] == "ham", "LR nhận ra thư thường")
    sc, top = m.explain(mask_text("Tài khoản bị khóa, nhập mã OTP"), 2)
    check(len(top) > 0, "giải thích trả về từ khóa")
else:
    print("  (bỏ qua – chưa có models/lr_text.joblib)")
print(f"\nTất cả {ok} kiểm tra đạt.")
