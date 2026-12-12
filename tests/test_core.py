"""Kiểm thử nhanh (không cần pytest):  python tests/test_core.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from core.common import (
    PERTURBATIONS, URL_RE, assess_threat, detect_obfuscation, extract_iocs, find_cues, map_mitre_attack, mask_text,
    normalize_adversarial, parse_email_bytes, perturb, strip_diacritics,
)
from core.urls import FEATURE_LABELS_VI, FEATURE_NAMES, defang_url, extract_urls, fuse_url, registered_domain, rule_score

ROOT = Path(__file__).resolve().parents[1]
ok = 0


def check(cond, msg):
    global ok
    assert cond, "THẤT BẠI: " + msg
    ok += 1
    print("  ok -", msg)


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
check(defang_url("https://vietcombank-thongbao.top/login") == "hxxps://vietcombank-thongbao[.]top/login", "defang URL an toàn cho SOC")
check(len(FEATURE_LABELS_VI) == len(FEATURE_NAMES) == 23, "đủ mô tả tiếng Việt cho 23 đặc trưng URL")

print("Đọc email & An ninh mạng (IOC/SOC)")
for f, subj in [("phishing_vcb.eml", "Vietcombank"), ("ham_cong_viec.eml", "Lịch họp"), ("spam_khuyen_mai.txt", "SALE")]:
    r = parse_email_bytes(f, (ROOT / "samples" / f).read_bytes())
    check(subj in r["subject"] and "\ufffd" not in r["body"], f"đọc {f} đúng tiếng Việt")
parsed_vcb = parse_email_bytes("phishing_vcb.eml", (ROOT / "samples/phishing_vcb.eml").read_bytes())
check(len(parsed_vcb["header_flags"]) >= 3, "phát hiện Reply-To/SPF/liên kết giả")
check(parsed_vcb["auth_status"]["spf"] == "fail" and parsed_vcb["auth_status"]["dkim"] == "none", "trích trạng thái SPF/DKIM gốc")
iocs = extract_iocs(parsed_vcb["body"], sender=parsed_vcb["sender"], reply_to=parsed_vcb["reply_to"])
check(len(iocs["urls_defanged"]) >= 1 and "vietcombank-thongbao.top" in iocs["registered_domains"], "trích IOC tên miền & URL defang")
check(assess_threat("phishing", 0.95, 1.0, parsed_vcb["header_flags"])["level"] == "CRITICAL", "đánh giá mức độ đe dọa SOC")

# Kiểm tra các nâng cấp NLP + An ninh mạng mới
obf_sample = "T\u200bài kh0ản V\u0456etcombank bị khóa, nhập m@ O.T.P tại https://vcb-xacthuc.top/login"
obf_flags = detect_obfuscation(obf_sample)
obf_codes = {x["code"] for x in obf_flags}
check({"zero_width", "homoglyph", "leetspeak", "split_word"}.issubset(obf_codes), "phát hiện Zero-Width, Homoglyph, Leetspeak & tách từ")
cleaned, steps = normalize_adversarial(obf_sample)
check("\u200b" not in cleaned and "OTP" in cleaned and "https://vcb-xacthuc.top/login" in cleaned and len(steps) >= 3, "lá chắn chuẩn hóa né tránh giữ nguyên URL")

spoof_eml = (
    b"From: \"Vietcombank CSKH\" <support@gmail.com>\r\n"
    b"Return-Path: <bounce@evil-mailer.top>\r\n"
    b"DKIM-Signature: v=1; a=rsa-sha256; d=evil-mailer.top; s=s1; bh=abc; b=xyz\r\n"
    b"Subject: Canh bao tai khoan\r\n\r\n"
    b"Vui long nhap ma OTP ngay.\r\n"
)
parsed_spoof = parse_email_bytes("spoof.eml", spoof_eml)
check(parsed_spoof["alignment"]["display_name_spoof"] is not None, "phát hiện Display-Name Spoofing")
check(parsed_spoof["alignment"]["spf_aligned"] is False and parsed_spoof["alignment"]["dkim_aligned"] is False, "phát hiện lệch DMARC Alignment (SPF & DKIM d=)")

mitre_tags = map_mitre_attack("phishing", find_cues(cleaned), [{"url": "https://vcb-xacthuc.top/login", "score": 0.9, "flags": ["mạo danh thương hiệu"]}], parsed_spoof["header_flags"], obf_flags)
mitre_ids = {t["id"] for t in mitre_tags}
check({"T1566.002", "T1598", "T1656", "T1027"}.issubset(mitre_ids), "ánh xạ tự động MITRE ATT&CK (T1566.002/T1598/T1656/T1027)")

print("Mô hình (cần chạy train_baselines.py / train_phobert.py trước)")
from core.models import available_models, load_model
av = available_models(ROOT / "models")
if av["lr"][1]:
    m = load_model("lr", ROOT / "models")
    pr = m.predict_proba([mask_text("Tài khoản bị khóa, nhập mã OTP tại https://vcb-xacthuc.top ngay"), mask_text("Lịch họp dự án vào 9h30 ngày mai tại phòng họp")])
    check(m.labels[pr[0].argmax()] == "phishing", "LR nhận ra phishing")
    check(m.labels[pr[1].argmax()] == "ham", "LR nhận ra thư thường")
    sc, top = m.explain(mask_text("Tài khoản bị khóa, nhập mã OTP"), 2)
    check(len(top) > 0, "LR giải thích trả về từ khóa")
else:
    print("  (bỏ qua LR – chưa có models/lr_text.joblib)")
if av["phobert"][1]:
    mp = load_model("phobert", ROOT / "models")
    prp = mp.predict_proba([mask_text("Tài khoản bị khóa, nhập mã OTP tại https://vcb-xacthuc.top ngay"), mask_text("Lịch họp dự án vào 9h30 ngày mai tại phòng họp")])
    check(mp.labels[prp[0].argmax()] == "phishing", "PhoBERT nhận ra phishing")
    check(mp.labels[prp[1].argmax()] == "ham", "PhoBERT nhận ra thư thường")
    scp, topp = mp.explain(mask_text("Tài khoản bị khóa, nhập mã OTP"), 2, max_units=12)
    check(len(topp) > 0, "PhoBERT giải thích trả về từ khóa")
else:
    print("  (bỏ qua PhoBERT – chưa có models/phobert/)")
print(f"\nTất cả {ok} kiểm tra đạt.")
