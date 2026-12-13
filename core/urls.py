"""Phân tích URL: đặc trưng thủ công, điểm rủi ro theo luật (có giải thích) và mô hình RandomForest."""
from __future__ import annotations
import math, re
from urllib.parse import urlparse

from .common import URL_RE

SUSPICIOUS_TLD = {"top", "xyz", "click", "online", "site", "info", "vip", "club", "icu", "shop", "work", "link", "tk", "ml", "ga", "cf", "gq", "buzz", "rest"}
SHORTENERS = {"bit.ly", "tinyurl.com", "t.co", "goo.gl", "is.gd", "rb.gy", "cutt.ly", "s.id", "ow.ly", "tiny.cc", "shorturl.at"}
SUSP_WORDS = ["xacthuc", "baomat", "verify", "secure", "login", "signin", "update", "capnhat", "otp", "kiemtra", "nhanthuong",
              "cskh", "hotro", "support", "account", "kichhoat", "confirm", "banking", "wallet", "password", "matkhau"]
SLD2 = {"com", "net", "org", "edu", "gov", "co", "ac", "info"}  # nhãn cấp 2 hay đi kèm ccTLD (com.vn, co.uk...)

# thương hiệu hay bị mạo danh -> miền chính thức
BRAND_DOMAINS = {
    "vietcombank": {"vietcombank.com.vn", "vietcombank.com"}, "vcb": {"vietcombank.com.vn"},
    "bidv": {"bidv.com.vn"}, "techcombank": {"techcombank.com", "techcombank.com.vn"},
    "mbbank": {"mbbank.com.vn"}, "vpbank": {"vpbank.com.vn"}, "agribank": {"agribank.com.vn"},
    "sacombank": {"sacombank.com.vn", "sacombank.com"}, "acb": {"acb.com.vn"},
    "momo": {"momo.vn", "mservice.com.vn"}, "zalopay": {"zalopay.vn"}, "zalo": {"zalo.me", "zaloapp.com", "zalo.vn"},
    "viettelpay": {"viettelpay.vn"}, "viettel": {"viettel.vn", "viettel.com.vn", "viettelpost.vn", "viettelpay.vn"},
    "vinaphone": {"vinaphone.com.vn"}, "mobifone": {"mobifone.vn"},
    "vnpost": {"vnpost.vn"}, "ghn": {"ghn.vn"}, "evn": {"evn.com.vn"}, "shopee": {"shopee.vn", "shopee.com"},
    "lazada": {"lazada.vn", "lazada.com"}, "tiki": {"tiki.vn"}, "paypal": {"paypal.com"},
    "microsoft": {"microsoft.com", "office.com", "live.com", "outlook.com", "microsoftonline.com"},
    "google": {"google.com", "gmail.com", "google.com.vn", "googleapis.com"}, "facebook": {"facebook.com", "fb.com", "fb.me"},
    "apple": {"apple.com", "icloud.com"}, "netflix": {"netflix.com"}, "dropbox": {"dropbox.com"},
    "tongcucthue": {"gdt.gov.vn"}, "dichvucong": {"dichvucong.gov.vn"}, "vneid": {"vneid.gov.vn"},
}


ALL_OFFICIAL = set().union(*BRAND_DOMAINS.values())


def registered_domain(host: str) -> str:
    parts = host.lower().strip(".").split(".")
    if len(parts) <= 2: return ".".join(parts)
    if len(parts[-1]) == 2 and parts[-2] in SLD2: return ".".join(parts[-3:])
    return ".".join(parts[-2:])


def _edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _entropy(s: str) -> float:
    if not s: return 0.0
    return -sum(s.count(c) / len(s) * math.log2(s.count(c) / len(s)) for c in set(s))


def extract_urls(text: str):
    seen, out = set(), []
    for u in URL_RE.findall(text or ""):
        u = u.rstrip(".,;:!?")
        if u not in seen: seen.add(u); out.append(u)
    return out


def parse_url(url: str):
    u = url.strip()
    if not re.match(r"^[a-z][a-z0-9+.-]*://", u, re.I): u = "http://" + u
    p = urlparse(u)
    host = (p.hostname or "").lower()
    return u, p, host


def brand_impersonation(host: str):
    """Trả về (brand, lý do) nếu host mạo danh thương hiệu; ngược lại None."""
    reg = registered_domain(host)
    if reg in ALL_OFFICIAL: return None
    labels = re.split(r"[.\-]", host)
    sld = reg.split(".")[0]
    for brand, official in BRAND_DOMAINS.items():
        if reg in official: continue                      # miền chính thức
        if len(brand) >= 4 and brand in host.replace("-", "").replace(".", ""):
            return brand, f"chứa tên '{brand}' nhưng miền gốc là '{reg}', không phải miền chính thức"
        if len(brand) >= 5:                               # gõ sai tên (typosquatting)
            for lab in labels + [sld]:
                if lab != brand and abs(len(lab) - len(brand)) <= 2 and _edit_distance(lab, brand) <= 2 and len(lab) >= 5:
                    return brand, f"'{lab}' giống '{brand}' (nghi gõ sai tên thương hiệu)"
    return None


def url_features(url: str) -> dict:
    u, p, host = parse_url(url)
    labels = [x for x in host.split(".") if x]
    tld = labels[-1] if labels else ""
    path_q = (p.path or "") + ("?" + p.query if p.query else "")
    low = u.lower()
    imp = brand_impersonation(host) if host else None
    return {
        "url_len": len(u), "host_len": len(host), "n_dots": host.count("."), "n_hyphens_host": host.count("-"),
        "n_digits_host": sum(c.isdigit() for c in host), "digit_ratio": sum(c.isdigit() for c in u) / max(len(u), 1),
        "has_ip": int(bool(re.fullmatch(r"\d{1,3}(\.\d{1,3}){3}", host))), "has_at": int("@" in u.split("?")[0]),
        "is_https": int(p.scheme == "https"), "n_subdomains": max(len(labels) - len(registered_domain(host).split(".")), 0),
        "susp_tld": int(tld in SUSPICIOUS_TLD), "punycode": int("xn--" in host), "path_len": len(p.path or ""),
        "n_params": len(p.query.split("&")) if p.query else 0, "host_entropy": _entropy(host),
        "has_port": int(p.port not in (None, 80, 443)), "shortener": int(registered_domain(host) in SHORTENERS),
        "susp_words": sum(w in low for w in SUSP_WORDS), "brand_mismatch": int(imp is not None),
        "double_slash_path": int("//" in (p.path or "")), "n_path_segments": len([x for x in (p.path or "").split("/") if x]),
        "long_hex_token": int(bool(re.search(r"[0-9a-f]{10,}", path_q.lower()))),
        "ext_php": int(bool(re.search(r"\.(php|asp|aspx|exe|apk|zip|scr)\b", path_q.lower()))),
    }


FEATURE_NAMES = list(url_features("https://example.com/").keys())

FEATURE_LABELS_VI = {
    "url_len": "Độ dài URL",
    "host_len": "Độ dài tên miền (host)",
    "n_dots": "Số dấu chấm trong host",
    "n_hyphens_host": "Số dấu gạch ngang trong host",
    "n_digits_host": "Số chữ số trong host",
    "digit_ratio": "Tỷ lệ chữ số trong URL",
    "has_ip": "Dùng địa chỉ IP trực tiếp",
    "has_at": "Chứa ký tự '@' che đích",
    "is_https": "Sử dụng HTTPS",
    "n_subdomains": "Số cấp tên miền con",
    "susp_tld": "Đuôi miền (TLD) đáng ngờ",
    "punycode": "Tên miền punycode (xn--)",
    "path_len": "Độ dài đường dẫn (path)",
    "n_params": "Số tham số truy vấn",
    "host_entropy": "Entropy của tên miền",
    "has_port": "Dùng cổng mạng không chuẩn",
    "shortener": "Dịch vụ rút gọn liên kết",
    "susp_words": "Số từ khóa nhạy cảm",
    "brand_mismatch": "Mạo danh / typosquatting thương hiệu",
    "double_slash_path": "Chứa '//' trong path",
    "n_path_segments": "Số phân đoạn đường dẫn",
    "long_hex_token": "Chứa chuỗi hex dài (≥10 ký tự)",
    "ext_php": "Đuôi tệp động/thực thi (.php, .exe...)",
}


def defang_url(url: str) -> str:
    """Chuyển URL sang dạng defang an toàn cho báo cáo SOC (http->hxxp, '.' trong host -> '[.]')."""
    u, p, host = parse_url(url)
    scheme = re.sub(r"^http", "hxxp", p.scheme, flags=re.I)
    defanged_host = host.replace(".", "[.]") if host else ""
    port = f":{p.port}" if p.port else ""
    path_q = (p.path or "") + (f"?{p.query}" if p.query else "") + (f"#{p.fragment}" if p.fragment else "")
    return f"{scheme}://{defanged_host}{port}{path_q}"


def rule_score(url: str):
    """Điểm rủi ro 0..1 theo luật + danh sách lý do (tiếng Việt)."""
    u, p, host = parse_url(url)
    f = url_features(url)
    flags, score = [], 0.0

    def add(w, msg):
        nonlocal score
        score += w; flags.append(msg)

    imp = brand_impersonation(host) if host else None
    if f["has_ip"]: add(0.55, "Dùng địa chỉ IP thay cho tên miền")
    if f["has_at"]: add(0.45, "Có ký tự '@' trong URL (che địa chỉ thật)")
    if f["punycode"]: add(0.45, "Tên miền dạng punycode (xn--), có thể dùng ký tự giả mạo")
    if imp: add(0.6, f"Mạo danh thương hiệu: {imp[1]}")
    if f["shortener"]: add(0.25, "Dùng dịch vụ rút gọn link (không thấy đích đến)")
    if f["susp_tld"]: add(0.3, f"Đuôi miền '.{host.split('.')[-1]}' thường bị lạm dụng")
    if f["n_subdomains"] >= 3: add(0.3, f"Quá nhiều tên miền con ({f['n_subdomains']})")
    if f["n_hyphens_host"] >= 2: add(0.2, "Tên miền có nhiều dấu gạch ngang")
    if f["susp_words"] >= 2: add(0.3, "Chứa nhiều từ khóa nhạy cảm (xác thực, bảo mật, login...)")
    elif f["susp_words"] == 1: add(0.1, "Chứa từ khóa nhạy cảm (xác thực/đăng nhập/cập nhật...)")
    if not f["is_https"]: add(0.15, "Không dùng HTTPS")
    if f["has_port"]: add(0.15, "Dùng cổng lạ")
    if f["ext_php"]: add(0.1, "Đường dẫn trỏ tới tệp động/thực thi (.php, .exe, .apk...)")
    if f["url_len"] > 90: add(0.1, "URL rất dài")
    if f["host_entropy"] > 3.6 and f["host_len"] > 18: add(0.15, "Tên miền trông ngẫu nhiên")
    return min(score, 1.0), flags


class URLModel:
    """RandomForest trên đặc trưng URL (huấn luyện bằng train_baselines.py)."""
    def __init__(self, clf):
        self.clf = clf

    def prob(self, url: str) -> float:
        import numpy as np
        x = np.array([[url_features(url)[k] for k in FEATURE_NAMES]], dtype=float)
        return float(self.clf.predict_proba(x)[0, 1])


def analyze_urls(urls, method="combined", url_model: URLModel | None = None):
    """method: 'rules' | 'model' | 'combined'. Trả về list dict(url, score, flags, model_prob)."""
    out = []
    for u in urls:
        rs, flags = rule_score(u)
        mp = url_model.prob(u) if url_model is not None else None
        if method == "model" and mp is not None: s = mp
        elif method == "combined" and mp is not None: s = max(rs, 0.5 * rs + 0.5 * mp)
        else: s = rs
        out.append(dict(url=u, score=float(s), rule_score=float(rs), model_prob=mp, flags=flags))
    return out


def fuse_url(probs, url_score: float, w: float, labels):
    """Late fusion: trộn xác suất phishing của văn bản với điểm URL (chỉ khi email có URL)."""
    import numpy as np
    probs = np.asarray(probs, dtype=float).copy()
    k = labels.index("phishing")
    p_new = (1 - w) * probs[k] + w * url_score
    others = [i for i in range(len(probs)) if i != k]
    rest_old = probs[others].sum()
    if rest_old > 0: probs[others] = probs[others] * (1 - p_new) / rest_old
    else: probs[others] = (1 - p_new) / len(others)
    probs[k] = p_new
    return probs / probs.sum()
