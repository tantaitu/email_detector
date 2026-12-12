"""Hàm dùng chung: tiền xử lý, biến đổi nhiễu, đọc email, dấu hiệu nghi ngờ."""
from __future__ import annotations
import hashlib, html, random, re, unicodedata
from email import policy
from email.parser import BytesParser
from html.parser import HTMLParser

LABELS = ["ham", "spam", "phishing"]
LABEL2ID = {l: i for i, l in enumerate(LABELS)}
LABEL_VI = {"ham": "Thư hợp lệ (ham)", "spam": "Thư rác (spam)", "phishing": "Lừa đảo (phishing)"}
LABEL_COLOR = {"ham": "#2e7d32", "spam": "#ef6c00", "phishing": "#c62828"}

URL_RE = re.compile(r"(?:https?://|www\.)[^\s<>\"')\]]+", re.I)
PHONE_RE = re.compile(r"(?:\b0\d{2}[\d ]{7,9}\d\b|\b1900 \d{4}\b)")


def strip_diacritics(s: str) -> str:
    s = s.replace("đ", "d").replace("Đ", "D")
    return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")


def mask_text(t: str) -> str:
    """URL -> [URL], số điện thoại -> [PHONE] (giống cách tạo cột text_masked của dataset)."""
    return PHONE_RE.sub("[PHONE]", URL_RE.sub("[URL]", t))


def build_text(subject: str, body: str) -> str:
    subject, body = (subject or "").strip(), (body or "").strip()
    t = f"{subject}. {body}".strip(". ") if subject else body
    return re.sub(r"\s+", " ", t)


def model_text(subject: str, body: str) -> str:
    return mask_text(build_text(subject, body))


def _stable_rng(text: str, kind: str, seed: int) -> random.Random:
    h = hashlib.md5(f"{text[:80]}|{kind}|{seed}".encode("utf-8")).hexdigest()
    return random.Random(int(h[:8], 16))


# ------------------------------------------------------------------ tăng cường & thử độ bền
def augment_df(df, frac=0.15, seed=42, text_col="text", out_col="text_masked"):
    """Thêm bản bỏ dấu/viết thường của một phần train để mô hình bền với email không dấu."""
    import pandas as pd
    rnd = random.Random(seed)
    extra = df.sample(frac=frac, random_state=seed).copy()

    def aug(t):
        parts, urls = URL_RE.split(t), URL_RE.findall(t)
        parts = [strip_diacritics(p).lower() if rnd.random() < .7 else p.lower() for p in parts]
        return "".join(p + (urls[i] if i < len(urls) else "") for i, p in enumerate(parts))

    extra[text_col] = extra[text_col].map(aug)
    extra[out_col] = extra[text_col].map(mask_text)
    return pd.concat([df, extra], ignore_index=True)


PADDING = ["Cảm ơn bạn đã dành thời gian đọc email này.", "Chúc bạn một ngày làm việc hiệu quả và nhiều niềm vui.",
           "Nếu có câu hỏi khác, bạn cứ trả lời thư này, mình sẽ phản hồi sớm nhất có thể.",
           "Báo cáo tuần trước đã được gửi cho các bạn trong nhóm, mọi người xem giúp mình nhé."]
PERTURBATIONS = ["no_diacritics", "leetspeak", "spacing", "uppercase", "benign_padding"]
PERTURBATION_VI = {"no_diacritics": "Bỏ dấu tiếng Việt", "leetspeak": "Thay ký tự (o→0, i→1, a→@)",
                   "spacing": "Chèn khoảng trắng/ký tự vào từ", "uppercase": "Viết hoa toàn bộ",
                   "benign_padding": "Chèn câu vô hại vào cuối thư"}


def perturb(text: str, kind: str, seed: int = 0) -> str:
    rnd = _stable_rng(text, kind, seed)
    if kind == "benign_padding":
        return text + " " + " ".join(rnd.sample(PADDING, 3))
    parts, urls = URL_RE.split(text), URL_RE.findall(text)

    def leet(p):
        out = []
        for c in strip_diacritics(p):
            if c in "oO" and rnd.random() < .5: c = "0"
            elif c in "iI" and rnd.random() < .35: c = "1"
            elif c in "aA" and rnd.random() < .25: c = "@"
            out.append(c)
        return "".join(out)

    def spacing(p):
        ws = p.split(" ")
        for i, w in enumerate(ws):
            if len(w) >= 6 and rnd.random() < .3:
                k = rnd.randint(2, len(w) - 2); ws[i] = w[:k] + rnd.choice([" ", ".", "-"]) + w[k:]
        return " ".join(ws)

    fn = {"no_diacritics": strip_diacritics, "leetspeak": leet, "spacing": spacing, "uppercase": str.upper}[kind]
    parts = [fn(p) for p in parts]
    return "".join(p + (urls[i] if i < len(urls) else "") for i, p in enumerate(parts))


# ------------------------------------------------------------------ tách từ cho PhoBERT
_vi_tok = None


def segment_vi(text: str) -> str:
    """Tách từ tiếng Việt (PhoBERT cần văn bản đã tách từ). Dùng pyvi; nếu thiếu thì trả nguyên văn."""
    global _vi_tok
    if _vi_tok is None:
        try:
            from pyvi import ViTokenizer
            _vi_tok = ViTokenizer.tokenize
        except Exception:
            _vi_tok = lambda x: x
    return _vi_tok(text)


# ------------------------------------------------------------------ đọc email
class _HTMLText(HTMLParser):
    def __init__(self):
        super().__init__()
        self.out, self.links, self._href, self._txt, self._skip = [], [], None, [], 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"): self._skip += 1
        if tag == "a": self._href, self._txt = dict(attrs).get("href"), []
        if tag in ("br", "p", "div", "tr", "li"): self.out.append(" ")

    def handle_endtag(self, tag):
        if tag in ("script", "style"): self._skip = max(0, self._skip - 1)
        if tag == "a" and self._href:
            self.links.append(("".join(self._txt).strip(), self._href)); self._href = None

    def handle_data(self, d):
        if self._skip: return
        self.out.append(d)
        if self._href is not None: self._txt.append(d)


def html_to_text(h: str):
    p = _HTMLText()
    try: p.feed(h)
    except Exception: pass
    text = html.unescape(" ".join(p.out))
    # thêm địa chỉ thật của liên kết (kẻ lừa đảo hay ẩn URL sau chữ "Nhấn vào đây")
    hrefs = [href for _, href in p.links if href and href.lower().startswith(("http", "www"))]
    return re.sub(r"\s+", " ", text).strip() + ("  " + " ".join(hrefs) if hrefs else ""), p.links


def _domain_of_addr(addr: str) -> str:
    m = re.search(r"@([\w.-]+)", addr or "")
    return m.group(1).lower() if m else ""


def parse_email_bytes(name: str, data: bytes) -> dict:
    """Đọc .eml / .txt / .html -> {subject, body, sender, reply_to, header_flags, links}."""
    res = dict(subject="", body="", sender="", reply_to="", header_flags=[], links=[])
    msg = None
    head = data[:300].lstrip().lower()
    looks_like_eml = head.startswith((b"received:", b"return-path:", b"mime-version", b"delivered-to", b"x-")) or b"\nmime-version:" in data[:4000].lower()
    if name.lower().endswith(".eml") or looks_like_eml:
        try: msg = BytesParser(policy=policy.default).parsebytes(data)
        except Exception: msg = None
    if msg is not None and (msg["subject"] or msg["from"]):
        res["subject"] = str(msg["subject"] or "")
        res["sender"], res["reply_to"] = str(msg["from"] or ""), str(msg["reply-to"] or "")
        part = msg.get_body(preferencelist=("plain", "html"))
        content = ""
        if part is not None:
            try:
                raw = part.get_payload(decode=True) or b""
                content = raw.decode(part.get_content_charset() or "utf-8", errors="replace")
            except Exception:
                try: content = part.get_content()
                except Exception: content = ""
            if part.get_content_type() == "text/html":
                content, res["links"] = html_to_text(content)
        res["body"] = re.sub(r"[ \t]+", " ", content).strip()
        if part is not None and part.get_content_type() == "text/plain":      # thư có cả bản HTML: kiểm tra liên kết ẩn
            hp = msg.get_body(preferencelist=("html",))
            if hp is not None:
                try:
                    htxt = (hp.get_payload(decode=True) or b"").decode(hp.get_content_charset() or "utf-8", errors="replace")
                    _, res["links"] = html_to_text(htxt)
                    extra = [h for _, h in res["links"] if h and h.lower().startswith(("http", "www")) and h not in res["body"]]
                    if extra: res["body"] += "  " + " ".join(extra)
                except Exception: pass
        fd, rd = _domain_of_addr(res["sender"]), _domain_of_addr(res["reply_to"])
        if rd and fd and rd != fd:
            res["header_flags"].append(f"Reply-To ({rd}) khác miền người gửi ({fd})")
        auth = " ".join(str(msg.get(h, "")) for h in ("authentication-results", "received-spf")).lower()
        for k in ("spf", "dkim", "dmarc"):
            if re.search(rf"{k}\s*=\s*(fail|softfail|none|permerror)", auth):
                res["header_flags"].append(f"Xác thực {k.upper()} không đạt")
    else:
        text = ""
        for enc in ("utf-8-sig", "utf-16", "cp1258", "latin-1"):
            try: text = data.decode(enc); break
            except Exception: continue
        if "<html" in text.lower() or "<a href" in text.lower(): text, res["links"] = html_to_text(text)
        m = re.match(r"\s*(?:subject|tiêu đề|chủ đề)\s*:\s*(.+)\n", text, re.I)
        if m: res["subject"], text = m.group(1).strip(), text[m.end():]
        res["body"] = text.strip()
    # liên kết hiển thị khác liên kết thật
    for shown, href in res["links"]:
        mt = re.search(r"(?:https?://)?([\w-]+(?:\.[\w-]+)+)", shown or "")
        mh = re.search(r"https?://([^/\s:]+)", href or "")
        if mt and mh:
            shown_d = re.sub(r"^www\.", "", mt.group(1).lower())
            if shown_d not in mh.group(1).lower():
                res["header_flags"].append(f"Liên kết hiển thị '{mt.group(1)}' nhưng thực tế trỏ tới '{mh.group(1)}'")
    return res


# ------------------------------------------------------------------ dấu hiệu nghi ngờ (độc lập với mô hình)
CUES = [
    ("Thúc giục / đe dọa khóa tài khoản", "phishing", r"khan cap|ngay lap tuc|trong vong \d+ ?(gio|phut)|\b24 gio|het han|sap bi (khoa|xoa|dinh chi)|se bi (khoa|xoa|cat|dinh chi|phong toa)|hanh dong ngay|tam khoa|bi khoa"),
    ("Đòi thông tin nhạy cảm (OTP, mật khẩu, thẻ, CCCD)", "phishing", r"\botp\b|ma xac thuc|mat khau|\bcvv\b|so the\b|so tai khoan|\bcccd\b|can cuoc|so dinh danh|ma pin"),
    ("Kêu gọi bấm liên kết / đăng nhập", "phishing", r"nhan vao|bam vao|nhap vao|click|truy cap (tai|vao)|dang nhap (tai|vao)|xac thuc (tai|thong tin)|cap nhat (tai|thong tin)|xac minh"),
    ("Hứa thưởng / quà / hoàn tiền / thừa kế", "phishing", r"trung thuong|qua tang|nhan thuong|thua ke|hoan tien|phi nhan thuong|phi xac nhan|giai thuong"),
    ("Giả danh cơ quan nhà nước / ngân hàng", "phishing", r"cong an|vien kiem sat|toa an|trieu tap|phong toa|dieu tra|rua tien|xu phat|tong cuc thue|ngan hang nha nuoc|bao hiem xa hoi|vneid"),
    ("Yêu cầu chuyển khoản gấp / giữ bí mật", "phishing", r"chuyen khoan|chuyen giup|dung noi voi ai|the qua tang"),
    ("Quảng cáo / khuyến mãi", "spam", r"giam gia|khuyen mai|mua ngay|uu dai|\bsale\b|mien phi|so luong co han|flash sale|mua 1 tang 1|chiet khau"),
    ("Cho vay / đầu tư / cờ bạc / sản phẩm sức khỏe", "spam", r"vay (tien|nhanh|von)|lai suat|khong the chap|nha cai|ca cuoc|casino|lo de|dau tu sinh loi|tang cuong sinh ly|giam can|thao duoc"),
    ("Tuyển việc nhẹ lương cao / làm giàu", "spam", r"viec nhe|luong cao|tai nha|lam giau|hoa hong|cong tac vien"),
    ("Lời chào chung chung", "phishing", r"kinh gui quy khach|kinh gui khach hang|dear (khach|customer|friend|beloved)|thong bao quan trong"),
]
_CUE_RX = [(n, c, re.compile(p)) for n, c, p in CUES]


def find_cues(text: str):
    """Trả về [(tên dấu hiệu, nhãn gợi ý, [cụm từ khớp])]. So khớp trên bản không dấu, viết thường."""
    plain = strip_diacritics(text).lower()
    out = []
    for name, cat, rx in _CUE_RX:
        ms = sorted({m.group(0) for m in rx.finditer(plain)})
        if ms: out.append((name, cat, ms[:5]))
    return out
