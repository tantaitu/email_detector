"""Hàm dùng chung: tiền xử lý, biến đổi nhiễu, đọc email, dấu hiệu nghi ngờ."""
from __future__ import annotations
import hashlib, html, random, re, unicodedata
from email import policy
from email.parser import BytesParser
from email.utils import parseaddr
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


# ------------------------------------------------------------------ phòng thủ né tránh (Adversarial Defense)
ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\u2060\ufeff\u00ad]")
HOMOGLYPH_CHARS = {
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "х": "x", "і": "i", "у": "y", "к": "k", "м": "m", "т": "t",
    "А": "A", "Е": "E", "О": "O", "Р": "P", "С": "C", "Х": "X", "І": "I", "У": "Y", "К": "K", "М": "M", "Т": "T",
    "α": "a", "ε": "e", "ο": "o", "ρ": "p", "Α": "A", "Ε": "E", "Ο": "O", "Ρ": "P",
}
_HOMOGLYPH_TABLE = str.maketrans(HOMOGLYPH_CHARS)
_LEET_MAP = str.maketrans({"0": "o", "1": "i", "@": "a", "$": "s", "3": "e"})
_LEET_TOKEN_RE = re.compile(r"(?<!\S)(?=[A-Za-zÀ-ỹ01@$3]*[A-Za-zÀ-ỹ])(?=[A-Za-zÀ-ỹ01@$3]*[01@$3])[A-Za-zÀ-ỹ01@$3]{2,}(?!\S)")
_SPLIT_INWORD_RE = re.compile(r"(?<=[A-Za-zÀ-ỹ]{2})[.-](?=[A-Za-zÀ-ỹ]{2})")
_SPACED_LETTERS_RE = re.compile(r"\b(?:[A-Za-zÀ-ỹ][\s.\-]){2,}[A-Za-zÀ-ỹ]\b")


def detect_obfuscation(text: str) -> list[dict]:
    """Phát hiện kỹ thuật che giấu/né bộ lọc NLP (zero-width, homoglyph, leetspeak, tách từ, viết hoa toàn bộ)."""
    t = text or ""
    flags = []
    zw = ZERO_WIDTH_RE.findall(t)
    if zw:
        flags.append({
            "code": "zero_width",
            "label": f"Ký tự ẩn Zero-Width ({len(zw)} ký tự)",
            "detail": "Kẻ tấn công chèn ký tự vô hình để phá tách từ (tokenizer) của bộ lọc NLP.",
        })
    hg = [c for c in t if c in HOMOGLYPH_CHARS]
    if hg:
        flags.append({
            "code": "homoglyph",
            "label": f"Ký tự giả dạng Homoglyph ({len(hg)} ký tự Cyrillic/Greek)",
            "detail": "Dùng ký tự bảng chữ cái khác có hình dạng giống chữ Latin để né bộ lọc từ khóa/tên miền.",
        })
    non_url = URL_RE.sub(" ", t)
    leets = _LEET_TOKEN_RE.findall(non_url)
    if leets:
        flags.append({
            "code": "leetspeak",
            "label": f"Thay ký tự Leetspeak ({', '.join(leets[:4])})",
            "detail": "Thay chữ cái bằng số/ký hiệu (0→o, 1→i, @→a) nhằm vượt qua mô hình NLP.",
        })
    splits = _SPLIT_INWORD_RE.findall(non_url)
    spaced = _SPACED_LETTERS_RE.findall(non_url)
    if splits or spaced:
        flags.append({
            "code": "split_word",
            "label": "Chèn dấu/khoảng trắng phá cấu trúc từ",
            "detail": "Tách rời ký tự trong từ khóa nhạy cảm (ví dụ O.T.P, xac.thuc) để né phát hiện.",
        })
    letters = [c for c in non_url if c.isalpha()]
    if len(letters) >= 24 and sum(c.isupper() for c in letters) / len(letters) >= 0.78:
        flags.append({
            "code": "all_caps",
            "label": "Viết hoa bất thường toàn bộ văn bản",
            "detail": "Dùng chữ in hoa toàn bộ để gây áp lực tâm lý hoặc làm nhiễu đặc trưng phân biệt hoa/thường.",
        })
    return flags


def normalize_adversarial(text: str) -> tuple[str, list[str]]:
    """Lá chắn chuẩn hóa văn bản chống tấn công né tránh NLP (giữ nguyên URL và số tiền/SĐT)."""
    t = text or ""
    applied = []
    parts, urls = URL_RE.split(t), URL_RE.findall(t)

    def clean_part(p: str) -> str:
        s = p
        if ZERO_WIDTH_RE.search(s):
            s = ZERO_WIDTH_RE.sub("", s)
            if "Gỡ ký tự ẩn Zero-Width" not in applied:
                applied.append("Gỡ ký tự ẩn Zero-Width")
        if any(c in HOMOGLYPH_CHARS for c in s):
            s = s.translate(_HOMOGLYPH_TABLE)
            if "Chuẩn hóa ký tự Homoglyph (Cyrillic/Greek → Latin)" not in applied:
                applied.append("Chuẩn hóa ký tự Homoglyph (Cyrillic/Greek → Latin)")
        if _SPACED_LETTERS_RE.search(s):
            s = _SPACED_LETTERS_RE.sub(lambda m: re.sub(r"[\s.\-]+", "", m.group(0)), s)
            if "Ghép ký tự bị tách rời (O.T.P → OTP)" not in applied:
                applied.append("Ghép ký tự bị tách rời (O.T.P → OTP)")
        if _SPLIT_INWORD_RE.search(s):
            s = _SPLIT_INWORD_RE.sub("", s)
            if "Khôi phục từ bị chèn dấu chấm/gạch ngang" not in applied:
                applied.append("Khôi phục từ bị chèn dấu chấm/gạch ngang")
        if _LEET_TOKEN_RE.search(s):
            s = _LEET_TOKEN_RE.sub(lambda m: m.group(0).translate(_LEET_MAP), s)
            if "Khôi phục Leetspeak (0→o, 1→i, @→a, 3→e)" not in applied:
                applied.append("Khôi phục Leetspeak (0→o, 1→i, @→a, 3→e)")
        return s

    cleaned_parts = [clean_part(p) for p in parts]
    # Chuẩn hóa viết hoa toàn bộ nếu toàn bộ phần văn bản bị viết hoa >= 78%
    all_letters = [c for p in cleaned_parts for c in p if c.isalpha()]
    if len(all_letters) >= 24 and sum(c.isupper() for c in all_letters) / len(all_letters) >= 0.78:
        cleaned_parts = [p.lower() for p in cleaned_parts]
        applied.append("Chuẩn hóa chữ viết hoa toàn bộ")

    # Làm sạch zero-width/homoglyph trong URL nếu có nhưng giữ nguyên cấu trúc URL
    clean_urls = []
    for u in urls:
        u2 = ZERO_WIDTH_RE.sub("", u)
        if u2 != u and "Gỡ ký tự ẩn Zero-Width" not in applied:
            applied.append("Gỡ ký tự ẩn Zero-Width")
        clean_urls.append(u2)

    rebuilt = "".join(p + (clean_urls[i] if i < len(clean_urls) else "") for i, p in enumerate(cleaned_parts))
    rebuilt = re.sub(r"[ \t]+", " ", rebuilt).strip()
    return rebuilt, applied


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
    """Đọc .eml / .txt / .html -> {subject, body, sender, reply_to, header_flags, links, auth_status, alignment}."""
    from .urls import BRAND_DOMAINS, registered_domain

    res = dict(
        subject="", body="", sender="", reply_to="", return_path="",
        header_flags=[], links=[],
        auth_status={"spf": "not_found", "dkim": "not_found", "dmarc": "not_found"},
        alignment={
            "from_domain": "", "return_path_domain": "", "dkim_domain": "", "dkim_selector": "",
            "dkim_present": False, "spf_aligned": None, "dkim_aligned": None, "display_name_spoof": None,
        },
    )
    msg = None
    head = data[:300].lstrip().lower()
    looks_like_eml = head.startswith((b"received:", b"return-path:", b"mime-version", b"delivered-to", b"x-")) or b"\nmime-version:" in data[:4000].lower()
    if name.lower().endswith(".eml") or looks_like_eml:
        try: msg = BytesParser(policy=policy.default).parsebytes(data)
        except Exception: msg = None
    if msg is not None and (msg["subject"] or msg["from"]):
        res["subject"] = str(msg["subject"] or "")
        res["sender"], res["reply_to"] = str(msg["from"] or ""), str(msg["reply-to"] or "")
        res["return_path"] = str(msg["return-path"] or "")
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
        rpd = _domain_of_addr(res["return_path"])
        from_reg = registered_domain(fd) if fd else ""
        rp_reg = registered_domain(rpd) if rpd else ""
        res["alignment"]["from_domain"] = from_reg
        res["alignment"]["return_path_domain"] = rp_reg

        if rd and fd and rd != fd:
            res["header_flags"].append(f"Reply-To ({rd}) khác miền người gửi ({fd})")

        # DMARC / SPF Alignment: so khớp miền gốc From vs Return-Path
        if from_reg and rp_reg:
            aligned = from_reg == rp_reg
            res["alignment"]["spf_aligned"] = aligned
            if not aligned:
                res["header_flags"].append(f"Lệch DMARC/SPF Alignment: Return-Path ({rp_reg}) khác miền From ({from_reg})")

        # DKIM-Signature header parsing & DKIM Alignment (d= vs From)
        dkim_sig = str(msg.get("dkim-signature", "") or "")
        if dkim_sig:
            res["alignment"]["dkim_present"] = True
            md = re.search(r"\bd\s*=\s*([A-Za-z0-9.-]+)", dkim_sig)
            ms = re.search(r"\bs\s*=\s*([A-Za-z0-9._-]+)", dkim_sig)
            if md:
                dkim_reg = registered_domain(md.group(1).lower())
                res["alignment"]["dkim_domain"] = dkim_reg
                if from_reg:
                    d_aligned = dkim_reg == from_reg
                    res["alignment"]["dkim_aligned"] = d_aligned
                    if not d_aligned:
                        res["header_flags"].append(f"Lệch DMARC/DKIM Alignment: chữ ký DKIM d={dkim_reg} khác miền From ({from_reg})")
            if ms:
                res["alignment"]["dkim_selector"] = ms.group(1)

        # Display-Name Spoofing: tên hiển thị mạo danh thương hiệu/ngân hàng nhưng gửi từ miền lạ
        disp_name, _ = parseaddr(res["sender"])
        if disp_name and from_reg:
            norm_disp = re.sub(r"[^a-z0-9]", "", strip_diacritics(disp_name).lower())
            for brand, official_domains in BRAND_DOMAINS.items():
                if len(brand) >= 4 and brand in norm_disp and from_reg not in official_domains:
                    res["alignment"]["display_name_spoof"] = {
                        "display_name": disp_name, "brand": brand, "sender_domain": from_reg,
                    }
                    res["header_flags"].append(
                        f"Giả mạo tên hiển thị (Display-Name Spoofing): tên '{disp_name}' nhắc tới '{brand}' nhưng gửi từ miền '{from_reg}'"
                    )
                    break

        auth = " ".join(str(msg.get(h, "")) for h in ("authentication-results", "received-spf")).lower()
        for k in ("spf", "dkim", "dmarc"):
            m_auth = re.search(rf"\b{k}\s*=\s*([a-z0-9_-]+)", auth)
            if m_auth:
                res["auth_status"][k] = m_auth.group(1)
            if re.search(rf"{k}\s*=\s*(fail|softfail|none|permerror)", auth):
                res["header_flags"].append(f"Xác thực {k.upper()} không đạt ({res['auth_status'][k]})")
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


# ------------------------------------------------------------------ hỗ trợ an ninh mạng (IOC & mức độ đe dọa SOC)
EMAIL_ADDR_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
IPV4_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")


def extract_iocs(text: str, urls: list | None = None, sender: str = "", reply_to: str = "") -> dict:
    """Trích xuất các chỉ báo xâm nhập (IOC) để phục vụ phân tích SOC."""
    from .urls import defang_url, extract_urls, parse_url, registered_domain
    raw_urls = list(urls) if urls is not None else extract_urls(text or "")
    domains, reg_domains = [], []
    for u in raw_urls:
        _, _, host = parse_url(u)
        if host:
            if host not in domains: domains.append(host)
            rd = registered_domain(host)
            if rd and rd not in reg_domains: reg_domains.append(rd)
    emails = sorted({e.lower() for e in EMAIL_ADDR_RE.findall(" ".join([text or "", sender or "", reply_to or ""]))})
    ips = sorted({ip for ip in IPV4_RE.findall(text or "") if all(0 <= int(o) <= 255 for o in ip.split("."))})
    phones = sorted({m.group(0).strip() for m in PHONE_RE.finditer(text or "")})
    return {
        "urls_defanged": [defang_url(u) for u in raw_urls],
        "domains": domains,
        "registered_domains": reg_domains,
        "ips": ips,
        "emails": emails,
        "phones": phones,
    }


def assess_threat(pred: str, phishing_prob: float, max_url_score: float = 0.0, header_flags: list | None = None) -> dict:
    """Đánh giá mức độ nghiêm trọng theo quy trình SOC và đưa ra khuyến nghị hành động."""
    n_flags = len(header_flags or [])
    if pred == "phishing":
        if phishing_prob >= 0.80 or max_url_score >= 0.60 or n_flags >= 2:
            return {
                "level": "CRITICAL",
                "label": "NGUY HIỂM CAO (PHISHING)",
                "color": "#ef4444",
                "actions": [
                    "Tuyệt đối KHÔNG nhấp liên kết, KHÔNG tải tệp đính kèm, KHÔNG nhập OTP/mật khẩu/CCCD.",
                    "Cô lập email và chặn tên miền/URL (đã defang) tại cổng bảo mật (SEG / Firewall / DNS).",
                    "Nếu người dùng đã tương tác: đổi mật khẩu ngay, thu hồi phiên đăng nhập và báo bộ phận SOC/CSIRT.",
                ],
            }
        return {
            "level": "HIGH",
            "label": "NGHI VẤN LỪA ĐẢO (PHISHING)",
            "color": "#f97316",
            "actions": [
                "Tạm dừng mọi thao tác thanh toán hoặc đăng nhập theo yêu cầu trong thư.",
                "Xác minh độc lập với người gửi/tổ chức qua kênh chính thức đã biết trước (không dùng số/link trong thư).",
                "Chuyển mẫu cho chuyên viên SOC kiểm tra thêm header gốc và hành vi trang đích trong sandbox.",
            ],
        }
    if pred == "spam":
        return {
            "level": "MEDIUM",
            "label": "THƯ RÁC / QUẢNG CÁO (SPAM)",
            "color": "#f59e0b",
            "actions": [
                "Chuyển vào thư mục Spam / Junk, tránh nhấn liên kết rút gọn hoặc ưu đãi bất thường.",
                "Nếu thư kèm yêu cầu cung cấp thông tin cá nhân hoặc chuyển tiền, nâng mức kiểm tra như nghi vấn phishing.",
            ],
        }
    if max_url_score >= 0.50 or n_flags >= 1 or phishing_prob >= 0.25:
        return {
            "level": "LOW",
            "label": "HỢP LỆ NHƯNG CẦN LƯU Ý",
            "color": "#38bdf8",
            "actions": [
                "Nội dung được dự đoán hợp lệ nhưng có tín hiệu kỹ thuật hoặc URL đáng lưu tâm.",
                "Kiểm tra lại miền người gửi và đích liên kết trước khi thực hiện yêu cầu quan trọng.",
            ],
        }
    return {
        "level": "SAFE",
        "label": "AN TOÀN (HỢP LỆ)",
        "color": "#10b981",
        "actions": [
            "Không phát hiện dấu hiệu lừa đảo hay thư rác đáng kể.",
            "Vẫn giữ nguyên tắc xác minh qua kênh độc lập với các yêu cầu tài chính hoặc mật khẩu bất thường.",
        ],
    }


def map_mitre_attack(
    pred: str,
    cues: list | None = None,
    urls: list | None = None,
    header_flags: list | None = None,
    obfuscation: list | None = None,
) -> list[dict]:
    """Ánh xạ tự động tín hiệu NLP/URL/Header sang khung kỹ thuật MITRE ATT&CK phục vụ báo cáo SOC."""
    techs: list[dict] = []
    seen: set[str] = set()

    def add(tid: str, name: str, tactic: str, reason: str):
        if tid not in seen:
            seen.add(tid)
            techs.append({"id": tid, "name": name, "tactic": tactic, "reason": reason})

    cue_names = [c["name"] if isinstance(c, dict) else c[0] for c in (cues or [])]
    hflags = [str(f) for f in (header_flags or [])]
    obf = list(obfuscation or [])
    url_list = list(urls or [])
    bad_urls = [u for u in url_list if float(u.get("score", 0.0)) >= 0.30]

    # T1566.002 — Spearphishing Link
    if bad_urls or any("Liên kết hiển thị" in f for f in hflags) or (pred == "phishing" and url_list):
        add(
            "T1566.002",
            "Spearphishing Link",
            "Initial Access",
            "Email chứa liên kết nghi vấn hoặc đường dẫn mạo danh nhằm dụ người dùng truy cập.",
        )

    # T1598 — Phishing for Information (OTP, mật khẩu, CCCD, hoặc BEC chuyển khoản)
    if pred == "phishing" and (
        any("OTP" in n or "chuyển khoản" in n.lower() or "thông tin nhạy cảm" in n.lower() for n in cue_names)
        or not url_list
    ):
        add(
            "T1598",
            "Phishing for Information",
            "Reconnaissance",
            "Khai thác kỹ nghệ xã hội để chiếm đoạt OTP, mật khẩu, thông tin cá nhân hoặc lừa chuyển khoản (BEC).",
        )

    # T1656 — Impersonation (mạo danh ngân hàng/cơ quan, Display-Name Spoofing, DMARC alignment mismatch, brand URL)
    has_brand_url = any(any("mạo danh" in fl.lower() or "thương hiệu" in fl.lower() or "gõ sai" in fl.lower() for fl in (u.get("flags") or [])) for u in url_list)
    if (
        any("Giả danh" in n for n in cue_names)
        or any("Display-Name Spoofing" in f or "Alignment" in f or "Reply-To" in f for f in hflags)
        or has_brand_url
    ):
        add(
            "T1656",
            "Impersonation",
            "Defense Evasion",
            "Mạo danh thương hiệu, ngân hàng, cơ quan nhà nước hoặc giả tên/miền người gửi để tạo lòng tin.",
        )

    # T1027 — Obfuscated Files or Information (né bộ lọc NLP bằng zero-width, homoglyph, leetspeak, tách từ)
    if obf:
        codes = ", ".join(x["code"] for x in obf[:3])
        add(
            "T1027",
            "Obfuscated Files or Information",
            "Defense Evasion",
            f"Phát hiện kỹ thuật làm nhiễu văn bản nhằm né bộ lọc NLP ({codes}).",
        )

    # Fallback T1566 cho phishing tổng quát
    if pred == "phishing" and not any(t["id"].startswith("T1566") or t["id"] == "T1598" for t in techs):
        add(
            "T1566",
            "Phishing",
            "Initial Access",
            "Nội dung email mang đặc trưng tấn công lừa đảo theo đánh giá của mô hình NLP.",
        )

    return techs
