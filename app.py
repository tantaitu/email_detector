"""Ứng dụng phát hiện email/URL lừa đảo tiếng Việt (giao diện mới).   Chạy:  python -m streamlit run app.py"""
from __future__ import annotations
import html as htmllib
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from core.common import (LABEL_COLOR, LABEL_VI, LABELS, PERTURBATION_VI, URL_RE, build_text, find_cues, mask_text,
                         parse_email_bytes)
from core.models import MODEL_DISPLAY, available_models, load_model, load_url_model
from core.urls import analyze_urls, extract_urls, fuse_url

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"

st.set_page_config(page_title="Phát hiện email lừa đảo tiếng Việt", page_icon="🛡️", layout="wide")

SAMPLES = {
    "Phishing (giả ngân hàng)": ("[Vietcombank] Tài khoản của bạn bị tạm khóa",
        "Kính gửi Quý khách, hệ thống phát hiện đăng nhập bất thường vào tài khoản của bạn. Để tránh bị khóa vĩnh viễn trong 24 giờ, "
        "vui lòng xác thực thông tin và nhập mã OTP tại https://vietcombank-xacthuc.top/login ngay lập tức."),
    "Spam (quảng cáo)": ("SALE SỐC 70% toàn bộ sản phẩm",
        "Chương trình khuyến mãi lớn nhất năm! Giảm đến 70% toàn bộ sản phẩm, số lượng có hạn. Mua ngay tại https://sieusale-giamgia24.shop/mua-ngay "
        "hoặc gọi 0912 345 678 để nhận ưu đãi."),
    "Ham (thư công việc)": ("Lịch họp dự án Alpha ngày 12/12/2026",
        "Chào anh chị, em gửi lịch họp dự án Alpha vào lúc 9h30 ngày 12/12/2026 tại phòng họp tầng 3. Tài liệu em đính kèm, anh chị xem trước giúp em. "
        "Nếu cần đổi lịch xin báo lại trước một ngày. Trân trọng."),
    "Ham khó (thông báo ngân hàng thật)": ("Thông báo biến động số dư",
        "Tài khoản của bạn vừa có giao dịch ghi có 2.000.000 VNĐ vào lúc 14h20 ngày 08/12/2026. Nếu bạn không thực hiện giao dịch này "
        "hoặc cần hỗ trợ, hãy gọi tổng đài ghi ở mặt sau thẻ."),
}
VERDICT_DESC = {
    "ham": "Không thấy dấu hiệu lừa đảo hay quảng cáo đáng kể.",
    "spam": "Thư quảng cáo / thư rác. Có thể bỏ qua hoặc chuyển vào mục thư rác.",
    "phishing": "Nguy cơ lừa đảo cao. Không bấm liên kết, không cung cấp OTP, mật khẩu hay thông tin thẻ.",
}
VERDICT_ICON = {"ham": "✔", "spam": "✉", "phishing": "⚠"}

# ------------------------------------------------------------------ giao diện (CSS)
CSS = """
<style>
.block-container{padding-top:1.2rem;padding-bottom:3rem;max-width:1240px}
footer{visibility:hidden}
[data-testid="stToolbar"]{visibility:hidden}
header[data-testid="stHeader"]{background:transparent}
[data-testid="stSidebar"]{background:linear-gradient(180deg,rgba(37,99,235,.10),rgba(14,165,233,.03));border-right:1px solid rgba(128,128,128,.18)}
[data-testid="stSidebar"] h5{margin:.9rem 0 .2rem 0;font-size:.78rem;letter-spacing:.08em;text-transform:uppercase;opacity:.65}

.hero{position:relative;overflow:hidden;color:#fff;border-radius:22px;padding:28px 32px 24px 32px;margin-bottom:20px;
  background:linear-gradient(120deg,#1e3a8a 0%,#2563eb 55%,#0ea5e9 100%);box-shadow:0 14px 34px rgba(37,99,235,.28)}
.hero:after{content:"";position:absolute;right:-60px;top:-70px;width:260px;height:260px;border-radius:50%;background:rgba(255,255,255,.10)}
.hero:before{content:"";position:absolute;right:90px;bottom:-110px;width:200px;height:200px;border-radius:50%;background:rgba(255,255,255,.07)}
.hero h1{color:#fff;font-size:1.95rem;line-height:1.2;margin:0 0 6px 0;padding:0}
.hero p{margin:0;opacity:.92;font-size:1rem;max-width:760px}
.hero .chips{margin-top:16px;display:flex;gap:8px;flex-wrap:wrap;position:relative;z-index:1}
.chip{display:inline-flex;align-items:center;gap:7px;padding:4px 13px;border-radius:999px;font-size:.8rem;background:rgba(255,255,255,.16);border:1px solid rgba(255,255,255,.30)}
.chip .dot{width:8px;height:8px;border-radius:50%;background:#4ade80}
.chip.off{opacity:.72}.chip.off .dot{background:#fbbf24}

.stTabs [data-baseweb="tab-list"]{gap:4px;border-bottom:1px solid rgba(128,128,128,.22)}
.stTabs [data-baseweb="tab"]{padding:9px 16px;border-radius:10px 10px 0 0;font-weight:600}
.stTabs [data-baseweb="tab"][aria-selected="true"]{color:#2563eb}
.stTabs [data-baseweb="tab-highlight"]{background-color:#2563eb;height:3px}

div[data-testid="stBaseButton-secondary"],.stButton>button{border-radius:12px;font-weight:600}
button[kind="primary"],div[data-testid="stBaseButton-primary"],.stButton>button[kind="primary"]{
  background:linear-gradient(120deg,#2563eb,#0ea5e9)!important;border:none!important;color:#fff!important;
  padding:.55rem 1.6rem;box-shadow:0 6px 16px rgba(37,99,235,.30)}
button[kind="primary"]:hover,div[data-testid="stBaseButton-primary"]:hover{filter:brightness(1.08)}
[data-testid="stVerticalBlockBorderWrapper"]{border-radius:16px}
textarea,input[type="text"]{border-radius:12px!important}

.sec{display:flex;align-items:center;gap:10px;margin:26px 0 10px 0;font-size:1.12rem;font-weight:700}
.sec:before{content:"";width:5px;height:20px;border-radius:3px;background:linear-gradient(180deg,#2563eb,#0ea5e9)}
.card{border:1px solid rgba(128,128,128,.24);border-radius:16px;padding:16px 20px;background:rgba(128,128,128,.055)}
.cardtitle{font-size:.78rem;font-weight:700;letter-spacing:.07em;text-transform:uppercase;opacity:.65;margin-bottom:8px}

.verdict{display:flex;align-items:center;gap:26px;border-radius:20px;padding:22px 28px;border:2px solid;margin:6px 0 14px 0}
.ringwrap{position:relative;width:116px;height:116px;flex:0 0 116px}
.ring{position:absolute;inset:0;border-radius:50%;-webkit-mask:radial-gradient(farthest-side,transparent calc(100% - 13px),#000 calc(100% - 12px));
  mask:radial-gradient(farthest-side,transparent calc(100% - 13px),#000 calc(100% - 12px))}
.ringtxt{position:absolute;inset:0;display:flex;flex-direction:column;align-items:center;justify-content:center;font-weight:800;font-size:1.45rem;line-height:1.05}
.ringtxt small{font-size:.62rem;font-weight:600;opacity:.65;letter-spacing:.06em;text-transform:uppercase;margin-top:2px}
.vlabel{font-size:1.75rem;font-weight:800;line-height:1.15}
.vdesc{margin-top:4px;font-size:1rem;opacity:.9}
.vmeta{margin-top:8px;font-size:.8rem;opacity:.6}

.pbar{margin:9px 0}.pbar .row{display:flex;justify-content:space-between;font-size:.9rem;margin-bottom:3px}
.pbar .track{background:rgba(128,128,128,.22);border-radius:8px;height:11px;overflow:hidden}
.pbar .fill{height:11px;border-radius:8px}

.hl{line-height:2;font-size:.98rem;white-space:pre-wrap}
.legend{display:flex;gap:14px;flex-wrap:wrap;font-size:.78rem;opacity:.75;margin-top:10px}
.legend i{display:inline-block;width:12px;height:12px;border-radius:3px;margin-right:5px;vertical-align:-1px}
.wchip{display:inline-flex;align-items:center;gap:6px;margin:3px 4px 3px 0;padding:3px 11px;border-radius:999px;font-size:.86rem}
.wchip b{font-weight:700;font-size:.74rem;opacity:.7}

.pill{display:inline-block;padding:2px 11px;border-radius:999px;font-size:.78rem;font-weight:700;color:#fff}
.urlcard{border:1px solid rgba(128,128,128,.24);border-left:5px solid;border-radius:12px;padding:12px 16px;margin:9px 0;background:rgba(128,128,128,.045)}
.urlcard code{font-size:.88rem;word-break:break-all;margin-left:8px}
.urlcard ul{margin:8px 0 0 0;padding-left:1.1rem;font-size:.9rem}
.cuerow{display:flex;gap:10px;align-items:flex-start;margin:8px 0}
.cuerow .tag{flex:0 0 auto;font-size:.72rem;font-weight:700;padding:2px 9px;border-radius:999px;color:#fff;margin-top:2px}

.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin:8px 0 6px 0}
.kpi{border:1px solid rgba(128,128,128,.24);border-radius:14px;padding:13px 16px;background:rgba(128,128,128,.055)}
.kpi .l{font-size:.72rem;letter-spacing:.07em;text-transform:uppercase;opacity:.65;font-weight:600}
.kpi .v{font-size:1.65rem;font-weight:800;line-height:1.25}
.kpi .s{font-size:.78rem;opacity:.6}
.modelcard{border:1px solid rgba(128,128,128,.24);border-radius:14px;padding:14px 16px;background:rgba(128,128,128,.055)}
.modelcard h4{margin:0 0 8px 0;font-size:1rem}
.empty{text-align:center;padding:30px 10px;opacity:.6}
.footer{margin-top:34px;text-align:center;font-size:.78rem;opacity:.5}
</style>
"""


def rgba(hex_color: str, a: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{a:.2f})"


def show_df(df, **kw):
    """st.dataframe giãn hết chiều rộng, tương thích cả Streamlit cũ (use_container_width) lẫn mới (width='stretch')."""
    try: return st.dataframe(df, width="stretch", **kw)
    except Exception: return st.dataframe(df, use_container_width=True, **kw)


def stretch_button(container, label, **kw):
    try: return container.button(label, width="stretch", **kw)
    except Exception: return container.button(label, use_container_width=True, **kw)


def section(title: str):
    st.markdown(f'<div class="sec">{htmllib.escape(title)}</div>', unsafe_allow_html=True)


def kpis(items):
    """items: [(nhãn, giá trị, ghi chú, màu hoặc None)]"""
    cells = "".join(f'<div class="kpi"><div class="l">{htmllib.escape(l)}</div>'
                    f'<div class="v" style="{"color:" + c if c else ""}">{htmllib.escape(str(v))}</div>'
                    f'<div class="s">{htmllib.escape(s)}</div></div>' for l, v, s, c in items)
    st.markdown(f'<div class="kpis">{cells}</div>', unsafe_allow_html=True)


# ------------------------------------------------------------------ tài nguyên
@st.cache_resource(show_spinner="Đang nạp mô hình...")
def get_model(key: str):
    return load_model(key, MODELS_DIR)


@st.cache_resource
def get_url_model():
    return load_url_model(MODELS_DIR)


def read_metrics():
    out = {}
    for k in ("lr", "nb", "phobert"):
        p = MODELS_DIR / f"metrics_{k}.json"
        if p.exists(): out[k] = json.loads(p.read_text(encoding="utf-8"))
    return out


# ------------------------------------------------------------------ phân tích một email (logic giữ nguyên)
def risk_level(s):
    return "Cao" if s >= 0.6 else "Trung bình" if s >= 0.3 else "Thấp"


def risk_color(s):
    return "#c62828" if s >= 0.6 else "#ef6c00" if s >= 0.3 else "#2e7d32"


def analyze(model, subject, body, cfg, explain=True, extra_flags=None):
    text = build_text(subject, body)
    labels = list(model.labels)
    probs = model.predict_proba([mask_text(text)])[0]
    urls = extract_urls(text)
    url_res = analyze_urls(urls, cfg["url_method"], get_url_model() if cfg["url_method"] != "rules" else None)
    url_score = max([u["score"] for u in url_res], default=0.0)
    final = fuse_url(probs, url_score, cfg["url_weight"], labels) if (cfg["use_url"] and urls) else probs
    pred_idx = int(np.argmax(final))
    pi = labels.index("phishing")
    if final[pi] >= cfg["threshold"]: pred_idx = pi
    pred = labels[pred_idx]
    res = dict(text=text, labels=labels, text_probs=probs, final_probs=final, pred=pred, urls=url_res, model_name=model.name,
               cues=find_cues(text), header_flags=list(extra_flags or []), words=None, top=None,
               fused=bool(cfg["use_url"] and urls), threshold_hit=bool(final[pi] >= cfg["threshold"] and int(np.argmax(final)) != pi))
    if explain:
        res["words"], res["top"] = model.explain(mask_text(text), pred_idx, top_k=cfg["top_k"])
    return res


def build_summary(r):
    p = r["final_probs"][r["labels"].index(r["pred"])]
    lines = [f"**Kết luận:** thư được xếp vào nhóm **{LABEL_VI[r['pred']]}** với xác suất {p:.0%} (mô hình {r['model_name']})."]
    if r["threshold_hit"]:
        lines.append("Xác suất phishing vượt ngưỡng cảnh báo bạn đặt nên thư bị nâng thành phishing.")
    if r["top"]:
        pos = [w for w, s in r["top"] if s > 0][:6]
        neg = [w for w, s in r["top"] if s < 0][:4]
        if pos: lines.append("Các từ/cụm từ đẩy kết quả về nhãn này: " + ", ".join(f"“{w}”" for w in pos) + ".")
        if neg: lines.append("Các từ kéo ngược về nhãn khác: " + ", ".join(f"“{w}”" for w in neg) + ".")
    rel = [c for c in r["cues"] if c[1] == r["pred"]] or r["cues"]
    if rel:
        lines.append("Dấu hiệu nội dung phát hiện được: " + "; ".join(f"{n} ({', '.join(ms[:3])})" for n, _, ms in rel[:4]) + ".")
    bad = [u for u in r["urls"] if u["score"] >= 0.3]
    if r["urls"]:
        if bad:
            lines.append(f"Có {len(bad)}/{len(r['urls'])} liên kết đáng ngờ, ví dụ: {bad[0]['url']} — {bad[0]['flags'][0] if bad[0]['flags'] else ''}.")
        else:
            lines.append(f"{len(r['urls'])} liên kết trong thư không có dấu hiệu bất thường theo các luật kiểm tra.")
    if r["header_flags"]:
        lines.append("Dấu hiệu kỹ thuật: " + "; ".join(r["header_flags"]) + ".")
    if r["pred"] == "ham" and not r["cues"] and not bad:
        lines.append("Không thấy dấu hiệu lừa đảo hay quảng cáo đáng chú ý trong nội dung.")
    if r["pred"] != "ham" and not r["top"] and not r["cues"]:
        lines.append("Bật “Giải thích chi tiết” ở thanh bên để xem từ khóa đóng góp.")
    return lines


def highlight_html(text, words, url_scores, pred):
    """Tô màu từ theo đóng góp và gạch chân URL."""
    sc = {}
    for k, v in (words or {}).items():
        parts = k.split()
        for p in parts: sc[p] = sc.get(p, 0.0) + v / len(parts)
    mx = max([abs(v) for v in sc.values()], default=0.0) or 1.0
    col = LABEL_COLOR[pred]
    segs, pos = [], 0
    for m in URL_RE.finditer(text):
        u = m.group(0).rstrip(".,;:!?")
        segs.append(("t", text[pos:m.start()])); segs.append(("u", u)); pos = m.start() + len(u)
    segs.append(("t", text[pos:]))
    parts = []
    for kind, seg in segs:
        if kind == "u":
            s = url_scores.get(seg, 0.0)
            parts.append(f'<span style="background:{rgba(risk_color(s), .28 if s >= .3 else .14)};text-decoration:underline;border-radius:4px;padding:1px 3px">{htmllib.escape(seg)}</span>')
            continue
        for tok in re.findall(r"\w+|\W+", seg):
            esc = htmllib.escape(tok)
            v = sc.get(tok.lower()) if re.match(r"\w", tok) else None
            if v is not None and abs(v) >= 0.08 * mx:
                a = min(0.15 + 0.6 * abs(v) / mx, 0.75)
                bg = rgba(col, a) if v > 0 else rgba("#5a6e8c", a * .6)
                parts.append(f'<span style="background:{bg};border-radius:4px;padding:1px 2px" title="{v:+.3f}">{esc}</span>')
            else:
                parts.append(esc)
    return '<div class="hl">' + "".join(parts) + "</div>"


def prob_bars(labels, probs):
    rows = []
    for l, p in zip(labels, probs):
        rows.append(f'<div class="pbar"><div class="row"><span>{LABEL_VI[l]}</span><b>{p:.1%}</b></div>'
                    f'<div class="track"><div class="fill" style="width:{max(p * 100, 0.6):.1f}%;background:{LABEL_COLOR[l]}"></div></div></div>')
    return "".join(rows)


def verdict_html(r):
    col, lab = LABEL_COLOR[r["pred"]], r["pred"]
    p = float(r["final_probs"][r["labels"].index(lab)])
    meta = f"Mô hình: {htmllib.escape(r['model_name'])}"
    if r.get("elapsed") is not None: meta += f" · xử lý {r['elapsed']:.2f}s"
    if r["fused"]: meta += " · đã trộn điểm URL"
    return (f'<div class="verdict" style="border-color:{col};background:{rgba(col, .09)}">'
            f'<div class="ringwrap"><div class="ring" style="background:conic-gradient({col} {p * 100:.1f}%,rgba(128,128,128,.25) 0)"></div>'
            f'<div class="ringtxt" style="color:{col}">{p:.0%}<small>chắc chắn</small></div></div>'
            f'<div><div class="vlabel" style="color:{col}">{VERDICT_ICON[lab]} {LABEL_VI[lab]}</div>'
            f'<div class="vdesc">{VERDICT_DESC[lab]}</div><div class="vmeta">{meta}</div></div></div>')


def chips_html(top, pred):
    if not top: return ""
    col = LABEL_COLOR[pred]
    mx = max(abs(s) for _, s in top) or 1.0

    def chip(w, s):
        a = 0.14 + 0.42 * abs(s) / mx
        bg = rgba(col, a) if s > 0 else rgba("#5a6e8c", a * .7)
        return f'<span class="wchip" style="background:{bg}">{htmllib.escape(w)} <b>{s:+.2f}</b></span>'
    pos = "".join(chip(w, s) for w, s in top if s > 0)
    neg = "".join(chip(w, s) for w, s in top if s < 0)
    out = f'<div class="cardtitle">Ủng hộ nhãn “{LABEL_VI[pred]}”</div>{pos or "<i>—</i>"}'
    if neg: out += f'<div class="cardtitle" style="margin-top:12px">Kéo về nhãn khác</div>{neg}'
    return out


def render_url_cards(res):
    for u in res:
        c = risk_color(u["score"])
        flags = "".join(f"<li>{htmllib.escape(f)}</li>" for f in u["flags"]) or "<li>Không thấy dấu hiệu bất thường</li>"
        extra = "" if u.get("model_prob") is None else f' · RF {u["model_prob"]:.2f}'
        st.markdown(f'<div class="urlcard" style="border-left-color:{c}"><span class="pill" style="background:{c}">{risk_level(u["score"])} · {u["score"]:.2f}</span>'
                    f'<code>{htmllib.escape(u["url"])}</code><span style="opacity:.55;font-size:.78rem">{extra}</span><ul>{flags}</ul></div>',
                    unsafe_allow_html=True)


def render_result(r, show_text_probs=True):
    st.markdown(verdict_html(r), unsafe_allow_html=True)
    c1, c2 = st.columns([1, 1.5], gap="large")
    with c1:
        title = "Xác suất" + (" (đã trộn điểm URL)" if r["fused"] else "")
        cap = ""
        if r["fused"] and show_text_probs:
            cap = '<div style="font-size:.78rem;opacity:.6;margin-top:6px">Chỉ văn bản: ' + " · ".join(
                f"{LABEL_VI[l].split(' ')[0]} {p:.0%}" for l, p in zip(r["labels"], r["text_probs"])) + "</div>"
        st.markdown(f'<div class="card"><div class="cardtitle">{title}</div>{prob_bars(r["labels"], r["final_probs"])}{cap}</div>', unsafe_allow_html=True)
    with c2:
        with st.container(border=True):
            st.markdown('<div class="cardtitle">Vì sao có nhãn này?</div>', unsafe_allow_html=True)
            for line in build_summary(r): st.markdown("- " + line)

    section("Nội dung được tô theo mức đóng góp")
    if r["words"] is not None:
        st.markdown('<div class="card">' + highlight_html(r["text"], r["words"], {u["url"]: u["score"] for u in r["urls"]}, r["pred"]) +
                    f'<div class="legend"><span><i style="background:{rgba(LABEL_COLOR[r["pred"]], .55)}"></i>ủng hộ nhãn dự đoán</span>'
                    f'<span><i style="background:{rgba("#5a6e8c", .35)}"></i>kéo về nhãn khác</span>'
                    f'<span><i style="background:{rgba("#c62828", .3)}"></i>URL đáng ngờ</span><span>Rê chuột vào từ để xem điểm</span></div></div>',
                    unsafe_allow_html=True)
        if r["top"]:
            st.markdown('<div class="card" style="margin-top:12px">' + chips_html(r["top"], r["pred"]) + "</div>", unsafe_allow_html=True)
            with st.expander("Xem dạng bảng"):
                df = pd.DataFrame(r["top"], columns=["Từ / cụm từ", "Đóng góp"]).assign(
                    **{"Hướng": lambda d: np.where(d["Đóng góp"] > 0, "ủng hộ nhãn", "kéo ngược")})
                show_df(df.style.format({"Đóng góp": "{:+.3f}"}), hide_index=True)
    else:
        st.info("Giải thích chi tiết đang tắt (thanh bên).")

    section("Bằng chứng chi tiết")
    t1, t2, t3 = st.tabs([f"Dấu hiệu nội dung ({len(r['cues'])})", f"Liên kết ({len(r['urls'])})", f"Kỹ thuật ({len(r['header_flags'])})"])
    with t1:
        if r["cues"]:
            for name, cat, ms in r["cues"]:
                st.markdown(f'<div class="cuerow"><span class="tag" style="background:{LABEL_COLOR.get(cat, "#555")}">{cat}</span><div><b>{htmllib.escape(name)}</b><br>'
                            + " ".join(f'<code>{htmllib.escape(m)}</code>' for m in ms) + "</div></div>", unsafe_allow_html=True)
            st.caption("Các dấu hiệu này được dò bằng luật, độc lập với mô hình học máy; chỉ là gợi ý bổ sung.")
        else:
            st.markdown('<div class="empty">Không phát hiện dấu hiệu nội dung nổi bật.</div>', unsafe_allow_html=True)
    with t2:
        if r["urls"]: render_url_cards(r["urls"])
        else: st.markdown('<div class="empty">Thư không chứa URL.</div>', unsafe_allow_html=True)
    with t3:
        if r["header_flags"]:
            for f in r["header_flags"]: st.warning(f)
        else:
            st.markdown('<div class="empty">Không có dấu hiệu kỹ thuật bất thường (hoặc thư dán vào nên không có header).</div>', unsafe_allow_html=True)


# ------------------------------------------------------------------ các thành phần giao diện
def hero(avail):
    chips = "".join(f'<span class="chip {"" if ok else "off"}"><span class="dot"></span>{MODEL_DISPLAY[k]}{"" if ok else " · chưa train"}</span>'
                    for k, (_, ok) in avail.items())
    st.markdown(f'<div class="hero"><h1>🛡️ Phát hiện email lừa đảo tiếng Việt</h1>'
                f'<p>Phân loại thư thành <b>ham · spam · phishing</b> bằng Logistic Regression, Naive Bayes hoặc PhoBERT, '
                f'kèm giải thích vì sao và kiểm tra URL.</p><div class="chips">{chips}</div></div>', unsafe_allow_html=True)


def sidebar(avail):
    sb = st.sidebar
    sb.markdown("### ⚙️ Cài đặt")
    keys = list(avail)
    ok = [k for k in keys if avail[k][1]]
    sb.markdown("##### Mô hình")
    key = sb.selectbox("Mô hình phân loại", keys, index=keys.index("lr") if "lr" in ok or not ok else keys.index(ok[0]),
                       format_func=lambda k: MODEL_DISPLAY[k] + ("" if avail[k][1] else "  — chưa huấn luyện"), label_visibility="collapsed")
    sb.markdown("##### Nhánh URL")
    use_url = sb.checkbox("Kết hợp điểm URL vào kết quả", value=True)
    url_method = sb.radio("Cách chấm URL", ["combined", "rules", "model"], horizontal=False,
                          format_func={"combined": "Luật + RandomForest", "rules": "Chỉ luật (có giải thích)", "model": "Chỉ RandomForest"}.get)
    url_weight = sb.slider("Trọng số URL", 0.0, 0.8, 0.3, 0.05, disabled=not use_url,
                           help="Xác suất phishing = (1−w)·văn bản + w·điểm URL, chỉ áp dụng khi thư có URL.")
    sb.markdown("##### Quyết định")
    threshold = sb.slider("Ngưỡng cảnh báo phishing", 0.1, 0.9, 0.5, 0.05,
                          help="Hạ thấp để bắt nhiều phishing hơn (đổi lại dễ báo nhầm thư thường).")
    sb.markdown("##### Giải thích")
    explain = sb.checkbox("Giải thích chi tiết", value=True,
                          help="Với PhoBERT mỗi giải thích chạy nhiều lần suy luận nên chậm hơn (đặc biệt trên CPU).")
    top_k = sb.slider("Số từ khóa hiển thị", 5, 30, 12)
    if not ok:
        sb.error("Chưa có mô hình nào. Chạy `python train_baselines.py` trước.")
    return key, avail[key][1], dict(use_url=use_url, url_method=url_method, url_weight=url_weight, threshold=threshold, top_k=top_k), explain


def load_sample(name):
    s, b = SAMPLES[name]
    st.session_state["subj"], st.session_state["body"] = s, b


def tab_single(model_key, model_ok, cfg, explain):
    subject, body, extra_flags = "", "", []
    with st.container(border=True):
        mode = st.radio("Cách nhập email", ["Dán nội dung", "Tải tệp từ máy (.eml, .txt, .html)"], horizontal=True)
        if mode == "Dán nội dung":
            st.caption("Thử nhanh với email mẫu:")
            cols = st.columns(len(SAMPLES))
            for c, name in zip(cols, SAMPLES): stretch_button(c, name, on_click=load_sample, args=(name,), key=f"s_{name}")
            subject = st.text_input("Tiêu đề (không bắt buộc)", key="subj")
            body = st.text_area("Nội dung email", height=190, key="body", placeholder="Dán nội dung email vào đây...")
        else:
            up = st.file_uploader("Chọn tệp email", type=["eml", "txt", "html", "htm"], key="file_single")
            if up is not None:
                parsed = parse_email_bytes(up.name, up.getvalue())
                subject, body, extra_flags = parsed["subject"], parsed["body"], parsed["header_flags"]
                with st.expander("Nội dung đã đọc từ tệp", expanded=True):
                    st.write(f"**Từ:** {parsed['sender'] or '—'}  |  **Reply-To:** {parsed['reply_to'] or '—'}")
                    st.write(f"**Tiêu đề:** {subject or '—'}")
                    st.text(body[:2500] + ("..." if len(body) > 2500 else ""))
        b1, b2 = st.columns([1, 2.2])
        go = b1.button("🔍 Phân tích", type="primary", key="analyze_btn")
        compare = b2.checkbox("So sánh với các mô hình khác đã huấn luyện")
    if go:
        if not (subject.strip() or body.strip()):
            st.warning("Hãy dán nội dung hoặc tải tệp email lên.")
        elif not model_ok:
            st.error("Mô hình này chưa được huấn luyện. Chọn mô hình khác ở thanh bên hoặc chạy file huấn luyện.")
        else:
            t0 = time.time()
            with st.spinner("Đang phân tích..."):
                model = get_model(model_key)
                r = analyze(model, subject, body, cfg, explain, extra_flags)
                r["elapsed"] = time.time() - t0
                if compare:
                    rows = []
                    for k, (p, ok) in available_models(MODELS_DIR).items():
                        if ok:
                            m = get_model(k); pr = m.predict_proba([mask_text(r["text"])])[0]
                            rows.append({"Mô hình": MODEL_DISPLAY[k], **{LABEL_VI[l]: f"{x:.1%}" for l, x in zip(m.labels, pr)},
                                         "Dự đoán": LABEL_VI[m.labels[int(np.argmax(pr))]]})
                    r["compare"] = rows
            st.session_state["last"] = r
            st.session_state.setdefault("history", []).append({
                "Thời gian": time.strftime("%H:%M:%S"), "Mô hình": r["model_name"], "Tiêu đề / đầu thư": (subject or r["text"])[:60],
                "Nhãn": LABEL_VI[r["pred"]], "P(phishing)": round(float(r["final_probs"][r["labels"].index("phishing")]), 3), "Số URL": len(r["urls"])})
    r = st.session_state.get("last")
    if r is not None:
        render_result(r)
        if r.get("compare"):
            section("So sánh các mô hình")
            show_df(pd.DataFrame(r["compare"]), hide_index=True)
    else:
        st.markdown('<div class="empty">Chọn một email mẫu hoặc dán nội dung rồi bấm <b>Phân tích</b> để xem kết quả.</div>', unsafe_allow_html=True)


def confusion_fig(cm, labels, title=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cm = np.array(cm)
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels); ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Dự đoán"); ax.set_ylabel("Thực tế"); ax.set_title(title)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout()
    return fig


def tab_batch(model_key, model_ok, cfg):
    st.caption("Tải nhiều tệp .eml/.txt, hoặc một file CSV (mỗi dòng một email). Nếu CSV có cột `label` (ham/spam/phishing) hệ thống sẽ tính độ chính xác trên dữ liệu của bạn.")
    rows = []
    with st.container(border=True):
        files = st.file_uploader("Chọn tệp", type=["eml", "txt", "csv"], accept_multiple_files=True, key="file_batch")
        if files:
            if len(files) == 1 and files[0].name.lower().endswith(".csv"):
                df = pd.read_csv(files[0]).fillna("")
                cols = list(df.columns)
                c1, c2 = st.columns(2)
                subj_col = c1.selectbox("Cột tiêu đề", ["(không có)"] + cols, index=(cols.index("subject") + 1) if "subject" in cols else 0)
                body_default = next((c for c in ("body", "text", "content", "noi_dung") if c in cols), cols[0])
                body_col = c2.selectbox("Cột nội dung", cols, index=cols.index(body_default))
                for i, r in df.iterrows():
                    rows.append(dict(name=f"dòng {i + 1}", subject=str(r[subj_col]) if subj_col != "(không có)" else "", body=str(r[body_col]),
                                     label=r["label"] if "label" in cols else None, flags=[]))
            else:
                for f in files:
                    p = parse_email_bytes(f.name, f.getvalue())
                    rows.append(dict(name=f.name, subject=p["subject"], body=p["body"], label=None, flags=p["header_flags"]))
            st.write(f"Đã đọc **{len(rows)}** email.")
        run = st.button("▶ Chạy phân tích", type="primary", key="batch_btn", disabled=not rows)
    if run:
        if not model_ok:
            st.error("Mô hình này chưa được huấn luyện."); return
        model = get_model(model_key); labels = list(model.labels)
        texts = [build_text(r["subject"], r["body"]) for r in rows]
        bar = st.progress(0.0, text="Đang dự đoán...")
        probs = np.zeros((len(rows), len(labels)))
        B = 32
        for b in range(0, len(rows), B):
            probs[b:b + B] = model.predict_proba([mask_text(t) for t in texts[b:b + B]])
            bar.progress(min((b + B) / len(rows), 1.0), text=f"Đang dự đoán... {min(b + B, len(rows))}/{len(rows)}")
        um = get_url_model() if cfg["url_method"] != "rules" else None
        out, pi = [], labels.index("phishing")
        for i, (r, t) in enumerate(zip(rows, texts)):
            urls = extract_urls(t); ur = analyze_urls(urls, cfg["url_method"], um)
            us = max([u["score"] for u in ur], default=0.0)
            fp = fuse_url(probs[i], us, cfg["url_weight"], labels) if (cfg["use_url"] and urls) else probs[i]
            k = pi if fp[pi] >= cfg["threshold"] else int(np.argmax(fp))
            out.append({"Tệp/dòng": r["name"], "Tiêu đề / đầu thư": (r["subject"] or t)[:70], "Dự đoán": labels[k],
                        **{f"P({l})": round(float(x), 3) for l, x in zip(labels, fp)}, "Số URL": len(urls), "Điểm URL cao nhất": round(us, 2),
                        "Dấu hiệu": "; ".join(c[0] for c in find_cues(t)[:3]), "_true": r["label"]})
        bar.empty()
        res = pd.DataFrame(out)
        st.session_state["batch"] = res
        st.session_state.setdefault("history", []).extend({
            "Thời gian": time.strftime("%H:%M:%S"), "Mô hình": model.name, "Tiêu đề / đầu thư": x["Tiêu đề / đầu thư"],
            "Nhãn": LABEL_VI[x["Dự đoán"]], "P(phishing)": x["P(phishing)"], "Số URL": x["Số URL"]} for x in out[:200])
    res = st.session_state.get("batch")
    if res is not None and len(res):
        section("Kết quả")
        cnt = res["Dự đoán"].value_counts()
        kpis([("Tổng số email", len(res), "đã phân tích", None)] +
             [(LABEL_VI[l].split(" ")[0] + f" ({l})", int(cnt.get(l, 0)), f"{cnt.get(l, 0) / len(res):.0%} tổng số", LABEL_COLOR[l]) for l in LABELS])
        show = res.drop(columns=["_true"])
        c1, c2 = st.columns([1, 2.2], gap="large")
        with c1:
            st.markdown('<div class="cardtitle">Phân bố nhãn dự đoán</div>', unsafe_allow_html=True)
            st.bar_chart(res["Dự đoán"].value_counts().reindex(LABELS).fillna(0))
        with c2:
            pick = st.multiselect("Lọc theo nhãn", LABELS, default=LABELS)
            show_df(show[show["Dự đoán"].isin(pick)], hide_index=True, height=300)
        st.download_button("⬇ Tải kết quả (CSV)", show.to_csv(index=False).encode("utf-8-sig"), "ket_qua_phan_tich.csv", "text/csv")
        valid = res["_true"].isin(LABELS)
        if valid.any():
            from core.evaluation import compute_metrics
            m = compute_metrics(res.loc[valid, "_true"], res.loc[valid, "Dự đoán"])
            section("Đánh giá trên dữ liệu bạn tải lên")
            kpis([("Accuracy", f"{m['accuracy']:.1%}", f"{m['n']} email có nhãn", None), ("Macro-F1", f"{m['macro_f1']:.1%}", "trung bình 3 lớp", None),
                  ("Recall phishing", f"{m['per_class']['phishing']['recall']:.1%}", "bắt được bao nhiêu phishing", LABEL_COLOR["phishing"]),
                  ("Báo nhầm ham→phishing", f"{m['fpr_ham_as_phishing']:.1%}", "thư thường bị cảnh báo", None)])
            st.pyplot(confusion_fig(m["confusion"], LABELS, "Ma trận nhầm lẫn"))


def tab_url(cfg):
    st.caption("Chấm điểm và giải thích từng URL, độc lập với nội dung email.")
    with st.container(border=True):
        txt = st.text_area("Nhập mỗi dòng một URL", height=140, key="urls_in",
                           placeholder="https://vietcombank-xacthuc.top/login\nhttps://www.vietcombank.com.vn/\nhttp://103.5.6.7/momo/login.php")
        go = st.button("Kiểm tra URL", type="primary", key="url_btn")
    if go:
        urls = [u.strip() for u in txt.splitlines() if u.strip()]
        if not urls: st.warning("Hãy nhập ít nhất một URL."); return
        um = get_url_model() if cfg["url_method"] != "rules" else None
        if cfg["url_method"] != "rules" and um is None:
            st.info("Chưa có mô hình URL (chạy train_baselines.py) — đang dùng luật.")
        res = analyze_urls(urls, cfg["url_method"], um)
        section("Kết quả")
        render_url_cards(res)
        st.caption("Mô hình RandomForest được huấn luyện trên URL tổng hợp, nên hãy ưu tiên đọc phần lý do của luật. Điểm thấp không đảm bảo URL an toàn.")


def tab_metrics():
    M = read_metrics()
    if not M:
        st.info("Chưa có file metrics. Chạy `python train_baselines.py` (và `python train_phobert.py`) để tạo."); return
    section("So sánh mô hình (tập kiểm tra)")
    cols = st.columns(len(M))
    for c, (k, m) in zip(cols, M.items()):
        t = m["test"]
        with c:
            st.markdown(f'<div class="modelcard"><h4>{MODEL_DISPLAY[k]}</h4>'
                        f'<div class="kpis" style="grid-template-columns:1fr 1fr;margin:0">'
                        f'<div class="kpi"><div class="l">Accuracy</div><div class="v">{t["accuracy"]:.1%}</div></div>'
                        f'<div class="kpi"><div class="l">Macro-F1</div><div class="v">{t["macro_f1"]:.1%}</div></div>'
                        f'<div class="kpi"><div class="l">Recall phishing</div><div class="v" style="color:{LABEL_COLOR["phishing"]}">{t["per_class"]["phishing"]["recall"]:.1%}</div></div>'
                        f'<div class="kpi"><div class="l">Báo nhầm</div><div class="v">{t["fpr_ham_as_phishing"]:.1%}</div><div class="s">ham→phishing</div></div>'
                        f'</div><div style="font-size:.78rem;opacity:.6;margin-top:8px">Thời gian train: {m.get("train_time_sec", float("nan")):.1f}s</div></div>',
                        unsafe_allow_html=True)
    rows = []
    for k, m in M.items():
        t = m["test"]
        rows.append({"Mô hình": MODEL_DISPLAY[k], "Accuracy": t["accuracy"], "Macro-F1": t["macro_f1"],
                     "Recall phishing": t["per_class"]["phishing"]["recall"], "Precision phishing": t["per_class"]["phishing"]["precision"],
                     "Báo nhầm ham→phishing": t["fpr_ham_as_phishing"], "Thời gian train (s)": m.get("train_time_sec", np.nan)})
    with st.expander("Xem dạng bảng"):
        show_df(pd.DataFrame(rows).style.format({c: "{:.3f}" for c in list(rows[0])[1:6]} | {"Thời gian train (s)": "{:.1f}"}), hide_index=True)

    section("Chi tiết một mô hình")
    key = st.selectbox("Chọn mô hình", list(M), format_func=lambda k: MODEL_DISPLAY[k], label_visibility="collapsed")
    m = M[key]; labels = m["test"]["labels"]
    c1, c2 = st.columns(2, gap="large")
    with c1: st.pyplot(confusion_fig(m["test"]["confusion"], labels, "Ma trận nhầm lẫn (test)"))
    with c2:
        st.markdown('<div class="cardtitle">Độ chính xác theo nguồn dữ liệu (test)</div>', unsafe_allow_html=True)
        show_df(pd.DataFrame([{"Nguồn": s, "Số mẫu": v["n"], "Accuracy": round(v["accuracy"], 3)} for s, v in m["test"]["per_source_accuracy"].items()]), hide_index=True)
        st.caption("Nguồn `synthetic` là dữ liệu sinh theo mẫu, `translated_*` là email tiếng Anh đã dịch. Chưa có email Việt thật trong tập test.")
    if m.get("robustness"):
        section("Độ bền trước biến đổi (Macro-F1)")
        rb = m["robustness"]
        st.bar_chart(pd.Series({"Gốc": rb["clean"], **{PERTURBATION_VI[k]: v for k, v in rb.items() if k != "clean"}}))
    if m.get("url_fusion"):
        uf = m["url_fusion"]
        section(f"Ablation nhánh URL ({uf.get('n_emails_with_url', 0)} email có URL)")
        show_df(pd.DataFrame([{"Trọng số URL": k.split("=")[1], **{a: round(b, 3) for a, b in v.items()}}
                              for k, v in uf.items() if k.startswith("w=")]), hide_index=True)
        st.caption(f"Chỉ dùng URL (điểm ≥ 0.5 → phishing): recall phishing {uf.get('url_only_phishing_recall', 0):.1%}, báo nhầm ham {uf.get('url_only_ham_fpr', 0):.1%}.")
    if m.get("history"):
        h = pd.DataFrame(m["history"]).set_index("epoch")
        section("Quá trình huấn luyện")
        st.line_chart(h[[c for c in ("train_loss", "val_loss") if c in h]])


def tab_history():
    h = st.session_state.get("history", [])
    if not h:
        st.markdown('<div class="empty">Chưa có lượt phân tích nào trong phiên này.</div>', unsafe_allow_html=True); return
    df = pd.DataFrame(h[::-1])
    cnt = df["Nhãn"].value_counts()
    kpis([("Số lượt", len(df), "trong phiên", None)] + [(LABEL_VI[l].split(" ")[0], int(cnt.get(LABEL_VI[l], 0)), l, LABEL_COLOR[l]) for l in LABELS])
    show_df(df, hide_index=True)
    c1, c2 = st.columns(2)
    c1.download_button("⬇ Tải lịch sử (CSV)", df.to_csv(index=False).encode("utf-8-sig"), "lich_su.csv", "text/csv")
    if c2.button("Xóa lịch sử"): st.session_state["history"] = []; st.rerun()


def tab_help():
    st.markdown("""
**Cách dùng:** chọn mô hình ở thanh bên → dán email hoặc tải `.eml/.txt` → bấm *Phân tích*. Tab *Hàng loạt* nhận nhiều tệp hoặc CSV.

**Cách giải thích kết quả**
- *Logistic Regression / Naive Bayes:* điểm của từng từ = giá trị TF-IDF × trọng số của mô hình (chính xác, tức thì).
- *PhoBERT:* dùng phương pháp *che từng cụm từ* rồi đo xác suất giảm bao nhiêu (xấp xỉ, chậm hơn).
- *Dấu hiệu nội dung* và *điểm URL* là luật độc lập với mô hình, giúp kiểm chứng chéo.

**Lưu ý quan trọng**
- Mô hình được huấn luyện trên dữ liệu **tổng hợp + email tiếng Anh đã dịch**, chưa phải email Việt thật; điểm trên tập test chỉ để so sánh mô hình. Hãy thử trên email thật của bạn ở tab hàng loạt (CSV có cột `label`) để biết hiệu năng thực tế.
- Đây là công cụ hỗ trợ, **không thay thế** việc tự kiểm tra: đừng nhấp liên kết hoặc cung cấp OTP/mật khẩu khi chưa chắc chắn.
- File `.eml` được đọc cục bộ trên máy bạn, không gửi đi đâu.
""")


def main():
    st.markdown(CSS, unsafe_allow_html=True)
    avail = available_models(MODELS_DIR)
    hero(avail)
    key, ok, cfg, explain = sidebar(avail)
    tabs = st.tabs(["📧 Phân tích email", "📂 Hàng loạt", "🔗 Kiểm tra URL", "📊 Đánh giá mô hình", "🕘 Lịch sử", "ℹ️ Hướng dẫn"])
    with tabs[0]: tab_single(key, ok, cfg, explain)
    with tabs[1]: tab_batch(key, ok, cfg)
    with tabs[2]: tab_url(cfg)
    with tabs[3]: tab_metrics()
    with tabs[4]: tab_history()
    with tabs[5]: tab_help()
    st.markdown('<div class="footer">Công cụ hỗ trợ phát hiện email lừa đảo · dữ liệu xử lý cục bộ trên máy bạn</div>', unsafe_allow_html=True)


main()