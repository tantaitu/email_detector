"""SOC Shield — Starlette/Uvicorn Web Application & API Backend.
Kết nối trực tiếp giao diện Semantic HTML5 (`web/`) với các mô hình NLP & URL trong `core/` và `models/`.

Chạy:
    .venv/bin/python -m uvicorn web_app:app --host 0.0.0.0 --port 8501
"""
from __future__ import annotations

import io
import json
import re
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from starlette.applications import Starlette
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from core.common import (
    LABEL_VI,
    LABELS,
    PERTURBATION_VI,
    PERTURBATIONS,
    URL_RE,
    assess_threat,
    build_text,
    detect_obfuscation,
    extract_iocs,
    find_cues,
    map_mitre_attack,
    mask_text,
    normalize_adversarial,
    parse_email_bytes,
    perturb,
)
from core.evaluation import compute_metrics
from core.models import MODEL_DISPLAY, available_models, load_model, load_url_model
from core.urls import (
    FEATURE_LABELS_VI,
    FEATURE_NAMES,
    analyze_urls,
    defang_url,
    extract_urls,
    fuse_url,
    url_features,
)

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
DATA_DIR = ROOT / "data"
SAMPLES_DIR = ROOT / "samples"
WEB_DIR = ROOT / "web"
ASSETS_DIR = ROOT / "assets"

# ------------------------------------------------------------------ Mẫu kiểm thử SOC
SAMPLES = [
    {
        "id": "phishing_vcb",
        "tag": "Phishing",
        "title": "Giả ngân hàng VCB",
        "tone": "rose",
        "icon": "credit-card",
        "subject": "[Vietcombank] Cảnh báo tài khoản bị tạm khóa",
        "body": (
            "Kính gửi Quý khách, hệ thống phát hiện đăng nhập bất thường vào tài khoản của bạn. "
            "Để tránh bị khóa vĩnh viễn trong vòng 24 giờ, vui lòng xác thực thông tin và nhập mã OTP tại "
            "https://vietcombank-xacthuc.top/login ngay lập tức."
        ),
    },
    {
        "id": "phishing_bec",
        "tag": "Phishing BEC",
        "title": "(Không URL)",
        "tone": "coral",
        "icon": "briefcase",
        "subject": "Khẩn cấp: Chuyển khoản thanh toán hợp đồng đối tác",
        "body": (
            "Chào em, anh đang họp với khách hàng ngoài văn phòng nên không tiện nghe điện thoại. "
            "Em chuyển khoản gấp 185.000.000 VNĐ sang tài khoản mới của đối tác trước 15h hôm nay để giữ tiến độ. "
            "Giữ bí mật đừng nói với ai cho tới khi ký xong phụ lục. Xong nhắn lại số tham chiếu cho anh ngay."
        ),
    },
    {
        "id": "spam_promo",
        "tag": "Spam",
        "title": "Quảng cáo khuyến mãi",
        "tone": "orange",
        "icon": "megaphone",
        "subject": "SALE SỐC 70% toàn bộ sản phẩm hôm nay",
        "body": (
            "Chương trình khuyến mãi lớn nhất năm! Giảm đến 70% toàn bộ sản phẩm, mua 1 tặng 1, số lượng có hạn. "
            "Mua ngay tại https://sieusale-giamgia24.shop/mua-ngay hoặc gọi 0912 345 678 để nhận ưu đãi."
        ),
    },
    {
        "id": "ham_work",
        "tag": "Ham",
        "title": "Thư công việc nội bộ",
        "tone": "emerald",
        "icon": "building-office",
        "subject": "Lịch họp dự án Alpha ngày 12/12/2026",
        "body": (
            "Chào anh chị, em gửi lịch họp dự án Alpha vào lúc 9h30 ngày 12/12/2026 tại phòng họp tầng 3. "
            "Tài liệu em đính kèm, anh chị xem trước giúp em. Nếu cần đổi lịch xin báo lại trước một ngày. Trân trọng."
        ),
    },
    {
        "id": "ham_hard_balance",
        "tag": "Ham khó",
        "title": "Biến động số dư",
        "tone": "amber",
        "icon": "banknotes",
        "subject": "Thông báo biến động số dư tài khoản",
        "body": (
            "Tài khoản của bạn vừa có giao dịch ghi có 2.000.000 VNĐ vào lúc 14h20 ngày 08/12/2026. "
            "Nếu bạn không thực hiện giao dịch này hoặc cần hỗ trợ, hãy gọi tổng đài ghi ở mặt sau thẻ."
        ),
    },
    {
        "id": "ham_hard_it",
        "tag": "Ham khó",
        "title": "Cảnh báo IT nội bộ",
        "tone": "yellow",
        "icon": "computer-desktop",
        "subject": "Cảnh báo email lừa đảo đang lưu hành",
        "body": (
            "Chào cả nhóm, gần đây có nhiều email giả mạo ngân hàng và cơ quan nhà nước gửi tới nhân viên. "
            "Nếu nhận được thư đáng ngờ, tuyệt đối đừng bấm vào liên kết và không cung cấp mã OTP hay mật khẩu. "
            "Bộ phận IT sẽ không bao giờ yêu cầu mật khẩu qua email."
        ),
    },
]

SAMPLE_FILES = [
    {"name": "phishing_vcb.eml", "label": "phishing_vcb.eml (Phishing + SPF fail)"},
    {"name": "ham_cong_viec.eml", "label": "ham_cong_viec.eml (Thư công việc)"},
    {"name": "spam_khuyen_mai.txt", "label": "spam_khuyen_mai.txt (Thư rác)"},
]

PRESET_URLS = [
    "https://vietcombank.com.vn.xacthuc-77.top/verify?id=91a4f8c02b",
    "https://vietc0mbank-baomat.xyz/login",
    "http://103.5.6.7:8080/momo/login.php",
    "https://xn--vietcombank-98a.online/otp",
    "https://bit.ly/nhan-thuong-vip",
    "https://www.vietcombank.com.vn/",
    "https://dichvucong.gov.vn/",
]

VERDICT_DESC = {
    "ham": "Không phát hiện dấu hiệu lừa đảo hay thư rác đáng kể từ nội dung và liên kết được phân tích.",
    "spam": "Thư quảng cáo hoặc tiếp thị hàng loạt. Có thể chuyển vào mục Spam và hạn chế bấm liên kết.",
    "phishing": "Nguy cơ lừa đảo chiếm đoạt tài khoản hoặc tài sản cao. Tuyệt đối không bấm liên kết hoặc gửi OTP/mật khẩu.",
}


# ------------------------------------------------------------------ Model Cache
@lru_cache(maxsize=4)
def get_model(key: str):
    return load_model(key, MODELS_DIR)


@lru_cache(maxsize=1)
def get_url_model():
    return load_url_model(MODELS_DIR)


@lru_cache(maxsize=1)
def detect_runtime_device() -> str:
    try:
        import torch
        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            # Shorten long GPU names gracefully for sidebar card
            short = re.sub(r"NVIDIA GeForce ", "", name)
            short = re.sub(r" Laptop GPU", "", short)
            return f"CUDA · {short}"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "Apple MPS"
    except Exception:
        pass
    return "CPU"


def read_metrics() -> dict[str, Any]:
    out = {}
    for k in ("phobert", "lr", "nb"):
        p = MODELS_DIR / f"metrics_{k}.json"
        if p.exists():
            out[k] = json.loads(p.read_text(encoding="utf-8"))
    return out


def tokenize_highlights(text: str, words: dict[str, float] | None, url_scores: dict[str, float]) -> list[dict[str, Any]]:
    """Tạo danh sách token an toàn (không chứa HTML thô) để frontend render thẻ <mark>."""
    sc: dict[str, float] = {}
    for k, v in (words or {}).items():
        parts = k.split()
        for p in parts:
            sc[p] = sc.get(p, 0.0) + float(v) / len(parts)
    mx = max((abs(v) for v in sc.values()), default=0.0) or 1.0

    segs: list[tuple[str, str]] = []
    pos = 0
    for m in URL_RE.finditer(text):
        u = m.group(0).rstrip(".,;:!?")
        segs.append(("t", text[pos:m.start()]))
        segs.append(("u", u))
        pos = m.start() + len(u)
    segs.append(("t", text[pos:]))

    tokens: list[dict[str, Any]] = []
    for kind, seg in segs:
        if kind == "u":
            s = float(url_scores.get(seg, 0.0))
            tokens.append({"type": "url", "text": defang_url(seg), "score": round(s, 3)})
            continue
        for tok in re.findall(r"\w+|\W+", seg):
            v = sc.get(tok.lower()) if re.match(r"\w", tok) else None
            if v is not None and abs(v) >= 0.08 * mx:
                tokens.append({
                    "type": "pos" if v > 0 else "neg",
                    "text": tok,
                    "weight": round(float(v), 4),
                    "intensity": round(min(abs(v) / mx, 1.0), 3),
                })
            else:
                if tokens and tokens[-1]["type"] == "plain":
                    tokens[-1]["text"] += tok
                else:
                    tokens.append({"type": "plain", "text": tok})
    return tokens


def build_summary_lines(res: dict[str, Any]) -> list[str]:
    lab = res["pred"]
    p = res["final_probs"][lab]
    lines = [
        f"Kết luận: Thư được xếp vào nhóm {LABEL_VI[lab]} với độ tin cậy {p:.1%} (mô hình {res['model_name']})."
    ]
    if res["threshold_hit"]:
        lines.append("Xác suất phishing đạt/vượt ngưỡng cảnh báo SOC nên hệ thống chủ động nâng mức thành phishing.")
    if res.get("top"):
        pos = [w for w, s in res["top"] if s > 0][:5]
        neg = [w for w, s in res["top"] if s < 0][:3]
        if pos:
            lines.append("Từ khóa ủng hộ nhãn: " + ", ".join(pos) + ".")
        if neg:
            lines.append("Từ khóa kéo ngược: " + ", ".join(neg) + ".")
    cues = res["cues"]
    rel = [c for c in cues if c["category"] == lab] or cues
    if rel:
        lines.append(
            "Dấu hiệu kỹ nghệ xã hội: "
            + "; ".join(f"{c['name']} ({', '.join(c['matches'][:2])})" for c in rel[:3])
            + "."
        )
    bad = [u for u in res["urls"] if u["score"] >= 0.3]
    if res["urls"]:
        if bad:
            first_flag = bad[0]["flags"][0] if bad[0]["flags"] else "điểm mô hình RandomForest cao"
            lines.append(f"Phát hiện {len(bad)}/{len(res['urls'])} URL nghi vấn, nổi bật: {bad[0]['defanged']} — {first_flag}.")
        else:
            lines.append(f"{len(res['urls'])} URL trong thư chưa có dấu hiệu bất thường theo bộ luật hiện hành.")
    if res["header_flags"]:
        lines.append("Bất thường kỹ thuật header: " + "; ".join(res["header_flags"]) + ".")
    if lab == "ham" and not cues and not bad and not res["header_flags"]:
        lines.append("Không phát hiện dấu hiệu lừa đảo, liên kết độc hại hay bất thường kỹ thuật đáng chú ý.")
    return lines


def enrich_url_items(url_res: list[dict[str, Any]], include_features: bool = True) -> list[dict[str, Any]]:
    out = []
    for u in url_res:
        score = float(u["score"])
        item = {
            "url": u["url"],
            "defanged": defang_url(u["url"]),
            "score": round(score, 4),
            "level": "Cao" if score >= 0.6 else "Trung bình" if score >= 0.3 else "Thấp",
            "severity": "high" if score >= 0.6 else "medium" if score >= 0.3 else "low",
            "rule_score": round(float(u.get("rule_score", score)), 4),
            "model_prob": None if u.get("model_prob") is None else round(float(u["model_prob"]), 4),
            "flags": list(u.get("flags") or []),
        }
        if include_features:
            feats = url_features(u["url"])
            item["features"] = [
                {
                    "key": k,
                    "label": FEATURE_LABELS_VI.get(k, k),
                    "value": round(feats[k], 3) if isinstance(feats[k], float) else feats[k],
                }
                for k in FEATURE_NAMES
            ]
        out.append(item)
    return out


# ------------------------------------------------------------------ Routes
async def route_index(_: Request):
    return FileResponse(WEB_DIR / "index.html", media_type="text/html; charset=utf-8")


async def route_health(_: Request):
    return JSONResponse({"status": "ok"})


async def route_bootstrap(_: Request):
    avail = available_models(MODELS_DIR)
    url_ready = (MODELS_DIR / "url_model.joblib").exists()
    metrics = read_metrics()
    models_info = [
        {
            "key": k,
            "name": MODEL_DISPLAY[k],
            "short": {"phobert": "PhoBERT", "lr": "LogReg", "nb": "NaiveBayes"}.get(k, k),
            "ready": bool(ok),
        }
        for k, (_, ok) in avail.items()
    ]
    return JSONResponse({
        "device": detect_runtime_device(),
        "models": models_info,
        "ready_count": sum(1 for m in models_info if m["ready"]),
        "total_count": len(models_info),
        "url_rf_ready": url_ready,
        "metrics": metrics,
        "samples": SAMPLES,
        "sample_files": [sf for sf in SAMPLE_FILES if (SAMPLES_DIR / sf["name"]).exists()],
        "preset_urls": PRESET_URLS,
        "labels": LABELS,
        "label_vi": LABEL_VI,
        "perturbation_vi": PERTURBATION_VI,
        "perturbations": PERTURBATIONS,
    })


async def route_parse_file(request: Request):
    ctype = request.headers.get("content-type", "")
    if "application/json" in ctype:
        payload = await request.json()
        fname = Path(str(payload.get("sample_name", ""))).name
        fpath = SAMPLES_DIR / fname
        if not fname or not fpath.exists():
            return JSONResponse({"error": "Không tìm thấy tệp mẫu."}, status_code=404)
        parsed = parse_email_bytes(fname, fpath.read_bytes())
        parsed["filename"] = fname
        return JSONResponse(parsed)

    form = await request.form()
    upload = form.get("file")
    if upload is None:
        return JSONResponse({"error": "Chưa chọn tệp nào."}, status_code=400)
    raw = await upload.read()
    fname = getattr(upload, "filename", "email.eml") or "email.eml"
    parsed = parse_email_bytes(fname, raw)
    parsed["filename"] = fname
    return JSONResponse(parsed)


async def route_analyze(request: Request):
    data = await request.json()
    subject = str(data.get("subject", "") or "")
    body = str(data.get("body", "") or "")
    if not (subject.strip() or body.strip()):
        return JSONResponse({"error": "Hãy nhập nội dung email hoặc chọn một kịch bản kiểm thử."}, status_code=400)

    model_key = str(data.get("model_key", "phobert"))
    avail = available_models(MODELS_DIR)
    if model_key not in avail or not avail[model_key][1]:
        return JSONResponse({"error": f"Mô hình '{model_key}' chưa được huấn luyện."}, status_code=400)

    use_url = bool(data.get("use_url", True))
    url_method = str(data.get("url_method", "combined"))
    url_weight = float(data.get("url_weight", 0.30))
    threshold = float(data.get("threshold", 0.50))
    explain = bool(data.get("explain", True))
    top_k = int(data.get("top_k", 12))
    compare = bool(data.get("compare", True))
    defense = bool(data.get("defense", True))
    sender = str(data.get("sender", "") or "")
    reply_to = str(data.get("reply_to", "") or "")
    auth_status = data.get("auth_status") or {"spf": "not_found", "dkim": "not_found", "dmarc": "not_found"}
    alignment = data.get("alignment") or None
    header_flags = list(data.get("header_flags") or [])

    t0 = time.time()
    model = get_model(model_key)
    raw_text = build_text(subject, body)
    obfuscation = detect_obfuscation(raw_text)
    if defense:
        text, defense_steps = normalize_adversarial(raw_text)
    else:
        text, defense_steps = raw_text, []

    labels = list(model.labels)
    probs = model.predict_proba([mask_text(text)])[0]
    urls = extract_urls(text) or extract_urls(raw_text)
    url_res = analyze_urls(urls, url_method, get_url_model() if url_method != "rules" else None)
    url_score = max((u["score"] for u in url_res), default=0.0)
    fused = bool(use_url and urls and url_method != "off")
    final = fuse_url(probs, url_score, url_weight, labels) if fused else probs

    pi = labels.index("phishing")
    argmax_idx = int(np.argmax(final))
    pred_idx = pi if float(final[pi]) >= threshold else argmax_idx
    pred = labels[pred_idx]

    threat = assess_threat(pred, float(final[pi]), float(url_score), header_flags)
    iocs = extract_iocs(raw_text, urls=urls, sender=sender, reply_to=reply_to)
    cues_raw = find_cues(text)
    cues = [{"name": n, "category": cat, "matches": list(ms)} for n, cat, ms in cues_raw]

    words, top = (None, None)
    if explain:
        words, top = model.explain(mask_text(text), pred_idx, top_k=top_k)

    elapsed_ms = round((time.time() - t0) * 1000)

    compare_rows = []
    if compare:
        for k, (_, ok) in avail.items():
            if ok:
                m = get_model(k)
                tm = time.time()
                pr = m.predict_proba([mask_text(text)])[0]
                ms = round((time.time() - tm) * 1000)
                pk = m.labels[int(np.argmax(pr))]
                compare_rows.append({
                    "key": k,
                    "model": MODEL_DISPLAY[k],
                    "pred": pk,
                    "pred_vi": LABEL_VI[pk],
                    "probs": {l: round(float(x), 4) for l, x in zip(m.labels, pr)},
                    "latency_ms": ms,
                })

    enriched_urls = enrich_url_items(url_res, include_features=True)
    url_score_map = {u["url"]: u["score"] for u in url_res}
    mitre = map_mitre_attack(pred, cues, enriched_urls, header_flags, obfuscation)

    res: dict[str, Any] = {
        "text": text,
        "raw_text": raw_text,
        "subject": subject,
        "sender": sender,
        "reply_to": reply_to,
        "auth_status": auth_status,
        "alignment": alignment,
        "header_flags": header_flags,
        "obfuscation": obfuscation,
        "defense_enabled": defense,
        "defense_steps": defense_steps,
        "mitre": mitre,
        "pred": pred,
        "pred_vi": LABEL_VI[pred],
        "verdict_desc": VERDICT_DESC[pred],
        "confidence": round(float(final[labels.index(pred)]), 4),
        "text_probs": {l: round(float(x), 4) for l, x in zip(labels, probs)},
        "final_probs": {l: round(float(x), 4) for l, x in zip(labels, final)},
        "fused": fused,
        "max_url_score": round(float(url_score), 4),
        "threshold_hit": bool(float(final[pi]) >= threshold and argmax_idx != pi),
        "model_key": model_key,
        "model_name": model.name,
        "elapsed_ms": elapsed_ms,
        "threat": threat,
        "cues": cues,
        "urls": enriched_urls,
        "iocs": iocs,
        "top": [[w, round(float(s), 4)] for w, s in (top or [])],
        "highlights": tokenize_highlights(text, words, url_score_map) if words is not None else None,
        "compare": compare_rows,
        "timestamp": time.strftime("%H:%M:%S"),
    }
    res["summary"] = build_summary_lines(res)
    if obfuscation:
        res["summary"].append("Phát hiện che giấu/làm nhiễu văn bản: " + "; ".join(x["label"] for x in obfuscation[:3]) + ".")
    return JSONResponse(res)


async def route_analyze_urls(request: Request):
    data = await request.json()
    raw_urls = [str(u).strip() for u in (data.get("urls") or []) if str(u).strip()]
    if not raw_urls:
        return JSONResponse({"error": "Hãy nhập ít nhất một URL."}, status_code=400)
    url_method = str(data.get("url_method", "combined"))
    if url_method == "off":
        url_method = "rules"
    um = get_url_model() if url_method != "rules" else None
    res = analyze_urls(raw_urls, url_method, um)
    items = enrich_url_items(res, include_features=True)
    return JSONResponse({
        "method": url_method,
        "total": len(items),
        "high": sum(1 for x in items if x["score"] >= 0.6),
        "medium": sum(1 for x in items if 0.3 <= x["score"] < 0.6),
        "low": sum(1 for x in items if x["score"] < 0.3),
        "items": items,
    })


async def route_batch(request: Request):
    ctype = request.headers.get("content-type", "")
    rows: list[dict[str, Any]] = []
    if "application/json" in ctype:
        data = await request.json()
        preset = str(data.get("preset", "samples"))
        model_key = str(data.get("model_key", "phobert"))
        use_url = bool(data.get("use_url", True))
        url_method = str(data.get("url_method", "combined"))
        url_weight = float(data.get("url_weight", 0.30))
        threshold = float(data.get("threshold", 0.50))

        preset_map = {
            "samples": (SAMPLES_DIR / "mau_hang_loat.csv", 0),
            "val200": (DATA_DIR / "val.csv", 200),
            "test_all": (DATA_DIR / "test.csv", 0),
        }
        if preset not in preset_map:
            return JSONResponse({"error": "Preset không hợp lệ."}, status_code=400)
        path, limit = preset_map[preset]
        if not path.exists():
            return JSONResponse({"error": f"Không tìm thấy tệp {path.name}."}, status_code=404)
        df = pd.read_csv(path).fillna("")
        if limit and len(df) > limit:
            df = df.sample(limit, random_state=42).reset_index(drop=True)
        for i, r in df.iterrows():
            rows.append({
                "name": f"{preset}#{i + 1}",
                "subject": str(r.get("subject", "")),
                "body": str(r.get("body", "")),
                "label": str(r["label"]) if "label" in df.columns and str(r["label"]) in LABELS else None,
                "category": str(r.get("category", "")),
            })
    else:
        form = await request.form()
        model_key = str(form.get("model_key", "phobert"))
        use_url = str(form.get("use_url", "true")).lower() == "true"
        url_method = str(form.get("url_method", "combined"))
        url_weight = float(form.get("url_weight", "0.30"))
        threshold = float(form.get("threshold", "0.50"))
        uploads = form.getlist("files")
        if not uploads:
            return JSONResponse({"error": "Chưa chọn tệp để quét hàng loạt."}, status_code=400)
        if len(uploads) == 1 and (getattr(uploads[0], "filename", "") or "").lower().endswith(".csv"):
            raw = await uploads[0].read()
            df = pd.read_csv(io.BytesIO(raw)).fillna("")
            cols = list(df.columns)
            body_col = next((c for c in ("body", "text", "content", "noi_dung") if c in cols), cols[0])
            subj_col = "subject" if "subject" in cols else None
            for i, r in df.iterrows():
                rows.append({
                    "name": f"dòng {i + 1}",
                    "subject": str(r[subj_col]) if subj_col else "",
                    "body": str(r[body_col]),
                    "label": str(r["label"]) if "label" in cols and str(r["label"]) in LABELS else None,
                    "category": str(r["category"]) if "category" in cols else "",
                })
        else:
            for up in uploads:
                raw = await up.read()
                fname = getattr(up, "filename", "email.eml") or "email.eml"
                p = parse_email_bytes(fname, raw)
                rows.append({
                    "name": fname,
                    "subject": p["subject"],
                    "body": p["body"],
                    "label": None,
                    "category": "",
                })

    avail = available_models(MODELS_DIR)
    if model_key not in avail or not avail[model_key][1]:
        return JSONResponse({"error": f"Mô hình '{model_key}' chưa sẵn sàng."}, status_code=400)

    t0 = time.time()
    model = get_model(model_key)
    labels = list(model.labels)
    texts = [build_text(r["subject"], r["body"]) for r in rows]
    probs = np.zeros((len(rows), len(labels)))
    batch_sz = 32
    for b in range(0, len(rows), batch_sz):
        probs[b:b + batch_sz] = model.predict_proba([mask_text(t) for t in texts[b:b + batch_sz]])

    um = get_url_model() if (url_method != "rules" and url_method != "off") else None
    pi = labels.index("phishing")
    items = []
    counts = {l: 0 for l in LABELS}
    y_true, y_pred = [], []
    fn_rows, fp_rows, all_err_rows = [], [], []

    for i, (r, t) in enumerate(zip(rows, texts)):
        urls = extract_urls(t)
        ur = analyze_urls(urls, "rules" if url_method == "off" else url_method, um)
        us = max((u["score"] for u in ur), default=0.0)
        fp = fuse_url(probs[i], us, url_weight, labels) if (use_url and urls and url_method != "off") else probs[i]
        k = pi if float(fp[pi]) >= threshold else int(np.argmax(fp))
        pred = labels[k]
        counts[pred] = counts.get(pred, 0) + 1
        row_obj = {
            "name": r["name"],
            "category": r["category"] or "—",
            "preview": (r["subject"] or t)[:75],
            "pred": pred,
            "true": r["label"],
            "p_ham": round(float(fp[labels.index("ham")]), 3),
            "p_spam": round(float(fp[labels.index("spam")]), 3),
            "p_phishing": round(float(fp[pi]), 3),
            "url_count": len(urls),
            "url_score": round(float(us), 2),
            "cues": "; ".join(c[0] for c in find_cues(t)[:2]),
            "excerpt": t[:240],
        }
        items.append(row_obj)
        if r["label"] in LABELS:
            y_true.append(r["label"])
            y_pred.append(pred)
            if r["label"] != pred:
                all_err_rows.append(row_obj)
                if r["label"] == "phishing" and pred != "phishing":
                    fn_rows.append(row_obj)
                if r["label"] == "ham" and pred == "phishing":
                    fp_rows.append(row_obj)

    qa = None
    if y_true:
        m = compute_metrics(y_true, y_pred)
        qa = {
            "n": m["n"],
            "accuracy": m["accuracy"],
            "macro_f1": m["macro_f1"],
            "fpr_ham_as_phishing": m["fpr_ham_as_phishing"],
            "per_class": m["per_class"],
            "confusion": m["confusion"],
            "labels": m["labels"],
            "fn": fn_rows,
            "fp": fp_rows,
            "all_errors": all_err_rows,
        }

    return JSONResponse({
        "model": model.name,
        "elapsed_sec": round(time.time() - t0, 2),
        "total": len(items),
        "counts": counts,
        "items": items,
        "qa": qa,
    })


async def route_adversarial(request: Request):
    data = await request.json()
    txt = str(data.get("text", "") or "").strip()
    if not txt:
        return JSONResponse({"error": "Hãy nhập nội dung email gốc."}, status_code=400)
    model_key = str(data.get("model_key", "phobert"))
    run_all = bool(data.get("run_all", True))
    compare_defense = bool(data.get("defense", True))

    avail = available_models(MODELS_DIR)
    keys = [k for k, (_, ok) in avail.items() if ok] if run_all else ([model_key] if avail.get(model_key, (None, False))[1] else [])
    if not keys:
        return JSONResponse({"error": "Chưa có mô hình nào được huấn luyện."}, status_code=400)

    variants = [{"code": "clean", "name": "Gốc (Clean)", "text": txt}] + [
        {"code": p, "name": PERTURBATION_VI[p], "text": perturb(txt, p)}
        for p in PERTURBATIONS
    ]
    defended_texts = []
    for v in variants:
        norm_t, steps = normalize_adversarial(v["text"])
        v["normalized"] = norm_t
        v["defense_steps"] = steps
        defended_texts.append(norm_t)

    masked_raw = [mask_text(v["text"]) for v in variants]
    masked_def = [mask_text(t) for t in defended_texts]

    rows = []
    bypassed = 0
    bypassed_def = 0
    recovered = 0
    total_attacks = 0

    for k in keys:
        m = get_model(k)
        pi = list(m.labels).index("phishing")
        probs = m.predict_proba(masked_raw)
        probs_def = m.predict_proba(masked_def) if compare_defense else None
        base_pred = m.labels[int(np.argmax(probs[0]))]
        base_p = float(probs[0, pi])
        for idx, v in enumerate(variants):
            pred = m.labels[int(np.argmax(probs[idx]))]
            p_phish = float(probs[idx, pi])
            pred_d = m.labels[int(np.argmax(probs_def[idx]))] if probs_def is not None else pred
            p_phish_d = float(probs_def[idx, pi]) if probs_def is not None else p_phish
            if idx == 0:
                status = "baseline"
                status_d = "baseline"
            else:
                total_attacks += 1
                if pred == base_pred:
                    status = "robust"
                else:
                    status = "bypassed"
                    bypassed += 1
                if pred_d == base_pred:
                    status_d = "robust"
                    if status == "bypassed":
                        recovered += 1
                else:
                    status_d = "bypassed"
                    bypassed_def += 1
            rows.append({
                "model_key": k,
                "model": MODEL_DISPLAY[k],
                "code": v["code"],
                "technique": v["name"],
                "pred": pred,
                "pred_vi": LABEL_VI[pred],
                "p_phishing": round(p_phish, 4),
                "delta": round(p_phish - base_p, 4),
                "status": status,
                "pred_def": pred_d,
                "pred_def_vi": LABEL_VI[pred_d],
                "p_phishing_def": round(p_phish_d, 4),
                "status_def": status_d,
                "defense_steps": v["defense_steps"],
            })

    return JSONResponse({
        "models_tested": len(keys),
        "total_attacks": total_attacks,
        "robust_count": total_attacks - bypassed,
        "bypassed_count": bypassed,
        "compare_defense": compare_defense,
        "robust_def_count": total_attacks - bypassed_def,
        "bypassed_def_count": bypassed_def,
        "recovered_count": recovered,
        "rows": rows,
        "variants": variants,
    })


routes = [
    Route("/", route_index, methods=["GET"]),
    Route("/api/health", route_health, methods=["GET"]),
    Route("/api/bootstrap", route_bootstrap, methods=["GET"]),
    Route("/api/parse-file", route_parse_file, methods=["POST"]),
    Route("/api/analyze", route_analyze, methods=["POST"]),
    Route("/api/analyze-urls", route_analyze_urls, methods=["POST"]),
    Route("/api/batch", route_batch, methods=["POST"]),
    Route("/api/adversarial", route_adversarial, methods=["POST"]),
]
if WEB_DIR.exists():
    routes.append(Mount("/static", app=StaticFiles(directory=str(WEB_DIR)), name="static"))
if ASSETS_DIR.exists():
    routes.append(Mount("/assets", app=StaticFiles(directory=str(ASSETS_DIR)), name="assets"))

app = Starlette(debug=False, routes=routes)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
