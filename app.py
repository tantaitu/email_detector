"""SOC Shield · Ứng dụng phát hiện Email & URL lừa đảo tiếng Việt bằng NLP.
Giao diện SOC tràn viền hỗ trợ chuyển đổi Chế độ Tối (Dark) & Chế độ Sáng (Light),
tích hợp logo Header/Footer và chuẩn ngữ nghĩa HTML5 / WCAG.
Chạy:  python -m streamlit run app.py
"""
from __future__ import annotations

import base64
import html as htmllib
import json
import re
import time
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from core.common import (
    LABEL_VI,
    LABELS,
    PERTURBATION_VI,
    PERTURBATIONS,
    URL_RE,
    assess_threat,
    build_text,
    extract_iocs,
    find_cues,
    mask_text,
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
ASSETS_DIR = ROOT / "assets"

st.set_page_config(
    page_title="SOC Shield · Phát hiện Email & URL Lừa đảo Tiếng Việt",
    page_icon=str(ASSETS_DIR / "logo-footer.png") if (ASSETS_DIR / "logo-footer.png").exists() else "🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------------------------------------------------------------------ Mẫu kiểm thử SOC
SAMPLES = {
    "🔴 Phishing · Giả ngân hàng VCB": (
        "[Vietcombank] Cảnh báo tài khoản bị tạm khóa",
        "Kính gửi Quý khách, hệ thống phát hiện đăng nhập bất thường vào tài khoản của bạn. "
        "Để tránh bị khóa vĩnh viễn trong vòng 24 giờ, vui lòng xác thực thông tin và nhập mã OTP tại "
        "https://vietcombank-xacthuc.top/login ngay lập tức.",
    ),
    "🔴 Phishing · BEC (không URL)": (
        "Khẩn cấp: Chuyển khoản thanh toán hợp đồng đối tác",
        "Chào em, anh đang họp với khách hàng ngoài văn phòng nên không tiện nghe điện thoại. "
        "Em chuyển khoản gấp 185.000.000 VNĐ sang tài khoản mới của đối tác trước 15h hôm nay để giữ tiến độ. "
        "Giữ bí mật đừng nói với ai cho tới khi ký xong phụ lục. Xong nhắn lại số tham chiếu cho anh ngay.",
    ),
    "🟠 Spam · Quảng cáo khuyến mãi": (
        "SALE SỐC 70% toàn bộ sản phẩm hôm nay",
        "Chương trình khuyến mãi lớn nhất năm! Giảm đến 70% toàn bộ sản phẩm, mua 1 tặng 1, số lượng có hạn. "
        "Mua ngay tại https://sieusale-giamgia24.shop/mua-ngay hoặc gọi 0912 345 678 để nhận ưu đãi.",
    ),
    "🟢 Ham · Thư công việc nội bộ": (
        "Lịch họp dự án Alpha ngày 12/12/2026",
        "Chào anh chị, em gửi lịch họp dự án Alpha vào lúc 9h30 ngày 12/12/2026 tại phòng họp tầng 3. "
        "Tài liệu em đính kèm, anh chị xem trước giúp em. Nếu cần đổi lịch xin báo lại trước một ngày. Trân trọng.",
    ),
    "🟡 Ham khó · Biến động số dư thật": (
        "Thông báo biến động số dư tài khoản",
        "Tài khoản của bạn vừa có giao dịch ghi có 2.000.000 VNĐ vào lúc 14h20 ngày 08/12/2026. "
        "Nếu bạn không thực hiện giao dịch này hoặc cần hỗ trợ, hãy gọi tổng đài ghi ở mặt sau thẻ.",
    ),
    "🟡 Ham khó · Cảnh báo IT nội bộ": (
        "Cảnh báo email lừa đảo đang lưu hành",
        "Chào cả nhóm, gần đây có nhiều email giả mạo ngân hàng và cơ quan nhà nước gửi tới nhân viên. "
        "Nếu nhận được thư đáng ngờ, tuyệt đối đừng bấm vào liên kết và không cung cấp mã OTP hay mật khẩu. "
        "Bộ phận IT sẽ không bao giờ yêu cầu mật khẩu qua email.",
    ),
}

SAMPLE_FILES = [
    ("phishing_vcb.eml", "🔴 phishing_vcb.eml", "Phishing + Header SPF fail"),
    ("ham_cong_viec.eml", "🟢 ham_cong_viec.eml", "Email công việc hợp lệ"),
    ("spam_khuyen_mai.txt", "🟠 spam_khuyen_mai.txt", "Thư rác quảng cáo"),
]

PRESET_URLS = "\n".join([
    "https://vietcombank.com.vn.xacthuc-77.top/verify?id=91a4f8c02b",
    "https://vietc0mbank-baomat.xyz/login",
    "http://103.5.6.7:8080/momo/login.php",
    "https://xn--vietcombank-98a.online/otp",
    "https://bit.ly/nhan-thuong-vip",
    "https://www.vietcombank.com.vn/",
    "https://dichvucong.gov.vn/",
])

VERDICT_DESC = {
    "ham": "Không phát hiện dấu hiệu lừa đảo hay thư rác đáng kể từ nội dung phân tích.",
    "spam": "Thư quảng cáo / tiếp thị hàng loạt. Có thể chuyển vào mục Spam và hạn chế bấm liên kết.",
    "phishing": "Nguy cơ lừa đảo chiếm đoạt tài khoản hoặc tài sản cao. Tuyệt đối không bấm liên kết hay cung cấp OTP/mật khẩu.",
}
LABEL_SHORT = {"ham": "Hợp lệ", "spam": "Thư rác", "phishing": "Lừa đảo"}


def is_light_mode() -> bool:
    return st.session_state.get("ui_theme_mode", "dark") == "light"


def toggle_theme_mode():
    st.session_state["ui_theme_mode"] = "dark" if is_light_mode() else "light"


def label_colors(light: bool | None = None) -> dict[str, str]:
    lt = is_light_mode() if light is None else light
    if lt:
        return {"ham": "#059669", "spam": "#d97706", "phishing": "#dc2626"}
    return {"ham": "#10b981", "spam": "#f59e0b", "phishing": "#f43f5e"}


def model_palette(light: bool | None = None) -> dict[str, str]:
    lt = is_light_mode() if light is None else light
    if lt:
        return {
            "PhoBERT (fine-tuned)": "#0284c7",
            "Logistic Regression (TF-IDF)": "#4f46e5",
            "Naive Bayes (TF-IDF)": "#d97706",
        }
    return {
        "PhoBERT (fine-tuned)": "#22d3ee",
        "Logistic Regression (TF-IDF)": "#818cf8",
        "Naive Bayes (TF-IDF)": "#f59e0b",
    }


def accent_color(light: bool | None = None) -> str:
    return "#0284c7" if (is_light_mode() if light is None else light) else "#22d3ee"


# ------------------------------------------------------------------ Dual-Theme CSS (Dark Obsidian & Crisp Daylight)
BASE_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600;700&display=swap');

:root {
  --gutter: clamp(24px, 3vw, 48px);
  --radius-sm: 10px;
  --radius-md: 14px;
  --radius-lg: 18px;
}

html, body, [class*="css"] {
  font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
  -webkit-font-smoothing: antialiased;
}

.stApp {
  background: var(--app-bg);
  color: var(--text-primary);
  overflow-x: hidden;
}

.stMainBlockContainer,
.block-container {
  max-width: 100% !important;
  width: 100% !important;
  padding: 0 var(--gutter) 0 var(--gutter) !important;
  margin: 0 !important;
}

.full-bleed {
  margin-inline: calc(-1 * var(--gutter));
  padding-inline: var(--gutter);
}

footer[data-testid="stFooter"],
footer.st-emotion-cache-1lsmgbg,
[data-testid="stToolbarActions"],
[data-testid="stAppDeployButton"],
[data-testid="stMainMenu"],
[data-testid="stHeaderActionElements"],
a.header-anchor {
  display: none !important;
}
header[data-testid="stHeader"],
[data-testid="stToolbar"] {
  background: transparent !important;
  height: auto !important;
  min-height: 0 !important;
  pointer-events: none !important;
  overflow: visible !important;
  z-index: 1000 !important;
}
[data-testid="stExpandSidebarButton"],
[data-testid="stSidebarCollapsedControl"],
[data-testid="collapsedControl"] {
  pointer-events: auto !important;
  visibility: visible !important;
  display: inline-flex !important;
  align-items: center !important;
  justify-content: center !important;
  position: fixed !important;
  top: 14px !important;
  left: 14px !important;
  width: 38px !important;
  height: 38px !important;
  z-index: 1001 !important;
  background: var(--bg-surface) !important;
  border: 1px solid var(--border-accent) !important;
  border-radius: 10px !important;
  color: var(--accent) !important;
  box-shadow: 0 6px 18px var(--hover-shadow) !important;
  padding: 0 !important;
  transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease !important;
}
[data-testid="stExpandSidebarButton"]:hover,
[data-testid="stSidebarCollapsedControl"]:hover,
[data-testid="collapsedControl"]:hover {
  transform: scale(1.08) !important;
  border-color: var(--accent) !important;
  box-shadow: 0 8px 22px var(--glow-accent) !important;
}
[data-testid="stExpandSidebarButton"] span,
[data-testid="stExpandSidebarButton"] svg,
[data-testid="stSidebarCollapsedControl"] svg,
[data-testid="collapsedControl"] svg {
  color: var(--accent) !important;
  fill: var(--accent) !important;
}

.sr-only {
  position: absolute;
  width: 1px;
  height: 1px;
  padding: 0;
  margin: -1px;
  overflow: hidden;
  clip: rect(0, 0, 0, 0);
  white-space: nowrap;
  border: 0;
}
*:focus-visible {
  outline: 2px solid var(--accent) !important;
  outline-offset: 2px !important;
}

::-webkit-scrollbar { width: 7px; height: 7px; }
::-webkit-scrollbar-track { background: var(--bg-canvas); }
::-webkit-scrollbar-thumb { background: var(--border-strong); border-radius: 99px; }
::-webkit-scrollbar-thumb:hover { background: var(--accent); }

@keyframes fadeIn {
  from { opacity: 0; transform: translateY(8px); }
  to { opacity: 1; transform: translateY(0); }
}
@keyframes pulseEmerald {
  0%, 100% { box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.55); }
  55% { box-shadow: 0 0 0 6px rgba(16, 185, 129, 0); }
}
@keyframes pulseCrimson {
  0%, 100% { box-shadow: 0 0 0 0 rgba(244, 63, 94, 0.26), 0 12px 30px rgba(244, 63, 94, 0.12); }
  50% { box-shadow: 0 0 0 5px rgba(244, 63, 94, 0.04), 0 14px 36px rgba(244, 63, 94, 0.22); }
}

/* Sidebar */
[data-testid="stSidebar"] {
  background: var(--sb-bg) !important;
  border-right: 1px solid var(--border) !important;
}
[data-testid="stSidebar"] .block-container {
  padding: 1.25rem 1.15rem 2rem 1.15rem !important;
}
.sb-brand {
  display: flex;
  align-items: center;
  gap: 12px;
  padding: 2px 2px 15px 2px;
  margin-bottom: 12px;
  border-bottom: 1px solid var(--border);
}
.sb-logo {
  margin: 0;
  width: 40px;
  height: 40px;
  border-radius: 11px;
  overflow: hidden;
  background: var(--logo-tile-bg);
  border: 1px solid var(--logo-tile-border);
  display: flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
}
.sb-logo img { width: 34px; height: 34px; object-fit: contain; display: block; }
.sb-brand-title { font-size: 0.98rem; font-weight: 800; color: var(--text-primary); letter-spacing: -0.02em; line-height: 1.15; }
.sb-brand-sub { font-size: 0.72rem; color: var(--text-muted); font-weight: 500; }
.sb-sec {
  margin: 16px 0 7px 0;
  font-size: 0.68rem;
  font-weight: 700;
  letter-spacing: 0.11em;
  text-transform: uppercase;
  color: var(--accent);
  display: flex;
  align-items: center;
  gap: 7px;
}
.sb-sec::after {
  content: "";
  flex: 1;
  height: 1px;
  background: linear-gradient(90deg, var(--border-accent), transparent);
}
.sb-metric-card {
  background: var(--bg-surface);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 12px 14px;
  margin: 8px 0 4px 0;
}
.sb-metric-row {
  display: flex;
  justify-content: space-between;
  align-items: center;
  font-size: 0.79rem;
  color: var(--text-secondary);
  padding: 3.5px 0;
  font-variant-numeric: tabular-nums;
}
.sb-metric-row b { font-family: 'JetBrains Mono', monospace; font-size: 0.8rem; }
.sb-badge {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 4px 10px;
  border-radius: 999px;
  font-size: 0.72rem;
  font-weight: 700;
  margin-top: 3px;
  border: 1px solid;
}
.sb-runtime {
  margin-top: 18px;
  padding: 12px 14px;
  border-radius: 12px;
  background: var(--bg-inset);
  border: 1px solid var(--border);
  font-size: 0.75rem;
  color: var(--text-muted);
  line-height: 1.6;
}
.sb-runtime b { color: var(--text-primary); font-family: 'JetBrains Mono', monospace; }

/* Full-Bleed Semantic Command Header */
.cmd-header {
  position: relative;
  overflow: hidden;
  padding-top: 24px;
  padding-bottom: 24px;
  padding-left: max(var(--gutter), 62px);
  margin-bottom: 22px;
  background: var(--header-bg);
  border-bottom: 1px solid var(--border-strong);
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 24px;
  flex-wrap: wrap;
  animation: fadeIn 0.3s ease-out;
}
.cmd-header::before {
  content: "";
  position: absolute;
  top: 0;
  left: 0;
  right: 0;
  height: 2.5px;
  background: linear-gradient(90deg, transparent 0%, var(--accent) 28%, #3b82f6 68%, transparent 100%);
  opacity: 0.9;
}
.cmd-left { display: flex; align-items: center; gap: 18px; min-width: 280px; flex: 1; }
.cmd-emblem {
  margin: 0;
  width: 56px;
  height: 56px;
  border-radius: 15px;
  background: var(--logo-tile-bg);
  border: 1px solid var(--logo-tile-border);
  box-shadow: var(--logo-tile-shadow);
  display: flex;
  align-items: center;
  justify-content: center;
  overflow: hidden;
  flex-shrink: 0;
}
.cmd-emblem img { width: 48px; height: 48px; object-fit: contain; display: block; }
.cmd-eyebrow {
  font-size: 0.7rem;
  font-weight: 700;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  color: var(--accent);
  margin-bottom: 4px;
}
.cmd-header h1 {
  margin: 0;
  font-size: clamp(1.42rem, 2.0vw, 1.82rem);
  font-weight: 800;
  letter-spacing: -0.025em;
  color: var(--text-primary);
  line-height: 1.18;
}
.cmd-desc {
  margin: 5px 0 0 0;
  font-size: 0.89rem;
  color: var(--text-muted);
  line-height: 1.5;
  max-width: 740px;
}
.cmd-desc strong { color: var(--text-primary); }
.status-cluster {
  list-style: none;
  margin: 0;
  padding: 0;
  display: flex;
  gap: 8px;
  flex-wrap: wrap;
  justify-content: flex-end;
}
.status-pill {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 5px 12px;
  border-radius: 999px;
  font-size: 0.75rem;
  font-weight: 600;
  color: var(--text-secondary);
  background: var(--pill-bg);
  border: 1px solid var(--border);
  font-variant-numeric: tabular-nums;
}
.status-pill .dot {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: var(--emerald);
  animation: pulseEmerald 2.4s infinite;
}
.status-pill.off { opacity: 0.6; border-color: rgba(245, 158, 11, 0.35); }
.status-pill.off .dot { background: var(--amber); animation: none; }
.status-pill.counter {
  border-color: var(--border-accent);
  color: var(--accent-ink);
  background: var(--accent-soft);
  font-family: 'JetBrains Mono', monospace;
}

/* Segmented Pill Tabs */
.stTabs [data-baseweb="tab-list"] {
  gap: 6px;
  background: var(--tab-bar-bg);
  border: 1px solid var(--border);
  border-radius: 14px;
  padding: 6px;
  margin-bottom: 20px;
  overflow-x: auto;
}
.stTabs [data-baseweb="tab"] {
  padding: 10px 18px;
  border-radius: 10px;
  font-weight: 600;
  font-size: 0.87rem;
  color: var(--text-muted);
  border: 1px solid transparent;
  transition: all 0.18s ease;
  white-space: nowrap;
}
.stTabs [data-baseweb="tab"]:hover {
  color: var(--text-primary);
  background: var(--tab-hover-bg);
}
.stTabs [data-baseweb="tab"][aria-selected="true"] {
  color: var(--tab-active-fg);
  background: var(--tab-active-bg);
  border-color: var(--border-accent);
  box-shadow: var(--tab-active-shadow);
}
.stTabs [data-baseweb="tab-highlight"],
.stTabs [data-baseweb="tab-border"] {
  display: none !important;
}

/* Buttons & Form Inputs */
div[data-testid="stBaseButton-secondary"] button,
.stButton > button {
  border-radius: 10px;
  font-weight: 600;
  font-size: 0.84rem;
  border: 1px solid var(--border-strong);
  background: var(--btn-sec-bg);
  color: var(--text-secondary);
  transition: all 0.18s ease;
  padding-top: 0.48rem;
  padding-bottom: 0.48rem;
}
div[data-testid="stBaseButton-secondary"] button:hover,
.stButton > button:hover {
  border-color: var(--border-accent);
  background: var(--btn-sec-hover);
  color: var(--text-primary);
  transform: translateY(-1px);
  box-shadow: var(--btn-hover-shadow);
}
button[kind="primary"],
div[data-testid="stBaseButton-primary"] button,
.stButton > button[kind="primary"] {
  background: var(--btn-pri-bg) !important;
  border: 1px solid var(--btn-pri-border) !important;
  color: #ffffff !important;
  font-weight: 700 !important;
  padding: 0.58rem 1.5rem !important;
  box-shadow: var(--btn-pri-shadow);
}
button[kind="primary"]:hover,
div[data-testid="stBaseButton-primary"] button:hover {
  filter: brightness(1.08);
  transform: translateY(-1px);
}

[data-testid="stVerticalBlockBorderWrapper"] {
  border-radius: 16px !important;
  border-color: var(--border) !important;
  background: var(--panel-bg) !important;
  padding: 6px !important;
}
textarea, input[type="text"] {
  border-radius: 10px !important;
  background-color: var(--input-bg) !important;
  border-color: var(--border-strong) !important;
  color: var(--text-primary) !important;
}
textarea:focus, input[type="text"]:focus {
  border-color: var(--accent) !important;
  box-shadow: 0 0 0 2px var(--accent-soft) !important;
}
[data-testid="stFileUploaderDropzone"] {
  background: var(--bg-inset) !important;
  border: 1.5px dashed var(--border-strong) !important;
  border-radius: 14px !important;
}
[data-testid="stFileUploaderDropzone"]:hover {
  border-color: var(--accent) !important;
}

/* Semantic Section Headers (h2) */
.sec-head {
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  gap: 14px;
  margin: 28px 0 14px 0;
  padding-bottom: 10px;
  border-bottom: 1px solid var(--border);
}
.sec-head h2 {
  margin: 0;
  display: flex;
  align-items: center;
  gap: 10px;
  font-size: 1.06rem;
  font-weight: 700;
  color: var(--text-primary);
  letter-spacing: -0.015em;
}
.sec-bar {
  width: 3.5px;
  height: 18px;
  border-radius: 99px;
  background: linear-gradient(180deg, var(--accent), #3b82f6);
  display: inline-block;
}
.sec-sub { font-size: 0.76rem; color: var(--text-muted); font-family: 'JetBrains Mono', monospace; }

/* Cards & Articles */
.card {
  border: 1px solid var(--border);
  border-radius: var(--radius-md);
  padding: 20px 24px;
  background: var(--bg-surface);
  transition: border-color 0.2s ease;
  animation: fadeIn 0.3s ease-out;
}
.card:hover { border-color: var(--border-strong); }
.card h3,
.card-label {
  margin: 0 0 12px 0;
  font-size: 0.72rem;
  font-weight: 700;
  letter-spacing: 0.1em;
  text-transform: uppercase;
  color: var(--accent);
  display: flex;
  align-items: center;
  justify-content: space-between;
}

.cfg-pill {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  padding: 6px 13px;
  border-radius: 10px;
  background: var(--bg-inset);
  border: 1px solid var(--border);
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.75rem;
  color: var(--text-muted);
  float: right;
  margin-top: 4px;
}
.cfg-pill b { color: var(--accent-ink); }

/* Verdict Hero Article */
.verdict-card {
  display: flex;
  align-items: center;
  gap: 28px;
  border-radius: var(--radius-lg);
  padding: 24px 28px;
  border: 1.5px solid;
  margin: 14px 0 20px 0;
  animation: fadeIn 0.35s ease-out;
  flex-wrap: wrap;
}
.verdict-card.critical {
  animation: fadeIn 0.35s ease-out, pulseCrimson 2.8s ease-in-out infinite;
}
.gauge-box { width: 112px; height: 112px; flex: 0 0 112px; position: relative; }
.gauge-center {
  position: absolute;
  inset: 0;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  font-variant-numeric: tabular-nums;
}
.gauge-pct { font-size: 1.52rem; font-weight: 800; line-height: 1.05; letter-spacing: -0.02em; }
.gauge-lbl { font-size: 0.62rem; font-weight: 700; letter-spacing: 0.09em; text-transform: uppercase; color: var(--text-muted); margin-top: 3px; }
.sev-tag {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 3px 11px;
  border-radius: 999px;
  font-size: 0.69rem;
  font-weight: 800;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: #ffffff;
  margin-bottom: 8px;
}
.verdict-card h3 { margin: 0; font-size: 1.62rem; font-weight: 800; letter-spacing: -0.02em; line-height: 1.18; }
.verdict-desc { margin: 6px 0 0 0; font-size: 0.94rem; color: var(--text-secondary); line-height: 1.55; max-width: 820px; }
.telemetry-dl { display: flex; flex-wrap: wrap; gap: 8px; margin: 14px 0 0 0; }
.tele-chip {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.73rem;
  color: var(--text-secondary);
  background: var(--bg-inset);
  border: 1px solid var(--border);
  padding: 4px 10px;
  border-radius: 8px;
}
.tele-chip dt { color: var(--text-muted); font-weight: 600; }
.tele-chip dd { margin: 0; color: var(--text-primary); font-weight: 700; }

/* Probability Bars */
.pbar { margin: 13px 0; }
.pbar-head { display: flex; justify-content: space-between; align-items: baseline; font-size: 0.87rem; margin-bottom: 6px; color: var(--text-secondary); }
.pbar-val { font-family: 'JetBrains Mono', monospace; font-weight: 700; font-size: 0.87rem; font-variant-numeric: tabular-nums; }
.pbar-track { background: var(--track-bg); border-radius: 999px; height: 9px; overflow: hidden; }
.pbar-fill { height: 9px; border-radius: 999px; transition: width 0.5s cubic-bezier(0.22, 1, 0.36, 1); }

/* Action Step List */
.action-ol { list-style: none; margin: 0; padding: 0; display: grid; gap: 8px; }
.action-ol li {
  display: flex;
  align-items: flex-start;
  gap: 11px;
  padding: 9px 12px;
  border-radius: 10px;
  background: var(--bg-inset);
  border: 1px solid var(--border);
  font-size: 0.87rem;
  color: var(--text-secondary);
  line-height: 1.5;
}
.action-num {
  width: 22px;
  height: 22px;
  border-radius: 7px;
  flex-shrink: 0;
  display: flex;
  align-items: center;
  justify-content: center;
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.72rem;
  font-weight: 700;
}

/* Consensus Grid */
.cons-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(250px, 1fr)); gap: 14px; margin-top: 10px; }
.cons-card { border-radius: 14px; padding: 16px 18px; background: var(--bg-surface); border: 1px solid var(--border); }
.cons-top { display: flex; justify-content: space-between; align-items: center; gap: 8px; margin-bottom: 10px; }
.cons-top h4 { margin: 0; font-size: 0.88rem; font-weight: 700; color: var(--text-primary); }
.cons-ms { font-family: 'JetBrains Mono', monospace; font-size: 0.72rem; color: var(--text-muted); }
.cons-verdict { display: inline-block; padding: 3px 11px; border-radius: 999px; font-size: 0.75rem; font-weight: 700; margin-bottom: 11px; border: 1px solid; }
.cons-mini-row { display: flex; justify-content: space-between; font-size: 0.76rem; color: var(--text-muted); margin: 5px 0 3px 0; font-variant-numeric: tabular-nums; }
.cons-mini-track { height: 5px; background: var(--track-bg); border-radius: 99px; overflow: hidden; }
.cons-mini-fill { height: 5px; border-radius: 99px; }

/* XAI Highlight Box & Chips */
.hl-text { line-height: 2.1; font-size: 0.96rem; white-space: pre-wrap; color: var(--text-primary); padding: 4px 2px; }
.hl-legend {
  display: flex;
  gap: 18px;
  flex-wrap: wrap;
  font-size: 0.76rem;
  color: var(--text-muted);
  margin-top: 14px;
  padding-top: 11px;
  border-top: 1px solid var(--border);
}
.hl-legend i { display: inline-block; width: 11px; height: 11px; border-radius: 3px; margin-right: 6px; vertical-align: -1px; }
.wchip {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  margin: 4px 6px 4px 0;
  padding: 4px 12px;
  border-radius: 999px;
  font-size: 0.82rem;
  font-weight: 600;
  border: 1px solid;
}
.wchip b { font-weight: 700; font-size: 0.73rem; font-family: 'JetBrains Mono', monospace; opacity: 0.9; }

/* URL Inspection Cards */
.url-card {
  border: 1px solid var(--border);
  border-left: 3.5px solid;
  border-radius: 14px;
  padding: 16px 20px;
  margin: 12px 0;
  background: var(--bg-surface);
  transition: border-color 0.18s ease, transform 0.18s ease;
}
.url-card:hover { border-color: var(--border-strong); transform: translateX(2px); }
.url-head { display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 8px; margin-bottom: 8px; }
.url-code {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.83rem;
  word-break: break-all;
  color: var(--code-fg);
  background: var(--bg-inset);
  border: 1px solid var(--border);
  padding: 7px 12px;
  border-radius: 8px;
  display: block;
  margin: 7px 0 9px 0;
}
.url-meter { height: 5px; border-radius: 99px; background: var(--track-bg); overflow: hidden; margin: 6px 0 11px 0; }
.url-meter-fill { height: 5px; border-radius: 99px; }
.url-flags { margin: 0; padding-left: 1.2rem; font-size: 0.86rem; color: var(--text-secondary); line-height: 1.58; }

/* Pill, Cue & Auth Cards */
.pill {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 3px 11px;
  border-radius: 999px;
  font-size: 0.72rem;
  font-weight: 700;
  color: #fff;
  letter-spacing: 0.03em;
  font-variant-numeric: tabular-nums;
}
.cue-card {
  display: flex;
  gap: 13px;
  align-items: flex-start;
  margin: 9px 0;
  padding: 14px 16px;
  border-radius: 13px;
  background: var(--bg-surface);
  border: 1px solid var(--border);
}
.cue-tag {
  flex: 0 0 auto;
  font-size: 0.68rem;
  font-weight: 800;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  padding: 3px 10px;
  border-radius: 999px;
  color: #fff;
  margin-top: 2px;
}
.cue-snip {
  display: inline-block;
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.78rem;
  background: var(--bg-inset);
  border: 1px solid var(--border);
  color: var(--code-fg);
  padding: 2px 8px;
  border-radius: 6px;
  margin: 5px 5px 0 0;
}
.auth-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; margin: 6px 0 14px 0; }
.auth-card { border-radius: 12px; padding: 13px 16px; border: 1px solid; display: flex; align-items: center; justify-content: space-between; }
.auth-proto { font-size: 0.73rem; font-weight: 700; letter-spacing: 0.09em; color: var(--text-muted); }
.auth-val { font-family: 'JetBrains Mono', monospace; font-size: 0.85rem; font-weight: 700; }

/* KPI Grid */
.kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr)); gap: 14px; margin: 10px 0 18px 0; }
.kpi {
  position: relative;
  border: 1px solid var(--border);
  border-radius: 14px;
  padding: 17px 19px;
  background: var(--bg-surface);
  transition: transform 0.18s ease, border-color 0.18s ease;
  animation: fadeIn 0.3s ease-out;
  overflow: hidden;
}
.kpi:hover { transform: translateY(-2px); border-color: var(--border-accent); }
.kpi-accent { position: absolute; top: 0; left: 0; right: 0; height: 2.5px; }
.kpi .l { font-size: 0.7rem; letter-spacing: 0.09em; text-transform: uppercase; color: var(--text-muted); font-weight: 700; }
.kpi .v { font-size: 1.72rem; font-weight: 800; line-height: 1.2; margin-top: 6px; color: var(--text-primary); font-variant-numeric: tabular-nums; letter-spacing: -0.02em; }
.kpi .s { font-size: 0.76rem; color: var(--text-muted); margin-top: 3px; }

/* Model Leaderboard Cards */
.model-card {
  position: relative;
  border: 1px solid var(--border);
  border-radius: 16px;
  padding: 20px 20px 16px 20px;
  background: var(--bg-surface);
  transition: border-color 0.2s ease, transform 0.2s ease;
  overflow: hidden;
}
.model-card:hover { transform: translateY(-2px); border-color: var(--border-strong); }
.model-card.best {
  border-color: var(--border-accent);
  background: var(--best-card-bg);
  box-shadow: var(--best-card-shadow);
}
.model-card.best::before {
  content: "";
  position: absolute;
  top: 0;
  left: 0;
  right: 0;
  height: 2.5px;
  background: linear-gradient(90deg, var(--accent), #3b82f6);
}
.model-card-head { display: flex; align-items: center; justify-content: space-between; gap: 8px; margin-bottom: 15px; }
.model-card-head h3 { margin: 0; font-size: 0.98rem; font-weight: 800; color: var(--text-primary); }
.best-badge {
  font-size: 0.66rem;
  font-weight: 800;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  padding: 3px 10px;
  border-radius: 999px;
  color: var(--best-badge-fg);
  background: var(--best-badge-bg);
  white-space: nowrap;
}
.model-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
.model-stat { background: var(--bg-inset); border: 1px solid var(--border); border-radius: 10px; padding: 11px 13px; }
.model-stat .sl { font-size: 0.67rem; text-transform: uppercase; letter-spacing: 0.07em; color: var(--text-muted); font-weight: 700; }
.model-stat .sv { font-size: 1.26rem; font-weight: 800; font-variant-numeric: tabular-nums; margin-top: 3px; color: var(--text-primary); }
.model-stat .ss { font-size: 0.72rem; color: var(--text-muted); margin-top: 2px; }
.model-foot {
  margin-top: 12px;
  padding-top: 10px;
  border-top: 1px solid var(--border);
  display: flex;
  justify-content: space-between;
  font-size: 0.74rem;
  color: var(--text-muted);
  font-family: 'JetBrains Mono', monospace;
}

/* Playbook Step Cards & FAQ */
.pb-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(270px, 1fr)); gap: 16px; margin: 14px 0 22px 0; }
.pb-card { border: 1px solid var(--border); border-radius: 16px; padding: 20px 22px; background: var(--bg-surface); transition: border-color 0.2s ease; }
.pb-card:hover { border-color: var(--border-accent); }
.pb-step {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 31px;
  height: 31px;
  border-radius: 9px;
  background: var(--accent-soft);
  border: 1px solid var(--border-accent);
  color: var(--accent-ink);
  font-family: 'JetBrains Mono', monospace;
  font-weight: 800;
  font-size: 0.84rem;
  margin-bottom: 12px;
}
.pb-card h3 { margin: 0 0 8px 0; font-size: 0.98rem; font-weight: 700; color: var(--text-primary); }
.pb-card p { margin: 0; font-size: 0.86rem; color: var(--text-secondary); line-height: 1.6; }

.faq-list details {
  background: var(--bg-surface);
  border: 1px solid var(--border);
  border-radius: 13px;
  padding: 15px 19px;
  margin-bottom: 10px;
}
.faq-list summary { font-weight: 700; font-size: 0.92rem; color: var(--text-primary); cursor: pointer; }
.faq-list details p { margin: 10px 0 0 0; font-size: 0.87rem; color: var(--text-secondary); line-height: 1.62; }

/* IOC Box & Empty State */
.ioc-box {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.82rem;
  background: var(--bg-inset);
  border: 1px solid var(--border);
  border-radius: 11px;
  padding: 13px 16px;
  color: var(--code-fg);
  word-break: break-all;
  line-height: 1.65;
}
.empty-state {
  text-align: center;
  padding: 40px 24px;
  color: var(--text-muted);
  border: 1px dashed var(--border-strong);
  border-radius: 15px;
  background: var(--empty-bg);
  font-size: 0.92rem;
  line-height: 1.6;
}
.empty-state b { color: var(--text-primary); }

/* Full-Bleed Semantic Footer (Adapts cleanly to both Dark & Light modes) */
.site-footer {
  margin-top: 52px;
  padding-top: 38px;
  padding-bottom: 28px;
  background: var(--footer-bg);
  border-top: 1px solid var(--footer-border);
  color: var(--footer-text);
}
.site-footer p, .site-footer span, .site-footer small, .site-footer dt, .site-footer dd, .site-footer address {
  color: var(--footer-muted);
}
.site-footer strong, .site-footer .footer-brand-name, .site-footer .footer-dl dd {
  color: var(--footer-strong);
}
.footer-grid {
  display: grid;
  grid-template-columns: 1.4fr 1fr 1.15fr;
  gap: 34px;
  padding-bottom: 28px;
  border-bottom: 1px solid var(--footer-divider);
}
@media (max-width: 900px) {
  .footer-grid { grid-template-columns: 1fr; gap: 22px; }
  .auth-grid { grid-template-columns: 1fr; }
}
.footer-brand { display: flex; align-items: center; gap: 14px; margin-bottom: 13px; }
.footer-figure {
  margin: 0;
  width: 50px;
  height: 50px;
  border-radius: 13px;
  background: var(--logo-tile-bg);
  border: 1px solid var(--logo-tile-border);
  box-shadow: var(--logo-tile-shadow);
  overflow: hidden;
  display: flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
  transition: transform 0.28s cubic-bezier(0.22, 1, 0.36, 1), box-shadow 0.28s ease;
}
.footer-figure:hover { transform: scale(1.08) rotate(-3deg); }
.footer-figure img { width: 44px; height: 44px; object-fit: contain; display: block; }
.footer-brand-name { font-size: 1.08rem; font-weight: 800; letter-spacing: -0.02em; display: block; }
.footer-brand-sub { font-size: 0.75rem; display: block; }
.site-footer h3 {
  margin: 0 0 12px 0;
  font-size: 0.72rem;
  font-weight: 700;
  letter-spacing: 0.11em;
  text-transform: uppercase;
  color: var(--accent);
}
.footer-desc { margin: 0; font-size: 0.85rem; line-height: 1.65; max-width: 440px; }
.footer-dl { margin: 0; display: grid; gap: 8px; }
.footer-dl div {
  display: flex;
  justify-content: space-between;
  gap: 12px;
  font-size: 0.82rem;
  padding-bottom: 6px;
  border-bottom: 1px solid var(--footer-divider);
}
.footer-dl dd { margin: 0; font-family: 'JetBrains Mono', monospace; font-size: 0.77rem; font-weight: 600; }
.footer-addr { font-style: normal; font-size: 0.83rem; line-height: 1.68; }
.footer-bottom {
  padding-top: 18px;
  display: flex;
  justify-content: space-between;
  align-items: center;
  flex-wrap: wrap;
  gap: 12px;
  font-size: 0.76rem;
}
.footer-badges { display: flex; gap: 8px; flex-wrap: wrap; }
.footer-badge {
  padding: 3px 10px;
  border-radius: 999px;
  border: 1px solid var(--border-strong);
  background: var(--pill-bg);
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.71rem;
  color: var(--text-secondary);
  transition: transform 0.2s ease, border-color 0.2s ease;
}
.footer-badge:hover { transform: translateY(-2px); border-color: var(--accent); }

/* ------------------------------------------------------------------ Rich Motion, Page Transitions & Interactive Hover FX */
@keyframes pageSlideIn {
  0% { opacity: 0; transform: translateY(14px) scale(0.992); filter: blur(3px); }
  100% { opacity: 1; transform: translateY(0) scale(1); filter: blur(0); }
}
@keyframes boxReveal {
  0% { opacity: 0; transform: translateY(14px) scale(0.985); }
  100% { opacity: 1; transform: translateY(0) scale(1); }
}
@keyframes barGrow {
  0% { transform: scaleX(0); opacity: 0.4; }
  100% { transform: scaleX(1); opacity: 1; }
}
@keyframes gaugeDraw {
  0% { stroke-dashoffset: 290; opacity: 0.3; }
  100% { stroke-dashoffset: 0; opacity: 1; }
}
@keyframes headerShimmer {
  0% { background-position: 0% 50%; }
  50% { background-position: 100% 50%; }
  100% { background-position: 0% 50%; }
}

/* Smooth SPA-like page transition when switching tabs */
.stTabs [data-baseweb="tab-panel"] {
  animation: pageSlideIn 0.42s cubic-bezier(0.22, 1, 0.36, 1) both;
}

/* Animated top shimmer bar on Command Header */
.cmd-header::before {
  background: linear-gradient(90deg, transparent, var(--accent), #3b82f6, #818cf8, var(--accent), transparent);
  background-size: 240% 100%;
  animation: headerShimmer 7s ease-in-out infinite;
}
.cmd-emblem {
  transition: transform 0.32s cubic-bezier(0.22, 1, 0.36, 1), box-shadow 0.32s ease, border-color 0.32s ease;
}
.cmd-emblem:hover {
  transform: scale(1.08) rotate(-4deg);
  border-color: var(--accent);
  box-shadow: 0 0 28px var(--glow-accent);
}
.sb-logo {
  transition: transform 0.28s cubic-bezier(0.22, 1, 0.36, 1);
}
.sb-logo:hover { transform: scale(1.09) rotate(-4deg); }

/* Animated SVG gauge & bars */
.gauge-arc {
  animation: gaugeDraw 0.9s cubic-bezier(0.22, 1, 0.36, 1) both;
}
.pbar-fill, .cons-mini-fill, .url-meter-fill {
  transform-origin: left center;
  animation: barGrow 0.68s cubic-bezier(0.22, 1, 0.36, 1) both;
}

/* Staggered card entrance */
.kpi, .model-card, .cons-card, .pb-card, .url-card, .cue-card, .auth-card {
  animation: boxReveal 0.42s cubic-bezier(0.22, 1, 0.36, 1) both;
}
.kpi:nth-child(2), .model-card:nth-child(2), .cons-card:nth-child(2), .pb-card:nth-child(2), .auth-card:nth-child(2) { animation-delay: 0.06s; }
.kpi:nth-child(3), .model-card:nth-child(3), .cons-card:nth-child(3), .pb-card:nth-child(3), .auth-card:nth-child(3) { animation-delay: 0.12s; }
.kpi:nth-child(4), .pb-card:nth-child(4) { animation-delay: 0.18s; }
.kpi:nth-child(5) { animation-delay: 0.24s; }

/* Diagonal sheen sweep + 3D Lift + Glow on interactive boxes */
.kpi, .model-card, .cons-card, .pb-card {
  position: relative;
  overflow: hidden;
  transition: transform 0.28s cubic-bezier(0.22, 1, 0.36, 1),
              box-shadow 0.28s cubic-bezier(0.22, 1, 0.36, 1),
              border-color 0.24s ease;
}
.kpi::after, .model-card::after, .cons-card::after, .pb-card::after {
  content: "";
  position: absolute;
  top: 0;
  left: -130%;
  width: 65%;
  height: 100%;
  background: linear-gradient(115deg, transparent 0%, var(--hover-sheen) 50%, transparent 100%);
  transform: skewX(-18deg);
  transition: left 0.65s cubic-bezier(0.22, 1, 0.36, 1);
  pointer-events: none;
}
.kpi:hover::after, .model-card:hover::after, .cons-card:hover::after, .pb-card:hover::after {
  left: 155%;
}
.kpi:hover, .model-card:hover, .cons-card:hover, .pb-card:hover {
  transform: translateY(-5px) scale(1.008);
  border-color: var(--accent);
  box-shadow: 0 14px 32px var(--hover-shadow), 0 0 0 1px var(--glow-accent);
}
.pb-step, .action-num {
  transition: transform 0.28s cubic-bezier(0.22, 1, 0.36, 1), box-shadow 0.28s ease;
}
.pb-card:hover .pb-step,
.action-ol li:hover .action-num {
  transform: scale(1.14) rotate(-5deg);
  box-shadow: 0 4px 12px var(--glow-accent);
}

/* Smooth hover lift & glow on main cards, verdict, containers & FAQ */
.card, .verdict-card, .sb-metric-card, .auth-card, .faq-list details, .empty-state,
[data-testid="stVerticalBlockBorderWrapper"] {
  transition: transform 0.26s cubic-bezier(0.22, 1, 0.36, 1),
              box-shadow 0.26s cubic-bezier(0.22, 1, 0.36, 1),
              border-color 0.24s ease;
}
.card:hover, .auth-card:hover, .sb-metric-card:hover, .faq-list details:hover {
  transform: translateY(-3px);
  border-color: var(--border-accent);
  box-shadow: 0 12px 28px var(--hover-shadow);
}
.verdict-card:hover {
  transform: translateY(-3px);
  box-shadow: 0 16px 36px var(--hover-shadow);
}
[data-testid="stVerticalBlockBorderWrapper"]:hover {
  border-color: var(--border-accent) !important;
  box-shadow: 0 10px 26px var(--hover-shadow);
}

/* Dynamic slide-right hover on URL cards, social cues, action steps */
.url-card, .cue-card, .action-ol li {
  transition: transform 0.24s cubic-bezier(0.22, 1, 0.36, 1),
              box-shadow 0.24s ease,
              border-color 0.24s ease,
              background-color 0.2s ease;
}
.url-card:hover, .cue-card:hover, .action-ol li:hover {
  transform: translateX(6px);
  border-color: var(--border-accent);
  box-shadow: 0 8px 22px var(--hover-shadow);
}

/* Interactive chips, pills, tabs, XAI marks & primary button sheen */
.status-pill, .tele-chip, .wchip, .cue-snip, .cfg-pill {
  transition: transform 0.2s cubic-bezier(0.22, 1, 0.36, 1), border-color 0.2s ease, box-shadow 0.2s ease;
}
.status-pill:hover, .tele-chip:hover, .wchip:hover, .cue-snip:hover {
  transform: translateY(-2px);
  border-color: var(--accent);
  box-shadow: 0 4px 12px var(--hover-shadow);
}
.stTabs [data-baseweb="tab"] {
  transition: transform 0.2s cubic-bezier(0.22, 1, 0.36, 1), background-color 0.2s ease, color 0.2s ease, box-shadow 0.2s ease;
}
.stTabs [data-baseweb="tab"]:hover {
  transform: translateY(-1.5px);
}
.hl-text mark {
  display: inline-block;
  transition: transform 0.18s cubic-bezier(0.22, 1, 0.36, 1), box-shadow 0.18s ease;
  cursor: default;
}
.hl-text mark:hover {
  transform: translateY(-1px) scale(1.04);
  box-shadow: 0 3px 10px var(--hover-shadow);
}
button[kind="primary"],
div[data-testid="stBaseButton-primary"] button,
.stButton > button[kind="primary"] {
  position: relative;
  overflow: hidden;
  transition: transform 0.22s cubic-bezier(0.22, 1, 0.36, 1), box-shadow 0.22s ease, filter 0.22s ease !important;
}
button[kind="primary"]:hover,
div[data-testid="stBaseButton-primary"] button:hover {
  transform: translateY(-2px) scale(1.015) !important;
  box-shadow: 0 12px 28px var(--glow-accent) !important;
}

/* Compact subtle theme button in sidebar footer */
.sb-foot-bar {
  margin-top: 16px;
  padding-top: 12px;
  border-top: 1px solid var(--border);
  display: flex;
  align-items: center;
  justify-content: space-between;
  font-size: 0.72rem;
  color: var(--text-muted);
}

@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after {
    animation-duration: 0.01ms !important;
    transition-duration: 0.01ms !important;
  }
}
"""

DARK_TOKENS = """
:root {
  --bg-canvas: #090c12;
  --app-bg:
    radial-gradient(ellipse 65% 42% at 10% -6%, rgba(34, 211, 238, 0.08), transparent 60%),
    radial-gradient(ellipse 55% 40% at 92% -4%, rgba(99, 102, 241, 0.08), transparent 60%),
    #090c12;
  --sb-bg: linear-gradient(180deg, #0c1019 0%, #090c12 100%);
  --header-bg:
    radial-gradient(ellipse 45% 120% at 88% 0%, rgba(34, 211, 238, 0.10), transparent 70%),
    linear-gradient(135deg, #0d1322 0%, #0b101b 55%, #0e1828 100%);
  --bg-surface: #0f141e;
  --panel-bg: rgba(15, 20, 30, 0.84);
  --bg-inset: #0b0f18;
  --input-bg: #0b0f18;
  --empty-bg: rgba(15, 20, 30, 0.45);
  --logo-tile-bg: #10182a;
  --logo-tile-border: rgba(34, 211, 238, 0.36);
  --logo-tile-shadow: 0 0 26px rgba(34, 211, 238, 0.14);
  --border: rgba(148, 163, 184, 0.13);
  --border-strong: rgba(148, 163, 184, 0.24);
  --border-accent: rgba(34, 211, 238, 0.44);
  --text-primary: #f1f5f9;
  --text-secondary: #cbd5e1;
  --text-muted: #94a3b8;
  --accent: #22d3ee;
  --accent-ink: #bae6fd;
  --accent-soft: rgba(34, 211, 238, 0.12);
  --glow-accent: rgba(34, 211, 238, 0.26);
  --hover-shadow: rgba(0, 0, 0, 0.42);
  --hover-sheen: rgba(255, 255, 255, 0.06);
  --code-fg: #bae6fd;
  --emerald: #10b981;
  --amber: #f59e0b;
  --rose: #f43f5e;
  --pill-bg: rgba(9, 12, 18, 0.76);
  --track-bg: rgba(148, 163, 184, 0.13);
  --tab-bar-bg: rgba(15, 20, 30, 0.86);
  --tab-hover-bg: rgba(255, 255, 255, 0.04);
  --tab-active-fg: #f8fafc;
  --tab-active-bg: linear-gradient(135deg, rgba(34, 211, 238, 0.17), rgba(59, 130, 246, 0.17));
  --tab-active-shadow: 0 2px 12px rgba(34, 211, 238, 0.12);
  --btn-sec-bg: rgba(21, 28, 42, 0.82);
  --btn-sec-hover: rgba(30, 41, 59, 0.95);
  --btn-hover-shadow: 0 6px 16px rgba(0, 0, 0, 0.28);
  --btn-pri-bg: linear-gradient(125deg, #06b6d4 0%, #2563eb 100%);
  --btn-pri-border: rgba(165, 243, 252, 0.38);
  --btn-pri-shadow: 0 8px 22px rgba(37, 99, 235, 0.30);
  --best-card-bg: linear-gradient(160deg, rgba(16, 26, 44, 0.96) 0%, rgba(15, 20, 30, 0.98) 100%);
  --best-card-shadow: 0 10px 30px rgba(34, 211, 238, 0.10);
  --best-badge-bg: linear-gradient(90deg, #22d3ee, #60a5fa);
  --best-badge-fg: #090c12;
  --footer-bg: linear-gradient(180deg, #0d1424 0%, #090e1a 100%);
  --footer-border: rgba(148, 163, 184, 0.20);
  --footer-divider: rgba(148, 163, 184, 0.14);
  --footer-text: #cbd5e1;
  --footer-muted: #94a3b8;
  --footer-strong: #f8fafc;
}
"""

LIGHT_TOKENS = """
:root {
  --bg-canvas: #f8fafc;
  --app-bg:
    radial-gradient(ellipse 65% 40% at 10% -5%, rgba(14, 165, 233, 0.08), transparent 60%),
    radial-gradient(ellipse 55% 38% at 95% -5%, rgba(99, 102, 241, 0.06), transparent 65%),
    #f8fafc;
  --sb-bg: linear-gradient(180deg, #ffffff 0%, #f8fafc 100%);
  --header-bg:
    radial-gradient(ellipse 45% 110% at 92% 0%, rgba(2, 132, 199, 0.08), transparent 68%),
    linear-gradient(180deg, #ffffff 0%, #f8fafc 100%);
  --bg-surface: #ffffff;
  --panel-bg: #ffffff;
  --bg-inset: #f1f5f9;
  --input-bg: #ffffff;
  --empty-bg: #ffffff;
  --logo-tile-bg: #ffffff;
  --logo-tile-border: #cbd5e1;
  --logo-tile-shadow: 0 4px 16px rgba(15, 23, 42, 0.07);
  --border: #e2e8f0;
  --border-strong: #cbd5e1;
  --border-accent: rgba(2, 132, 199, 0.50);
  --text-primary: #0f172a;
  --text-secondary: #334155;
  --text-muted: #475569;
  --accent: #0284c7;
  --accent-ink: #0369a1;
  --accent-soft: #e0f2fe;
  --glow-accent: rgba(2, 132, 199, 0.20);
  --hover-shadow: rgba(15, 23, 42, 0.08);
  --hover-sheen: rgba(2, 132, 199, 0.07);
  --code-fg: #0f172a;
  --emerald: #059669;
  --amber: #d97706;
  --rose: #dc2626;
  --pill-bg: #f1f5f9;
  --track-bg: #e2e8f0;
  --tab-bar-bg: #ffffff;
  --tab-hover-bg: #f1f5f9;
  --tab-active-fg: #0369a1;
  --tab-active-bg: #e0f2fe;
  --tab-active-shadow: 0 2px 10px rgba(2, 132, 199, 0.12);
  --btn-sec-bg: #ffffff;
  --btn-sec-hover: #f0f9ff;
  --btn-hover-shadow: 0 5px 14px rgba(15, 23, 42, 0.07);
  --btn-pri-bg: linear-gradient(125deg, #0284c7 0%, #1d4ed8 100%);
  --btn-pri-border: #0284c7;
  --btn-pri-shadow: 0 6px 18px rgba(2, 132, 199, 0.24);
  --best-card-bg: linear-gradient(160deg, #f0f9ff 0%, #ffffff 65%);
  --best-card-shadow: 0 10px 28px rgba(2, 132, 199, 0.09);
  --best-badge-bg: linear-gradient(90deg, #0284c7, #2563eb);
  --best-badge-fg: #ffffff;
  --footer-bg: linear-gradient(180deg, #f1f5f9 0%, #ffffff 100%);
  --footer-border: #cbd5e1;
  --footer-divider: #e2e8f0;
  --footer-text: #334155;
  --footer-muted: #475569;
  --footer-strong: #0f172a;
}

/* Complete Bright Light Mode override for ALL Streamlit native components */
html, body, #root, .stApp,
[data-testid="stAppViewContainer"],
[data-testid="stMain"],
section.main {
  background: var(--app-bg) !important;
  color: #0f172a !important;
}
[data-testid="stSidebar"],
[data-testid="stSidebar"] > div,
[data-testid="stSidebarContent"] {
  background: var(--sb-bg) !important;
  color: #0f172a !important;
}
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
  background: transparent !important;
}
.stApp p, .stApp li, .stApp label, .stApp strong, .stApp b,
[data-testid="stWidgetLabel"], [data-testid="stWidgetLabel"] p,
[data-testid="stMarkdownContainer"] p, [data-testid="stMarkdownContainer"] li,
[data-testid="stCheckbox"] label span, [data-testid="stRadio"] label span, [data-testid="stToggle"] label span {
  color: #0f172a;
}
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {
  color: #475569 !important;
}
/* Keep primary button text white; make all secondary buttons crisp white in Light Mode */
button[kind="primary"], button[kind="primary"] *,
button[data-testid="stBaseButton-primary"], button[data-testid="stBaseButton-primary"] *,
div[data-testid="stBaseButton-primary"] button,
div[data-testid="stBaseButton-primary"] button * {
  color: #ffffff !important;
}
button[data-testid="stBaseButton-secondary"],
[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"],
[data-testid="stSidebar"] .stButton > button {
  background-color: #ffffff !important;
  color: #0f172a !important;
  border: 1px solid #cbd5e1 !important;
}
button[data-testid="stBaseButton-secondary"] *,
[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"] * {
  color: #0f172a !important;
}
button[data-testid="stBaseButton-secondary"]:hover,
[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"]:hover,
[data-testid="stSidebar"] .stButton > button:hover {
  background-color: #f0f9ff !important;
  border-color: #0284c7 !important;
  color: #0369a1 !important;
}
[data-testid="stSidebarHeader"] button,
[data-testid="stSidebarCollapseButton"] button {
  background-color: transparent !important;
  color: #475569 !important;
}
[data-testid="stSidebarHeader"] button svg,
[data-testid="stSidebarCollapseButton"] button svg {
  fill: #475569 !important;
  color: #475569 !important;
}
/* Text Inputs & Textareas — eliminate dark outer wrapper borders */
[data-testid="stTextInputRootElement"],
[data-testid="stTextAreaRootElement"],
[data-baseweb="base-input"],
[data-baseweb="input"],
[data-baseweb="textarea"] {
  background-color: #ffffff !important;
  border: 1px solid #cbd5e1 !important;
  border-radius: 10px !important;
  box-shadow: none !important;
}
[data-testid="stTextInputRootElement"]:focus-within,
[data-testid="stTextAreaRootElement"]:focus-within,
[data-baseweb="base-input"]:focus-within,
[data-baseweb="textarea"]:focus-within {
  border-color: #0284c7 !important;
  box-shadow: 0 0 0 3px rgba(2, 132, 199, 0.14) !important;
}
[data-testid="stTextInputRootElement"] > div,
[data-testid="stTextAreaRootElement"] > div {
  background-color: #ffffff !important;
  border: none !important;
}
textarea, input[type="text"], input[type="number"] {
  background-color: #ffffff !important;
  color: #0f172a !important;
  border: none !important;
  box-shadow: none !important;
  caret-color: #0284c7 !important;
}
textarea::placeholder, input::placeholder {
  color: #64748b !important;
  opacity: 1 !important;
}

/* Selectbox & Multiselect (Streamlit 1.68 React Aria + BaseWeb) */
[data-testid="stSelectbox"] > div,
[data-testid="stSelectbox"] > div > div,
[data-testid="stSelectbox"] > div > div > div,
[data-testid="stSelectbox"] button[aria-label="Open"],
[data-testid="stSelectbox"] button[aria-label="Clear value"],
[data-testid="stSelectbox"] [data-baseweb="select"],
[data-testid="stMultiSelect"] [data-baseweb="select"] {
  background-color: #ffffff !important;
  color: #0f172a !important;
  border-color: #cbd5e1 !important;
}
[data-testid="stSelectbox"] button[aria-label="Open"],
[data-testid="stSelectbox"] button[aria-label="Clear value"] {
  border: none !important;
  box-shadow: none !important;
}
[data-testid="stSelectbox"] button[aria-label="Open"] svg,
[data-testid="stSelectbox"] button[aria-label="Clear value"] svg {
  color: #334155 !important;
  fill: #334155 !important;
}
[data-baseweb="select"] > div,
[data-baseweb="select"] > div > div {
  background-color: #ffffff !important;
  color: #0f172a !important;
  border-color: #cbd5e1 !important;
}
[data-baseweb="select"] > div {
  border: 1px solid #cbd5e1 !important;
  border-radius: 10px !important;
  box-shadow: none !important;
}
[data-baseweb="select"] > div:focus-within {
  border-color: #0284c7 !important;
  box-shadow: 0 0 0 3px rgba(2, 132, 199, 0.14) !important;
}
[data-baseweb="select"] span,
[data-baseweb="select"] input,
[data-baseweb="select"] svg {
  color: #0f172a !important;
  fill: #334155 !important;
}
[data-testid="stSelectboxVirtualDropdown"],
[data-testid="stSelectboxVirtualDropdown"] > div,
[data-testid="stSelectboxVirtualDropdown"] [role="listbox"],
[data-testid="stSelectboxVirtualDropdown"] [role="option"],
[data-baseweb="popover"],
[data-baseweb="popover"] > div,
[data-baseweb="popover"] [data-baseweb="menu"],
[data-baseweb="popover"] ul {
  background-color: #ffffff !important;
  border-color: #cbd5e1 !important;
  color: #0f172a !important;
}
[data-testid="stSelectboxVirtualDropdown"],
[data-baseweb="popover"] {
  box-shadow: 0 10px 28px rgba(15, 23, 42, 0.12) !important;
  border: 1px solid #cbd5e1 !important;
}
[data-testid="stSelectboxVirtualDropdown"] [role="option"] *,
[data-baseweb="popover"] li,
[data-baseweb="popover"] li * {
  color: #0f172a !important;
}
[data-testid="stSelectboxVirtualDropdown"] [role="option"]:hover,
[data-testid="stSelectboxVirtualDropdown"] [role="option"][data-focused="true"],
[data-testid="stSelectboxVirtualDropdown"] [role="option"][aria-selected="true"],
[data-baseweb="popover"] li:hover,
[data-baseweb="popover"] li[aria-selected="true"] {
  background-color: #e0f2fe !important;
  color: #0369a1 !important;
}
[data-baseweb="tooltip"] > div {
  background-color: #ffffff !important;
  color: #0f172a !important;
  border: 1px solid #cbd5e1 !important;
  box-shadow: 0 8px 22px rgba(15, 23, 42, 0.12) !important;
}

/* Segmented Control (stButtonGroup) — eliminate black inactive segment */
[data-testid="stButtonGroup"],
[data-testid="stButtonGroup"] > div,
[data-baseweb="button-group"] {
  background-color: #f1f5f9 !important;
  border-radius: 11px !important;
}
[data-testid="stButtonGroup"] button,
[data-baseweb="button-group"] button,
[data-testid="stBaseButton-segmented_control"] {
  background-color: #ffffff !important;
  color: #334155 !important;
  border: 1px solid #cbd5e1 !important;
}
[data-testid="stButtonGroup"] button *,
[data-baseweb="button-group"] button * {
  color: #334155 !important;
}
[data-testid="stButtonGroup"] button:hover,
[data-baseweb="button-group"] button:hover,
[data-testid="stBaseButton-segmented_control"]:hover {
  background-color: #f0f9ff !important;
  color: #0f172a !important;
}
[data-testid="stButtonGroup"] button[aria-pressed="true"],
[data-testid="stButtonGroup"] button[data-testid*="Active"],
[data-testid="stBaseButton-segmented_controlActive"] {
  background-color: #e0f2fe !important;
  color: #0369a1 !important;
  border-color: #0284c7 !important;
}
[data-testid="stButtonGroup"] button[aria-pressed="true"] *,
[data-testid="stButtonGroup"] button[data-testid*="Active"] *,
[data-testid="stBaseButton-segmented_controlActive"] * {
  color: #0369a1 !important;
}

/* Radio buttons (Streamlit 1.68 React Aria stRadioOption), Checkboxes & Toggles */
[data-testid="stRadioOption"]:not([data-selected="true"]) > div > div:first-child,
[data-testid="stRadio"] label:not(:has(input:checked)) > div:first-child {
  background-color: #ffffff !important;
  border: 2px solid #94a3b8 !important;
}
[data-testid="stRadioOption"]:not([data-selected="true"]) > div > div:first-child > div,
[data-testid="stRadio"] label:not(:has(input:checked)) > div:first-child > div {
  background-color: transparent !important;
}
[data-testid="stRadioOption"][data-selected="true"] > div > div:first-child,
[data-testid="stRadio"] label:has(input:checked) > div:first-child {
  background-color: #0284c7 !important;
  border: 2px solid #0284c7 !important;
}
[data-testid="stRadioOption"][data-selected="true"] > div > div:first-child > div,
[data-testid="stRadio"] label:has(input:checked) > div:first-child > div {
  background-color: #ffffff !important;
}
[data-testid="stCheckbox"] label:not(:has(input:checked)) > span:first-child,
[data-testid="stCheckbox"] label:not(:has(input:checked)) > div:first-child {
  background-color: #ffffff !important;
  border-color: #94a3b8 !important;
}
[data-testid="stToggle"] label:not(:has(input:checked)) > div:first-child {
  background-color: #cbd5e1 !important;
}
[data-testid="stToggle"] label:has(input:checked) > div:first-child {
  background-color: #0284c7 !important;
}

[data-baseweb="tag"] {
  background-color: #e0f2fe !important;
  color: #0369a1 !important;
}
[data-baseweb="tag"] span, [data-baseweb="tag"] svg {
  color: #0369a1 !important;
  fill: #0369a1 !important;
}
[data-testid="stExpander"] {
  background-color: #ffffff !important;
  border: 1px solid #e2e8f0 !important;
  border-radius: 12px !important;
}
[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary * {
  color: #0f172a !important;
  fill: #334155 !important;
}
[data-testid="stCodeBlock"],
[data-testid="stCode"],
[data-testid="stCode"] pre,
[data-testid="stCode"] code,
[data-testid="stMarkdownContainer"] code {
  background-color: #f1f5f9 !important;
  color: #0f172a !important;
  border-color: #e2e8f0 !important;
}
[data-testid="stCode"] button svg {
  fill: #475569 !important;
  color: #475569 !important;
}
[data-testid="stFileUploaderDropzone"] {
  background-color: #f8fafc !important;
  border-color: #cbd5e1 !important;
}
[data-testid="stFileUploaderDropzone"] *,
[data-testid="stFileUploaderFile"] * {
  color: #334155 !important;
}
[data-testid="stFileUploaderDropzone"] button {
  background-color: #ffffff !important;
  border: 1px solid #cbd5e1 !important;
  color: #0f172a !important;
}
[data-testid="stSlider"] [data-testid="stTickBarMin"],
[data-testid="stSlider"] [data-testid="stTickBarMax"],
[data-testid="stSliderThumbValue"] {
  color: #334155 !important;
}
[data-baseweb="slider"] > div > div > div {
  background-color: #cbd5e1 !important;
}
[data-testid="stDownloadButton"] button {
  background-color: #ffffff !important;
  color: #0f172a !important;
  border: 1px solid #cbd5e1 !important;
}
[data-testid="stDownloadButton"] button:hover {
  background-color: #f0f9ff !important;
  border-color: #0284c7 !important;
}
[data-testid="stAlert"] {
  border-radius: 12px !important;
  background-color: #f0f9ff !important;
  border: 1px solid #bae6fd !important;
}
[data-testid="stAlert"] * {
  color: #0f172a !important;
}
[data-testid="stText"] pre {
  background-color: #f8fafc !important;
  color: #0f172a !important;
  border: 1px solid #e2e8f0;
  border-radius: 10px;
  padding: 12px;
}
[data-testid="stProgress"] > div > div {
  background-color: #e2e8f0 !important;
}
[data-testid="stSpinner"] * {
  color: #0f172a !important;
}
/* Convert dark Glide Data Grid canvas cleanly to crisp bright light table */
[data-testid="stDataFrame"] {
  border: 1px solid #cbd5e1 !important;
  border-radius: 12px !important;
  overflow: hidden !important;
  background: #ffffff !important;
}
[data-testid="stDataFrame"] canvas {
  filter: invert(0.92) hue-rotate(180deg) saturate(1.12);
}
[data-testid="stTooltipIcon"] svg {
  stroke: #475569 !important;
}
"""


def build_css(light: bool) -> str:
    return f"<style>{BASE_CSS}{LIGHT_TOKENS if light else DARK_TOKENS}</style>"


# ------------------------------------------------------------------ Helpers
@st.cache_data
def load_logo_data_uri(filename: str) -> str:
    p = ASSETS_DIR / filename
    if not p.exists():
        return ""
    b64 = base64.b64encode(p.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def rgba(hex_color: str, a: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{a:.2f})"


def show_df(df, **kw):
    try:
        return st.dataframe(df, width="stretch", **kw)
    except Exception:
        return st.dataframe(df, use_container_width=True, **kw)


def stretch_button(container, label, **kw):
    try:
        return container.button(label, width="stretch", **kw)
    except Exception:
        return container.button(label, use_container_width=True, **kw)


def show_altair(chart):
    try:
        return st.altair_chart(chart, width="stretch", theme=None)
    except Exception:
        return st.altair_chart(chart, use_container_width=True)


def style_altair(chart, height: int = 270):
    lt = is_light_mode()
    return (
        chart.properties(height=height)
        .configure(background="transparent", font="Plus Jakarta Sans")
        .configure_view(strokeWidth=0, fill="transparent")
        .configure_axis(
            labelColor="#475569" if lt else "#94a3b8",
            titleColor="#0f172a" if lt else "#cbd5e1",
            titleFontSize=11,
            labelFontSize=11,
            gridColor="#e2e8f0" if lt else "rgba(148, 163, 184, 0.10)",
            domainColor="#cbd5e1" if lt else "rgba(148, 163, 184, 0.22)",
            tickColor="#cbd5e1" if lt else "rgba(148, 163, 184, 0.22)",
        )
        .configure_legend(
            labelColor="#334155" if lt else "#cbd5e1",
            titleColor="#0f172a" if lt else "#f1f5f9",
            orient="top",
            symbolType="circle",
            labelFontSize=11,
            titleFontSize=11,
        )
        .configure_title(color="#0f172a" if lt else "#f8fafc", fontSize=13, fontWeight=700, anchor="start")
    )


def section(title: str, subtitle: str = ""):
    sub_html = f'<span class="sec-sub">{htmllib.escape(subtitle)}</span>' if subtitle else ""
    st.markdown(
        f'<div class="sec-head">'
        f'<h2><span class="sec-bar" aria-hidden="true"></span>{htmllib.escape(title)}</h2>'
        f'{sub_html}</div>',
        unsafe_allow_html=True,
    )


def kpis(items):
    """items: [(nhãn, giá trị, ghi chú, màu hoặc None)]"""
    acc = accent_color()
    cells = []
    for label, val, sub, col in items:
        c = col or acc
        cells.append(
            f'<article class="kpi">'
            f'<div class="kpi-accent" style="background:linear-gradient(90deg,{c},transparent)"></div>'
            f'<div class="l">{htmllib.escape(label)}</div>'
            f'<div class="v" style="color:{c if col else "var(--text-primary)"}">{htmllib.escape(str(val))}</div>'
            f'<div class="s">{htmllib.escape(sub)}</div>'
            f'</article>'
        )
    st.markdown(f'<section class="kpis" aria-label="Chỉ số tổng quan">{"".join(cells)}</section>', unsafe_allow_html=True)


# ------------------------------------------------------------------ Biểu đồ Altair (Dual Theme)
def chart_confusion_altair(cm, labels, title=""):
    lt = is_light_mode()
    cm_arr = np.array(cm)
    row_sums = cm_arr.sum(axis=1, keepdims=True)
    mx = float(cm_arr.max()) if cm_arr.size else 1.0
    records = []
    for i, t_lab in enumerate(labels):
        for j, p_lab in enumerate(labels):
            cnt = int(cm_arr[i, j])
            pct = float(cnt / row_sums[i, 0]) if row_sums[i, 0] > 0 else 0.0
            if lt:
                txt_col = "#ffffff" if cnt > mx * 0.48 else "#0f172a"
            else:
                txt_col = "#090c12" if cnt > mx * 0.52 else "#e2e8f0"
            records.append({
                "Thực tế": t_lab,
                "Dự đoán": p_lab,
                "Số lượng": cnt,
                "Tỷ lệ hàng": f"{pct:.1%}",
                "Nhãn ô": str(cnt),
                "TextColor": txt_col,
            })
    df_cm = pd.DataFrame(records)
    base = alt.Chart(df_cm).encode(
        x=alt.X("Dự đoán:N", sort=labels, title="Nhãn dự đoán", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("Thực tế:N", sort=labels, title="Nhãn thực tế"),
    )
    scale_range = ["#f1f5f9", "#bae6fd", "#38bdf8", "#0284c7", "#0c4a6e"] if lt else ["#111827", "#1e3a5f", "#0284c7", "#22d3ee"]
    stroke_col = "#ffffff" if lt else "#090c12"
    rect = base.mark_rect(cornerRadius=7, stroke=stroke_col, strokeWidth=3).encode(
        color=alt.Color("Số lượng:Q", scale=alt.Scale(range=scale_range), legend=None),
        tooltip=["Thực tế:N", "Dự đoán:N", "Số lượng:Q", "Tỷ lệ hàng:N"],
    )
    txt = base.mark_text(fontSize=14, fontWeight=800, font="JetBrains Mono").encode(
        text="Nhãn ô:N",
        color=alt.Color("TextColor:N", scale=None, legend=None),
    )
    layer = rect + txt
    if title:
        layer = layer.properties(title=title)
    return style_altair(layer, height=290)


def chart_xai_bars(top, pred):
    if not top:
        return None
    lt = is_light_mode()
    col = label_colors(lt)[pred]
    df_x = pd.DataFrame(top[:12], columns=["Từ khóa", "Đóng góp"])
    df_x["Hướng"] = np.where(df_x["Đóng góp"] >= 0, f"Ủng hộ {LABEL_SHORT[pred]}", "Kéo ngược")
    df_x["Màu"] = np.where(df_x["Đóng góp"] >= 0, col, "#94a3b8" if lt else "#64748b")
    chart = (
        alt.Chart(df_x)
        .mark_bar(cornerRadiusEnd=5, height=18)
        .encode(
            x=alt.X("Đóng góp:Q", title="Trọng số đóng góp XAI"),
            y=alt.Y("Từ khóa:N", sort=alt.EncodingSortField(field="Đóng góp", order="descending"), title=None),
            color=alt.Color("Màu:N", scale=None, legend=None),
            tooltip=["Từ khóa:N", alt.Tooltip("Đóng góp:Q", format="+.4f"), "Hướng:N"],
        )
    )
    rule_col = "#94a3b8" if lt else "rgba(148,163,184,0.4)"
    rule = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color=rule_col, strokeDash=[3, 3]).encode(x="x:Q")
    return style_altair(chart + rule, height=max(210, min(360, len(df_x) * 26 + 44)))


def chart_label_dist(res_series):
    lt = is_light_mode()
    lcols = label_colors(lt)
    counts = res_series.value_counts().reindex(LABELS).fillna(0).astype(int)
    df_d = pd.DataFrame({
        "Nhãn": [LABEL_SHORT[l] for l in LABELS],
        "Mã": LABELS,
        "Số lượng": [int(counts[l]) for l in LABELS],
        "Màu": [lcols[l] for l in LABELS],
    })
    bars = (
        alt.Chart(df_d)
        .mark_bar(cornerRadiusTopLeft=7, cornerRadiusTopRight=7, size=44)
        .encode(
            x=alt.X("Nhãn:N", sort=[LABEL_SHORT[l] for l in LABELS], title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("Số lượng:Q", title="Số email"),
            color=alt.Color("Màu:N", scale=None, legend=None),
            tooltip=["Nhãn:N", "Mã:N", "Số lượng:Q"],
        )
    )
    labels_txt = bars.mark_text(dy=-10, color="#0f172a" if lt else "#f8fafc", fontSize=12, fontWeight=700, font="JetBrains Mono").encode(
        text="Số lượng:Q"
    )
    return style_altair(bars + labels_txt, height=285)


# ------------------------------------------------------------------ Tài nguyên
@st.cache_resource(show_spinner="Đang nạp mô hình phân loại...")
def get_model(key: str):
    return load_model(key, MODELS_DIR)


@st.cache_resource
def get_url_model():
    return load_url_model(MODELS_DIR)


@st.cache_resource
def detect_runtime_device() -> str:
    try:
        import torch
        if torch.cuda.is_available():
            return f"CUDA · {torch.cuda.get_device_name(0)}"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "Apple MPS"
    except Exception:
        pass
    return "CPU"


def read_metrics():
    out = {}
    for k in ("lr", "nb", "phobert"):
        p = MODELS_DIR / f"metrics_{k}.json"
        if p.exists():
            out[k] = json.loads(p.read_text(encoding="utf-8"))
    return out


# ------------------------------------------------------------------ Phân tích email
def risk_level(s: float) -> str:
    return "Cao" if s >= 0.6 else "Trung bình" if s >= 0.3 else "Thấp"


def risk_color(s: float) -> str:
    c = label_colors()
    return c["phishing"] if s >= 0.6 else c["spam"] if s >= 0.3 else c["ham"]


def analyze(model, subject, body, cfg, explain=True, extra_flags=None, sender="", reply_to="", auth_status=None):
    text = build_text(subject, body)
    labels = list(model.labels)
    probs = model.predict_proba([mask_text(text)])[0]
    urls = extract_urls(text)
    url_res = analyze_urls(urls, cfg["url_method"], get_url_model() if cfg["url_method"] != "rules" else None)
    url_score = max([u["score"] for u in url_res], default=0.0)
    final = fuse_url(probs, url_score, cfg["url_weight"], labels) if (cfg["use_url"] and urls) else probs
    pred_idx = int(np.argmax(final))
    pi = labels.index("phishing")
    if final[pi] >= cfg["threshold"]:
        pred_idx = pi
    pred = labels[pred_idx]
    hflags = list(extra_flags or [])
    threat = assess_threat(pred, float(final[pi]), float(url_score), hflags)
    iocs = extract_iocs(text, urls=urls, sender=sender, reply_to=reply_to)
    res = dict(
        text=text,
        subject=subject,
        sender=sender,
        reply_to=reply_to,
        auth_status=auth_status or {"spf": "not_found", "dkim": "not_found", "dmarc": "not_found"},
        labels=labels,
        text_probs=probs,
        final_probs=final,
        pred=pred,
        urls=url_res,
        max_url_score=float(url_score),
        model_name=model.name,
        cues=find_cues(text),
        header_flags=hflags,
        threat=threat,
        iocs=iocs,
        words=None,
        top=None,
        fused=bool(cfg["use_url"] and urls),
        threshold_hit=bool(final[pi] >= cfg["threshold"] and int(np.argmax(final)) != pi),
    )
    if explain:
        res["words"], res["top"] = model.explain(mask_text(text), pred_idx, top_k=cfg["top_k"])
    return res


def build_summary(r):
    p = r["final_probs"][r["labels"].index(r["pred"])]
    lines = [
        f"**Kết luận:** Thư được phân loại là **{LABEL_VI[r['pred']]}** với độ tin cậy **{p:.1%}** (`{r['model_name']}`)."
    ]
    if r["threshold_hit"]:
        lines.append("Xác suất phishing chạm/vượt ngưỡng cảnh báo SOC nên hệ thống chủ động nâng mức lên **phishing**.")
    if r["top"]:
        pos = [w for w, s in r["top"] if s > 0][:5]
        neg = [w for w, s in r["top"] if s < 0][:3]
        if pos:
            lines.append("Từ khóa ủng hộ nhãn: " + ", ".join(f"`{w}`" for w in pos) + ".")
        if neg:
            lines.append("Từ khóa kéo ngược: " + ", ".join(f"`{w}`" for w in neg) + ".")
    rel = [c for c in r["cues"] if c[1] == r["pred"]] or r["cues"]
    if rel:
        lines.append(
            "Dấu hiệu kỹ nghệ xã hội: "
            + "; ".join(f"**{n}** ({', '.join(ms[:2])})" for n, _, ms in rel[:3])
            + "."
        )
    bad = [u for u in r["urls"] if u["score"] >= 0.3]
    if r["urls"]:
        if bad:
            lines.append(
                f"Phát hiện **{len(bad)}/{len(r['urls'])}** URL nghi vấn, nổi bật: `{defang_url(bad[0]['url'])}` — "
                f"{bad[0]['flags'][0] if bad[0]['flags'] else 'điểm RandomForest cao'}."
            )
        else:
            lines.append(f"{len(r['urls'])} URL trong thư chưa có dấu hiệu bất thường theo bộ luật hiện hành.")
    if r["header_flags"]:
        lines.append("Bất thường kỹ thuật header: " + "; ".join(r["header_flags"]) + ".")
    if r["pred"] == "ham" and not r["cues"] and not bad and not r["header_flags"]:
        lines.append("Không phát hiện dấu hiệu lừa đảo, liên kết độc hại hay bất thường kỹ thuật đáng chú ý.")
    return lines


def highlight_html(text, words, url_scores, pred):
    lt = is_light_mode()
    sc = {}
    for k, v in (words or {}).items():
        parts = k.split()
        for p in parts:
            sc[p] = sc.get(p, 0.0) + v / len(parts)
    mx = max([abs(v) for v in sc.values()], default=0.0) or 1.0
    col = label_colors(lt)[pred]
    fg_tok = "#0f172a" if lt else "#f8fafc"
    segs, pos = [], 0
    for m in URL_RE.finditer(text):
        u = m.group(0).rstrip(".,;:!?")
        segs.append(("t", text[pos:m.start()]))
        segs.append(("u", u))
        pos = m.start() + len(u)
    segs.append(("t", text[pos:]))
    parts = []
    for kind, seg in segs:
        if kind == "u":
            s = url_scores.get(seg, 0.0)
            rc = risk_color(s)
            ua = (0.14 if s >= 0.3 else 0.09) if lt else (0.22 if s >= 0.3 else 0.13)
            parts.append(
                f'<mark style="background:{rgba(rc, ua)};'
                f'border:1px solid {rgba(rc, .45)};border-radius:6px;padding:1px 6px;'
                f'font-family:JetBrains Mono,monospace;font-size:.85rem;color:{fg_tok}">{htmllib.escape(defang_url(seg))}</mark>'
            )
            continue
        for tok in re.findall(r"\w+|\W+", seg):
            esc = htmllib.escape(tok)
            v = sc.get(tok.lower()) if re.match(r"\w", tok) else None
            if v is not None and abs(v) >= 0.08 * mx:
                if lt:
                    a = min(0.11 + 0.25 * abs(v) / mx, 0.34)
                    bg = rgba(col, a) if v > 0 else "rgba(100,116,139,0.16)"
                    bdr = rgba(col, 0.45) if v > 0 else "rgba(100,116,139,0.35)"
                else:
                    a = min(0.18 + 0.50 * abs(v) / mx, 0.68)
                    bg = rgba(col, a) if v > 0 else rgba("#64748b", a * 0.62)
                    bdr = rgba(col, 0.55) if v > 0 else "rgba(148,163,184,0.3)"
                parts.append(
                    f'<mark style="background:{bg};border-bottom:1.5px solid {bdr};border-radius:4px;padding:1px 4px;color:{fg_tok}" '
                    f'title="Đóng góp XAI: {v:+.3f}">{esc}</mark>'
                )
            else:
                parts.append(esc)
    return '<div class="hl-text">' + "".join(parts) + "</div>"


def prob_bars(labels, probs, base_probs=None):
    lcols = label_colors()
    rows = []
    for idx, (l, p) in enumerate(zip(labels, probs)):
        col = lcols[l]
        delta_html = ""
        if base_probs is not None:
            diff = float(p - base_probs[idx])
            if abs(diff) >= 0.005:
                sign_col = lcols["phishing"] if (l == "phishing" and diff > 0) else "var(--text-muted)"
                delta_html = f'<span style="font-size:.73rem;color:{sign_col};margin-left:7px">({diff:+.1%})</span>'
        rows.append(
            f'<div class="pbar">'
            f'<div class="pbar-head"><span>{LABEL_VI[l]}</span>'
            f'<span class="pbar-val" style="color:{col}">{p:.1%}{delta_html}</span></div>'
            f'<div class="pbar-track"><div class="pbar-fill" style="width:{max(p * 100, 1.0):.1f}%;'
            f'background:linear-gradient(90deg,{rgba(col, .72)},{col})"></div></div></div>'
        )
    return "".join(rows)


def svg_gauge(pct: float, color: str) -> str:
    lt = is_light_mode()
    r = 46
    circ = 2 * np.pi * r
    filled = circ * max(0.0, min(1.0, pct))
    track_col = "#e2e8f0" if lt else "rgba(148,163,184,0.14)"
    glow = "" if lt else f"filter:drop-shadow(0 0 6px {rgba(color, 0.55)})"
    return (
        f'<div class="gauge-box" role="img" aria-label="Độ tin cậy dự đoán {pct:.0%}">'
        f'<svg width="112" height="112" viewBox="0 0 112 112" aria-hidden="true">'
        f'<circle cx="56" cy="56" r="{r}" fill="none" stroke="{track_col}" stroke-width="9"/>'
        f'<circle class="gauge-arc" cx="56" cy="56" r="{r}" fill="none" stroke="{color}" stroke-width="9" '
        f'stroke-linecap="round" stroke-dasharray="{filled:.1f} {circ:.1f}" '
        f'transform="rotate(-90 56 56)" style="{glow}"/>'
        f'</svg>'
        f'<div class="gauge-center">'
        f'<div class="gauge-pct" style="color:{color}">{pct:.0%}</div>'
        f'<div class="gauge-lbl">tin cậy</div>'
        f'</div></div>'
    )


def verdict_html(r):
    lt = is_light_mode()
    lab = r["pred"]
    col = label_colors(lt)[lab]
    threat = r["threat"]
    p = float(r["final_probs"][r["labels"].index(lab)])
    tele = [
        ("MODEL", r["model_name"]),
        ("LATENCY", f"{r['elapsed'] * 1000:.0f} ms" if r.get("elapsed") is not None else "—"),
        ("URL FUSION", f"ON · max {r['max_url_score']:.2f}" if r["fused"] else "OFF"),
        ("IOCs", f"{len(r['urls'])} URL · {len(r['header_flags'])} HEADER"),
    ]
    dl = "".join(f'<div class="tele-chip"><dt>{k}</dt><dd>{htmllib.escape(v)}</dd></div>' for k, v in tele)
    cls = "verdict-card critical" if threat["level"] == "CRITICAL" else "verdict-card"
    bg_grad = (
        f"linear-gradient(125deg,{rgba(col, .06)} 0%,#ffffff 55%)"
        if lt
        else f"linear-gradient(125deg,{rgba(col, .13)} 0%,rgba(15,20,30,.94) 55%,rgba(11,15,24,.96) 100%)"
    )
    return (
        f'<article class="{cls}" aria-live="polite" style="border-color:{rgba(col, .48)};background:{bg_grad}">'
        f'{svg_gauge(p, col)}'
        f'<div style="flex:1;min-width:240px">'
        f'<span class="sev-tag" style="background:{threat["color"]}">SOC · {htmllib.escape(threat["level"])} · {htmllib.escape(threat["label"])}</span>'
        f'<h3 style="color:{col}">{LABEL_VI[lab]}</h3>'
        f'<p class="verdict-desc">{VERDICT_DESC[lab]}</p>'
        f'<dl class="telemetry-dl">{dl}</dl>'
        f'</div></article>'
    )


def chips_html(top, pred):
    if not top:
        return ""
    lt = is_light_mode()
    col = label_colors(lt)[pred]
    mx = max(abs(s) for _, s in top) or 1.0

    def chip(w, s):
        if lt:
            a = 0.08 + 0.16 * abs(s) / mx
            if s > 0:
                bg, fg, bd = rgba(col, a), col, rgba(col, 0.35)
            else:
                bg, fg, bd = "#f1f5f9", "#475569", "#cbd5e1"
        else:
            a = 0.16 + 0.38 * abs(s) / mx
            bg = rgba(col, a) if s > 0 else rgba("#64748b", a * 0.65)
            fg, bd = "#f8fafc", "rgba(255,255,255,0.11)"
        return f'<span class="wchip" style="background:{bg};color:{fg};border-color:{bd}">{htmllib.escape(w)} <b>{s:+.2f}</b></span>'

    pos = "".join(chip(w, s) for w, s in top if s > 0)
    neg = "".join(chip(w, s) for w, s in top if s < 0)
    out = f'<h3><span>Từ khóa đẩy về “{LABEL_SHORT[pred]}”</span></h3><div>{pos or "<i style=color:var(--text-muted)>Không có</i>"}</div>'
    if neg:
        out += f'<h3 style="margin-top:16px"><span>Từ khóa kéo ngược nhãn</span></h3><div>{neg}</div>'
    return out


def auth_cards_html(auth_status: dict) -> str:
    lt = is_light_mode()
    if lt:
        color_map = {
            "pass": ("#047857", "#ecfdf5", "#a7f3d0", "✔ PASS"),
            "fail": ("#b91c1c", "#fef2f2", "#fecaca", "✖ FAIL"),
            "softfail": ("#c2410c", "#fff7ed", "#fed7aa", "⚠ SOFTFAIL"),
            "permerror": ("#b91c1c", "#fef2f2", "#fecaca", "✖ PERMERROR"),
            "none": ("#b45309", "#fffbeb", "#fde68a", "— NONE"),
            "not_found": ("#475569", "#f8fafc", "#e2e8f0", "○ KHÔNG CÓ"),
        }
    else:
        color_map = {
            "pass": ("#10b981", "rgba(16,185,129,.10)", "rgba(16,185,129,.36)", "✔ PASS"),
            "fail": ("#f43f5e", "rgba(244,63,94,.12)", "rgba(244,63,94,.36)", "✖ FAIL"),
            "softfail": ("#f97316", "rgba(249,115,22,.12)", "rgba(249,115,22,.36)", "⚠ SOFTFAIL"),
            "permerror": ("#f43f5e", "rgba(244,63,94,.12)", "rgba(244,63,94,.36)", "✖ PERMERROR"),
            "none": ("#f59e0b", "rgba(245,158,11,.10)", "rgba(245,158,11,.36)", "— NONE"),
            "not_found": ("#94a3b8", "rgba(100,116,139,.10)", "rgba(148,163,184,.32)", "○ KHÔNG CÓ"),
        }
    cards = []
    for k in ("spf", "dkim", "dmarc"):
        val = (auth_status or {}).get(k, "not_found")
        fg, bg, bd, lbl = color_map.get(val, ("#64748b", "var(--bg-inset)", "var(--border)", val.upper()))
        cards.append(
            f'<div class="auth-card" style="background:{bg};border-color:{bd}">'
            f'<span class="auth-proto">{k.upper()}</span>'
            f'<span class="auth-val" style="color:{fg}">{htmllib.escape(lbl)}</span>'
            f'</div>'
        )
    return '<div class="auth-grid" role="list" aria-label="Trạng thái xác thực SPF DKIM DMARC">' + "".join(cards) + "</div>"


def render_consensus_cards(compare_rows):
    lcols = label_colors()
    cards = []
    for row in compare_rows:
        lab = row["_pred_key"]
        col = lcols[lab]
        bars = ""
        for l in LABELS:
            p = row["_probs"][l]
            lc = lcols[l]
            bars += (
                f'<div class="cons-mini-row"><span>{LABEL_SHORT[l]}</span>'
                f'<span style="color:{lc};font-family:JetBrains Mono,monospace;font-weight:700">{p:.1%}</span></div>'
                f'<div class="cons-mini-track"><div class="cons-mini-fill" style="width:{max(p * 100, 1.0):.1f}%;background:{lc}"></div></div>'
            )
        cards.append(
            f'<article class="cons-card">'
            f'<div class="cons-top"><h4>{htmllib.escape(row["Mô hình"])}</h4>'
            f'<span class="cons-ms">{htmllib.escape(row["Thời gian"])}</span></div>'
            f'<span class="cons-verdict" style="color:{col};background:{rgba(col, .11)};border-color:{rgba(col, .40)}">'
            f'{htmllib.escape(LABEL_VI[lab])}</span>'
            f'{bars}</article>'
        )
    st.markdown(f'<div class="cons-grid">{"".join(cards)}</div>', unsafe_allow_html=True)


def render_url_cards(res, show_features=False):
    for idx, u in enumerate(res):
        c = risk_color(u["score"])
        flags = "".join(f"<li>{htmllib.escape(f)}</li>" for f in u["flags"]) or "<li>Không ghi nhận dấu hiệu bất thường theo bộ luật tĩnh</li>"
        breakdown = ""
        if u.get("model_prob") is not None:
            breakdown = (
                f'<span style="font-family:JetBrains Mono,monospace;font-size:.75rem;color:var(--text-muted)">'
                f'RF <b style="color:var(--text-primary)">{u["model_prob"]:.2f}</b> · Rule <b style="color:var(--text-primary)">{u["rule_score"]:.2f}</b></span>'
            )
        df_url = defang_url(u["url"])
        pct = min(max(u["score"] * 100, 2.0), 100.0)
        st.markdown(
            f'<article class="url-card" style="border-left-color:{c}">'
            f'<div class="url-head">'
            f'<span class="pill" style="background:{c}">{risk_level(u["score"]).upper()} · {u["score"]:.2f}</span>'
            f'{breakdown}</div>'
            f'<code class="url-code">{htmllib.escape(df_url)}</code>'
            f'<div class="url-meter"><div class="url-meter-fill" style="width:{pct:.1f}%;background:linear-gradient(90deg,{rgba(c, .68)},{c})"></div></div>'
            f'<ul class="url-flags">{flags}</ul>'
            f'</article>',
            unsafe_allow_html=True,
        )
        if show_features:
            with st.expander(f"Xem 23 đặc trưng trích xuất · URL #{idx + 1}"):
                feats = url_features(u["url"])
                fdf = pd.DataFrame([
                    {
                        "Đặc trưng": k,
                        "Ý nghĩa an ninh mạng": FEATURE_LABELS_VI.get(k, k),
                        "Giá trị": round(feats[k], 3) if isinstance(feats[k], float) else feats[k],
                    }
                    for k in FEATURE_NAMES
                ])
                show_df(fdf, hide_index=True, height=270)


def render_result(r, show_text_probs=True):
    lcols = label_colors()
    st.markdown(verdict_html(r), unsafe_allow_html=True)

    c1, c2 = st.columns([1, 1.55], gap="large")
    with c1:
        tag = "ĐÃ TRỘN ĐIỂM URL" if r["fused"] else "CHỈ NHÁNH VĂN BẢN"
        cap = ""
        if r["fused"] and show_text_probs:
            cap = (
                '<div style="font-size:.75rem;color:var(--text-muted);margin-top:12px;padding-top:9px;'
                'border-top:1px solid var(--border);font-family:JetBrains Mono,monospace">'
                'Text-only: '
                + " · ".join(f"{LABEL_SHORT[l]} {p:.1%}" for l, p in zip(r["labels"], r["text_probs"]))
                + "</div>"
            )
        st.markdown(
            f'<article class="card">'
            f'<h3><span>Phân bố xác suất</span><span style="color:var(--text-muted);font-family:JetBrains Mono,monospace">{tag}</span></h3>'
            f'{prob_bars(r["labels"], r["final_probs"], base_probs=r["text_probs"] if r["fused"] else None)}'
            f'{cap}</article>',
            unsafe_allow_html=True,
        )
    with c2:
        with st.container(border=True):
            st.markdown('<div class="card-label"><span>Tóm tắt phân tích &amp; Khuyến nghị ứng phó SOC</span></div>', unsafe_allow_html=True)
            for line in build_summary(r):
                st.markdown("- " + line)
            st.markdown('<div class="card-label" style="margin-top:14px;margin-bottom:8px"><span>Hành động đề xuất</span></div>', unsafe_allow_html=True)
            tcol = r["threat"]["color"]
            steps_html = "".join(
                f'<li><span class="action-num" style="background:{rgba(tcol, .16)};border:1px solid {rgba(tcol, .45)};color:{tcol}">{idx}</span>'
                f'<span>{htmllib.escape(act)}</span></li>'
                for idx, act in enumerate(r["threat"]["actions"], start=1)
            )
            st.markdown(f'<ol class="action-ol">{steps_html}</ol>', unsafe_allow_html=True)

    # Đối chiếu đồng thuận đa mô hình
    if r.get("compare"):
        preds = [row["_pred_key"] for row in r["compare"]]
        agree_txt = f"Đồng thuận {len(preds)}/{len(preds)}" if len(set(preds)) == 1 else "Phân hóa giữa các mô hình"
        section("Đối chiếu đồng thuận đa mô hình", f"Nhánh văn bản · {agree_txt}")
        if len(set(preds)) == 1:
            st.success(f"Đồng thuận 100% — tất cả **{len(preds)}/{len(preds)}** mô hình cùng phân loại: **{LABEL_VI[preds[0]]}**.")
        else:
            st.warning("Các mô hình có nhận định khác nhau — nên kiểm tra kỹ XAI, liên kết URL và header trước khi quyết định.")
        render_consensus_cards(r["compare"])

    # XAI Studio
    section("Giải thích mô hình (Explainable AI)", f"Top {len(r['top']) if r.get('top') else 0} đặc trưng ảnh hưởng")
    if r["words"] is not None:
        xc1, xc2 = st.columns([1.3, 1.0], gap="large")
        with xc1:
            st.markdown(
                '<article class="card">'
                '<h3><span>Văn bản tô sáng theo trọng số từ khóa</span><span style="color:var(--text-muted)">Rê chuột để xem điểm</span></h3>'
                + highlight_html(r["text"], r["words"], {u["url"]: u["score"] for u in r["urls"]}, r["pred"])
                + f'<div class="hl-legend">'
                f'<span><i style="background:{rgba(lcols[r["pred"]], .42)}"></i>Ủng hộ {LABEL_SHORT[r["pred"]]}</span>'
                f'<span><i style="background:{rgba("#64748b", .35)}"></i>Kéo ngược nhãn</span>'
                f'<span><i style="background:{rgba(lcols["phishing"], .32)}"></i>URL đã defang</span>'
                f'</div></article>',
                unsafe_allow_html=True,
            )
        with xc2:
            if r["top"]:
                with st.container(border=True):
                    st.markdown('<div class="card-label" style="margin-bottom:4px"><span>Biểu đồ đóng góp đặc trưng</span></div>', unsafe_allow_html=True)
                    show_altair(chart_xai_bars(r["top"], r["pred"]))
            else:
                st.markdown('<div class="empty-state">Không đủ từ khóa nổi bật để vẽ biểu đồ XAI.</div>', unsafe_allow_html=True)

        if r["top"]:
            st.markdown('<article class="card" style="margin-top:14px">' + chips_html(r["top"], r["pred"]) + "</article>", unsafe_allow_html=True)
            with st.expander("Xem bảng trọng số đóng góp chi tiết"):
                df = pd.DataFrame(r["top"], columns=["Từ / cụm từ", "Đóng góp"]).assign(
                    **{"Hướng": lambda d: np.where(d["Đóng góp"] > 0, "Ủng hộ nhãn", "Kéo ngược")}
                )
                show_df(df.style.format({"Đóng góp": "{:+.4f}"}), hide_index=True)
    else:
        st.info("Giải thích chi tiết (XAI) đang tắt ở thanh bên. Bật lại để xem mức độ đóng góp từng từ khóa.")

    # Hồ sơ bằng chứng & IOC
    section("Hồ sơ bằng chứng An ninh mạng & IOC", "Defense-in-Depth Inspection")
    t1, t2, t3, t4 = st.tabs([
        f"Dấu hiệu nội dung ({len(r['cues'])})",
        f"Liên kết URL ({len(r['urls'])})",
        f"Header & Xác thực ({len(r['header_flags'])})",
        "Trích xuất IOC (CTI)",
    ])
    with t1:
        if r["cues"]:
            for name, cat, ms in r["cues"]:
                col = lcols.get(cat, "#64748b")
                snips = "".join(f'<span class="cue-snip">{htmllib.escape(m)}</span>' for m in ms)
                st.markdown(
                    f'<article class="cue-card"><span class="cue-tag" style="background:{col}">{cat}</span>'
                    f'<div><strong style="color:var(--text-primary);font-size:.92rem">{htmllib.escape(name)}</strong>'
                    f'<div>{snips}</div></div></article>',
                    unsafe_allow_html=True,
                )
            st.caption("Hệ thống đối chiếu độc lập bằng 10 nhóm luật kỹ nghệ xã hội (social engineering) song song với mô hình NLP.")
        else:
            st.markdown('<div class="empty-state">Không phát hiện dấu hiệu kỹ nghệ xã hội nổi bật theo bộ luật.</div>', unsafe_allow_html=True)
    with t2:
        if r["urls"]:
            render_url_cards(r["urls"], show_features=True)
        else:
            st.markdown(
                '<div class="empty-state">Email không chứa liên kết URL.<br>'
                'Lưu ý: Kịch bản <b>BEC (giả mạo lãnh đạo yêu cầu chuyển khoản)</b> vẫn có thể lừa đảo mà không cần URL.</div>',
                unsafe_allow_html=True,
            )
    with t3:
        st.markdown(auth_cards_html(r["auth_status"]), unsafe_allow_html=True)
        if r.get("sender") or r.get("reply_to"):
            st.markdown(
                f'<div class="ioc-box"><b>From:</b> {htmllib.escape(r["sender"] or "—")}<br>'
                f'<b>Reply-To:</b> {htmllib.escape(r["reply_to"] or "—")}</div>',
                unsafe_allow_html=True,
            )
        if r["header_flags"]:
            st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
            for f in r["header_flags"]:
                st.warning(f)
        else:
            st.markdown(
                '<div class="empty-state">Không có cảnh báo kỹ thuật header (hoặc email được dán trực tiếp không kèm header <b>.eml</b>).</div>',
                unsafe_allow_html=True,
            )
    with t4:
        ioc_payload = {
            "verdict": r["pred"],
            "threat_level": r["threat"]["level"],
            "phishing_probability": round(float(r["final_probs"][r["labels"].index("phishing")]), 4),
            "model": r["model_name"],
            "auth_status": r["auth_status"],
            "header_flags": r["header_flags"],
            "iocs": r["iocs"],
        }
        c_a, c_b = st.columns(2, gap="large")
        with c_a:
            st.markdown('<div class="card-label"><span>URL đã defang (an toàn chia sẻ)</span></div>', unsafe_allow_html=True)
            st.code("\n".join(r["iocs"]["urls_defanged"]) or "(Không có URL)", language="text")
            st.markdown('<div class="card-label" style="margin-top:12px"><span>Registered Domains</span></div>', unsafe_allow_html=True)
            st.code("\n".join(r["iocs"]["registered_domains"]) or "(Không có)", language="text")
        with c_b:
            st.markdown('<div class="card-label"><span>Email · IPv4 · Số điện thoại</span></div>', unsafe_allow_html=True)
            other_lines = (
                [f"EMAIL: {e}" for e in r["iocs"]["emails"]]
                + [f"IP: {ip}" for ip in r["iocs"]["ips"]]
                + [f"PHONE: {ph}" for ph in r["iocs"]["phones"]]
            )
            st.code("\n".join(other_lines) or "(Không trích được thêm IOC)", language="text")
            st.download_button(
                "⬇ Xuất báo cáo IOC (JSON)",
                json.dumps(ioc_payload, ensure_ascii=False, indent=2).encode("utf-8"),
                "soc_ioc_report.json",
                "application/json",
                width="stretch",
            )


# ------------------------------------------------------------------ Header, Sidebar & Footer
def render_header(avail, url_ready: bool):
    lt = is_light_mode()
    logo_uri = load_logo_data_uri("logo-header.png" if lt else "logo-footer.png")
    logo_img = (
        f'<img src="{logo_uri}" alt="Biểu tượng lá chắn an ninh mạng SOC Shield" width="48" height="48" decoding="async" />'
        if logo_uri else ""
    )
    short_names = {"phobert": "PhoBERT", "lr": "LogReg", "nb": "NaiveBayes"}
    pills = "".join(
        f'<li class="status-pill {"" if ok else "off"}"><span class="dot" aria-hidden="true"></span>{short_names.get(k, MODEL_DISPLAY[k])}</li>'
        for k, (_, ok) in avail.items()
    )
    pills += f'<li class="status-pill {"" if url_ready else "off"}"><span class="dot" aria-hidden="true"></span>URL RF</li>'
    n_hist = len(st.session_state.get("history", []))
    pills += f'<li class="status-pill counter">SESSION: {n_hist} SCANS</li>'

    st.markdown(
        f'<header class="cmd-header full-bleed" role="banner">'
        f'  <div class="cmd-left">'
        f'    <figure class="cmd-emblem">{logo_img}<figcaption class="sr-only">Logo SOC Shield</figcaption></figure>'
        f'    <div>'
        f'      <div class="cmd-eyebrow">SOC SHIELD · CYBERSECURITY NLP · ĐỀ TÀI 8</div>'
        f'      <h1>Phát hiện Email &amp; URL Lừa đảo Tiếng Việt</h1>'
        f'      <p class="cmd-desc">Phân loại đa lớp <strong>ham · spam · phishing</strong> tích hợp <strong>PhoBERT</strong>, '
        f'      <strong>TF-IDF</strong>, phân tích tĩnh <strong>URL (Luật + RandomForest)</strong>, giải thích <strong>XAI</strong> và kiểm thử né tránh.</p>'
        f'    </div>'
        f'  </div>'
        f'  <ul class="status-cluster" aria-label="Trạng thái các mô hình AI">{pills}</ul>'
        f'</header>',
        unsafe_allow_html=True,
    )


def render_footer():
    lt = is_light_mode()
    logo_uri = load_logo_data_uri("logo-header.png" if lt else "logo-footer.png")
    logo_img = (
        f'<img src="{logo_uri}" alt="Biểu tượng SOC Shield tại chân trang" width="44" height="44" decoding="async" />'
        if logo_uri else ""
    )
    st.markdown(
        f'<footer class="site-footer full-bleed" role="contentinfo">'
        f'  <div class="footer-grid">'
        f'    <div>'
        f'      <div class="footer-brand">'
        f'        <figure class="footer-figure">{logo_img}<figcaption class="sr-only">Logo chân trang SOC Shield</figcaption></figure>'
        f'        <div>'
        f'          <span class="footer-brand-name">SOC Shield</span>'
        f'          <span class="footer-brand-sub">Vietnamese Phishing &amp; URL Threat Intelligence</span>'
        f'        </div>'
        f'      </div>'
        f'      <p class="footer-desc">Đề tài 8 An ninh mạng: hệ thống phát hiện email &amp; URL lừa đảo tiếng Việt bằng NLP, '
        f'      tích hợp giải thích XAI, trích xuất IOC defang và phòng thí nghiệm kiểm thử tấn công né tránh cục bộ.</p>'
        f'    </div>'
        f'    <div>'
        f'      <h3>Kiến trúc &amp; Mô hình</h3>'
        f'      <dl class="footer-dl">'
        f'        <div><dt>NLP Core</dt><dd>PhoBERT · LR · NB</dd></div>'
        f'        <div><dt>Nhánh URL</dt><dd>Static Rules + RF (23)</dd></div>'
        f'        <div><dt>Giải thích XAI</dt><dd>Weights · Occlusion</dd></div>'
        f'        <div><dt>Chuẩn IOC</dt><dd>Defang · JSON Export</dd></div>'
        f'      </dl>'
        f'    </div>'
        f'    <div>'
        f'      <h3>Minh bạch &amp; An toàn</h3>'
        f'      <address class="footer-addr">'
        f'        <strong>Suy luận cục bộ:</strong> Email và URL xử lý trực tiếp trên máy chạy ứng dụng.<br>'
        f'        <strong>Không truy cập trang đích:</strong> Không gửi kết nối mạng, không theo dõi redirect.<br>'
        f'        <strong>Khuyến nghị SOC:</strong> Luôn xác minh độc lập qua kênh chính thức trước khi chuyển tiền hoặc cấp OTP.'
        f'      </address>'
        f'    </div>'
        f'  </div>'
        f'  <div class="footer-bottom">'
        f'    <small>© 2026 SOC Shield · Đề tài 8 An ninh mạng: Phát hiện Email &amp; URL Lừa đảo Tiếng Việt bằng NLP.</small>'
        f'    <div class="footer-badges" aria-label="Tiêu chuẩn kỹ thuật">'
        f'      <span class="footer-badge">Dark &amp; Light Mode</span>'
        f'      <span class="footer-badge">Semantic HTML5</span>'
        f'      <span class="footer-badge">WCAG Contrast</span>'
        f'      <span class="footer-badge">Local Inference</span>'
        f'    </div>'
        f'  </div>'
        f'</footer>',
        unsafe_allow_html=True,
    )


def sidebar(avail, metrics_map):
    sb = st.sidebar
    st.session_state.setdefault("ui_theme_mode", "dark")

    lt = is_light_mode()
    lcols = label_colors(lt)
    acc = accent_color(lt)
    logo_uri = load_logo_data_uri("logo-header.png" if lt else "logo-footer.png")
    logo_img = (
        f'<img src="{logo_uri}" alt="Logo SOC Engine" width="34" height="34" decoding="async" />'
        if logo_uri else ""
    )
    sb.markdown(
        f'<div class="sb-brand">'
        f'<figure class="sb-logo">{logo_img}<figcaption class="sr-only">Logo thanh điều khiển</figcaption></figure>'
        f'<div><div class="sb-brand-title">SOC Engine Control</div>'
        f'<div class="sb-brand-sub">Cấu hình suy luận &amp; ngưỡng cảnh báo</div></div></div>',
        unsafe_allow_html=True,
    )

    keys = list(avail)
    ok = [k for k in keys if avail[k][1]]
    default_key = "phobert" if "phobert" in ok else ("lr" if "lr" in ok else keys[0])

    sb.markdown('<div class="sb-sec">Mô hình NLP</div>', unsafe_allow_html=True)
    key = sb.selectbox(
        "Mô hình phân loại",
        keys,
        index=keys.index(default_key),
        format_func=lambda k: MODEL_DISPLAY[k] + ("" if avail[k][1] else " (chưa train)"),
        label_visibility="collapsed",
    )
    if key in metrics_map:
        t = metrics_map[key]["test"]
        sb.markdown(
            f'<div class="sb-metric-card">'
            f'<div style="font-size:.66rem;text-transform:uppercase;letter-spacing:.09em;color:var(--text-muted);font-weight:700;margin-bottom:6px">'
            f'Hiệu năng tập Test (n={t["n"]})</div>'
            f'<div class="sb-metric-row"><span>Macro-F1</span><b style="color:{acc}">{t["macro_f1"]:.2%}</b></div>'
            f'<div class="sb-metric-row"><span>Recall Phishing</span><b style="color:{lcols["phishing"]}">{t["per_class"]["phishing"]["recall"]:.2%}</b></div>'
            f'<div class="sb-metric-row"><span>FPR ham→phishing</span><b style="color:{lcols["ham"]}">{t["fpr_ham_as_phishing"]:.2%}</b></div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    sb.markdown('<div class="sb-sec">Nhánh phân tích URL</div>', unsafe_allow_html=True)
    use_url = sb.toggle("Kết hợp điểm URL (Late Fusion)", value=True)
    url_method = sb.radio(
        "Cơ chế chấm điểm URL",
        ["combined", "rules", "model"],
        format_func={
            "combined": "Luật + RandomForest (khuyến nghị)",
            "rules": "Chỉ luật (có giải thích)",
            "model": "Chỉ RandomForest",
        }.get,
    )
    url_weight = sb.slider(
        "Trọng số URL (w)",
        0.0,
        0.8,
        0.30,
        0.05,
        disabled=not use_url,
        help="P_mới(phishing) = (1−w)·P_text + w·URL_score, chỉ áp dụng khi thư có liên kết.",
    )

    sb.markdown('<div class="sb-sec">Ngưỡng cảnh báo SOC</div>', unsafe_allow_html=True)
    threshold = sb.slider(
        "Ngưỡng nâng cảnh báo phishing",
        0.10,
        0.90,
        0.50,
        0.05,
        help="Hạ ngưỡng để bắt phishing nhạy hơn (giảm FN, tăng nguy cơ báo nhầm FP).",
    )
    if threshold <= 0.35:
        th_txt, th_col = "Nhạy cao · Ưu tiên bắt phishing", lcols["phishing"]
    elif threshold <= 0.60:
        th_txt, th_col = "Cân bằng · Khuyến nghị SOC", acc
    else:
        th_txt, th_col = "Nghiêm ngặt · Hạn chế báo nhầm", lcols["spam"]
    sb.markdown(
        f'<span class="sb-badge" style="color:{th_col};background:{rgba(th_col, .11)};border-color:{rgba(th_col, .38)}">'
        f'● {th_txt}</span>',
        unsafe_allow_html=True,
    )

    sb.markdown('<div class="sb-sec">Giải thích (XAI)</div>', unsafe_allow_html=True)
    explain = sb.toggle(
        "Bật giải thích chi tiết (XAI)",
        value=True,
        help="LR/NB giải thích tức thì; PhoBERT chạy occlusion (chậm hơn chút trên CPU).",
    )
    top_k = sb.slider("Số từ khóa hiển thị", 5, 25, 12, disabled=not explain)

    if not ok:
        sb.error("Chưa có mô hình nào. Chạy `python train_baselines.py` trước.")

    device = detect_runtime_device()
    sb.markdown(
        f'<div class="sb-runtime">'
        f'Thiết bị: <b>{htmllib.escape(device)}</b><br>'
        f'Mô hình sẵn sàng: <b>{len(ok)}/{len(keys)} NLP</b>'
        f'</div>',
        unsafe_allow_html=True,
    )
    sb.markdown('<div class="sb-foot-bar"><span>Chế độ hiển thị</span></div>', unsafe_allow_html=True)
    c_sp, c_th = sb.columns([1.45, 1.0])
    c_sp.caption("Sáng" if lt else "Tối")
    c_th.button(
        "🌙 Tối" if lt else "☀️ Sáng",
        key="theme_mini_btn",
        on_click=toggle_theme_mode,
        help="Chuyển đổi nhanh giữa giao diện Sáng và Tối",
        width="stretch",
    )
    return (
        key,
        avail[key][1],
        dict(use_url=use_url, url_method=url_method, url_weight=url_weight, threshold=threshold, top_k=top_k),
        explain,
        lt,
    )


# ------------------------------------------------------------------ TAB 1: Phân tích 1 email
def load_sample(name):
    s, b = SAMPLES[name]
    st.session_state["subj"], st.session_state["body"] = s, b


def clear_single_inputs():
    st.session_state["subj"] = ""
    st.session_state["body"] = ""
    st.session_state.pop("last", None)
    st.session_state.pop("sample_file_pick", None)


def tab_single(model_key, model_ok, cfg, explain):
    subject, body, extra_flags, sender, reply_to = "", "", [], "", ""
    auth_status = {"spf": "not_found", "dkim": "not_found", "dmarc": "not_found"}

    with st.container(border=True):
        m_col1, m_col2 = st.columns([1.6, 1.4])
        with m_col1:
            mode = st.segmented_control(
                "Nguồn đầu vào",
                ["Nhập văn bản / Mẫu kiểm thử", "Tải tệp (.eml, .txt, .html)"],
                default="Nhập văn bản / Mẫu kiểm thử",
                label_visibility="collapsed",
            )
            if not mode:
                mode = "Nhập văn bản / Mẫu kiểm thử"
        with m_col2:
            fusion_str = f"URL {int(cfg['url_weight'] * 100)}%" if cfg["use_url"] else "URL OFF"
            st.markdown(
                f'<div class="cfg-pill">Engine: <b>{htmllib.escape(MODEL_DISPLAY[model_key].split(" ")[0])}</b> '
                f'· <b>{fusion_str}</b> · Ngưỡng <b>{cfg["threshold"]:.2f}</b></div>',
                unsafe_allow_html=True,
            )

        if mode.startswith("Nhập"):
            st.caption("Kịch bản kiểm thử nhanh — bấm chọn để nạp ngay nội dung (Phishing, BEC, Spam, Ham thường & Ham khó):")
            names = list(SAMPLES.keys())
            for row_start in range(0, len(names), 3):
                cols = st.columns(3, gap="small")
                for c, name in zip(cols, names[row_start:row_start + 3]):
                    stretch_button(c, name, on_click=load_sample, args=(name,), key=f"s_{name}")

            subject = st.text_input(
                "Tiêu đề email (không bắt buộc)",
                key="subj",
                placeholder="Ví dụ: [Vietcombank] Cảnh báo đăng nhập bất thường",
            )
            body = st.text_area(
                "Nội dung email",
                height=175,
                key="body",
                placeholder="Dán toàn bộ nội dung email vào đây để phân tích mối đe dọa...",
            )
        else:
            st.caption("Nạp nhanh tệp mẫu có sẵn trong `samples/` (hỗ trợ trích xuất SPF/DKIM/DMARC & Reply-To) hoặc tải tệp từ máy:")
            sf_cols = st.columns(3, gap="small")
            for c, (fname, label, hint) in zip(sf_cols, SAMPLE_FILES):
                fpath = SAMPLES_DIR / fname
                if fpath.exists():
                    if stretch_button(c, label, help=hint, key=f"sf_{fname}"):
                        st.session_state["sample_file_pick"] = fname
            up = st.file_uploader(
                "Kéo thả hoặc chọn tệp email (.eml / .txt / .html)",
                type=["eml", "txt", "html", "htm"],
                key="file_single",
            )
            raw_name, raw_bytes = None, None
            if up is not None:
                st.session_state.pop("sample_file_pick", None)
                raw_name, raw_bytes = up.name, up.getvalue()
            elif st.session_state.get("sample_file_pick"):
                fpath = SAMPLES_DIR / st.session_state["sample_file_pick"]
                if fpath.exists():
                    raw_name, raw_bytes = fpath.name, fpath.read_bytes()

            if raw_name and raw_bytes is not None:
                parsed = parse_email_bytes(raw_name, raw_bytes)
                subject, body, extra_flags = parsed["subject"], parsed["body"], parsed["header_flags"]
                sender, reply_to, auth_status = parsed["sender"], parsed["reply_to"], parsed["auth_status"]
                with st.expander(f"Nội dung & Header trích xuất từ `{raw_name}`", expanded=True):
                    st.markdown(auth_cards_html(auth_status), unsafe_allow_html=True)
                    st.markdown(
                        f'<div class="ioc-box"><b>From:</b> {htmllib.escape(sender or "—")}<br>'
                        f'<b>Reply-To:</b> {htmllib.escape(reply_to or "—")}<br>'
                        f'<b>Subject:</b> {htmllib.escape(subject or "—")}</div>',
                        unsafe_allow_html=True,
                    )
                    st.text(body[:2400] + ("..." if len(body) > 2400 else ""))

        b1, b2, b3 = st.columns([1.15, 0.75, 2.3], gap="small")
        go = stretch_button(b1, "Quét & Phân tích", type="primary", key="analyze_btn")
        stretch_button(b2, "Xóa trắng", on_click=clear_single_inputs, key="clear_btn")
        avail_cnt = sum(1 for _, ok in available_models(MODELS_DIR).values() if ok)
        compare = b3.checkbox("Đối chiếu đồng thuận đa mô hình (PhoBERT · LR · NB)", value=(avail_cnt >= 2))

    if go:
        if not (subject.strip() or body.strip()):
            st.warning("Hãy chọn một kịch bản mẫu, dán nội dung email hoặc tải tệp `.eml` lên.")
        elif not model_ok:
            st.error("Mô hình đã chọn chưa được huấn luyện. Vui lòng chọn mô hình khác ở thanh bên.")
        else:
            t0 = time.time()
            with st.spinner("Đang phân tích NLP, trích xuất URL, kiểm tra dấu hiệu & tạo giải thích XAI..."):
                model = get_model(model_key)
                r = analyze(
                    model, subject, body, cfg, explain, extra_flags,
                    sender=sender, reply_to=reply_to, auth_status=auth_status,
                )
                r["elapsed"] = time.time() - t0
                if compare:
                    rows = []
                    for k, (_, ok) in available_models(MODELS_DIR).items():
                        if ok:
                            m = get_model(k)
                            t_m = time.time()
                            pr = m.predict_proba([mask_text(r["text"])])[0]
                            ms = (time.time() - t_m) * 1000
                            pred_k = m.labels[int(np.argmax(pr))]
                            rows.append({
                                "Mô hình": MODEL_DISPLAY[k],
                                "_pred_key": pred_k,
                                "_probs": {l: float(x) for l, x in zip(m.labels, pr)},
                                "Thời gian": f"{ms:.0f} ms",
                            })
                    r["compare"] = rows
            st.session_state["last"] = r
            st.session_state.setdefault("history", []).append({
                "Thời gian": time.strftime("%H:%M:%S"),
                "Mô hình": r["model_name"],
                "Tiêu đề / đầu thư": (subject or r["text"])[:65],
                "Nhãn": LABEL_VI[r["pred"]],
                "Mức SOC": r["threat"]["level"],
                "P(phishing)": round(float(r["final_probs"][r["labels"].index("phishing")]), 3),
                "Số URL": len(r["urls"]),
            })

    r = st.session_state.get("last")
    if r is not None:
        render_result(r)
    else:
        st.markdown(
            '<div class="empty-state">Chọn nhanh một trong <b>6 kịch bản kiểm thử SOC</b> phía trên, '
            'nạp tệp <b>.eml</b> mẫu hoặc dán email cần kiểm tra, sau đó nhấn <b>Quét &amp; Phân tích</b>.</div>',
            unsafe_allow_html=True,
        )


# ------------------------------------------------------------------ TAB 2: Quét hàng loạt & QA
def tab_batch(model_key, model_ok, cfg):
    lcols = label_colors()
    acc = accent_color()
    st.caption(
        "Quét đồng loạt nhiều tệp `.eml`/`.txt`, một tệp `.csv` hoặc nạp nhanh bộ dữ liệu chuẩn để đánh giá "
        "Accuracy, Macro-F1, Recall Phishing, FPR ham→phishing và mở Trình soi lỗi FN/FP."
    )
    rows = []
    with st.container(border=True):
        st.markdown('<div class="card-label"><span>Nạp nhanh tập kiểm thử QA có sẵn</span></div>', unsafe_allow_html=True)
        q1, q2, q3 = st.columns(3, gap="small")
        if stretch_button(q1, "📦 45 mẫu QA (samples)", key="load_qa_45"):
            st.session_state["batch_preset"] = ("samples", SAMPLES_DIR / "mau_hang_loat.csv", 0)
        if stretch_button(q2, "🎯 200 mẫu Val (tinh chỉnh ngưỡng)", key="load_qa_val"):
            st.session_state["batch_preset"] = ("val200", DATA_DIR / "val.csv", 200)
        if stretch_button(q3, "🧪 Toàn bộ tập Test (1.129 mẫu)", key="load_qa_test"):
            st.session_state["batch_preset"] = ("test_all", DATA_DIR / "test.csv", 0)

        files = st.file_uploader(
            "Hoặc tải tệp của bạn (.eml, .txt, .csv)",
            type=["eml", "txt", "csv"],
            accept_multiple_files=True,
            key="file_batch",
        )
        if files:
            st.session_state.pop("batch_preset", None)
            if len(files) == 1 and files[0].name.lower().endswith(".csv"):
                df = pd.read_csv(files[0]).fillna("")
                cols = list(df.columns)
                c1, c2 = st.columns(2)
                subj_col = c1.selectbox("Cột tiêu đề", ["(không có)"] + cols, index=(cols.index("subject") + 1) if "subject" in cols else 0)
                body_default = next((c for c in ("body", "text", "content", "noi_dung") if c in cols), cols[0])
                body_col = c2.selectbox("Cột nội dung", cols, index=cols.index(body_default))
                for i, r in df.iterrows():
                    rows.append(dict(
                        name=f"dòng {i + 1}",
                        subject=str(r[subj_col]) if subj_col != "(không có)" else "",
                        body=str(r[body_col]),
                        label=r["label"] if "label" in cols else None,
                        category=str(r["category"]) if "category" in cols else "",
                        flags=[],
                    ))
            else:
                for f in files:
                    p = parse_email_bytes(f.name, f.getvalue())
                    rows.append(dict(name=f.name, subject=p["subject"], body=p["body"], label=None, category="", flags=p["header_flags"]))
        elif st.session_state.get("batch_preset"):
            tag, path, limit = st.session_state["batch_preset"]
            if path.exists():
                df = pd.read_csv(path).fillna("")
                if limit and len(df) > limit:
                    df = df.sample(limit, random_state=42).reset_index(drop=True)
                for i, r in df.iterrows():
                    rows.append(dict(
                        name=f"{tag}#{i + 1}",
                        subject=str(r.get("subject", "")),
                        body=str(r.get("body", "")),
                        label=r["label"] if "label" in df.columns else None,
                        category=str(r.get("category", "")),
                        flags=[],
                    ))
                st.info(f"Đã nạp sẵn **{len(rows)}** email từ `{path.name}` để kiểm thử.")

        b_left, b_right = st.columns([1.2, 2.5])
        run = stretch_button(b_left, "Chạy quét hàng loạt & QA", type="primary", key="batch_btn", disabled=not rows)
        if rows:
            b_right.markdown(
                f'<div style="padding-top:8px;font-size:.86rem;color:var(--text-muted)">Sẵn sàng xử lý <b style="color:{acc}">{len(rows)}</b> email bằng <b style="color:var(--text-primary)">{MODEL_DISPLAY[model_key]}</b>.</div>',
                unsafe_allow_html=True,
            )

    if run:
        if not model_ok:
            st.error("Mô hình này chưa được huấn luyện.")
            return
        t0 = time.time()
        model = get_model(model_key)
        labels = list(model.labels)
        texts = [build_text(r["subject"], r["body"]) for r in rows]
        bar = st.progress(0.0, text="Đang chạy suy luận theo lô...")
        probs = np.zeros((len(rows), len(labels)))
        B = 32
        for b in range(0, len(rows), B):
            probs[b:b + B] = model.predict_proba([mask_text(t) for t in texts[b:b + B]])
            bar.progress(min((b + B) / len(rows), 1.0), text=f"Đang quét mô hình... {min(b + B, len(rows))}/{len(rows)}")
        um = get_url_model() if cfg["url_method"] != "rules" else None
        out, pi = [], labels.index("phishing")
        for i, (r, t) in enumerate(zip(rows, texts)):
            urls = extract_urls(t)
            ur = analyze_urls(urls, cfg["url_method"], um)
            us = max([u["score"] for u in ur], default=0.0)
            fp = fuse_url(probs[i], us, cfg["url_weight"], labels) if (cfg["use_url"] and urls) else probs[i]
            k = pi if fp[pi] >= cfg["threshold"] else int(np.argmax(fp))
            out.append({
                "Tệp/dòng": r["name"],
                "Nhóm": r["category"] or "—",
                "Tiêu đề / đầu thư": (r["subject"] or t)[:75],
                "Dự đoán": labels[k],
                **{f"P({l})": round(float(x), 3) for l, x in zip(labels, fp)},
                "Số URL": len(urls),
                "Điểm URL": round(us, 2),
                "Dấu hiệu": "; ".join(c[0] for c in find_cues(t)[:2]),
                "_true": r["label"],
                "_text": t[:320],
            })
        bar.empty()
        res = pd.DataFrame(out)
        st.session_state["batch"] = res
        st.session_state["batch_meta"] = {"model": model.name, "elapsed": time.time() - t0}
        st.session_state.setdefault("history", []).extend(
            {
                "Thời gian": time.strftime("%H:%M:%S"),
                "Mô hình": model.name,
                "Tiêu đề / đầu thư": x["Tiêu đề / đầu thư"],
                "Nhãn": LABEL_VI[x["Dự đoán"]],
                "Mức SOC": "HIGH" if x["Dự đoán"] == "phishing" else "MEDIUM" if x["Dự đoán"] == "spam" else "SAFE",
                "P(phishing)": x["P(phishing)"],
                "Số URL": x["Số URL"],
            }
            for x in out[:200]
        )

    res = st.session_state.get("batch")
    if res is not None and len(res):
        meta = st.session_state.get("batch_meta", {})
        section("Kết quả quét hàng loạt", f"{meta.get('model', '')} · {meta.get('elapsed', 0):.2f}s")
        cnt = res["Dự đoán"].value_counts()
        kpis(
            [("Tổng số email", len(res), "đã quét", acc)]
            + [
                (f"{LABEL_SHORT[l]} ({l})", int(cnt.get(l, 0)), f"{cnt.get(l, 0) / len(res):.1%} tổng số", lcols[l])
                for l in LABELS
            ]
        )
        show = res.drop(columns=["_true", "_text"])
        c1, c2 = st.columns([1, 2.25], gap="large")
        with c1:
            with st.container(border=True):
                st.markdown('<div class="card-label" style="margin-bottom:4px"><span>Phân bố nhãn dự đoán</span></div>', unsafe_allow_html=True)
                show_altair(chart_label_dist(res["Dự đoán"]))
        with c2:
            pick = st.multiselect("Lọc theo nhãn dự đoán", LABELS, default=LABELS)
            show_df(show[show["Dự đoán"].isin(pick)], hide_index=True, height=300)
        st.download_button(
            "⬇ Tải bảng kết quả quét (CSV)",
            show.to_csv(index=False).encode("utf-8-sig"),
            "ket_qua_phan_tich.csv",
            "text/csv",
        )

        valid = res["_true"].isin(LABELS)
        if valid.any():
            sub = res.loc[valid].copy()
            m = compute_metrics(sub["_true"], sub["Dự đoán"])
            section("Báo cáo Kiểm thử Chất lượng (QA Ground-Truth)", f"n = {m['n']} mẫu có nhãn")
            kpis([
                ("Accuracy", f"{m['accuracy']:.2%}", f"{m['n']} email có nhãn", acc),
                ("Macro-F1", f"{m['macro_f1']:.2%}", "trung bình 3 lớp", "#4f46e5" if is_light_mode() else "#818cf8"),
                ("Recall Phishing", f"{m['per_class']['phishing']['recall']:.2%}", "tỷ lệ bắt lừa đảo", lcols["phishing"]),
                ("Precision Phishing", f"{m['per_class']['phishing']['precision']:.2%}", "độ chính xác cảnh báo", lcols["spam"]),
                ("FPR ham→phishing", f"{m['fpr_ham_as_phishing']:.2%}", "thư thường báo nhầm", lcols["ham"]),
            ])
            gc1, gc2 = st.columns([1, 1.3], gap="large")
            with gc1:
                with st.container(border=True):
                    show_altair(chart_confusion_altair(m["confusion"], LABELS, "Ma trận nhầm lẫn (QA)"))
            with gc2:
                with st.container(border=True):
                    st.markdown('<div class="card-label"><span>Chi tiết Precision / Recall / F1 theo lớp</span></div>', unsafe_allow_html=True)
                    pc_df = pd.DataFrame([
                        {
                            "Lớp": LABEL_VI[l],
                            "Precision": m["per_class"][l]["precision"],
                            "Recall": m["per_class"][l]["recall"],
                            "F1-Score": m["per_class"][l]["f1"],
                            "Số mẫu": m["per_class"][l]["support"],
                        }
                        for l in LABELS
                    ])
                    show_df(pc_df.style.format({"Precision": "{:.2%}", "Recall": "{:.2%}", "F1-Score": "{:.2%}"}), hide_index=True)

            fn_phish = sub[(sub["_true"] == "phishing") & (sub["Dự đoán"] != "phishing")]
            fp_ham = sub[(sub["_true"] == "ham") & (sub["Dự đoán"] == "phishing")]
            all_err = sub[sub["_true"] != sub["Dự đoán"]]
            section("Trình soi lỗi QA", f"{len(all_err)} mẫu dự đoán sai")
            et1, et2, et3 = st.tabs([
                f"Bỏ sót Phishing — FN ({len(fn_phish)})",
                f"Báo nhầm Ham → Phishing — FP ({len(fp_ham)})",
                f"Toàn bộ lỗi ({len(all_err)})",
            ])
            err_cols = ["Tệp/dòng", "Nhóm", "_true", "Dự đoán", "P(phishing)", "Số URL", "Điểm URL", "_text"]
            rename_map = {"_true": "Nhãn thật", "_text": "Trích đoạn nội dung"}
            with et1:
                if len(fn_phish):
                    show_df(fn_phish[err_cols].rename(columns=rename_map), hide_index=True)
                else:
                    st.success("Không bỏ sót email phishing nào trong tập kiểm thử này.")
            with et2:
                if len(fp_ham):
                    show_df(fp_ham[err_cols].rename(columns=rename_map), hide_index=True)
                else:
                    st.success("Không có thư hợp lệ (ham) nào bị báo nhầm thành phishing.")
            with et3:
                if len(all_err):
                    show_df(all_err[err_cols].rename(columns=rename_map), hide_index=True)
                else:
                    st.success("Mô hình đạt độ chính xác 100% trên lô kiểm thử này.")


# ------------------------------------------------------------------ TAB 3: Kiểm tra URL
def load_preset_urls():
    st.session_state["urls_in"] = PRESET_URLS


def tab_url(cfg):
    lcols = label_colors()
    acc = accent_color()
    st.caption(
        "Phân tích tĩnh cấu trúc URL hoàn toàn cục bộ: phát hiện mạo danh thương hiệu (typosquatting, punycode `xn--`, "
        "subdomain giả), IP trực tiếp, URL rút gọn và chấm điểm bằng 23 đặc trưng RandomForest."
    )
    with st.container(border=True):
        c_h1, c_h2 = st.columns([2.3, 1])
        c_h1.markdown('<div class="card-label" style="margin-top:6px"><span>Danh sách URL cần quét (mỗi dòng một địa chỉ)</span></div>', unsafe_allow_html=True)
        stretch_button(c_h2, "⚡ Nạp 7 URL mẫu an ninh mạng", on_click=load_preset_urls, key="url_preset_btn")
        txt = st.text_area(
            "Danh sách URL",
            height=155,
            key="urls_in",
            label_visibility="collapsed",
            placeholder="https://vietcombank-xacthuc.top/login\nhttps://www.vietcombank.com.vn/\nhttp://103.5.6.7/momo/login.php",
        )
        c_go, _ = st.columns([1, 2.8])
        go = stretch_button(c_go, "Quét & Chấm điểm URL", type="primary", key="url_btn")

    if go:
        urls = [u.strip() for u in txt.splitlines() if u.strip()]
        if not urls:
            st.warning("Hãy nhập ít nhất một URL hoặc bấm nạp 7 URL mẫu.")
            return
        um = get_url_model() if cfg["url_method"] != "rules" else None
        if cfg["url_method"] != "rules" and um is None:
            st.info("Chưa có mô hình URL (`models/url_model.joblib`) — đang chấm điểm bằng bộ luật.")
        res = analyze_urls(urls, cfg["url_method"], um)
        n_high = sum(1 for u in res if u["score"] >= 0.6)
        n_med = sum(1 for u in res if 0.3 <= u["score"] < 0.6)
        n_low = sum(1 for u in res if u["score"] < 0.3)
        section("Kết quả phân tích URL", f"Cơ chế: {cfg['url_method']} · {len(res)} liên kết")
        kpis([
            ("Tổng URL", len(res), "đã kiểm tra", acc),
            ("Nguy cơ cao (≥0.60)", n_high, "nghi vấn lừa đảo", lcols["phishing"]),
            ("Cần lưu ý (0.30–0.59)", n_med, "kiểm tra thêm", lcols["spam"]),
            ("Nguy cơ thấp (<0.30)", n_low, "không thấy dấu hiệu luật", lcols["ham"]),
        ])
        render_url_cards(res, show_features=True)
        st.caption(
            "Lưu ý an ninh mạng: Hệ thống phân tích tĩnh chuỗi ký tự URL cục bộ (không truy cập trang đích, không theo redirect). "
            "URL điểm thấp chưa đảm bảo tuyệt đối trang đích an toàn."
        )


# ------------------------------------------------------------------ TAB 4: Adversarial QA Lab
def tab_adversarial(model_key, model_ok):
    lcols = label_colors()
    acc = accent_color()
    mpal = model_palette()
    st.caption(
        "Phòng thí nghiệm kiểm thử tấn công né tránh (Adversarial Evasion QA): mô phỏng 5 kỹ thuật kẻ tấn công thường dùng "
        "nhằm qua mặt bộ lọc email tiếng Việt và đo độ bền trực tiếp trên các mô hình."
    )
    with st.container(border=True):
        default_ev = (
            "Kính gửi Quý khách, tài khoản Vietcombank của bạn bị tạm khóa do phát hiện giao dịch bất thường. "
            "Vui lòng xác thực thông tin và nhập mã OTP trong vòng 24 giờ tại https://vietcombank-xacthuc.top/login ngay lập tức."
        )
        txt = st.text_area("Email gốc dùng để kiểm thử né tránh", value=default_ev, height=130, key="adv_text")
        c1, c2 = st.columns([1.2, 2.2])
        go = stretch_button(c1, "Chạy kiểm thử tấn công né tránh", type="primary", key="adv_btn")
        run_all = c2.checkbox("So sánh đồng thời trên tất cả mô hình đã huấn luyện", value=True)

    if go:
        if not txt.strip():
            st.warning("Hãy nhập nội dung email gốc.")
            return
        av = available_models(MODELS_DIR)
        keys = [k for k, (_, ok) in av.items() if ok] if run_all else ([model_key] if model_ok else [])
        if not keys:
            st.error("Chưa có mô hình nào được huấn luyện.")
            return

        variants = [("Gốc (Clean)", "clean", txt)] + [(PERTURBATION_VI[p], p, perturb(txt, p)) for p in PERTURBATIONS]
        with st.spinner("Đang mô phỏng 5 kỹ thuật né tránh trên các mô hình..."):
            rows = []
            for k in keys:
                m = get_model(k)
                pi = list(m.labels).index("phishing")
                masked = [mask_text(v_txt) for _, _, v_txt in variants]
                probs = m.predict_proba(masked)
                base_pred = m.labels[int(np.argmax(probs[0]))]
                base_p = float(probs[0, pi])
                for idx, (v_name, v_code, _) in enumerate(variants):
                    pred = m.labels[int(np.argmax(probs[idx]))]
                    p_phish = float(probs[idx, pi])
                    status = "Mốc gốc" if idx == 0 else ("✅ Giữ vững" if pred == base_pred else "🚨 Bị né tránh")
                    rows.append({
                        "Mô hình": MODEL_DISPLAY[k],
                        "Kỹ thuật tấn công": v_name,
                        "Dự đoán": LABEL_VI[pred],
                        "P(phishing)": p_phish,
                        "Δ P(phishing)": p_phish - base_p,
                        "Trạng thái QA": status,
                    })

        df_adv = pd.DataFrame(rows)
        bypassed = int((df_adv["Trạng thái QA"] == "🚨 Bị né tránh").sum())
        total_attacks = int((df_adv["Trạng thái QA"] != "Mốc gốc").sum())
        section("Kết quả kiểm thử độ bền trước tấn công né tránh", f"{len(keys)} mô hình × 5 kỹ thuật")
        kpis([
            ("Số mô hình kiểm thử", len(keys), "so sánh trực tiếp", acc),
            ("Kịch bản tấn công", total_attacks, "5 kỹ thuật × số mô hình", "#4f46e5" if is_light_mode() else "#818cf8"),
            ("Giữ vững dự đoán", total_attacks - bypassed, f"{(total_attacks - bypassed) / max(total_attacks, 1):.1%} bền vững", lcols["ham"]),
            ("Bị vượt qua (Bypass)", bypassed, "cần bổ sung phòng thủ", lcols["phishing"] if bypassed else lcols["ham"]),
        ])

        with st.container(border=True):
            st.markdown('<div class="card-label" style="margin-bottom:4px"><span>Biểu đồ xác suất P(phishing) qua từng kỹ thuật né tránh</span></div>', unsafe_allow_html=True)
            order_tech = [v[0] for v in variants]
            adv_chart = (
                alt.Chart(df_adv)
                .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5)
                .encode(
                    x=alt.X("Kỹ thuật tấn công:N", sort=order_tech, title=None, axis=alt.Axis(labelAngle=-12)),
                    xOffset="Mô hình:N",
                    y=alt.Y("P(phishing):Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%"), title="P(phishing)"),
                    color=alt.Color("Mô hình:N", scale=alt.Scale(domain=list(mpal.keys()), range=list(mpal.values()))),
                    tooltip=[
                        "Mô hình:N",
                        "Kỹ thuật tấn công:N",
                        alt.Tooltip("P(phishing):Q", format=".1%"),
                        alt.Tooltip("Δ P(phishing):Q", format="+.1%"),
                        "Trạng thái QA:N",
                    ],
                )
            )
            show_altair(style_altair(adv_chart, height=280))

        show_df(df_adv.style.format({"P(phishing)": "{:.2%}", "Δ P(phishing)": "{:+.2%}"}), hide_index=True)
        with st.expander("Xem văn bản đã biến đổi bởi 5 kỹ thuật né tránh"):
            for v_name, _, v_txt in variants[1:]:
                st.markdown(f"**{v_name}**")
                st.code(v_txt, language="text")


# ------------------------------------------------------------------ TAB 5: Đánh giá mô hình
def tab_metrics():
    M = read_metrics()
    if not M:
        st.info("Chưa có tệp báo cáo `models/metrics_*.json`. Chạy `python train_baselines.py` và `python train_phobert.py` để tạo.")
        return

    lt = is_light_mode()
    lcols = label_colors(lt)
    acc = accent_color(lt)
    mpal = model_palette(lt)

    best_key = max(M, key=lambda k: M[k]["test"]["macro_f1"])
    section("Bảng xếp hạng Mô hình (Tập Test)", f"{len(M)} mô hình đã đánh giá")
    cols = st.columns(len(M), gap="medium")
    for c, (k, m) in zip(cols, M.items()):
        t = m["test"]
        v = m.get("val", {})
        is_best = k == best_key
        badge = '<span class="best-badge">★ Tốt nhất</span>' if is_best else ""
        with c:
            st.markdown(
                f'<article class="model-card {"best" if is_best else ""}">'
                f'<div class="model-card-head"><h3>{MODEL_DISPLAY[k]}</h3>{badge}</div>'
                f'<div class="model-grid">'
                f'<div class="model-stat"><div class="sl">Test Macro-F1</div><div class="sv" style="color:{acc}">{t["macro_f1"]:.2%}</div><div class="ss">Val: {v.get("macro_f1", 0):.2%}</div></div>'
                f'<div class="model-stat"><div class="sl">Test Accuracy</div><div class="sv">{t["accuracy"]:.2%}</div><div class="ss">n = {t["n"]}</div></div>'
                f'<div class="model-stat"><div class="sl">Recall Phishing</div><div class="sv" style="color:{lcols["phishing"]}">{t["per_class"]["phishing"]["recall"]:.2%}</div><div class="ss">Prec: {t["per_class"]["phishing"]["precision"]:.2%}</div></div>'
                f'<div class="model-stat"><div class="sl">FPR ham→phish</div><div class="sv" style="color:{lcols["ham"]}">{t["fpr_ham_as_phishing"]:.2%}</div><div class="ss">Val: {v.get("fpr_ham_as_phishing", 0):.2%}</div></div>'
                f'</div>'
                f'<div class="model-foot"><span>Train time</span><span>{m.get("train_time_sec", float("nan")):.1f}s</span></div>'
                f'</article>',
                unsafe_allow_html=True,
            )

    rows = []
    for k, m in M.items():
        t, v = m["test"], m.get("val", {})
        rows.append({
            "Mô hình": MODEL_DISPLAY[k],
            "Val Macro-F1": v.get("macro_f1", np.nan),
            "Val FPR (ham→phish)": v.get("fpr_ham_as_phishing", np.nan),
            "Test Accuracy": t["accuracy"],
            "Test Macro-F1": t["macro_f1"],
            "Test Recall Phishing": t["per_class"]["phishing"]["recall"],
            "Test Precision Phishing": t["per_class"]["phishing"]["precision"],
            "Test FPR (ham→phish)": t["fpr_ham_as_phishing"],
            "Train (s)": m.get("train_time_sec", np.nan),
        })
    with st.expander("Bảng tổng hợp đầy đủ (Validation & Test)", expanded=True):
        pct_cols = [c for c in rows[0] if c not in ("Mô hình", "Train (s)")]
        show_df(pd.DataFrame(rows).style.format({c: "{:.2%}" for c in pct_cols} | {"Train (s)": "{:.1f}"}), hide_index=True)

    rb_all = {MODEL_DISPLAY[k]: m["robustness"] for k, m in M.items() if m.get("robustness")}
    if rb_all:
        section("So sánh độ bền trước tấn công né tránh", "Macro-F1 trên tập Test")
        rb_records = []
        tech_order = ["Gốc (Clean)"] + [PERTURBATION_VI[p] for p in PERTURBATIONS]
        for m_name, rb in rb_all.items():
            if "clean" in rb:
                rb_records.append({"Mô hình": m_name, "Biến đổi": "Gốc (Clean)", "Macro-F1": float(rb["clean"])})
            for p in PERTURBATIONS:
                if p in rb:
                    rb_records.append({"Mô hình": m_name, "Biến đổi": PERTURBATION_VI[p], "Macro-F1": float(rb[p])})
        df_rb = pd.DataFrame(rb_records)
        with st.container(border=True):
            rb_chart = (
                alt.Chart(df_rb)
                .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5)
                .encode(
                    x=alt.X("Biến đổi:N", sort=tech_order, title=None, axis=alt.Axis(labelAngle=-12)),
                    xOffset="Mô hình:N",
                    y=alt.Y("Macro-F1:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%"), title="Macro-F1"),
                    color=alt.Color("Mô hình:N", scale=alt.Scale(domain=list(mpal.keys()), range=list(mpal.values()))),
                    tooltip=["Mô hình:N", "Biến đổi:N", alt.Tooltip("Macro-F1:Q", format=".2%")],
                )
            )
            show_altair(style_altair(rb_chart, height=295))

    section("Phân tích chuyên sâu từng mô hình", "Confusion Matrix · Per-Source · Ablation · Learning Curves")
    key = st.segmented_control(
        "Chọn mô hình",
        list(M),
        default=best_key,
        format_func=lambda k: MODEL_DISPLAY[k],
        label_visibility="collapsed",
    ) or best_key
    m = M[key]
    labels = m["test"]["labels"]

    c1, c2 = st.columns([1.05, 1.15], gap="large")
    with c1:
        with st.container(border=True):
            show_altair(chart_confusion_altair(m["test"]["confusion"], labels, f"Ma trận nhầm lẫn Test · {MODEL_DISPLAY[key]}"))
    with c2:
        with st.container(border=True):
            st.markdown('<div class="card-label"><span>Độ chính xác theo nguồn dữ liệu (Test)</span></div>', unsafe_allow_html=True)
            src_df = pd.DataFrame([
                {"Nguồn dữ liệu": s, "Số mẫu": v["n"], "Accuracy": float(v["accuracy"])}
                for s, v in sorted(m["test"]["per_source_accuracy"].items())
            ])
            src_chart = (
                alt.Chart(src_df)
                .mark_bar(cornerRadiusEnd=6, color=acc, height=22)
                .encode(
                    x=alt.X("Accuracy:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%"), title="Accuracy"),
                    y=alt.Y("Nguồn dữ liệu:N", sort="-x", title=None),
                    tooltip=["Nguồn dữ liệu:N", "Số mẫu:Q", alt.Tooltip("Accuracy:Q", format=".2%")],
                )
            )
            show_altair(style_altair(src_chart, height=max(140, len(src_df) * 38 + 40)))
            show_df(src_df.style.format({"Accuracy": "{:.2%}"}), hide_index=True)
            st.caption("`synthetic`: email sinh theo kịch bản tiếng Việt · `translated_*`: email tiếng Anh dịch máy.")

    if m.get("url_fusion"):
        uf = m["url_fusion"]
        section("Ablation nhánh URL (Late Fusion)", f"{uf.get('n_emails_with_url', 0)} email có liên kết trong Test")
        uf_df = pd.DataFrame([
            {"Trọng số URL (w)": k.split("=")[1], **{a: round(b, 4) for a, b in v.items()}}
            for k, v in uf.items() if k.startswith("w=")
        ])
        show_df(uf_df, hide_index=True)
        st.caption(
            f"Chỉ dùng luật URL (ngưỡng ≥ 0.50 → phishing): recall phishing **{uf.get('url_only_phishing_recall', 0):.2%}**, "
            f"báo nhầm ham **{uf.get('url_only_ham_fpr', 0):.2%}**."
        )

    if m.get("history"):
        h = pd.DataFrame(m["history"])
        section("Đường cong huấn luyện (Learning Curves)", MODEL_DISPLAY[key])
        hc1, hc2 = st.columns(2, gap="large")
        with hc1:
            loss_cols = [c for c in ("train_loss", "val_loss") if c in h]
            if loss_cols:
                with st.container(border=True):
                    h_loss = h[["epoch"] + loss_cols].melt("epoch", var_name="Chỉ số", value_name="Loss")
                    ch_l = (
                        alt.Chart(h_loss)
                        .mark_line(point=True, strokeWidth=2.4)
                        .encode(
                            x=alt.X("epoch:Q", title="Epoch / Vòng"),
                            y=alt.Y("Loss:Q", title="Loss"),
                            color=alt.Color("Chỉ số:N", scale=alt.Scale(range=[acc, lcols["phishing"]])),
                            tooltip=["epoch:Q", "Chỉ số:N", alt.Tooltip("Loss:Q", format=".4f")],
                        )
                        .properties(title="Train Loss vs Val Loss")
                    )
                    show_altair(style_altair(ch_l, height=250))
        with hc2:
            metric_cols = [c for c in ("val_acc", "val_macro_f1") if c in h]
            if metric_cols:
                with st.container(border=True):
                    h_met = h[["epoch"] + metric_cols].melt("epoch", var_name="Chỉ số", value_name="Score")
                    ch_m = (
                        alt.Chart(h_met)
                        .mark_line(point=True, strokeWidth=2.4)
                        .encode(
                            x=alt.X("epoch:Q", title="Epoch / Vòng"),
                            y=alt.Y("Score:Q", scale=alt.Scale(zero=False), axis=alt.Axis(format="%"), title="Score"),
                            color=alt.Color("Chỉ số:N", scale=alt.Scale(range=["#4f46e5" if lt else "#818cf8", lcols["ham"]])),
                            tooltip=["epoch:Q", "Chỉ số:N", alt.Tooltip("Score:Q", format=".2%")],
                        )
                        .properties(title="Validation Accuracy & Macro-F1")
                    )
                    show_altair(style_altair(ch_m, height=250))


# ------------------------------------------------------------------ TAB 6: Nhật ký & SOC Playbook
def tab_history_and_playbook():
    lcols = label_colors()
    acc = accent_color()
    t_log, t_guide = st.tabs(["Nhật ký quét trong phiên", "Cẩm nang SOC & FAQ"])
    with t_log:
        h = st.session_state.get("history", [])
        if not h:
            st.markdown('<div class="empty-state">Chưa có lượt phân tích nào trong phiên làm việc này.</div>', unsafe_allow_html=True)
        else:
            df = pd.DataFrame(h[::-1])
            cnt = df["Nhãn"].value_counts()
            kpis(
                [("Tổng lượt quét", len(df), "trong phiên", acc)]
                + [(LABEL_SHORT[l], int(cnt.get(LABEL_VI[l], 0)), l, lcols[l]) for l in LABELS]
            )
            show_df(df, hide_index=True, height=340)
            c1, c2, _ = st.columns([1.1, 1.0, 1.6])
            c1.download_button(
                "⬇ Tải nhật ký SOC (CSV)",
                df.to_csv(index=False).encode("utf-8-sig"),
                "soc_audit_log.csv",
                "text/csv",
                width="stretch",
            )
            if stretch_button(c2, "Xóa nhật ký phiên", key="clear_hist"):
                st.session_state["history"] = []
                st.rerun()

    with t_guide:
        section("Quy trình xử lý sự cố Email nghi vấn (SOC Playbook)", "4 bước chuẩn hóa")
        st.markdown(
            '<section class="pb-grid" aria-label="Quy trình 4 bước SOC">'
            '  <article class="pb-card"><span class="pb-step">01</span><h3>Quét nội dung &amp; Đối chiếu đồng thuận</h3>'
            '    <p>Ưu tiên mô hình <strong>PhoBERT</strong> để hiểu ngữ cảnh tiếng Việt (như câu phủ định <em>“không cung cấp OTP”</em> trong cảnh báo IT thật) và bật đối chiếu chéo với Logistic Regression &amp; Naive Bayes.</p></article>'
            '  <article class="pb-card"><span class="pb-step">02</span><h3>Kiểm tra Bằng chứng Đa lớp</h3>'
            '    <p>Đối chiếu đồng thời vùng tô sáng <strong>XAI</strong>, địa chỉ URL đã <strong>defang</strong> (typosquatting, punycode, IP trực tiếp) và trạng thái <strong>SPF/DKIM/DMARC</strong> trên tệp <code>.eml</code>.</p></article>'
            '  <article class="pb-card"><span class="pb-step">03</span><h3>Xác minh độc lập (Out-of-Band)</h3>'
            '    <p>Với mọi yêu cầu chuyển tiền (BEC), đổi mật khẩu hay xác thực khẩn cấp, <strong>tạm dừng thao tác</strong> và gọi lại qua số tổng đài / kênh nội bộ đã biết trước.</p></article>'
            '  <article class="pb-card"><span class="pb-step">04</span><h3>Trích xuất IOC &amp; Báo cáo sự cố</h3>'
            '    <p>Dùng tab <strong>Trích xuất IOC (CTI)</strong> để xuất báo cáo JSON chứa URL đã defang, tên miền, IP, SĐT phục vụ chặn trên Firewall/Mail Gateway.</p></article>'
            '</section>',
            unsafe_allow_html=True,
        )
        section("Câu hỏi thường gặp & Minh bạch kỹ thuật", "FAQ")
        st.markdown(
            '<section class="faq-list" aria-label="Câu hỏi thường gặp">'
            '  <details open><summary>SOC Shield phân biệt email hợp lệ, thư rác và phishing bằng những mô hình nào?</summary>'
            '    <p>Hệ thống kết hợp mô hình ngôn ngữ sâu <strong>PhoBERT</strong> (tinh chỉnh cho tiếng Việt), hai mô hình mốc TF-IDF (<strong>Logistic Regression</strong> và <strong>Naive Bayes</strong>) cùng nhánh <strong>URL tĩnh (Luật + Random Forest 23 đặc trưng)</strong> với cơ chế Late Fusion có thể điều chỉnh trọng số.</p></details>'
            '  <details><summary>Phân tích URL có truy cập trang đích độc hại hoặc làm lộ dữ liệu không?</summary>'
            '    <p>Không. Nhánh URL chỉ phân tích tĩnh chuỗi ký tự hoàn toàn cục bộ trên máy chạy Streamlit, không mở kết nối mạng ra ngoài, không theo chuyển hướng (redirect) và tự động defang URL (<code>hxxps://...</code>) trước khi hiển thị.</p></details>'
            '  <details><summary>Giới hạn của bộ dữ liệu huấn luyện hiện tại là gì?</summary>'
            '    <p>Bộ 6.521 email gồm thư tổng hợp theo kịch bản tiếng Việt và thư tiếng Anh dịch máy; bộ 3.200 URL cũng là dữ liệu tổng hợp. Cần tiếp tục kiểm chứng trên hộp thư thực tế có nhãn độc lập trước khi triển khai tự động chặn thư.</p></details>'
            '</section>',
            unsafe_allow_html=True,
        )


def main():
    avail = available_models(MODELS_DIR)
    url_ready = (MODELS_DIR / "url_model.joblib").exists()
    metrics_map = read_metrics()

    key, ok, cfg, explain, lt = sidebar(avail, metrics_map)
    st.markdown(build_css(lt), unsafe_allow_html=True)
    render_header(avail, url_ready)

    tabs = st.tabs([
        "🛡️ Phân tích Email",
        "📂 Quét Hàng loạt & QA",
        "🔗 Kiểm tra URL",
        "🧪 Kiểm thử Né tránh",
        "📊 Đánh giá Mô hình",
        "🕘 Nhật ký & Playbook",
    ])
    with tabs[0]:
        tab_single(key, ok, cfg, explain)
    with tabs[1]:
        tab_batch(key, ok, cfg)
    with tabs[2]:
        tab_url(cfg)
    with tabs[3]:
        tab_adversarial(key, ok)
    with tabs[4]:
        tab_metrics()
    with tabs[5]:
        tab_history_and_playbook()

    render_footer()


main()
