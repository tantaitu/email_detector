<div align="center">

<img src="assets/logo-header.png" alt="SOC Shield Logo" width="84" height="84" />

# SOC Shield — Vietnamese Phishing & URL Threat Intelligence

**Defense-in-Depth NLP & Cybersecurity platform for detecting Vietnamese `ham`, `spam`, and `phishing` emails — powered by PhoBERT, TF-IDF ensembles, 23-feature static URL analysis, Adversarial NLP Defense, RFC 7489 DMARC Alignment, Explainable AI (XAI), and automated MITRE ATT&CK mapping.**

[![Python 3.10–3.12](https://img.shields.io/badge/Python-3.10--3.12-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch CUDA](https://img.shields.io/badge/PyTorch-CUDA%20%7C%20CPU-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![PhoBERT Macro-F1](https://img.shields.io/badge/PhoBERT%20Macro--F1-98.03%25-059669?style=flat-square)](#benchmark-snapshot)
[![Unit Tests](https://img.shields.io/badge/Tests-34%2F34%20Passing-2563EB?style=flat-square)](#running-the-test-suite)
[![Local Inference](https://img.shields.io/badge/Inference-100%25%20Local%20Zero--Trust-0F172A?style=flat-square)](#overall-architecture)
[![License: MIT](https://img.shields.io/badge/License-MIT-64748B?style=flat-square)](#license)

[Quick Start](#installation) · [Architecture](#overall-architecture) · [REST API](#rest-api-examples) · [Project Docs](docs/README.md) · [Roadmap](#roadmap)

</div>

---

## Table of Contents

1. [Introduction](#1-introduction)
2. [Key Features](#2-key-features)
3. [Overall Architecture](#3-overall-architecture)
4. [Installation](#4-installation)
5. [Running the Project](#5-running-the-project)
6. [Environment Configuration](#6-environment-configuration)
7. [Folder Structure](#7-folder-structure)
8. [Contribution Guidelines](#8-contribution-guidelines)
9. [License](#9-license)
10. [Roadmap](#10-roadmap)

---

## 1. Introduction

Email remains the #1 initial access vector for credential harvesting, brand impersonation, and Business Email Compromise (BEC). In Vietnam, phishing campaigns routinely impersonate domestic banks (*Vietcombank, BIDV, Techcombank*), e-wallets (*MoMo, ZaloPay*), tax/police agencies, and logistics providers—often stripping diacritics, injecting zero-width characters, or using leetspeak (`0TP`, `m@tkh@u`) to evade legacy keyword filters.

**SOC Shield** addresses this gap by combining **Vietnamese Natural Language Processing (NLP)** with practical **SOC Cybersecurity Forensics** in a **100% local, privacy-preserving** inference stack:

- **No external API calls required:** Sensitive emails never leave your workstation, and suspicious URLs are analyzed purely statically—never fetched or executed.
- **Fair multi-paradigm benchmarking:** Compares classical TF-IDF baselines (**Logistic Regression** & **Multinomial Naive Bayes**) against a fine-tuned Vietnamese Transformer (**PhoBERT** / `vietnamese-bi-encoder`) on the exact same leak-free split (`6,521` labeled emails).
- **Actionable SOC output:** Every prediction comes with token-level Explainable AI (XAI), defanged IOCs (`hxxps://...[.]top`), header authentication alignment, MITRE ATT&CK technique tags, and exportable JSON/CSV artifacts.

### Benchmark Snapshot

Evaluated on the held-out test set (`N = 1,129` emails: `374` ham, `345` spam, `410` phishing):

| Model | Test Accuracy | Macro-F1 | Phishing Recall | FPR (`ham → phishing`) | Train Time |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **PhoBERT (fine-tuned)** | **98.05%** | **98.03%** | 98.78% | 0.53% | 378.2s *(RTX 5060 GPU)* |
| **Naive Bayes (TF-IDF)** | 96.55% | 96.47% | **99.51%** | 1.87% | 0.02s *(CPU)* |
| **Logistic Regression (TF-IDF)** | 96.37% | 96.25% | 98.78% | **0.00%** | 0.11s *(CPU)* |

> **Data Transparency Note:** The 6,521-email corpus combines 3,204 scenario-generated Vietnamese emails (22 categories, unseen-template split) with 3,317 machine-translated emails (Nazario, Nigerian Fraud, SpamAssassin, Enron via NLLB-200) plus 3,200 synthetic URLs. Before enforcing automated blocking in production mail gateways, validate and recalibrate thresholds on an independent corpus of real-world Vietnamese organizational emails.

---

## 2. Key Features

### Multi-Model Vietnamese NLP & Consensus Engine
- **3-Class Classification (`ham` / `spam` / `phishing`):** Distinguishes marketing noise (`spam`) from high-severity credential theft (`phishing`) and tricky legitimate notices (*"hard ham"* such as real bank balance alerts or internal IT advisories).
- **3-Model Live Consensus:** Run PhoBERT, Logistic Regression, and Naive Bayes simultaneously on any email to surface model agreement and per-engine latency (`ms`).

### Adversarial NLP Defense Normalizer (*Attack vs. Defense*)
- Detects and neutralizes real-world evasion attacks prior to inference:
  - **Zero-Width Character Injection** (`\u200b`, `\u200c`, `\u200d`, `\ufeff`)
  - **Unicode Homoglyphs** (Cyrillic/Greek lookalikes mapped back to Latin/Vietnamese)
  - **Leetspeak Obfuscation** (`0TP → OTP`, `m@tkh@u → matkhau`, while safely preserving currency numbers & URLs)
  - **Split-Word Obfuscation** (`O.T.P → OTP`, `x-a-c t-h-u-c`)
  - **ALL-CAPS Normalization** (protects cased PhoBERT tokenizers from uppercase degradation)
- Built-in **Adversarial QA Lab** compares raw vs. defended confidence across 5 evasion techniques × 3 models (15 scenarios).

### Static URL Intelligence (23 Features + Auto-Defang)
- **Zero-network static inspection** combining explainable security heuristics and a 200-tree **Random Forest** classifier.
- Detects brand impersonation & **Levenshtein typosquatting** (`vietc0mbank`, `vietcornbank`), **Punycode (`xn--`)**, raw IP hosts, suspicious ports/TLDs (`.top`, `.xyz`, `.click`), URL shorteners, and executable paths (`.php`, `.exe`, `.apk`).
- Automatically **defangs** every displayed URL (`hxxps://vietcombank-xacthuc[.]top/login`) to prevent accidental analyst clicks.

### Email Header Forensics (RFC 7489) & HTML Spoofing Detection
- Parses `.eml`, `.txt`, and `.html` files to inspect both plain-text bodies and hidden HTML `<a href>` anchor mismatches.
- Audits **SPF / DKIM / DMARC** authentication results, **DMARC Alignment** (`From` domain vs. `Return-Path` and `DKIM-Signature d=`), **Display-Name Spoofing** against official Vietnamese brand domains, and `Reply-To` domain mismatches.

### Explainable AI (XAI) & Automated MITRE ATT&CK Mapping
- **Linear Models (LR/NB):** Exact per-token contribution from TF-IDF × class-weight contrast.
- **PhoBERT:** Context-aware phrase occlusion ($\Delta P$) highlighting exact trigger spans.
- Automatically maps detected signals to **MITRE ATT&CK** techniques (`T1566.002` Spearphishing Link, `T1598` Phishing for Information, `T1656` Impersonation, `T1027` Obfuscated Files/Info) and exports structured **IOC JSON (CTI)** bundles.

### Dual Web Interfaces & Batch QA Workbench
- **Primary SOC Shield Web UI (`web_app.py`):** Semantic HTML5/CSS3/Vanilla JS (`Poppins` + Heroicons, Light/Dark Mode, responsive Desktop/Tablet/Mobile, WCAG/SEO/AEO compliant) served via **Starlette + Uvicorn REST API**.
- **Streamlit Legacy UI (`app.py`):** Full-featured Python-native dashboard sharing the exact same `core/` engine.
- **Batch QA & FN/FP Inspector:** Scan `.csv` or multi-file `.eml` batches, compute Confusion Matrices & ground-truth KPIs, inspect False Negatives/False Positives, and export CSV reports.

---

## 3. Overall Architecture

SOC Shield implements a **5-layer Defense-in-Depth pipeline** where textual semantics, adversarial sanitization, static URL telemetry, and header authentication are evaluated in parallel and fused via configurable late fusion.

### System Pipeline

```mermaid
flowchart LR
    subgraph L1["1. Ingestion & Parsing"]
        A1["Text / 6 SOC Scenarios"]
        A2[".eml / .txt / .html / .csv"]
        A3["MIME & HTML Anchor Parser"]
        A1 --> A3
        A2 --> A3
    end

    subgraph L2["2. Adversarial Defense"]
        B1["Zero-Width & Homoglyph Strip"]
        B2["Leetspeak / Split-Word / CAPS Fix"]
        B3["Entity Masking: [URL], [PHONE]"]
        B1 --> B2 --> B3
    end

    subgraph L3["3. Parallel Detection Branches"]
        C1["NLP Classifiers\nPhoBERT · LogReg · NaiveBayes"]
        C2["Static URL Engine\n23 Features · Rules + RF (200)"]
        C3["Header Forensics (RFC 7489)\nSPF/DKIM/DMARC Align · Spoofing"]
        C4["Social Engineering & CTI\n6 Signals → MITRE ATT&CK"]
    end

    subgraph L4["4. Late Fusion & Triage"]
        D1["P'(phish) = (1-w)·P_text + w·s_url"]
        D2["SOC Threshold & Severity\nLOW / MEDIUM / CRITICAL"]
        D1 --> D2
    end

    subgraph L5["5. XAI & Interfaces"]
        E1["Token XAI Highlights\nIOC JSON · Defanged URLs"]
        E2["Starlette REST API\nSemantic HTML5 & Streamlit"]
    end

    A3 --> B1
    B3 --> C1
    A3 --> C2
    A3 --> C3
    B2 --> C4
    C1 --> D1
    C2 --> D1
    C3 --> D2
    C4 --> D2
    D2 --> E1
    D2 --> E2
```

### Real-Time Analysis Sequence (`/api/analyze`)

```mermaid
sequenceDiagram
    actor Analyst as SOC Analyst (Browser)
    participant API as Starlette API (web_app.py)
    participant Def as Adversarial Normalizer
    participant NLP as NLP Engine (PhoBERT / LR / NB)
    participant URL as Static URL Analyzer
    participant CTI as MITRE & XAI Engine

    Analyst->>API: POST /api/analyze (subject, body, headers, config)
    API->>Def: detect_obfuscation() + normalize_adversarial()
    Def-->>API: cleaned_text + obfuscation_flags
    par Multi-Branch Inference
        API->>NLP: predict_proba(masked_text) [+ 3-model consensus]
        API->>URL: score_urls(extracted_urls, mode="combined")
    end
    NLP-->>API: P_text(ham, spam, phishing) + latency_ms
    URL-->>API: max_url_score + 23 features + defanged IOCs
    API->>API: Late Fusion: P'(phish) = (1-w)·P_text + w·s_url
    API->>CTI: explain_tokens() + map_mitre_attack() + build_ioc_json()
    CTI-->>API: XAI highlights, MITRE tags, SOC recommendations
    API-->>Analyst: 200 OK JSON Verdict + Visual Evidence
```

### Late Fusion Formula

When an email contains one or more URLs and the URL branch is enabled, the final phishing probability blends text semantics with the highest static URL risk score $s_{\text{url}} \in [0, 1]$:

$$P'(\text{phishing}) = (1 - w) \cdot P_{\text{text}}(\text{phishing}) + w \cdot s_{\text{url}}$$

Remaining class probabilities (`ham`, `spam`) are proportionally re-normalized so all classes sum to `1.0`. Ablation benchmarks confirm $w \in [0.20, 0.30]$ provides the best balance—cutting Naive Bayes `ham → phishing` false positives from **4.7% down to 1.2%** while keeping Logistic Regression at **0.0% FPR** and **100% phishing recall** on URL-bearing emails.

---

## 4. Installation

### Prerequisites

- **Python:** `3.10` – `3.12` (recommended: `3.12`)
- **Hardware:**
  - *Baselines (LR / NB / URL RF):* Any modern CPU (trains in < 30 seconds).
  - *PhoBERT Fine-Tuning:* NVIDIA GPU with CUDA recommended (~6.3 min for 5 epochs in FP16); CPU fallback supported.
- **Git** and **pip**

### Step 1 — Clone the Repository

```bash
git clone https://github.com/<your-org>/email_detector.git
cd email_detector
```

### Step 2 — Create & Activate a Virtual Environment

**Linux / macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows (PowerShell):**
```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Step 3 — Install Dependencies

> **GPU Users (NVIDIA CUDA):** Install the CUDA-enabled PyTorch wheel from [pytorch.org](https://pytorch.org/get-started/locally/) **before** installing `requirements.txt`.

```bash
# Core ML, NLP (PhoBERT + pyvi), evaluation & Streamlit dependencies
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# Required for the primary SOC Shield Web UI (Starlette REST API + Uvicorn)
python -m pip install starlette uvicorn python-multipart
```

---

## 5. Running the Project

### 5.1 Train Models (Skip if `models/` already contains pre-trained artifacts)

**Train Classical Baselines + URL Random Forest (CPU, ~30s):**
```bash
python train_baselines.py
```

**Fine-Tune PhoBERT (GPU, ~6.3 min for 5 epochs in FP16):**
```bash
python train_phobert.py --epochs 5 --batch_size 16 --max_len 256 --adv_aug 0.15 --label_smoothing 0.05
```

**Lightweight PhoBERT Run (CPU / Low-VRAM Testing):**
```bash
python train_phobert.py --epochs 2 --batch_size 8 --max_len 128 --train_limit 2000 --eval_limit 400 --robust_rows 100
```

> Trained artifacts are saved to `models/` (`lr_text.joblib`, `nb_text.joblib`, `url_model.joblib`, `phobert/`, and `metrics_*.json`).

### 5.2 Launch the Primary Web App (SOC Shield Semantic HTML5 + Starlette)

```bash
python -m uvicorn web_app:app --host 0.0.0.0 --port 8501
```

Open **[http://localhost:8501](http://localhost:8501)** in your browser.

### 5.3 Launch the Alternative Streamlit Dashboard

```bash
python -m streamlit run app.py
```

### 5.4 REST API Examples

The Starlette backend exposes 8 JSON endpoints (`/` serves the web UI):

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Service health check |
| `GET` | `/api/bootstrap` | Loaded models, GPU/CPU device info, 6 scenarios, metrics |
| `POST` | `/api/parse-file` | Parse `.eml`/`.txt`/`.html` + SPF/DKIM/DMARC Alignment & anchor checks |
| `POST` | `/api/analyze` | Single-email inference, 3-model consensus, XAI, MITRE & IOC JSON |
| `POST` | `/api/analyze-urls` | Static 23-feature scoring & defanging for URL lists |
| `POST` | `/api/batch` | Bulk CSV / multi-file QA with Confusion Matrix & FN/FP inspector |
| `POST` | `/api/adversarial` | Attack vs. Defense simulation across 5 obfuscation techniques |

**Example 1 — Analyze a Suspicious Vietnamese Email:**
```bash
curl -s -X POST http://localhost:8501/api/analyze \
  -H "Content-Type: application/json" \
  -d '{
    "subject": "[Vietcombank] Canh bao tai khoan bi tam khoa",
    "body": "Kinh gui Quy khach, nhap ma 0TP ngay trong 24h tai https://vietcombank-xacthuc.top/login",
    "model": "phobert",
    "use_url": true,
    "url_mode": "combined",
    "url_weight": 0.30,
    "phish_threshold": 0.50,
    "explain": true,
    "consensus": true,
    "adversarial_defense": true
  }' | python -m json.tool
```

**Example 2 — Static URL Inspection:**
```bash
curl -s -X POST http://localhost:8501/api/analyze-urls \
  -H "Content-Type: application/json" \
  -d '{
    "urls": [
      "https://vietc0mbank-baomat.xyz/login",
      "http://103.5.6.7:8080/momo/login.php",
      "https://www.vietcombank.com.vn/"
    ],
    "mode": "combined"
  }' | python -m json.tool
```

### 5.5 Running the Test Suite

```bash
python tests/test_core.py
```

Verifies **34 automated checks**: text preprocessing, Adversarial Defense Normalizer (Zero-Width, Homoglyph, Leetspeak, Split-word, ALL-CAPS), 23 URL features & IOC defanging, `.eml` parsing (SPF/DKIM/DMARC Alignment & Display-Name Spoofing), MITRE ATT&CK mapping, and live LR/PhoBERT model inference.

---

## 6. Environment Configuration

SOC Shield works out of the box with zero mandatory secrets. For customized deployments, GPU selection, or Hugging Face caching, configure the following environment variables (e.g., via shell export or a local `.env` file):

```dotenv
# .env.example — Optional runtime & training configuration

# Ensure clean UTF-8 logs & tqdm progress bars on Windows terminals
PYTHONUTF8=1

# Pin GPU index for PhoBERT training/inference (set empty "" to force CPU)
CUDA_VISIBLE_DEVICES=0

# Local cache directory for Hugging Face models (vietnamese-bi-encoder / PhoBERT)
HF_HOME=./.cache/huggingface

# Optional Hugging Face token to avoid anonymous Hub rate limits on first download
HF_TOKEN=

# Optional Uvicorn / Streamlit server binding
APP_HOST=0.0.0.0
APP_PORT=8501
```

### Key Runtime & Training Parameters

| Scope | Parameter | Default | Description |
| :--- | :--- | :---: | :--- |
| **Inference (UI/API)** | `model` | `phobert` | Primary NLP engine: `phobert`, `lr`, or `nb` |
| **Inference (UI/API)** | `url_weight` ($w$) | `0.30` | Late-fusion weight for static URL risk (`0.00` – `0.50`) |
| **Inference (UI/API)** | `phish_threshold` | `0.50` | Probability cutoff to escalate email to `phishing` |
| **Inference (UI/API)** | `adversarial_defense` | `true` | Enable pre-inference Zero-Width/Homoglyph/Leetspeak normalizer |
| **Training (PhoBERT)** | `--model_name` | `bkai-foundation-models/vietnamese-bi-encoder` | Pre-trained Vietnamese Transformer checkpoint |
| **Training (PhoBERT)** | `--adv_aug` | `0.15` | Adversarial augmentation ratio during fine-tuning |
| **Training (PhoBERT)** | `--seg` | `pyvi` | Vietnamese word segmentation (`pyvi` or `none`) |

---

## 7. Folder Structure

```text
email_detector/
├── web_app.py                     # Primary Starlette + Uvicorn REST API & static web host
├── app.py                         # Alternative Streamlit dashboard (shares core/ engine)
├── train_baselines.py             # Train TF-IDF LR, Multinomial NB & 23-feature URL RF
├── train_phobert.py               # Fine-tune PhoBERT / vietnamese-bi-encoder (FP16 CUDA)
├── requirements.txt               # Python package dependencies
├── Bao_cao_De_tai_8_Phat_hien_Email_URL_Lua_dao_NLP.docx  # Complete project report (Vietnamese)
│
├── core/                          # Shared NLP, URL, Forensics & XAI engine
│   ├── common.py                  # Text cleaning, Adversarial Normalizer, .eml/DMARC parser, MITRE mapping
│   ├── models.py                  # Model loading, inference, late fusion & XAI (weights / occlusion)
│   ├── urls.py                    # 23 static URL features, brand typosquatting, rules, RF & defanging
│   └── evaluation.py              # Metrics, robustness suite & URL fusion ablation evaluator
│
├── web/                           # Primary SOC Shield Semantic HTML5 frontend
│   ├── index.html                 # WCAG/SEO/AEO semantic markup + JSON-LD structured data
│   ├── styles.css                 # Responsive Light/Dark design system (Poppins + Heroicons)
│   ├── app.js                     # Interactive client for all 6 SOC modules
│   └── assets/hero-shield.png     # Transparent 3D hero emblem
│
├── assets/                        # Brand logos (light/dark header & footer variants)
├── data/                          # Leak-free splits: train.csv (4,261), val.csv (1,131), test.csv (1,129), urls.csv
├── models/                        # Saved artifacts (*.joblib, phobert/, metrics_*.json)
├── samples/                       # Test artifacts (phishing_vcb.eml, ham_cong_viec.eml, spam_khuyen_mai.txt, mau_hang_loat.csv)
├── tests/
│   └── test_core.py               # 34 automated unit & integration tests
├── docs/                          # Extended technical docs (training, evaluation, security, system)
└── .vscode/                       # Pre-configured VS Code Run & Debug (F5) profiles
```

---

## 8. Contribution Guidelines

Contributions that improve Vietnamese phishing coverage, adversarial robustness, URL intelligence, or documentation are warmly welcome!

### Workflow

1. **Fork** the repository and create a feature branch from `main`:
   ```bash
   git checkout -b feat/your-feature-name
   ```
2. **Make clean, scoped changes** keeping `core/` framework-agnostic (no UI imports inside `core/`).
3. **Add or update tests** in `tests/test_core.py` and confirm all checks pass:
   ```bash
   python tests/test_core.py
   ```
4. **Follow Conventional Commits** for commit messages:
   - `feat(core): add Punycode confusable skeleton check`
   - `fix(web): prevent layout overflow on narrow mobile viewports`
   - `docs(readme): update PhoBERT benchmark numbers`
5. **Open a Pull Request** describing the motivation, test results, and screenshots for any UI changes.

### Security & Responsible Data Handling

- **Never commit real user PII** (live banking credentials, personal phone numbers, or private organizational `.eml` files) to `data/` or `samples/`.
- **Keep URL analysis strictly static:** Never add active HTTP fetching, DNS lookups, or headless browsing of untrusted URLs inside `core/urls.py`.
- **Defang all malicious indicators** (`hxxp`, `[.]`) in documentation, test fixtures, and issue reports.

---

## 9. License

This project is released under the **MIT License** for academic research, security education, and open-source development.

### Dataset & Pre-Trained Model Attributions

- **PhoBERT / Vietnamese-Bi-Encoder:** VinAI Research & BKAI Foundation Models (`vinai/phobert-base`, `bkai-foundation-models/vietnamese-bi-encoder`).
- **Machine Translation:** Meta AI NLLB-200 (`facebook/nllb-200-distilled-600M`).
- **Public Email Corpora:** Nazario Phishing Corpus, Apache SpamAssassin Public Corpus, Enron-Spam Dataset, and Kaggle Phishing Email Dataset.
- **Threat Framework:** MITRE ATT&CK® Enterprise Matrix.

---

## 10. Roadmap

| Version | Milestone | Status |
| :--- | :--- | :---: |
| **v1.0** | 3-class Vietnamese corpus (`6,521` emails), TF-IDF LR/NB + PhoBERT fine-tuning (`98.03%` Macro-F1), 23-feature URL engine | ✅ Shipped |
| **v1.5** | SOC Shield Semantic HTML5 + Starlette REST API, Light/Dark Mode, 6 SOC modules, Batch QA FN/FP inspector | ✅ Shipped |
| **v1.6** | Adversarial NLP Defense Normalizer (*Attack vs. Defense*), RFC 7489 DMARC Alignment + Display-Name Spoofing, MITRE ATT&CK + IOC JSON export | ✅ Shipped |
| **v2.0** | Curate 1,000+ real-world annotated Vietnamese phishing/ham emails for production calibration & shortcut elimination | 🔜 Planned |
| **v2.1** | Train URL classifier on live threat feeds (PhishTank / OpenPhish) + WHOIS/domain-age & TLS certificate features (opt-in mode) | 🔜 Planned |
| **v2.2** | Model distillation (`DistilPhoBERT` / ONNX INT8 quantization) for sub-20ms CPU inference & cross-lingual `XLM-RoBERTa` evaluation | 🔜 Planned |
| **v2.3** | Docker Compose deployment, GitHub Actions CI/CD, and Gmail/Outlook browser add-in integration | 🔜 Planned |

---

<div align="center">
<sub>Built with care for Cybersecurity & Vietnamese NLP Research — <b>SOC Shield (Topic 8 · Information Security)</b></sub>
</div>
