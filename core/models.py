"""Các mô hình phân loại văn bản (LR, Naive Bayes, PhoBERT) với giao diện thống nhất + giải thích."""
from __future__ import annotations
import json, re
from pathlib import Path

import numpy as np

from .common import LABELS, segment_vi

MODEL_DISPLAY = {"lr": "Logistic Regression (TF-IDF)", "nb": "Naive Bayes (TF-IDF)", "phobert": "PhoBERT (fine-tuned)"}
TOKEN_RE = re.compile(r"(?u)\b\w+\b")


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


# ------------------------------------------------------------------ giải thích bằng cách che từng đoạn (dùng cho mọi mô hình)
def occlusion_explain(predict_fn, units, target_idx, batch_size=16):
    """Đo mức giảm xác suất nhãn target khi bỏ từng đơn vị (từ/cụm từ). Điểm dương = đơn vị ủng hộ nhãn đó."""
    base = predict_fn([" ".join(units)])[0, target_idx]
    variants = [" ".join(units[:i] + units[i + 1:]) for i in range(len(units))]
    scores = []
    for b in range(0, len(variants), batch_size):
        probs = predict_fn(variants[b:b + batch_size])
        scores.extend(base - probs[:, target_idx])
    return float(base), np.array(scores)


class SklearnTextModel:
    """LR hoặc Naive Bayes trên TF-IDF từ 1-2 gram. File .joblib do train_baselines.py tạo ra."""

    def __init__(self, path, kind):
        import joblib
        bundle = joblib.load(path)
        self.vec, self.clf, self.kind = bundle["vectorizer"], bundle["clf"], kind
        self.labels = list(bundle.get("labels", LABELS))
        self.name = MODEL_DISPLAY[kind]
        self._feat = np.array(self.vec.get_feature_names_out())
        self._weights = self._class_weights()

    def _class_weights(self):
        # trọng số "ủng hộ lớp c so với các lớp còn lại": w_c - trung bình w_khác
        W = self.clf.coef_ if self.kind == "lr" else self.clf.feature_log_prob_
        K = W.shape[0]
        return np.stack([W[c] - (W.sum(axis=0) - W[c]) / (K - 1) for c in range(K)])

    def predict_proba(self, texts, progress=None):
        X = self.vec.transform(list(texts))
        return self.clf.predict_proba(X)

    def explain(self, text, target_idx, top_k=12, **_):
        """Đóng góp của từng từ vào nhãn target. Trả về (dict từ->điểm, danh sách top theo |điểm|)."""
        X = self.vec.transform([text])
        coo = X.tocoo()
        w = self._weights[target_idx]
        scores, feats = {}, {}
        for j, v in zip(coo.col, coo.data):
            contrib = float(v * w[j])
            name = self._feat[j]
            feats[name] = contrib
            toks = name.split(" ")
            for t in toks:                                  # bigram chia đều cho 2 từ thành phần (để tô màu từng từ)
                scores[t] = scores.get(t, 0.0) + contrib / len(toks)
        top = sorted(feats.items(), key=lambda kv: -abs(kv[1]))[:top_k]   # hiển thị cả cụm 2 từ ("tài khoản")
        return scores, top


class PhoBERTModel:
    """PhoBERT đã fine-tune (thư mục do train_phobert.py lưu)."""

    def __init__(self, model_dir, device=None, batch_size=16):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        d = Path(model_dir)
        cfg = json.loads((d / "app_config.json").read_text(encoding="utf-8"))
        self.labels, self.max_len, self.seg = cfg["labels"], cfg.get("max_len", 256), cfg.get("seg", "pyvi")
        self.device = device or ("cuda" if torch.cuda.is_available() else "mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(str(d))
        self.model = AutoModelForSequenceClassification.from_pretrained(str(d)).to(self.device).eval()
        self.batch_size, self.name = batch_size, MODEL_DISPLAY["phobert"]

    def _prep(self, t):
        return segment_vi(t) if self.seg == "pyvi" else t

    def predict_proba(self, texts, progress=None):
        torch = self.torch
        texts = [self._prep(t) for t in texts]
        out = []
        rng = range(0, len(texts), self.batch_size)
        if progress is not None: rng = progress(rng)
        with torch.no_grad():
            for b in rng:
                enc = self.tok(texts[b:b + self.batch_size], truncation=True, max_length=self.max_len,
                               padding=True, return_tensors="pt").to(self.device)
                out.append(torch.softmax(self.model(**enc).logits.float(), dim=-1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, len(self.labels)))

    def explain(self, text, target_idx, top_k=12, max_units=48, **_):
        """Giải thích bằng occlusion trên từ đã tách. Chậm hơn LR (mỗi đơn vị là một lần suy luận)."""
        words = self._prep(text).split()
        if len(words) > self.max_len: words = words[: self.max_len]   # phần bị cắt không ảnh hưởng mô hình
        group = max(1, int(np.ceil(len(words) / max_units)))
        units = [" ".join(words[i:i + group]) for i in range(0, len(words), group)]
        _, sc = occlusion_explain(self._raw_proba, units, target_idx)
        scores = {}
        for u, s in zip(units, sc):
            ws = u.split()
            for w in ws:
                w = w.replace("_", " ").lower()
                scores[w] = scores.get(w, 0.0) + float(s) / len(ws)
        top = sorted(scores.items(), key=lambda kv: -abs(kv[1]))[:top_k]
        return scores, top

    def _raw_proba(self, segmented_texts):
        """Như predict_proba nhưng văn bản đã được tách từ sẵn."""
        torch = self.torch
        out = []
        with torch.no_grad():
            for b in range(0, len(segmented_texts), self.batch_size):
                enc = self.tok(segmented_texts[b:b + self.batch_size], truncation=True, max_length=self.max_len,
                               padding=True, return_tensors="pt").to(self.device)
                out.append(torch.softmax(self.model(**enc).logits.float(), dim=-1).cpu().numpy())
        return np.concatenate(out)


def available_models(models_dir):
    """{key: (đường dẫn, trạng thái)} – key trong lr/nb/phobert."""
    d = Path(models_dir)
    return {
        "lr": (d / "lr_text.joblib", (d / "lr_text.joblib").exists()),
        "nb": (d / "nb_text.joblib", (d / "nb_text.joblib").exists()),
        "phobert": (d / "phobert", (d / "phobert" / "app_config.json").exists()),
    }


def load_model(key, models_dir):
    path, ok = available_models(models_dir)[key]
    if not ok:
        raise FileNotFoundError(f"Chưa có mô hình '{key}' tại {path}. Hãy chạy file huấn luyện tương ứng.")
    return PhoBERTModel(path) if key == "phobert" else SklearnTextModel(path, key)


def load_url_model(models_dir):
    import joblib
    from .urls import URLModel
    p = Path(models_dir) / "url_model.joblib"
    return URLModel(joblib.load(p)) if p.exists() else None
