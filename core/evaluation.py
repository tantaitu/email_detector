"""Đánh giá mô hình: metric tổng thể, theo nguồn, độ bền trước nhiễu, ablation nhánh URL."""
from __future__ import annotations
import json
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from .common import LABELS, PERTURBATIONS, mask_text, perturb
from .urls import fuse_url, rule_score


def compute_metrics(y_true, y_pred, labels=LABELS):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    ham_i, ph_i = labels.index("ham"), labels.index("phishing")
    n_ham = cm[ham_i].sum()
    return {
        "n": int(len(y_true)), "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(p.mean()), "macro_recall": float(r.mean()), "macro_f1": float(f.mean()),
        "per_class": {l: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])}
                      for i, l in enumerate(labels)},
        "confusion": cm.tolist(), "labels": list(labels),
        "fpr_ham_as_phishing": float(cm[ham_i, ph_i] / n_ham) if n_ham else 0.0,
        "fpr_ham_as_any_bad": float((n_ham - cm[ham_i, ham_i]) / n_ham) if n_ham else 0.0,
    }


def predict_df(model, df, text_col="text_masked", progress=None):
    texts = df[text_col].tolist()
    try:
        probs = model.predict_proba(texts, progress=progress)
    except TypeError:
        probs = model.predict_proba(texts)
    return probs


def evaluate_model(model, df, text_col="text_masked", progress=None):
    probs = predict_df(model, df, text_col, progress)
    labels = list(model.labels)
    pred = [labels[i] for i in probs.argmax(1)]
    m = compute_metrics(df["label"].tolist(), pred, labels)
    d = df.assign(_ok=(np.array(pred) == df["label"].values))
    m["per_source_accuracy"] = {s: {"n": int(len(g)), "accuracy": float(g["_ok"].mean())} for s, g in d.groupby("source")}
    return m, probs


def evaluate_robustness(model, df, max_rows=600, progress=None):
    """Macro-F1 khi email bị biến đổi (bỏ dấu, thay ký tự, chèn khoảng trắng, viết hoa, chèn câu vô hại)."""
    sub = df.sample(min(len(df), max_rows), random_state=0) if len(df) > max_rows else df
    labels = list(model.labels)
    base = compute_metrics(sub["label"], [labels[i] for i in predict_df(model, sub, "text_masked").argmax(1)], labels)["macro_f1"]
    out = {"clean": base}
    for k in PERTURBATIONS:
        texts = [mask_text(perturb(t, k)) for t in sub["text"]]
        try: pr = model.predict_proba(texts, progress=progress)
        except TypeError: pr = model.predict_proba(texts)
        out[k] = compute_metrics(sub["label"], [labels[i] for i in pr.argmax(1)], labels)["macro_f1"]
    return out


def url_fusion_ablation(df, probs, labels, weights=(0.0, 0.1, 0.2, 0.3, 0.5)):
    """So sánh chỉ-văn-bản với văn-bản+URL (trộn muộn) trên các email có URL."""
    rows = []
    for i, u in enumerate(df["urls"]):
        urls = json.loads(u) if isinstance(u, str) and u else []
        rows.append(max([rule_score(x)[0] for x in urls]) if urls else None)
    idx = [i for i, s in enumerate(rows) if s is not None]
    if not idx: return {}
    y = df["label"].values[idx]
    res = {"n_emails_with_url": len(idx)}
    for w in weights:
        pred = []
        for i in idx:
            p = fuse_url(probs[i], rows[i], w, labels) if w > 0 else probs[i]
            pred.append(labels[int(np.argmax(p))])
        m = compute_metrics(y, pred, labels)
        res[f"w={w}"] = {"macro_f1": m["macro_f1"], "accuracy": m["accuracy"],
                         "phishing_recall": m["per_class"]["phishing"]["recall"], "fpr_ham_as_phishing": m["fpr_ham_as_phishing"]}
    # chỉ dùng URL: có URL đáng ngờ (>=0.5) -> phishing, ngược lại ham
    url_only = ["phishing" if rows[i] >= 0.5 else "ham" for i in idx]
    ph = np.array(y) == "phishing"
    res["url_only_phishing_recall"] = float(np.mean(np.array(url_only)[ph] == "phishing")) if ph.any() else 0.0
    res["url_only_ham_fpr"] = float(np.mean(np.array(url_only)[np.array(y) == "ham"] == "phishing")) if (np.array(y) == "ham").any() else 0.0
    return res


def full_report(model, val_df, test_df, extra=None, progress=None, robust_rows=600):
    val_m, _ = evaluate_model(model, val_df, progress=progress)
    test_m, test_probs = evaluate_model(model, test_df, progress=progress)
    rep = {"model": model.name, "val": val_m, "test": test_m,
           "robustness": evaluate_robustness(model, test_df, max_rows=robust_rows, progress=progress) if robust_rows > 0 else {},
           "url_fusion": url_fusion_ablation(test_df, test_probs, list(model.labels))}
    if extra: rep.update(extra)
    return rep


def save_report(rep, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=2)
