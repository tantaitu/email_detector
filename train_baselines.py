#!/usr/bin/env python3
"""Huấn luyện Logistic Regression + Naive Bayes (TF-IDF) và mô hình URL (RandomForest).
Có thanh tiến độ (tqdm) cho từng giai đoạn và từng epoch.

    python train_baselines.py                # dùng data/train.csv, val.csv, test.csv
    python train_baselines.py --C 10 --max_epochs 80
"""
import argparse, copy, json, sys, time, warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, log_loss
from sklearn.naive_bayes import MultinomialNB
from tqdm import tqdm

from core.common import LABELS, LABEL2ID, augment_df
from core.evaluation import full_report, save_report
from core.models import SklearnTextModel
from core.urls import FEATURE_NAMES, url_features

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=FutureWarning)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data"); ap.add_argument("--models_dir", default="models")
    ap.add_argument("--C", type=float, default=10.0, help="độ mạnh (nghịch đảo regularization) của LR")
    ap.add_argument("--ngram_max", type=int, default=2, help="độ dài n-gram tối đa cho TF-IDF (mặc định 1..2)")
    ap.add_argument("--max_epochs", type=int, default=60); ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--aug_frac", type=float, default=0.15, help="tỷ lệ thêm bản bỏ dấu/viết thường vào train")
    ap.add_argument("--max_features", type=int, default=150000)
    a = ap.parse_args()
    data, out = Path(a.data_dir), Path(a.models_dir); out.mkdir(exist_ok=True, parents=True)
    t_all = time.time()

    stages = tqdm(total=7, desc="Tổng tiến độ", unit="bước", position=0, dynamic_ncols=True)
    def stage(msg): stages.set_postfix_str(msg); stages.update(0)

    # 1. dữ liệu
    stage("đọc dữ liệu")
    tr, va, te = (pd.read_csv(data / f"{s}.csv") for s in ("train", "val", "test"))
    for d in (tr, va, te): d["text_masked"] = d["text_masked"].fillna(""); d["text"] = d["text"].fillna("")
    tr_aug = augment_df(tr, a.aug_frac)
    tqdm.write(f"train={len(tr)} (+{len(tr_aug)-len(tr)} bản tăng cường) | val={len(va)} | test={len(te)}")
    stages.update(1)

    # 2. TF-IDF
    stage("TF-IDF")
    vec = TfidfVectorizer(ngram_range=(1, a.ngram_max), min_df=2, max_df=0.9, sublinear_tf=True, lowercase=True,
                          token_pattern=r"(?u)\b\w+\b", max_features=a.max_features)
    Xtr = vec.fit_transform(tqdm(tr_aug["text_masked"], desc="TF-IDF (fit train)", leave=False, position=1))
    Xva = vec.transform(va["text_masked"])
    ytr = tr_aug["label"].map(LABEL2ID).values; yva = va["label"].map(LABEL2ID).values
    tqdm.write(f"Số đặc trưng: {Xtr.shape[1]:,}")
    stages.update(1)

    # 3. Logistic Regression: huấn luyện theo từng epoch (warm start) để thấy loss/acc trực tiếp
    stage("Logistic Regression")
    t0 = time.time()
    lr = LogisticRegression(C=a.C, solver="saga", warm_start=True, max_iter=1, tol=0.0,
                            class_weight="balanced", random_state=0)
    best, best_loss, bad, history = None, 1e9, 0, []
    bar = tqdm(range(1, a.max_epochs + 1), desc="LR epoch", position=1, leave=False, dynamic_ncols=True)
    for ep in bar:
        lr.fit(Xtr, ytr)
        p = lr.predict_proba(Xva); vl = log_loss(yva, p, labels=[0, 1, 2]); acc = float((p.argmax(1) == yva).mean())
        tl = log_loss(ytr, lr.predict_proba(Xtr), labels=[0, 1, 2])
        history.append(dict(epoch=ep, train_loss=tl, val_loss=vl, val_acc=acc))
        bar.set_postfix(train_loss=f"{tl:.4f}", val_loss=f"{vl:.4f}", val_acc=f"{acc:.4f}")
        if vl < best_loss - 1e-4: best, best_loss, bad = copy.deepcopy(lr), vl, 0
        else:
            bad += 1
            if bad >= a.patience: bar.set_description("LR dừng sớm"); break
    bar.close(); lr = best
    lr_time = time.time() - t0
    stages.update(1)

    # 4. Naive Bayes: chọn alpha theo macro-F1 trên val
    stage("Naive Bayes")
    t0 = time.time(); best_nb, best_f1 = None, -1
    for alpha in tqdm([0.01, 0.03, 0.1, 0.3, 1.0], desc="NB alpha", position=1, leave=False):
        nb = MultinomialNB(alpha=alpha).fit(Xtr, ytr)
        f1 = f1_score(yva, nb.predict(Xva), average="macro")
        if f1 > best_f1: best_nb, best_f1 = nb, f1
    nb_time = time.time() - t0
    stages.update(1)

    # 5. mô hình URL
    stage("mô hình URL")
    url_info = {}
    up = data / "urls.csv"
    if up.exists():
        ud = pd.read_csv(up)
        X = np.array([[url_features(u)[k] for k in FEATURE_NAMES] for u in tqdm(ud["url"], desc="Đặc trưng URL", leave=False, position=1)], dtype=float)
        y = (ud["label"] == "phishing").astype(int).values
        m_tr, m_va = (ud["split"] == "train").values, (ud["split"] == "val").values
        rf = RandomForestClassifier(n_estimators=10, warm_start=True, random_state=0, n_jobs=-1, min_samples_leaf=2)
        for n in tqdm(range(10, 201, 10), desc="RandomForest (số cây)", position=1, leave=False):
            rf.n_estimators = n; rf.fit(X[m_tr], y[m_tr])
        acc = float((rf.predict(X[m_va]) == y[m_va]).mean())
        joblib.dump(rf, out / "url_model.joblib")
        url_info = {"val_accuracy": acc, "n_train": int(m_tr.sum()),
                    "note": "Huấn luyện trên URL tổng hợp theo quy tắc nên điểm cao không phản ánh URL thật."}
        tqdm.write(f"URL model: val acc = {acc:.4f}")
    stages.update(1)

    # 6. lưu
    stage("lưu mô hình")
    joblib.dump({"vectorizer": vec, "clf": lr, "labels": LABELS}, out / "lr_text.joblib")
    joblib.dump({"vectorizer": vec, "clf": best_nb, "labels": LABELS}, out / "nb_text.joblib")
    stages.update(1)

    # 7. đánh giá đầy đủ (val/test, theo nguồn, độ bền, ablation URL)
    stage("đánh giá")
    for key, secs, extra in (("lr", lr_time, {"history": history, "params": {"C": a.C, "ngram_max": a.ngram_max, "aug_frac": a.aug_frac, "max_features": a.max_features, "epochs_run": len(history)}}),
                             ("nb", nb_time, {"params": {"alpha": best_nb.alpha, "ngram_max": a.ngram_max, "aug_frac": a.aug_frac, "max_features": a.max_features}})):
        model = SklearnTextModel(out / f"{key}_text.joblib", key)
        rep = full_report(model, va, te, extra={"train_time_sec": secs, "url_model": url_info, **extra})
        save_report(rep, out / f"metrics_{key}.json")
        t = rep["test"]
        tqdm.write(f"[{model.name}] test: acc={t['accuracy']:.4f} macroF1={t['macro_f1']:.4f} "
                   f"phishing recall={t['per_class']['phishing']['recall']:.4f} FPR(ham→phishing)={t['fpr_ham_as_phishing']:.4f}")
    stages.update(1); stages.close()
    print(f"\nXong sau {(time.time()-t_all)/60:.1f} phút. Mô hình + metrics nằm trong '{out}/'.")


if __name__ == "__main__":
    main()
