#!/usr/bin/env python3
"""Fine-tune PhoBERT cho bài toán 3 nhãn (ham / spam / phishing). Có thanh tiến độ cho từng epoch và từng batch.

    python train_phobert.py                                   # GPU: ~ vài phút/epoch; CPU: rất chậm
    python train_phobert.py --max_len 128 --epochs 2 --train_limit 2000   # cấu hình nhẹ cho CPU
Kết quả: models/phobert/ (mô hình + app_config.json) và models/metrics_phobert.json
"""
import argparse, json, math, random, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from core.common import LABELS, LABEL2ID, augment_df, mask_text, perturb, segment_vi
from core.evaluation import full_report, save_report
from core.models import PhoBERTModel


def pick_device():
    if torch.cuda.is_available(): return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available(): return "mps"
    return "cpu"


def run_eval(model, loader, device, loss_fn):
    model.eval(); tot, ys, ps = 0.0, [], []
    with torch.no_grad():
        for b in tqdm(loader, desc="  đánh giá val", leave=False, position=1, dynamic_ncols=True):
            labels = b.pop("labels").to(device)
            logits = model(**{k: v.to(device) for k, v in b.items()}).logits.float()
            tot += loss_fn(logits, labels).item() * len(labels)
            ys.extend(labels.cpu().tolist()); ps.extend(logits.argmax(-1).cpu().tolist())
    return tot / len(ys), float(np.mean(np.array(ys) == np.array(ps))), float(f1_score(ys, ps, average="macro"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data"); ap.add_argument("--out_dir", default="models/phobert")
    ap.add_argument("--model_name", default="bkai-foundation-models/vietnamese-bi-encoder",
                    help="mô hình nền kiến trúc PhoBERT (mặc định mở trên HF; vinai/phobert-base cần đăng nhập HF)")
    ap.add_argument("--epochs", type=int, default=5); ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--grad_accum", type=int, default=1); ap.add_argument("--max_len", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-5); ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--warmup", type=float, default=0.1); ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--aug_frac", type=float, default=0.15); ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--adv_aug", type=float, default=0.15, help="tỷ lệ tăng cường đối kháng (uppercase, leetspeak) trên train")
    ap.add_argument("--label_smoothing", type=float, default=0.05, help="label smoothing giúp hiệu chỉnh xác suất và chống quá khớp")
    ap.add_argument("--seg", choices=["pyvi", "none"], default="pyvi", help="tách từ tiếng Việt cho PhoBERT")
    ap.add_argument("--train_limit", type=int, default=0, help="chỉ dùng N mẫu train (chạy thử / máy yếu)")
    ap.add_argument("--eval_limit", type=int, default=0, help="chỉ dùng N mẫu val/test (chạy thử)")
    ap.add_argument("--robust_rows", type=int, default=600, help="số mẫu test dùng đo độ bền (0 = bỏ qua)")
    ap.add_argument("--no_amp", action="store_true", help="tắt mixed precision (fp16) trên GPU")
    a = ap.parse_args()

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    device = pick_device(); use_amp = device == "cuda" and not a.no_amp
    print(f"Thiết bị: {device}" + (" (fp16)" if use_amp else ""))
    if device == "cpu":
        print("CẢNH BÁO: đang chạy bằng CPU, rất chậm. Nên thêm: --max_len 128 --epochs 2 --train_limit 2000 --batch_size 8")
    data, out = Path(a.data_dir), Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)

    # ---- dữ liệu
    tr, va, te = (pd.read_csv(data / f"{s}.csv") for s in ("train", "val", "test"))
    for d in (tr, va, te): d["text"] = d["text"].fillna(""); d["text_masked"] = d["text_masked"].fillna("")
    tr_base = tr.copy()
    tr = augment_df(tr_base, a.aug_frac, seed=a.seed)
    if a.adv_aug > 0:
        adv_parts = []
        for idx_k, kind in enumerate(("uppercase", "leetspeak")):
            part = tr_base.sample(frac=a.adv_aug / 2.0, random_state=a.seed + 101 + idx_k).copy()
            part["text"] = part["text"].map(lambda t, k=kind: perturb(t, k, seed=a.seed))
            part["text_masked"] = part["text"].map(mask_text)
            adv_parts.append(part)
        tr = pd.concat([tr] + adv_parts, ignore_index=True)
    if a.train_limit: tr = tr.sample(min(a.train_limit, len(tr)), random_state=a.seed).reset_index(drop=True)
    if a.eval_limit: va, te = va.head(a.eval_limit), te.head(a.eval_limit)
    prep = segment_vi if a.seg == "pyvi" else (lambda x: x)
    tqdm.pandas(desc="Tách từ")
    tr_txt = [prep(t) for t in tqdm(tr["text_masked"], desc="Tách từ (train)", dynamic_ncols=True)]
    va_txt = [prep(t) for t in tqdm(va["text_masked"], desc="Tách từ (val)", dynamic_ncols=True)]
    ytr, yva = tr["label"].map(LABEL2ID).tolist(), va["label"].map(LABEL2ID).tolist()
    print(f"train={len(tr_txt)} val={len(va_txt)} test={len(te)}")

    tok = AutoTokenizer.from_pretrained(a.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        a.model_name, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)), label2id=LABEL2ID).to(device)

    def collate(batch):
        texts, labels = zip(*batch)
        enc = tok(list(texts), truncation=True, max_length=a.max_len, padding=True, return_tensors="pt")
        enc["labels"] = torch.tensor(labels)
        return enc
    train_loader = DataLoader(list(zip(tr_txt, ytr)), batch_size=a.batch_size, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(list(zip(va_txt, yva)), batch_size=a.batch_size * 2, shuffle=False, collate_fn=collate)

    counts = np.bincount(ytr, minlength=len(LABELS)); w = counts.sum() / (len(LABELS) * np.maximum(counts, 1))
    loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float, device=device), label_smoothing=a.label_smoothing)
    no_decay = ["bias", "LayerNorm.weight"]
    params = [{"params": [p for n, p in model.named_parameters() if not any(x in n for x in no_decay)], "weight_decay": a.weight_decay},
              {"params": [p for n, p in model.named_parameters() if any(x in n for x in no_decay)], "weight_decay": 0.0}]
    opt = torch.optim.AdamW(params, lr=a.lr)
    steps_per_epoch = math.ceil(len(train_loader) / a.grad_accum)
    sched = get_linear_schedule_with_warmup(opt, int(a.warmup * steps_per_epoch * a.epochs), steps_per_epoch * a.epochs)
    try: scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    except Exception: scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    # ---- huấn luyện
    history, best_f1, bad, t0 = [], -1.0, 0, time.time()
    for epoch in tqdm(range(1, a.epochs + 1), desc="Tổng tiến độ (epoch)", position=0, dynamic_ncols=True):
        model.train(); run, n = 0.0, 0
        bar = tqdm(train_loader, desc=f"Epoch {epoch}/{a.epochs} [train]", position=1, leave=False, dynamic_ncols=True)
        opt.zero_grad()
        for step, b in enumerate(bar, 1):
            labels = b.pop("labels").to(device)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(**{k: v.to(device) for k, v in b.items()}).logits
            loss = loss_fn(logits.float(), labels) / a.grad_accum
            scaler.scale(loss).backward()
            if step % a.grad_accum == 0 or step == len(train_loader):
                scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt); scaler.update(); sched.step(); opt.zero_grad()
            run += loss.item() * a.grad_accum; n += 1
            bar.set_postfix(loss=f"{run / n:.4f}", lr=f"{sched.get_last_lr()[0]:.1e}")
        v_loss, v_acc, v_f1 = run_eval(model, val_loader, device, loss_fn)
        history.append(dict(epoch=epoch, train_loss=run / n, val_loss=v_loss, val_acc=v_acc, val_macro_f1=v_f1,
                            elapsed_min=(time.time() - t0) / 60))
        tqdm.write(f"Epoch {epoch}: train_loss={run/n:.4f} val_loss={v_loss:.4f} val_acc={v_acc:.4f} val_macroF1={v_f1:.4f}")
        if v_f1 > best_f1:
            best_f1, bad = v_f1, 0
            model.save_pretrained(out); tok.save_pretrained(out)
            tqdm.write(f"  -> lưu mô hình tốt nhất (macro-F1 = {v_f1:.4f})")
        else:
            bad += 1
            if bad >= a.patience: tqdm.write("Dừng sớm (val không cải thiện)."); break
    train_time = time.time() - t0
    (out / "app_config.json").write_text(json.dumps(
        {"labels": LABELS, "max_len": a.max_len, "seg": a.seg, "base_model": a.model_name}, ensure_ascii=False, indent=2), encoding="utf-8")
    del model, opt
    if device == "cuda": torch.cuda.empty_cache()

    # ---- đánh giá đầy đủ bằng đúng lớp mà app sẽ dùng
    print("Đánh giá trên val/test, độ bền và ablation URL ...")
    best = PhoBERTModel(out, batch_size=32)
    rep = full_report(best, va, te, robust_rows=a.robust_rows,
                      progress=lambda r: tqdm(r, desc="  suy luận", leave=False, dynamic_ncols=True),
                      extra={"train_time_sec": train_time, "history": history,
                             "params": {k: v for k, v in vars(a).items()}})
    save_report(rep, Path(a.out_dir).parent / "metrics_phobert.json")
    t = rep["test"]
    print(f"[PhoBERT] test: acc={t['accuracy']:.4f} macroF1={t['macro_f1']:.4f} "
          f"phishing recall={t['per_class']['phishing']['recall']:.4f} FPR(ham→phishing)={t['fpr_ham_as_phishing']:.4f}")
    print(f"Xong sau {train_time/60:.1f} phút huấn luyện. Chạy app: python -m streamlit run app.py")


if __name__ == "__main__":
    main()
