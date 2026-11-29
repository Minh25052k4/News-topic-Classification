"""
(TÙY CHỌN) FINE-TUNE PhoBERT ĐỂ SO SÁNH VỚI TF-IDF

Mục đích: cho thấy khoảng cách giữa phương pháp truyền thống (TF-IDF + SVM/NB/LR) và mô hình ngôn ngữ tiền huấn luyện
cho tiếng Việt (PhoBERT, vinai/phobert-base-v2), trên CÙNG dữ liệu, CÙNG cách khử trùng lặp, CÙNG tập test.

LƯU Ý QUAN TRỌNG
  - Script này CHƯA được chạy thử trong môi trường của người viết (cần tải mô hình ~500 MB và nên có GPU).
    Hãy chạy thử với --limit 200 --epochs 1 trước để chắc chắn môi trường ổn, rồi mới chạy đầy đủ.
  - Trên CPU, fine-tune vài nghìn bài có thể mất hàng giờ. Nên dùng Google Colab (GPU T4 miễn phí).
  - PhoBERT yêu cầu văn bản đã TÁCH TỪ. Ở đây dùng pyvi (xấp xỉ), tác giả PhoBERT khuyên dùng VnCoreNLP;
    nên nói rõ điều này trong báo cáo.

Cài đặt:   pip install torch transformers pyvi
Chạy:      python phobert_finetune.py --epochs 4
           python phobert_finetune.py --limit 200 --epochs 1      (chạy thử nhanh)
Kết quả:   ket_qua/phobert_vi.md (so sánh với ket_qua/ket_qua_so_sanh_vi.csv nếu đã chạy so_sanh_mo_hinh.py)
"""

import argparse
import copy
import os
import random
import re

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

from du_lieu import OUT_DIR, bootstrap_ci, ensure_dirs, md_table, prepare
from news_topic_classification import pyvi_available


def prep_text(text: str, max_words: int = 150) -> str:
    """Giữ nguyên chữ hoa/thường (PhoBERT phân biệt), bỏ URL, cắt ngắn rồi tách từ bằng pyvi."""
    from pyvi import ViTokenizer
    text = re.sub(r"http\S+|www\.\S+", " ", str(text))
    text = " ".join(text.split()[:max_words])
    return ViTokenizer.tokenize(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="tintuc.csv")
    ap.add_argument("--model", default="vinai/phobert-base-v2")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--dup-threshold", type=float, default=0.6)
    ap.add_argument("--split", default="auto", choices=["auto", "time", "random"])
    ap.add_argument("--limit", type=int, default=0, help="chỉ dùng N bài train (để chạy thử)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    ensure_dirs()

    try:
        import torch
        from torch.utils.data import DataLoader, TensorDataset
        from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
    except ImportError:
        raise SystemExit("Thiếu thư viện. Chạy: pip install torch transformers")
    if not pyvi_available():
        raise SystemExit("Cần pyvi để tách từ cho PhoBERT. Chạy: pip install pyvi")

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Thiết bị: {device}" + ("  (CPU rất chậm, nên dùng GPU/Colab)" if device == "cpu" else ""))

    data = prepare(args.csv, "vi", args.dup_threshold, 0.2, args.split)
    df, tr, te = data["df"], data["train"], data["test"]
    labels = sorted(df["label"].unique())
    l2i = {l: i for i, l in enumerate(labels)}
    print(f"{len(df)} bài | train={len(tr)} test={len(te)} | {len(labels)} nhãn | chia {data['split_mode']}")

    # tách thêm 10% của train làm validation để chọn epoch tốt nhất (KHÔNG dùng tập test để chọn)
    tr_fit, tr_val = train_test_split(tr, test_size=0.1, random_state=args.seed, stratify=df["label"].iloc[tr])
    if args.limit:
        tr_fit = tr_fit[:args.limit]

    tok = AutoTokenizer.from_pretrained(args.model)

    def encode(idx):
        texts = [prep_text(t) for t in df["text"].iloc[idx]]
        enc = tok(texts, truncation=True, max_length=args.max_len, padding="max_length", return_tensors="pt")
        y = torch.tensor([l2i[l] for l in df["label"].iloc[idx]])
        return TensorDataset(enc["input_ids"], enc["attention_mask"], y)

    print("Đang mã hóa văn bản (tách từ pyvi + tokenizer PhoBERT)...")
    ds_fit, ds_val, ds_te = encode(tr_fit), encode(tr_val), encode(te)

    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=len(labels)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    loader = DataLoader(ds_fit, batch_size=args.batch, shuffle=True)
    steps = len(loader) * args.epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)

    def predict(ds):
        model.eval()
        preds = []
        with torch.no_grad():
            for ids, mask, _ in DataLoader(ds, batch_size=64):
                logits = model(input_ids=ids.to(device), attention_mask=mask.to(device)).logits
                preds.append(logits.argmax(-1).cpu().numpy())
        return np.concatenate(preds)

    best_f1, best_state, history = -1, None, []
    for ep in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for ids, mask, y in loader:
            opt.zero_grad()
            out = model(input_ids=ids.to(device), attention_mask=mask.to(device), labels=y.to(device))
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            total += out.loss.item()
        pv = predict(ds_val)
        f1v = f1_score(ds_val.tensors[2].numpy(), pv, average="macro", zero_division=0)
        history.append({"epoch": ep, "loss": round(total / len(loader), 4), "val F1-macro": round(f1v, 4)})
        print(f"Epoch {ep}: loss={total / len(loader):.4f} | val F1-macro={f1v:.4f}")
        if f1v > best_f1:
            best_f1, best_state = f1v, copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})

    model.load_state_dict(best_state)
    y_te = ds_te.tensors[2].numpy()
    pred = predict(ds_te)
    acc, f1 = accuracy_score(y_te, pred), f1_score(y_te, pred, average="macro", zero_division=0)
    a_ci, f_ci = bootstrap_ci(y_te, pred, "accuracy"), bootstrap_ci(y_te, pred, "f1_macro")
    print(f"\nTẬP TEST: accuracy={acc:.4f} [{a_ci[0]:.3f}; {a_ci[1]:.3f}] | F1-macro={f1:.4f} [{f_ci[0]:.3f}; {f_ci[1]:.3f}]")

    rows = [{"Mô hình": "PhoBERT (fine-tune)", "Accuracy": f"{acc:.4f} [{a_ci[0]:.3f}; {a_ci[1]:.3f}]",
             "F1-macro": f"{f1:.4f} [{f_ci[0]:.3f}; {f_ci[1]:.3f}]"}]
    ref = os.path.join(OUT_DIR, "ket_qua_so_sanh_vi.csv")
    if os.path.exists(ref):
        r = pd.read_csv(ref, index_col=0)
        for name, row in r.iterrows():
            rows.append({"Mô hình": name, "Accuracy": f"{row['test_acc']:.4f}", "F1-macro": f"{row['test_f1']:.4f}"})
    md = ["# PhoBERT so với TF-IDF (tập test)\n",
          f"Cấu hình: {args.model}, {args.epochs} epoch, lr={args.lr}, batch={args.batch}, max_len={args.max_len}; "
          f"chọn epoch theo F1 trên validation (10% của train).\n",
          md_table(pd.DataFrame(rows), index=False), "\n## Quá trình huấn luyện\n",
          md_table(pd.DataFrame(history), index=False),
          "\nLưu ý: văn bản được tách từ bằng pyvi (xấp xỉ so với VnCoreNLP mà PhoBERT khuyến nghị)."]
    with open(os.path.join(OUT_DIR, "phobert_vi.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    print(f"Đã lưu {OUT_DIR}/phobert_vi.md")


if __name__ == "__main__":
    main()
