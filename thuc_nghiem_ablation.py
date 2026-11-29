"""
BASELINE VÀ ABLATION: kiểm chứng từng thành phần của hệ thống có thật sự cần thiết hay không.

Các câu hỏi được trả lời bằng số liệu (thay vì khẳng định):
  1. Hệ thống có hơn baseline đơn giản "đoán nhãn nhiều nhất" bao nhiêu?
  2. TF-IDF có hơn Bag-of-Words thuần (chỉ đếm từ) không?
  3. Dùng (1,2)-gram có hơn chỉ dùng unigram không?
  4. Tách từ bằng pyvi có giúp tiếng Việt không?            <- kết luận chính của đề tài
  5. Bỏ stopword có giúp không?

Cách làm: dùng đúng cách khử trùng lặp và chia train/test như so_sanh_mo_hinh.py. Mỗi cấu hình được đánh giá bằng
CV 5-fold trên tập train (cùng các fold cho mọi cấu hình nên so sánh theo cặp được) và một lần trên tập test.
Tham số mô hình giữ MẶC ĐỊNH ở mọi cấu hình để chỉ có MỘT yếu tố thay đổi mỗi lần.

Chạy:
    pip install pyvi
    python thuc_nghiem_ablation.py --lang vi
    python thuc_nghiem_ablation.py --lang en        # bản tiếng Anh (không có phần pyvi)
Kết quả: ket_qua/ablation_<lang>.md / .csv / .png
"""

import argparse
import os
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import cross_validate

from du_lieu import OUT_DIR, clean_texts, ensure_dirs, make_cv, md_table, prepare
from news_topic_classification import MODEL_NAMES, make_model, pyvi_available

warnings.filterwarnings("ignore")

# id: (vectorizer, ngram_range, tách từ pyvi, bỏ stopword, mô tả)
CONFIGS = {
    "A": ("count", (1, 1), True, True, "BoW (đếm từ), unigram, pyvi"),
    "B": ("tfidf", (1, 1), True, True, "TF-IDF, unigram, pyvi"),
    "C": ("tfidf", (1, 2), True, True, "TF-IDF, (1,2)-gram, pyvi [HỆ THỐNG CHÍNH]"),
    "D": ("count", (1, 1), False, True, "BoW, unigram, KHÔNG pyvi"),
    "E": ("tfidf", (1, 1), False, True, "TF-IDF, unigram, KHÔNG pyvi"),
    "F": ("tfidf", (1, 2), False, True, "TF-IDF, (1,2)-gram, KHÔNG pyvi"),
    "G": ("tfidf", (1, 2), True, False, "TF-IDF, (1,2)-gram, pyvi, GIỮ stopword"),
    "H": ("count", (1, 2), True, True, "BoW, (1,2)-gram, pyvi"),
}
# (tên so sánh, cấu hình A, cấu hình B)  -> hiệu F1(A) - F1(B)
COMPARISONS = [
    ("Tách từ pyvi (bigram): C - F", "C", "F"),
    ("Tách từ pyvi (unigram): B - E", "B", "E"),
    ("Bigram so với unigram (có pyvi): C - B", "C", "B"),
    ("Bigram so với unigram (không pyvi): F - E", "F", "E"),
    ("TF-IDF so với BoW (bigram): C - H", "C", "H"),
    ("TF-IDF so với BoW (unigram): B - A", "B", "A"),
    ("Giữ stopword so với bỏ stopword: G - C", "G", "C"),
]
NEED_SEGMENT_OFF = {"D", "E", "F"}


def verdict(mean, std):
    if abs(mean) <= std:
        return "không rõ rệt (chênh lệch ≤ độ lệch chuẩn)"
    return "vế trái tốt hơn" if mean > 0 else "vế sau tốt hơn"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="tintuc.csv")
    ap.add_argument("--lang", default="vi", choices=["vi", "en"])
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--dup-threshold", type=float, default=0.6)
    ap.add_argument("--split", default="auto", choices=["auto", "time", "random"])
    ap.add_argument("--test-size", type=float, default=0.2)
    args = ap.parse_args()
    lang = args.lang
    ensure_dirs()

    if lang == "vi" and not pyvi_available():
        raise SystemExit("Chưa cài pyvi nên không so sánh được có/không tách từ. Chạy: pip install pyvi")

    data = prepare(args.csv, lang, args.dup_threshold, args.test_size, args.split)
    if data is None or len(data["df"]) < 60:
        raise SystemExit("Dữ liệu quá ít. Hãy chạy thu_thap_tin_tuc.py trước.")
    df, tr, te = data["df"], data["train"], data["test"]
    print(f"Dữ liệu {lang}: {len(df)} bài sau khử trùng lặp | chia {data['split_mode']}: train={len(tr)}, test={len(te)}")

    # chỉ giữ các cấu hình hợp lệ với ngôn ngữ (tiếng Anh không có tách từ)
    configs = {k: v for k, v in CONFIGS.items() if lang == "vi" or k not in NEED_SEGMENT_OFF}
    clean = {}
    for seg, stop in {(c[2], c[3]) for c in configs.values()}:
        clean[(seg, stop)] = clean_texts(df["text"], lang, segment=seg, stopwords=stop)
    base = clean[(True, True)]
    valid = (base.str.len() > 0).to_numpy()
    tr, te = tr[valid[tr]], te[valid[te]]
    y = df["label"]
    y_tr, y_te = y.iloc[tr], y.iloc[te]
    cv = make_cv(y_tr, args.folds, seed=42)          # CÙNG các fold cho mọi cấu hình -> so sánh theo cặp
    print(f"CV {cv.n_splits} fold\n")

    cv_scores, rows = {}, []
    # Baseline
    d = DummyClassifier(strategy="most_frequent")
    res = cross_validate(d, base.iloc[tr], y_tr, cv=cv, scoring={"f1": "f1_macro", "acc": "accuracy"})
    pred = d.fit(base.iloc[tr], y_tr).predict(base.iloc[te])
    rows.append({"Cấu hình": "Baseline (đoán nhãn nhiều nhất)", "Mô hình": "-",
                 "CV F1-macro": f"{res['test_f1'].mean():.4f} ± {res['test_f1'].std():.4f}",
                 "CV Accuracy": f"{res['test_acc'].mean():.4f} ± {res['test_acc'].std():.4f}",
                 "Test F1": round(f1_score(y_te, pred, average='macro', zero_division=0), 4),
                 "Test Acc": round(accuracy_score(y_te, pred), 4)})

    for cid, (vec, ng, seg, stop, desc) in configs.items():
        X = clean[(seg, stop)]
        label = desc if lang == "vi" else desc.replace(", pyvi", "")
        for name in MODEL_NAMES:
            print(f"[{cid}] {label} - {name}")
            model = make_model(name, vec, ng)
            res = cross_validate(model, X.iloc[tr], y_tr, cv=cv, scoring={"f1": "f1_macro", "acc": "accuracy"}, n_jobs=-1)
            pred = make_model(name, vec, ng).fit(X.iloc[tr], y_tr).predict(X.iloc[te])
            cv_scores[(cid, name)] = res["test_f1"]
            rows.append({"Cấu hình": f"{cid}: {label}", "Mô hình": name,
                         "CV F1-macro": f"{res['test_f1'].mean():.4f} ± {res['test_f1'].std():.4f}",
                         "CV Accuracy": f"{res['test_acc'].mean():.4f} ± {res['test_acc'].std():.4f}",
                         "Test F1": round(f1_score(y_te, pred, average="macro", zero_division=0), 4),
                         "Test Acc": round(accuracy_score(y_te, pred), 4)})

    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(OUT_DIR, f"ablation_{lang}.csv"), index=False, encoding="utf-8-sig")

    # So sánh theo cặp (cùng fold)
    comp_rows = []
    for title, a, b in COMPARISONS:
        if a not in configs or b not in configs:
            continue
        for name in MODEL_NAMES:
            diff = cv_scores[(a, name)] - cv_scores[(b, name)]
            comp_rows.append({"So sánh (F1-macro, vế trái - vế phải)": title, "Mô hình": name,
                              "Chênh lệch TB ± độ lệch chuẩn": f"{diff.mean():+.4f} ± {diff.std():.4f}",
                              "Nhận xét": verdict(diff.mean(), diff.std())})
    comp = pd.DataFrame(comp_rows)

    # Biểu đồ
    ids = list(configs)
    x = np.arange(len(ids))
    plt.figure(figsize=(11, 5.5))
    for i, name in enumerate(MODEL_NAMES):
        m = [cv_scores[(c, name)].mean() for c in ids]
        s = [cv_scores[(c, name)].std() for c in ids]
        plt.bar(x + (i - 1) * 0.27, m, 0.27, yerr=s, capsize=3, label=name)
    base_f1 = float(table.iloc[0]["CV F1-macro"].split(" ")[0])
    plt.axhline(base_f1, color="red", ls="--", lw=1, label="Baseline (nhãn nhiều nhất)")
    plt.xticks(x, ids)
    plt.xlabel("Cấu hình (A-H, xem bảng mô tả)")
    plt.ylabel("CV F1-macro (TB ± độ lệch chuẩn)")
    plt.title(f"Ablation - {'TIẾNG VIỆT' if lang == 'vi' else 'TIẾNG ANH'}")
    lo = max(0, min(cv_scores[k].mean() for k in cv_scores) - 0.1)
    plt.ylim(lo, 1)
    plt.legend(); plt.grid(axis="y", alpha=0.3); plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, f"ablation_{lang}.png"), dpi=150)
    plt.close()

    md = [f"# Baseline và ablation - {lang}\n",
          f"Dữ liệu: {len(df)} bài (đã khử trùng lặp, ngưỡng {args.dup_threshold}); chia {data['split_mode']}: "
          f"train={len(tr)}, test={len(te)}; CV {cv.n_splits} fold; tham số mô hình mặc định.\n",
          "## Kết quả từng cấu hình\n", md_table(table, index=False),
          "\n## So sánh theo cặp (cùng các fold)\n", md_table(comp, index=False),
          "\n*Quy tắc nhận xét:* nếu |chênh lệch trung bình| không lớn hơn độ lệch chuẩn của chênh lệch giữa các fold "
          "thì coi là không rõ rệt. Đây là quy tắc thực dụng, không phải kiểm định thống kê."]
    with open(os.path.join(OUT_DIR, f"ablation_{lang}.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    print("\n" + md_table(comp, index=False))
    print(f"\nĐã lưu {OUT_DIR}/ablation_{lang}.md, .csv, .png")


if __name__ == "__main__":
    main()
