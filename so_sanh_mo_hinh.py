"""
SO SÁNH 3 MÔ HÌNH (Naive Bayes, Logistic Regression, Linear SVM) - THỰC NGHIỆM CHÍNH

Quy trình (trả lời các góp ý về thống kê):
  1. Khử trùng lặp gần đúng giữa các báo (cosine TF-IDF >= ngưỡng), giữ bài đến sớm nhất.
  2. Chia train/test THEO THỜI GIAN (20% bài mới nhất làm test) nếu dữ liệu có ngày; không thì chia ngẫu nhiên.
  3. Tinh chỉnh alpha (Naive Bayes) và C (Logistic Regression, Linear SVM) bằng GridSearchCV trên TẬP TRAIN
     (tập validation = các fold bên trong train). Tập test chỉ dùng MỘT LẦN ở bước cuối.
  4. Cross-validation 5-fold LỒNG NHAU (nested CV: tinh chỉnh nằm bên trong mỗi fold) -> trung bình ± độ lệch chuẩn.
  5. Baseline "đoán nhãn nhiều nhất" (DummyClassifier) để biết điểm số có ý nghĩa gì.
  6. Trên tập test: accuracy / F1-macro kèm khoảng tin cậy 95% (bootstrap) và so sánh cặp hai mô hình đứng đầu.
  7. Chọn mô hình theo F1-macro của nested CV (KHÔNG chọn theo tập test), huấn luyện lại 3 mô hình trên toàn bộ
     dữ liệu và lưu vào news_models.joblib cho giao diện.

Chạy:
    python so_sanh_mo_hinh.py --lang vi            # tiếng Việt (nên chạy trước)
    python so_sanh_mo_hinh.py --lang en            # tiếng Anh
    python so_sanh_mo_hinh.py --lang vi --no-nested   # chạy nhanh (bỏ nested CV, chỉ CV với tham số mặc định)
    python so_sanh_mo_hinh.py --dup-threshold 0.5 --split random   # thử ngưỡng khác / chia ngẫu nhiên

Kết quả nằm trong thư mục ket_qua/:  tong_hop_<lang>.md (bảng để chép vào báo cáo), *.csv, *.png, *.txt
"""

import argparse
import os
import warnings

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV, cross_validate

from du_lieu import (LABEL_DISPLAY, OUT_DIR, bootstrap_ci, clean_texts, ensure_dirs, make_cv, md_table,
                     paired_bootstrap_diff, prepare)
from news_topic_classification import (MODEL_NAMES, MODELS_PATH, PARAM_GRIDS, SITE_TOKENS, make_model, pyvi_available,
                                       show_top_words)

warnings.filterwarnings("ignore")

SCORING = {"accuracy": "accuracy", "f1_macro": "f1_macro",
           "precision_macro": "precision_macro", "recall_macro": "recall_macro"}
LANG_NAME = {"vi": "TIẾNG VIỆT", "en": "TIẾNG ANH"}


def grid_for(name):
    return {f"clf__{k}": v for k, v in PARAM_GRIDS[name].items()}


def pm(mean, std):
    return f"{mean:.4f} ± {std:.4f}"


def run_language(args, lang):
    ensure_dirs()
    print(f"\n{'=' * 70}\n{LANG_NAME[lang]}\n{'=' * 70}")
    if lang == "vi" and not pyvi_available():
        print("  [CẢNH BÁO] Chưa cài pyvi nên KHÔNG tách từ tiếng Việt. Chạy: pip install pyvi  rồi chạy lại.")
    data = prepare(args.csv, lang, args.dup_threshold, args.test_size, args.split)
    if data is None or len(data["df"]) < 60 or data["df"]["label"].nunique() < 2:
        print(f"[bỏ qua] Dữ liệu {LANG_NAME[lang]} quá ít (cần >= 60 bài). Hãy chạy: "
              f"python thu_thap_tin_tuc.py --lang {lang} --full")
        return None

    df, tr, te, dup = data["df"], data["train"], data["test"], data["dup"]
    print(f"  Bài sau khi khử trùng lặp: {dup['n_after']} (bỏ {dup['n_removed']}/{dup['n_before']} bài trùng gần đúng; "
          f"{dup['removed_cross_source']} cặp giữa hai báo khác nhau, {dup['removed_cross_label']} cặp khác nhãn)")
    print(f"  Cách chia train/test: {data['split_mode']} | train={len(tr)} test={len(te)}")
    print(data["stats"].to_string(), "\n")

    X = clean_texts(df["text"], lang, segment=True, stopwords=True)
    valid = (X.str.len() > 0).to_numpy()
    tr, te = tr[valid[tr]], te[valid[te]]
    y = df["label"]
    X_tr, y_tr, X_te, y_te = X.iloc[tr], y.iloc[tr], X.iloc[te], y.iloc[te]
    folds = args.folds
    outer = make_cv(y_tr, folds, seed=42)
    print(f"  Cross-validation: {outer.n_splits} fold")

    rows_cv, rows_test, best_params, test_pred, tuning_tables, cv_params = {}, {}, {}, {}, {}, {}

    # ---- Baseline: đoán nhãn xuất hiện nhiều nhất
    print("\n[Baseline] đoán nhãn nhiều nhất...")
    res = cross_validate(DummyClassifier(strategy="most_frequent"), X_tr, y_tr, cv=outer, scoring=SCORING)
    rows_cv["Baseline (nhãn nhiều nhất)"] = {k: (res[f"test_{k}"].mean(), res[f"test_{k}"].std()) for k in SCORING}
    dummy = DummyClassifier(strategy="most_frequent").fit(X_tr, y_tr)
    test_pred["Baseline (nhãn nhiều nhất)"] = dummy.predict(X_te)

    # ---- Ba mô hình: nested CV + tinh chỉnh + đánh giá test
    for name in MODEL_NAMES:
        print(f"\n[{name}]")
        if args.no_nested:
            print("  CV với tham số mặc định (không tinh chỉnh)...")
            res = cross_validate(make_model(name), X_tr, y_tr, cv=outer, scoring=SCORING, n_jobs=-1)
        else:
            print("  Nested CV (tinh chỉnh nằm bên trong mỗi fold)...")
            inner = make_cv(y_tr, min(3, folds), seed=7)
            gs_inner = GridSearchCV(make_model(name), grid_for(name), scoring="f1_macro", cv=inner, n_jobs=1)
            res = cross_validate(gs_inner, X_tr, y_tr, cv=outer, scoring=SCORING, n_jobs=-1, return_estimator=True)
            cv_params[name] = [{k.replace("clf__", ""): v for k, v in e.best_params_.items()}
                               for e in res["estimator"]]
        rows_cv[name] = {k: (res[f"test_{k}"].mean(), res[f"test_{k}"].std()) for k in SCORING}
        print(f"  CV F1-macro = {pm(*rows_cv[name]['f1_macro'])}")

        print("  Tinh chỉnh tham số trên tập train (validation = các fold trong train)...")
        gs = GridSearchCV(make_model(name), grid_for(name), scoring="f1_macro",
                          cv=make_cv(y_tr, folds, seed=11), n_jobs=-1, refit=True)
        gs.fit(X_tr, y_tr)
        best_params[name] = {k.replace("clf__", ""): v for k, v in gs.best_params_.items()}
        tab = pd.DataFrame(gs.cv_results_)
        tab = tab[[c for c in tab.columns if c.startswith("param_")] + ["mean_test_score", "std_test_score",
                                                                       "rank_test_score"]]
        tab.columns = [c.replace("param_clf__", "") for c in tab.columns]
        tuning_tables[name] = tab
        tab.to_csv(os.path.join(OUT_DIR, f"tuning_{lang}_{name.replace(' ', '_')}.csv"), index=False)
        print(f"  Tham số tốt nhất: {best_params[name]}")
        test_pred[name] = gs.predict(X_te)       # tập test chỉ được dùng ở đây, sau khi đã chọn xong tham số

    # ---- Đánh giá trên tập test (một lần) kèm khoảng tin cậy
    for name, pred in test_pred.items():
        acc, f1 = accuracy_score(y_te, pred), f1_score(y_te, pred, average="macro", zero_division=0)
        a_lo, a_hi = bootstrap_ci(y_te, pred, "accuracy")
        f_lo, f_hi = bootstrap_ci(y_te, pred, "f1_macro")
        rows_test[name] = {"accuracy": acc, "acc_ci": (a_lo, a_hi), "f1_macro": f1, "f1_ci": (f_lo, f_hi)}

    # ---- Chọn mô hình theo nested CV (không theo tập test)
    best = max(MODEL_NAMES, key=lambda n: (rows_cv[n]["f1_macro"][0], -rows_cv[n]["f1_macro"][1]))
    ranked = sorted(MODEL_NAMES, key=lambda n: -rows_cv[n]["f1_macro"][0])
    print(f"\n>>> MÔ HÌNH TỐT NHẤT ({LANG_NAME[lang]}) theo CV: {best}")
    d, lo, hi = paired_bootstrap_diff(y_te, test_pred[ranked[0]], test_pred[ranked[1]])
    pair_text = (f"Chênh lệch F1-macro trên tập test giữa {ranked[0]} và {ranked[1]}: {d:+.4f} "
                 f"(khoảng tin cậy 95%: {lo:+.4f} đến {hi:+.4f}) -> "
                 + ("khoảng này chứa số 0, CHƯA đủ bằng chứng để nói hai mô hình khác nhau."
                    if lo <= 0 <= hi else "khoảng này không chứa số 0, sự khác biệt có ý nghĩa thống kê."))
    print("  " + pair_text)

    # ---- Báo cáo từng lớp + ma trận nhầm lẫn của mô hình tốt nhất (trên tập test)
    report = classification_report(y_te, test_pred[best], zero_division=0)
    with open(os.path.join(OUT_DIR, f"bao_cao_tung_lop_{lang}.txt"), "w", encoding="utf-8") as f:
        f.write(f"{best} - tập test ({len(te)} bài)\n\n{report}")
    labels = sorted(y.unique())
    cm = confusion_matrix(y_te, test_pred[best], labels=labels)
    plt.figure(figsize=(9, 7))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
    plt.title(f"Ma trận nhầm lẫn - {best} ({LANG_NAME[lang]}, tập test)")
    plt.xlabel("Dự đoán"); plt.ylabel("Thực tế")
    plt.xticks(rotation=45, ha="right"); plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, f"confusion_matrix_{lang}.png"), dpi=150)
    plt.close()

    # ---- Từ khóa đặc trưng + cảnh báo rò rỉ (tên báo / tên thể loại)
    lr = make_model("Logistic Regression", params=best_params["Logistic Regression"]).fit(X_tr, y_tr)
    top = show_top_words(lr, n=10, verbose=False)
    flagged = audit_features(top, lang)
    with open(os.path.join(OUT_DIR, f"tu_khoa_{lang}.txt"), "w", encoding="utf-8") as f:
        for lab, words in top.items():
            f.write(f"{lab:14s}: {', '.join(words)}\n")
        f.write("\nKIỂM TRA RÒ RỈ QUA TỪ KHÓA:\n")
        f.write("\n".join(f"  {lab}: {w}  ({k})" for lab, w, k in flagged) or "  (không có)")
    sites = [(l, w) for l, w, k in flagged if k == "tên báo"]
    if sites:
        print(f"  [CẢNH BÁO RÒ RỈ] từ khóa đặc trưng là tên báo: {sites[:6]}")

    # ---- Biểu đồ
    plot_main(rows_cv, rows_test, lang, outer.n_splits)
    plot_tuning(tuning_tables, lang)

    # ---- Huấn luyện lại trên toàn bộ dữ liệu (train + test) với tham số đã chọn, để dùng trong giao diện
    idx_all = np.where(valid)[0]
    models = {n: make_model(n, params=best_params[n]).fit(X.iloc[idx_all], y.iloc[idx_all]) for n in MODEL_NAMES}
    bundle = {
        "models": models, "best": best,
        "f1": {n: float(rows_cv[n]["f1_macro"][0]) for n in MODEL_NAMES},
        "f1_std": {n: float(rows_cv[n]["f1_macro"][1]) for n in MODEL_NAMES},
        "acc": {n: float(rows_cv[n]["accuracy"][0]) for n in MODEL_NAMES},
        "test_f1": {n: float(rows_test[n]["f1_macro"]) for n in MODEL_NAMES},
        "best_params": best_params, "n_samples": int(len(idx_all)), "folds": int(outer.n_splits),
        "split_mode": data["split_mode"], "nested": not args.no_nested,
    }

    write_summary(lang, args, data, rows_cv, rows_test, best_params, cv_params, best, pair_text,
                  report, top, flagged, folds=outer.n_splits)
    return bundle


def audit_features(top_words: dict, lang: str):
    """Kiểm tra từ khóa đặc trưng. Trả về list (nhãn, từ, loại):
       'tên báo'     : từ là tên báo/trang web  -> dấu hiệu rò rỉ thật sự (mô hình bắt chữ thay vì nội dung)
       'tên thể loại': từ trùng tên thể loại    -> có thể là từ chủ đề tự nhiên, cần xem thêm kiem_tra_ro_ri.py
    """
    out = []
    names = {v.lower() for v in LABEL_DISPLAY[lang].values()}
    for lab, words in top_words.items():
        for w in words:
            wl = w.replace("_", " ").lower()
            if any(tok in wl for tok in SITE_TOKENS):
                out.append((lab, w, "tên báo"))
            elif wl in names:
                out.append((lab, w, "tên thể loại"))
    return out


def plot_main(rows_cv, rows_test, lang, n_folds):
    names = list(rows_cv)
    x = np.arange(len(names))
    cv_m = [rows_cv[n]["f1_macro"][0] for n in names]
    cv_s = [rows_cv[n]["f1_macro"][1] for n in names]
    te_m = [rows_test[n]["f1_macro"] for n in names]
    te_err = np.array([[rows_test[n]["f1_macro"] - rows_test[n]["f1_ci"][0],
                        rows_test[n]["f1_ci"][1] - rows_test[n]["f1_macro"]] for n in names]).T
    plt.figure(figsize=(10, 5.5))
    plt.bar(x - 0.2, cv_m, 0.4, yerr=cv_s, capsize=4, label=f"CV {n_folds}-fold (TB ± độ lệch chuẩn)")
    plt.bar(x + 0.2, te_m, 0.4, yerr=te_err, capsize=4, label="Tập test (khoảng tin cậy 95%)")
    plt.xticks(x, [n.replace(" (", "\n(") for n in names])
    plt.ylim(0, 1)
    plt.ylabel("F1-macro")
    plt.title(f"So sánh mô hình - {LANG_NAME[lang]}")
    plt.legend(); plt.grid(axis="y", alpha=0.3); plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, f"so_sanh_mo_hinh_{lang}.png"), dpi=150)
    plt.close()


def plot_tuning(tables, lang):
    fig, axes = plt.subplots(1, len(tables), figsize=(4.2 * len(tables), 3.8))
    for ax, (name, tab) in zip(np.atleast_1d(axes), tables.items()):
        pcol = [c for c in tab.columns if c not in ("mean_test_score", "std_test_score", "rank_test_score")][0]
        t = tab.sort_values(pcol)
        ax.errorbar(t[pcol].astype(float), t["mean_test_score"], yerr=t["std_test_score"], marker="o", capsize=3)
        ax.set_xscale("log"); ax.set_xlabel(pcol); ax.set_ylabel("F1-macro (validation)")
        ax.set_title(name); ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, f"tinh_chinh_tham_so_{lang}.png"), dpi=150)
    plt.close()


def write_summary(lang, args, data, rows_cv, rows_test, best_params, cv_params, best, pair_text,
                  report, top, flagged, folds):
    dup, df = data["dup"], data["df"]
    d0, d1 = data["date_range"]
    L = [f"# Kết quả thực nghiệm - {LANG_NAME[lang]}\n"]
    L.append("## 1. Dữ liệu\n")
    L.append(f"- Số bài sau khi khử trùng lặp gần đúng: **{dup['n_after']}** (bỏ {dup['n_removed']}/{dup['n_before']} bài; "
             f"ngưỡng cosine = {dup['threshold']}; {dup['removed_cross_source']} cặp giữa hai báo khác nhau; "
             f"{dup['removed_cross_label']} cặp khác nhãn - cùng sự kiện nhưng gán nhãn khác chuyên mục).")
    L.append(f"- Cách chia: **{data['split_mode']}** ({len(data['train'])} train / {len(data['test'])} test).")
    if d0 is not None:
        L.append(f"- Khoảng thời gian có ngày đăng: {d0.date()} đến {d1.date()} ({data['n_dated']}/{len(df)} bài có ngày).")
    if "source" in df and df["source"].notna().any():
        L.append("\nSố bài theo nguồn:\n\n" + md_table(df["source"].value_counts().rename("số bài").to_frame()))
    L.append("\nSố bài theo nhãn:\n\n" + md_table(data["stats"]))
    L.append(f"\n## 2. Cross-validation {folds}-fold ({'lồng nhau, có tinh chỉnh bên trong' if not args.no_nested else 'tham số mặc định'}), tập train\n")
    t = pd.DataFrame({n: {"Accuracy": pm(*r["accuracy"]), "F1-macro": pm(*r["f1_macro"]),
                          "Precision": pm(*r["precision_macro"]), "Recall": pm(*r["recall_macro"])}
                      for n, r in rows_cv.items()}).T
    L.append(md_table(t.rename_axis("Mô hình")))
    L.append("\n## 3. Tập test (dùng một lần, sau khi đã chọn tham số)\n")
    t = pd.DataFrame({n: {"Accuracy": f"{r['accuracy']:.4f} [{r['acc_ci'][0]:.3f}; {r['acc_ci'][1]:.3f}]",
                          "F1-macro": f"{r['f1_macro']:.4f} [{r['f1_ci'][0]:.3f}; {r['f1_ci'][1]:.3f}]"}
                      for n, r in rows_test.items()}).T
    L.append(md_table(t.rename_axis("Mô hình")))
    L.append("\n(Trong ngoặc vuông: khoảng tin cậy 95% bằng bootstrap.)\n")
    L.append(f"**Mô hình tốt nhất theo CV: {best}.** {pair_text}\n")
    L.append("## 4. Tinh chỉnh tham số (validation trong tập train)\n")
    t = pd.DataFrame({n: {"tham số chọn": str(p), "lưới tìm kiếm": str(PARAM_GRIDS[n])} for n, p in best_params.items()}).T
    L.append(md_table(t.rename_axis("Mô hình")))
    if cv_params:
        L.append("\nTham số được chọn trong từng fold của nested CV (cho thấy độ ổn định):\n")
        for n, lst in cv_params.items():
            L.append(f"- {n}: " + "; ".join(str(p) for p in lst))
    L.append("\n## 5. Báo cáo từng lớp của mô hình tốt nhất (tập test)\n\n```\n" + report + "```")
    L.append("\n## 6. Từ khóa đặc trưng (Logistic Regression)\n")
    L.append("\n".join(f"- **{lab}**: {', '.join(w)}" for lab, w in top.items()))
    sites = [f"{lab}→{w}" for lab, w, k in flagged if k == "tên báo"]
    cats = [f"{lab}→{w}" for lab, w, k in flagged if k == "tên thể loại"]
    L.append("\n**Kiểm tra rò rỉ qua từ khóa:** " + (
        ("TÊN BÁO nằm trong top từ khóa: " + ", ".join(sites) + ". ") if sites else "không thấy tên báo trong top từ khóa. ")
        + (("Từ trùng tên thể loại (thường là từ chủ đề tự nhiên): " + ", ".join(cats) + ".") if cats else ""))
    with open(os.path.join(OUT_DIR, f"tong_hop_{lang}.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    flat = {n: {"cv_f1_mean": rows_cv[n]["f1_macro"][0], "cv_f1_std": rows_cv[n]["f1_macro"][1],
                "cv_acc_mean": rows_cv[n]["accuracy"][0], "cv_acc_std": rows_cv[n]["accuracy"][1],
                "test_f1": rows_test[n]["f1_macro"], "test_acc": rows_test[n]["accuracy"]} for n in rows_cv}
    pd.DataFrame(flat).T.round(4).to_csv(os.path.join(OUT_DIR, f"ket_qua_so_sanh_{lang}.csv"), encoding="utf-8-sig")
    print(f"\nĐã lưu tổng hợp vào {OUT_DIR}/tong_hop_{lang}.md (dùng để chép bảng vào báo cáo)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="tintuc.csv")
    ap.add_argument("--lang", default="all", choices=["all", "vi", "en"])
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--dup-threshold", type=float, default=0.6,
                    help="ngưỡng cosine để coi hai bài là trùng gần đúng (0 = không khử trùng lặp)")
    ap.add_argument("--split", default="auto", choices=["auto", "time", "random"])
    ap.add_argument("--test-size", type=float, default=0.2)
    ap.add_argument("--no-nested", action="store_true", help="bỏ nested CV để chạy nhanh")
    args = ap.parse_args()

    bundle_all = joblib.load(MODELS_PATH) if os.path.exists(MODELS_PATH) else {}
    for lang in (["vi", "en"] if args.lang == "all" else [args.lang]):
        b = run_language(args, lang)
        if b is not None:
            bundle_all[lang] = b
    if not bundle_all:
        raise SystemExit("Chưa huấn luyện được mô hình nào. Hãy chạy thu_thap_tin_tuc.py trước.")
    joblib.dump(bundle_all, MODELS_PATH)
    print(f"\nĐã lưu cả 3 mô hình cho các ngôn ngữ {list(bundle_all)} vào {MODELS_PATH}")


if __name__ == "__main__":
    main()
