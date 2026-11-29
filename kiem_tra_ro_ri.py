"""
KIỂM TRA RÒ RỈ QUA TÊN CHUYÊN MỤC / TÊN BÁO

Giả thuyết của nhóm: tiêu đề trang lấy từ link có kèm cụm như "Báo VnExpress Kinh doanh", tên chuyên mục này
có thể giúp mô hình đoán đúng nhãn mà không cần hiểu nội dung. File này KIỂM CHỨNG giả thuyết đó.

Phần A - kiểm tra ngoại tuyến (chỉ cần tintuc.csv, không cần mạng):
  Huấn luyện 3 mô hình trên tập train, rồi đo trên tập test ở 4 điều kiện:
    1. văn bản gốc
    2. thêm TÊN THỂ LOẠI ĐÚNG vào đầu văn bản   (mô phỏng tiêu đề trang có tên chuyên mục)
    3. thêm TÊN THỂ LOẠI SAI vào đầu văn bản
    4. XÓA mọi tên thể loại khỏi văn bản
  Nếu (2) tăng mạnh, (3) giảm mạnh, hoặc (4) giảm: mô hình đang dựa vào tên thể loại -> có rò rỉ/phụ thuộc.
  Nếu điểm gần như không đổi: mô hình dựa vào nội dung, giả thuyết rò rỉ không được ủng hộ.

Phần B - kiểm tra trực tuyến (cần mạng, thêm --online):
  Với các bài trong tập test có cột url, tải lại trang và so sánh dự đoán khi dùng
  tiêu đề trang GỐC (có tên báo/chuyên mục) với tiêu đề đã loại tên báo/chuyên mục.

Chạy:
    python kiem_tra_ro_ri.py --lang vi
    python kiem_tra_ro_ri.py --lang vi --online --n 60
"""

import argparse
import os
import re
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from du_lieu import LABEL_DISPLAY, OUT_DIR, clean_texts, ensure_dirs, md_table, prepare
from news_topic_classification import (MODEL_NAMES, MODELS_PATH, build_article_text, fetch_parts, make_model,
                                       preprocess)

warnings.filterwarnings("ignore")


def train_models(lang, X_tr, y_tr):
    """Huấn luyện 3 mô hình CHỈ trên tập train, dùng tham số đã tinh chỉnh nếu có trong news_models.joblib."""
    best = {}
    if os.path.exists(MODELS_PATH):
        try:
            best = joblib.load(MODELS_PATH).get(lang, {}).get("best_params", {})
        except Exception:
            best = {}
    return {n: make_model(n, params=best.get(n)).fit(X_tr, y_tr) for n in MODEL_NAMES}


def mask_category_words(text, names):
    pattern = r"(?<!\w)(" + "|".join(re.escape(n) for n in sorted(names, key=len, reverse=True)) + r")(?!\w)"
    return re.sub(pattern, " ", text, flags=re.IGNORECASE)


def stress_test(lang, models, df, te, max_test, seed=42):
    rng = np.random.default_rng(seed)
    te = np.array(te)
    if len(te) > max_test:
        te = np.sort(rng.choice(te, max_test, replace=False))
    texts = df["text"].iloc[te].tolist()
    labels = df["label"].iloc[te].tolist()
    disp = LABEL_DISPLAY[lang]
    all_labels = sorted(set(df["label"]))
    names = [disp[l] for l in all_labels if l in disp]

    wrong = []
    for l in labels:
        others = [x for x in all_labels if x != l and x in disp]
        wrong.append(disp[others[rng.integers(0, len(others))]])

    variants = {
        "1. Văn bản gốc": texts,
        "2. + tên thể loại ĐÚNG": [f"{disp.get(l, l)}. {t}" for t, l in zip(texts, labels)],
        "3. + tên thể loại SAI": [f"{w}. {t}" for t, w in zip(texts, wrong)],
        "4. Xóa mọi tên thể loại": [mask_category_words(t, names) for t in texts],
    }
    rows = []
    for vname, vt in variants.items():
        print(f"  [tiền xử lý] {vname} ({len(vt)} bài)", flush=True)
        clean = [preprocess(t, lang) for t in vt]
        for name, model in models.items():
            pred = model.predict(clean)
            rows.append({"Điều kiện": vname, "Mô hình": name,
                         "Accuracy": accuracy_score(labels, pred),
                         "F1-macro": f1_score(labels, pred, average="macro", zero_division=0)})
    res = pd.DataFrame(rows)
    pv = res.pivot(index="Mô hình", columns="Điều kiện", values="F1-macro")
    pa = res.pivot(index="Mô hình", columns="Điều kiện", values="Accuracy")
    return pv, pa, len(te)


def online_test(lang, models, df, te, n, seed=42):
    from scipy.stats import binomtest

    sub = df.iloc[te]
    sub = sub[sub["url"].notna()]
    if sub.empty:
        print("  Không có bài nào trong tập test có cột url. Hãy thu thập lại bằng thu_thap_tin_tuc.py (bản mới).")
        return None
    sub = sub.sample(min(n, len(sub)), random_state=seed)
    recs = []
    for k, (_, r) in enumerate(sub.iterrows(), 1):
        try:
            parts = fetch_parts(r["url"])
        except Exception as e:
            print(f"  [bỏ qua] {r['url']}: {type(e).__name__}")
            continue
        raw_txt, clean_txt = build_article_text(parts, False), build_article_text(parts, True)
        if len(clean_txt.split()) < 30:
            continue
        pr, pc = preprocess(raw_txt, lang), preprocess(clean_txt, lang)
        row = {"url": r["url"], "title_raw": parts["title_raw"], "title_clean": parts["title"], "label": r["label"]}
        for name, m in models.items():
            row[f"{name}|raw"], row[f"{name}|clean"] = m.predict([pr])[0], m.predict([pc])[0]
        recs.append(row)
        print(f"  {k}/{len(sub)} đã tải", end="\r", flush=True)
        time.sleep(0.3)
    if not recs:
        return None
    d = pd.DataFrame(recs)
    out = []
    for name in MODEL_NAMES:
        ok_raw, ok_cl = d[f"{name}|raw"] == d["label"], d[f"{name}|clean"] == d["label"]
        b, c = int((ok_raw & ~ok_cl).sum()), int((~ok_raw & ok_cl).sum())   # b: đúng->sai khi bỏ tên; c: sai->đúng
        p = binomtest(b, b + c, 0.5).pvalue if b + c > 0 else 1.0
        out.append({"Mô hình": name, "Acc tiêu đề GỐC": round(ok_raw.mean(), 4), "Acc tiêu đề SẠCH": round(ok_cl.mean(), 4),
                    "Đúng→sai khi bỏ tên": b, "Sai→đúng khi bỏ tên": c, "p (McNemar chính xác)": round(p, 4)})
    d.to_csv(os.path.join(OUT_DIR, f"ro_ri_online_{lang}.csv"), index=False, encoding="utf-8-sig")
    return pd.DataFrame(out).set_index("Mô hình"), len(d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="tintuc.csv")
    ap.add_argument("--lang", default="vi", choices=["vi", "en"])
    ap.add_argument("--dup-threshold", type=float, default=0.6)
    ap.add_argument("--split", default="auto", choices=["auto", "time", "random"])
    ap.add_argument("--max-test", type=int, default=300, help="số bài test tối đa dùng cho phần A")
    ap.add_argument("--online", action="store_true", help="chạy thêm phần B (cần mạng)")
    ap.add_argument("--n", type=int, default=60, help="số bài tải lại ở phần B")
    args = ap.parse_args()
    ensure_dirs()

    data = prepare(args.csv, args.lang, args.dup_threshold, 0.2, args.split)
    if data is None or len(data["df"]) < 60:
        raise SystemExit("Dữ liệu quá ít. Hãy chạy thu_thap_tin_tuc.py trước.")
    df, tr, te = data["df"], data["train"], data["test"]
    X = clean_texts(df["text"], args.lang)
    valid = (X.str.len() > 0).to_numpy()
    tr, te = tr[valid[tr]], te[valid[te]]
    models = train_models(args.lang, X.iloc[tr], df["label"].iloc[tr])

    print("\nPHẦN A - kiểm tra ngoại tuyến")
    pv, pa, n_used = stress_test(args.lang, models, df, te, args.max_test)
    md = [f"# Kiểm tra rò rỉ qua tên thể loại - {args.lang}\n",
          f"Tập test dùng: {n_used} bài. Mô hình huấn luyện chỉ trên tập train.\n",
          "## Phần A - F1-macro theo điều kiện\n", md_table(pv.round(4)),
          "\n## Phần A - Accuracy theo điều kiện\n", md_table(pa.round(4))]
    base_c = [c for c in pv.columns if c.startswith("1.")][0]
    print("\n" + pv.round(4).to_string())
    summary = []
    for name in MODEL_NAMES:
        d_right = pv.loc[name, [c for c in pv.columns if c.startswith("2.")][0]] - pv.loc[name, base_c]
        d_wrong = pv.loc[name, [c for c in pv.columns if c.startswith("3.")][0]] - pv.loc[name, base_c]
        d_mask = pv.loc[name, [c for c in pv.columns if c.startswith("4.")][0]] - pv.loc[name, base_c]
        summary.append(f"- {name}: thêm tên ĐÚNG {d_right:+.3f}; thêm tên SAI {d_wrong:+.3f}; xóa tên thể loại {d_mask:+.3f} (so với văn bản gốc, F1-macro).")
    md += ["\n### Tóm tắt thay đổi F1-macro so với văn bản gốc\n"] + summary + [
        "\nCách đọc: nếu cả ba giá trị gần 0 thì mô hình KHÔNG phụ thuộc vào tên thể loại; "
        "nếu 'thêm tên SAI' giảm mạnh hoặc 'xóa' giảm đáng kể thì mô hình có dựa vào tên thể loại."]

    if args.online:
        print("\nPHẦN B - kiểm tra trực tuyến (tải lại trang)")
        res = online_test(args.lang, models, df, te, args.n)
        if res is not None:
            t, n_ok = res
            print("\n" + t.to_string())
            md += [f"\n## Phần B - tiêu đề trang gốc so với tiêu đề đã bỏ tên báo/chuyên mục ({n_ok} bài tải được)\n",
                   md_table(t), "\n'Đúng→sai khi bỏ tên' là số bài mô hình đoán đúng khi còn tên chuyên mục nhưng sai khi đã bỏ; "
                   "nếu số này lớn hơn hẳn 'Sai→đúng' (và p nhỏ) thì tên chuyên mục đang giúp mô hình."]
    with open(os.path.join(OUT_DIR, f"ro_ri_{args.lang}.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    print(f"\nĐã lưu {OUT_DIR}/ro_ri_{args.lang}.md")


if __name__ == "__main__":
    main()
