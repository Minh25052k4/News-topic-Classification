"""
PHÂN LOẠI THỂ LOẠI TIN TỨC (News Topic Classification)  -  MODULE LÕI
Môn: Xử lý ngôn ngữ tự nhiên

File này chứa các hàm dùng chung cho toàn bộ chương trình:
  - preprocess()           tiền xử lý (có tùy chọn tách từ pyvi / stopword để làm ablation)
  - make_model()/build_models()   pipeline TF-IDF (hoặc BoW) + Naive Bayes / Logistic Regression / Linear SVM
  - fetch_article()        lấy nội dung bài báo từ link (đã loại tên báo/chuyên mục khỏi tiêu đề trang)
  - train_and_evaluate()   cách huấn luyện đơn giản ban đầu (1 lần chia 80/20) - chỉ giữ lại để tham khảo

Quy trình CHÍNH THỨC để làm thực nghiệm nằm ở các file khác (xem HUONG_DAN.md):
  thu_thap_tin_tuc.py -> so_sanh_mo_hinh.py -> thuc_nghiem_ablation.py -> kiem_tra_ro_ri.py -> giao_dien.py
"""

import argparse
import re
import string

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

MODEL_PATH = "news_classifier.joblib"      # mô hình tốt nhất (cách cũ, chỉ dùng cho --predict/--url)
MODELS_PATH = "news_models.joblib"         # cả 3 mô hình, cho tiếng Việt và tiếng Anh (giao diện dùng file này)

PREPROCESS_VERSION = "v3"                  # đổi số này khi sửa preprocess để cache cũ không bị dùng nhầm
MAX_WORDS = 400                            # chỉ giữ 400 từ đầu của mỗi bài (tiêu đề + mô tả + phần mở đầu là đủ để xác định chủ đề)

MODEL_NAMES = ["Naive Bayes", "Logistic Regression", "Linear SVM"]

# Tham số mặc định (dùng cho ablation / khi không tinh chỉnh)
DEFAULT_PARAMS = {
    "Naive Bayes": {"alpha": 0.1},
    "Logistic Regression": {"C": 10},
    "Linear SVM": {"C": 1.0},
}
# Lưới tìm tham số (tinh chỉnh trên tập validation, KHÔNG dùng tập test)
PARAM_GRIDS = {
    "Naive Bayes": {"alpha": [0.01, 0.03, 0.1, 0.3, 1.0]},
    "Logistic Regression": {"C": [0.1, 1, 10, 100]},
    "Linear SVM": {"C": [0.03, 0.1, 0.3, 1, 3, 10]},
}

# Một số stopword tiếng Việt cơ bản (có thể bổ sung thêm)
VI_STOPWORDS = set("""
và của là có trong được cho với các những một này đó khi để đã sẽ đang cũng
không như từ theo về tại ra vào lên đến nhiều rất hơn còn nên mà thì bị bởi
nhưng hay hoặc sau trước đây ông bà anh chị em tôi chúng ta họ
""".split())

# Tên báo / trang web: dùng để loại khỏi tiêu đề trang và để kiểm tra rò rỉ
SITE_TOKENS = [
    "vnexpress", "tuổi trẻ", "tuoi tre", "tuoitre", "dân trí", "dan tri", "dantri", "thanh niên",
    "thanhnien", "vietnamnet", "znews", "zing", "bbc", "guardian", "npr", "al jazeera",
    "aljazeera", "espn", "cna", "reuters",
]
_SITE_RE = re.compile(r"(?<!\w)(" + "|".join(re.escape(t) for t in SITE_TOKENS) + r")(?!\w)", re.IGNORECASE)
_TITLE_SEP = re.compile(r"\s+[-–—|:·•]\s+|\s*\|\s*|\s*::\s*")


# ----------------------------------------------------------------------------
# 1. TIỀN XỬ LÝ
# ----------------------------------------------------------------------------
_VI_TOKENIZER = None


def pyvi_available() -> bool:
    global _VI_TOKENIZER
    if _VI_TOKENIZER is None:
        try:
            from pyvi import ViTokenizer
            _VI_TOKENIZER = ViTokenizer.tokenize
        except ImportError:
            _VI_TOKENIZER = False
    return bool(_VI_TOKENIZER)


def preprocess(text: str, lang: str = "en", segment: bool = True, stopwords: bool = True,
               max_words: int = MAX_WORDS) -> str:
    """Làm sạch văn bản.
    segment=False : không tách từ pyvi (dùng cho ablation).
    stopwords=False : không bỏ stopword (dùng cho ablation).
    """
    text = str(text).lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)          # bỏ URL
    text = re.sub(r"\S+@\S+", " ", text)                    # bỏ email
    text = re.sub(r"\d+", " ", text)                        # bỏ số
    text = text.translate(str.maketrans("", "", string.punctuation + "“”‘’…–—"))
    text = re.sub(r"\s+", " ", text).strip()
    if max_words:
        text = " ".join(text.split()[:max_words])

    if lang == "vi":
        if segment and pyvi_available():
            text = _VI_TOKENIZER(text)                      # "học sinh" -> "học_sinh"
        if stopwords:
            text = " ".join(w for w in text.split() if w not in VI_STOPWORDS)
    elif lang == "en" and stopwords:
        text = " ".join(w for w in text.split() if w not in ENGLISH_STOP_WORDS and len(w) > 1)
    return text


# ----------------------------------------------------------------------------
# 2. MÔ HÌNH
# ----------------------------------------------------------------------------
def make_vectorizer(vec: str = "tfidf", ngram_range=(1, 2)):
    common = dict(ngram_range=ngram_range, max_features=50000, min_df=2, max_df=0.9)
    if vec == "tfidf":
        return TfidfVectorizer(sublinear_tf=True, **common)
    if vec == "count":                                      # Bag-of-Words thuần, không TF-IDF
        return CountVectorizer(**common)
    raise ValueError(vec)


def make_model(name: str, vec: str = "tfidf", ngram_range=(1, 2), params: dict | None = None):
    p = {**DEFAULT_PARAMS[name], **(params or {})}
    if name == "Naive Bayes":
        clf = MultinomialNB(alpha=p["alpha"])
    elif name == "Logistic Regression":
        clf = LogisticRegression(max_iter=2000, C=p["C"])
    elif name == "Linear SVM":
        clf = LinearSVC(C=p["C"], max_iter=5000)
    else:
        raise ValueError(name)
    # tên bước vẫn là "tfidf" (kể cả khi dùng CountVectorizer) để các hàm khác dùng chung
    return Pipeline([("tfidf", make_vectorizer(vec, ngram_range)), ("clf", clf)])


def build_models(params_by_model: dict | None = None, vec: str = "tfidf", ngram_range=(1, 2)):
    params_by_model = params_by_model or {}
    return {n: make_model(n, vec, ngram_range, params_by_model.get(n)) for n in MODEL_NAMES}


# ----------------------------------------------------------------------------
# 3. LẤY NỘI DUNG BÀI BÁO TỪ LINK
# ----------------------------------------------------------------------------
def strip_site_name(title: str) -> str:
    """Bỏ tên báo / tên chuyên mục ở cuối tiêu đề trang, chỉ giữ tiêu đề bài.

    Ví dụ: 'Tuổi nào mua thuốc lá - Báo VnExpress Kinh doanh'  ->  'Tuổi nào mua thuốc lá'
           'Headline | Business | The Guardian'                  ->  'Headline'
    Lý do: tên chuyên mục trong tiêu đề trang gần như tiết lộ đáp án (rò rỉ nhãn).
    Quy tắc: nếu có một đoạn chứa tên báo đã biết (SITE_TOKENS) thì chỉ giữ các đoạn đứng TRƯỚC nó
    (bỏ các đoạn ngắn <= 3 từ nằm giữa vì thường là tên chuyên mục); nếu không có tên báo nào thì giữ nguyên.
    """
    title = (title or "").strip()
    parts = [p.strip() for p in _TITLE_SEP.split(title) if p.strip()]
    if len(parts) <= 1:
        return title
    site_idx = next((i for i, p in enumerate(parts) if _SITE_RE.search(p)), None)
    if site_idx is None:
        return title
    before = parts[:site_idx]
    if before:
        kept = [before[0]] + [p for p in before[1:] if len(p.split()) > 3]
        return " - ".join(kept)
    rest = [p for p in parts if not _SITE_RE.search(p)]      # tên báo đứng đầu: 'Dân trí - Tiêu đề'
    return max(rest, key=lambda p: len(p.split())) if rest else title


def parse_article_html(html: str) -> dict:
    """Tách HTML của một trang bài báo thành các phần: tiêu đề gốc, tiêu đề sạch, mô tả, thân bài."""
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "nav", "header", "footer", "aside", "form", "noscript"]):
        tag.decompose()

    title_raw = soup.title.get_text(" ", strip=True) if soup.title else ""
    og = soup.find("meta", attrs={"property": "og:description"})
    desc = og["content"] if og is not None and og.get("content") else ""

    container = soup.find("article") or soup                # ưu tiên thẻ <article>
    paragraphs = [p.get_text(" ", strip=True) for p in container.find_all("p")]
    body = " ".join(p for p in paragraphs if len(p.split()) >= 5)
    return {"title_raw": title_raw, "title": strip_site_name(title_raw), "desc": desc, "body": body}


def fetch_parts(url: str) -> dict:
    import requests

    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
        "Accept-Language": "vi,en;q=0.9",
    }
    resp = requests.get(url, headers=headers, timeout=15)
    resp.raise_for_status()
    if resp.encoding is None or resp.encoding.lower() == "iso-8859-1":
        resp.encoding = resp.apparent_encoding
    return parse_article_html(resp.text)


def build_article_text(parts: dict, clean_title: bool = True) -> str:
    title = parts["title"] if clean_title else parts["title_raw"]
    return f"{title}. {parts['desc']}. {parts['body']}".strip()


def fetch_article(url: str, clean_title: bool = True) -> str:
    """Tải trang web và trích nội dung chính.
    clean_title=True (mặc định): loại tên báo/chuyên mục khỏi tiêu đề để tránh rò rỉ nhãn.
    """
    text = build_article_text(fetch_parts(url), clean_title)
    if len(text.split()) < 30:
        raise ValueError("Không trích xuất được đủ nội dung (trang có thể cần đăng nhập "
                         "hoặc tải bằng JavaScript). Hãy thử link khác.")
    return text


# ----------------------------------------------------------------------------
# 4. CÁCH HUẤN LUYỆN ĐƠN GIẢN BAN ĐẦU (chỉ để tham khảo)
# ----------------------------------------------------------------------------
def load_data(csv_path=None):
    if csv_path:
        df = pd.read_csv(csv_path)
        assert {"text", "label"} <= set(df.columns), "CSV phải có cột 'text' và 'label'"
        return df.dropna(subset=["text", "label"])

    print("Đang tải 20 Newsgroups (cần Internet lần đầu)...")
    cats = [
        "rec.sport.baseball", "sci.space", "sci.med", "talk.politics.mideast",
        "comp.graphics", "rec.autos", "sci.electronics", "misc.forsale",
    ]
    data = fetch_20newsgroups(subset="all", categories=cats, remove=("headers", "footers", "quotes"))
    labels = [data.target_names[i] for i in data.target]
    return pd.DataFrame({"text": data.data, "label": labels})


def train_and_evaluate(df, lang):
    """Huấn luyện 1 lần chia 80/20 (cách làm ban đầu). Thực nghiệm chính thức dùng so_sanh_mo_hinh.py."""
    print(f"Số mẫu: {len(df)} | Số nhãn: {df['label'].nunique()}")
    print(df["label"].value_counts(), "\n")

    df = df.copy()
    df["clean"] = df["text"].apply(lambda t: preprocess(t, lang))
    df = df[df["clean"].str.len() > 0]

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean"], df["label"], test_size=0.2, random_state=42, stratify=df["label"]
    )

    results, trained = {}, {}
    for name, model in build_models().items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        results[name] = {"Accuracy": accuracy_score(y_test, pred),
                         "F1-macro": f1_score(y_test, pred, average="macro")}
        trained[name] = (model, pred)
        print(f"{name:22s} Acc={results[name]['Accuracy']:.4f}  F1-macro={results[name]['F1-macro']:.4f}")

    summary = pd.DataFrame(results).T.sort_values("F1-macro", ascending=False)
    print("\n=== BẢNG SO SÁNH ===\n", summary.round(4))

    best_name = summary.index[0]
    best_model, best_pred = trained[best_name]
    print(f"\n>>> Mô hình tốt nhất: {best_name}\n")
    print(classification_report(y_test, best_pred))

    labels = sorted(df["label"].unique())
    cm = confusion_matrix(y_test, best_pred, labels=labels)
    plt.figure(figsize=(9, 7))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
    plt.title(f"Confusion Matrix - {best_name}")
    plt.xlabel("Dự đoán"); plt.ylabel("Thực tế")
    plt.xticks(rotation=45, ha="right"); plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=150)
    print("Đã lưu confusion_matrix.png")

    show_top_words(best_model, labels)
    joblib.dump({"model": best_model, "lang": lang}, MODEL_PATH)
    print(f"Đã lưu mô hình vào {MODEL_PATH}")


def show_top_words(model, labels=None, n=10, verbose=True):
    """In (và trả về) các từ đặc trưng nhất của từng thể loại - dùng để kiểm tra mô hình học đúng nội dung."""
    clf = model.named_steps["clf"]
    if not hasattr(clf, "coef_"):
        return {}
    vocab = np.array(model.named_steps["tfidf"].get_feature_names_out())
    out = {}
    if verbose:
        print("\n=== TỪ KHÓA ĐẶC TRƯNG MỖI THỂ LOẠI ===")
    for i, label in enumerate(clf.classes_):
        top = list(vocab[np.argsort(clf.coef_[i])[-n:][::-1]])
        out[label] = top
        if verbose:
            print(f"{label:25s}: {', '.join(top)}")
    return out


def predict(text):
    saved = joblib.load(MODEL_PATH)
    model, lang = saved["model"], saved["lang"]
    clean = preprocess(text, lang)
    label = model.predict([clean])[0]
    print(f"Thể loại dự đoán: {label}")

    clf = model.named_steps["clf"]
    if hasattr(clf, "predict_proba"):
        proba = model.predict_proba([clean])[0]
        for c, p in sorted(zip(clf.classes_, proba), key=lambda x: -x[1])[:3]:
            print(f"  {c:25s} {p:.2%}")
    return label


# ----------------------------------------------------------------------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", help="File CSV có cột text,label")
    ap.add_argument("--lang", default="en", choices=["en", "vi"])
    ap.add_argument("--predict", help="Văn bản cần phân loại")
    ap.add_argument("--url", help="Link bài báo cần phân loại")
    args = ap.parse_args()

    if args.url:
        article = fetch_article(args.url)
        print(f"Đã lấy {len(article.split())} từ. Đoạn đầu: {article[:200]}...\n")
        predict(article)
    elif args.predict:
        predict(args.predict)
    else:
        train_and_evaluate(load_data(args.csv), args.lang)
