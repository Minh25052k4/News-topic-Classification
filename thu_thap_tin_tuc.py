"""
THU THẬP TIN TỨC (TIẾNG VIỆT + TIẾNG ANH) TỪ RSS  ->  tintuc.csv
Các cột: text, label, lang, source (tên báo), date (ngày đăng), url

Cài thư viện:
    pip install requests beautifulsoup4 pandas

Chạy:
    python thu_thap_tin_tuc.py --lang vi --full   # tiếng Việt, lấy cả nội dung đầy đủ (khuyên dùng)
    python thu_thap_tin_tuc.py --lang en --full   # tiếng Anh
    python thu_thap_tin_tuc.py --lang vi --full --workers 4   # tải chậm hơn nếu bị báo chặn

NÊN CHẠY LẠI MỖI NGÀY trong 1-2 tuần: RSS chỉ trả về vài chục tin mới nhất nên một lần chạy không đủ.
Mục tiêu: >= 300 bài mỗi nhãn (đổi bằng --target). Cuối mỗi lần chạy chương trình in nhãn nào còn thiếu.
Mỗi lần chạy GỘP thêm vào tintuc.csv; bài đã có (cùng url hoặc cùng nội dung) được bỏ qua, không tải lại.
Cột date (ngày đăng) và source (tên báo) dùng để chia train/test theo thời gian và khử trùng lặp giữa các báo.
File tintuc.csv cũ (chưa có các cột này) vẫn dùng được: các bài cũ được coi là tiếng Việt và cũ nhất.

LƯU Ý: link RSS nào lỗi hoặc đã đổi địa chỉ thì script tự bỏ qua và in "[bỏ qua]".
Muốn thêm nguồn: thêm link RSS vào đúng nhãn trong FEEDS bên dưới.
"""

import argparse
import os
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from email.utils import parsedate_to_datetime
from urllib.parse import urlparse

import pandas as pd
import requests
from bs4 import BeautifulSoup

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
    "Accept-Language": "vi,en;q=0.9",
}
OUT_FILE = "tintuc.csv"

# ---------------------------------------------------------------------------
# NGUỒN RSS:  ngôn ngữ -> nhãn -> danh sách link RSS
# Tên nhãn dùng chung cho cả hai ngôn ngữ (the_thao = Sport = Thể thao...)
# ---------------------------------------------------------------------------
FEEDS = {
    "vi": {
        "thoi_su": [
            "https://vnexpress.net/rss/thoi-su.rss",
            "https://tuoitre.vn/rss/thoi-su.rss",
            "https://dantri.com.vn/rss/xa-hoi.rss",
            "https://thanhnien.vn/rss/thoi-su.rss",
            "https://vietnamnet.vn/rss/thoi-su.rss",
        ],
        "the_gioi": [
            "https://vnexpress.net/rss/the-gioi.rss",
            "https://tuoitre.vn/rss/the-gioi.rss",
            "https://dantri.com.vn/rss/the-gioi.rss",
            "https://thanhnien.vn/rss/the-gioi.rss",
            "https://vietnamnet.vn/rss/the-gioi.rss",
        ],
        "kinh_doanh": [
            "https://vnexpress.net/rss/kinh-doanh.rss",
            "https://tuoitre.vn/rss/kinh-doanh.rss",
            "https://dantri.com.vn/rss/kinh-doanh.rss",
            "https://thanhnien.vn/rss/kinh-te.rss",
            "https://vietnamnet.vn/rss/kinh-doanh.rss",
        ],
        "giai_tri": [
            "https://vnexpress.net/rss/giai-tri.rss",
            "https://tuoitre.vn/rss/giai-tri.rss",
            "https://dantri.com.vn/rss/giai-tri.rss",
            "https://thanhnien.vn/rss/giai-tri.rss",
            "https://vietnamnet.vn/rss/giai-tri.rss",
        ],
        "the_thao": [
            "https://vnexpress.net/rss/the-thao.rss",
            "https://tuoitre.vn/rss/the-thao.rss",
            "https://dantri.com.vn/rss/the-thao.rss",
            "https://thanhnien.vn/rss/the-thao.rss",
            "https://vietnamnet.vn/rss/the-thao.rss",
        ],
        "phap_luat": [
            "https://vnexpress.net/rss/phap-luat.rss",
            "https://tuoitre.vn/rss/phap-luat.rss",
            "https://dantri.com.vn/rss/phap-luat.rss",
            "https://vietnamnet.vn/rss/phap-luat.rss",
        ],
        "giao_duc": [
            "https://vnexpress.net/rss/giao-duc.rss",
            "https://tuoitre.vn/rss/giao-duc.rss",
            "https://dantri.com.vn/rss/giao-duc.rss",
            "https://thanhnien.vn/rss/giao-duc.rss",
            "https://vietnamnet.vn/rss/giao-duc.rss",
        ],
        "suc_khoe": [
            "https://vnexpress.net/rss/suc-khoe.rss",
            "https://tuoitre.vn/rss/suc-khoe.rss",
            "https://dantri.com.vn/rss/suc-khoe.rss",
            "https://thanhnien.vn/rss/suc-khoe.rss",
            "https://vietnamnet.vn/rss/suc-khoe.rss",
        ],
        "cong_nghe": [
            "https://vnexpress.net/rss/so-hoa.rss",
            "https://tuoitre.vn/rss/cong-nghe.rss",
            "https://dantri.com.vn/rss/suc-manh-so.rss",
            "https://thanhnien.vn/rss/cong-nghe.rss",
            "https://vietnamnet.vn/rss/cong-nghe.rss",
        ],
        "du_lich": [
            "https://vnexpress.net/rss/du-lich.rss",
            "https://tuoitre.vn/rss/du-lich.rss",
            "https://dantri.com.vn/rss/du-lich.rss",
            "https://thanhnien.vn/rss/du-lich.rss",
            "https://vietnamnet.vn/rss/du-lich.rss",
        ],
    },
    "en": {
        "thoi_su": [  # chính trị / thời sự
            "https://feeds.bbci.co.uk/news/politics/rss.xml",
            "https://www.theguardian.com/politics/rss",
            "https://feeds.npr.org/1014/rss.xml",
        ],
        "the_gioi": [
            "https://feeds.bbci.co.uk/news/world/rss.xml",
            "https://www.theguardian.com/world/rss",
            "https://feeds.npr.org/1004/rss.xml",
            "https://www.aljazeera.com/xml/rss/all.xml",
        ],
        "kinh_doanh": [
            "https://feeds.bbci.co.uk/news/business/rss.xml",
            "https://www.theguardian.com/uk/business/rss",
            "https://feeds.npr.org/1006/rss.xml",
        ],
        "giai_tri": [
            "https://feeds.bbci.co.uk/news/entertainment_and_arts/rss.xml",
            "https://www.theguardian.com/uk/culture/rss",
            "https://feeds.npr.org/1008/rss.xml",
        ],
        "the_thao": [
            "https://feeds.bbci.co.uk/sport/rss.xml",
            "https://www.theguardian.com/uk/sport/rss",
            "https://www.espn.com/espn/rss/news",
        ],
        "giao_duc": [
            "https://feeds.bbci.co.uk/news/education/rss.xml",
            "https://www.theguardian.com/education/rss",
        ],
        "suc_khoe": [
            "https://feeds.bbci.co.uk/news/health/rss.xml",
            "https://www.theguardian.com/lifeandstyle/health-and-wellbeing/rss",
            "https://feeds.npr.org/1128/rss.xml",
        ],
        "cong_nghe": [
            "https://feeds.bbci.co.uk/news/technology/rss.xml",
            "https://www.theguardian.com/uk/technology/rss",
            "https://feeds.npr.org/1019/rss.xml",
        ],
        "khoa_hoc": [  # chỉ có ở tiếng Anh
            "https://feeds.bbci.co.uk/news/science_and_environment/rss.xml",
            "https://www.theguardian.com/science/rss",
            "https://feeds.npr.org/1007/rss.xml",
        ],
        "du_lich": [
            "https://www.theguardian.com/travel/rss",
        ],
    },
}


def clean_html(s: str) -> str:
    return BeautifulSoup(s or "", "html.parser").get_text(" ", strip=True)


def source_name(url: str) -> str:
    """Tên báo lấy từ tên miền: https://vnexpress.net/... -> vnexpress; feeds.bbci.co.uk -> bbci."""
    parts = [p for p in urlparse(url).netloc.split(".") if p not in ("www", "feeds", "rss")]
    return parts[0] if parts else "khac"


def parse_date(item) -> str:
    """Ngày đăng (YYYY-MM-DD) từ pubDate (RFC 822) hoặc dc:date (ISO); không có thì lấy ngày hôm nay."""
    for tag in ("pubDate", "{http://purl.org/dc/elements/1.1/}date"):
        raw = item.findtext(tag)
        if not raw:
            continue
        try:
            return parsedate_to_datetime(raw).date().isoformat()
        except Exception:
            try:
                return pd.to_datetime(raw).date().isoformat()
            except Exception:
                pass
    return date.today().isoformat()


def read_rss(url: str):
    """Trả về list (title, description, link, ngày đăng) của 1 RSS feed."""
    r = requests.get(url, headers=HEADERS, timeout=15)
    r.raise_for_status()
    root = ET.fromstring(r.content)
    items = []
    for it in root.iter("item"):
        title = clean_html(it.findtext("title"))
        desc = clean_html(it.findtext("description"))
        link = (it.findtext("link") or "").strip()
        if title:
            items.append((title, desc, link, parse_date(it)))
    return items


def fetch_body(url: str) -> str:
    """Lấy nội dung đầy đủ bài báo (các thẻ <p> trong <article>); lỗi thì trả về chuỗi rỗng."""
    try:
        r = requests.get(url, headers=HEADERS, timeout=10)
        r.raise_for_status()
        if r.encoding is None or r.encoding.lower() == "iso-8859-1":
            r.encoding = r.apparent_encoding
        soup = BeautifulSoup(r.text, "html.parser")
        container = soup.find("article") or soup
        ps = [p.get_text(" ", strip=True) for p in container.find_all("p")]
        time.sleep(0.2)
        return " ".join(p for p in ps if len(p.split()) >= 5)
    except Exception:
        return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="tải nội dung đầy đủ từng bài")
    ap.add_argument("--lang", default="all", choices=["all", "vi", "en"],
                    help="ngôn ngữ cần thu thập (mặc định: cả hai)")
    ap.add_argument("--workers", type=int, default=6, help="số luồng tải nội dung bài (chỉ dùng với --full)")
    ap.add_argument("--target", type=int, default=300, help="mục tiêu số bài mỗi nhãn")
    args = ap.parse_args()

    # đọc dữ liệu cũ để không tải lại những bài đã có
    old_df = pd.DataFrame(columns=["text", "label", "lang", "source", "date", "url"])
    if os.path.exists(OUT_FILE):
        old_df = pd.read_csv(OUT_FILE)
        if "lang" not in old_df.columns:
            old_df["lang"] = "vi"                     # dữ liệu cũ đều là tiếng Việt
        for col in ("source", "date", "url"):
            if col not in old_df.columns:
                old_df[col] = None
    seen_urls = set(old_df["url"].dropna().astype(str))
    seen_text = set(old_df["text"].astype(str))

    langs = ["vi", "en"] if args.lang == "all" else [args.lang]
    print("Bắt đầu thu thập..." + (" (chế độ --full)" if args.full else " (chỉ tiêu đề + mô tả)"), flush=True)

    # --- Bước 1: đọc RSS, gom danh sách bài mới
    pending = []                                      # (lang, label, title, desc, link, ngày, nguồn)
    for lang in langs:
        print(f"\n===== NGÔN NGỮ: {'TIẾNG VIỆT' if lang == 'vi' else 'TIẾNG ANH'} =====", flush=True)
        for label, urls in FEEDS[lang].items():
            n_new = 0
            for url in urls:
                try:
                    items = read_rss(url)
                except Exception as e:
                    print(f"  [bỏ qua] {url}: {type(e).__name__}", flush=True)
                    continue
                for title, desc, link, day in items:
                    if link and link in seen_urls:
                        continue
                    seen_urls.add(link)
                    pending.append((lang, label, title, desc, link, day, source_name(url)))
                    n_new += 1
            print(f"  [{lang}/{label}] {n_new} bài mới", flush=True)

    # --- Bước 2: tải nội dung đầy đủ (song song) nếu có --full
    bodies = {}
    if args.full and pending:
        print(f"\nĐang tải nội dung đầy đủ của {len(pending)} bài ({args.workers} luồng)...", flush=True)
        links = [p[4] for p in pending]
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            for i, body in enumerate(ex.map(lambda u: fetch_body(u) if u else "", links), 1):
                bodies[links[i - 1]] = body
                if i % 50 == 0 or i == len(links):
                    print(f"  {i}/{len(links)}", end="\r", flush=True)
        print()

    rows = []
    for lang, label, title, desc, link, day, src in pending:
        text = f"{title}. {desc}"
        if bodies.get(link):
            text += " " + bodies[link]
        if text in seen_text:
            continue
        seen_text.add(text)
        rows.append({"text": text, "label": label, "lang": lang, "source": src, "date": day, "url": link})

    new_df = pd.DataFrame(rows, columns=["text", "label", "lang", "source", "date", "url"])
    all_df = pd.concat([old_df, new_df], ignore_index=True)
    all_df = all_df.drop_duplicates(subset="text").reset_index(drop=True)
    all_df.to_csv(OUT_FILE, index=False, encoding="utf-8-sig")

    print(f"\nĐã thêm {len(new_df)} bài mới. Tổng cộng {len(all_df)} bài trong {OUT_FILE}")
    counts = all_df.groupby(["lang", "label"]).size()
    print(counts.to_string())
    short = [(l, lab, n) for (l, lab), n in counts.items() if n < args.target and l in langs]
    if short:
        print(f"\nCòn {len(short)} nhãn chưa đạt mục tiêu {args.target} bài - hãy chạy lại vào ngày mai:")
        for l, lab, n in short:
            print(f"  {l}/{lab}: {n}/{args.target} (thiếu {args.target - n})")
    else:
        print(f"\nTất cả nhãn đã đạt mục tiêu {args.target} bài.")


if __name__ == "__main__":
    main()
