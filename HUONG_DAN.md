# HƯỚNG DẪN CHẠY - Phân loại thể loại tin tức (bản hoàn thiện theo góp ý của thầy)

## 1. Các file

| File | Vai trò |
|---|---|
| `thu_thap_tin_tuc.py` | Thu thập tin từ RSS -> `tintuc.csv` (có thêm cột `source`, `date`, `url`) |
| `news_topic_classification.py` | Module lõi: tiền xử lý, mô hình, lấy bài từ link (đã bỏ tên báo/chuyên mục khỏi tiêu đề) |
| `du_lieu.py` | Dùng chung: khử trùng lặp gần đúng, chia train/test theo thời gian, bootstrap |
| `so_sanh_mo_hinh.py` | **Thực nghiệm chính**: nested CV, tinh chỉnh α/C, baseline, khoảng tin cậy, lưu mô hình |
| `thuc_nghiem_ablation.py` | Baseline + ablation: pyvi, bigram, TF-IDF so với BoW, stopword |
| `kiem_tra_ro_ri.py` | Kiểm chứng giả thuyết rò rỉ qua tên chuyên mục |
| `phobert_finetune.py` | (Tùy chọn) fine-tune PhoBERT để so với TF-IDF |
| `giao_dien.py` | Giao diện tkinter (3 mô hình, bỏ phiếu, 3 thanh %, cảnh báo độ tin cậy thấp) |
| `in_moi_truong.py` | In bảng môi trường chạy để đưa vào báo cáo |

## 2. Thứ tự chạy (trong Terminal của PyCharm, thư mục `D:\PCython`)

```
pip install -r requirements.txt

# Bước 1: thu thập dữ liệu. CHẠY LẠI MỖI NGÀY trong 1-2 tuần cho đến khi mỗi nhãn >= 300 bài
python thu_thap_tin_tuc.py --lang vi --full
python thu_thap_tin_tuc.py --lang en --full        # nếu cần phần tiếng Anh

# Bước 2: thực nghiệm chính (tiếng Việt trước). Thêm --no-nested nếu muốn chạy nhanh để thử
python so_sanh_mo_hinh.py --lang vi
python so_sanh_mo_hinh.py --lang en

# Bước 3: ablation và kiểm tra rò rỉ
python thuc_nghiem_ablation.py --lang vi
python kiem_tra_ro_ri.py --lang vi                  # ngoại tuyến
python kiem_tra_ro_ri.py --lang vi --online --n 60  # cần mạng, tải lại 60 bài

# Bước 4 (tùy chọn): PhoBERT, nên chạy trên Google Colab có GPU
python phobert_finetune.py --limit 200 --epochs 1   # chạy thử nhanh trước
python phobert_finetune.py --epochs 4

# Bước 5: giao diện và bảng môi trường
python giao_dien.py
python in_moi_truong.py
```
Mọi kết quả nằm trong thư mục `ket_qua/` (file `.md` có bảng sẵn để chép vào báo cáo, kèm hình `.png`).
Lần đầu chạy, bước tách từ bằng pyvi khá chậm; kết quả được lưu trong `.cache/` nên các lần sau nhanh hơn.

## 3. Góp ý của thầy -> phần code tương ứng

| Góp ý | Cách xử lý | Xem kết quả ở |
|---|---|---|
| Chỉ 1.073 bài, chỉ tiêu đề + mô tả | `--full` lấy nội dung đầy đủ; thu nhiều ngày; chương trình báo nhãn còn thiếu so với mục tiêu 300 bài | cuối lần chạy thu thập |
| Một lần chia 80/20, không CV, không khoảng dao động | Nested CV 5-fold (TB ± độ lệch chuẩn) + bootstrap 95% trên tập test | `tong_hop_<lang>.md` mục 2-3 |
| Không tinh chỉnh α, C | GridSearchCV trên validation (trong tập train), tập test chỉ dùng một lần | `tong_hop_<lang>.md` mục 4, `tinh_chinh_tham_so_<lang>.png` |
| Trùng lặp gần đúng giữa hai báo | Khử trùng lặp bằng cosine TF-IDF (mặc định 0,6) + chia train/test theo thời gian | `tong_hop_<lang>.md` mục 1 |
| Thiếu baseline | Baseline "nhãn nhiều nhất" ở mọi bảng | `tong_hop_<lang>.md`, `ablation_<lang>.md` |
| Thiếu ablation (pyvi, bigram, BoW) | 8 cấu hình A-H + so sánh theo cặp cùng fold | `ablation_<lang>.md` |
| Rò rỉ qua tên chuyên mục | `fetch_article` bỏ tên báo/chuyên mục khỏi tiêu đề; `kiem_tra_ro_ri.py` kiểm chứng; kiểm tra từ khóa đặc trưng | `ro_ri_<lang>.md`, `tu_khoa_<lang>.txt` |
| Nên thêm PhoBERT | `phobert_finetune.py` | `phobert_vi.md` |
| Thiếu bảng môi trường | `in_moi_truong.py` | `ket_qua/moi_truong.md` |

**Những phần KHÔNG nằm trong code, bạn tự làm trong báo cáo:** chương tổng quan nghiên cứu (VNTC, SVM/NB trên tin tức
tiếng Việt, PhoBERT, kèm bảng so sánh), tài liệu tham khảo là bài báo khoa học, mục lục, link repo, bảng phân công,
ngày tháng, và phần kết luận nhấn vào kết quả tiếng Việt.

## 4. Lưu ý quan trọng

- **Con số sẽ thay đổi so với báo cáo cũ (76%).** Khử trùng lặp và chia theo thời gian loại bỏ các lợi thế "ảo",
  nên điểm có thể thấp hơn. Đó là điều bình thường và trung thực hơn; hãy báo cáo đúng số liệu mới.
- Ngưỡng khử trùng lặp 0,6 là lựa chọn của người viết code, chưa được kiểm chứng trên dữ liệu thật của bạn.
  Nên chạy thử `--dup-threshold 0.5` và `0.7` rồi báo cáo mức độ nhạy của kết quả.
- Bài cũ trong `tintuc.csv` không có ngày đăng được coi là cũ nhất (rơi vào tập train). Nếu muốn dữ liệu sạch hoàn toàn,
  xóa `tintuc.csv` rồi thu thập lại bằng bản mới.
- Chia theo thời gian cần dữ liệu trải ít nhất 3 ngày; nếu không, chương trình tự chuyển sang chia ngẫu nhiên và ghi rõ trong kết quả.
- Mỗi lần chạy `so_sanh_mo_hinh.py` ghi đè mô hình của ngôn ngữ tương ứng trong `news_models.joblib`
  (ngôn ngữ còn lại được giữ nguyên). Giao diện đọc file này.
- Kết quả ablation "có/không tách từ" cần đã cài `pyvi`; nếu thiếu, chương trình dừng và báo rõ.

## 5. Những gì CHƯA được kiểm chứng trong môi trường của người viết

Phần thống kê (khử trùng lặp, chia theo thời gian, nested CV, tinh chỉnh, baseline, ablation, kiểm tra rò rỉ ngoại tuyến)
đã chạy thử trên dữ liệu GIẢ nên logic chạy được, nhưng chưa có số liệu thật. Chưa chạy thử: tải RSS và trang báo thật,
`--online` của `kiem_tra_ro_ri.py`, tách từ bằng pyvi, giao diện tkinter, và `phobert_finetune.py`. Nếu gặp lỗi,
hãy gửi nguyên văn thông báo lỗi để được sửa.
