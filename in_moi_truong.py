"""In bảng môi trường chạy (để chép vào báo cáo) và lưu vào ket_qua/moi_truong.md.  Chạy: python in_moi_truong.py"""
import os
import platform
from importlib import metadata

LIBS = ["scikit-learn", "pandas", "numpy", "scipy", "matplotlib", "seaborn", "joblib", "requests",
        "beautifulsoup4", "pyvi", "torch", "transformers"]

rows = [("Hệ điều hành", platform.platform()), ("Python", platform.python_version()),
        ("Số nhân CPU", str(os.cpu_count()))]
for lib in LIBS:
    try:
        rows.append((lib, metadata.version(lib)))
    except metadata.PackageNotFoundError:
        rows.append((lib, "(chưa cài)"))

lines = ["| Thành phần | Phiên bản |", "| --- | --- |"] + [f"| {a} | {b} |" for a, b in rows]
text = "\n".join(lines)
print(text)
os.makedirs("ket_qua", exist_ok=True)
with open(os.path.join("ket_qua", "moi_truong.md"), "w", encoding="utf-8") as f:
    f.write(text)
print("\nĐã lưu ket_qua/moi_truong.md")
