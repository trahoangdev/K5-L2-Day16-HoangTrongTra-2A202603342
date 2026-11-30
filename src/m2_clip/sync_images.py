"""
Tải đúng 175 ảnh COCO 2017 Val theo outputs/m1_yolo/manifest_raw.csv
và kiểm tra SHA-256 từng file để đảm bảo khớp 100% với TV1 (Hoàng Trọng Trà).
"""

import csv
import hashlib
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


ROOT = Path(r"C:\Users\ADMIN\Desktop\V5AI\K5-L2-Day16-HoangTrongTra-2A202603342")
MANIFEST = ROOT / "outputs" / "m1_yolo" / "manifest_raw.csv"
IMG_DIR = ROOT / "data" / "images"
IMG_DIR.mkdir(parents=True, exist_ok=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def download_one(row: dict) -> tuple[str, str]:
    fname = row["file_name"].strip()
    url = row["source_url"].strip()
    expected = row["checksum"].strip()
    dest = IMG_DIR / fname
    if dest.exists() and sha256_file(dest) == expected:
        return fname, "cached"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = resp.read()
    dest.write_bytes(data)
    actual = hashlib.sha256(data).hexdigest()
    if expected and actual != expected:
        raise ValueError(f"SHA256 mismatch for {fname}: {actual} != {expected}")
    return fname, "ok"


def main() -> None:
    with MANIFEST.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    print(f"[INFO] Bắt đầu tải & kiểm SHA-256 cho {len(rows)} ảnh vào {IMG_DIR}...")
    ok = cached = failed = 0
    with ThreadPoolExecutor(max_workers=12) as pool:
        futs = [pool.submit(download_one, r) for r in rows]
        for fut in as_completed(futs):
            try:
                _, status = fut.result()
                if status == "cached":
                    cached += 1
                else:
                    ok += 1
            except Exception as exc:
                failed += 1
                print(f"[ERR] {exc}")
    print(f"[DONE] Tải mới: {ok} | Có sẵn khớp SHA256: {cached} | Lỗi: {failed} / Tổng: {len(rows)}")


if __name__ == "__main__":
    main()
