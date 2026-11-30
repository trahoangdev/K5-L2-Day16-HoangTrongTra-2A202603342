"""Freeze a COCO image pool and source metadata, without target-relation labels.

Only broad vehicle classes and an explicit image-license allowlist select the
pool. Person annotations, captions and relation labels are never exported to
the retrieval methods. Downloaded originals remain local until QA clears sharing.
"""
from __future__ import annotations

import argparse
import binascii
import csv
import hashlib
import json
import random
import struct
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import requests
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
CACHE = Path(__file__).resolve().parent / ".cache"
OUT = ROOT / "outputs/m1_yolo"
IMAGES = ROOT / "data/images"
COCO_BUCKET = "https://s3.amazonaws.com/images.cocodataset.org"
ANNOTATIONS_URL = f"{COCO_BUCKET}/annotations/annotations_trainval2017.zip"
FIELDS = [
    "sample_id", "source_name", "source_url", "source_version", "source_item_id",
    "access_date", "license_ref", "rights_status", "approved_use",
    "rights_checked_on", "rights_checked_by", "share_allowed", "transformations",
    "checksum", "role", "group_id", "file_name", "width", "height",
    "flickr_url", "license_name", "license_id", "rights_note",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        try:
            with requests.get(url, stream=True, timeout=(15, 90)) as response:
                response.raise_for_status()
                part = path.with_suffix(path.suffix + ".part")
                with part.open("wb") as stream:
                    for chunk in response.iter_content(1024 * 1024):
                        stream.write(chunk)
                part.replace(path)
            return
        except requests.RequestException:
            if attempt == 2:
                raise
            time.sleep(attempt + 1)


def save_json(path: Path, data: object) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_validation_metadata() -> bytes:
    """Read just the validation JSON from the official ZIP using verified ranges."""
    cached = CACHE / "instances_val2017.json"
    if cached.exists():
        return cached.read_bytes()
    archive = CACHE / "annotations_trainval2017.zip"
    if archive.exists():
        with zipfile.ZipFile(archive) as bundle:
            raw = bundle.read("annotations/instances_val2017.json")
    else:
        def get_range(value: str) -> bytes:
            response = requests.get(ANNOTATIONS_URL, headers={"Range": value}, timeout=(15, 120))
            if response.status_code != 206:
                raise RuntimeError(f"Expected HTTP 206 for ZIP range, got {response.status_code}")
            return response.content

        tail = get_range("bytes=-65557")
        end = tail.rfind(b"PK\x05\x06")
        if end < 0:
            raise ValueError("ZIP end record not found")
        record = struct.unpack_from("<4s4H2LH", tail, end)
        cd_size, cd_offset = record[5], record[6]
        directory = get_range(f"bytes={cd_offset}-{cd_offset + cd_size - 1}")
        pos = 0
        wanted = b"annotations/instances_val2017.json"
        while pos < len(directory):
            entry = struct.unpack_from("<4s6H3L5H2L", directory, pos)
            if entry[0] != b"PK\x01\x02":
                raise ValueError("Invalid ZIP directory")
            name_len, extra_len, comment_len = entry[10:13]
            name = directory[pos + 46:pos + 46 + name_len]
            if name == wanted:
                offset, compressed_size, expected_crc = entry[16], entry[8], entry[7]
                local = get_range(f"bytes={offset}-{offset + 29}")
                header = struct.unpack("<4s5H3L2H", local)
                start = offset + 30 + header[9] + header[10]
                compressed = get_range(f"bytes={start}-{start + compressed_size - 1}")
                if entry[4] != 8:
                    raise ValueError("Expected ZIP deflate compression")
                raw = zlib.decompress(compressed, -15)
                if len(raw) != entry[9] or binascii.crc32(raw) & 0xFFFFFFFF != expected_crc:
                    raise ValueError("ZIP member checksum/size mismatch")
                break
            pos += 46 + name_len + extra_len + comment_len
        else:
            raise ValueError("Validation metadata not found in COCO ZIP")
    cached.write_bytes(raw)
    return raw


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=175)
    parser.add_argument("--seed", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.count < 20 or args.workers < 1:
        parser.error("count must be at least 20 and workers must be positive")
    CACHE.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    IMAGES.mkdir(parents=True, exist_ok=True)
    # A nested ignore is within TV1's ownership and travels with the data loader.
    ignore = IMAGES / ".gitignore"
    if not ignore.exists():
        ignore.write_text("*\n!.gitignore\n", encoding="utf-8")

    raw = read_validation_metadata()
    metadata = json.loads(raw)
    metadata_hash = hashlib.sha256(raw).hexdigest()
    licenses = {entry["id"]: entry for entry in metadata["licenses"]}
    # COCO license 4 = CC BY 2.0; 5 = CC BY-SA 2.0. Confirm URLs, not IDs alone.
    permitted = {
        entry["id"] for entry in licenses.values()
        if entry["url"].replace("http://", "https://").rstrip("/") in {
            "https://creativecommons.org/licenses/by/2.0",
            "https://creativecommons.org/licenses/by-sa/2.0",
        }
    }
    vehicle_ids = {c["id"] for c in metadata["categories"] if c["name"] in {"car", "bus", "truck"}}
    vehicle_images = {a["image_id"] for a in metadata["annotations"] if a["category_id"] in vehicle_ids}
    candidates = sorted(
        (i for i in metadata["images"] if i["id"] in vehicle_images and i["license"] in permitted),
        key=lambda item: item["id"],
    )
    print(f"Eligible images: {len(candidates)}; requested: {args.count}", flush=True)
    if len(candidates) < args.count:
        raise ValueError("Insufficient eligible images; choose a smaller count before freezing the pool")
    selected = sorted(random.Random(args.seed).sample(candidates, args.count), key=lambda i: i["id"])
    spec = {
        "schema": "tv1-pool-v1", "pool_id": f"coco2017-val-vehicles-{args.count}-seed{args.seed}-v1",
        "source": "COCO 2017 validation", "annotation_url": ANNOTATIONS_URL,
        "annotation_sha256": metadata_hash, "seed": args.seed, "count": args.count,
        "license_ids": sorted(permitted), "eligible_count": len(candidates),
        "selection_rule": "Uniform sample of images with COCO car, bus or truck annotation and CC BY/BY-SA 2.0 image license. No filtering on person or person-car relation. Vehicle-containing COCO images are not guaranteed street photos.",
        "sample_ids": [f"coco-val2017-{i['id']:012d}" for i in selected],
        "label_access": "Only broad vehicle metadata used to construct pool. No original boxes/person labels used by retrieval or exported to the shared pool.",
        "grouping": "unknown: distinct image IDs do not establish independent scenes",
    }
    spec_path = OUT / "pool_spec.json"
    if spec_path.exists() and json.loads(spec_path.read_text(encoding="utf-8")) != spec:
        raise ValueError("Existing pool spec differs; do not silently replace a frozen pool")
    save_json(spec_path, spec)
    manifest_path = OUT / "manifest_raw.csv"
    old_rows = {}
    if manifest_path.exists():
        with manifest_path.open(encoding="utf-8", newline="") as stream:
            old_rows = {r["sample_id"]: r for r in csv.DictReader(stream)}
    now = datetime.now(ZoneInfo("Asia/Bangkok")).date().isoformat()

    def fetch_image(item: dict) -> dict:
        sample_id = f"coco-val2017-{item['id']:012d}"
        filename = item["file_name"]
        url = f"{COCO_BUCKET}/val2017/{filename}"
        path = IMAGES / filename
        if not path.exists():
            download(url, path)
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            if image.size != (item["width"], item["height"]):
                raise ValueError(f"Image dimensions differ from COCO metadata: {sample_id}")
        checksum = sha256(path)
        previous = old_rows.get(sample_id)
        if previous and previous["checksum"] != checksum:
            raise ValueError(f"Frozen image checksum changed: {sample_id}")
        license_ = licenses[item["license"]]
        return {
            "sample_id": sample_id, "source_name": "COCO", "source_url": url,
            "source_version": "2017-val", "source_item_id": str(item["id"]),
            "access_date": previous["access_date"] if previous else now,
            "license_ref": license_["url"].replace("http://", "https://"),
            "rights_status": "allowed", "approved_use": "local educational PoC under image CC license; retain source and license",
            "rights_checked_on": now, "rights_checked_by": "Hoang Trong Tra (COCO license metadata)", "share_allowed": "review",
            "transformations": "none", "checksum": checksum, "role": "pool",
            "group_id": "unknown", "file_name": filename,
            "width": item["width"], "height": item["height"],
            "flickr_url": item.get("flickr_url", ""), "license_name": license_["name"],
            "license_id": item["license"],
            "rights_note": "Local educational use checked against COCO CC BY/BY-SA metadata. TV3 must independently audit attribution/sharing for final data_manifest.csv. No public media sharing yet.",
        }

    rows = []
    errors = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(fetch_image, item): item["id"] for item in selected}
        for future in as_completed(futures):
            try:
                rows.append(future.result())
            except Exception as error:
                errors.append({"source_item_id": futures[future], "error": str(error)})
            if (len(rows) + len(errors)) % 20 == 0:
                print(f"Downloaded/validated {len(rows)}/{args.count}; errors={len(errors)}", flush=True)
    rows.sort(key=lambda r: r["sample_id"])
    with manifest_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    if len({r["checksum"] for r in rows}) != len(rows):
        errors.append({"error": "Exact image duplicates found; do not claim independent samples"})
    save_json(OUT / "download_report.json", {
        "requested": args.count, "downloaded": len(rows), "errors": errors,
        "pool_spec_sha256": sha256(spec_path), "manifest_sha256": sha256(manifest_path),
        "qa_status": "TV1 checked license metadata for local educational use; TV3 final manifest and attribution/sharing audit pending",
    })
    if errors:
        raise RuntimeError(f"{len(errors)} issue(s); inspect outputs/m1_yolo/download_report.json")
    print(f"Prepared {len(rows)} images. Raw manifest ready for TV3; public sharing remains review.", flush=True)


if __name__ == "__main__":
    main()
