"""Detect person/car, rank with frozen geometry, and export a top-K contact sheet.

Run from any directory. This program never reads COCO annotations, captions,
human verification, baseline results, or the final evidence/selected.csv.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from geometry import score_image

ROOT = Path(__file__).resolve().parents[2]
SRC = Path(__file__).resolve().parent
OUT = ROOT / "outputs/m1_yolo"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, data: object) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_manifest(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows or len({r["sample_id"] for r in rows}) != len(rows):
        raise ValueError("Manifest must contain unique sample IDs")
    for row in rows:
        if row["rights_status"] != "allowed" or row["role"] != "pool":
            raise ValueError(f"Image is not allowed/pool: {row['sample_id']}")
        image_path = (ROOT / "data/images" / row["file_name"]).resolve()
        if image_path.parent != (ROOT / "data/images").resolve():
            raise ValueError("Image path must stay inside data/images")
        if sha256(image_path) != row["checksum"]:
            raise ValueError(f"Image checksum mismatch: {row['sample_id']}")
        row["image_path"] = str(image_path)
    return sorted(rows, key=lambda r: r["sample_id"])


def render_grid(top: list[dict], output: Path, k: int) -> None:
    columns, tile_w, image_h, footer_h = 4, 440, 300, 70
    nrows = math.ceil(len(top) / columns)
    canvas = Image.new("RGB", (columns * tile_w, 62 + nrows * (image_h + footer_h)), "#f4f4f4")
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 18)
        title_font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 24)
    except OSError:
        font = ImageFont.load_default(size=18)
        title_font = ImageFont.load_default(size=24)
    draw.text((12, 8), f"YOLOv8s + geometry | Top {k} | UNVERIFIED candidates", fill="black", font=title_font)
    draw.text((12, 36), "Local review copy. Person=green, car=orange. Inspect original images for human verification.", fill="black", font=font)
    for index, item in enumerate(top):
        x = index % columns * tile_w
        y = 62 + index // columns * (image_h + footer_h)
        with Image.open(ROOT / item["image_path"]) as source:
            picture = source.convert("RGB")
        annotation = ImageDraw.Draw(picture)
        pair = item["best_pair"]
        if pair:
            for key, color in [("person", "#00ee55"), ("car", "#ff9900")]:
                annotation.rectangle(pair[key]["xyxy"], outline=color, width=3)
        picture.thumbnail((tile_w - 10, image_h - 8))
        canvas.paste(picture, (x + (tile_w - picture.width) // 2, y + (image_h - picture.height) // 2))
        draw.text((x + 8, y + image_h), f"#{index + 1} {item['sample_id']}", font=font, fill="black")
        draw.text((x + 8, y + image_h + 23), f"rules={item['passed_rules']}/3 quality={item['quality']:.4f}", font=font, fill="black")
        draw.text((x + 8, y + image_h + 45), "Human verified: NOT YET", font=font, fill="#8a2200")
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output, quality=92)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=OUT / "manifest_raw.csv")
    parser.add_argument("--protocol", type=Path, default=SRC / "protocol_proposal.json")
    parser.add_argument("--device", default="auto", help="auto, cpu, or CUDA index such as 0")
    parser.add_argument("--reuse-detections", action="store_true", help="Rebuild ranking/grid from a matching frozen detection cache")
    parser.add_argument("--limit", type=int, default=None, help="Smoke test only; writes separately under outputs/m1_yolo/smoke")
    args = parser.parse_args()
    config = json.loads(args.protocol.read_text(encoding="utf-8"))
    rows = read_manifest(args.manifest)
    if args.limit is not None:
        if args.limit < 1:
            parser.error("limit must be positive")
        rows = rows[:args.limit]
    target = OUT / "smoke" if args.limit is not None else OUT
    target.mkdir(parents=True, exist_ok=True)
    k = min(config["k"], len(rows)) if args.limit is not None else config["k"]
    if len(rows) < k:
        raise ValueError("Pool is smaller than K")
    pool_fingerprint = hashlib.sha256(json.dumps(
        [(r["sample_id"], r["checksum"]) for r in rows], separators=(",", ":")
    ).encode()).hexdigest()
    # Canonical JSON survives Git's LF/CRLF conversion on another machine.
    config_hash = hashlib.sha256(json.dumps(config, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    detections_path = target / "detections.json"
    started = time.perf_counter()

    if args.reuse_detections:
        payload = json.loads(detections_path.read_text(encoding="utf-8"))
        if payload["pool_fingerprint"] != pool_fingerprint or payload["protocol_sha256"] != config_hash:
            raise ValueError("Detection cache belongs to a different pool/protocol")
        if [item["sample_id"] for item in payload["images"]] != [r["sample_id"] for r in rows]:
            raise ValueError("Detection cache IDs do not match the manifest")
    else:
        import torch
        os.environ["YOLO_CONFIG_DIR"] = str(SRC / ".cache/ultralytics")
        from ultralytics import YOLO, settings
        settings.update({"sync": False})

        torch.manual_seed(config["seed"])
        device = "0" if args.device == "auto" and torch.cuda.is_available() else args.device
        if device == "auto":
            device = "cpu"
        if device != "cpu" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable; use the GPU venv")
        weights = SRC / ".cache" / config["model"]
        weights.parent.mkdir(parents=True, exist_ok=True)
        if not weights.exists():
            import requests
            part = weights.with_suffix(weights.suffix + ".part")
            with requests.get(config["weights_url"], stream=True, timeout=(15, 90)) as response:
                response.raise_for_status()
                with part.open("wb") as stream:
                    for chunk in response.iter_content(1024 * 1024):
                        stream.write(chunk)
            if sha256(part) != config["weights_sha256"]:
                raise ValueError("Downloaded model weight SHA256 differs from frozen configuration")
            part.replace(weights)
        if sha256(weights) != config["weights_sha256"]:
            raise ValueError("Model weight SHA256 differs from frozen configuration")
        model = YOLO(str(weights))
        print(f"Inference: {len(rows)} images, device={device}, model={config['model']}", flush=True)
        inference_started = time.perf_counter()
        image_results = []
        # A Python list is treated by Ultralytics as ONE in-memory batch,
        # ignoring batch=1. A text source manifest uses the file loader and
        # actually limits GPU memory to the configured batch size.
        sources = SRC / ".cache" / ("sources_smoke.txt" if args.limit is not None else "sources.txt")
        sources.write_text("\n".join(r["image_path"] for r in rows) + "\n", encoding="utf-8")
        predictions = model.predict(source=str(sources),
                                    stream=True, device=device, verbose=False,
                                    save=False, **config["inference"])
        for row, result in zip(rows, predictions, strict=True):
            if Path(result.path).resolve() != Path(row["image_path"]).resolve():
                raise ValueError("Model result order differs from input manifest")
            boxes = []
            for coords, confidence, class_id in zip(result.boxes.xyxy.cpu().tolist(),
                                                     result.boxes.conf.cpu().tolist(),
                                                     result.boxes.cls.cpu().tolist(), strict=True):
                boxes.append({"class_id": int(class_id), "class_name": result.names[int(class_id)],
                              "confidence": float(confidence), "xyxy": [float(v) for v in coords]})
            image_results.append({"sample_id": row["sample_id"],
                                  "image_path": Path(row["image_path"]).relative_to(ROOT).as_posix(),
                                  "width": int(result.orig_shape[1]), "height": int(result.orig_shape[0]),
                                  "detections": boxes})
            if len(image_results) % 20 == 0:
                print(f"Detected {len(image_results)}/{len(rows)}", flush=True)
        if device != "cpu":
            torch.cuda.synchronize()
        payload = {
            "schema": "tv1-detections-v1", "coordinate_format": "xyxy pixels in original image",
            "class_map": {"0": "person", "2": "car"}, "pool_fingerprint": pool_fingerprint,
            "manifest_sha256": sha256(args.manifest), "protocol_sha256": config_hash,
            "model": config["model"], "model_sha256": sha256(weights),
            "device": device, "gpu": torch.cuda.get_device_name(int(device)) if device != "cpu" else None,
            "python": platform.python_version(), "torch": torch.__version__,
            "torchvision": importlib.metadata.version("torchvision"),
            "ultralytics": importlib.metadata.version("ultralytics"),
            "cuda_runtime": torch.version.cuda, "inference": config["inference"],
            "inference_seconds": time.perf_counter() - inference_started,
            "created_at_utc": datetime.now(timezone.utc).isoformat(), "images": image_results,
        }
        write_json(detections_path, payload)

    ranked = [{**item, **score_image(item["detections"], config["geometry"])} for item in payload["images"]]
    ranked.sort(key=lambda item: (-item["passed_rules"], -item["quality"], item["sample_id"]))
    for rank, item in enumerate(ranked, 1):
        item["rank"] = rank
    top = ranked[:k]
    with (target / "proposed.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["method", "rank", "sample_id"])
        writer.writeheader()
        writer.writerows({"method": "proposed", "rank": i + 1, "sample_id": item["sample_id"]}
                         for i, item in enumerate(top))
    write_json(target / "ranking_details.json", {
        "protocol_status": config["status"], "protocol_sha256": config_hash,
        "pool_fingerprint": pool_fingerprint, "k": k,
        "note": "Algorithm scores only; no human verification or measured precision is supplied.",
        "images": ranked,
    })
    write_json(target / "protocol_snapshot.json", config)
    grid_path = target / "grid_smoke.jpg" if args.limit is not None else ROOT / "evidence/grid_proposed.jpg"
    render_grid(top, grid_path, k)
    summary = {
        "protocol_status": config["status"], "count": len(rows), "k": k,
        "device": payload["device"], "gpu": payload["gpu"],
        "all_rules_pass_pool": sum(item["all_rules_pass"] for item in ranked),
        "all_rules_pass_topk": sum(item["all_rules_pass"] for item in top),
        "fallback_topk": [item["sample_id"] for item in top if not item["all_rules_pass"]],
        "no_pair_count": sum(item["best_pair"] is None for item in ranked),
        "grid": grid_path.relative_to(ROOT).as_posix(),
        "local_media_only": True, "human_verified_count": 0, "precision_at_k": None,
        "inference_seconds": payload["inference_seconds"], "this_command_seconds": time.perf_counter() - started,
        "pool_fingerprint": pool_fingerprint, "protocol_sha256": config_hash,
    }
    write_json(target / "run_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
