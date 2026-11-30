"""
Task T10 (Mở rộng) — Dương Quốc Anh (TV2 - RTX 3050 Ti)
Hybrid Rerank: Dùng tọa độ box (person, car) từ detections.json của TV1,
crop vùng hợp nhất của từng cặp (person, car) gần nhau rồi cho CLIP chấm điểm lại theo prompt.

Cách chạy (sau khi TV1 push outputs/m1_yolo/detections.json):
  python src/m2_clip/run_hybrid.py --images-dir data/images --detections outputs/m1_yolo/detections.json --k 20
"""

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import open_clip
import torch
from PIL import Image


def box_edge_distance(b1: list[float], b2: list[float]) -> float:
    dx = max(0.0, max(b1[0] - b2[2], b2[0] - b1[2]))
    dy = max(0.0, max(b1[1] - b2[3], b2[1] - b1[3]))
    return math.hypot(dx, dy)


def crop_union_pair(img: Image.Image, b1: list[float], b2: list[float], pad_ratio: float = 0.15) -> Image.Image:
    w, h = img.size
    x1 = min(b1[0], b2[0])
    y1 = min(b1[1], b2[1])
    x2 = max(b1[2], b2[2])
    y2 = max(b1[3], b2[3])
    pw = (x2 - x1) * pad_ratio
    ph = (y2 - y1) * pad_ratio
    cx1 = max(0, int(x1 - pw))
    cy1 = max(0, int(y1 - ph))
    cx2 = min(w, int(x2 + pw))
    cy2 = min(h, int(y2 + ph))
    return img.crop((cx1, cy1, cx2, cy2))


def save_grid(ranked_items: list[dict], out_path: Path, prompt: str) -> None:
    n = len(ranked_items)
    if n == 0:
        return
    cols = min(5, n)
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.4, rows * 3.2))
    if rows == 1 and cols == 1:
        axes = [[axes]]
    elif rows == 1:
        axes = [axes]
    elif cols == 1:
        axes = [[ax] for ax in axes]

    for idx in range(rows * cols):
        r, c = divmod(idx, cols)
        ax = axes[r][c]
        ax.axis("off")
        if idx < n:
            item = ranked_items[idx]
            img = Image.open(item["path"]).convert("RGB")
            ax.imshow(img)
            ax.set_title(
                f"#{item['rank']} | {item['sample_id']}\nHybrid={item['score']:.3f}",
                fontsize=9,
                fontweight="bold",
            )

    fig.suptitle(f"Hybrid: YOLO Crop + CLIP Rerank (Top-{n})\nPrompt: \"{prompt}\"", fontsize=11, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[OK] Đã xuất lưới ảnh Hybrid: {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Hybrid YOLO Crop + CLIP Rerank (Task T10)")
    parser.add_argument("--images-dir", type=Path, default=Path("data/images"))
    parser.add_argument("--detections", type=Path, default=Path("outputs/m1_yolo/detections.json"))
    parser.add_argument("--prompt", type=str, default="a photo of a person outside and near a car")
    parser.add_argument("--k", type=int, default=20)
    parser.add_argument("--model", type=str, default="ViT-B-32")
    parser.add_argument("--pretrained", type=str, default=r"C:\Users\ADMIN\.cache\vit_b_32_openai.safetensors")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/m2_clip"))
    args = parser.parse_args()

    if not args.detections.exists():
        raise FileNotFoundError(f"Chưa thấy {args.detections}. Hãy git pull sau khi TV1 push outputs/m1_yolo/detections.json.")

    raw_json = json.loads(args.detections.read_text(encoding="utf-8"))
    det_data = raw_json["images"] if isinstance(raw_json, dict) and "images" in raw_json else raw_json
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _, preprocess = open_clip.create_model_and_transforms(args.model, pretrained=args.pretrained)
    tokenizer = open_clip.get_tokenizer(args.model)
    model = model.to(device).eval()

    with torch.no_grad():
        text_feat = model.encode_text(tokenizer([args.prompt]).to(device))
        text_feat = text_feat / text_feat.norm(dim=-1, keepdim=True)

    results = []
    for entry in det_data:
        sid = entry["sample_id"]
        if "image_path" in entry:
            img_path = Path(entry["image_path"])
            if not img_path.exists():
                img_path = args.images_dir / img_path.name
        else:
            img_path = args.images_dir / entry["filename"]
        if not img_path.exists():
            continue

        dets = entry.get("detections", entry.get("boxes", []))
        persons = [b for b in dets if b.get("class_name", b.get("label")) == "person"]
        cars = [b for b in dets if b.get("class_name", b.get("label")) == "car"]
        if not persons or not cars:
            continue

        img = Image.open(img_path).convert("RGB")
        crops = []
        for p in persons:
            pb = p["xyxy"]
            ph = max(1.0, pb[3] - pb[1])
            for c in cars:
                cb = c["xyxy"]
                ch = max(1.0, cb[3] - cb[1])
                dist = box_edge_distance(pb, cb) / ph
                ratio = ph / ch
                if dist <= 0.6 and 0.2 <= ratio <= 2.0:
                    crops.append(preprocess(crop_union_pair(img, pb, cb)))

        if not crops:
            continue

        with torch.no_grad():
            batch = torch.stack(crops[:8]).to(device)
            feats = model.encode_image(batch)
            feats = feats / feats.norm(dim=-1, keepdim=True)
            best_score = float((feats @ text_feat.T).max().item())

        results.append({"sample_id": sid, "filename": img_path.name, "path": img_path, "score": best_score})

    results.sort(key=lambda x: (-x["score"], x["sample_id"]))
    for rank, item in enumerate(results, start=1):
        item["rank"] = rank

    top_k = results[: min(args.k, len(results))]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    hybrid_csv = args.out_dir / "hybrid.csv"
    grid_out = args.out_dir / "grid_hybrid.jpg"
    with hybrid_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["method", "rank", "sample_id", "verified", "reference"])
        for item in top_k:
            writer.writerow(["hybrid", item["rank"], item["sample_id"], "", str(grid_out).replace("\\", "/")])

    save_grid(top_k, grid_out, args.prompt)
    print(f"[OK] Đã lưu Hybrid Top-{len(top_k)}: {hybrid_csv}")


if __name__ == "__main__":
    main()
