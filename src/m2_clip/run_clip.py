"""
Task T02 & T06 — Dương Quốc Anh (TV2 - RTX 3050 Ti)
Phương pháp Đối chứng (Baseline): Tìm kiếm tình huống hiếm bằng CLIP toàn ảnh theo prompt.

Cách chạy:
  python src/m2_clip/run_clip.py --images-dir data/images --k 20 --prompt "a photo of a person standing right next to a car"

Đầu ra:
  1. outputs/m2_clip/scores_clip.csv     (điểm CLIP của toàn bộ kho ảnh)
  2. outputs/m2_clip/baseline.csv        (Top-K chuẩn format evidence/selected.csv)
  3. evidence/grid_baseline.jpg          (lưới ảnh Top-K đánh số để TV3 chấm thủ công)
"""

import argparse
import csv
import math
from pathlib import Path

import matplotlib.pyplot as plt
import open_clip
import torch
from PIL import Image


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def load_image_list(images_dir: Path, manifest_path: Path | None) -> list[tuple[str, Path]]:
    """
    Đọc danh sách (sample_id, image_path).
    Ưu tiên đọc từ manifest_raw.csv (do TV1 sinh) để khớp tuyệt đối sample_id toàn nhóm.
    Nếu chưa có manifest, tự quét thư mục images_dir theo thứ tự tên file.
    """
    if manifest_path and manifest_path.exists():
        items = []
        with manifest_path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                sid = (row.get("sample_id") or "").strip()
                fname = (row.get("file_name") or row.get("filename") or row.get("source_item_id") or "").strip()
                if not sid or not fname:
                    continue
                img_path = images_dir / fname
                if img_path.exists():
                    items.append((sid, img_path))
        if items:
            print(f"[INFO] Đã đọc {len(items)} ảnh khớp từ manifest: {manifest_path}")
            return items

    files = sorted(
        p for p in images_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
    items = [(f"img-{idx:03d}", p) for idx, p in enumerate(files, start=1)]
    print(f"[INFO] Quét trực tiếp {len(items)} ảnh trong {images_dir}")
    return items


def save_grid(ranked_items: list[dict], out_path: Path, prompt: str) -> None:
    """Vẽ lưới ảnh Top-K có đánh số thứ tự (#1..#K), sample_id và điểm CLIP."""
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
                f"#{item['rank']} | {item['sample_id']}\nCLIP={item['score']:.3f}",
                fontsize=9,
                fontweight="bold",
            )

    fig.suptitle(f"Baseline: CLIP ViT-B-32 (Top-{n})\nPrompt: \"{prompt}\"", fontsize=11, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[OK] Đã xuất lưới ảnh minh chứng: {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Baseline CLIP retrieval (Day 16 - Track B)")
    parser.add_argument("--images-dir", type=Path, default=Path("data/images"))
    parser.add_argument("--manifest", type=Path, default=Path("outputs/m1_yolo/manifest_raw.csv"))
    parser.add_argument("--prompt", type=str, default="a photo of a person outside and near a car")
    parser.add_argument("--k", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size an toàn cho 4GB VRAM")
    parser.add_argument("--model", type=str, default="ViT-B-32")
    parser.add_argument("--pretrained", type=str, default="openai")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/m2_clip"))
    parser.add_argument("--grid-out", type=Path, default=Path("evidence/grid_baseline.jpg"))
    args = parser.parse_args()

    if not args.images_dir.exists():
        raise FileNotFoundError(
            f"Không tìm thấy thư mục ảnh: {args.images_dir}. "
            "Chờ TV1 đẩy data/images/ hoặc truyền --images-dir <đường_dẫn>."
        )

    items = load_image_list(args.images_dir, args.manifest)
    if not items:
        raise ValueError(f"Không có ảnh hợp lệ nào trong {args.images_dir}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Thiết bị chạy: {device.upper()} | Model: {args.model} ({args.pretrained})")

    model, _, preprocess = open_clip.create_model_and_transforms(args.model, pretrained=args.pretrained)
    tokenizer = open_clip.get_tokenizer(args.model)
    model = model.to(device).eval()

    # 1. Mã hóa câu prompt thành vector chữ chuẩn hóa L2
    with torch.no_grad():
        text_tokens = tokenizer([args.prompt]).to(device)
        text_features = model.encode_text(text_tokens)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

    # 2. Mã hóa từng batch ảnh thành vector ảnh & tính cosine similarity
    results = []
    for start in range(0, len(items), args.batch_size):
        batch = items[start : start + args.batch_size]
        tensors = []
        valid_batch = []
        for sid, img_path in batch:
            try:
                img = Image.open(img_path).convert("RGB")
                tensors.append(preprocess(img))
                valid_batch.append((sid, img_path))
            except Exception as exc:
                print(f"[WARN] Bỏ qua ảnh lỗi {img_path.name}: {exc}")

        if not tensors:
            continue

        batch_tensor = torch.stack(tensors).to(device)
        with torch.no_grad():
            img_features = model.encode_image(batch_tensor)
            img_features = img_features / img_features.norm(dim=-1, keepdim=True)
            sims = (img_features @ text_features.T).squeeze(-1).cpu().tolist()
            if isinstance(sims, float):
                sims = [sims]

        for (sid, img_path), score in zip(valid_batch, sims):
            results.append({
                "sample_id": sid,
                "filename": img_path.name,
                "path": img_path,
                "score": float(score),
            })

    # 3. Xếp hạng tất định (điểm giảm dần, nếu bằng điểm thì theo sample_id tăng dần)
    results.sort(key=lambda x: (-x["score"], x["sample_id"]))
    for rank, item in enumerate(results, start=1):
        item["rank"] = rank

    # 4. Ghi outputs/m2_clip/scores_clip.csv (toàn bộ kho ảnh)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    scores_csv = args.out_dir / "scores_clip.csv"
    with scores_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["rank", "sample_id", "filename", "clip_score"])
        for item in results:
            writer.writerow([item["rank"], item["sample_id"], item["filename"], f"{item['score']:.6f}"])
    print(f"[OK] Đã lưu bảng điểm đầy đủ: {scores_csv}")

    # 5. Ghi outputs/m2_clip/baseline.csv (Top-K đúng chuẩn 5 cột của evidence/selected.csv)
    top_k = results[: min(args.k, len(results))]
    baseline_csv = args.out_dir / "baseline.csv"
    with baseline_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["method", "rank", "sample_id", "verified", "reference"])
        for item in top_k:
            writer.writerow(["baseline", item["rank"], item["sample_id"], "", str(args.grid_out).replace("\\", "/")])
    print(f"[OK] Đã lưu Top-{len(top_k)} chuẩn selected.csv: {baseline_csv}")

    # 6. Vẽ lưới ảnh Top-K
    save_grid(top_k, args.grid_out, args.prompt)


if __name__ == "__main__":
    main()
