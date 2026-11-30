"""Validate TV1 outputs and report outstanding team dependencies separately."""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path

from geometry import score_image

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/m1_yolo"


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        return reader.fieldnames, list(reader)


def main():
    checks, pending = [], []
    spec = json.loads((OUT / "pool_spec.json").read_text(encoding="utf-8"))
    _, manifest = read_csv(OUT / "manifest_raw.csv")
    by_id = {r["sample_id"]: r for r in manifest}
    assert len(manifest) == len(by_id) == spec["count"]
    assert sorted(by_id) == spec["sample_ids"]
    checks.append(f"Pool: {len(manifest)} unique sample IDs matching frozen spec")
    hashes = []
    for row in manifest:
        image = ROOT / "data/images" / row["file_name"]
        assert hashlib.sha256(image.read_bytes()).hexdigest() == row["checksum"], row["sample_id"]
        assert row["rights_status"] == "allowed" and row["role"] == "pool"
        assert row["license_id"] in {"4", "5"}
        hashes.append(row["checksum"])
    assert len(set(hashes)) == len(hashes)
    checks.append("All original image SHA256 values match; no exact byte duplicates")
    detections = json.loads((OUT / "detections.json").read_text(encoding="utf-8"))
    config = json.loads((OUT / "protocol_snapshot.json").read_text(encoding="utf-8"))
    assert len(detections["images"]) == len(manifest)
    assert {i["sample_id"] for i in detections["images"]} == set(by_id)
    for item in detections["images"]:
        for box in item["detections"]:
            x1, y1, x2, y2 = box["xyxy"]
            assert all(math.isfinite(v) for v in [x1, y1, x2, y2, box["confidence"]])
            assert 0 <= x1 < x2 <= item["width"] + .01
            assert 0 <= y1 < y2 <= item["height"] + .01
            assert 0 <= box["confidence"] <= 1
            assert (box["class_id"], box["class_name"]) in {(0, "person"), (2, "car")}
    checks.append("Detection coverage, coordinate bounds, class IDs and confidence values valid")
    expected = [{"sample_id": i["sample_id"], **score_image(i["detections"], config["geometry"])} for i in detections["images"]]
    expected.sort(key=lambda item: (-item["passed_rules"], -item["quality"], item["sample_id"]))
    headers, selected = read_csv(OUT / "proposed.csv")
    assert headers == ["method", "rank", "sample_id"]
    assert len(selected) == config["k"]
    assert [int(r["rank"]) for r in selected] == list(range(1, config["k"] + 1))
    assert all(r["method"] == "proposed" for r in selected)
    assert [r["sample_id"] for r in selected] == [r["sample_id"] for r in expected[:config["k"]]]
    checks.append(f"Top-{config['k']}: exact rank sequence and independently recomputed geometry order match")
    assert (ROOT / "evidence/grid_proposed.jpg").stat().st_size > 0
    checks.append("Proposed contact sheet exists; original images retained for full-resolution review")

    submission = json.loads((ROOT / "submission.json").read_text(encoding="utf-8"))
    assert submission["schema"] == "day16-codex-v1" and submission["track"] == "B"
    if not submission.get("group_id", "").strip():
        pending.append("TV4/group: fill the group_id before submission")
    protocol = submission["protocol"]
    if protocol.get("k") != config["k"] or protocol.get("evaluation_unit") != "image" or not protocol.get("verification_rule"):
        pending.append("TV4: finalize submission.json using reviewed protocol, image unit and K=20")
    if config["status"] != "frozen":
        pending.append("TV3/group: review proposed verification rule and geometry before human evaluation; freeze configuration before labels")
    _, final_manifest = read_csv(ROOT / "data_manifest.csv")
    final_ids = {r["sample_id"] for r in final_manifest if r.get("rights_status") == "allowed" and r.get("role") == "pool"}
    if not set(by_id).issubset(final_ids):
        pending.append("TV3: complete final 16-column data_manifest.csv and audit attribution/sharing and scene groups")
    headers, evidence = read_csv(ROOT / "evidence/selected.csv")
    assert headers == ["method", "rank", "sample_id", "verified", "reference"]
    if not evidence:
        pending.append("TV2/TV3: baseline outputs, manual verification and final selected.csv are missing")
    else:
        seen = {}
        for method in ("baseline", "proposed"):
            rows = [r for r in evidence if r["method"] == method]
            ranks = [int(r["rank"]) for r in rows]
            assert len(ranks) == len(set(ranks))
            assert all(1 <= rank <= config["k"] for rank in ranks)
            if sorted(ranks) != list(range(1, config["k"] + 1)):
                pending.append(f"TV3: incomplete verified top-K for {method}")
            for row in rows:
                assert row["sample_id"] in by_id
                assert row["verified"] in {"true", "false"}
                assert row["reference"].strip()
                if row["sample_id"] in seen:
                    assert seen[row["sample_id"]] == row["verified"], "Overlapping sample verification differs"
                seen[row["sample_id"]] = row["verified"]
    if "[Nêu" in (ROOT / "README.md").read_text(encoding="utf-8"):
        pending.append("TV4: finish report, measured results, failure examples and member contributions")
    if any(r["share_allowed"] != "yes" for r in manifest):
        pending.append("Media sharing: originals and contact sheet stay local until QA clears attribution/sharing; share code/metadata and downloader instead")
    report = {"tv1_checks_passed": checks, "team_dependencies_pending": pending,
              "submission_complete": not pending,
              "note": "No precision has been invented or inferred from detector/geometry scores."}
    (OUT / "validation_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
