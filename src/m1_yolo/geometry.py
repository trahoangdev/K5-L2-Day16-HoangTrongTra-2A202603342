"""Three explicitly provisional 2D person/car rules; no human labels are used."""
from __future__ import annotations

import math


def evaluate_pair(person: dict, car: dict, config: dict) -> dict:
    px1, py1, px2, py2 = map(float, person["xyxy"])
    cx1, cy1, cx2, cy2 = map(float, car["xyxy"])
    pw, ph, cw, ch = px2 - px1, py2 - py1, cx2 - cx1, cy2 - cy1
    if min(pw, ph, cw, ch) <= 0:
        raise ValueError("Bounding boxes must have positive area")
    overlap = max(0., min(px2, cx2) - max(px1, cx1)) * max(0., min(py2, cy2) - max(py1, cy1))
    overlap_ratio = overlap / (pw * ph)
    center_inside = cx1 <= (px1 + px2) / 2 <= cx2 and cy1 <= (py1 + py2) / 2 <= cy2
    gap_ratio = max(0., cx1 - px2, px1 - cx2) / cw
    foot_ratio = abs(py2 - cy2) / max(ph, ch)
    checks = {
        "outside_proxy": not center_inside and overlap_ratio <= config["max_person_car_overlap"],
        "near_proxy": gap_ratio <= config["max_horizontal_gap_car_width"],
        "ground_proxy": foot_ratio <= config["max_foot_delta_pair_height"],
    }
    confidence = math.sqrt(float(person["confidence"]) * float(car["confidence"]))
    quality = .4 * (1 - min(gap_ratio, 1.)) + .4 * (1 - min(foot_ratio, 1.)) + .2 * confidence
    return {
        "rules": checks, "passed_rules": sum(checks.values()), "all_rules_pass": all(checks.values()),
        "quality": quality, "pair_confidence": confidence,
        "person_overlap_ratio": overlap_ratio, "horizontal_gap_ratio": gap_ratio,
        "foot_delta_ratio": foot_ratio, "person": person, "car": car,
    }


def score_image(detections: list[dict], config: dict) -> dict:
    people = [d for d in detections if d["class_name"] == "person"]
    cars = [d for d in detections if d["class_name"] == "car"]
    pairs = [evaluate_pair(person, car, config) for person in people for car in cars]
    if not pairs:
        return {"passed_rules": 0, "quality": 0., "all_rules_pass": False, "best_pair": None, "pair_count": 0}
    best = max(pairs, key=lambda p: (p["passed_rules"], p["quality"], p["pair_confidence"]))
    return {"passed_rules": best["passed_rules"], "quality": best["quality"],
            "all_rules_pass": best["all_rules_pass"], "best_pair": best, "pair_count": len(pairs)}
