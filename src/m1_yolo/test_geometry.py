"""Contract checks for the experimental geometry; run with unittest."""
import unittest

from geometry import evaluate_pair, score_image

CFG = {"max_person_car_overlap": .35, "max_horizontal_gap_car_width": .25, "max_foot_delta_pair_height": .35}


def box(name, coords):
    return {"class_name": name, "xyxy": coords, "confidence": .8}


class GeometryTests(unittest.TestCase):
    def test_person_beside_car(self):
        result = evaluate_pair(box("person", [75, 30, 95, 100]), box("car", [100, 50, 200, 100]), CFG)
        self.assertTrue(result["all_rules_pass"])

    def test_inside_cabin_does_not_pass_outside_rule(self):
        result = evaluate_pair(box("person", [120, 55, 140, 90]), box("car", [100, 50, 200, 100]), CFG)
        self.assertFalse(result["rules"]["outside_proxy"])

    def test_far_person_and_wrong_ground_fail(self):
        result = evaluate_pair(box("person", [0, 0, 20, 40]), box("car", [100, 50, 200, 100]), CFG)
        self.assertFalse(result["rules"]["near_proxy"])
        self.assertFalse(result["rules"]["ground_proxy"])

    def test_scale_invariance(self):
        p, c = box("person", [75, 30, 95, 100]), box("car", [100, 50, 200, 100])
        a = evaluate_pair(p, c, CFG)
        p["xyxy"] = [v * 3 for v in p["xyxy"]]
        c["xyxy"] = [v * 3 for v in c["xyxy"]]
        b = evaluate_pair(p, c, CFG)
        self.assertEqual(a["rules"], b["rules"])
        self.assertAlmostEqual(a["quality"], b["quality"])

    def test_no_person_car_pair_has_no_positive_match(self):
        result = score_image([box("person", [0, 0, 10, 20])], CFG)
        self.assertIsNone(result["best_pair"])
        self.assertEqual(result["quality"], 0)
        self.assertFalse(result["all_rules_pass"])

    def test_degenerate_box_is_rejected(self):
        with self.assertRaises(ValueError):
            evaluate_pair(box("person", [1, 1, 1, 20]), box("car", [0, 0, 30, 30]), CFG)


if __name__ == "__main__":
    unittest.main()
