import unittest
from pathlib import Path

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class ConfigContractTests(unittest.TestCase):
    def test_primary_runtime_profile_is_the_validated_candidate(self):
        path = PROJECT_ROOT / "configs" / "yolo_detector.yaml"
        cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
        params = cfg["yolo_cone_detector"]["ros__parameters"]

        self.assertEqual(params["model_path"], "models/best.pt")
        self.assertEqual(params["inference_imgsz"], 640)
        self.assertEqual(params["conf_threshold"], 0.25)
        self.assertEqual(params["low_conf_candidate_min_conf"], 0.15)
        self.assertEqual(params["low_conf_rescue_class_names"], ["BLUE", "RED"])
        self.assertTrue(params["roi_crop_enabled"])
        self.assertEqual(params["roi_y_min_ratio"], 0.30)
        self.assertFalse(params["enable_hsv_check"])
        self.assertFalse(params["publish_debug_image"])

    def test_current_dataset_yaml_is_relative_and_canonical(self):
        path = PROJECT_ROOT / "configs" / "cone.yaml"
        cfg = yaml.safe_load(path.read_text(encoding="utf-8"))

        self.assertNotIn("path", cfg)
        self.assertEqual(
            cfg["train"], "../data/cone_detection_last_v4_balanced/images/train"
        )
        self.assertEqual(
            cfg["val"], "../data/cone_detection_last_v4_balanced/images/val"
        )
        self.assertEqual(
            cfg["names"],
            {0: "BLUE", 1: "RED", 2: "YELLOW_BIG", 3: "YELLOW_SMALL"},
        )

    def test_primary_python_workflows_do_not_require_absolute_workspace_paths(self):
        for name in ("bag_to_yolo.py", "split_dataset.py", "train_yolov8n.py"):
            text = (PROJECT_ROOT / "scripts" / name).read_text(encoding="utf-8")
            self.assertNotRegex(text, r"""Path\(\s*["']/""")


if __name__ == "__main__":
    unittest.main()
