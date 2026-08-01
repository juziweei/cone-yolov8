import sys
import tempfile
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from dataset_utils import (  # noqa: E402
    bbox_is_reasonable,
    class_name_to_id,
    detect_dataset_splits,
    label_line_to_bbox,
    sample_group_key,
)
from split_dataset import _balanced_group_assignments  # noqa: E402


class DatasetUtilsTests(unittest.TestCase):
    def test_class_aliases_map_to_canonical_ids(self):
        self.assertEqual(class_name_to_id("blue_cone"), 0)
        self.assertEqual(class_name_to_id("big_red_cone"), 1)
        self.assertEqual(class_name_to_id("orange_big"), 2)
        self.assertEqual(class_name_to_id("orange_small"), 3)
        self.assertIsNone(class_name_to_id("not-a-cone"))

    def test_bbox_must_stay_inside_normalized_image(self):
        self.assertTrue(bbox_is_reasonable(0.5, 0.5, 0.2, 0.2))
        self.assertFalse(bbox_is_reasonable(0.95, 0.5, 0.2, 0.2))
        self.assertFalse(bbox_is_reasonable(0.5, 0.05, 0.2, 0.2))

    def test_polygon_label_is_converted_to_bbox(self):
        bbox = label_line_to_bbox(
            ["0", "0.2", "0.3", "0.6", "0.3", "0.6", "0.7", "0.2", "0.7"]
        )
        self.assertIsNotNone(bbox)
        self.assertAlmostEqual(bbox[0], 0.4)
        self.assertAlmostEqual(bbox[1], 0.5)
        self.assertAlmostEqual(bbox[2], 0.4)
        self.assertAlmostEqual(bbox[3], 0.4)

    def test_standard_dataset_layout_is_detected(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "images" / "train").mkdir(parents=True)
            (root / "labels" / "train").mkdir(parents=True)
            splits = detect_dataset_splits(root)
            self.assertIn("train", splits)

    def test_nearby_frames_share_a_group(self):
        self.assertEqual(sample_group_key("bag_000049", 50), "bag__chunk00000")
        self.assertEqual(sample_group_key("bag_000050", 50), "bag__chunk00001")
        self.assertEqual(
            sample_group_key(
                "001715__rosbag2_2026_01_29-11_11_19_001714_jpg.rf.hash",
                50,
            ),
            "rosbag2_2026_01_29-11_11_19__chunk00034",
        )

    def test_balanced_split_is_deterministic_and_keeps_both_sides(self):
        group_stats = {
            f"group_{idx:02d}": [10, 10 + idx, 30 - idx, 4 + idx % 3, 7 + idx % 2]
            for idx in range(20)
        }
        first = _balanced_group_assignments(group_stats, 0.2, seed=42)
        second = _balanced_group_assignments(group_stats, 0.2, seed=42)

        self.assertEqual(first, second)
        self.assertEqual(set(first), set(group_stats))
        self.assertEqual(set(first.values()), {"train", "val"})

        val_images = sum(
            group_stats[key][0] for key, split in first.items() if split == "val"
        )
        self.assertEqual(val_images, 40)


if __name__ == "__main__":
    unittest.main()
