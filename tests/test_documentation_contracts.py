import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SITE_SPECIFIC_SCRIPTS = {"run_orin_conf_grid.sh", "run_orin_forensics.sh"}


class DocumentationContractTests(unittest.TestCase):
    def test_every_public_script_is_described(self):
        scripts_dir = PROJECT_ROOT / "scripts"
        index_text = (scripts_dir / "README.md").read_text(encoding="utf-8")
        public_scripts = sorted(
            path.name
            for path in scripts_dir.iterdir()
            if path.is_file()
            and path.suffix in {".py", ".sh"}
            and path.name not in SITE_SPECIFIC_SCRIPTS
        )

        missing = [name for name in public_scripts if f"`{name}`" not in index_text]
        self.assertEqual(missing, [], f"Scripts missing from scripts/README.md: {missing}")

    def test_root_readme_links_to_code_guide(self):
        root_readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
        guide = PROJECT_ROOT / "docs" / "CODE_GUIDE_CN.md"

        self.assertTrue(guide.is_file())
        self.assertIn("docs/CODE_GUIDE_CN.md", root_readme)

    def test_code_guide_covers_the_main_pipeline(self):
        guide_text = (PROJECT_ROOT / "docs" / "CODE_GUIDE_CN.md").read_text(
            encoding="utf-8"
        )
        required_sections = (
            "数据接入",
            "数据集划分与质量检查",
            "训练",
            "离线评估与实验对比",
            "ROS2 检测节点",
            "导出、Orin 和 rosbag 验收",
        )

        for section in required_sections:
            with self.subTest(section=section):
                self.assertIn(section, guide_text)


if __name__ == "__main__":
    unittest.main()
