import json
import os
import tempfile
import unittest
from pathlib import Path

from workbench import config as wb_config


class ConfigTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.cfg_path = self.root / "cfg.json"
        os.environ["CLEAN_WORKBENCH_CONFIG"] = str(self.cfg_path)

    def tearDown(self):
        os.environ.pop("CLEAN_WORKBENCH_CONFIG", None)
        self.tmp.cleanup()

    def test_defaults_have_no_private_paths(self):
        cfg = wb_config.load_config()
        self.assertEqual(cfg["scan_dirs"], [])
        self.assertEqual(cfg["output_dirs"], [])
        self.assertTrue(cfg["python"])
        self.assertEqual(Path(cfg["state_root"]), wb_config.APP_DIR / "runtime")

    def test_relative_paths_resolved_against_config_dir(self):
        raw = {
            "scan_dirs": ["./data"],
            "output_dirs": ["./clean"],
            "state_root": "./state",
        }
        self.cfg_path.write_text(json.dumps(raw), encoding="utf-8")
        cfg = wb_config.normalize_config(raw, self.cfg_path)
        self.assertEqual(cfg["scan_dirs"], [str((self.root / "data").resolve())])
        self.assertEqual(cfg["output_dirs"], [str((self.root / "clean").resolve())])
        self.assertEqual(cfg["state_root"], str((self.root / "state").resolve()))

    def test_save_paths_creates_output_and_dedupes(self):
        scan = self.root / "scan_a"
        scan.mkdir()
        out = self.root / "out_a"
        ok, msg, cfg = wb_config.save_paths([str(scan), str(scan) + "/"], [str(out), str(out)])
        self.assertTrue(ok, msg)
        self.assertEqual(cfg["scan_dirs"], [str(scan.resolve())])
        self.assertEqual(cfg["output_dirs"], [str(out.resolve())])
        self.assertTrue((self.root / "out_a").is_dir())
        saved = json.loads(self.cfg_path.read_text(encoding="utf-8"))
        self.assertEqual(saved["scan_dirs"], [str(scan.resolve())])

    def test_save_paths_rejects_missing_scan_and_root(self):
        ok, msg, _ = wb_config.save_paths([str(self.root / "missing")], [])
        self.assertFalse(ok)
        self.assertIn("不存在", msg)
        ok, msg, _ = wb_config.save_paths(["/"], [])
        self.assertFalse(ok)
        self.assertIn("根目录", msg)

    def test_save_paths_rejects_file_as_output(self):
        f = self.root / "afile"
        f.write_text("x", encoding="utf-8")
        ok, msg, _ = wb_config.save_paths([], [str(f)])
        self.assertFalse(ok)
        self.assertIn("不是目录", msg)


if __name__ == "__main__":
    unittest.main()