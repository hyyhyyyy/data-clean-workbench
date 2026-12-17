import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path

from workbench import clean_ops


def make_fake_dataset(parent: Path, name: str, episodes: int = 2):
    ds = parent / name
    (ds / "meta").mkdir(parents=True)
    (ds / "data").mkdir()
    (ds / "videos").mkdir()
    (ds / "meta" / "info.json").write_text(json.dumps({
        "repo_id": f"local/{name}",
        "codebase_version": "v3.0",
        "total_episodes": episodes,
        "total_frames": episodes * 10,
        "fps": 10,
        "robot_type": "test",
        "features": {"action": {"shape": [2]}},
    }), encoding="utf-8")
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
        ep_dir = ds / "meta" / "episodes" / "chunk-000"
        ep_dir.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.table({"episode_index": list(range(episodes))}),
                       ep_dir / "file-000.parquet")
    except ImportError:
        pass
    return ds


class CleanOpsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.scan_a = self.root / "scan_a"
        self.scan_b = self.root / "scan_b"
        self.out_a = self.root / "out_a"
        self.out_b = self.root / "out_b"
        for d in (self.scan_a, self.scan_b):
            d.mkdir()
        make_fake_dataset(self.scan_a, "alpha")
        make_fake_dataset(self.scan_b, "beta")
        make_fake_dataset(self.scan_b, "alpha")  # duplicate name
        self.cfg_path = self.root / "cfg.json"
        self.cfg_path.write_text(json.dumps({
            "scan_dirs": [str(self.scan_a), str(self.scan_b)],
            "output_dirs": [str(self.out_a), str(self.out_b)],
            "state_root": str(self.root / "state"),
            "python": "/usr/bin/python3",
        }), encoding="utf-8")
        os.environ["CLEAN_WORKBENCH_CONFIG"] = str(self.cfg_path)
        clean_ops.scan_datasets(force=True)

    def tearDown(self):
        os.environ.pop("CLEAN_WORKBENCH_CONFIG", None)
        self.tmp.cleanup()

    def test_scan_multi_roots_and_duplicate_warning(self):
        rows = {d["name"]: d for d in clean_ops.scan_datasets(force=True)}
        self.assertEqual(set(rows), {"alpha", "beta"})
        self.assertEqual(rows["alpha"]["scan_root"], str(self.scan_a))
        self.assertEqual(rows["beta"]["scan_root"], str(self.scan_b))
        self.assertTrue(any("同名数据集" in w for w in rows["alpha"]["warnings"]))

    def test_choose_output_dir(self):
        self.assertEqual(clean_ops.choose_output_dir(None, str(self.out_b)), self.out_b.resolve())
        self.assertEqual(clean_ops.choose_output_dir(None), self.out_a.resolve())
        with self.assertRaises(ValueError):
            clean_ops.choose_output_dir(None, str(self.root / "unconfigured"))

    def test_build_rebuild_uses_selected_output_dir(self):
        params = {"source": "alpha", "output_name": "alpha_clean",
                  "output_dir": str(self.out_b)}
        ok, msg, cmd, log, meta = clean_ops._build_command("rebuild", params, clean_ops.load_config())
        self.assertTrue(ok, msg)
        self.assertIn(str(self.out_b / "alpha_clean"), cmd)
        self.assertEqual(meta["output"], str(self.out_b / "alpha_clean"))
        self.assertEqual(log.parent.name, "clean_jobs")

    def test_build_rebuild_rejects_unconfigured_output_dir(self):
        params = {"source": "alpha", "output_name": "alpha_clean",
                  "output_dir": str(self.root / "other")}
        ok, msg, *_ = clean_ops._build_command("rebuild", params, clean_ops.load_config())
        self.assertFalse(ok)
        self.assertIn("不在已配置列表", msg)

    def test_build_verify_and_pack_locate_selected_output(self):
        ds = self.out_b / "fresh_clean"
        (ds / "meta").mkdir(parents=True)
        (ds / "data").mkdir()
        (ds / "meta" / "info.json").write_text(json.dumps({
            "total_episodes": 2, "total_frames": 20,
        }), encoding="utf-8")
        ok, msg, cmd, _log, _meta = clean_ops._build_command(
            "verify", {"output_name": "fresh_clean", "output_dir": str(self.out_b)},
            clean_ops.load_config())
        self.assertTrue(ok, msg)
        self.assertIn(str(ds), cmd)
        ok, msg, cmd, _log, _meta = clean_ops._build_command(
            "pack", {"output_name": "fresh_clean", "output_dir": str(self.out_b)},
            clean_ops.load_config())
        self.assertTrue(ok, msg)
        self.assertIn("bash", cmd[0])
        self.assertIn(str((self.root / "state" / "archives").resolve()), cmd[-1])

    def test_audit_command_uses_config_dirs(self):
        cfg = clean_ops.load_config()
        ok, msg, cmd, _log, meta = clean_ops._build_command("audit", {"source": "beta"}, cfg)
        self.assertTrue(ok, msg)
        self.assertIn(str(self.root / "state" / "reports" / "raw_audit_beta.json"), cmd)

    @unittest.skipUnless(importlib.util.find_spec("pyarrow"), "pyarrow required for provenance")
    def test_qc_command_uses_config_dirs(self):
        cfg = clean_ops.load_config()
        ok, msg, cmd, _log, meta = clean_ops._build_command("qc", {"source": "beta"}, cfg)
        self.assertTrue(ok, msg)
        self.assertIn(str(self.root / "state" / "reviews" / "beta"), cmd)


if __name__ == "__main__":
    unittest.main()