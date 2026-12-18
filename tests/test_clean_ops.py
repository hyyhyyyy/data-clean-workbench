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
        for d in (self.scan_a, self.scan_b, self.out_a, self.out_b):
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

    def _cfg(self):
        return clean_ops.load_config()

    def _complete_to_keep(self, source="alpha"):
        cfg = self._cfg()
        state = Path(cfg["state_root"])
        report = state / "reports" / f"raw_audit_{source}.json"
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text("{}", encoding="utf-8")
        clean_ops.mark_step_done(source, "audit", {"artifact": str(report)}, cfg)

        qc = state / "reviews" / source / "semantic_qc.csv"
        qc.parent.mkdir(parents=True, exist_ok=True)
        qc.write_text("episode_index\n", encoding="utf-8")
        clean_ops.mark_step_done(source, "qc", {"artifact": str(qc)}, cfg)
        clean_ops.mark_review_done(source, cfg)

        manifests = state / "manifests"
        manuscripts = manifests / f"keep_original_episode_ids_{source}_20260101_000000.txt"
        manuscripts.parent.mkdir(parents=True, exist_ok=True)
        manuscripts.write_text("1\n0\n", encoding="utf-8")
        clean_ops.mark_step_done(source, "keep", {
            "artifact": str(manuscripts), "keep_file": manuscripts.name,
        }, cfg)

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

    def test_gating_requires_previous_step(self):
        cfg = self._cfg()
        ok, msg, *_ = clean_ops._build_command("qc", {"source": "alpha"}, cfg)
        self.assertFalse(ok)
        self.assertIn("前置步骤未完成", msg)
        report = Path(cfg["state_root"]) / "reports" / "raw_audit_alpha.json"
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text("{}", encoding="utf-8")
        clean_ops.mark_step_done("alpha", "audit", {"artifact": str(report)}, cfg)
        ok, msg = clean_ops._require_previous("alpha", "qc", cfg)
        self.assertTrue(ok, msg)

    def test_progress_keeps_non_contiguous_keep_ids(self):
        self._complete_to_keep("alpha")
        progress = clean_ops.get_progress("alpha", self._cfg())
        self.assertEqual(progress["completed"], ["audit", "qc", "review", "keep"])
        keep = Path(progress["steps"]["keep"]["artifact"])
        self.assertEqual(keep.read_text(encoding="utf-8").split(), ["1", "0"])

    def test_mark_earlier_step_clears_downstream(self):
        self._complete_to_keep("alpha")
        cfg = self._cfg()
        report = Path(cfg["state_root"]) / "reports" / "raw_audit_alpha.json"
        clean_ops.mark_step_done("alpha", "audit", {"artifact": str(report)}, cfg)
        progress = clean_ops.get_progress("alpha", cfg)
        self.assertEqual(progress["completed"], ["audit"])

    def test_build_rebuild_uses_selected_output_dir(self):
        self._complete_to_keep("alpha")
        params = {"source": "alpha", "output_name": "alpha_clean",
                  "output_dir": str(self.out_b)}
        ok, msg, cmd, log, meta = clean_ops._build_command("rebuild", params, self._cfg())
        self.assertTrue(ok, msg)
        self.assertIn(str(self.out_b / "alpha_clean"), cmd)
        self.assertEqual(meta["output"], str(self.out_b / "alpha_clean"))
        self.assertEqual(meta["format"], "lerobot_v3")
        self.assertEqual(log.parent.name, "clean_jobs")

    def test_build_rebuild_with_task_and_openpi_format(self):
        self._complete_to_keep("alpha")
        params = {"source": "alpha", "output_name": "alpha_openpi",
                  "output_dir": str(self.out_b),
                  "output_format": "openpi_v21",
                  "task_text": "place the object"}
        ok, msg, cmd, _log, meta = clean_ops._build_command("rebuild", params, self._cfg())
        self.assertTrue(ok, msg)
        self.assertIn("--format", cmd)
        self.assertEqual(cmd[cmd.index("--format") + 1], "openpi_v21")
        self.assertIn("--task-text", cmd)
        self.assertEqual(cmd[cmd.index("--task-text") + 1], "place the object")
        self.assertEqual(meta["task_text"], "place the object")
        self.assertEqual(meta["format"], "openpi_v21")

    def test_build_rebuild_rejects_invalid_task_text(self):
        self._complete_to_keep("alpha")
        params = {"source": "alpha", "output_name": "alpha_clean",
                  "output_dir": str(self.out_b), "task_text": "放置物体"}
        ok, msg, *_ = clean_ops._build_command("rebuild", params, self._cfg())
        self.assertFalse(ok)
        self.assertIn("ASCII", msg)

    def test_build_rebuild_rejects_unconfigured_output_dir(self):
        self._complete_to_keep("alpha")
        params = {"source": "alpha", "output_name": "alpha_clean",
                  "output_dir": str(self.root / "other")}
        ok, msg, *_ = clean_ops._build_command("rebuild", params, self._cfg())
        self.assertFalse(ok)
        self.assertIn("不在已配置列表", msg)

    def test_build_verify_and_pack_locate_selected_output(self):
        self._complete_to_keep("alpha")
        cfg = self._cfg()
        ds = self.out_b / "fresh_clean"
        (ds / "meta").mkdir(parents=True)
        (ds / "data").mkdir()
        (ds / "meta" / "info.json").write_text(json.dumps({
            "total_episodes": 2, "total_frames": 20,
            "features": {"action": {"shape": [2]}, "observation.state": {"shape": [2]}},
        }), encoding="utf-8")
        clean_ops.mark_step_done("alpha", "rebuild", {
            "output": str(ds), "output_name": "fresh_clean",
            "output_dir": str(self.out_b), "format": "lerobot_v3",
        }, cfg)
        ok, msg, cmd, _log, meta = clean_ops._build_command(
            "verify", {"source": "alpha"}, cfg)
        self.assertTrue(ok, msg)
        self.assertIn(str(ds), cmd)
        self.assertEqual(meta["format"], "lerobot_v3")
        report = Path(meta["report"])
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text("{}", encoding="utf-8")
        clean_ops.mark_step_done("alpha", "verify", {
            "target": str(ds), "report": str(report), "format": "lerobot_v3",
        }, cfg)
        ok, msg, cmd, _log, meta = clean_ops._build_command(
            "pack", {"source": "alpha"}, cfg)
        self.assertTrue(ok, msg)
        self.assertIn("bash", cmd[0])
        self.assertIn(str((Path(cfg["state_root"]) / "archives").resolve()), cmd[-1])

    def test_verify_uses_openpi_verifier_for_openpi_format(self):
        self._complete_to_keep("alpha")
        cfg = self._cfg()
        ds = self.out_b / "alpha_openpi"
        (ds / "meta").mkdir(parents=True)
        (ds / "meta" / "info.json").write_text(json.dumps({
            "codebase_version": "v2.0",
            "total_episodes": 2, "total_frames": 20,
            "features": {},
        }), encoding="utf-8")
        clean_ops.mark_step_done("alpha", "rebuild", {
            "output": str(ds), "output_name": "alpha_openpi",
            "output_dir": str(self.out_b), "format": "openpi_v21",
        }, cfg)
        ok, msg, cmd, _log, meta = clean_ops._build_command(
            "verify", {"source": "alpha"}, cfg)
        self.assertTrue(ok, msg)
        self.assertIn("verify_openpi_compat.py", cmd[1])
        self.assertEqual(meta["format"], "openpi_v21")

    def test_audit_command_uses_config_dirs(self):
        cfg = self._cfg()
        ok, msg, cmd, _log, meta = clean_ops._build_command("audit", {"source": "beta"}, cfg)
        self.assertTrue(ok, msg)
        self.assertIn(str(self.root / "state" / "reports" / "raw_audit_beta.json"), cmd)

    def test_wait_persists_progress_before_publishing_finish(self):
        class FakeProc:
            def wait(self):
                return 0

        class FakeFh:
            def close(self):
                return None

        job = clean_ops.CleanJob()
        job.info = {"step": "audit", "params": {"source": "alpha"}, "log_path": "x.log"}
        seen = []
        original = clean_ops._record_job_success

        def fake_record(info):
            seen.append(job.info.get("returncode"))

        clean_ops._record_job_success = fake_record
        try:
            job._wait(FakeProc(), FakeFh(), job.info)
        finally:
            clean_ops._record_job_success = original
        self.assertEqual(seen, [None], "progress must be written before returncode=0 is visible")
        self.assertEqual(job.info["returncode"], 0)

    @unittest.skipUnless(__import__("importlib").util.find_spec("pyarrow"), "pyarrow required for provenance")
    def test_qc_command_uses_config_dirs(self):
        cfg = self._cfg()
        report = Path(cfg["state_root"]) / "reports" / "raw_audit_beta.json"
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text("{}", encoding="utf-8")
        clean_ops.mark_step_done("beta", "audit", {"artifact": str(report)}, cfg)
        ok, msg, cmd, _log, meta = clean_ops._build_command("qc", {"source": "beta"}, cfg)
        self.assertTrue(ok, msg)
        self.assertIn(str(self.root / "state" / "reviews" / "beta"), cmd)


if __name__ == "__main__":
    unittest.main()