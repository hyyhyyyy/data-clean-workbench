#!/usr/bin/env python3
"""Per-dataset binding for the semantic-review server.

Each dataset gets its own review dir, provenance file and decisions file:

    <reviews_dir>/<name>/                    contact sheets + clips + baked page
    <manifests_dir>/split_provenance_<name>.json
    <manifests_dir>/review_decisions_<name>.json

If a dataset has no provenance yet, an identity mapping is synthesised from
meta/episodes so keep export / rebuild still work.  Contact sheets and the
interactive page are generated on demand in a background job.

Nothing here writes into a dataset directory.
"""
from __future__ import annotations

import json
import os
import subprocess
import threading
import time
from pathlib import Path

try:  # package import (normal) with direct-script fallback
    from . import clean_ops  # noqa: F401
except ImportError:  # pragma: no cover
    import clean_ops  # noqa: F401

JOB_LOCK = threading.Lock()
JOB: dict = {"running": False, "dataset": None, "step": None, "returncode": None,
             "started_at": None, "finished_at": None, "log_path": None,
             "message": ""}


def _cfg(cfg: dict | None = None) -> dict:
    return cfg or clean_ops.load_config()


def _scripts_dir(cfg: dict) -> Path:
    return Path(cfg["scripts_dir"])


def _manifests_dir(cfg: dict) -> Path:
    return Path(cfg["manifests_dir"])


def _reviews_dir(cfg: dict) -> Path:
    return Path(cfg.get("reviews_dir") or (Path(cfg["state_root"]) / "reviews"))


def _logs_dir(cfg: dict) -> Path:
    return Path(cfg.get("logs_dir") or (Path(cfg["state_root"]) / "logs")) / "review_build"


def review_dir(name: str, cfg: dict | None = None) -> Path:
    cfg = _cfg(cfg)
    legacy = (cfg.get("legacy_review_dirs") or {}).get(name)
    if legacy:
        cand = Path(legacy)
        if not cand.is_absolute():
            cand = Path(cfg["state_root"]) / legacy
        return cand
    return _reviews_dir(cfg) / name


def prov_path(name: str, cfg: dict | None = None) -> Path:
    cfg = _cfg(cfg)
    md = _manifests_dir(cfg)
    p = md / f"split_provenance_{name}.json"
    if p.exists():
        return p
    legacy = (cfg.get("legacy_prov") or {}).get(name)
    if legacy:
        cand = Path(legacy)
        if not cand.is_absolute():
            cand = md / legacy
        if cand.exists():
            return cand
    return p


def decisions_path(name: str, cfg: dict | None = None) -> Path:
    cfg = _cfg(cfg)
    legacy = (cfg.get("legacy_decisions") or {}).get(name)
    if legacy:
        cand = Path(legacy)
        if not cand.is_absolute():
            cand = _manifests_dir(cfg) / legacy
        return cand
    return _manifests_dir(cfg) / f"review_decisions_{name}.json"


def ensure_prov(name: str, dataset_path: str, cfg: dict | None = None) -> Path:
    """Return an existing provenance file, else synthesise an identity mapping."""
    cfg = _cfg(cfg)
    p = prov_path(name, cfg)
    if p.exists():
        return p
    episodes = []
    ep_dir = Path(dataset_path) / "meta" / "episodes"
    try:
        import pyarrow.parquet as pq
        for f in sorted(ep_dir.rglob("*.parquet")):
            t = pq.read_table(f, columns=["episode_index"])
            episodes.extend(int(x) for x in t.column("episode_index").to_pylist())
    except Exception:
        episodes = []
    if not episodes:
        raise RuntimeError(f"{name}: 无法从 meta/episodes 读出 episode 列表")
    episodes = sorted(set(episodes))
    mapping = [{"old_episode_index": e, "new_episode_index": i,
                "split": "train", "frames": None, "task": None}
               for i, e in enumerate(episodes)]
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({
        "source": dataset_path, "output": dataset_path,
        "repo_id": f"local/{name}", "seed": 1000, "eval_fraction": 0.0,
        "train_count": len(mapping), "eval_count": 0, "mapping": mapping,
        "note": "identity mapping synthesised by review_ops (no rebuild provenance)",
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    return p


def dataset_rows(cfg: dict | None = None) -> list[dict]:
    """Scannable datasets + whether review assets exist."""
    cfg = _cfg(cfg)
    out = []
    for d in clean_ops.scan_datasets(cfg):
        rd = review_dir(d["name"], cfg)
        sheets = 0
        ep_dir = rd / "episodes"
        if ep_dir.is_dir():
            sheets = len(list(ep_dir.glob("*.png")))
        n_ep = d.get("actual_episodes") or d.get("episodes") or 0
        out.append({
            "name": d["name"],
            "path": d["path"],
            "scan_root": d.get("scan_root"),
            "episodes": n_ep,
            "frames": d.get("actual_frames") or d.get("frames"),
            "fps": d.get("fps"),
            "broken": d.get("broken", False),
            "review_dir": str(rd),
            "sheets": sheets,
            "has_page": (rd / "index.html").exists(),
            "assets_ready": sheets >= max(1, n_ep) and (rd / "index.html").exists(),
            "decisions": str(decisions_path(d["name"], cfg)),
            "prov": str(prov_path(d["name"], cfg)),
        })
    return out


def resolve(name: str, cfg: dict | None = None) -> dict:
    """Everything the server needs to bind to `name`."""
    cfg = _cfg(cfg)
    ds = clean_ops.find_dataset(name, cfg)
    if ds is None:
        try:
            p = clean_ops.locate_dataset(name, cfg)
        except ValueError:
            p = None
        if p and (p / "meta" / "info.json").exists():
            ds = {"name": name, "path": str(p), "episodes": None}
    if ds is None:
        raise KeyError(f"数据集 {name!r} 不在扫描清单中")
    rd = review_dir(name, cfg)
    rd.mkdir(parents=True, exist_ok=True)
    (rd / "clips").mkdir(exist_ok=True)
    prov = ensure_prov(name, ds["path"], cfg)
    dec = decisions_path(name, cfg)
    dec.parent.mkdir(parents=True, exist_ok=True)
    if not dec.exists():
        dec.write_text("{}", encoding="utf-8")
    return {"name": name, "data_root": Path(ds["path"]), "review": rd,
            "clips": rd / "clips", "prov": prov, "decisions": dec,
            "episodes": ds.get("actual_episodes") or ds.get("episodes") or 0}


def build_assets(name: str, cfg: dict | None = None) -> tuple[bool, str]:
    """Generate contact sheets (semantic_review) + interactive page (build_review_ui)."""
    cfg = _cfg(cfg)
    with JOB_LOCK:
        if JOB["running"]:
            return False, f"已有生成任务在跑：{JOB.get('dataset')}"
        JOB.update(running=True, dataset=name, step="queued", returncode=None,
                   started_at=time.time(), finished_at=None, message="已排队")

    def run():
        try:
            r = resolve(name, cfg)
        except Exception as exc:
            with JOB_LOCK:
                JOB.update(running=False, message=str(exc), returncode=1,
                           finished_at=time.time())
            return
        logs = _logs_dir(cfg)
        logs.mkdir(parents=True, exist_ok=True)
        log = logs / f"build_{name}_{time.strftime('%Y%m%d_%H%M%S')}.log"
        py = clean_ops._py(cfg)
        scripts = _scripts_dir(cfg)
        env = os.environ.copy()
        env["HF_HUB_OFFLINE"] = "1"
        env["PYTHONUNBUFFERED"] = "1"
        for k in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY",
                  "ALL_PROXY", "all_proxy"):
            env.pop(k, None)
        cmds = [
            ("qc + contact sheets + review page",
             [py, str(Path(cfg.get("generic_scripts_dir") or (scripts / "generic_clean"))
                      / "generic_qc_assets.py"),
              "--root", str(r["data_root"]),
              "--review", str(r["review"]),
              "--manifest", str(r["prov"]),
              "--build-ui", str(scripts / "build_review_ui.py")]),
        ]
        try:
            with log.open("wb") as fh:
                for step, cmd in cmds:
                    with JOB_LOCK:
                        JOB.update(step=step, log_path=str(log))
                    fh.write(("\n=== " + step + " ===\n").encode())
                    fh.flush()
                    rc = subprocess.call(cmd, stdout=fh, stderr=subprocess.STDOUT,
                                         cwd=str(cfg["work_root"]), env=env)
                    if rc != 0:
                        with JOB_LOCK:
                            JOB.update(running=False, returncode=rc,
                                       finished_at=time.time(),
                                       message=f"{step} 失败（退出码 {rc}）")
                        return
        except OSError as exc:
            with JOB_LOCK:
                JOB.update(running=False, returncode=1, finished_at=time.time(),
                           message=f"启动失败：{exc}")
            return
        with JOB_LOCK:
            JOB.update(running=False, returncode=0, finished_at=time.time(),
                       step="done", message="素材生成完成")

    threading.Thread(target=run, daemon=True).start()
    return True, f"已开始生成复核素材：{name}"


def job_status() -> dict:
    with JOB_LOCK:
        j = dict(JOB)
    if j["running"] and j.get("started_at"):
        j["elapsed_s"] = round(time.time() - j["started_at"], 1)
    elif j.get("started_at") and j.get("finished_at"):
        j["elapsed_s"] = round(j["finished_at"] - j["started_at"], 1)
    j["log_tail"] = []
    if j.get("log_path") and Path(j["log_path"]).exists():
        try:
            data = Path(j["log_path"]).read_text(errors="replace").splitlines()
            j["log_tail"] = [l for l in data if l.strip()][-15:]
        except OSError:
            pass
    return j