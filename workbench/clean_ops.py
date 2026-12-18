#!/usr/bin/env python3
"""Interactive data-cleaning operations wrapper.

Pipeline steps:

    audit    audit_dataset.py          只读审计 -> reports/raw_audit_<name>.json
    qc       generic_qc_assets.py      客观 QC 信号 + 接触表 -> <review>/semantic_qc.csv
    keep     export_keep.py            决策 JSON -> manifests/keep_original_episode_ids_<name>_<YYYYMMDD_HHMMSS>.txt
    rebuild  rebuild_clean_dataset.py  重建 -> <output_dir>/<name>
    verify   verify_clean_dataset.py   9 项硬校验 -> reports/clean_verify_<name>.json
    pack     tar --zstd + 相对路径 sha256

Design rules
------------
* stdlib only (no new dependencies in the dashboard env).
* Source datasets are opened read-only; writes go to new output dirs / runtime files.
* One job at a time (a cleaning run is heavy and must not be interleaved).
* Every parameter is validated here as well as in the scripts: source must come
  from the scanned list, the output name must match [A-Za-z0-9._-], and an
  existing output path is always refused.
* Environment problems (e.g. torch missing) are reported up front instead of
  letting the job fail halfway.
"""
from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import subprocess
import threading
import time
from pathlib import Path

try:  # package import (normal) with direct-script fallback
    from . import config as wb_config
except ImportError:  # pragma: no cover
    import config as wb_config

HERE = Path(__file__).resolve().parent
LOG_DIR = wb_config.APP_DIR / "runtime" / "logs"  # legacy alias; use _log_dir(cfg)

NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")

STEP_ORDER = ["audit", "qc", "review", "keep", "rebuild", "verify", "pack"]
STEP_LABELS = {
    "audit": "只读审计",
    "qc": "QC 信号 + 复核素材",
    "review": "人工复核",
    "keep": "导出 keep 清单",
    "rebuild": "重建（可改 task / 转格式）",
    "verify": "技术硬校验",
    "pack": "打包 tar.zst + sha256",
}
STEPS = {
    "audit": ("audit_dataset.py", STEP_LABELS["audit"]),
    "qc": (None, STEP_LABELS["qc"]),
    "keep": (None, STEP_LABELS["keep"]),
    "rebuild": ("rebuild_clean_dataset.py", STEP_LABELS["rebuild"]),
    "verify": ("verify_clean_dataset.py", STEP_LABELS["verify"]),
    "pack": (None, STEP_LABELS["pack"]),
}
FORMATS = {
    "lerobot_v3": "保持 LeRobot v3",
    "openpi_v21": "OpenPI 兼容（LeRobot v2.0 目录布局）",
}


# --------------------------------------------------------------------------
# config
# --------------------------------------------------------------------------
def load_config() -> dict:
    return wb_config.load_config()


def _py(cfg: dict) -> str:
    return cfg.get("python") or wb_config.normalize_config({})["python"]


def _scripts(cfg: dict) -> Path:
    return Path(cfg["scripts_dir"])


def _generic_scripts(cfg: dict) -> Path:
    return Path(cfg.get("generic_scripts_dir") or (Path(cfg["scripts_dir"]) / "generic_clean"))


def _review_ops():
    """review_ops owns per-dataset review dirs / decisions / provenance.

    Imported lazily: review_ops itself imports clean_ops, so a module-level
    import would be circular.
    """
    try:
        from . import review_ops as _ro  # noqa: PLC0415
        return _ro
    except Exception:
        try:
            import review_ops as _ro  # noqa: PLC0415
            return _ro
        except Exception:
            return None


def _manifest_dir(cfg: dict) -> Path:
    return Path(cfg["manifests_dir"])


def _reports_dir(cfg: dict) -> Path:
    return Path(cfg["reports_dir"])


def _archive_dir(cfg: dict) -> Path:
    return Path(cfg["archive_dir"])


def _reviews_dir(cfg: dict) -> Path:
    return Path(cfg.get("reviews_dir") or (Path(cfg["state_root"]) / "reviews"))


def _log_dir(cfg: dict | None = None) -> Path:
    cfg = cfg or load_config()
    d = Path(cfg.get("logs_dir") or (Path(cfg["state_root"]) / "logs")) / "clean_jobs"
    d.mkdir(parents=True, exist_ok=True)
    return d


# --------------------------------------------------------------------------
# environment check
# --------------------------------------------------------------------------
ENV_PROBE = r"""
import json, sys
out = {"python": sys.version.split()[0], "exe": sys.executable}
def mod(name):
    try:
        m = __import__(name)
        return getattr(m, "__version__", "present")
    except Exception as exc:
        return None
for n in ("torch", "torchvision", "numpy", "pyarrow", "lerobot"):
    out[n] = mod(n)
try:
    import torch
    out["cuda"] = bool(torch.cuda.is_available())
    out["torch_cuda"] = getattr(torch.version, "cuda", None)
except Exception:
    out["cuda"] = None
print(json.dumps(out))
"""


def env_check(cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    py = _py(cfg)
    res = {"python_path": py, "python_exists": Path(py).exists(), "ok": False,
           "missing": [], "detail": {}}
    if not res["python_exists"]:
        res["missing"].append("python 解释器不存在")
        return res
    try:
        proc = subprocess.run([py, "-c", ENV_PROBE], capture_output=True,
                              text=True, timeout=60)
        info = json.loads(proc.stdout.strip().splitlines()[-1]) if proc.stdout.strip() else {}
    except (subprocess.TimeoutExpired, json.JSONDecodeError, OSError) as exc:
        res["missing"].append(f"环境探测失败：{exc}")
        return res
    res["detail"] = info
    for key, label in (("torch", "torch"), ("pyarrow", "pyarrow"), ("lerobot", "lerobot")):
        if not info.get(key):
            res["missing"].append(label)
    sc = _scripts(cfg)
    for s in ("audit_dataset.py", "rebuild_clean_dataset.py", "verify_clean_dataset.py",
              "convert_lerobot_v3_to_openpi_v21.py", "verify_openpi_compat.py"):
        if not (sc / s).exists():
            res["missing"].append(f"脚本缺失 {s}")
    gen = _generic_scripts(cfg)
    for s in ("generic_qc_assets.py", "export_keep.py"):
        if not (gen / s).exists():
            res["missing"].append(f"脚本缺失 {s}")
    info["ffmpeg"] = shutil.which("ffmpeg")
    res["detail"] = info
    if not info["ffmpeg"]:
        res["missing"].append("ffmpeg（重建 / 格式转换需要）")
    res["ok"] = not res["missing"]
    return res


# --------------------------------------------------------------------------
# dataset discovery
# --------------------------------------------------------------------------
_SCAN_CACHE: dict = {"at": 0.0, "data": None}
_SCAN_LOCK = threading.Lock()


def _dir_size(path: Path, cap_bytes: int = 200 * 1024 ** 3) -> int:
    total = 0
    for root, _dirs, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                continue
            if total > cap_bytes:
                return total
    return total


def _summarise(path: Path, root: Path) -> dict | None:
    info_path = path / "meta" / "info.json"
    if not info_path.exists():
        return None
    entry = {
        "name": path.name,
        "path": str(path),
        "scan_root": str(root),
        "repo_id": None,
        "version": None,
        "episodes": None,
        "frames": None,
        "fps": None,
        "robot_type": None,
        "state_dim": None,
        "action_dim": None,
        "cameras": [],
        "tasks": [],
        "task": None,
        "size_gb": None,
        "mtime": None,
        "warnings": [],
        "broken": False,
    }
    try:
        info = json.loads(info_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        entry["broken"] = True
        entry["warnings"].append(f"info.json 不可读：{exc}")
        return entry

    entry["repo_id"] = info.get("repo_id")
    entry["version"] = info.get("codebase_version")
    entry["episodes"] = info.get("total_episodes")
    entry["frames"] = info.get("total_frames")
    entry["fps"] = info.get("fps")
    entry["robot_type"] = info.get("robot_type")

    feats = info.get("features") or {}
    st = feats.get("observation.state") or {}
    ac = feats.get("action") or {}
    if isinstance(st.get("shape"), list) and st["shape"]:
        entry["state_dim"] = st["shape"][0]
    if isinstance(ac.get("shape"), list) and ac["shape"]:
        entry["action_dim"] = ac["shape"][0]
    entry["cameras"] = sorted(k.replace("observation.images.", "")
                              for k in feats if k.startswith("observation.images."))

    # task strings
    tp = path / "meta" / "tasks.parquet"
    if tp.exists():
        try:
            import pyarrow.parquet as pq  # dashboard env has pyarrow via lerobot
            t = pq.read_table(tp)
            col = "task" if "task" in t.column_names else t.column_names[0]
            entry["tasks"] = [str(x) for x in t.column(col).to_pylist()][:5]
            entry["task"] = entry["tasks"][0] if entry["tasks"] else None
        except Exception:
            pass

    # ---- real counts vs the info.json claim (the whole point of the audit) ----
    try:
        import pyarrow.parquet as pq
        actual_frames = 0
        for f in sorted((path / "data").rglob("*.parquet")):
            actual_frames += pq.ParquetFile(f).metadata.num_rows
        entry["actual_frames"] = actual_frames
        ep_dir = path / "meta" / "episodes"
        if ep_dir.is_dir():
            rows = 0
            max_id = -1
            for f in sorted(ep_dir.rglob("*.parquet")):
                pf = pq.ParquetFile(f)
                rows += pf.metadata.num_rows
                if "episode_index" in (pf.schema_arrow.names if pf.schema_arrow else []):
                    t = pq.read_table(f, columns=["episode_index"])
                    vals = t.column("episode_index").to_pylist()
                    if vals:
                        max_id = max(max_id, int(max(vals)))
            entry["actual_episodes"] = rows
            entry["max_episode_index"] = max_id if max_id >= 0 else None
    except Exception as exc:  # pyarrow missing / corrupt file
        entry["actual_frames"] = None
        entry["actual_episodes"] = None
        entry["warnings"].append(f"无法读取 parquet 行数：{type(exc).__name__}")

    af, ae = entry.get("actual_frames"), entry.get("actual_episodes")
    if af is not None and entry["frames"] is not None and af != entry["frames"]:
        entry["broken"] = True
        entry["warnings"].append(
            f"info 声称 {entry['frames']} 帧，实际 parquet {af} 帧"
            f"（差 {entry['frames'] - af}）")
    if ae is not None and entry["episodes"] is not None and ae != entry["episodes"]:
        entry["broken"] = True
        entry["warnings"].append(
            f"info 声称 {entry['episodes']} 集，实际 meta/episodes {ae} 集")
    if af is not None and entry["frames"] is None:
        entry["warnings"].append("info.json 未声明 total_frames")

    if not (path / "data").exists():
        entry["broken"] = True
        entry["warnings"].append("缺少 data/ 目录")
    if not (path / "videos").exists() and not (path / "images").exists():
        entry["warnings"].append("既无 videos/ 也无 images/")

    try:
        entry["mtime"] = int((path / "meta" / "info.json").stat().st_mtime)
        entry["size_gb"] = round(_dir_size(path) / 1024 ** 3, 2)
    except OSError:
        pass
    return entry


def scan_datasets(cfg: dict | None = None, force: bool = False) -> list[dict]:
    cfg = cfg or load_config()
    ttl = float(cfg.get("scan_ttl_s", 30))
    with _SCAN_LOCK:
        if (not force and _SCAN_CACHE["data"] is not None
                and time.time() - _SCAN_CACHE["at"] < ttl):
            return _SCAN_CACHE["data"]
        found: list[dict] = []
        by_name: dict[str, dict] = {}
        for raw in cfg.get("scan_dirs", []):
            root = Path(raw)
            if not root.is_dir():
                continue
            for child in sorted(root.iterdir()):
                if not child.is_dir():
                    continue
                # 半成品目录（正在写 / 正在克隆）一律不当作数据集，
                # 否则扫描会读到写了一半的 parquet（ArrowInvalid）或过期的 info.json
                if child.name.startswith(".") or child.name.endswith(".partial"):
                    continue
                entry = _summarise(child, root)
                if entry:
                    if child.name in by_name:
                        by_name[child.name]["warnings"].append(
                            f"同名数据集另见于：{root}")
                        continue
                    by_name[child.name] = entry
                    found.append(entry)
        _SCAN_CACHE.update(at=time.time(), data=found)
        return found


def find_dataset(name: str, cfg: dict | None = None) -> dict | None:
    for d in scan_datasets(cfg):
        if d["name"] == name:
            return d
    return None


KEEP_PREFIX = "keep_original_episode_ids"
# 带时间戳的命名：<prefix>_<dataset>_<YYYYMMDD_HHMMSS>.txt
# dataset 里允许出现下划线和数字，所以时间戳用「末尾锚定」解析（dataset 取贪婪前缀）。
_KEEP_STAMP_RE = re.compile(r"^(?P<dataset>.+)_(?P<date>\d{8})_(?P<clock>\d{6})$")


def keep_file_name(dataset: str, when: float | None = None) -> str:
    """keep 清单文件名：数据集名 + 导出时刻，避免不同批次互相覆盖。"""
    t = time.localtime(time.time() if when is None else when)
    return f"{KEEP_PREFIX}_{dataset}_{time.strftime('%Y%m%d_%H%M%S', t)}.txt"


def keep_output_path(dataset: str, cfg: dict | None = None) -> Path:
    """挑一个还没被占用的导出路径（同一秒内连续导出时顺延）。"""
    md = _manifest_dir(cfg or load_config())
    md.mkdir(parents=True, exist_ok=True)
    stamp = time.time()
    for _ in range(120):
        p = md / keep_file_name(dataset, stamp)
        if not p.exists():
            return p
        stamp += 1
    raise RuntimeError("同一分钟内导出次数过多，请稍后重试")


def parse_keep_name(name: str) -> dict:
    """解析 keep 清单文件名。

    返回 dataset / created / stamped / legacy：
    * legacy   —— 历史通用名 keep_original_episode_ids.txt
    * stamped  —— 新命名，created 来自文件名
    * 其余     —— 旧命名（只有数据集名），created 由调用方按 mtime 兜底
    """
    out = {"dataset": None, "created": None, "stamped": False, "legacy": False}
    if name == f"{KEEP_PREFIX}.txt":
        out["legacy"] = True
        return out
    if not (name.startswith(f"{KEEP_PREFIX}_") and name.endswith(".txt")):
        return out
    mid = name[len(KEEP_PREFIX) + 1:-4]
    m = _KEEP_STAMP_RE.match(mid)
    if m:
        try:
            out["created"] = time.strftime(
                "%Y-%m-%d %H:%M",
                time.strptime(m["date"] + m["clock"], "%Y%m%d%H%M%S"),
            )
        except ValueError:
            out["created"] = None
        out["dataset"] = m["dataset"] or None
        out["stamped"] = True
        return out
    out["dataset"] = mid or None
    return out


def list_keep_files(cfg: dict | None = None) -> list[str]:
    cfg = cfg or load_config()
    md = _manifest_dir(cfg)
    if not md.is_dir():
        return []
    return sorted(p.name for p in md.glob(f"{KEEP_PREFIX}*.txt"))


def keep_file_meta(cfg: dict | None = None) -> list[dict]:
    """每个 keep 清单的归属数据集、导出时间、集数与 ID 区间。"""
    cfg = cfg or load_config()
    md = _manifest_dir(cfg)
    out: list[dict] = []
    for name in list_keep_files(cfg):
        try:
            ids = [int(l.strip()) for l in (md / name).read_text(encoding="utf-8").splitlines()
                   if l.strip().isdigit()]
        except OSError:
            ids = []
        info = parse_keep_name(name)
        if info["created"] is None and not info["legacy"]:
            # 旧命名没有时间戳，用文件 mtime 兜底，并标记出来
            try:
                info["created"] = time.strftime(
                    "%Y-%m-%d %H:%M", time.localtime((md / name).stat().st_mtime))
                info["created_from_mtime"] = True
            except OSError:
                pass
        out.append({"name": name, "count": len(ids),
                    "min": min(ids) if ids else None,
                    "max": max(ids) if ids else None, **info})
    # 同一数据集内新的排前面；通用历史名（keep_original_episode_ids.txt）压到最后。
    out.sort(key=lambda m: m["created"] or "", reverse=True)
    out.sort(key=lambda m: (m["legacy"], m["dataset"] or "~"))
    return out


# --------------------------------------------------------------------------
# pipeline progress（按数据集持久化 7 步状态，并作为前后端门禁依据）
# --------------------------------------------------------------------------
_PROGRESS_LOCK = threading.Lock()


def _now_text() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _progress_path(dataset: str, cfg: dict) -> Path:
    return _manifest_dir(cfg) / f"pipeline_progress_{dataset}.json"


def _load_progress_raw(dataset: str, cfg: dict) -> dict:
    path = _progress_path(dataset, cfg)
    data: dict = {}
    if path.exists():
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                data = raw
        except (OSError, json.JSONDecodeError):
            data = {}
    if not isinstance(data.get("steps"), dict):
        data["steps"] = {}
    data["dataset"] = dataset
    return data


def _save_progress_raw(dataset: str, cfg: dict, data: dict) -> None:
    path = _progress_path(dataset, cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    data["dataset"] = dataset
    data["updated_at"] = _now_text()
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _progress_artifact_ok(step: str, rec: dict | None, cfg: dict) -> bool:
    if not isinstance(rec, dict) or not rec.get("done", True):
        return False
    if step == "review":
        return True
    if step == "audit":
        p = rec.get("artifact")
        return bool(p and Path(str(p)).exists())
    if step == "qc":
        p = rec.get("artifact")
        if p and Path(str(p)).exists():
            return True
        ro = _review_ops()
        if ro is not None:
            try:
                rd = ro.review_dir(str(rec.get("dataset") or ""), cfg)
            except Exception:
                return False
            return (rd / "semantic_qc.csv").exists()
        return False
    if step == "keep":
        p = rec.get("artifact")
        if p and Path(str(p)).exists():
            return True
        kf = rec.get("keep_file")
        return bool(kf and (_manifest_dir(cfg) / str(kf)).exists())
    if step == "rebuild":
        out = rec.get("output")
        return bool(out and (Path(str(out)) / "meta" / "info.json").exists())
    if step == "verify":
        report = rec.get("report") or rec.get("artifact")
        return bool(report and Path(str(report)).exists())
    if step == "pack":
        archive = rec.get("archive") or rec.get("artifact")
        return bool(archive and Path(str(archive)).exists())
    return False


def get_progress(dataset: str, cfg: dict | None = None,
                 keep_meta: list[dict] | None = None) -> dict:
    """Return the merged persisted + legacy-detected progress for one dataset."""
    cfg = cfg or load_config()
    raw_exists = _progress_path(dataset, cfg).exists()
    raw = _load_progress_raw(dataset, cfg)
    steps: dict = {k: dict(v) for k, v in (raw.get("steps") or {}).items()
                   if isinstance(v, dict)}
    for rec in steps.values():
        rec.setdefault("dataset", dataset)

    # Backward-compatible detection for artifacts created before progress
    # tracking.  Only do this when no progress file exists yet; once a state
    # file is written, re-running an earlier step must not resurrect cleared
    # downstream artifacts.
    if not raw_exists and "audit" not in steps:
        report = _reports_dir(cfg) / f"raw_audit_{dataset}.json"
        if report.exists():
            steps["audit"] = {
                "done": True, "dataset": dataset, "artifact": str(report),
                "completed_at": time.strftime("%Y-%m-%d %H:%M:%S",
                                              time.localtime(report.stat().st_mtime)),
                "source": "detected",
            }
    if not raw_exists and "qc" not in steps:
        ro = _review_ops()
        if ro is not None:
            try:
                qc_path = ro.review_dir(dataset, cfg) / "semantic_qc.csv"
            except Exception:
                qc_path = None
            if qc_path and qc_path.exists():
                steps["qc"] = {
                    "done": True, "dataset": dataset, "artifact": str(qc_path),
                    "review_dir": str(qc_path.parent),
                    "completed_at": time.strftime("%Y-%m-%d %H:%M:%S",
                                                  time.localtime(qc_path.stat().st_mtime)),
                    "source": "detected",
                }
    if not raw_exists and "keep" not in steps:
        metas = keep_meta if keep_meta is not None else keep_file_meta(cfg)
        for m in metas:
            if m.get("dataset") == dataset and not m.get("legacy"):
                kp = _manifest_dir(cfg) / m["name"]
                if kp.exists():
                    steps["keep"] = {
                        "done": True, "dataset": dataset, "artifact": str(kp),
                        "keep_file": m["name"], "count": m.get("count"),
                        "completed_at": m.get("created") or _now_text(),
                        "source": "detected",
                    }
                    if "review" not in steps:
                        steps["review"] = {
                            "done": True, "dataset": dataset,
                            "completed_at": m.get("created") or _now_text(),
                            "source": "inferred_from_keep",
                        }
                    break

    # Keep only a valid contiguous prefix: later steps stay locked if an earlier
    # artifact is missing or was invalidated.
    cleaned: dict = {}
    for step in STEP_ORDER:
        rec = steps.get(step)
        if rec is None:
            break
        rec["done"] = True
        if not _progress_artifact_ok(step, rec, cfg):
            break
        cleaned[step] = rec

    completed = [s for s in STEP_ORDER if s in cleaned]
    current = next((s for s in STEP_ORDER if s not in cleaned), None)
    result = {
        "dataset": dataset,
        "steps": cleaned,
        "completed": completed,
        "current": current,
        "updated_at": raw.get("updated_at"),
    }
    if "rebuild" in cleaned:
        rec = cleaned["rebuild"]
        result["rebuild"] = {
            "output": rec.get("output"),
            "output_name": rec.get("output_name"),
            "output_dir": rec.get("output_dir"),
            "format": rec.get("format") or "lerobot_v3",
            "task_text": rec.get("task_text"),
            "keep_file": rec.get("keep_file"),
            "manifest": rec.get("manifest"),
        }
    return result


def mark_step_done(dataset: str, step: str, meta: dict | None = None,
                   cfg: dict | None = None) -> None:
    """Mark a step complete and invalidate all downstream steps."""
    if step not in STEP_ORDER:
        raise ValueError(f"unknown step: {step}")
    cfg = cfg or load_config()
    with _PROGRESS_LOCK:
        current = get_progress(dataset, cfg)
        steps = {k: dict(v) for k, v in current["steps"].items()}
        idx = STEP_ORDER.index(step)
        for later in STEP_ORDER[idx:]:
            steps.pop(later, None)
        rec = dict(meta or {})
        rec.pop("label", None)
        rec.pop("step", None)
        rec["done"] = True
        rec["dataset"] = dataset
        rec["completed_at"] = _now_text()
        steps[step] = rec
        data = {"dataset": dataset, "steps": steps}
        _save_progress_raw(dataset, cfg, data)


def mark_review_done(source: str, cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    if not find_dataset(source, cfg):
        return {"ok": False, "message": f"数据源 {source!r} 不在扫描清单中，请先刷新扫描"}
    progress = get_progress(source, cfg)
    if "qc" not in progress["completed"]:
        return {"ok": False, "message": "请先完成第②步「QC 信号 + 复核素材」"}
    mark_step_done(source, "review", {
        "source": "manual_confirm",
        "note": "人工复核已确认完成",
    }, cfg)
    return {"ok": True, "message": f"已标记 {source} 的人工复核完成"}


def _require_previous(source: str, step: str, cfg: dict) -> tuple[bool, str]:
    """Verify the immediately preceding pipeline step is complete."""
    if step not in STEP_ORDER:
        return False, f"未知步骤 {step}"
    idx = STEP_ORDER.index(step)
    if idx == 0:
        return True, ""
    if not source:
        return False, "缺少数据源参数"
    progress = get_progress(source, cfg)
    prev = STEP_ORDER[idx - 1]
    if prev not in progress["completed"]:
        return False, (f"前置步骤未完成：请先完成第{idx}步"
                       f"「{STEP_LABELS[prev]}」")
    return True, ""


def choose_output_dir(cfg: dict | None, output_dir: str | None = None) -> Path:
    """Resolve the selected output dir and verify it is in the configured list."""
    cfg = cfg or load_config()
    dirs = [str(Path(d).resolve()) for d in (cfg.get("output_dirs") or [])]
    if output_dir is not None and str(output_dir).strip():
        chosen = str(Path(os.path.expanduser(str(output_dir).strip())).resolve())
        if chosen not in dirs:
            raise ValueError(f"输出目录不在已配置列表中：{chosen}")
        return Path(chosen)
    if not dirs:
        raise ValueError("尚未配置输出目录，请先在「目录配置」中添加输出目录")
    return Path(dirs[0])


def output_target(name: str, cfg: dict | None = None,
                  output_dir: str | None = None) -> Path:
    return choose_output_dir(cfg, output_dir) / name


def locate_dataset(name: str, cfg: dict, output_dir: str | None = None) -> Path | None:
    """Find a dataset in an output dir first (fresh rebuild), then scan list."""
    candidates: list[Path] = []
    if output_dir and str(output_dir).strip():
        candidates.append(choose_output_dir(cfg, output_dir) / name)
    else:
        for d in cfg.get("output_dirs") or []:
            candidates.append(Path(d) / name)
    for cand in candidates:
        if cand.exists():
            return cand
    listed = find_dataset(name, cfg)
    if listed:
        return Path(listed["path"])
    return candidates[0] if candidates else None


# --------------------------------------------------------------------------
# task prompt：整库一句的自然语言指令
# --------------------------------------------------------------------------
TASK_MAX_LEN = 120


def validate_task_text(text: str) -> tuple[bool, str]:
    """严格校验：非空、单行、ASCII 可见字符、<= 120。"""
    t = (text or "").strip()
    if not t:
        return False, "任务提示不能为空"
    if len(t) > TASK_MAX_LEN:
        return False, f"任务提示 {len(t)} 字符，超过上限 {TASK_MAX_LEN}"
    bad = sorted({c for c in t if not (32 <= ord(c) <= 126)})
    if bad:
        return False, ("只允许 ASCII 可见字符（英文/数字/常用标点），"
                       f"发现有 {''.join(bad)!r}")
    return True, ""


def read_tasks(path: Path) -> list[str]:
    """读 meta/tasks.parquet（v3.0），回退 meta/tasks.jsonl。"""
    tp = path / "meta" / "tasks.parquet"
    if tp.exists():
        try:
            import pyarrow.parquet as pq
            t = pq.read_table(tp)
            col = "task" if "task" in t.column_names else t.column_names[0]
            return [str(x) for x in t.column(col).to_pylist()]
        except Exception:
            return []
    jl = path / "meta" / "tasks.jsonl"
    if jl.exists():
        out: list[str] = []
        for line in jl.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                out.append(str(json.loads(line).get("task", "")))
            except json.JSONDecodeError:
                continue
        return out
    return []


def _rewrite_episode_tasks(meta: Path, text: str) -> int:
    """meta/episodes/*.parquet 每行都带 tasks: list<string>，必须一起改。

    rebuild_clean_dataset.py 的 task 来自这一列（不是 meta/tasks.parquet），
    只改 tasks.parquet 会让重建后的数据集悄悄退回旧指令。
    """
    ep_dir = meta / "episodes"
    if not ep_dir.is_dir():
        return 0
    import pyarrow as pa
    import pyarrow.parquet as pq
    rows = 0
    for f in sorted(ep_dir.rglob("*.parquet")):
        t = pq.read_table(f)
        if "tasks" not in t.column_names:
            continue
        idx = t.column_names.index("tasks")
        ftype = t.schema.field("tasks").type
        vals = pa.array([[text]] * t.num_rows)
        try:
            vals = vals.cast(ftype)
        except Exception:
            pass
        pq.write_table(t.set_column(idx, "tasks", vals), f)
        rows += t.num_rows
    return rows


def episode_tasks(path: Path) -> set[str]:
    """meta/episodes 里出现过的全部 task 文本（用于整库一句的前置校验）。"""
    ep_dir = path / "meta" / "episodes"
    out: set[str] = set()
    if not ep_dir.is_dir():
        return out
    try:
        import pyarrow.parquet as pq
        for f in sorted(ep_dir.rglob("*.parquet")):
            t = pq.read_table(f, columns=["tasks"])
            for row in t.column("tasks").to_pylist():
                for s in (row or []):
                    if s:
                        out.add(str(s))
    except Exception:
        return out
    return out


def _rewrite_tasks(meta: Path, text: str) -> int:
    """把 meta 里所有 task 文本替换成 text，返回改写后的行数。"""
    tp = meta / "tasks.parquet"
    if tp.exists():
        import pyarrow as pa
        import pyarrow.parquet as pq
        t = pq.read_table(tp)
        if "task" not in t.column_names:
            raise ValueError("tasks.parquet 里没有 task 列")
        idx = t.column_names.index("task")
        ftype = t.schema.field("task").type
        vals = pa.array([text] * t.num_rows)
        try:
            vals = vals.cast(ftype)
        except Exception:
            pass
        pq.write_table(t.set_column(idx, "task", vals), tp)
        return t.num_rows
    jl = meta / "tasks.jsonl"
    if jl.exists():
        rows = [json.loads(l) for l in jl.read_text(encoding="utf-8").splitlines() if l.strip()]
        for r in rows:
            r["task"] = text
        jl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                      encoding="utf-8")
        return len(rows)
    raise ValueError("既没有 meta/tasks.parquet 也没有 meta/tasks.jsonl")


def _clone_tree(src: Path, dst: Path) -> dict:
    """复制数据集：视频/图片走硬链接（同盘秒级），其余文件真复制。"""
    linked = copied = 0
    copy_bytes = 0
    for root, _dirs, files in os.walk(src):
        rel = Path(root).relative_to(src)
        (dst / rel).mkdir(parents=True, exist_ok=True)
        for name in files:
            s = Path(root) / name
            d = dst / rel / name
            if s.suffix.lower() in (".mp4", ".mkv", ".mov", ".png", ".jpg", ".jpeg"):
                try:
                    os.link(s, d)
                    linked += 1
                    continue
                except OSError:
                    pass  # 跨设备/文件系统不支持 -> 退回真复制
            shutil.copy2(s, d)
            copied += 1
            try:
                copy_bytes += s.stat().st_size
            except OSError:
                pass
    return {"linked": linked, "copied": copied, "copy_mb": round(copy_bytes / 1024 ** 2, 1)}


def task_map_path(cfg: dict | None = None) -> Path:
    return _manifest_dir(cfg or load_config()) / "task_prompt_map.json"


def load_task_map(cfg: dict | None = None) -> dict:
    p = task_map_path(cfg)
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _record_task(cfg: dict, old: str, new: str, out: str, source: str) -> None:
    """页面与数据集同步用的对照表：数据集 -> 当前 task 文本 + 历史。"""
    p = task_map_path(cfg)
    data = load_task_map(cfg)
    rec = data.get(out) or {"history": []}
    rec.update({"source": source, "task": new,
                "updated_at": time.strftime("%Y-%m-%d %H:%M:%S")})
    hist = list(rec.get("history") or [])
    hist.append({"at": rec["updated_at"], "from": old, "to": new})
    rec["history"] = hist[-20:]
    data[out] = rec
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, p)


def set_task_prompt(source: str, text: str, output_name: str = "",
                    output_dir: str = "") -> dict:
    """整库改任务指令 -> 生成 <source>_task_v2 新副本（源数据集全程只读）。"""
    cfg = load_config()
    src = find_dataset(source, cfg)
    if not src:
        return {"ok": False, "message": f"数据源 {source!r} 不在扫描清单中，请先刷新扫描"}
    ok, why = validate_task_text(text)
    if not ok:
        return {"ok": False, "message": why}
    text = text.strip()
    if src.get("broken"):
        return {"ok": False,
                "message": "该数据集结构不一致（卡片标红），请先重建再改任务提示"}
    uniq = {t for t in read_tasks(Path(src["path"])) if t}
    cur = next(iter(uniq), "")
    if len(uniq) > 1:
        return {"ok": False,
                "message": f"该数据集有 {len(uniq)} 条不同指令，本功能只支持整库一句"}
    ep_uniq = episode_tasks(Path(src["path"]))
    if len(ep_uniq) > 1:
        return {"ok": False,
                "message": f"meta/episodes 里有 {len(ep_uniq)} 条不同指令（如 "
                           f"{sorted(ep_uniq)[:2]}），本功能只支持整库一句"}
    if uniq and text == cur:
        return {"ok": False, "message": "新任务提示与当前完全相同，没有可保存的改动"}
    out = (output_name or "").strip() or f"{source}_task_v2"
    if not NAME_RE.match(out):
        return {"ok": False, "message": "副本名只能用字母/数字/点/下划线/连字符，且以字母或数字开头（≤64 字符）"}
    if out == source:
        return {"ok": False, "message": "副本名不能与数据源同名"}
    try:
        target = output_target(out, cfg, output_dir or None)
    except ValueError as exc:
        return {"ok": False, "message": str(exc)}
    if find_dataset(out, cfg) or target.exists():
        return {"ok": False, "message": f"目标已存在：{target}（换一个名字）"}

    t0 = time.time()
    building = target.with_name(target.name + ".partial")
    if building.exists():
        shutil.rmtree(building, ignore_errors=True)
    try:
        stats = _clone_tree(Path(src["path"]), building)
        rows = _rewrite_tasks(building / "meta", text)
        ep_rows = _rewrite_episode_tasks(building / "meta", text)
        building.rename(target)
    except Exception as exc:
        shutil.rmtree(building, ignore_errors=True)
        return {"ok": False, "message": f"创建副本失败：{type(exc).__name__}: {exc}"}

    _record_task(cfg, cur, text, out, source)
    # 让下一次轮询立刻看到新副本，不必等 scan_ttl（300 s）过期
    entry = _summarise(target, target.parent)
    if entry:
        with _SCAN_LOCK:
            if _SCAN_CACHE["data"] is not None:
                _SCAN_CACHE["data"].append(entry)
            _SCAN_CACHE["at"] = time.time()
    return {
        "ok": True,
        "message": (f"已生成 {out}：任务指令改为 “{text}”"
                    f"（tasks.parquet {rows} 行 + meta/episodes {ep_rows} 行同步改写）；"
                    f"硬链接 {stats['linked']} 个视频/图片，复制 {stats['copied']} 个文件"
                    f"（{stats['copy_mb']} MB），耗时 {time.time() - t0:.1f} s"),
        "output": str(target),
        "task": text,
        "files": stats,
    }



# --------------------------------------------------------------------------
# job runner
# --------------------------------------------------------------------------
class CleanJob:
    def __init__(self):
        self.lock = threading.Lock()
        self.proc: subprocess.Popen | None = None
        self.info: dict = {}
        self._fh = None

    # -- status ---------------------------------------------------------
    def status(self) -> dict:
        with self.lock:
            info = dict(self.info)
            proc = self.proc
            running = bool(proc and proc.poll() is None)
        if running and info.get("started_at"):
            info["elapsed_s"] = round(time.time() - info["started_at"], 1)
        elif info.get("started_at") and info.get("finished_at"):
            info["elapsed_s"] = round(info["finished_at"] - info["started_at"], 1)
        info["running"] = running
        info["log_tail"] = self._tail(info.get("log_path"))
        return info

    @staticmethod
    def _tail(path: str | None, lines: int = 200) -> list[str]:
        if not path:
            return []
        p = Path(path)
        if not p.exists():
            return []
        try:
            with p.open("rb") as fh:
                fh.seek(0, os.SEEK_END)
                size = fh.tell()
                fh.seek(max(0, size - 60000))
                data = fh.read().decode("utf-8", "replace")
            return [l for l in data.splitlines() if l.strip()][-lines:]
        except OSError:
            return []

    # -- run ------------------------------------------------------------
    def start(self, step: str, params: dict) -> tuple[bool, str]:
        with self.lock:
            if self.proc is not None and self.proc.poll() is None:
                return False, f"已有任务在执行：{self.info.get('step')}"

        cfg = load_config()
        ok, msg, cmd, log_path, meta = _build_command(step, params, cfg)
        if not ok:
            return False, msg

        env = os.environ.copy()
        for k in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY",
                  "ALL_PROXY", "all_proxy"):
            env.pop(k, None)
        env["HF_HUB_OFFLINE"] = "1"
        env["PYTHONUNBUFFERED"] = "1"
        env["no_proxy"] = (env.get("no_proxy", "") + ",127.0.0.1,localhost").strip(",")

        fh = log_path.open("wb")
        try:
            proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT,
                                    cwd=str(cfg["work_root"]), env=env,
                                    stdin=subprocess.DEVNULL)
        except OSError as exc:
            fh.close()
            return False, f"启动失败：{exc}"

        with self.lock:
            self.proc = proc
            self._fh = fh
            self.info = {
                "step": step,
                "label": meta["label"],
                "params": meta,
                "started_at": time.time(),
                "pid": proc.pid,
                "log_path": str(log_path),
                "command": " ".join(cmd),
                "returncode": None,
                "message": "已启动",
            }
            job_info = self.info
        threading.Thread(target=self._wait, args=(proc, fh, job_info), daemon=True).start()
        return True, f"{meta['label']} 已启动（pid={proc.pid}，日志 {log_path.name}）"

    def _wait(self, proc: subprocess.Popen, fh, job_info: dict | None = None) -> None:
        job_info = job_info if job_info is not None else self.info
        rc = proc.wait()
        try:
            fh.close()
        except Exception:
            pass
        # Persist the completed step BEFORE publishing returncode=0.  status()
        # snapshots JOB.status() first and progress second; this ordering makes
        # "job finished" impossible to observe without the matching progress.
        if rc == 0:
            snapshot = dict(job_info)
            snapshot["returncode"] = rc
            try:
                _record_job_success(snapshot)
            except Exception:
                # A progress-write failure must not crash the watcher thread or
                # hide the job's return code.
                pass
        with self.lock:
            job_info["returncode"] = rc
            job_info["finished_at"] = time.time()
            job_info["message"] = "完成（退出码 0）" if rc == 0 else f"失败（退出码 {rc}）"

    def stop(self) -> tuple[bool, str]:
        with self.lock:
            proc = self.proc
        if proc is None or proc.poll() is not None:
            return True, "没有正在执行的清洗任务"
        proc.terminate()
        deadline = time.time() + 8
        while time.time() < deadline and proc.poll() is None:
            time.sleep(0.2)
        if proc.poll() is None:
            proc.kill()
            return True, "任务未响应 SIGTERM，已强制终止"
        return True, "任务已终止"


JOB = CleanJob()


def _record_job_success(info: dict) -> None:
    step = str(info.get("step") or "")
    params = dict(info.get("params") or {})
    source = str(params.get("source") or "")
    if step not in STEP_ORDER or step == "review" or not source:
        return
    meta = dict(params)
    meta["log_path"] = info.get("log_path")
    meta["returncode"] = info.get("returncode")
    mark_step_done(source, step, meta)


def _build_command(step: str, params: dict, cfg: dict):
    """Validate and translate a UI request into an argv."""
    if step not in STEPS:
        return False, f"未知步骤 {step}", None, None, {}
    py = _py(cfg)
    sc = _scripts(cfg)
    work = Path(cfg["work_root"])
    src_name = (params.get("source") or "").strip()
    out_name = (params.get("output_name") or "").strip()
    out_dir = (params.get("output_dir") or "").strip() or None

    # ---- audit ---------------------------------------------------------
    if step == "audit":
        src = find_dataset(src_name, cfg)
        if not src:
            return False, f"数据源 {src_name!r} 不在扫描清单中，请先刷新扫描", None, None, {}
        report = _reports_dir(cfg) / f"raw_audit_{src_name}.json"
        report.parent.mkdir(parents=True, exist_ok=True)
        cmd = [py, str(sc / "audit_dataset.py"),
               "--root", src["path"], "--output", str(report),
               "--timestamp-tolerance-s", "0.02"]
        log = _log_dir(cfg) / f"audit_{src_name}_{time.strftime('%Y%m%d_%H%M%S')}.log"
        return True, "", cmd, log, {"label": STEPS["audit"][1], "step": step,
                                    "source": src_name, "source_path": src["path"],
                                    "artifact": str(report)}

    # ---- qc (objective signals + gallery assets) -----------------------
    if step == "qc":
        src = find_dataset(src_name, cfg)
        if not src:
            return False, f"数据源 {src_name!r} 不在扫描清单中，请先刷新扫描", None, None, {}
        ok, msg = _require_previous(src_name, step, cfg)
        if not ok:
            return False, msg, None, None, {}
        ro = _review_ops()
        if ro is None:
            return False, "找不到 review_ops，无法定位该数据集的复核目录", None, None, {}
        gen = _generic_scripts(cfg)
        script = gen / "generic_qc_assets.py"
        if not script.exists():
            return False, f"缺少脚本 {script}", None, None, {}
        try:
            review = ro.review_dir(src_name, cfg)
            prov = ro.ensure_prov(src_name, src["path"], cfg)
        except Exception as exc:
            return False, f"准备复核目录失败：{exc}", None, None, {}
        review.mkdir(parents=True, exist_ok=True)
        cmd = [py, str(script),
               "--root", src["path"], "--review", str(review),
               "--manifest", str(prov),
               "--build-ui", str(sc / "build_review_ui.py")]
        log = _log_dir(cfg) / f"qc_{src_name}_{time.strftime('%Y%m%d_%H%M%S')}.log"
        return True, "", cmd, log, {"label": STEPS["qc"][1], "step": step,
                                    "source": src_name, "source_path": src["path"],
                                    "review_dir": str(review), "manifest": str(prov),
                                    "artifact": str(review / "semantic_qc.csv")}

    # ---- keep (decisions JSON -> keep-file of original ids) ------------
    if step == "keep":
        src = find_dataset(src_name, cfg)
        if not src:
            return False, f"数据源 {src_name!r} 不在扫描清单中，请先刷新扫描", None, None, {}
        ok, msg = _require_previous(src_name, step, cfg)
        if not ok:
            return False, msg, None, None, {}
        ro = _review_ops()
        if ro is None:
            return False, "找不到 review_ops，无法定位决策文件", None, None, {}
        gen = _generic_scripts(cfg)
        script = gen / "export_keep.py"
        if not script.exists():
            return False, f"缺少脚本 {script}", None, None, {}
        decisions = ro.decisions_path(src_name, cfg)
        prov = ro.prov_path(src_name, cfg)
        out = keep_output_path(src_name, cfg)
        policy = (params.get("policy") or "drop-only").strip()
        if policy not in ("drop-only", "keep-only"):
            return False, f"未知的决策策略 {policy!r}", None, None, {}
        cmd = [py, str(script), "--source", src["path"],
               "--decisions", str(decisions), "--prov", str(prov),
               "--output", str(out), "--policy", policy]
        log = _log_dir(cfg) / f"keep_{src_name}_{time.strftime('%Y%m%d_%H%M%S')}.log"
        return True, "", cmd, log, {"label": STEPS["keep"][1], "step": step,
                                    "source": src_name, "source_path": src["path"],
                                    "decisions": str(decisions), "policy": policy,
                                    "artifact": str(out), "keep_file": out.name}

    # ---- rebuild -------------------------------------------------------
    if step == "rebuild":
        src = find_dataset(src_name, cfg)
        if not src:
            return False, f"数据源 {src_name!r} 不在扫描清单中", None, None, {}
        ok, msg = _require_previous(src_name, step, cfg)
        if not ok:
            return False, msg, None, None, {}
        output_format = (params.get("output_format") or "lerobot_v3").strip()
        if output_format not in FORMATS:
            return False, f"未知的输出格式 {output_format!r}", None, None, {}
        task_text = str(params.get("task_text") or "").strip()
        if task_text:
            ok, why = validate_task_text(task_text)
            if not ok:
                return False, why, None, None, {}
            uniq = {t for t in read_tasks(Path(src["path"])) if t}
            if len(uniq) > 1:
                return False, (f"该数据集有 {len(uniq)} 条不同任务提示，"
                               "只支持整库一句；请先拆分或选择单任务数据集"), None, None, {}
            ep_uniq = episode_tasks(Path(src["path"]))
            if len(ep_uniq) > 1:
                return False, (f"meta/episodes 里有 {len(ep_uniq)} 条不同任务提示，"
                               "只支持整库一句"), None, None, {}
        if not NAME_RE.match(out_name):
            return False, ("输出名只能用字母/数字/点/下划线/连字符，且以字母或数字开头"
                           "（≤64 字符）"), None, None, {}
        if out_name == src_name:
            return False, "输出名不能与数据源同名", None, None, {}
        clash = find_dataset(out_name, cfg)
        if clash:
            return False, (f"输出名与已有数据集重名：{clash['path']}"
                           f"（换一个名字，避免两个同名目录混淆扫描与训练）"), None, None, {}
        try:
            target = output_target(out_name, cfg, out_dir)
        except ValueError as exc:
            return False, str(exc), None, None, {}
        if target.exists():
            return False, f"输出目录已存在：{target}（请换一个名字）", None, None, {}
        manifest = _manifest_dir(cfg) / f"split_provenance_{out_name}.json"
        manifest.parent.mkdir(parents=True, exist_ok=True)
        cmd = [py, str(sc / "rebuild_clean_dataset.py"),
               "--source", src["path"],
               "--output", str(target),
               "--repo-id", f"local/{out_name}",
               "--manifest", str(manifest),
               "--seed", str(int(params.get("seed") or 1000)),
               "--eval-fraction", str(float(params.get("eval_fraction") or 0.10)),
               "--decode-block", str(int(params.get("decode_block") or 64)),
               "--tolerance-s", "0.015",
               "--format", output_format]
        if task_text:
            cmd += ["--task-text", task_text]
        keep = (params.get("keep_file") or "").strip()
        if keep:
            kp = _manifest_dir(cfg) / keep
            if not kp.exists() or kp.suffix != ".txt":
                return False, f"keep-file 不存在：{kp}", None, None, {}
            # keep-file lists RAW episode ids; it is only valid against the raw
            # dataset. A renumbered copy (0..N-1) would silently drop episodes.
            try:
                ids = [int(l.strip()) for l in kp.read_text(encoding="utf-8").splitlines()
                       if l.strip().isdigit()]
            except OSError as exc:
                return False, f"keep-file 不可读：{exc}", None, None, {}
            n_ep_src = src.get("actual_episodes") or src.get("episodes") or 0
            # 原始数据集的 episode id 可能不是连续区间，应以 max_episode_index 为界
            max_id = src.get("max_episode_index")
            if max_id is None:
                max_id = n_ep_src - 1
            over = [i for i in ids if i > max_id]
            if over:
                cands = [m for m in keep_file_meta(cfg) if m.get("dataset") == src_name]
                if cands:
                    newest = cands[0]
                    alt = (f"本数据集最新的清单是「{newest['name']}」"
                           f"（{newest['count']} 集 · 导出于 {newest['created'] or '时间未知'}）；")
                else:
                    alt = "本数据集还没有导出过清单，请先在复核页打标后点 ④；"
                return False, (
                    f"keep-file 里的 ID 超出数据源范围（如 {over[:5]}，而 {src_name} 的"
                    f"最大 episode ID 是 {max_id}）。{alt}"
                    f"keep-file 记录的是**原始数据集的旧 ID**，"
                    f"只能配合它自己的数据源使用；对已重编号的副本请改用「不指定（保留全部）」。"
                ), None, None, {}
            cmd += ["--keep-file", str(kp)]
        # the rebuild script needs >= 2 episodes after filtering (it splits off eval)
        n_ep = src.get("actual_episodes") or src.get("episodes") or 0
        if n_ep < 2:
            return False, (f"数据源 {src_name} 只有 {n_ep} 个 episode；"
                           f"重建脚本要求至少 2 个（需要切出 eval）。"
                           f"单集数据请直接用于回放/诊断，不要走重建流程。"), None, None, {}
        log = _log_dir(cfg) / f"rebuild_{out_name}_{time.strftime('%Y%m%d_%H%M%S')}.log"
        return True, "", cmd, log, {"label": STEPS["rebuild"][1], "step": step,
                                    "source": src_name, "source_path": src["path"],
                                    "output": str(target), "output_name": out_name,
                                    "output_dir": str(target.parent),
                                    "repo_id": f"local/{out_name}",
                                    "manifest": str(manifest),
                                    "format": output_format,
                                    "task_text": task_text or None,
                                    "keep_file": keep or None}

    # ---- verify --------------------------------------------------------
    if step == "verify":
        ok, msg = _require_previous(src_name, step, cfg)
        if not ok:
            return False, msg, None, None, {}
        progress = get_progress(src_name, cfg)
        rebuild = progress.get("rebuild") or {}
        target_s = rebuild.get("output")
        if not target_s or not (Path(target_s) / "meta" / "info.json").exists():
            return False, ("找不到第⑤步重建产物（meta/info.json 不存在）；"
                           "请重新完成第⑤步重建"), None, None, {}
        target = Path(target_s)
        fmt = rebuild.get("format") or "lerobot_v3"
        try:
            info = json.loads((target / "meta" / "info.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            return False, f"读取 {target}/meta/info.json 失败：{exc}", None, None, {}
        exp_ep = int(params.get("expected_episodes") or info.get("total_episodes") or 0)
        exp_fr = int(params.get("expected_frames") or info.get("total_frames") or 0)
        if exp_ep <= 0 or exp_fr <= 0:
            return False, "无法确定期望的 episode/帧数，请先检查重建产物", None, None, {}
        report = _reports_dir(cfg) / f"clean_verify_{target.name}.json"
        report.parent.mkdir(parents=True, exist_ok=True)
        if fmt == "openpi_v21":
            script = sc / "verify_openpi_compat.py"
            cmd = [py, str(script),
                   "--root", str(target),
                   "--report", str(report),
                   "--expected-episodes", str(exp_ep),
                   "--expected-frames", str(exp_fr),
                   "--decode-samples", str(int(params.get("decode_samples") or 32)),
                   "--seed", "1000"]
        else:
            script = sc / "verify_clean_dataset.py"
            cmd = [py, str(script),
                   "--root", str(target),
                   "--repo-id", f"local/{target.name}",
                   "--report", str(report),
                   "--expected-episodes", str(exp_ep),
                   "--expected-frames", str(exp_fr),
                   "--decode-samples", str(int(params.get("decode_samples") or 32)),
                   "--seed", "1000"]
        log = _log_dir(cfg) / f"verify_{target.name}_{time.strftime('%Y%m%d_%H%M%S')}.log"
        return True, "", cmd, log, {"label": STEPS["verify"][1], "step": step,
                                    "source": src_name,
                                    "target": str(target),
                                    "format": fmt,
                                    "expected_episodes": exp_ep,
                                    "expected_frames": exp_fr,
                                    "artifact": str(report), "report": str(report)}

    # ---- pack ----------------------------------------------------------
    if step == "pack":
        ok, msg = _require_previous(src_name, step, cfg)
        if not ok:
            return False, msg, None, None, {}
        progress = get_progress(src_name, cfg)
        rebuild = progress.get("rebuild") or {}
        target_s = rebuild.get("output")
        if not target_s or not Path(target_s).is_dir():
            return False, "找不到第⑤步重建产物，请重新完成重建", None, None, {}
        target = Path(target_s)
        archive_dir = _archive_dir(cfg)
        archive_dir.mkdir(parents=True, exist_ok=True)
        archive = archive_dir / f"{target.name}.tar.zst"
        if archive.exists():
            return False, f"归档已存在：{archive}", None, None, {}
        # relative-path sha256 so `sha256sum -c` works on another machine
        inner = (f"tar --zstd -cf {shlex.quote(str(archive))} "
                 f"-C {shlex.quote(str(target.parent))} {shlex.quote(target.name)} && "
                 f"cd {shlex.quote(str(archive.parent))} && "
                 f"sha256sum {shlex.quote(archive.name)} > {shlex.quote(archive.name + '.sha256')}")
        cmd = ["bash", "-lc", inner]
        log = _log_dir(cfg) / f"pack_{target.name}_{time.strftime('%Y%m%d_%H%M%S')}.log"
        return True, "", cmd, log, {"label": STEPS["pack"][1], "step": step,
                                    "source": src_name,
                                    "target": str(target),
                                    "artifact": str(archive), "archive": str(archive)}


# --------------------------------------------------------------------------
# status payload
# --------------------------------------------------------------------------
def status() -> dict:
    cfg = load_config()
    # Snapshot the job before reading progress.  Combined with _wait() writing
    # progress before publishing returncode, a finished job always comes with
    # its completed-step state in the same response (no stale locked buttons).
    job = JOB.status()
    env = env_check(cfg)
    datasets = scan_datasets(cfg)
    keep_meta = keep_file_meta(cfg)
    progress = {
        d["name"]: get_progress(d["name"], cfg, keep_meta=keep_meta)
        for d in datasets
    }
    return {
        "env": env,
        "config": {
            "scan_dirs": cfg.get("scan_dirs", []),
            "output_dirs": cfg.get("output_dirs", []),
            "work_root": cfg.get("work_root"),
            "state_root": cfg.get("state_root"),
            "manifest_dir": str(_manifest_dir(cfg)),
            "archive_dir": str(_archive_dir(cfg)),
            "reports_dir": str(_reports_dir(cfg)),
            "reviews_dir": str(_reviews_dir(cfg)),
            "config_path": cfg.get("_config_path", ""),
            "python": _py(cfg),
            "scan_ttl_s": cfg.get("scan_ttl_s", 300),
        },
        "datasets": datasets,
        "keep_files": list_keep_files(cfg),
        "keep_file_meta": keep_meta,
        "task_map": load_task_map(cfg),
        "steps": [
            {"id": step, "label": STEP_LABELS[step],
             "optional": step == "pack"}
            for step in STEP_ORDER
        ],
        "formats": [
            {"id": key, "label": label} for key, label in FORMATS.items()
        ],
        "progress": progress,
        "job": job,
    }