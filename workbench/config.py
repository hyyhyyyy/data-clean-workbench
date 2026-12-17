"""Configuration resolution for the data-clean workbench.

The repository itself never stores machine-specific paths.  A user config is
loaded from (in order):

1. ``CLEAN_WORKBENCH_CONFIG`` environment variable (absolute file path),
2. ``<repo>/config/workbench.json`` (git-ignored local config),
3. defaults (no scan dirs / no output dirs).

Relative paths in a config file are resolved against the config file's parent
directory.  Paths may use ``~`` and ``$ENV`` expansion.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = APP_DIR / "config" / "workbench.json"
EXAMPLE_CONFIG_PATH = APP_DIR / "config" / "workbench.example.json"


def _dedupe(items: list[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def _expand(value: object, base: Path) -> str:
    text = os.path.expandvars(str(value or "")).strip()
    if not text:
        return ""
    path = Path(os.path.expanduser(text))
    if not path.is_absolute():
        path = base / path
    return str(path.resolve())


def active_config_path() -> Path | None:
    env = os.environ.get("CLEAN_WORKBENCH_CONFIG", "").strip()
    if env:
        return Path(os.path.expanduser(env)).resolve()
    if DEFAULT_CONFIG_PATH.exists():
        return DEFAULT_CONFIG_PATH
    return None


def _read_raw(path: Path | None) -> dict:
    if path and path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except (OSError, json.JSONDecodeError):
            pass
    return {}


def normalize_config(raw: dict, cfg_path: Path | None = None) -> dict:
    base = cfg_path.parent if cfg_path else APP_DIR
    python = str(raw.get("python") or "").strip()
    python = _expand(python, base) if python else sys.executable
    work_root = _expand(raw.get("work_root") or str(APP_DIR), base)
    state_root = _expand(raw.get("state_root") or str(APP_DIR / "runtime"), base)

    scan_dirs = _dedupe([_expand(p, base) for p in (raw.get("scan_dirs") or []) if str(p).strip()])
    output_dirs = _dedupe([_expand(p, base) for p in (raw.get("output_dirs") or []) if str(p).strip()])
    scripts_dir = _expand(raw.get("scripts_dir") or str(APP_DIR / "scripts"), base)
    generic_scripts_dir = _expand(
        raw.get("generic_scripts_dir") or str(Path(scripts_dir) / "generic_clean"), base
    )
    manifests_dir = _expand(raw.get("manifests_dir") or str(Path(state_root) / "manifests"), base)
    reports_dir = _expand(raw.get("reports_dir") or str(Path(state_root) / "reports"), base)
    archive_dir = _expand(raw.get("archive_dir") or str(Path(state_root) / "archives"), base)
    reviews_dir = _expand(raw.get("reviews_dir") or str(Path(state_root) / "reviews"), base)
    logs_dir = _expand(raw.get("logs_dir") or str(Path(state_root) / "logs"), base)

    cfg = {
        "python": python,
        "work_root": work_root,
        "state_root": state_root,
        "scripts_dir": scripts_dir,
        "generic_scripts_dir": generic_scripts_dir,
        "scan_dirs": scan_dirs,
        "output_dirs": output_dirs,
        "manifests_dir": manifests_dir,
        "reports_dir": reports_dir,
        "archive_dir": archive_dir,
        "reviews_dir": reviews_dir,
        "logs_dir": logs_dir,
        "scan_ttl_s": float(raw.get("scan_ttl_s", 300)),
        "viz_command": [str(x) for x in (raw.get("viz_command") or [])],
        # Optional per-dataset legacy bindings (empty by default).
        "legacy_review_dirs": dict(raw.get("legacy_review_dirs") or {}),
        "legacy_decisions": dict(raw.get("legacy_decisions") or {}),
        "legacy_prov": dict(raw.get("legacy_prov") or {}),
        "_config_path": str(cfg_path) if cfg_path else "",
    }
    return cfg


def load_config() -> dict:
    path = active_config_path()
    return normalize_config(_read_raw(path), path)


def writable_config_path() -> Path:
    env = os.environ.get("CLEAN_WORKBENCH_CONFIG", "").strip()
    if env:
        return Path(os.path.expanduser(env)).resolve()
    return DEFAULT_CONFIG_PATH


def save_paths(scan_dirs: list[str], output_dirs: list[str]) -> tuple[bool, str, dict]:
    """Validate and persist scan_dirs / output_dirs in the active config file."""
    path = writable_config_path()
    base = path.parent
    raw = _read_raw(path)

    new_scan: list[str] = []
    for item in scan_dirs or []:
        text = str(item or "").strip()
        if not text:
            continue
        expanded = _expand(text, base)
        p = Path(expanded)
        if not p.is_absolute():
            return False, f"扫描目录需要绝对路径：{item}", {}
        if not p.exists() or not p.is_dir():
            return False, f"扫描目录不存在或不是目录：{p}", {}
        if p.parent == p:
            return False, "不允许把文件系统根目录作为扫描目录", {}
        new_scan.append(str(p))
    new_scan = _dedupe(new_scan)

    new_out: list[str] = []
    for item in output_dirs or []:
        text = str(item or "").strip()
        if not text:
            continue
        expanded = _expand(text, base)
        p = Path(expanded)
        if p.exists() and not p.is_dir():
            return False, f"输出目录路径已存在但不是目录：{p}", {}
        try:
            p.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            return False, f"无法创建输出目录 {p}：{exc}", {}
        new_out.append(str(p))
    new_out = _dedupe(new_out)

    raw["scan_dirs"] = new_scan
    raw["output_dirs"] = new_out
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(raw, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    except OSError as exc:
        return False, f"保存配置失败：{exc}", {}
    return True, "目录配置已保存并生效", load_config()