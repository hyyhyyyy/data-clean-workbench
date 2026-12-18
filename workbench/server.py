#!/usr/bin/env python3
"""Interactive review server for the data-clean workbench.

Serves both the cleaning workbench (`/clean`) and the semantic review gallery:

  GET  /                      -> review page for the active dataset
  GET  /clean                 -> cleaning workbench UI
  GET  /episodes/<file>       -> contact sheets
  GET  /api/datasets          -> scanned datasets + review asset status
  GET  /api/clean/status      -> env check, config, datasets, job status
  POST /api/clean/run         -> run audit/qc/keep/rebuild/verify/pack
  POST /api/clean/config      -> save scan_dirs / output_dirs
  POST /api/decision          -> {episode, decision, reason}
  POST /api/decisions_bulk    -> {"<episode>": "drop", ...}
  POST /api/reset             -> clear all decisions
  POST /api/rebuild           -> run keep-file rebuild + hard verification
  POST /api/launch_viz        -> open the configured viz command for one episode

All paths come from the workbench config; nothing in this file is tied to a
specific host, user or dataset.
"""

from __future__ import annotations

import csv
import json
import os
import re
import shlex
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

try:  # package import
    from . import clean_ops, review_ops  # noqa: E402
    from .config import save_paths as wb_config_save_paths  # noqa: E402
except ImportError:  # pragma: no cover - direct script fallback
    import clean_ops  # noqa: E402
    import review_ops  # noqa: E402
    from config import save_paths as wb_config_save_paths  # noqa: E402

# Binding for the active review dataset (set lazily / on selection).
CLEAN: Path | None = None
CLIPS: Path | None = None
REVIEW: Path | None = None
MANIFESTS: Path | None = None
DECISIONS: Path | None = None
PROV: Path | None = None
REBUILD_LOG: Path | None = None
LOCK = threading.Lock()
STATE = {"rebuild": None, "rebuild_started": None, "dataset": None}


def _cfg() -> dict:
    return clean_ops.load_config()


def _is_active() -> bool:
    return CLEAN is not None and REVIEW is not None


def load_decisions() -> dict:
    if DECISIONS is not None and DECISIONS.exists():
        try:
            return json.loads(DECISIONS.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def save_decisions(d: dict) -> None:
    if DECISIONS is None:
        return
    DECISIONS.parent.mkdir(parents=True, exist_ok=True)
    tmp = DECISIONS.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(DECISIONS)


def keep_list(decisions: dict) -> list[int]:
    """Old (raw) episode ids to keep: everything not explicitly dropped."""
    old_of: dict[int, int] = {}
    if PROV is not None and PROV.exists():
        prov = json.loads(PROV.read_text(encoding="utf-8"))
        old_of = {int(m["new_episode_index"]): int(m["old_episode_index"])
                  for m in prov.get("mapping", [])}
    keep = []
    for new_id in episode_ids():
        if (decisions.get(str(new_id)) or {}).get("decision") != "drop":
            keep.append(old_of.get(new_id, new_id))
    return keep


def episode_ids() -> list[int]:
    """Episode ids covered by the review page (semantic_qc.csv preferred)."""
    if REVIEW is not None:
        qc = REVIEW / "semantic_qc.csv"
        if qc.exists():
            try:
                with qc.open(encoding="utf-8") as fh:
                    ids = sorted({int(r["episode_index"]) for r in csv.DictReader(fh)})
                if ids:
                    return ids
            except Exception:
                pass
    if PROV is not None and PROV.exists():
        try:
            prov = json.loads(PROV.read_text(encoding="utf-8"))
            return sorted(int(m["new_episode_index"]) for m in prov.get("mapping", []))
        except Exception:
            pass
    return []


def n_episodes() -> int:
    return len(episode_ids())


def run_rebuild(output_name: str | None = None, output_dir: str | None = None) -> dict:
    """Rebuild a clean dataset from the bound dataset's source and verify it."""
    with LOCK:
        if STATE["rebuild"] == "running":
            return {"status": "running", "log": str(REBUILD_LOG or "")}
        cfg = _cfg()
        if not _is_active() or CLEAN is None:
            return {"status": "error", "message": "当前没有选中的复核数据集，请先选择数据集"}
        decisions = load_decisions()
        keep = keep_list(decisions)

        name = (output_name or f"{CLEAN.name}_clean").strip()
        if not clean_ops.NAME_RE.match(name):
            return {"status": "error",
                    "message": "输出目录名只能用字母/数字/点/下划线/连字符，"
                               "以字母或数字开头，≤64 字符"}
        if name == CLEAN.name:
            return {"status": "error",
                    "message": f"输出名不能与当前复核数据集同名（{name}）"}
        try:
            target = clean_ops.output_target(name, cfg, output_dir or None)
        except ValueError as exc:
            return {"status": "error", "message": str(exc)}
        if target.exists():
            return {
                "status": "error",
                "message": f"目标目录已存在，拒绝覆盖: {target}",
                "hint": "换一个输出名，或手动删除该目录再重跑。",
            }

        src = None
        if PROV is not None and PROV.exists():
            try:
                prov = json.loads(PROV.read_text(encoding="utf-8"))
                cand = Path(str(prov.get("source") or ""))
                if cand.is_dir() and (cand / "meta" / "info.json").exists():
                    src = cand
            except Exception:
                src = None
        if src is None:
            src = CLEAN

        manifests = Path(cfg["manifests_dir"])
        reports = Path(cfg["reports_dir"])
        logs = Path(cfg.get("logs_dir") or (Path(cfg["state_root"]) / "logs"))
        scripts = Path(cfg["scripts_dir"])
        py = clean_ops._py(cfg)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        manifests.mkdir(parents=True, exist_ok=True)
        reports.mkdir(parents=True, exist_ok=True)
        logs.mkdir(parents=True, exist_ok=True)
        keep_file = manifests / f"keep_original_episode_ids_{name}_{stamp}.txt"
        manifest = manifests / f"split_provenance_{name}.json"
        verify_report = reports / f"clean_verify_{name}.json"
        log_path = logs / f"rebuild_{name}_{stamp}.log"
        keep_file.write_text("\n".join(str(x) for x in keep) + "\n", encoding="utf-8")
        cmd = [
            py, str(scripts / "rebuild_clean_dataset.py"),
            "--source", str(src),
            "--output", str(target),
            "--repo-id", f"local/{name}",
            "--manifest", str(manifest),
            "--seed", "1000", "--eval-fraction", "0.10",
            "--decode-block", "64", "--tolerance-s", "0.015",
        ]
        if keep:
            cmd[2:2] = ["--keep-file", str(keep_file)]
        env = dict(os.environ)
        env["HF_HUB_OFFLINE"] = "1"
        for k in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
            env.pop(k, None)
        STATE["rebuild"] = "running"
        STATE["rebuild_started"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        STATE["rebuild_output"] = name
        STATE["rebuild_target"] = str(target)
        STATE["rebuild_source"] = str(src)
        STATE["rebuild_keep_file"] = str(keep_file)
        STATE["rebuild_prov"] = str(manifest)
        STATE["rebuild_log"] = str(log_path)
        with log_path.open("w", encoding="utf-8") as fh:
            fh.write("$ " + " ".join(shlex.quote(c) for c in cmd) + "\n\n")
            fh.flush()
            proc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env,
                                  cwd=str(cfg["work_root"]))
        STATE["rebuild"] = "done" if proc.returncode == 0 else "failed"
        result = {"status": STATE["rebuild"], "returncode": proc.returncode,
                  "kept": len(keep), "output_name": name, "output": str(target),
                  "source": str(src), "keep_file": str(keep_file),
                  "manifest": str(manifest), "verify_report": str(verify_report),
                  "log": str(log_path)}
        if proc.returncode == 0:
            vcmd = [
                py, str(scripts / "verify_clean_dataset.py"),
                "--root", str(target),
                "--repo-id", f"local/{name}",
                "--report", str(verify_report),
                "--expected-episodes", "1",
                "--expected-frames", "1",
                "--decode-samples", "32", "--seed", "1000",
            ]
            try:
                info = json.loads((target / "meta" / "info.json").read_text(encoding="utf-8"))
                vcmd[vcmd.index("--expected-frames") + 1] = str(int(info["total_frames"]))
                vcmd[vcmd.index("--expected-episodes") + 1] = str(int(info["total_episodes"]))
            except Exception:
                pass
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write("\n$ " + " ".join(shlex.quote(c) for c in vcmd) + "\n\n")
                fh.flush()
                vproc = subprocess.run(vcmd, stdout=fh, stderr=subprocess.STDOUT,
                                       env=env, cwd=str(cfg["work_root"]))
            result["verify_returncode"] = vproc.returncode
            result["verify_pass"] = vproc.returncode == 0
            STATE["rebuild"] = "done" if vproc.returncode == 0 else "verify_failed"
        return result


def episode_video_meta(episode: int) -> dict:
    """Per-camera video window of one episode, read from the clean dataset metadata."""
    import pyarrow.parquet as pq

    files = sorted((CLEAN / "meta" / "episodes").rglob("*.parquet"))
    for f in files:
        t = pq.read_table(f)
        if "episode_index" not in t.column_names:
            continue
        for row in t.to_pylist():
            if int(row["episode_index"]) == int(episode):
                return row
    raise KeyError(f"episode {episode} not found")


def clip_path(episode: int, cam: str) -> Path:
    return CLIPS / f"ep{int(episode):04d}_{cam}.mp4"


def ensure_clip(episode: int, cam: str) -> Path:
    """Extract one episode/camera segment as an H.264 mp4 (cached)."""
    out = clip_path(episode, cam)
    if out.exists() and out.stat().st_size > 1000:
        return out
    row = episode_video_meta(episode)
    key = f"videos/{cam}"
    chunk = int(row[f"{key}/chunk_index"])
    fidx = int(row[f"{key}/file_index"])
    src = CLEAN / "videos" / cam / f"chunk-{chunk:03d}" / f"file-{fidx:03d}.mp4"
    if not src.exists():
        raise FileNotFoundError(src)
    t0 = float(row[f"{key}/from_timestamp"])
    t1 = float(row[f"{key}/to_timestamp"])
    dur = max(0.1, t1 - t0)
    CLIPS.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.mp4")
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-ss", f"{t0:.3f}", "-i", str(src), "-t", f"{dur:.3f}",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "22",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an",
        str(tmp),
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    tmp.replace(out)
    return out


def pregenerate_clips(episodes: list[int], cams: list[str]) -> None:
    for ep in episodes:
        for cam in cams:
            try:
                ensure_clip(ep, cam)
            except Exception:
                pass


def rebuild_status() -> dict:
    """Live progress of a running (or finished) keep-file rebuild."""
    name = STATE.get("rebuild_output")
    out = {"status": STATE.get("rebuild"), "started": STATE.get("rebuild_started"),
           "output_name": name}
    target = STATE.get("rebuild_target")
    if not name or not target:
        return out
    final = Path(target)
    ref = Path(STATE.get("rebuild_source") or "")
    if not final.exists():
        return out
    try:
        prov_file = Path(STATE.get("rebuild_prov") or "")
        prov = json.loads(prov_file.read_text(encoding="utf-8"))
        frames = {int(m["old_episode_index"]): int(m.get("frames") or 0)
                  for m in prov.get("mapping", [])}
        keep_file = Path(STATE.get("rebuild_keep_file") or "")
        kept = ([int(x) for x in keep_file.read_text(encoding="utf-8").split()]
                if keep_file.exists() else [])
        kept_frames = sum(frames.get(k, 0) for k in kept) or None
        total_frames = sum(frames.values()) or None
        dbytes = sum(f.stat().st_size for f in (final / "data").rglob("*") if f.is_file())
        vbytes = sum(f.stat().st_size for f in (final / "videos").rglob("*") if f.is_file()) \
            if (final / "videos").exists() else 0
        prog = 0.0
        if ref.is_dir() and kept_frames and total_frames:
            ref_d = sum(f.stat().st_size for f in (ref / "data").rglob("*") if f.is_file()) \
                if (ref / "data").exists() else 0
            ref_v = sum(f.stat().st_size for f in (ref / "videos").rglob("*") if f.is_file()) \
                if (ref / "videos").exists() else 0
            exp_d = ref_d * kept_frames / total_frames
            exp_v = ref_v * kept_frames / total_frames
            prog = min(1.0, max(dbytes / exp_d if exp_d else 0,
                                vbytes / exp_v if exp_v else 0)) if (exp_d or exp_v) else 0.0
        out.update({
            "kept_episodes": len(kept),
            "kept_frames": kept_frames,
            "est_done_episodes": int(round(prog * len(kept))) if kept else 0,
            "progress": round(prog, 4),
            "data_bytes": dbytes,
            "videos_bytes": vbytes,
        })
    except Exception as exc:
        out["error"] = repr(exc)
    try:
        log_path = Path(STATE.get("rebuild_log") or "")
        tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        out["log_tail"] = [ln[:160] for ln in tail[-4:]]
    except Exception:
        out["log_tail"] = []
    return out


def launch_viz(episode: int) -> dict:
    cfg = _cfg()
    tmpl = cfg.get("viz_command") or []
    if not tmpl:
        return {"status": "error",
                "message": "未配置可视化命令（config 中的 viz_command，支持 {episode}/{dataset} 占位符）"}
    dataset = STATE.get("dataset") or (CLEAN.name if CLEAN else "")
    cmd = [str(part).replace("{episode}", str(episode)).replace("{dataset}", dataset)
           for part in tmpl]
    logs = Path(cfg.get("logs_dir") or (Path(cfg["state_root"]) / "logs"))
    logs.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    try:
        with (logs / "viz_launch.log").open("ab") as log_fh:
            subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT,
                             start_new_session=True, env=env)
    except OSError as exc:
        return {"status": "error", "message": f"无法启动可视化命令：{exc}"}
    return {"status": "launched", "episode": episode, "cmd": " ".join(cmd)}


def _selector_script() -> bytes:
    """Runtime dataset selector + rebuild-output-name input for the review page."""
    js = r"""
(function(){
  const bar = document.createElement("div");
  bar.style.cssText = "position:fixed;left:16px;bottom:16px;z-index:2147483647;"
    + "display:flex;gap:8px;align-items:center;padding:8px 12px;border-radius:10px;"
    + "background:#14171a;border:1px solid #3a3f45;box-shadow:0 4px 14px rgba(0,0,0,.5);"
    + "font:13px/1.4 system-ui,sans-serif;color:#e6e6e6";
  const lab = document.createElement("span");
  lab.textContent = "\u590d\u6838\u6570\u636e\u96c6";
  lab.style.color = "#9aa0a6";
  const sel = document.createElement("select");
  sel.style.cssText = "background:#22262a;color:#e6e6e6;border:1px solid #3a3f45;"
    + "border-radius:6px;padding:6px 10px;font:inherit";
  const info = document.createElement("span");
  info.style.cssText = "color:#9aa0a6;font-size:12px";
  bar.appendChild(lab); bar.appendChild(sel); bar.appendChild(info);
  document.body.appendChild(bar);

  async function load() {
    const r = await fetch("/api/datasets", {cache:"no-store"});
    const d = await r.json();
    sel.innerHTML = "";
    (d.datasets || []).forEach(x => {
      const o = document.createElement("option");
      o.value = x.name;
      o.textContent = x.name + "  (" + x.episodes + " ep" + (x.assets_ready ? "" : " \u00b7 \u672a\u751f\u6210\u7d20\u6750") + ")";
      if (x.name === d.current) o.selected = true;
      sel.appendChild(o);
    });
    const cur = (d.datasets || []).find(x => x.name === d.current);
    if (cur) {
      info.textContent = cur.assets_ready
        ? ("\u62fc\u56fe " + cur.sheets + " \u5f20")
        : "\u8be5\u6570\u636e\u96c6\u5c1a\u672a\u751f\u6210\u62fc\u56fe";
      if (!cur.assets_ready) {
        const b = document.createElement("button");
        b.textContent = "\u751f\u6210\u590d\u6838\u7d20\u6750";
        b.style.cssText = "background:#1d4f31;border:1px solid #2f7d4d;color:#e6e6e6;"
          + "border-radius:6px;padding:6px 10px;font:inherit;cursor:pointer";
        b.onclick = async () => {
          b.disabled = true; b.textContent = "\u751f\u6210\u4e2d\u2026";
          await fetch("/api/build_assets", {method:"POST",
            headers:{"Content-Type":"application/json"},
            body: JSON.stringify({dataset: cur.name})});
          b.textContent = "\u5df2\u5f00\u59cb\uff0c\u7a0d\u540e\u5237\u65b0";
        };
        bar.appendChild(b);
      }
    }
  }
  // ---- rebuild output name -------------------------------------------
  const box = document.createElement("div");
  box.style.cssText = "position:fixed;left:16px;bottom:62px;z-index:2147483647;"
    + "display:flex;gap:8px;align-items:center;padding:8px 12px;border-radius:10px;"
    + "background:#14171a;border:1px solid #3a3f45;box-shadow:0 4px 14px rgba(0,0,0,.5);"
    + "font:13px/1.4 system-ui,sans-serif;color:#e6e6e6";
  const lab2 = document.createElement("span");
  lab2.textContent = "\u91cd\u5efa\u8f93\u51fa\u540d";
  lab2.style.color = "#9aa0a6";
  const nameInput = document.createElement("input");
  nameInput.id = "rebuild-output-name";
  nameInput.placeholder = "\u9ed8\u8ba4: <\u5f53\u524d\u6570\u636e\u96c6>_clean";
  nameInput.value = localStorage.getItem("workbench_rebuild_out") || "";
  nameInput.style.cssText = "width:260px;background:#22262a;color:#e6e6e6;"
    + "border:1px solid #3a3f45;border-radius:6px;padding:6px 10px;font:inherit";
  nameInput.oninput = () => localStorage.setItem("workbench_rebuild_out", nameInput.value);
  const hint = document.createElement("span");
  hint.style.cssText = "color:#9aa0a6;font-size:12px";
  hint.textContent = "\u7559\u7a7a = \u9ed8\u8ba4\u540d";
  box.appendChild(lab2); box.appendChild(nameInput); box.appendChild(hint);
  document.body.appendChild(box);

  // every POST /api/rebuild carries the chosen name
  const _fetch = window.fetch.bind(window);
  window.fetch = function (input, init) {
    try {
      const url = (typeof input === "string") ? input : (input && input.url) || "";
      const method = ((init && init.method) || "GET").toUpperCase();
      if (url.indexOf("/api/rebuild") !== -1 && method === "POST") {
        let body = {};
        try { body = JSON.parse((init && init.body) || "{}"); } catch (e) { body = {}; }
        const nm = (document.getElementById("rebuild-output-name") || {}).value || "";
        if (nm.trim()) body.output_name = nm.trim();
        init = Object.assign({}, init, { body: JSON.stringify(body) });
      }
    } catch (e) { /* never break the page */ }
    return _fetch(input, init);
  };

  sel.onchange = async () => {
    sel.disabled = true;
    const r = await fetch("/api/select_dataset", {method:"POST",
      headers:{"Content-Type":"application/json"},
      body: JSON.stringify({dataset: sel.value})});
    const d = await r.json();
    if (!d.ok) { alert(d.message || "switch failed"); sel.disabled = false; return; }
    if (!d.assets_ready) { alert("\u5df2\u5f00\u59cb\u751f\u6210\u62fc\u56fe\uff0c\u5b8c\u6210\u540e\u5237\u65b0\u672c\u9875"); }
    location.reload();
  };
  load();
})();
"""
    return ("<script>" + js + "</script>").encode("utf-8")


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass

    def _send_file(self, path: Path, ctype: str = "video/mp4"):
        """Serve a file with HTTP Range support (needed for <video> seeking)."""
        size = path.stat().st_size
        rng = self.headers.get("Range")
        start, end = 0, size - 1
        code = 200
        if rng:
            m = re.match(r"bytes=(\d*)-(\d*)", rng.strip())
            if m:
                if m.group(1):
                    start = int(m.group(1))
                    if m.group(2):
                        end = int(m.group(2))
                elif m.group(2):
                    start = max(0, size - int(m.group(2)))
                if start >= size:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                end = min(end, size - 1)
                code = 206
        length = end - start + 1
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(length))
        self.send_header("Accept-Ranges", "bytes")
        if code == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Cache-Control", "public, max-age=86400")
        self.end_headers()
        with path.open("rb") as fh:
            fh.seek(start)
            remaining = length
            while remaining > 0:
                chunk = fh.read(min(256 * 1024, remaining))
                if not chunk:
                    break
                try:
                    self.wfile.write(chunk)
                except (BrokenPipeError, ConnectionResetError):
                    return
                remaining -= len(chunk)

    def _send(self, code: int, body: bytes, ctype: str = "application/json"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code: int = 200):
        self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"))

    def do_GET(self):
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            if not _is_active():
                doc = ("<!doctype html><html lang=\"zh\"><meta charset=\"utf-8\">"
                       "<body style=\"background:#0f1113;color:#e6e6e6;font:14px/1.6 "
                       "system-ui,sans-serif;padding:40px\">"
                       "<h2>还没有选中的数据集</h2>"
                       "<p>请等待扫描完成并在下方选择数据集，或先到 <a style=\"color:#7fc7ff\" "
                       "href=\"/clean\">数据清洗工作台</a> 配置扫描目录。</p>"
                       + _selector_script().decode("utf-8") + "</body></html>")
                return self._send(200, doc.encode("utf-8"), "text/html; charset=utf-8")
            page = REVIEW / "index.html"
            if not page.exists():
                doc = ("<!doctype html><html lang=\"zh\"><meta charset=\"utf-8\">"
                       "<body style=\"background:#0f1113;color:#e6e6e6;font:14px/1.6 "
                       "system-ui,sans-serif;padding:40px\">"
                       "<h2>该数据集还没有复核页面</h2>"
                       "<p>已在后台生成拼图，稍后刷新。</p>"
                       + _selector_script().decode("utf-8") + "</body></html>")
                return self._send(200, doc.encode("utf-8"), "text/html; charset=utf-8")
            html = page.read_text(encoding="utf-8")
            idx = html.lower().rfind("</body>")
            tag = _selector_script().decode("utf-8")
            if idx > 0:
                html = html[:idx] + tag + "\n" + html[idx:]
            else:
                html = html + tag
            return self._send(200, html.encode("utf-8"), "text/html; charset=utf-8")
        if path.startswith("/episodes/"):
            if not _is_active():
                return self._send(404, b"not found", "text/plain")
            f = REVIEW / path.lstrip("/")
            if f.is_file() and f.suffix == ".png":
                return self._send(200, f.read_bytes(), "image/png")
            return self._send(404, b"not found", "text/plain")
        if path == "/api/clip":
            if not _is_active():
                return self._json({"error": "no active dataset"}, 400)
            q = urlparse(self.path).query
            params = dict(p.split("=", 1) for p in q.split("&") if "=" in p)
            try:
                ep = int(params.get("ep", "0"))
                cam = params.get("cam", "observation.images.forward")
                f = ensure_clip(ep, cam)
            except Exception as exc:
                return self._json({"error": repr(exc)}, 500)
            return self._send_file(f)
        if path in ("/clean", "/clean/"):
            page = Path(__file__).resolve().parent / "static" / "clean_ui.html"
            if not page.exists():
                return self._send(404, b"clean_ui.html missing", "text/plain")
            return self._send(200, page.read_bytes(), "text/html; charset=utf-8")
        if path == "/api/datasets":
            return self._json({"current": STATE.get("dataset"),
                               "datasets": review_ops.dataset_rows()})
        if path == "/api/build_status":
            return self._json(review_ops.job_status())
        if path == "/api/clean/status":
            return self._json(clean_ops.status())
        if path == "/api/rebuild_status":
            return self._json(rebuild_status())
        if path == "/api/clip_status":
            if not _is_active():
                return self._json({"clips": 0, "expected": 0})
            n = len(list(CLIPS.glob("*.mp4"))) if CLIPS and CLIPS.exists() else 0
            return self._json({"clips": n, "expected": n_episodes() * 3})
        if path == "/api/state":
            raw = load_decisions()
            ids = episode_ids()
            n = len(ids)
            counts = {"keep": 0, "drop": 0, "unsure": 0, "undecided": 0}
            decisions = {}
            reasons = {}
            for i in ids:
                rec = raw.get(str(i)) or {}
                d = rec.get("decision")
                if d in ("keep", "drop", "unsure"):
                    decisions[str(i)] = d
                    if rec.get("reason"):
                        reasons[str(i)] = rec["reason"]
                    counts[d] += 1
                else:
                    counts["undecided"] += 1
            target = STATE.get("rebuild_target")
            return self._json({
                "decisions": decisions, "reasons": reasons, "counts": counts, "n_episodes": n,
                "dataset": STATE.get("dataset"),
                "rebuild": STATE["rebuild"], "rebuild_started": STATE["rebuild_started"],
                "final_exists": bool(target and Path(target).exists()),
            })
        return self._send(404, b"not found", "text/plain")

    # -- 数据清洗 -----------------------------------------------------------
    def _clean_post(self, route: str, body: dict) -> None:
        if route == "scan":
            data = clean_ops.scan_datasets(force=True)
            return self._json({"ok": True, "count": len(data),
                               "message": f"扫描完成，发现 {len(data)} 个数据集"})
        if route == "config":
            scan_dirs = body.get("scan_dirs")
            output_dirs = body.get("output_dirs")
            if not isinstance(scan_dirs, list) or not isinstance(output_dirs, list):
                return self._json({"ok": False, "message": "scan_dirs / output_dirs 必须是字符串列表"}, 400)
            ok, msg, cfg = wb_config_save_paths(scan_dirs, output_dirs)
            if not ok:
                return self._json({"ok": False, "message": msg}, 400)
            clean_ops.scan_datasets(cfg, force=True)
            return self._json({"ok": True, "message": msg})
        if route == "review_done":
            res = clean_ops.mark_review_done(body.get("source", ""))
            return self._json(res, 200 if res.get("ok") else 400)
        if route == "set_task":
            res = clean_ops.set_task_prompt(body.get("source", ""),
                                            body.get("task", ""),
                                            body.get("output_name", ""),
                                            body.get("output_dir", ""))
            return self._json(res, 200 if res.get("ok") else 400)
        if route == "run":
            params = {
                "source": body.get("source", ""),
                "output_name": body.get("output_name", ""),
                "output_dir": body.get("output_dir", ""),
                "keep_file": body.get("keep_file", ""),
                "task_text": body.get("task_text", ""),
                "output_format": body.get("output_format", "lerobot_v3"),
                "seed": body.get("seed"),
                "eval_fraction": body.get("eval_fraction"),
                "decode_block": body.get("decode_block"),
                "expected_episodes": body.get("expected_episodes"),
                "expected_frames": body.get("expected_frames"),
                "decode_samples": body.get("decode_samples"),
            }
            ok, msg = clean_ops.JOB.start(body.get("step", ""), params)
            return self._json({"ok": ok, "message": msg}, 200 if ok else 400)
        if route == "stop":
            ok, msg = clean_ops.JOB.stop()
            return self._json({"ok": ok, "message": msg})
        return self._send(404, b"not found", "text/plain")

    def do_POST(self):
        path = urlparse(self.path).path
        n = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(n) if n else b"{}"
        try:
            body = json.loads(raw.decode("utf-8") or "{}")
        except Exception:
            return self._json({"error": "bad json"}, 400)
        if path == "/api/decision":
            ep = str(int(body.get("episode", -1)))
            d = body.get("decision")
            if d not in ("keep", "drop", "unsure"):
                return self._json({"error": "bad decision"}, 400)
            dec = load_decisions()
            rec = {"decision": d, "reason": body.get("reason", "")}
            if dec.get(ep, {}).get("decision") == d:
                dec.pop(ep, None)
            else:
                dec[ep] = rec
            save_decisions(dec)
            return self._json({"ok": True, "decisions": dec})
        if path == "/api/decisions_bulk":
            dec = load_decisions()
            for k, v in (body.get("decisions") or {}).items():
                dec[str(k)] = {"decision": v, "reason": (dec.get(str(k)) or {}).get("reason", "")}
            save_decisions(dec)
            return self._json({"ok": True, "decisions": dec})
        if path == "/api/reset":
            save_decisions({})
            return self._json({"ok": True, "decisions": {}})
        if path == "/api/select_dataset":
            return self._json(_select_dataset(body.get("dataset", "")))
        if path == "/api/build_assets":
            name = body.get("dataset") or STATE.get("dataset") or ""
            ok, msg = review_ops.build_assets(name)
            return self._json({"ok": ok, "message": msg},
                              200 if ok else 400)
        if path.startswith("/api/clean/"):
            return self._clean_post(path[len("/api/clean/"):], body)
        if path == "/api/rebuild":
            return self._json(run_rebuild(body.get("output_name"), body.get("output_dir")))
        if path == "/api/launch_viz":
            return self._json(launch_viz(int(body.get("episode", 0))))
        if path == "/api/pregen_clips":
            threading.Thread(
                target=pregenerate_clips, args=(range(n_episodes()), ["observation.images.forward",
                                                                   "observation.images.wrist_left",
                                                                   "observation.images.wrist_right"]),
                daemon=True,
            ).start()
            return self._json({"status": "started"})
        return self._send(404, b"not found", "text/plain")


def _select_dataset(name: str) -> dict:
    """Rebind to another dataset (per-dataset review dir / prov / decisions)."""
    global CLEAN, CLIPS, REVIEW, PROV, DECISIONS
    if not name:
        return {"ok": False, "message": "缺少 dataset 参数"}
    cfg = _cfg()
    try:
        r = review_ops.resolve(name, cfg)
    except Exception as exc:
        return {"ok": False, "message": str(exc)}
    CLEAN = r["data_root"]
    REVIEW = r["review"]
    CLIPS = r["clips"]
    PROV = r["prov"]
    DECISIONS = r["decisions"]
    STATE["dataset"] = name
    rows = {d["name"]: d for d in review_ops.dataset_rows(cfg)}
    row = rows.get(name) or {}
    started = False
    if not row.get("assets_ready"):
        started, _msg = review_ops.build_assets(name, cfg)
    return {"ok": True, "current": name, "review_dir": str(REVIEW),
            "build_started": started,
            "episodes": r["episodes"], "decisions": str(DECISIONS),
            "assets_ready": bool(row.get("assets_ready")),
            "sheets": row.get("sheets"),
            "message": "switched to " + name}


def main():
    global CLEAN, CLIPS, REVIEW, PROV, DECISIONS
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=None,
                    help="path to workbench JSON config (overrides env/default)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--dataset", default=None,
                    help="initial dataset name from the scan list")
    ap.add_argument("--data-root", type=Path, default=None,
                    help="explicit dataset directory (overrides initial dataset)")
    ap.add_argument("--review-root", type=Path, default=None,
                    help="explicit review assets dir")
    ap.add_argument("--prov", type=Path, default=None,
                    help="explicit split provenance json")
    ap.add_argument("--decisions", type=Path, default=None,
                    help="explicit decisions json")
    a = ap.parse_args()
    if a.config:
        os.environ["CLEAN_WORKBENCH_CONFIG"] = str(a.config.expanduser().resolve())
    cfg = _cfg()
    if a.data_root:
        CLEAN = a.data_root.expanduser().resolve()
        name = CLEAN.name
        if a.review_root:
            REVIEW = a.review_root.expanduser().resolve()
        else:
            try:
                REVIEW = review_ops.review_dir(name, cfg)
            except Exception:
                REVIEW = Path(cfg["state_root"]) / "reviews" / name
        CLIPS = REVIEW / "clips"
        PROV = (a.prov.expanduser().resolve() if a.prov
                else review_ops.prov_path(name, cfg))
        DECISIONS = (a.decisions.expanduser().resolve() if a.decisions
                     else review_ops.decisions_path(name, cfg))
        REVIEW.mkdir(parents=True, exist_ok=True)
        DECISIONS.parent.mkdir(parents=True, exist_ok=True)
        STATE["dataset"] = name
    else:
        name = a.dataset
        if not name:
            try:
                ds = clean_ops.scan_datasets(cfg, force=False)
            except Exception as exc:
                print(f"initial scan failed: {exc}", flush=True)
                ds = []
            if ds:
                name = ds[0]["name"]
        if name:
            print(_select_dataset(name).get("message"), flush=True)
    srv = ThreadingHTTPServer((a.host, a.port), Handler)
    print(f"Data-clean workbench on http://{a.host}:{a.port}  (/clean)", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
