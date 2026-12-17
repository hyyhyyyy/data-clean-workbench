#!/usr/bin/env python3
"""Generic QC signals + contact sheets for any LeRobot v3 dataset.

Produces the artefacts the review gallery expects, without assuming a particular
robot, task, camera set or episode count:

    <review>/semantic_qc.csv        episode_index(=new id), length_frames,
                                    duration_s, action stats, flags
    <review>/semantic_qc.json       the same records, nested
    <review>/episodes/episode_XXXXXX.png   start/middle/end x up to 3 cameras

Signals are deliberately objective only (duration outlier, action jump, long
stall).  They rank episodes for human review; they never decide whether a task
succeeded.  Nothing is written into the source dataset.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import shutil
import time
from pathlib import Path

import av
import numpy as np
import pyarrow.dataset as pads
from PIL import Image, ImageDraw

POSITIONS = ("start", "middle", "end")
FRACTIONS = (0.02, 0.5, 0.98)
THUMB = (320, 240)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True, help="LeRobot v3 dataset root")
    p.add_argument("--review", type=Path, required=True, help="Output dir (gallery review dir)")
    p.add_argument("--manifest", type=Path, required=True, help="split_provenance json (new<->old ids)")
    p.add_argument("--build-ui", type=Path, default=None, help="build_review_ui.py to render index.html")
    p.add_argument("--max-cameras", type=int, default=3)
    p.add_argument("--no-sheets", action="store_true", help="Skip contact sheets (CSV only)")
    p.add_argument("--stall-eps", type=float, default=1e-3)
    p.add_argument("--stall-seconds", type=float, default=3.0)
    return p.parse_args()


def read_table(path: Path):
    files = sorted(path.rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet files under {path}")
    return pads.dataset([str(f) for f in files], format="parquet").to_table()


def upper_outlier(values: list[float]) -> float | None:
    finite = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=np.float64)
    if len(finite) < 4:
        return None
    q1, q3 = np.quantile(finite, [0.25, 0.75])
    return float(q3 + 3.0 * (q3 - q1))


def longest_run(mask: np.ndarray) -> int:
    best = cur = 0
    for v in mask:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return best


def frame_at(container: av.container.InputContainer, target: float) -> np.ndarray:
    """取 target 秒附近的帧；只用一个解码生成器。

    以前写 `next(decode())` 再 `for ... in decode()` 会同时存在两个生成器，
    demuxer 状态被打乱；而 0.98 位置的取帧本来就容易解码到分片末尾，
    PyAV 对 AVERROR_EOF 抛 EOFError（Errno 541478725），表现为「坏文件」。
    这里改为单次迭代 + 容忍 EOF：解到哪算哪，用最后一帧兜底。
    """
    stream = container.streams.video[0]
    container.seek(int(target / float(stream.time_base)), stream=stream,
                   backward=True, any_frame=False)
    last = None
    try:
        for cand in container.decode(stream):
            last = cand
            if cand.time is None or float(cand.time) >= target:
                break
    except EOFError:
        # 目标点落在分片尾部，解码器走到文件末尾：保留已解出的最后一帧
        if last is None:
            raise
    if last is None:
        raise EOFError("no frame decoded")
    return last.to_ndarray(format="rgb24")


def sample_sheet(root: Path, info: dict, ep_meta: dict, cameras: list[str]) -> dict[str, list[np.ndarray]] | None:
    """Return {camera: [start, middle, end]} or None when the dataset has no videos."""
    out: dict[str, list[np.ndarray]] = {}
    for cam in cameras:
        try:
            path = root / info["video_path"].format(
                video_key=cam,
                chunk_index=int(ep_meta[f"videos/{cam}/chunk_index"]),
                file_index=int(ep_meta[f"videos/{cam}/file_index"]),
            )
            start = float(ep_meta[f"videos/{cam}/from_timestamp"])
            end = float(ep_meta[f"videos/{cam}/to_timestamp"])
        except (KeyError, ValueError):
            continue
        span = max(0.0, end - start)
        frames: list[np.ndarray] = []
        try:
            with av.open(str(path)) as container:
                for frac in FRACTIONS:
                    frames.append(frame_at(container, start + frac * span))
        except Exception as exc:  # corrupt shard / seek refused
            print(f"    ! {path.name} {cam}: {type(exc).__name__}: {exc}", flush=True)
            continue
        out[cam] = frames
    return out or None


def compose(frames_by_cam: dict[str, list[np.ndarray]], cameras: list[str],
            path: Path, title: str) -> None:
    cols = [c for c in cameras if c in frames_by_cam]
    if not cols:
        return
    thumbs = []
    for cam in cols:
        col = []
        for img in frames_by_cam[cam]:
            im = Image.fromarray(img)
            im.thumbnail(THUMB)
            col.append(im.copy())
        thumbs.append(col)
    w, h = thumbs[0][0].size
    pad, label_h = 6, 16
    canvas = Image.new("RGB", (len(cols) * (w + pad) + pad,
                               3 * (h + pad + label_h) + pad + label_h), (18, 18, 20))
    draw = ImageDraw.Draw(canvas)
    for ci, cam in enumerate(cols):
        x = pad + ci * (w + pad)
        draw.text((x, 3), cam.split(".")[-1], fill=(230, 230, 230))
        for ri, row in enumerate(POSITIONS):
            y = pad + label_h + ri * (h + pad + label_h)
            canvas.paste(thumbs[ci][ri], (x, y))
            draw.text((x + 4, y + h + 1), row, fill=(160, 160, 160))
    draw.text((pad, 3 + label_h + 3 * (h + pad + label_h) - 4), title[:110], fill=(200, 200, 120))
    canvas.save(path, optimize=True)


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    review = args.review.resolve()
    if review == root or root in review.parents:
        raise SystemExit("--review must be outside the source dataset")
    info = json.loads((root / "meta" / "info.json").read_text(encoding="utf-8"))
    fps = float(info["fps"])
    feats = info.get("features") or {}
    cameras = [k for k, v in feats.items()
               if v.get("dtype") == "video"][: args.max_cameras]

    # new id (gallery/decision key) <- old id, from the provenance mapping
    prov = json.loads(args.manifest.read_text(encoding="utf-8"))
    nid_of = {int(m["old_episode_index"]): int(m["new_episode_index"]) for m in prov["mapping"]}
    if not nid_of:
        raise SystemExit("provenance mapping is empty")

    data = read_table(root / "data").to_pylist()
    ep_rows = {int(r["episode_index"]): r for r in
               read_table(root / "meta" / "episodes").to_pylist()}

    grouped: dict[int, list[dict]] = {}
    for row in data:
        grouped.setdefault(int(row["episode_index"]), []).append(row)

    unmapped = [ep for ep in grouped if ep not in nid_of]
    if unmapped:
        print(f"! provenance 只覆盖 {len(grouped) - len(unmapped)}/{len(grouped)} 集，"
              f"其余 {len(unmapped)} 集按恒等映射（new=old，复核页 split=未划分）", flush=True)

    rows: list[dict] = []
    for ep in sorted(grouped):
        nid = nid_of.get(ep, ep)
        frames_rows = sorted(grouped[ep], key=lambda r: int(r["frame_index"]))
        n = len(frames_rows)
        rec = {
            "episode_index": nid,
            "old_episode_index": ep,
            "length_frames": n,
            "duration_s": round(n / fps, 4),
            "action_step_median": None,
            "action_step_max": None,
            "longest_stall_s": None,
            "flags": "",
            "n_flags": 0,
        }
        if frames_rows and "action" in frames_rows[0]:
            act = np.asarray([r["action"] for r in frames_rows], dtype=np.float32)
            if len(act) > 1 and np.isfinite(act).all():
                steps = np.linalg.norm(
                    np.diff(act, axis=0).reshape(len(act) - 1, -1), axis=1)
                rec["action_step_median"] = round(float(np.median(steps)), 6)
                rec["action_step_max"] = round(float(np.max(steps)), 6)
                rec["longest_stall_s"] = round(longest_run(steps <= args.stall_eps) / fps, 4)
        rows.append(rec)

    dur_limit = upper_outlier([r["duration_s"] for r in rows])
    step_limit = upper_outlier([r["action_step_max"] for r in rows])
    for rec in rows:
        flags = []
        if dur_limit is not None and rec["duration_s"] > dur_limit:
            flags.append(f"DURATION_OUTLIER({rec['duration_s']:.1f}s>{dur_limit:.1f}s)")
        if step_limit is not None and rec["action_step_max"] is not None \
                and rec["action_step_max"] > step_limit:
            flags.append(f"ACTION_JUMP({rec['action_step_max']:.2f}>{step_limit:.2f})")
        if rec["longest_stall_s"] is not None and rec["longest_stall_s"] >= args.stall_seconds:
            flags.append(f"LONG_STALL({rec['longest_stall_s']:.1f}s)")
        rec["flags"] = ";".join(flags)
        rec["n_flags"] = len(flags)

    review.mkdir(parents=True, exist_ok=True)
    # 旧版专用 QC 列（grip_/arm_step 等）被通用 QC 重跑时先备份；
    # 通用版自己生成的 CSV 属可重算产物，不重复备份。
    old_csv = review / "semantic_qc.csv"
    if old_csv.exists():
        head = old_csv.open(encoding="utf-8").readline()
        if "grip_" in head or "arm_step" in head:
            stamp = time.strftime("%Y%m%d_%H%M%S")
            backup = review / f"semantic_qc.legacy_{stamp}.csv"
            shutil.copy2(old_csv, backup)
            print(f"Backup: 原有专用 QC -> {backup.name}", flush=True)
    fields = ["episode_index", "old_episode_index", "length_frames", "duration_s",
              "action_step_median", "action_step_max", "longest_stall_s", "flags", "n_flags"]
    with (review / "semantic_qc.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    (review / "semantic_qc.json").write_text(
        json.dumps({"root": str(root), "fps": fps,
                    "limits": {"duration_s": dur_limit, "action_step": step_limit},
                    "episodes": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"QC: {len(rows)} episodes -> {review / 'semantic_qc.csv'}", flush=True)

    flagged = sum(1 for r in rows if r["n_flags"])
    print(f"QC: {flagged} episodes carry at least one flag", flush=True)

    if not args.no_sheets and cameras:
        sheets = review / "episodes"
        sheets.mkdir(exist_ok=True)
        for i, rec in enumerate(rows, 1):
            ep = rec["old_episode_index"]
            meta = ep_rows.get(ep)
            if meta is None:
                continue
            got = sample_sheet(root, info, meta, cameras)
            if got is None:
                continue
            title = (f"new_ep {rec['episode_index']} | {rec['length_frames']}f | "
                     f"{rec['flags'] or 'no objective flags'}")
            compose(got, cameras, sheets / f"episode_{rec['episode_index']:06d}.png", title)
            if i % 20 == 0:
                print(f"  sheets {i}/{len(rows)}", flush=True)
        print(f"Sheets: {len(list(sheets.glob('*.png')))} written", flush=True)

    if args.build_ui and args.build_ui.exists():
        import subprocess
        import sys
        cmd = [sys.executable, str(args.build_ui),
               "--review", str(review), "--manifest", str(args.manifest),
               "--out", str(review / "index.html"),
               "--dataset", root.name]
        print("UI: " + " ".join(cmd), flush=True)
        raise SystemExit(subprocess.call(cmd))
    print("Done.", flush=True)


if __name__ == "__main__":
    main()
