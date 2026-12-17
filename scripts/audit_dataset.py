#!/usr/bin/env python3
"""Read-only audit for an existing LeRobot v3 dataset.

This script never writes below --root. It writes one JSON report to --output.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import av
import numpy as np
import pyarrow.dataset as pads


META_COLUMNS = {
    "timestamp",
    "frame_index",
    "episode_index",
    "index",
    "task_index",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timestamp-tolerance-s", type=float, default=0.02)
    return parser.parse_args()


def read_parquet_tree(path: Path):
    files = sorted(path.rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet files under {path}")
    return pads.dataset([str(p) for p in files], format="parquet").to_table()


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    output = args.output.resolve()
    if output == root or root in output.parents:
        raise ValueError("--output must be outside the raw dataset directory")

    info = json.loads((root / "meta" / "info.json").read_text(encoding="utf-8"))
    data = read_parquet_tree(root / "data").to_pydict()
    episodes = read_parquet_tree(root / "meta" / "episodes").to_pydict()

    frame_count = len(data["episode_index"])
    data_episode_ids = sorted({int(v) for v in data["episode_index"]})
    meta_episode_ids = sorted(int(v) for v in episodes["episode_index"])
    episode_lengths = Counter(int(v) for v in data["episode_index"])

    qc_dir = root / "qc_timing"
    qc_lengths: dict[int, int] = {}
    if qc_dir.exists():
        for path in sorted(qc_dir.glob("episode_*.json")):
            payload = json.loads(path.read_text(encoding="utf-8"))
            qc_lengths[int(payload["episode_index"])] = len(payload.get("frames", []))

    episode_checks: dict[str, dict] = {}
    finite_ok = True
    timing_ok = True
    contiguous_ok = True
    action_key = "action"
    state_key = "observation.state"

    for ep_id in data_episode_ids:
        positions = [i for i, v in enumerate(data["episode_index"]) if int(v) == ep_id]
        frame_indices = np.asarray([data["frame_index"][i] for i in positions], dtype=np.int64)
        timestamps = np.asarray([data["timestamp"][i] for i in positions], dtype=np.float64)
        expected = np.arange(len(positions), dtype=np.int64)
        ep_contiguous = bool(np.array_equal(frame_indices, expected))
        diffs = np.diff(timestamps)
        ep_timing = bool(
            len(diffs) == 0
            or np.all(np.abs(diffs - 1.0 / float(info["fps"])) <= args.timestamp_tolerance_s)
        )
        action = np.asarray([data[action_key][i] for i in positions], dtype=np.float32)
        state = np.asarray([data[state_key][i] for i in positions], dtype=np.float32)
        ep_finite = bool(np.isfinite(action).all() and np.isfinite(state).all())

        contiguous_ok &= ep_contiguous
        timing_ok &= ep_timing
        finite_ok &= ep_finite
        episode_checks[str(ep_id)] = {
            "frames": len(positions),
            "frame_index_contiguous": ep_contiguous,
            "timestamp_monotonic": bool(len(diffs) == 0 or np.all(diffs > 0)),
            "timestamp_step_ok": ep_timing,
            "finite_action_state": ep_finite,
            "qc_frames": qc_lengths.get(ep_id),
        }

    video_summary: dict[str, list[dict]] = {}
    video_keys = [k for k, v in info["features"].items() if v.get("dtype") == "video"]
    for key in video_keys:
        rows: list[dict] = []
        for path in sorted((root / "videos" / key).rglob("*.mp4")):
            with av.open(str(path)) as container:
                stream = container.streams.video[0]
                rows.append(
                    {
                        "path": str(path.relative_to(root)),
                        "codec": stream.codec_context.name,
                        "width": stream.width,
                        "height": stream.height,
                        "average_rate": float(stream.average_rate) if stream.average_rate else None,
                        "declared_frames": int(stream.frames),
                    }
                )
        video_summary[key] = rows

    expected_ids = set(range(int(info["total_episodes"])))
    data_ids = set(data_episode_ids)
    meta_ids = set(meta_episode_ids)
    metadata_lengths = {
        int(ep): int(length) for ep, length in zip(episodes["episode_index"], episodes["length"], strict=True)
    }
    length_mismatches = {
        str(ep): {"data": episode_lengths[ep], "meta": metadata_lengths.get(ep)}
        for ep in data_episode_ids
        if episode_lengths[ep] != metadata_lengths.get(ep)
    }

    report = {
        "root": str(root),
        "read_only": True,
        "info": {
            "codebase_version": info.get("codebase_version"),
            "fps": info.get("fps"),
            "robot_type": info.get("robot_type"),
            "total_episodes": info.get("total_episodes"),
            "total_frames": info.get("total_frames"),
            "total_tasks": info.get("total_tasks"),
            "features": info.get("features"),
        },
        "actual": {
            "data_frames": frame_count,
            "data_episodes": len(data_episode_ids),
            "meta_episode_rows": len(meta_episode_ids),
            "qc_episode_files": len(qc_lengths),
            "qc_total_frames": sum(qc_lengths.values()),
            "data_episode_ids": data_episode_ids,
            "missing_from_data": sorted(expected_ids - data_ids),
            "missing_from_meta": sorted(expected_ids - meta_ids),
            "extra_in_data": sorted(data_ids - expected_ids),
            "extra_in_meta": sorted(meta_ids - expected_ids),
        },
        "checks": {
            "info_matches_data_frames": int(info["total_frames"]) == frame_count,
            "info_matches_data_episodes": int(info["total_episodes"]) == len(data_episode_ids),
            "data_and_meta_episode_ids_match": data_ids == meta_ids,
            "episode_length_mismatches": length_mismatches,
            "all_frame_indices_contiguous": contiguous_ok,
            "all_timestamps_within_tolerance": timing_ok,
            "all_action_state_finite": finite_ok,
            "action_state_dimension": {
                "action": len(info["features"][action_key]["names"]),
                "state": len(info["features"][state_key]["names"]),
            },
            "last_three_action_dims_all_zero": bool(
                np.allclose(np.asarray(data[action_key], dtype=np.float32)[:, -3:], 0.0)
            ),
        },
        "episode_checks": episode_checks,
        "videos": video_summary,
        "summary": {
            "hard_fail": not (
                int(info["total_frames"]) == frame_count
                and int(info["total_episodes"]) == len(data_episode_ids)
                and data_ids == meta_ids
                and not length_mismatches
                and contiguous_ok
                and timing_ok
                and finite_ok
            ),
            "reason": "Metadata/data mismatch requires a clean rebuilt copy before training.",
        },
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
