#!/usr/bin/env python3
"""Lightweight hard verification for the OpenPI-compatible LeRobot v2.0 view.

This verifier does not require LeRobot.  It checks metadata, per-episode
parquet files, numeric/timing integrity, and (on a sample) video decoding.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq


REQUIRED_COLUMNS = [
    "observation.state", "action", "episode_index", "frame_index",
    "timestamp", "index", "task_index",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--expected-episodes", type=int, default=None)
    parser.add_argument("--expected-frames", type=int, default=None)
    parser.add_argument("--decode-samples", type=int, default=32)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--timestamp-tolerance-s", type=float, default=0.02)
    return parser.parse_args()


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rows.append(json.loads(line))
    return rows


def decode_video_frames(path: Path) -> tuple[int, tuple[int, ...]]:
    count = 0
    first_shape: tuple[int, ...] = ()
    with av.open(str(path)) as container:
        for frame in container.decode(video=0):
            if count == 0:
                first_shape = tuple(frame.to_ndarray(format="rgb24").shape)
            count += 1
    return count, first_shape


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    info_path = root / "meta" / "info.json"
    if not info_path.exists():
        raise FileNotFoundError(f"Missing {info_path}")
    info = json.loads(info_path.read_text(encoding="utf-8"))
    checks: dict[str, bool] = {}

    version = str(info.get("codebase_version") or "")
    checks["codebase_version_v2"] = version.startswith("v2")
    expected_episodes = (args.expected_episodes if args.expected_episodes is not None
                         else int(info.get("total_episodes") or 0))
    expected_frames = (args.expected_frames if args.expected_frames is not None
                       else int(info.get("total_frames") or 0))
    checks["info_total_episodes"] = int(info.get("total_episodes") or 0) == expected_episodes
    checks["info_total_frames"] = int(info.get("total_frames") or 0) == expected_frames
    checks["expected_episodes_positive"] = expected_episodes > 0
    checks["expected_frames_positive"] = expected_frames > 0

    tasks = load_jsonl(root / "meta" / "tasks.jsonl")
    checks["tasks_jsonl_nonempty"] = bool(tasks)
    task_texts = {str(t.get("task", "")) for t in tasks if str(t.get("task", "")).strip()}
    checks["tasks_single_text"] = len(task_texts) == 1

    episodes = load_jsonl(root / "meta" / "episodes.jsonl")
    checks["episodes_jsonl_count"] = len(episodes) == expected_episodes
    ep_ids = [int(e.get("episode_index", -1)) for e in episodes]
    checks["episodes_jsonl_contiguous"] = ep_ids == list(range(expected_episodes))
    ep_lengths = {int(e["episode_index"]): int(e["length"]) for e in episodes
                  if "episode_index" in e and "length" in e}
    checks["episodes_length_sum"] = sum(ep_lengths.values()) == expected_frames
    checks["episodes_tasks_match"] = bool(task_texts) and all(
        bool(set(t.get("tasks") or []) & task_texts) for t in episodes
    )

    features = info.get("features") or {}
    video_keys = sorted(
        k for k, v in features.items()
        if isinstance(v, dict) and v.get("dtype") == "video"
    )
    data_template = info.get("data_path") or "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
    video_template = info.get("video_path") or "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
    chunks_size = int(info.get("chunks_size") or 1000)
    fps = float(info.get("fps") or 0)

    actual_frames = 0
    per_episode: dict[str, dict] = {}
    all_ok = True
    for ep in range(expected_episodes):
        data_path = root / data_template.format(
            episode_chunk=ep // chunks_size,
            episode_index=ep,
        )
        if not data_path.exists():
            checks[f"episode_{ep}_parquet_exists"] = False
            all_ok = False
            continue
        table = pq.read_table(data_path)
        names = set(table.column_names)
        missing = [c for c in REQUIRED_COLUMNS if c not in names]
        n = table.num_rows
        actual_frames += n
        cols = {name: table.column(name).to_pylist() for name in table.column_names}
        frame_indices = np.asarray(cols["frame_index"], dtype=np.int64)
        timestamps = np.asarray(cols["timestamp"], dtype=np.float64)
        episode_indices = np.asarray(cols["episode_index"], dtype=np.int64)
        global_indices = np.asarray(cols["index"], dtype=np.int64)
        action = np.asarray(cols["action"], dtype=np.float32)
        state = np.asarray(cols["observation.state"], dtype=np.float32)
        task_indices = np.asarray(cols["task_index"], dtype=np.int64)
        contiguous = bool(np.array_equal(frame_indices, np.arange(n)))
        ep_match = bool(np.all(episode_indices == ep))
        timestep_ok = True
        if n > 1 and fps > 0:
            diffs = np.diff(timestamps)
            timestep_ok = bool(np.all(np.abs(diffs - 1.0 / fps) <= args.timestamp_tolerance_s))
        length_ok = ep_lengths.get(ep) == n
        finite_ok = bool(np.isfinite(action).all() and np.isfinite(state).all())
        done_ok = True
        if "next.done" in cols:
            done = np.asarray(cols["next.done"], dtype=bool)
            expected_done = np.zeros(n, dtype=bool)
            if n:
                expected_done[-1] = True
            done_ok = bool(np.array_equal(done, expected_done))
        task_ok = bool(np.all(task_indices >= 0) and np.all(task_indices < max(1, len(tasks))))
        ep_ok = (not missing and contiguous and ep_match and timestep_ok and length_ok
                 and finite_ok and done_ok and task_ok)
        all_ok &= ep_ok
        per_episode[str(ep)] = {
            "frames": n,
            "missing_columns": missing,
            "frame_index_contiguous": contiguous,
            "episode_index_match": ep_match,
            "timestamp_step_ok": timestep_ok,
            "meta_length_match": length_ok,
            "finite": finite_ok,
            "next_done_ok": done_ok,
            "task_index_ok": task_ok,
            "global_index_start": int(global_indices[0]) if n else None,
        }

    checks["all_episode_parquet_valid"] = all_ok
    checks["actual_total_frames"] = actual_frames == expected_frames

    # Global index must cover 0..N-1 in episode order.
    expected_index = 0
    index_ok = True
    for ep in range(expected_episodes):
        data_path = root / data_template.format(
            episode_chunk=ep // chunks_size,
            episode_index=ep,
        )
        if not data_path.exists():
            index_ok = False
            break
        col = pq.read_table(data_path, columns=["index"]).column("index").to_pylist()
        want = list(range(expected_index, expected_index + len(col)))
        if [int(v) for v in col] != want:
            index_ok = False
            break
        expected_index += len(col)
    checks["global_index_contiguous"] = index_ok

    # Every expected video file must exist; sample up to decode-samples episodes.
    video_exists = True
    for ep in range(expected_episodes):
        for cam in video_keys:
            vpath = root / video_template.format(
                episode_chunk=ep // chunks_size,
                video_key=cam,
                episode_index=ep,
            )
            if not vpath.exists() or vpath.stat().st_size <= 0:
                video_exists = False
                break
        if not video_exists:
            break
    checks["all_video_files_exist"] = video_exists

    rng = np.random.default_rng(args.seed)
    sample_count = min(max(0, args.decode_samples), expected_episodes)
    sampled_eps = sorted(
        {0, expected_episodes - 1, *[int(v) for v in rng.choice(expected_episodes, size=sample_count, replace=False)]}
    ) if expected_episodes > 0 else []
    decoded_samples = []
    decode_ok = True
    for ep in sampled_eps:
        for cam in video_keys:
            vpath = root / video_template.format(
                episode_chunk=ep // chunks_size,
                video_key=cam,
                episode_index=ep,
            )
            try:
                n_frames, shape = decode_video_frames(vpath)
                shape_ok = len(shape) == 3 and shape[2] == 3
                expected_len = ep_lengths.get(ep)
                length_ok = expected_len is None or n_frames == expected_len
                if not (shape_ok and length_ok and n_frames > 0):
                    decode_ok = False
                decoded_samples.append({
                    "episode_index": ep, "camera": cam,
                    "frames": n_frames, "frame_shape": list(shape),
                    "expected_frames": expected_len,
                    "ok": bool(shape_ok and length_ok and n_frames > 0),
                })
            except Exception as exc:
                decode_ok = False
                decoded_samples.append({
                    "episode_index": ep, "camera": cam,
                    "error": f"{type(exc).__name__}: {exc}", "ok": False,
                })
    checks["video_decode_samples"] = decode_ok

    failed = [name for name, ok in checks.items() if not ok]
    report = {
        "root": str(root),
        "format": "openpi_v21",
        "codebase_version": version,
        "checks": checks,
        "failed": failed,
        "per_episode": per_episode,
        "decoded_samples": decoded_samples,
        "pass": not failed,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if failed:
        raise RuntimeError(f"OpenPI compatibility verification failed: {failed}")
    print(json.dumps({"pass": True, "episodes": expected_episodes, "frames": actual_frames}, indent=2))


if __name__ == "__main__":
    main()