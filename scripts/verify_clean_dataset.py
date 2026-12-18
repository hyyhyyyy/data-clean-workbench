#!/usr/bin/env python3
"""Hard-gate verification for a rebuilt LeRobot v3 dataset.

Exit code 0 means the dataset passed structural, numeric, timing, and sampled
video-decode checks. Any exception is a hard failure and training must not start.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pyarrow.dataset as pads

from lerobot.datasets import LeRobotDataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--repo-id", default=None)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--expected-episodes", type=int, default=None)
    parser.add_argument("--expected-frames", type=int, default=None)
    parser.add_argument("--decode-samples", type=int, default=32)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--timestamp-tolerance-s", type=float, default=0.02)
    return parser.parse_args()


def read_tree(path: Path):
    files = sorted(path.rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet files under {path}")
    return pads.dataset([str(p) for p in files], format="parquet").to_table()


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    info = json.loads((root / "meta" / "info.json").read_text(encoding="utf-8"))
    repo_id = args.repo_id or f"local/{root.name}"
    expected_episodes = (args.expected_episodes if args.expected_episodes is not None
                         else int(info["total_episodes"]))
    expected_frames = (args.expected_frames if args.expected_frames is not None
                       else int(info["total_frames"]))
    data = read_tree(root / "data").to_pydict()
    episodes = read_tree(root / "meta" / "episodes").to_pydict()
    n_frames = len(data["episode_index"])
    episode_ids = sorted({int(v) for v in data["episode_index"]})
    meta_ids = sorted(int(v) for v in episodes["episode_index"])
    meta_lengths = {
        int(ep): int(length)
        for ep, length in zip(episodes["episode_index"], episodes["length"], strict=True)
    }

    per_episode_ok = True
    per_episode_details: dict[str, dict] = {}
    for ep in episode_ids:
        positions = [i for i, value in enumerate(data["episode_index"]) if int(value) == ep]
        frame_indices = np.asarray([data["frame_index"][i] for i in positions], dtype=np.int64)
        timestamps = np.asarray([data["timestamp"][i] for i in positions], dtype=np.float64)
        diffs = np.diff(timestamps)
        contiguous = bool(np.array_equal(frame_indices, np.arange(len(positions))))
        timing = bool(
            len(diffs) == 0
            or np.all(
                np.abs(diffs - 1.0 / float(info["fps"]))
                <= args.timestamp_tolerance_s
            )
        )
        length_match = len(positions) == meta_lengths.get(ep)
        per_episode_ok &= contiguous and timing and length_match
        per_episode_details[str(ep)] = {
            "frames": len(positions),
            "frame_index_contiguous": contiguous,
            "timestamp_step_ok": timing,
            "meta_length_match": length_match,
        }

    checks = {
        "info_total_episodes": int(info["total_episodes"]) == expected_episodes,
        "info_total_frames": int(info["total_frames"]) == expected_frames,
        "actual_total_episodes": len(episode_ids) == expected_episodes,
        "actual_total_frames": n_frames == expected_frames,
        "episode_ids_contiguous": episode_ids == list(range(expected_episodes)),
        "meta_ids_match_data": meta_ids == episode_ids,
        "global_index_contiguous": [int(v) for v in data["index"]] == list(range(n_frames)),
        "action_finite": bool(np.isfinite(np.asarray(data["action"], dtype=np.float32)).all()),
        "state_finite": bool(
            np.isfinite(np.asarray(data["observation.state"], dtype=np.float32)).all()
        ),
        "per_episode_index_timing_length": per_episode_ok,
    }
    failed = [name for name, ok in checks.items() if not ok]
    if failed:
        raise RuntimeError(f"Structural verification failed: {failed}")

    # A valid local cache must load without any Hub fallback.
    os.environ["HF_HUB_OFFLINE"] = "1"
    dataset = LeRobotDataset(repo_id=repo_id, root=root)
    if len(dataset) != expected_frames:
        raise RuntimeError(f"LeRobotDataset len={len(dataset)}, expected {expected_frames}")

    rng = np.random.default_rng(args.seed)
    random_indices = rng.choice(len(dataset), size=min(args.decode_samples, len(dataset)), replace=False)
    sample_indices = sorted({0, len(dataset) - 1, *[int(v) for v in random_indices]})
    decoded = []
    video_keys = [k for k, v in info["features"].items() if v.get("dtype") == "video"]
    expected_shapes = {}
    for key in video_keys:
        shape = tuple(info["features"][key].get("shape") or [])
        if len(shape) == 3:
            if shape[0] in (1, 3, 4):
                expected_shapes[key] = shape
            else:
                expected_shapes[key] = (shape[2], shape[0], shape[1])
        else:
            expected_shapes[key] = None
    for idx in sample_indices:
        sample = dataset[idx]
        for key in video_keys:
            image = sample[key]
            want = expected_shapes.get(key)
            if want is not None and tuple(image.shape) != want:
                raise RuntimeError(f"Sample {idx} {key} shape={tuple(image.shape)}, expected {want}")
            if not np.isfinite(image.cpu().numpy()).all():
                raise RuntimeError(f"Sample {idx} {key} contains non-finite values")
        decoded.append(
            {
                "dataset_index": idx,
                "episode_index": int(sample["episode_index"]),
                "frame_index": int(sample["frame_index"]),
                "video_keys": video_keys,
            }
        )

    report = {
        "root": str(root),
        "repo_id": repo_id,
        "checks": checks,
        "per_episode": per_episode_details,
        "decoded_samples": decoded,
        "pass": True,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"pass": True, "decoded_samples": len(decoded)}, indent=2))


if __name__ == "__main__":
    main()
