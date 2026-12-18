#!/usr/bin/env python3
"""Rebuild a clean LeRobot v3 dataset without modifying the raw source.

The source may have stale top-level metadata. This script trusts only episode
IDs that exist in both data parquet and meta/episodes parquet, decodes their
declared video windows, and writes a new dataset through LeRobotDataset.create.

Review the generated split plan and --keep-file before running a large rebuild.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.dataset as pads

from lerobot.datasets import LeRobotDataset
from lerobot.datasets.video_utils import decode_video_frames


AUTOMATIC_KEYS = {"timestamp", "frame_index", "episode_index", "index", "task_index"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repo-id", default=None, help="Defaults to local/<output directory name>")
    parser.add_argument("--keep-file", type=Path, default=None)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--eval-fraction", type=float, default=0.10)
    parser.add_argument("--decode-block", type=int, default=64)
    parser.add_argument("--tolerance-s", type=float, default=0.015)
    parser.add_argument("--task-text", default=None,
                        help="Optional replacement task prompt for the whole dataset")
    parser.add_argument("--format", choices=("lerobot_v3", "openpi_v21"), default="lerobot_v3",
                        help="Final output format; openpi_v21 converts after rebuilding v3")
    return parser.parse_args()


def read_tree(path: Path):
    files = sorted(path.rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet files under {path}")
    return pads.dataset([str(p) for p in files], format="parquet").to_table()


def _declared_dtype(feature: dict) -> str:
    """Return the dtype string declared for a feature in info.json.

    LeRobot v3 may store it either as a plain string or as a dict with a "dtype" key.
    """
    dtype = feature.get("dtype", "float32")
    if isinstance(dtype, dict):
        dtype = dtype.get("dtype", "float32")
    return dtype


def main() -> None:
    args = parse_args()
    source = args.source.resolve()
    output = args.output.resolve()
    manifest_path = args.manifest.resolve()
    if source == output or source in output.parents or output in source.parents:
        raise ValueError("Source and output must be separate, non-nested directories")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output}")
    if os.name == "nt":
        try:
            str(output).encode("ascii")
        except UnicodeEncodeError as exc:
            raise ValueError("On Windows, use an ASCII-only --output path; FFmpeg cannot reliably concatenate media under non-ASCII paths.") from exc
    if not 0.0 < args.eval_fraction < 1.0:
        raise ValueError("--eval-fraction must be in (0, 1)")
    repo_id = args.repo_id or f"local/{output.name}"
    task_override = None
    if args.task_text is not None:
        task_override = str(args.task_text).strip()
        if not task_override:
            raise ValueError("--task-text cannot be empty")
        if len(task_override) > 120:
            raise ValueError("--task-text exceeds 120 characters")
        if any(not (32 <= ord(c) <= 126) for c in task_override):
            raise ValueError("--task-text must contain ASCII visible characters only")

    stage = None
    work_output = output
    if args.format == "openpi_v21":
        stage = output.parent / f".{output.name}.v3_stage"
        if stage.exists():
            raise FileExistsError(f"Refusing to overwrite existing staging dir: {stage}")
        work_output = stage

    info = json.loads((source / "meta" / "info.json").read_text(encoding="utf-8"))
    data_table = read_tree(source / "data")
    episode_table = read_tree(source / "meta" / "episodes")
    data_rows = data_table.to_pylist()
    episode_rows = {int(r["episode_index"]): r for r in episode_table.to_pylist()}

    # 兜底用的任务文本：优先读 meta/tasks.parquet，其次 info.json 的 task 字段。
    # 以前这里写死了一句具体任务名，换个数据集就会把错误指令写进新数据集。
    default_task = "task"
    tasks_path = source / "meta" / "tasks.parquet"
    if tasks_path.exists():
        try:
            import pyarrow.parquet as pq
            tt = pq.read_table(tasks_path)
            if "task" in tt.column_names and tt.num_rows:
                default_task = str(tt.column("task")[0].as_py())
        except Exception:
            pass
    if default_task == "task":
        default_task = str(info.get("task") or "task")

    grouped: dict[int, list[dict]] = defaultdict(list)
    for row in data_rows:
        grouped[int(row["episode_index"])].append(row)
    for rows in grouped.values():
        rows.sort(key=lambda r: int(r["frame_index"]))

    present = sorted(set(grouped) & set(episode_rows))
    if args.keep_file is not None:
        requested = {
            int(line.strip())
            for line in args.keep_file.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        }
        unknown = sorted(requested - set(present))
        if unknown:
            raise ValueError(f"--keep-file contains unavailable episode IDs: {unknown}")
        present = sorted(requested)
    if len(present) < 2:
        raise ValueError("Need at least two episodes after filtering")

    for ep in present:
        rows = grouped[ep]
        declared = int(episode_rows[ep]["length"])
        if len(rows) != declared:
            raise ValueError(f"Episode {ep}: parquet rows={len(rows)} meta length={declared}")
        expected = list(range(len(rows)))
        actual = [int(r["frame_index"]) for r in rows]
        if actual != expected:
            raise ValueError(f"Episode {ep}: frame_index is not contiguous from zero")
        for key in ("action", "observation.state"):
            values = np.asarray([r[key] for r in rows], dtype=np.float32)
            if not np.isfinite(values).all():
                raise ValueError(f"Episode {ep}: non-finite values in {key}")

    rng = np.random.default_rng(args.seed)
    shuffled = np.asarray(present, dtype=np.int64)
    rng.shuffle(shuffled)
    n_eval = math.ceil(len(shuffled) * args.eval_fraction)
    train_old = [int(v) for v in shuffled[:-n_eval]]
    eval_old = [int(v) for v in shuffled[-n_eval:]]
    ordered_old = train_old + eval_old

    episode_tasks: dict[int, str] = {}
    for old_ep in ordered_old:
        task_values = episode_rows[old_ep].get("tasks") or [default_task]
        episode_tasks[old_ep] = task_override or str(task_values[0])
    effective_task = ""
    if args.format == "openpi_v21":
        unique_tasks = sorted(set(episode_tasks.values()))
        if len(unique_tasks) != 1:
            raise ValueError(
                "OpenPI-compatible conversion needs exactly one task prompt; "
                f"found {len(unique_tasks)}. Provide --task-text to unify them."
            )
        effective_task = unique_tasks[0]

    features = {k: v for k, v in info["features"].items() if k not in AUTOMATIC_KEYS}
    video_keys = [k for k, v in features.items() if v.get("dtype") == "video"]
    non_video_keys = [k for k, v in features.items() if v.get("dtype") not in {"video", "image"}]

    dataset = LeRobotDataset.create(
        repo_id=repo_id,
        root=work_output,
        fps=int(info["fps"]),
        features=features,
        robot_type=info.get("robot_type"),
        use_videos=True,
        tolerance_s=args.tolerance_s,
        image_writer_threads=4,
        batch_encoding_size=1,
        metadata_buffer_size=10,
    )

    mapping: list[dict] = []
    try:
        for new_ep, old_ep in enumerate(ordered_old):
            rows = grouped[old_ep]
            ep_meta = episode_rows[old_ep]
            task = episode_tasks[old_ep]
            mapping.append(
                {
                    "old_episode_index": old_ep,
                    "new_episode_index": new_ep,
                    "split": "train" if old_ep in set(train_old) else "eval",
                    "frames": len(rows),
                    "task": task,
                }
            )

            for start in range(0, len(rows), args.decode_block):
                block = rows[start : start + args.decode_block]
                relative_ts = [float(row["timestamp"]) for row in block]
                decoded: dict[str, np.ndarray] = {}
                for key in video_keys:
                    chunk = int(ep_meta[f"videos/{key}/chunk_index"])
                    file_index = int(ep_meta[f"videos/{key}/file_index"])
                    video_path = source / info["video_path"].format(
                        video_key=key,
                        chunk_index=chunk,
                        file_index=file_index,
                    )
                    from_ts = float(ep_meta[f"videos/{key}/from_timestamp"])
                    query_ts = [from_ts + ts for ts in relative_ts]
                    frames = decode_video_frames(
                        video_path,
                        query_ts,
                        tolerance_s=args.tolerance_s,
                        backend="pyav",
                        return_uint8=True,
                    )
                    decoded[key] = frames.permute(0, 2, 3, 1).cpu().numpy()

                for offset, row in enumerate(block):
                    # Rows come back from pyarrow as Python lists, so np.asarray would
                    # infer float64 and LeRobot's validate_frame would reject them
                    # against the float32 features declared in info.json. Cast to the
                    # declared dtype instead of letting numpy guess.
                    frame = {
                        key: np.asarray(row[key], dtype=np.dtype(_declared_dtype(features[key])))
                        for key in non_video_keys
                    }
                    frame.update({key: decoded[key][offset] for key in video_keys})
                    frame["task"] = task
                    dataset.add_frame(frame)
            dataset.save_episode(parallel_encoding=True)
    finally:
        dataset.finalize()

    if args.format == "openpi_v21":
        converter = Path(__file__).with_name("convert_lerobot_v3_to_openpi_v21.py")
        if not converter.exists():
            raise FileNotFoundError(f"Missing converter script: {converter}")
        cmd = [
            sys.executable, str(converter),
            "--source", str(work_output),
            "--output", str(output),
        ]
        if effective_task:
            cmd += ["--task", effective_task]
        try:
            subprocess.run(cmd, check=True)
        except Exception:
            print(f"OpenPI conversion failed; rebuilt v3 staging kept for diagnosis: {work_output}",
                  flush=True)
            raise
        shutil.rmtree(work_output, ignore_errors=True)

    manifest = {
        "source": str(source),
        "output": str(output),
        "repo_id": repo_id,
        "seed": args.seed,
        "eval_fraction": args.eval_fraction,
        "train_count": len(train_old),
        "eval_count": len(eval_old),
        "mapping": mapping,
        "format": args.format,
        "task_override": task_override,
        "effective_task": effective_task or None,
        "note": "Eval episodes are intentionally written last so LeRobot eval_split=0.1 selects them.",
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote clean dataset: {output}")
    print(f"Wrote split/provenance manifest: {manifest_path}")


if __name__ == "__main__":
    main()
