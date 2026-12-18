#!/usr/bin/env python3
"""Convert a LeRobot v3 dataset to an OpenPI-compatible LeRobot v2.0 layout.

The converter is generic: it detects episodes, video cameras, columns and task
text from the source dataset and never assumes a particular robot or dataset.
The source is opened read-only; the output is written to a hidden partial
directory and renamed into place only after all rows and videos succeed.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as pads
import pyarrow.parquet as pq


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True, help="LeRobot v3 dataset root")
    parser.add_argument("--output", type=Path, required=True, help="OpenPI-compatible output root")
    parser.add_argument("--task", default=None, help="Override task text (default: read from source)")
    return parser.parse_args()


def read_tree(path: Path) -> pa.Table:
    files = sorted(path.rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet files under {path}")
    return pads.dataset([str(p) for p in files], format="parquet").to_table()


def resolve_task(source: Path, info: dict, explicit: str | None) -> str:
    if explicit is not None and str(explicit).strip():
        return str(explicit).strip()
    tasks_path = source / "meta" / "tasks.parquet"
    if tasks_path.exists():
        try:
            table = pq.read_table(tasks_path)
            col = "task" if "task" in table.column_names else table.column_names[0]
            values = [str(v) for v in table.column(col).to_pylist() if str(v).strip()]
            if values:
                unique = sorted(set(values))
                if len(unique) > 1:
                    raise ValueError(
                        "Source has multiple task strings; pass --task to choose one: "
                        + ", ".join(repr(v) for v in unique[:5])
                    )
                return unique[0]
        except (OSError, ValueError, KeyError):
            raise
        except Exception:
            pass
    jsonl_path = source / "meta" / "tasks.jsonl"
    if jsonl_path.exists():
        values = []
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                value = str(json.loads(line).get("task", "")).strip()
            except json.JSONDecodeError:
                continue
            if value:
                values.append(value)
        unique = sorted(set(values))
        if len(unique) > 1:
            raise ValueError(
                "Source has multiple task strings; pass --task to choose one: "
                + ", ".join(repr(v) for v in unique[:5])
            )
        if unique:
            return unique[0]
    task = str(info.get("task") or "task").strip() or "task"
    return task


def video_source_path(source: Path, info: dict, camera: str, row: dict) -> Path:
    template = info.get("video_path")
    if not template:
        raise KeyError("info.json has no video_path template")
    chunk = int(row[f"videos/{camera}/chunk_index"])
    file_index = int(row[f"videos/{camera}/file_index"])
    rel = template.format(
        video_key=camera,
        chunk_index=chunk,
        file_index=file_index,
        episode_chunk=0,
        episode_index=int(row.get("episode_index", 0)),
    )
    return source / rel


def convert_one_video(source: Path, work: Path, info: dict, camera: str,
                      row: dict, new_episode: int, frames: int) -> None:
    src_path = video_source_path(source, info, camera, row)
    target = work / "videos" / "chunk-000" / camera / f"episode_{new_episode:06d}.mp4"
    target.parent.mkdir(parents=True, exist_ok=True)
    start = float(row[f"videos/{camera}/from_timestamp"])
    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        "-ss", f"{start:.6f}",
        "-i", str(src_path),
        "-frames:v", str(frames),
        "-an", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "23",
        "-g", "2", "-pix_fmt", "yuv420p", "-threads", "2", "-y",
        str(target),
    ]
    subprocess.run(command, check=True)


def build_episode_table(piece: pa.Table, new_episode: int, offset: int,
                        total_frames: int) -> pa.Table:
    """Return one episode table with v2.0 automatic columns normalised."""
    if "frame_index" not in piece.column_names:
        raise ValueError("Source data has no frame_index column")
    piece = piece.sort_by([("frame_index", "ascending")])
    length = piece.num_rows
    if length <= 0:
        raise ValueError(f"Episode {new_episode} has no rows")

    need = ["episode_index", "frame_index", "timestamp", "index",
            "task_index", "next.done", "observation.state", "action"]
    for name in ("observation.state", "action"):
        if name not in piece.column_names:
            raise ValueError(f"Source data has no {name} column")

    names: list[str] = []
    columns: list[pa.ChunkedArray | pa.Array] = []
    existing = list(piece.column_names)
    ordered = existing + [name for name in need if name not in existing]
    for name in ordered:
        if name == "episode_index":
            arr = pa.array(np.full(length, new_episode, dtype=np.int64))
        elif name == "frame_index":
            arr = pa.array(np.arange(length, dtype=np.int64))
        elif name == "index":
            arr = pa.array(np.arange(offset, offset + length, dtype=np.int64))
        elif name == "task_index":
            arr = pa.array(np.zeros(length, dtype=np.int64))
        elif name == "next.done":
            arr = pa.array([False] * (length - 1) + [True], type=pa.bool_())
        else:
            arr = piece[name]
        names.append(name)
        columns.append(arr)
    return pa.Table.from_arrays(columns, names=names)


def convert(source: Path, output: Path, task_override: str | None = None) -> dict:
    source = source.resolve()
    output = output.resolve()
    if source == output or source in output.parents or output in source.parents:
        raise ValueError("Source and output must be separate, non-nested directories")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output}")
    if not (source / "meta" / "info.json").exists():
        raise FileNotFoundError(f"Missing meta/info.json under {source}")

    info = json.loads((source / "meta" / "info.json").read_text(encoding="utf-8"))
    source_table = read_tree(source / "data")
    episode_table = read_tree(source / "meta" / "episodes")
    if "episode_index" not in source_table.column_names:
        raise ValueError("Source data has no episode_index column")
    if "episode_index" not in episode_table.column_names:
        raise ValueError("Source meta/episodes has no episode_index column")

    episode_rows: dict[int, dict] = {}
    for row in episode_table.to_pylist():
        episode_rows[int(row["episode_index"])] = row
    data_ids = sorted({int(v) for v in source_table["episode_index"].to_pylist()})
    present = sorted(set(data_ids) & set(episode_rows))
    if not present:
        raise ValueError("Source has no episodes present in both data and meta/episodes")
    if len(present) != len(data_ids):
        missing = sorted(set(data_ids) - set(present))
        raise ValueError(f"meta/episodes is missing data episode ids: {missing[:10]}")

    task = resolve_task(source, info, task_override)
    features = dict(info.get("features") or {})
    video_keys = sorted(
        k for k, v in features.items()
        if isinstance(v, dict) and v.get("dtype") == "video"
    )

    work = output.parent / ("." + output.name + ".openpi_partial")
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)

    try:
        data_dir = work / "data" / "chunk-000"
        data_dir.mkdir(parents=True, exist_ok=True)
        episode_meta: list[dict] = []
        video_jobs: list[tuple[str, int, dict, int]] = []
        offset = 0
        total_frames = 0
        for new_episode, old_episode in enumerate(present):
            row = episode_rows[old_episode]
            piece = source_table.filter(pc.equal(source_table["episode_index"], old_episode))
            if piece.num_rows == 0:
                raise ValueError(f"Episode {old_episode} has no data rows")
            if "length" in row and row.get("length") is not None:
                declared = int(row["length"])
                if declared != piece.num_rows:
                    raise ValueError(
                        f"Episode {old_episode}: data rows={piece.num_rows}, meta length={declared}"
                    )
            table = build_episode_table(piece, new_episode, offset, total_frames)
            pq.write_table(table, data_dir / f"episode_{new_episode:06d}.parquet")
            length = table.num_rows
            episode_meta.append({
                "episode_index": new_episode,
                "tasks": [task],
                "length": length,
            })
            for camera in video_keys:
                video_jobs.append((camera, new_episode, row, length))
            offset += length
            total_frames += length

        jobs = [
            (camera, new_ep, row, length)
            for camera, new_ep, row, length in video_jobs
        ]
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
            futures = [
                executor.submit(convert_one_video, source, work, info, camera, row, new_ep, length)
                for camera, new_ep, row, length in jobs
            ]
            for i, future in enumerate(futures, start=1):
                future.result()
                if i % 30 == 0 or i == len(futures):
                    print(f"videos {i}/{len(futures)}", flush=True)

        meta_dir = work / "meta"
        meta_dir.mkdir(parents=True, exist_ok=True)
        info_out = dict(info)
        features_out = dict(features)
        features_out["next.done"] = {"dtype": "bool", "shape": [1], "names": None}
        info_out.update({
            "codebase_version": "v2.0",
            "robot_type": info.get("robot_type") or "alohamini",
            "total_episodes": len(present),
            "total_frames": total_frames,
            "total_tasks": 1,
            "total_videos": len(present) * len(video_keys),
            "total_chunks": 1,
            "chunks_size": 1000,
            "splits": {"train": f"0:{len(present)}"},
            "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
            "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
            "features": features_out,
        })
        (meta_dir / "info.json").write_text(
            json.dumps(info_out, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (meta_dir / "tasks.jsonl").write_text(
            json.dumps({"task_index": 0, "task": task}, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        with (meta_dir / "episodes.jsonl").open("w", encoding="utf-8") as handle:
            for rec in episode_meta:
                handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
        stats_src = source / "meta" / "stats.json"
        if stats_src.exists():
            shutil.copy2(stats_src, meta_dir / "stats.json")
        else:
            (meta_dir / "stats.json").write_text("{}\n", encoding="utf-8")

        marker = work / "CONVERSION_COMPLETE.json"
        result = {
            "source": str(source),
            "target_format": "LeRobot v2.0 (OpenPI compatible)",
            "total_episodes": len(present),
            "total_frames": total_frames,
            "cameras": video_keys,
            "task": task,
            "source_episode_ids": present,
        }
        marker.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        work.rename(output)
        print(f"COMPLETE {output}", flush=True)
        return result
    except Exception:
        print(f"Conversion failed; partial output kept at {work}", flush=True)
        raise


def main() -> None:
    args = parse_args()
    convert(args.source, args.output, args.task)


if __name__ == "__main__":
    main()