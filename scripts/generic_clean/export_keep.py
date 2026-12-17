#!/usr/bin/env python3
"""Export a keep-file (original/raw episode ids) from the review decisions JSON.

The gallery stores decisions as {new_episode_index: {decision, reason}} where the
key is the id shown on the page.  A rebuild needs the *original* episode ids, so
this script maps them back through the same provenance file the gallery used.

Decision semantics (matches the gallery: 未判定 = 保留, 只有 DROP 才剔除):

    --policy drop-only   keep everything that is not explicitly DROP   (default)
    --policy keep-only   keep only episodes explicitly marked KEEP

Nothing is written into the dataset.  Output is a plain text file, one id per line.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, required=True, help="Dataset the decisions refer to")
    p.add_argument("--decisions", type=Path, required=True, help="review_decisions_<name>.json")
    p.add_argument("--prov", type=Path, default=None, help="split_provenance json (new<->old)")
    p.add_argument("--output", type=Path, required=True, help="keep_original_episode_ids_<name>.txt")
    p.add_argument("--policy", choices=("drop-only", "keep-only"), default="drop-only")
    p.add_argument("--allow-empty", action="store_true",
                   help="Proceed even when no decision has been made yet (keeps everything)")
    return p.parse_args()


def identity_map(source: Path) -> dict[int, int]:
    """new id (= position) -> original episode_index, for datasets without provenance."""
    import pyarrow.parquet as pq
    episodes: list[int] = []
    for f in sorted((source / "meta" / "episodes").rglob("*.parquet")):
        t = pq.read_table(f, columns=["episode_index"])
        episodes.extend(int(x) for x in t.column("episode_index").to_pylist())
    if not episodes:
        raise SystemExit(f"{source}: 无法从 meta/episodes 读出 episode 列表")
    episodes = sorted(set(episodes))
    return {i: ep for i, ep in enumerate(episodes)}


def main() -> None:
    args = parse_args()
    source = args.source.resolve()

    if not args.decisions.is_file():
        raise SystemExit(f"找不到决策文件：{args.decisions}\n请先在复核页完成 KEEP/DROP 判定")
    raw = json.loads(args.decisions.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise SystemExit(f"{args.decisions} 不是预期的 JSON 字典格式")

    # new id -> old id：以数据集自身的 episode 列表为底（保证每一集都有落点），
    # 再用 provenance 覆盖。provenance 可能只覆盖训练子集（例如 58/111），
    # 若只按 provenance 遍历，未覆盖的集会被静默漏掉，重建时整批消失。
    try:
        base = identity_map(source)
    except SystemExit:
        base = {}
    new_to_old = dict(base)
    prov_note = "(no provenance file; identity mapping from meta/episodes)"
    if args.prov and args.prov.is_file():
        prov = json.loads(args.prov.read_text(encoding="utf-8"))
        mapped = {int(m["new_episode_index"]): int(m["old_episode_index"])
                  for m in prov.get("mapping") or []}
        if mapped:
            new_to_old.update(mapped)
            prov_note = f"{args.prov}（覆盖 {len(mapped)}/{len(base) or len(mapped)} 集）"
            if base and set(mapped) - set(base):
                print(f"[warn] provenance 里有 {len(set(mapped) - set(base))} 个新 id 不在当前数据集中",
                      flush=True)
            if base and len(mapped) < len(base):
                print(f"[warn] provenance 只覆盖 {len(mapped)}/{len(base)} 集；"
                      f"其余按 identity 补齐，否则会被漏掉", flush=True)
    if not new_to_old:
        raise SystemExit("provenance mapping 为空，且无法从 meta/episodes 读出 episode 列表")

    keys = sorted(int(k) for k in raw)
    aligned = all(k in new_to_old for k in keys)
    if not aligned:
        # e.g. decisions were made on original ids, or the dataset was renumbered
        # after the review: fall back to treating the key as the original id.
        print("[warn] 决策文件的 episode 键与 provenance 的新 id 不对齐；"
              "按“键即原始 id”处理", flush=True)
        new_to_old = {k: k for k in new_to_old}
        if any(k not in new_to_old for k in keys):
            missing = [k for k in keys if k not in new_to_old][:8]
            print(f"[warn] 仍有键不在 episode 列表中（示例 {missing}）", flush=True)

    counts = {"keep": 0, "drop": 0, "unsure": 0, "other": 0}
    keep_old: list[int] = []
    for nid in sorted(new_to_old):
        rec = raw.get(str(nid)) or {}
        decision = (rec.get("decision") or "").strip().lower()
        if not decision:
            counts["other"] += 1  # 未判定
        elif decision in counts:
            counts[decision] += 1
        else:
            counts["other"] += 1

        if args.policy == "keep-only":
            kept = decision == "keep"
        else:
            kept = decision != "drop"
        if kept:
            keep_old.append(new_to_old[nid])

    total_decided = counts["keep"] + counts["drop"] + counts["unsure"]
    if total_decided == 0 and not args.allow_empty:
        raise SystemExit("还没有任何 KEEP/DROP/UNSURE 决策；请先复核，或加 --allow-empty")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(str(x) for x in sorted(set(keep_old))) + "\n",
                           encoding="utf-8")

    print(f"决策统计：KEEP {counts['keep']} / DROP {counts['drop']} / "
          f"UNSURE {counts['unsure']} / 未判定 {counts['other']}", flush=True)
    print(f"策略：{args.policy}（未判定按保留处理）" if args.policy == "drop-only"
          else f"策略：{args.policy}", flush=True)
    if counts["unsure"]:
        print(f"[note] {counts['unsure']} 个 UNSURE 已按保留处理；"
              f"若要排除，请在复核页改为 DROP 后重新导出", flush=True)
    print(f"provenance：{prov_note}", flush=True)
    print(f"保留 {len(set(keep_old))} / {len(new_to_old)} 个原始 episode -> {args.output}",
          flush=True)


if __name__ == "__main__":
    main()
