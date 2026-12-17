#!/usr/bin/env python3
"""Build the interactive review page for a cleaned dataset.

Reads:
  review/semantic_qc.csv          per-episode objective signals and flags
  manifests/split_provenance.json  old (raw) <-> new (clean) episode id mapping
  review/episodes/*.png           contact sheets

Writes an offline HTML page (everything embedded, no network, opens from file://)
that lets a human mark each episode KEEP / DROP / UNSURE with a reason, and export
  * keep_original_episode_ids_<dataset>_<YYYYMMDD_HHMMSS>.txt   old raw ids (manual 6.3)
  * episode_decisions.csv           the full decision table with reasons
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

SYNC_JS = r"""
/* ------------------------------------------------------------------
   决策同步（服务端持久化）
   本页的 KEEP/DROP 仍写在 localStorage（离线可用），同时回传给服务端，
   让「导出 keep」和其它工具读到同一份 review_decisions_<dataset>.json。
   · 打开页面时先合并服务端已有决策（本地非空则不覆盖）
   · 之后每 900ms 比对一次本地快照，只推送发生变化的条目
   · 任何失败都静默忽略，页面照常可用
   ------------------------------------------------------------------ */
(function () {
  if (typeof KEY === "undefined" || typeof dec === "undefined") return;
  var snap = {};
  try { snap = JSON.parse(localStorage.getItem(KEY) || "{}"); } catch (e) { snap = {}; }

  function push(body) {
    try {
      fetch("/api/decision", {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify(body)
      }).catch(function () {});
    } catch (e) { /* 离线/文件方式打开：只保留本地记录 */ }
  }

  function diff() {
    var now;
    try { now = JSON.parse(localStorage.getItem(KEY) || "{}"); } catch (e) { return; }
    var ids = {};
    Object.keys(snap).forEach(function (k) { ids[k] = 1; });
    Object.keys(now).forEach(function (k) { ids[k] = 1; });
    Object.keys(ids).forEach(function (id) {
      if (id.slice(-2) === "_r") { snap[id] = now[id]; return; }
      var before = snap[id], after = now[id];
      if (before === after) return;
      if (after) push({ episode: Number(id), decision: after, reason: now[id + "_r"] || "" });
      else if (before) push({ episode: Number(id), decision: before });
      snap[id] = after;
      if (!after) delete snap[id];
    });
  }

  try {
    fetch("/api/state", { cache: "no-store" })
      .then(function (r) { return r.json(); })
      .then(function (st) {
        var changed = false;
        var ds = (st && st.decisions) || {}, rs = (st && st.reasons) || {};
        Object.keys(ds).forEach(function (id) {
          if (!dec[id]) { dec[id] = ds[id]; changed = true; }
          if (rs[id] && !dec[id + "_r"]) { dec[id + "_r"] = rs[id]; changed = true; }
        });
        if (changed) {
          try { localStorage.setItem(KEY, JSON.stringify(dec)); } catch (e) {}
          try { refresh(); } catch (e) {}
        }
        snap = {};
        try { snap = JSON.parse(localStorage.getItem(KEY) || "{}"); } catch (e) { snap = {}; }
      })
      .catch(function () {});
  } catch (e) {}

  setInterval(diff, 900);
})();
"""

PAGE = r"""<!doctype html>
<html lang="zh"><head><meta charset="utf-8">
<title>语义复核 · __DATASET__</title>
<style>
:root{--bg:#0f1113;--fg:#e6e6e6;--mut:#9aa0a6;--keep:#3ddc84;--drop:#ff5d5d;--unsure:#ffc857;--card:#191c1f}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.5 -apple-system,"Segoe UI","Microsoft YaHei",system-ui,sans-serif}
header{position:sticky;top:0;z-index:20;background:#14171a;border-bottom:1px solid #2a2e33;padding:12px 18px}
h1{margin:0 0 8px;font-size:17px}
.bar{display:flex;flex-wrap:wrap;gap:8px;align-items:center}
button,select,input{font:inherit;background:#22262a;color:var(--fg);border:1px solid #3a3f45;border-radius:6px;padding:6px 11px;cursor:pointer}
button:hover{background:#2c3136}
button.p{background:#1d4f31;border-color:#2f7d4d}
button.d{background:#5a2020;border-color:#8a3030}
button.u{background:#5a4a20;border-color:#8a7530}
button:disabled{opacity:.45;cursor:not-allowed}
.cnt{font-variant-numeric:tabular-nums;color:var(--mut)}
.cnt b{color:var(--fg)}
main{padding:16px 18px 80px}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(360px,1fr));gap:14px}
.card{background:var(--card);border:1px solid #2a2e33;border-radius:10px;overflow:hidden}
.card.keep{border-color:var(--keep)} .card.drop{border-color:var(--drop)} .card.unsure{border-color:var(--unsure)}
.thumb{width:100%;display:block;cursor:zoom-in;background:#000}
.meta{padding:8px 10px 4px;display:flex;flex-wrap:wrap;gap:8px;align-items:baseline}
.id{font-weight:600;font-variant-numeric:tabular-nums}
.old{color:var(--mut);font-size:12px}
.tag{font-size:11px;padding:1px 7px;border-radius:99px;border:1px solid #3a3f45;color:var(--mut)}
.tag.f{color:#ff9a5a;border-color:#7a4a20}
.tag.tr{color:#7fc7ff;border-color:#24506e}
.tag.ev{color:#c9a0ff;border-color:#4b2a6e}
.acts{display:flex;gap:6px;padding:8px 10px}
.acts button{flex:1;padding:5px}
.acts button.on{outline:2px solid currentColor}
.reason{width:calc(100% - 20px);margin:0 10px 10px;font-size:12px;padding:5px 8px}
.hidden{display:none!important}
#lb{position:fixed;inset:0;background:rgba(0,0,0,.93);z-index:50;display:none;align-items:center;justify-content:center;padding:16px}
#lb.on{display:flex}
#lb img{max-width:100%;max-height:100%}
#lb .nav{position:absolute;top:10px;right:14px;color:#fff;font-size:13px}
#toast{position:fixed;left:50%;transform:translateX(-50%);bottom:24px;background:#1d2226;border:1px solid #3a3f45;padding:9px 18px;border-radius:8px;z-index:60;display:none}
kbd{background:#2a2e33;border:1px solid #3a3f45;border-bottom-width:2px;border-radius:4px;padding:0 5px;font-size:11px}
</style></head><body>
<header>
  <h1>语义复核 · <code>__DATASET__</code> · <span id="nTotal"></span> 个 episode</h1>
  <div class="bar">
    <span class="cnt">已判 <b id="nDone">0</b> / <span id="nAll">0</span></span>
    <span class="cnt">KEEP <b id="nKeep">0</b></span>
    <span class="cnt">DROP <b id="nDrop">0</b></span>
    <span class="cnt">UNSURE <b id="nUnsure">0</b></span>
    <span style="flex:1"></span>
    <select id="flt">
      <option value="all">全部</option>
      <option value="flagged">仅客观信号标记</option>
      <option value="undecided">仅未判定</option>
      <option value="keep">仅 KEEP</option>
      <option value="drop">仅 DROP</option>
      <option value="unsure">仅 UNSURE</option>
      <option value="eval">仅验证集</option>
    </select>
    <button id="btnKeepAll" title="把所有未判定的标为 KEEP">未判定→KEEP</button>
    <button class="p" id="btnExportKeep">导出 keep-file</button>
    <button class="p" id="btnExportCsv">导出决策 CSV</button>
    <button id="btnReset">清空决策</button>
  </div>
  <div class="cnt" style="margin-top:6px">
    快捷键：<kbd>J</kbd>/<kbd>K</kbd> 上下一个 · <kbd>S</kbd> KEEP · <kbd>D</kbd> DROP · <kbd>U</kbd> UNSURE · <kbd>Enter</kbd> 放大
  </div>
</header>
<main><div class="grid" id="grid"></div></main>
<div id="lb"><img id="lbImg"><div class="nav" id="lbNav"></div></div>
<div id="toast"></div>
<script>
const DATA = __PAYLOAD__;
const KEY = "workbench_review___DATASET__";
let dec = {};
try { dec = JSON.parse(localStorage.getItem(KEY) || "{}"); } catch (e) { dec = {}; }
let cur = 0, lbOn = false;

const el = (t, c, h) => { const e = document.createElement(t); if (c) e.className = c; if (h !== undefined) e.innerHTML = h; return e; };
const toast = m => { const t = document.getElementById("toast"); t.textContent = m; t.style.display = "block"; clearTimeout(t._h); t._h = setTimeout(() => t.style.display = "none", 2200); };
const save = () => localStorage.setItem(KEY, JSON.stringify(dec));

function counts() {
  let k = 0, d = 0, u = 0;
  for (const ep of DATA) { const v = dec[ep.new_id]; if (v === "keep") k++; else if (v === "drop") d++; else if (v === "unsure") u++; }
  return { k, d, u, done: k + d + u };
}
function refresh() {
  const c = counts();
  document.getElementById("nAll").textContent = DATA.length;
  document.getElementById("nDone").textContent = c.done;
  document.getElementById("nKeep").textContent = c.k;
  document.getElementById("nDrop").textContent = c.d;
  document.getElementById("nUnsure").textContent = c.u;
  document.querySelectorAll(".card").forEach(card => {
    const v = dec[card.dataset.id] || "";
    card.classList.remove("keep", "drop", "unsure");
    if (v) card.classList.add(v);
    ["keep", "drop", "unsure"].forEach(k => {
      const b = card.querySelector(".acts button." + k);
      if (b) b.classList.toggle("on", v === k);
    });
  });
  applyFilter();
}
function applyFilter() {
  const f = document.getElementById("flt").value;
  document.querySelectorAll(".card").forEach(card => {
    const ep = DATA.find(e => e.new_id === +card.dataset.id);
    const v = dec[ep.new_id] || "";
    let show = true;
    if (f === "flagged") show = ep.flags.length > 0;
    else if (f === "undecided") show = !v;
    else if (f === "keep" || f === "drop" || f === "unsure") show = v === f;
    else if (f === "eval") show = ep.split === "eval";
    card.classList.toggle("hidden", !show);
  });
}
function setDec(id, v, reason) {
  if (dec[id] === v) delete dec[id]; else dec[id] = v;
  if (reason !== undefined && reason !== null) {
    const el2 = document.querySelector('.card[data-id="' + id + '"] .reason');
    if (el2) el2.value = reason;
  }
  save(); refresh();
}
function build() {
  const g = document.getElementById("grid");
  DATA.forEach((ep, i) => {
    const c = el("div", "card"); c.dataset.id = ep.new_id; c.dataset.idx = i;
    const im = el("img", "thumb"); im.src = "episodes/episode_" + String(ep.new_id).padStart(6, "0") + ".png";
    im.loading = "lazy"; im.addEventListener("click", () => openLb(i));
    c.appendChild(im);
    const m = el("div", "meta");
    m.innerHTML = '<span class="id">new ' + ep.new_id + '</span>' +
      '<span class="old">old ' + ep.old_id + '</span>' +
      '<span class="tag ' + (ep.split === "eval" ? "ev" : "tr") + '">' + ep.split + '</span>' +
      '<span class="tag">' + ep.duration_s + 's / ' + ep.length_frames + 'f</span>' +
      (ep.flags.length ? '<span class="tag f">' + ep.flags.join("; ") + '</span>' : "");
    c.appendChild(m);
    const a = el("div", "acts");
    [["keep", "KEEP", "p"], ["drop", "DROP", "d"], ["unsure", "UNSURE", "u"]].forEach(([k, lb, cls]) => {
      const b = el("button", cls, lb);
      b.addEventListener("click", () => setDec(ep.new_id, k));
      a.appendChild(b);
    });
    c.appendChild(a);
    const r = el("input", "reason"); r.placeholder = "原因（可选，例：毛巾未折好 / 误抓 / 手部遮挡）";
    r.value = (dec[ep.new_id + "_r"] || "");
    r.addEventListener("input", () => { dec[ep.new_id + "_r"] = r.value; save(); });
    r.addEventListener("keydown", e => e.stopPropagation());
    c.appendChild(r);
    g.appendChild(c);
  });
  refresh();
}
function openLb(i) {
  cur = i; lbOn = true;
  const ep = DATA[i];
  document.getElementById("lbImg").src = "episodes/episode_" + String(ep.new_id).padStart(6, "0") + ".png";
  document.getElementById("lbNav").textContent = "new " + ep.new_id + " / old " + ep.old_id + "  ·  " + (i + 1) + "/" + DATA.length + "  ·  " + ep.split;
  document.getElementById("lb").classList.add("on");
}
function closeLb() { lbOn = false; document.getElementById("lb").classList.remove("on"); }
document.getElementById("lb").addEventListener("click", e => { if (e.target.id !== "lbImg") closeLb(); });
function move(d) {
  const vis = DATA.filter(ep => !document.querySelector('.card[data-id="' + ep.new_id + '"]').classList.contains("hidden"));
  if (!vis.length) return;
  let idx = vis.findIndex(ep => ep.new_id === DATA[cur].new_id);
  idx = Math.max(0, Math.min(vis.length - 1, idx + d));
  openLb(vis[idx].new_id === DATA[cur].new_id ? cur : DATA.findIndex(e => e.new_id === vis[idx].new_id));
}
document.addEventListener("keydown", e => {
  if (e.target.tagName === "INPUT") return;
  const k = e.key.toLowerCase();
  if (k === "j" || k === "arrowdown") { move(1); e.preventDefault(); }
  else if (k === "k" || k === "arrowup") { move(-1); e.preventDefault(); }
  else if (lbOn && k === "escape") closeLb();
  else if (lbOn && (k === "s" || k === "d" || k === "u")) {
    const ep = DATA[cur]; const v = k === "s" ? "keep" : (k === "d" ? "drop" : "unsure");
    dec[ep.new_id] = v; save(); refresh(); toast("new " + ep.new_id + " -> " + v.toUpperCase());
  }
});
function dl(name, text, mime) {
  const b = new Blob([text], { type: mime || "text/plain;charset=utf-8" });
  const a = document.createElement("a"); a.href = URL.createObjectURL(b); a.download = name; a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 4000);
}
// 文件名按「数据集 + 本机导出时刻」生成，多次导出不会互相覆盖
function stamp() {
  const d = new Date(), p = (n) => String(n).padStart(2, "0");
  return d.getFullYear() + p(d.getMonth() + 1) + p(d.getDate()) + "_"
       + p(d.getHours()) + p(d.getMinutes()) + p(d.getSeconds());
}
document.getElementById("btnExportKeep").addEventListener("click", () => {
  const keep = DATA.filter(ep => (dec[ep.new_id] || "keep") !== "drop");
  const dropped = DATA.filter(ep => (dec[ep.new_id] || "keep") === "drop");
  if (!confirm("将保留 " + keep.length + " 个 episode，删除 " + dropped.length + " 个（未判定视为 KEEP）。\n导出的是【旧(raw) episode ID】。继续？")) return;
  const ds = KEY.replace(/^workbench_review_/, "");
  dl("keep_original_episode_ids_" + ds + "_" + stamp() + ".txt", keep.map(e => e.old_id).join("\n") + "\n");
  toast("已导出 " + keep.length + " 个旧 episode ID");
});
document.getElementById("btnExportCsv").addEventListener("click", () => {
  const head = "new_episode_index,old_episode_index,split,decision,reason,qc_flags,length_frames\n";
  const body = DATA.map(ep => [ep.new_id, ep.old_id, ep.split, dec[ep.new_id] || "keep",
    (dec[ep.new_id + "_r"] || "").replace(/,/g, ";"), (ep.flags || []).join(";"), ep.length_frames].join(",")).join("\n");
  dl("episode_decisions.csv", head + body + "\n", "text/csv;charset=utf-8");
  toast("已导出决策 CSV");
});
document.getElementById("btnKeepAll").addEventListener("click", () => {
  const n = DATA.filter(ep => !dec[ep.new_id]).length;
  if (!n) return toast("没有未判定的 episode");
  if (!confirm("把 " + n + " 个未判定 episode 标为 KEEP？")) return;
  DATA.forEach(ep => { if (!dec[ep.new_id]) dec[ep.new_id] = "keep"; });
  save(); refresh(); toast("已把 " + n + " 个标为 KEEP");
});
document.getElementById("btnReset").addEventListener("click", () => {
  if (!confirm("清空所有决策记录？")) return;
  dec = {}; save(); refresh(); toast("已清空");
});
document.getElementById("flt").addEventListener("change", applyFilter);
build();
document.getElementById("nTotal").textContent = DATA.length;
</script></body></html>
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--review", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dataset", default="dataset",
                    help="Dataset name shown in the title and used as the localStorage key")
    ap.add_argument("--no-sync", action="store_true",
                    help="Do not inject the decision sync script (offline / file:// use)")
    args = ap.parse_args()

    rows = list(csv.DictReader((args.review / "semantic_qc.csv").open(encoding="utf-8")))
    prov = json.loads(args.manifest.read_text(encoding="utf-8"))
    old_of = {int(m["new_episode_index"]): int(m["old_episode_index"]) for m in prov["mapping"]}
    split_of = {int(m["new_episode_index"]): m.get("split", "train") for m in prov["mapping"]}

    payload = []
    fallback = 0
    for r in rows:
        nid = int(r["episode_index"])
        if nid in old_of:
            old_id, split = old_of[nid], split_of.get(nid, "train")
        else:
            # provenance 可能只覆盖训练子集（如只导出了 58 集），其余集按 QC 记录的原始 ID 回退，
            # 不能直接 KeyError，否则整张复核页都生成不出来
            old_id = int(r["old_episode_index"]) if r.get("old_episode_index") else nid
            split = "未划分"
            fallback += 1
        payload.append(
            {
                "new_id": nid,
                "old_id": old_id,
                "split": split,
                "duration_s": float(r["duration_s"]),
                "length_frames": int(r["length_frames"]),
                "flags": [f for f in r["flags"].split(";") if f],
            }
        )

    if fallback:
        print(f"! provenance 未覆盖 {fallback}/{len(payload)} 集，已回退为 QC 的原始 ID，split 记「未划分」")
    seen: dict[int, int] = {}
    clashes = []
    for ep in payload:
        if ep["new_id"] in seen and seen[ep["new_id"]] != ep["old_id"]:
            clashes.append(ep["new_id"])
        seen[ep["new_id"]] = ep["old_id"]
    if clashes:
        raise SystemExit(f"new_episode_index 冲突（provenance 与数据集不一致），放弃生成：{clashes[:10]}")

    html = PAGE.replace("__PAYLOAD__", json.dumps(payload, ensure_ascii=False))
    name = (args.dataset or "").strip() or args.review.name
    html = html.replace("__DATASET__", name)
    if not args.no_sync:
        # injected into the existing <script> block, so the node syntax check
        # still sees exactly one script
        html = html.replace("</script></body></html>",
                            "\n" + SYNC_JS + "\n</script></body></html>")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(html, encoding="utf-8")

    # Self-check: extract the inline script and syntax-check it with node when available,
    # so a malformed JS payload can never ship unnoticed.
    import re, shutil, subprocess, tempfile
    m = re.search(r"<script>(.*)</script>", html, re.S)
    node = shutil.which("node")
    if m and node:
        with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False, encoding="utf-8") as tf:
            tf.write(m.group(1))
            js_path = tf.name
        proc = subprocess.run([node, "--check", js_path], capture_output=True, text=True)
        if proc.returncode != 0:
            print("JS SYNTAX CHECK FAILED:")
            print(proc.stderr)
            raise SystemExit(1)
        print("JS syntax check: OK")
    print(f"Wrote {args.out}  ({len(payload)} episodes, {args.out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
