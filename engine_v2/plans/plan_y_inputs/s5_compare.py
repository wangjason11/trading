"""PLAN_Y stage 2 S5 (`continuous` read on its own shape): the compare of a replay's outputs with the run before it.

    PYTHONPATH=. PYTHONIOENCODING=utf-8 python engine_v2/plans/plan_y_inputs/s5_compare.py BASE_DEBUG CUR_DEBUG \
        [BASE_CHARTS CUR_CHARTS]

BASE = the S4 replay (a run of commit `f225011` .. `4d9b912`; `artifacts/replay/s4_ref` on the building machine).

Expected on the reference window (PLAN_Y sec. 10.8.4 "S5 as built"):
  - `*_final.csv` (H1): 64 cells -
      the pattern columns of 5 rows (the threshold-free pattern pass): a `continuous` that waited and was confirmed
      succeeds on its third candle (333-335: on 335, was confirmed on 337; 707-709: on 709, was confirmed on 710), and
      two that never showed do (335-337 on 337, 626-628 on 628);
      `last_breakout_pat_apply_idx` on rows 709-747 (the breakout of 707-709 applies on 709, was 710);
  - `*_structure_events.csv` and `*_structure_levels.csv` (H1): 2 meta cells each - the CTS update of candle 709 is
    the pattern's (`via` continuous, was the raw one) and candle 710's is the raw one (was the pattern's); idx, type
    and price of both rows unchanged;
  - every other CSV byte-equal (no zone, POI, fib, sub, trigger or WVMI row);
  - the charts: same trace / shape counts, layouts equal, only the pattern-marker traces `struct:SUCCESS:+1 / -1`
    and `struct:CONFIRMED:+1 / -1` differ.
Exit 1 on anything else.
"""
import ast
import glob
import hashlib
import json
import os
import sys
from collections import Counter

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
STEM = "NZD_USD_H1_2025-11-15_2026-01-20"
PAT_COLS = ["pat", "pat_dir", "pat_status", "pat_start_idx", "pat_end_idx", "pat_confirm_idx"]
EXPECTED_FINAL = {  # row -> (pat, status, start, end, confirm) before, after
    335: (("", "", "-1", "-1", "-1"), ("continuous", "SUCCESS", "333", "335", "-1")),
    337: (("continuous", "CONFIRMED", "333", "335", "337"), ("continuous", "SUCCESS", "335", "337", "-1")),
    628: (("", "", "-1", "-1", "-1"), ("continuous", "SUCCESS", "626", "628", "-1")),
    709: (("", "", "-1", "-1", "-1"), ("continuous", "SUCCESS", "707", "709", "-1")),
    710: (("continuous", "CONFIRMED", "707", "709", "710"), ("", "", "-1", "-1", "-1")),
}
EXPECTED_APPLY = {709: ("703", "709"), **{i: ("710", "709") for i in range(710, 748)}}
EXPECTED_META = {  # idx -> the meta keys that differ, before -> after
    "709": {"via": ("replay_raw", "continuous"), "cts_anchor_idx": (None, 709), "confirmed_at": (None, 709)},
    "710": {"via": ("continuous", "replay_raw"), "cts_anchor_idx": (710, None), "confirmed_at": (710, None)},
}
LEVEL_TIMES = {"2025-12-29 11:00:00+00:00": "709", "2025-12-29 12:00:00+00:00": "710"}   # the levels table has no idx
MARKER_TRACES = {"struct:SUCCESS:+1", "struct:SUCCESS:-1", "struct:CONFIRMED:+1", "struct:CONFIRMED:-1"}

base, cur = sys.argv[1], sys.argv[2]
problems = []


def md5(p):
    with open(p, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def frame(p):
    return pd.read_csv(p, dtype=str, keep_default_na=False)


names = sorted(os.path.basename(p) for p in glob.glob(os.path.join(base, STEM + "*.csv")))
cur_names = sorted(os.path.basename(p) for p in glob.glob(os.path.join(cur, STEM + "*.csv")))
if names != cur_names:
    problems.append(f"file lists differ: only base {sorted(set(names) - set(cur_names))}, "
                    f"only current {sorted(set(cur_names) - set(names))}")
differ = [n for n in names if n in cur_names and md5(os.path.join(base, n)) != md5(os.path.join(cur, n))]
print(f"{len(names) - len(differ)} of {len(names)} CSVs byte-equal; differ: {len(differ)}")

for n in differ:
    a, c = frame(os.path.join(base, n)), frame(os.path.join(cur, n))
    if a.shape != c.shape or list(a.columns) != list(c.columns):
        problems.append(f"{n}: shape / columns differ {a.shape} -> {c.shape}")
        continue
    d = a != c
    cells = int(d.values.sum())
    if n == STEM + "_final.csv":
        cols = {k for k in a.columns if d[k].any()}
        pat_rows = {int(i): (tuple(a.loc[i, k] for k in PAT_COLS if k != "pat_dir"), tuple(c.loc[i, k] for k in PAT_COLS if k != "pat_dir"))
                    for i in a.index[d[PAT_COLS].any(axis=1)]}
        apply_rows = {int(i): (a.loc[i, "last_breakout_pat_apply_idx"], c.loc[i, "last_breakout_pat_apply_idx"])
                      for i in a.index[d["last_breakout_pat_apply_idx"]]}
        print(f"  {n}: {cells} cells, columns {sorted(cols)}")
        for i, (x, y) in sorted(pat_rows.items()):
            print(f"    row {i} {a.loc[i, a.columns[0]]}: (pat, status, start, end, confirm) {x} -> {y}")
        print(f"    last_breakout_pat_apply_idx: rows {min(apply_rows)}-{max(apply_rows)} ({len(apply_rows)}), "
              f"{sorted(set(apply_rows.values()))}")
        if cols - set(PAT_COLS) - {"last_breakout_pat_apply_idx"} or pat_rows != EXPECTED_FINAL or apply_rows != EXPECTED_APPLY or cells != 64:
            problems.append(f"{n}: not the expected 64 cells")
    elif n.endswith("rk2-5_structure_events.csv") or n.endswith("rk2-5_structure_levels.csv"):
        got = {}
        for i in a.index[d.any(axis=1)]:
            if [k for k in a.columns if d.loc[i, k]] != ["meta"]:
                problems.append(f"{n} row {i}: a column other than meta differs")
                continue
            ma, mc = ast.literal_eval(a.loc[i, "meta"]), ast.literal_eval(c.loc[i, "meta"])
            idx = a.loc[i, "idx"] if "idx" in a.columns else LEVEL_TIMES.get(a.loc[i, "time"], a.loc[i, "time"])
            what = a.loc[i, "type"] if "type" in a.columns else ma.get("event")
            got[idx] = {k: (ma.get(k), mc.get(k)) for k in sorted(set(ma) | set(mc)) if ma.get(k) != mc.get(k)}
            print(f"    row {i} idx {idx} {what} price {a.loc[i, 'price']}: {got[idx]}")
        print(f"  {n}: {cells} meta cells")
        if {k: dict(sorted(v.items())) for k, v in got.items()} != {k: dict(sorted(v.items())) for k, v in EXPECTED_META.items()}:
            problems.append(f"{n}: not the expected 2 meta cells: {got}")
    else:
        problems.append(f"UNEXPECTED DIFF {n} ({cells} cells)")
if len(differ) != 3:
    problems.append(f"{len(differ)} CSVs differ, expected 3")

if len(sys.argv) >= 5:
    _argv = sys.argv[:]
    sys.argv = [sys.argv[0]]
    from engine_v2.debug.chart_census import load_fig  # noqa: E402
    sys.argv = _argv

    def canon(v):
        return json.dumps(v, sort_keys=True, default=str)

    def keyed(traces):
        seen, out = Counter(), {}
        for t in traces:
            nm = str(t.get("name"))
            out[(nm, seen[nm])] = t
            seen[nm] += 1
        return out

    def points(t):
        cd = t.get("customdata") or [None] * len(t["x"])
        return {(str(x), canon(v)) for x, v in zip(t["x"], cd)}

    for suffix in ("rk2-5.html", "rk2-5_M15_counter.html", "rk2-5_M15_confluence.html"):
        fa, la = load_fig(glob.glob(os.path.join(sys.argv[3], STEM + "*" + suffix))[0])
        fb, lb = load_fig(glob.glob(os.path.join(sys.argv[4], STEM + "*" + suffix))[0])
        ka, kb = keyed(fa), keyed(fb)
        changed = sorted(k for k in ka if k in kb and canon(ka[k]) != canon(kb[k]))
        shapes = (len(la.get("shapes", [])), len(lb.get("shapes", [])))
        print(f"  {suffix}: traces {len(fa)} -> {len(fb)}, shapes {shapes[0]} -> {shapes[1]}, "
              f"layout equal {canon(la) == canon(lb)}, changed traces {[k[0] for k in changed]}")
        for k in changed:
            pa, pb = points(ka[k]), points(kb[k])
            print(f"    {k[0]}: {len(ka[k]['x'])} -> {len(kb[k]['x'])} markers, {len(pa - pb)} gone, {len(pb - pa)} new")
        if set(ka) != set(kb) or canon(la) != canon(lb) or {k[0] for k in changed} - MARKER_TRACES:
            problems.append(f"{suffix}: more than the pattern-marker traces differs")

print("AS PREDICTED" if not problems else f"NOT AS PREDICTED: {len(problems)}")
for p in problems:
    print("  " + p)
sys.exit(1 if problems else 0)
