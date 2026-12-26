"""PLAN_Y stage 2 S4 (the first success in real time wins): the compare of a replay's outputs with the run before it.

    PYTHONPATH=. PYTHONIOENCODING=utf-8 python engine_v2/plans/plan_y_inputs/s4_compare.py BASE_DEBUG CUR_DEBUG \
        [BASE_CHARTS CUR_CHARTS]

BASE = a run of the code before S4: the S3b replay, or the save S_Y2 (from before S3 - there the three
`*_poi_zones.csv` are left to `s3_compare.py`, S3's save-format boundary, and the charts are not compared).

Expected on the reference window (PLAN_Y sec. 10.8.4 "S4 as built"):
  - `*_final.csv` (H1): 10 cells, the five `pat*` columns of 2 rows - the threshold-free pattern pass at candle 231
    reads `one_maru_continuous` on 232 (was `continuous` on 233);
  - `*_M15_confluence_structure_events.csv`: 4 meta cells, each only `double_maru` -> `one_maru_continuous` (subs 1
    and 2, cycle 0's CTS_ESTABLISHED + its STATE_CHANGED - the first-breakout routine's one pattern order);
  - every other CSV byte-equal;
  - the charts: same trace / shape counts, layouts equal, only the pattern-marker traces `struct:SUCCESS:+1 / -1`
    differ.
Exit 1 on anything else.
"""
import glob
import hashlib
import json
import os
import sys
from collections import Counter

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
STEM = "NZD_USD_H1_2025-11-15_2026-01-20"
PAT_COLS = {"pat", "pat_dir", "pat_status", "pat_start_idx", "pat_end_idx"}
EXPECTED_FINAL = {  # row -> (pat before, pat after)
    232: ("", "one_maru_continuous"),
    233: ("continuous", ""),
}
EXPECTED_EVENTS = {  # (idx, type, sub_id) -> number of replaced names in the meta
    ("1816", "CTS_ESTABLISHED", 1): 2, ("1816", "STATE_CHANGED", 1): 1,
    ("2368", "CTS_ESTABLISHED", 2): 2, ("2368", "STATE_CHANGED", 2): 1,
}
MARKER_TRACES = {"struct:SUCCESS:+1", "struct:SUCCESS:-1"}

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
    if n.endswith("_poi_zones.csv") and a.shape != c.shape:
        print(f"  {n}: S3's save-format boundary (BASE is from before S3) - see s3_compare.py")
        continue
    if a.shape != c.shape or list(a.columns) != list(c.columns):
        problems.append(f"{n}: shape / columns differ {a.shape} -> {c.shape}")
        continue
    d = a != c
    cells = int(d.values.sum())
    if n == STEM + "_final.csv":
        cols = {k for k in a.columns if d[k].any()}
        rows = {int(i): (a.loc[i, "pat"], c.loc[i, "pat"]) for i in a.index[d.any(axis=1)]}
        print(f"  {n}: {cells} cells, columns {sorted(cols)}")
        for i, (x, y) in sorted(rows.items()):
            print(f"    row {i} {a.loc[i, a.columns[0]]}: pat {x!r} -> {y!r} "
                  f"(start {a.loc[i, 'pat_start_idx']} -> {c.loc[i, 'pat_start_idx']}, "
                  f"end {a.loc[i, 'pat_end_idx']} -> {c.loc[i, 'pat_end_idx']})")
        if cols - PAT_COLS or rows != EXPECTED_FINAL or cells != 10:
            problems.append(f"{n}: not the expected 10 pattern cells")
    elif n.endswith("_M15_confluence_structure_events.csv"):
        got = {}
        for i in a.index[d.any(axis=1)]:
            if [k for k in a.columns if d.loc[i, k]] != ["meta"]:
                problems.append(f"{n} row {i}: a column other than meta differs")
                continue
            x, y = a.loc[i, "meta"], c.loc[i, "meta"]
            if x.replace("'double_maru'", "'one_maru_continuous'") != y:
                problems.append(f"{n} row {i}: more than the name differs")
                continue
            sub = int(x.split("'sub_id': ")[1].split(",")[0].rstrip("}"))
            got[(a.loc[i, "idx"], a.loc[i, "type"], sub)] = x.count("'double_maru'")
            print(f"    row {i} idx {a.loc[i, 'idx']} {a.loc[i, 'type']} sub {sub}: "
                  f"double_maru -> one_maru_continuous x{x.count(chr(39) + 'double_maru' + chr(39))}")
        print(f"  {n}: {cells} meta cells")
        if got != EXPECTED_EVENTS:
            problems.append(f"{n}: not the expected 4 meta cells: {got}")
    else:
        problems.append(f"UNEXPECTED DIFF {n} ({cells} cells)")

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
