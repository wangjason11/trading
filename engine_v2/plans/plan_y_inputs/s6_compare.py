"""PLAN_Y stage 2 S6 (`continuous` shape 3 takes a maru): the compare of a replay's outputs with the run before it.

    PYTHONPATH=. PYTHONIOENCODING=utf-8 python engine_v2/plans/plan_y_inputs/s6_compare.py BASE_DEBUG CUR_DEBUG \
        BASE_CHARTS CUR_CHARTS

BASE = the S5 replay (a run of commit `03213a1`; `artifacts/replay/s5_ref` on the building machine).

Expected on the reference window (PLAN_Y sec. 10.8.4 "S6 as built"):
  - all 30 CSVs byte-equal (the window's 13 changed pattern reads are all on M15 frames, none was a pattern the
    market structure applied, and the pattern columns of `*_final.csv` are the H1 frame's);
  - the H1 chart: every trace and the layout equal;
  - the two M15 charts: same trace / shape counts, layouts equal, only the pattern-marker traces
    `struct:SUCCESS:+1 / -1` and `struct:CONFIRMED:+1 / -1` differ.
Exit 1 on anything else.
"""
import glob
import hashlib
import json
import os
import sys
from collections import Counter

sys.stdout.reconfigure(encoding="utf-8")
STEM = "NZD_USD_H1_2025-11-15_2026-01-20"
MARKER_TRACES = {"struct:SUCCESS:+1", "struct:SUCCESS:-1", "struct:CONFIRMED:+1", "struct:CONFIRMED:-1"}

base, cur, base_charts, cur_charts = sys.argv[1:5]
problems = []


def md5(p):
    with open(p, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


names = sorted(os.path.basename(p) for p in glob.glob(os.path.join(base, STEM + "*.csv")))
cur_names = sorted(os.path.basename(p) for p in glob.glob(os.path.join(cur, STEM + "*.csv")))
if names != cur_names:
    problems.append(f"file lists differ: only base {sorted(set(names) - set(cur_names))}, "
                    f"only current {sorted(set(cur_names) - set(names))}")
differ = [n for n in names if n in cur_names and md5(os.path.join(base, n)) != md5(os.path.join(cur, n))]
print(f"{len(names) - len(differ)} of {len(names)} CSVs byte-equal; differ: {differ}")
if differ or len(names) != 30:
    problems.append(f"{len(differ)} of {len(names)} CSVs differ, expected 0 of 30")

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


for suffix, allowed in (("rk2-5.html", set()), ("rk2-5_M15_counter.html", MARKER_TRACES),
                        ("rk2-5_M15_confluence.html", MARKER_TRACES)):
    fa, la = load_fig(glob.glob(os.path.join(base_charts, STEM + "*" + suffix))[0])
    fb, lb = load_fig(glob.glob(os.path.join(cur_charts, STEM + "*" + suffix))[0])
    ka, kb = keyed(fa), keyed(fb)
    changed = sorted(k for k in ka if k in kb and canon(ka[k]) != canon(kb[k]))
    shapes = (len(la.get("shapes", [])), len(lb.get("shapes", [])))
    print(f"  {suffix}: traces {len(fa)} -> {len(fb)}, shapes {shapes[0]} -> {shapes[1]}, "
          f"layout equal {canon(la) == canon(lb)}, changed traces {[k[0] for k in changed]}")
    for k in changed:
        pa, pb = points(ka[k]), points(kb[k])
        print(f"    {k[0]}: {len(ka[k]['x'])} -> {len(kb[k]['x'])} markers, {len(pa - pb)} gone, {len(pb - pa)} new")
    if set(ka) != set(kb) or canon(la) != canon(lb) or {k[0] for k in changed} - allowed:
        problems.append(f"{suffix}: more than the expected traces differs")

print("AS PREDICTED" if not problems else f"NOT AS PREDICTED: {len(problems)}")
for p in problems:
    print("  " + p)
sys.exit(1 if problems else 0)
