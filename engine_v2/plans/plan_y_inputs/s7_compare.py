"""PLAN_Y stage 2 S7 (the direction rule of the breakout patterns): the compare of a replay's outputs with the run
before it.

    PYTHONPATH=. PYTHONIOENCODING=utf-8 python engine_v2/plans/plan_y_inputs/s7_compare.py BASE_DEBUG CUR_DEBUG \
        BASE_CHARTS CUR_CHARTS

BASE = the S6 replay (a run of commit `874bb62`; `artifacts/replay/s6_ref` on the building machine).

Expected on the reference window (PLAN_Y sec. 10.8.4 "S7 as built"; the reads: `s7_direction_rule.txt`):
  - 26 of 30 CSVs byte-equal;
  - the H1 `*_final.csv`: 15 cells, all pattern columns, on rows 51, 337 and 810 (three of the window's H1 reads);
  - ONE read reaches the structure - confluence sub 2, cycle 1: M15 2609 pinbar down, 2610 a doji that closes lower
    (down by the rule), 2611 maru down = `continuous` on 2611. Its pullback CTS_CONFIRMED moves 2612 -> 2611
    (was `one_maru_continuous` 2611-2612), with its RANGE_STARTED and STATE_CHANGED; a RANGE_UPDATED appears on 2612.
    `*_M15_confluence_structure_events.csv` 1386 -> 1387 rows (3 gone, 4 new, all sub 2);
    `*_M15_confluence_kl_zones.csv` 2 cells (that cycle's CTS zone: `source_time`, and in its meta `confirmed_idx`
    and its one activation 2612 -> 2611);
    `*_M15_confluence_fib_lifecycle.csv` 1 cell (the same cycle's fib: `locked_at` 2612 -> 2611);
  - the H1 and counter charts: only the pattern-marker traces `struct:SUCCESS:+1 / -1`, `struct:CONFIRMED:+1 / -1`;
  - the confluence chart: those four, the two hover traces of that (hidden) sub CTS zone and its two shapes,
    which start one candle earlier (2025-12-24 02:45 instead of 03:00); trace and shape counts unchanged.
Exit 1 on anything else.
"""
import csv
import glob
import hashlib
import json
import os
import sys
from collections import Counter

sys.stdout.reconfigure(encoding="utf-8")
csv.field_size_limit(10 ** 9)
STEM = "NZD_USD_H1_2025-11-15_2026-01-20"
MARKER_TRACES = {"struct:SUCCESS:+1", "struct:SUCCESS:-1", "struct:CONFIRMED:+1", "struct:CONFIRMED:-1"}
EXPECTED_DIFFER = {"_final.csv", "_M15_confluence_fib_lifecycle.csv", "_M15_confluence_kl_zones.csv",
                   "_M15_confluence_structure_events.csv"}
PAT_COLUMNS = {"pat", "pat_dir", "pat_status", "pat_start_idx", "pat_end_idx", "pat_confirm_idx"}

base, cur, base_charts, cur_charts = sys.argv[1:5]
problems = []


def md5(p):
    with open(p, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def rows(folder, name):
    with open(os.path.join(folder, name), encoding="utf-8", newline="") as f:
        return list(csv.reader(f))


def suffix_of(name):
    """A table's name without the window and the run settings (`_final.csv` / `_raw.csv` carry no settings)."""
    return name.split("rk2-5", 1)[1] if "rk2-5" in name else name[len(STEM):]


def cells(name):
    """[(row number, column, before, after)] of a CSV whose row count is unchanged."""
    a, b = rows(base, name), rows(cur, name)
    if len(a) != len(b) or a[0] != b[0]:
        problems.append(f"{suffix_of(name)}: rows {len(a) - 1} -> {len(b) - 1} or another header")
        return []
    return [(i, h, x, y) for i, (ra, rb) in enumerate(zip(a[1:], b[1:])) for h, x, y in zip(a[0], ra, rb) if x != y]


names = sorted(os.path.basename(p) for p in glob.glob(os.path.join(base, STEM + "*.csv")))
cur_names = sorted(os.path.basename(p) for p in glob.glob(os.path.join(cur, STEM + "*.csv")))
if names != cur_names:
    problems.append(f"file lists differ: only base {sorted(set(names) - set(cur_names))}, "
                    f"only current {sorted(set(cur_names) - set(names))}")
differ = [n for n in names if n in cur_names and md5(os.path.join(base, n)) != md5(os.path.join(cur, n))]
print(f"{len(names) - len(differ)} of {len(names)} CSVs byte-equal; differ: {[suffix_of(n) for n in differ]}")
if {suffix_of(n) for n in differ} != EXPECTED_DIFFER or len(names) != 30:
    problems.append("another set of CSVs differs")
by_suffix = {suffix_of(n): n for n in names}

# ---- the H1 candle table: pattern columns only -----------------------------------------------------------------------
final = cells(by_suffix["_final.csv"])
print(f"  _final.csv: {len(final)} cells on rows {sorted({c[0] for c in final})}, columns {sorted({c[1] for c in final})}")
for i, h, x, y in final:
    print(f"      row {i} {h}: {x!r} -> {y!r}")
if len(final) != 15 or {c[0] for c in final} != {51, 337, 810} or {c[1] for c in final} - PAT_COLUMNS:
    problems.append("_final.csv: not the 15 pattern cells of rows 51, 337, 810")

# ---- the confluence lens: sub 2, cycle 1 -----------------------------------------------------------------------------
ev_a, ev_b = rows(base, by_suffix["_M15_confluence_structure_events.csv"]), rows(cur, by_suffix["_M15_confluence_structure_events.csv"])
set_a, set_b = set(map(tuple, ev_a[1:])), set(map(tuple, ev_b[1:]))
gone = [r for r in ev_a[1:] if tuple(r) not in set_b]
new = [r for r in ev_b[1:] if tuple(r) not in set_a]
head = ev_a[0]
sig = lambda r: (int(r[head.index("idx")]), r[head.index("type")])          # noqa: E731
print(f"  _M15_confluence_structure_events.csv: {len(ev_a) - 1} -> {len(ev_b) - 1} rows; gone {sorted(map(sig, gone))}, "
      f"new {sorted(map(sig, new))}")
if (len(ev_a) - 1, len(ev_b) - 1) != (1386, 1387) \
        or sorted(map(sig, gone)) != [(2612, "CTS_CONFIRMED"), (2612, "RANGE_STARTED"), (2612, "STATE_CHANGED")] \
        or sorted(map(sig, new)) != [(2611, "CTS_CONFIRMED"), (2611, "RANGE_STARTED"), (2611, "STATE_CHANGED"), (2612, "RANGE_UPDATED")] \
        or any("'sub_id': 2," not in r[head.index("meta")] for r in gone + new):
    problems.append("confluence structure events: not sub 2's three events moving 2612 -> 2611 + one RANGE_UPDATED")
cts = [r[head.index("meta")] for r in new if sig(r)[1] == "CTS_CONFIRMED"]
if not cts or "'via': 'continuous', 'pattern_anchor_idx': 2609, 'cycle_id': 1" not in cts[0]:
    problems.append("the moved CTS_CONFIRMED is not cycle 1's `continuous` from 2609")

# column -> the text swaps that turn the cell before into the cell after (None = any change)
for suffix, want in (("_M15_confluence_kl_zones.csv",
                      [("source_time", None),
                       ("meta", [("'confirmed_idx': 2612", "'confirmed_idx': 2611"),
                                 ("{'idx': 2612, 'active': True, 'reason': 'confirmed'}", "{'idx': 2611, 'active': True, 'reason': 'confirmed'}")])]),
                     ("_M15_confluence_fib_lifecycle.csv", [("meta", [("'locked_at': 2612", "'locked_at': 2611")])])):
    got = cells(by_suffix[suffix])
    print(f"  {suffix}: {len(got)} cells, columns {[c[1] for c in got]}")
    ok = [c[1] for c in got] == [w[0] for w in want] and len({c[0] for c in got}) == 1
    for (_, h, x, y), (_, swaps) in zip(got, want):
        if swaps is not None:
            swapped = x
            for before, after in swaps:
                ok = ok and swapped.count(before) == 1
                swapped = swapped.replace(before, after)
            ok = ok and swapped == y
        print(f"      {h}: {x[:110]!r} -> {y[:110]!r}")
    if not ok:
        problems.append(f"{suffix}: not the one row's expected cells")

# ---- the charts ------------------------------------------------------------------------------------------------------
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


for suffix, allowed, moved_shapes in (("rk2-5.html", MARKER_TRACES, 0), ("rk2-5_M15_counter.html", MARKER_TRACES, 0),
                                      ("rk2-5_M15_confluence.html", MARKER_TRACES | {"M15 KL zone"}, 2)):
    fa, la = load_fig(glob.glob(os.path.join(base_charts, STEM + "*" + suffix))[0])
    fb, lb = load_fig(glob.glob(os.path.join(cur_charts, STEM + "*" + suffix))[0])
    ka, kb = keyed(fa), keyed(fb)
    changed = sorted(k for k in ka if k in kb and canon(ka[k]) != canon(kb[k]))
    sa, sb = Counter(map(canon, la.get("shapes", []))), Counter(map(canon, lb.get("shapes", [])))
    s_gone, s_new = list((sa - sb).elements()), list((sb - sa).elements())
    rest_equal = canon({k: v for k, v in la.items() if k != "shapes"}) == canon({k: v for k, v in lb.items() if k != "shapes"})
    print(f"  {suffix}: traces {len(fa)} -> {len(fb)}, shapes {sum(sa.values())} -> {sum(sb.values())} "
          f"({len(s_gone)} gone, {len(s_new)} new), layout otherwise equal {rest_equal}, "
          f"changed traces {dict(Counter(k[0] for k in changed))}")
    for k in changed:
        if k[0] in MARKER_TRACES:
            pa, pb = points(ka[k]), points(kb[k])
            print(f"    {k[0]}: {len(ka[k]['x'])} -> {len(kb[k]['x'])} markers, {len(pa - pb)} gone, {len(pb - pa)} new")
        else:
            keys = sorted(a for a in set(ka[k]) | set(kb[k]) if canon(ka[k].get(a)) != canon(kb[k].get(a)))
            print(f"    {k[0]} #{k[1]}: {keys}; group {ka[k].get('legendgroup')}, visible {ka[k].get('visible')}")
            if keys != ["customdata"] or ka[k].get("legendgroup") != "sub_cts_zones":
                problems.append(f"{suffix}: {k} differs in more than a hidden sub CTS zone's hover data")
    for s in s_gone + s_new:
        d = json.loads(s)
        print(f"    shape {'-' if s in s_gone else '+'} {d['type']} from {d['x0']} (group {d.get('legendgroup')}, visible {d.get('visible')})")
    shapes_ok = (len(s_gone), len(s_new)) == (moved_shapes, moved_shapes) and all(
        json.loads(s).get("legendgroup") == "sub_cts_zones" and json.loads(s)["x0"].startswith(day)
        for group, day in ((s_gone, "2025-12-24T03:00"), (s_new, "2025-12-24T02:45")) for s in group)
    if set(ka) != set(kb) or not rest_equal or not shapes_ok or {k[0] for k in changed} - allowed \
            or sum(k[0] == "M15 KL zone" for k in changed) not in (0, 2):
        problems.append(f"{suffix}: more than the expected traces / shapes differs")

print("AS PREDICTED" if not problems else f"NOT AS PREDICTED: {len(problems)}")
for p in problems:
    print("  " + p)
sys.exit(1 if problems else 0)
