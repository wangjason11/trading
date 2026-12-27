"""PLAN_Y stage 2, S9: WHICH FIELDS of the zone and fib tables differ with the trend-side switch on, per window, and
the watches counted once per structure (a sub on both M15 lenses is in both lens tables).

    python engine_v2/plans/plan_y_inputs/s9_build_fields.py OUTROOT     # OUTROOT = the folder s9_build_measure.py all wrote
"""
import ast, sys, glob
from collections import Counter
from pathlib import Path
import pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
root = Path(sys.argv[1])
def lit(x):
    try: return ast.literal_eval(x) if isinstance(x, str) else x
    except Exception: return x
tot = Counter(); uniq = Counter()
for off in sorted(root.glob("*_sw0")):
    on = Path(str(off)[:-1] + "1")
    print("=====", off.name[:-4])
    seen = set()
    for n in sorted(p.name for p in on.glob("*structure_events.csv")):
        p = on / n
        if p.stat().st_size < 5: continue
        e = pd.read_csv(p)
        for r in e[e.type == "BREAKOUT_WATCH_START"].itertuples():
            m = lit(r.meta); k = (n[:2] == "H1", m.get("sub_id"), r.idx)
            tot["start rows"] += 1
            if k not in seen: seen.add(k); uniq["watches"] += 1
        seen_e = set()
        for r in e[e.type == "BREAKOUT_WATCH_END"].itertuples():
            m = lit(r.meta); k = (n[:2] == "H1", m.get("sub_id"), m["pattern_anchor_idx"])
            if (off.name, k) not in seen_e and ("E", k) not in seen: seen.add(("E", k)); uniq[m["outcome"]] += 1
    for kind in ("kl_zones", "fib_lifecycle"):
        for n in sorted(p.name for p in off.glob(f"*{kind}.csv")):
            if (off / n).stat().st_size < 5: continue
            a, b = pd.read_csv(off / n), pd.read_csv(on / n)
            if a.equals(b): continue
            fields = Counter(); rows = 0
            if len(a) != len(b):
                print(f"  {n}: ROW COUNT {len(a)} -> {len(b)}"); continue
            for (_, x), (_, y) in zip(a.iterrows(), b.iterrows()):
                d = False
                for c in a.columns:
                    if c == "meta":
                        mx, my = lit(x[c]), lit(y[c])
                        for k in set(mx) | set(my):
                            if mx.get(k) != my.get(k):
                                d = True
                                if k == "bounds_steps":
                                    sx, sy = mx[k], my[k]
                                    same_final = (sx[-1].get("top"), sx[-1].get("bottom")) == (sy[-1].get("top"), sy[-1].get("bottom"))
                                    fields[f"meta.bounds_steps ({'same final bounds' if same_final else 'FINAL BOUNDS DIFFER'}; steps {'fewer' if len(sy) < len(sx) else 'same count' if len(sy) == len(sx) else 'MORE'})"] += 1
                                else:
                                    fields[f"meta.{k}"] += 1
                    elif not (x[c] == y[c] or (x[c] != x[c] and y[c] != y[c])):
                        d = True; fields[c] += 1
                        if kind == "fib_lifecycle": fields[f"   {c}: {x[c]} -> {y[c]}"] += 1
                rows += d
            print(f"  {n}: {rows} of {len(a)} rows differ; by field: {dict(fields)}")
print("\nall five windows:", dict(tot), "| counted once per structure:", dict(uniq))
