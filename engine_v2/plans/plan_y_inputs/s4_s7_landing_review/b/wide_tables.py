"""Every table the pipeline returns, before against after, per window - not only the events / KL / POI / sids tables
the measurement tools compare. Uses the tool's own `run` (its "before" swap) with a wider `outputs`.

    cd <tree>; PYTHONPATH=. python wide_tables.py prb BASE WORK...      (pattern_reads_between.py, S5-S7)
    cd <tree>; PYTHONPATH=. python wide_tables.py s4 - WORK...          (s4_first_success.py)
Writes nothing but stdout (the tool's hand_over_pick writes pick.json into WORK: scratch copies only).
"""
import re
import sys
from collections import Counter
from pathlib import Path

sys.dont_write_bytecode = True
sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd

which, base, works = sys.argv[1], sys.argv[2], sys.argv[3:]
if which == "prb":
    import engine_v2.plans.plan_y_inputs.pattern_reads_between as tool
else:
    import engine_v2.plans.plan_y_inputs.s4_first_success as tool

TOOL_TABLES = {"H1 events", "H1 kl", "H1 poi"} | {f"{l} {n}" for l in ("confluence", "counter") for n in ("events", "kl", "poi", "subs")}
RENAME = {"structure_events": "events", "kl_zones": "kl", "poi_zones": "poi", "sids": "subs"}
HEX = re.compile(r" at 0x[0-9A-Fa-f]+")


def norm(x):
    return HEX.sub("", repr(x))


def table(v):
    if isinstance(v, dict):
        return [norm(i) for i in sorted(v.items(), key=repr)]
    if isinstance(v, (list, tuple)):
        return [norm(i) for i in v]
    return None


def wide(res):
    out = {}
    for name, attrs in [("H1", res.df.attrs), ("H1(meta)", res.meta)] + [(l, d.attrs) for l, d in (res.meta.get("sub_lens_dfs") or {}).items()]:
        for k, v in attrs.items():
            if k in ("timing", "notes", "sub_lens_dfs", "lower_tf_results"):
                continue
            t = table(v)
            if t is not None:
                out[f"{name} {RENAME.get(k, k)}"] = t
    for name, df in [("H1", res.df)] + list((res.meta.get("sub_lens_dfs") or {}).items()):
        for c in df.columns:
            out[f"{name} column:{c}"] = [repr(x) for x in df[c].tolist()]
    return out


tool.outputs = wide
old = tool.base_rules(base) if which == "prb" else None
for w in works:
    a, _ = tool.run(Path(w), old, True) if which == "prb" else tool.run(Path(w), True)
    b, _ = tool.run(Path(w), old, False) if which == "prb" else tool.run(Path(w), False)
    print(f"== {Path(w).name}: {len(a)} tables / columns compared")
    for k in sorted(set(a) | set(b)):
        if a.get(k) == b.get(k):
            continue
        if " column:" in k:
            n = sum(x != y for x, y in zip(a[k], b[k])) if len(a[k]) == len(b[k]) else -1
            print(f"   {k}: {n} cells")
            continue
        ca, cb = Counter(a.get(k, [])), Counter(b.get(k, []))
        mark = "" if k in TOOL_TABLES else "   <-- NOT among the tool's tables"
        print(f"   {k}: {len(a.get(k, []))} -> {len(b.get(k, []))} rows; {sum((ca - cb).values())} only before, {sum((cb - ca).values())} only after{mark}")
print("done")
