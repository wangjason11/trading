"""PLAN_Y stage 2, S9 the default (2026-12-26): the replay of the engine with the trend-side watch sets ON by default
against the saved baseline S_Y8 - every table, keyed.

Run from the repo root after a replay:
  PYTHONIOENCODING=utf-8 python engine_v2/plans/plan_y_inputs/s9_flip_compare.py BASE_SAVE_DIR [CUR_DEBUG_DIR] > engine_v2/plans/plan_y_inputs/s9_flip_compare.txt
"""
import ast
import collections
import glob
import hashlib
import os
import sys

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
BASE = sys.argv[1].rstrip("/\\") + "/"
CUR = (sys.argv[2] if len(sys.argv) > 2 else "artifacts/debug").rstrip("/\\") + "/"
PRE = os.path.basename(glob.glob(BASE + "*_raw.csv")[0])[: -len("raw.csv")]
WATCH = ("BREAKOUT_WATCH_START", "BREAKOUT_WATCH_END")
EDGE = ("RANGE_UPDATED", "CTS_THRESHOLD_UPDATED")


def rd(p):
    return pd.read_csv(p, dtype=str, keep_default_na=False)


def md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()


names = sorted(os.path.basename(f)[len(PRE):] for f in glob.glob(BASE + PRE + "*.csv"))
differ = [n for n in names if md5(BASE + PRE + n) != md5(CUR + PRE + n)]
print(f"baseline {BASE}\n{len(names)} tables, {len(names) - len(differ)} byte-equal, {len(differ)} differ:")
for n in differ:
    print("  ", n)

print("\n== the event tables ==")
for n in [n for n in differ if n.endswith("structure_events.csv")]:
    a, b = rd(BASE + PRE + n), rd(CUR + PRE + n)
    cols = list(a.columns)
    assert cols == list(b.columns), n
    ca, cb = collections.Counter(a["type"]), collections.Counter(b["type"])
    print(f"\n{n}: {len(a)} -> {len(b)} rows")
    for t in sorted(set(ca) | set(cb)):
        if ca[t] != cb[t]:
            print(f"   {t}: {ca[t]} -> {cb[t]}")
    rest_a = a[~a["type"].isin(WATCH + EDGE)]
    rest_b = b[~b["type"].isin(WATCH + EDGE)]
    ma = collections.Counter(map(tuple, rest_a.values.tolist()))
    mb = collections.Counter(map(tuple, rest_b.values.tolist()))
    gone, new = list((ma - mb).elements()), list((mb - ma).elements())
    print(f"   every row that is not a watch row or an edge move ({len(rest_a)} rows): {len(gone)} gone, {len(new)} new")
    for r in gone[:6]:
        print("      gone:", dict(zip(cols, r)))
    for r in new[:6]:
        print("      new: ", dict(zip(cols, r)))
    w = b[b["type"] == "BREAKOUT_WATCH_END"]
    out = collections.Counter(ast.literal_eval(m).get("outcome") for m in w["meta"])
    print(f"   breakout watches: {int((b['type'] == 'BREAKOUT_WATCH_START').sum())} opened; ended: {dict(out)}")
    for t in EDGE:
        ea = collections.Counter(map(tuple, a[a["type"] == t].drop(columns=["meta"]).values.tolist()))
        eb = collections.Counter(map(tuple, b[b["type"] == t].drop(columns=["meta"]).values.tolist()))
        print(f"   {t}: {sum(ea.values())} -> {sum(eb.values())} rows; {sum((ea & eb).values())} the same (candle + price), "
              f"{sum((ea - eb).values())} only before, {sum((eb - ea).values())} only now")

print("\n== the KL zone tables ==")
for n in [n for n in differ if n.endswith("kl_zones.csv")]:
    a, b = rd(BASE + PRE + n), rd(CUR + PRE + n)
    assert list(a.columns) == list(b.columns) and len(a) == len(b), n
    print(f"\n{n}: {len(a)} zones")
    for i in range(len(a)):
        cs = [c for c in a.columns if a[c][i] != b[c][i]]
        if not cs:
            continue
        ident = {c: a[c][i] for c in a.columns if c in ("sub_id", "structure_id", "cycle_id", "source_kind", "side", "top", "bottom", "start_idx", "end_idx")}
        line = f"   zone {ident}: differs in {cs}"
        if cs == ["meta"]:
            x, y = ast.literal_eval(a["meta"][i]), ast.literal_eval(b["meta"][i])
            ks = [k for k in sorted(set(x) | set(y)) if x.get(k) != y.get(k)]
            line += f" keys {ks}"
            if "bounds_steps" in ks:
                sx, sy = x["bounds_steps"], y["bounds_steps"]
                same_final = (sx[-1]["top"], sx[-1]["bottom"]) == (sy[-1]["top"], sy[-1]["bottom"])
                when = lambda s: [st.get("expanded_idx", st.get("base_idx")) for st in s]
                line += f" | steps {len(sx)} -> {len(sy)}; final bounds equal: {same_final}; step candles {when(sx)} -> {when(sy)}"
        print(line)

print("\n== the H1 candle table ==")
if "final.csv" in differ:
    a, b = rd(BASE + PRE + "final.csv"), rd(CUR + PRE + "final.csv")
    assert list(a.columns) == list(b.columns) and len(a) == len(b)
    for c in a.columns:
        m = a[c] != b[c]
        if m.any():
            print(f"   {c}: {int(m.sum())} of {len(a)} candles")
