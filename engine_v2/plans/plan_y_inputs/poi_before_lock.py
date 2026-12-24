"""PLAN_Y stage 2, design point 3 (sec. 10.5): between a POI's first activation and its cycle's fib LOCK (the cycle's
CTS confirmed - until then the CTS anchor can still extend and the IC pick can change), how close does price come to
the POI? Read from a save's CSVs (default S_X1).

    PYTHONIOENCODING=utf-8 python engine_v2/plans/plan_y_inputs/poi_before_lock.py [SAVE_DIR]
"""
import ast
import sys
from pathlib import Path

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
SAVE = Path(sys.argv[1] if len(sys.argv) > 1 else "artifacts/commits/week9-entries-decisions/20261028_195331_ebbf223")
PRE = "NZD_USD_H1_2025-11-15_2026-01-20_sd-1_eps0p0001_rk2-5"
h1 = pd.read_csv(SAVE / "NZD_USD_H1_2025-11-15_2026-01-20_raw.csv")
m15 = pd.read_csv("engine_v2/plans/thesis_oq_inputs/m15_candles_S_X1.csv")
rows, seen = [], set()
for tag, candles, window in (("", h1, 8.0), ("_M15_confluence", m15, 5.0), ("_M15_counter", m15, 5.0)):
    poi = pd.read_csv(SAVE / f"{PRE}{tag}_poi_zones.csv")
    fib = pd.read_csv(SAVE / f"{PRE}{tag}_fib_lifecycle.csv")
    locks = {}
    for _, f in fib.iterrows():
        fm = ast.literal_eval(f["meta"])
        locks[(fm.get("sub_id"), int(f["structure_id"]), int(f["cycle_id"]))] = fm.get("locked_at")
    for _, p in poi.iterrows():
        m = ast.literal_eval(p["meta"])
        key = (m.get("sub_id"), int(p["structure_id"]), int(p["cycle_id"]))
        if (tag[:4], key) in seen or not m.get("activation_history"):
            continue
        seen.add((tag[:4], key))
        first, lock, end = int(m["activation_history"][0]["idx"]), locks.get(key), m.get("end_idx")
        hi = min(x for x in (lock, end, len(candles) - 1) if x is not None)
        g = candles.iloc[first:int(hi) + 1]
        sell = p["side"] == "sell"
        gap = ((p["bottom"] - g["h"].max()) if sell else (g["l"].min() - p["top"])) * 1e4 if len(g) else float("nan")
        name = ("H1" if not tag else f"M15 sub {m.get('sub_id')}") + f" s{key[1]} c{key[2]}"
        rows.append(dict(poi=name, side=p["side"], bottom=p["bottom"], top=p["top"], first_active=first, fib_locked=lock,
                         candles_before_lock=(None if lock is None else int(lock) - first), nearest_pips=round(gap, 1),
                         inside_entry_window=bool(gap <= window)))
out = pd.DataFrame(rows)
pd.set_option("display.width", 250)
print(f"save {SAVE.name}: {len(out)} POIs with an activation (a sub's POI counted once)\n")
print(out.to_string(index=False))
b = out[out["candles_before_lock"].fillna(0) > 0]
print(f"\nactive BEFORE the fib locked: {len(b)} of {len(out)}; price inside the entry window (8 pips H1 zone / 5 pips M15 zone) "
      f"before the lock: {int(b['inside_entry_window'].sum())}")
