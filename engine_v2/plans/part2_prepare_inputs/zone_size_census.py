"""Week 9 Part 2 /prepare: KL + POI zone sizes (pips) per lens on a save, + the H1 candle range / ATR14 reference.

Usage: python engine_v2/plans/part2_prepare_inputs/zone_size_census.py <save folder>
Replaces plan_n_inputs/audit_census.py for the size part (that script's Naming-Standard checks read a pre-PLAN_U
bounds-step format and raise KeyError 'start_idx' on S_X1).
"""
import ast
import statistics as st
import sys
from pathlib import Path

import pandas as pd

SAVE = Path(sys.argv[1])
RAW = "NZD_USD_H1_2025-11-15_2026-01-20"
P = RAW + "_sd-1_eps0p0001_rk2-5"
LENSES = {"H1": P, "confluence": P + "_M15_confluence", "counter": P + "_M15_counter"}
PIP = 1e-4


def q(vals):
    if not vals:
        return "n=0"
    s = sorted(vals)
    n = len(s)
    pct = lambda p: s[min(n - 1, int(round(p * (n - 1))))]
    return (f"n={n:>2} min={s[0]:5.1f} p25={pct(.25):5.1f} med={st.median(s):5.1f} p75={pct(.75):5.1f} "
            f"p90={pct(.9):5.1f} max={s[-1]:5.1f}")


for lens, pre in LENSES.items():
    print(f"===== {lens}")
    kl = pd.read_csv(SAVE / f"{pre}_kl_zones.csv")
    kl["m"] = kl["meta"].map(ast.literal_eval)
    for kind in ("BOS", "CTS"):
        sub = kl[kl["source_kind"] == kind]
        final = [(r.top - r.bottom) / PIP for r in sub.itertuples()]
        init = []
        for r in sub.itertuples():
            st0 = r.m["bounds_steps"][0]
            init.append((st0["top"] - st0["bottom"]) / PIP)
        exp_zones = sum(1 for r in sub.itertuples() if len(r.m["bounds_steps"]) > 1)
        print(f"  KL {kind} final : {q(final)}   (expanded zones {exp_zones})")
        print(f"  KL {kind} INIT  : {q(init)}")
    poi = pd.read_csv(SAVE / f"{pre}_poi_zones.csv")
    print(f"  POI          : {q([(r.top - r.bottom) / PIP for r in poi.itertuples()])}")

raw = pd.read_csv(SAVE / f"{RAW}_raw.csv")
rng = ((raw["h"] - raw["l"]) / PIP).tolist()
tr = pd.concat([raw["h"] - raw["l"], (raw["h"] - raw["c"].shift()).abs(), (raw["l"] - raw["c"].shift()).abs()],
               axis=1).max(axis=1)
atr = (tr.rolling(14).mean() / PIP).dropna().tolist()
print("===== H1 reference")
print(f"  candle range : {q(rng)}")
print(f"  ATR14        : {q(atr)}")
