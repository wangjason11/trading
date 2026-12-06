"""Thesis Appendix B, "The entry proximity trigger's candles and distances" — the worked example on S_X1: the OQ-2
census (`oq2_entry_zones_example.py`, every BOS / POI zone through the lock-at-window rule) re-run with the entry
proximity trigger's distance and its wick / close test varied, on M15 candles (5M candles do not exist yet — Part
2a). Everything else as in the OQ-2 script (illustrative defaults listed there).

Per variant: windows opened, skipped (no RR >= 3 target at the lock), filled, TP / stop / open, the sum of R; and vs
the baseline (8 p for an H1 zone / 5 p for an M15 zone, wick — each zone TF's own sd / opp_sd proximity distance):
the zones whose lock moment / TP target / outcome differ.

Usage (repo root): python engine_v2/plans/thesis_oq_inputs/oq3_entry_trigger_variants.py <save> <h1 dump json> <m15 csv>
"""
import contextlib
import io
import runpy
import sys
from pathlib import Path

import pandas as pd

SCRIPT = str(Path(__file__).with_name("oq2_entry_zones_example.py"))
BASE_ARGS = sys.argv[1:4]
VARIANTS = [("8 / 5 wick (baseline)", 8, 5, "wick"), ("5 / 5 wick", 5, 5, "wick"), ("3 / 3 wick", 3, 3, "wick"),
            ("1 / 1 wick", 1, 1, "wick"), ("8 / 5 close", 8, 5, "close"), ("3 / 3 close", 3, 3, "close")]


def run(h1p, m15p, mode):
    sys.argv = [SCRIPT, *BASE_ARGS, str(h1p), str(m15p), mode]
    with contextlib.redirect_stdout(io.StringIO()):
        g = runpy.run_path(SCRIPT, run_name="__main__")
    return g["df"].set_index("zone")


res = {name: run(h, m, mode) for name, h, m, mode in VARIANTS}
base = res[VARIANTS[0][0]]
rows = []
for name, df in res.items():
    traded = df[df["outcome"].isin(["TP", "STOP", "open at data end"])]
    both = df.index.intersection(base.index)
    rows.append(dict(variant=name, windows=int((df["window"] != "-").sum()),
                     skipped=int(df["outcome"].str.startswith("SKIP").sum()),
                     not_filled=int(df["outcome"].str.startswith("not filled").sum()),
                     filled=len(traded), tp=int((traded["outcome"] == "TP").sum()),
                     stop=int((traded["outcome"] == "STOP").sum()),
                     open=int((traded["outcome"] == "open at data end").sum()), sum_R=round(traded["R"].sum(), 2),
                     R_with=round(traded[traded["trend"] == "WITH"]["R"].sum(), 2),
                     R_against=round(traded[traded["trend"] == "AGAINST"]["R"].sum(), 2),
                     lock_moved=int((df.loc[both, "window"] != base.loc[both, "window"]).sum()),
                     tp_changed=int((df.loc[both, "tp"] != base.loc[both, "tp"]).sum()),
                     outcome_changed=int((df.loc[both, "outcome"] != base.loc[both, "outcome"]).sum())))
pd.set_option("display.width", 250)
print("S_X1 — the entry proximity trigger varied (M15 candles; distances = H1 zone / M15 zone, in pips)\n")
print(pd.DataFrame(rows).to_string(index=False))
cols = ["window", "tp", "rr", "fill", "outcome", "R"]
for name, df in res.items():
    if df is base:
        continue
    diff = [z for z in base.index if z in df.index and (df.loc[z, "outcome"] != base.loc[z, "outcome"]
                                                         or df.loc[z, "tp"] != base.loc[z, "tp"])]
    print(f"\n=== {name}: {len(diff)} zones whose outcome or TP differ from the baseline")
    for z in diff:
        b, v = base.loc[z], df.loc[z]
        print(f"  {z:22s} {b['trend']:7s} base: win {b['window']} {b['outcome']:24s} R {b['R']:5.2f} | "
              f"variant: win {v['window']} {v['outcome']:24s} R {v['R']:5.2f}  tp {v['tp']}")
