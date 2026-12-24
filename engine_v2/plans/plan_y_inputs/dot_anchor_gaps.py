"""PLAN_Y §8.2 1c-3 (b) — how far the stage-1b event dots (at the MOMENT) sit from the anchors the MS lines run through:
every CTS_ESTABLISHED / CTS_CONFIRMED / BOS_CONFIRMED of S_X1 (H1 + each unique sub), gap = moment - anchor in candles of
the structure's own TF.

Run (repo root): PYTHONPATH=. python engine_v2/plans/plan_y_inputs/dot_anchor_gaps.py > engine_v2/plans/plan_y_inputs/dot_anchor_gaps.txt
"""
import ast
from pathlib import Path

import pandas as pd

S = Path("artifacts/commits/week9-entries-decisions/20261028_195331_ebbf223")
PRE = "NZD_USD_H1_2025-11-15_2026-01-20_sd-1_eps0p0001_rk2-5"
KEYS = {"CTS_ESTABLISHED": "cts_anchor_idx", "CTS_CONFIRMED": "cts_anchor_idx", "BOS_CONFIRMED": "bos_anchor_idx"}

out, seen = [], set()
for layer, tag, own in (("H1", "", "structure_id"), ("M15", "_M15_confluence", "sub_id"), ("M15", "_M15_counter", "sub_id")):
    for r in pd.read_csv(S / f"{PRE}{tag}_structure_events.csv").itertuples():
        if r.type not in KEYS:
            continue
        m = ast.literal_eval(r.meta)
        key = (layer, m[own], m["cycle_id"], r.type)
        if key not in seen:                              # the other lens's copy is the same unique sub
            seen.add(key)
            out.append((layer, r.type, int(r.idx) - int(m[KEYS[r.type]])))
d = pd.DataFrame(out, columns=["layer", "event", "gap"])
print("Dots per layer and event: n, how many are off their anchor's candle, the median and largest gap (candles)")
print(d.groupby(["layer", "event"])["gap"].agg(n="count", off=lambda s: int((s > 0).sum()), median="median", largest="max"))
