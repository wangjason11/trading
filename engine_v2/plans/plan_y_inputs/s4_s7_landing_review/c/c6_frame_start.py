"""Reviewer C, script 6 - the START of a frame, with the candle types held equal (what the floor seed does in a replay):
the same market candles read (a) deep inside a longer frame, (b) as the first rows of a frame that starts there.
`compute_candle_features`: the seed fills only the floor windows - 'the prior-maru pool, big flags and volume features
stay this frame's'."""
import sys
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, pandas as pd
from engine_v2.features.candle_params import CandleParams
from engine_v2.features.candles_v2 import compute_candle_features
from engine_v2.patterns.structure_patterns import BreakoutPatterns, _ROW_NAMES
READ = [n for n in _ROW_NAMES if n != "agreed"]
h1 = pd.read_csv("artifacts/debug/NZD_USD_H1_2025-11-15_2026-01-20_raw.csv"); h1["time"] = pd.to_datetime(h1["time"], utc=True)
m15 = pd.read_csv("engine_v2/plans/thesis_oq_inputs/m15_candles_S_X1.csv").drop(columns=["idx"]); m15["time"] = pd.to_datetime(m15["time"], utc=True)
for lab, raw in (("H1", h1), ("M15", m15.iloc[:2000].copy())):
    full = compute_candle_features(raw, CandleParams())
    floors = full["pinbar_body_floor"].to_numpy()
    tot_rows = tot_ans = n_ans = 0; worst = 0; row0 = 0; starts = list(range(150, len(raw) - 300, 37))
    ex = []
    for s in starts:
        ref = full.iloc[s:s + 120].reset_index(drop=True)
        suf = compute_candle_features(raw.iloc[s:s + 120].reset_index(drop=True), CandleParams(), body_floor=floors[s:s + 120])
        assert (ref["candle_type"].to_numpy() == suf["candle_type"].to_numpy()).all()
        m = np.ones(len(ref), bool)
        for col in READ:
            x, y = ref[col].to_numpy(), suf[col].to_numpy()
            m &= (np.isclose(x.astype(float), y.astype(float), equal_nan=True) if x.dtype.kind in "fb" or x.dtype.kind == "i" else (x == y))
        d = np.flatnonzero(~m)
        tot_rows += len(d); worst = max(worst, int(d.max()) if len(d) else -1)
        row0 += int(ref.at[0, "vol_dir"] != suf.at[0, "vol_dir"])
        a, b = BreakoutPatterns(ref), BreakoutPatterns(suf)
        for i in range(40):
            for dd in (1, -1):
                n_ans += 1
                e1, e2 = a.detect_best_for_anchor(i, dd, None), b.detect_best_for_anchor(i, dd, None)
                if e1 != e2:
                    tot_ans += 1
                    if len(ex) < 4: ex.append((s, i, dd, None if e1 is None else (e1.name, e1.status.value), None if e2 is None else (e2.name, e2.status.value)))
    print(f"[{lab}] {len(starts)} frame starts: rows whose read columns differ {tot_rows} (the furthest: row {worst}); row 0's vol_dir differs on {row0} starts;"
          f" watch answers (first candle in rows 0..39, T=None, both directions) that differ: {tot_ans} of {n_ans}")
    print("     e.g. (start, first candle, direction, inside the longer frame, as the frame's own start):", ex)
