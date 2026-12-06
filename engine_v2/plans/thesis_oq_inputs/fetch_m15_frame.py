"""Thesis open questions (STRATEGY_THESIS Appendix B): the M15 frame of S_X1 (index -> time + OHLC), fetched the way
`orchestrator._run_multi_tf_dual` fetches it (`data_bridge.fetch_lower_tf_data(pair, "M15", h1 first, h1 last)`), so
an M15 entity-absolute index in the lens CSVs (a zone's `confirmed_idx` / `end_idx`) can be put on the clock — the
lens CSVs carry no M15 times except the zones' `start_time` (= the base / IC candle, a HISTORICAL field, not the moment
the zone became known). Verified against every (base_idx, start_time) / (ic_idx, start_time) pair in the save.

Usage (repo root): python engine_v2/plans/thesis_oq_inputs/fetch_m15_frame.py <save dir> <out.csv>
"""
import ast
import sys
from pathlib import Path

import pandas as pd

from engine_v2.multitf.data_bridge import fetch_lower_tf_data

SAVE, OUT = Path(sys.argv[1]), Path(sys.argv[2])
RAW = "NZD_USD_H1_2025-11-15_2026-01-20"
P = RAW + "_sd-1_eps0p0001_rk2-5"
h1 = pd.read_csv(SAVE / f"{RAW}_raw.csv")
h1["time"] = pd.to_datetime(h1["time"], utc=True)
m15 = fetch_lower_tf_data("NZD_USD", "M15", h1["time"].iloc[0], h1["time"].iloc[-1]).reset_index(drop=True)
m15["time"] = pd.to_datetime(m15["time"], utc=True)
m15 = m15[["time", "o", "h", "l", "c", "volume"]]

ok = bad = 0
for lens in ("confluence", "counter"):
    for f, key in (("kl_zones", "base_idx"), ("poi_zones", "ic_idx")):
        d = pd.read_csv(SAVE / f"{P}_M15_{lens}_{f}.csv")
        for r in d.itertuples():
            i = int(ast.literal_eval(r.meta)["base_idx"]) if key == "base_idx" else int(r.ic_idx)
            same = i < len(m15) and m15["time"].iloc[i] == pd.Timestamp(r.start_time)
            ok += same
            bad += not same
print(f"[m15] {len(m15)} candles {m15['time'].iloc[0]} .. {m15['time'].iloc[-1]}; index check {ok} ok / {bad} bad")
if bad:
    sys.exit("index -> time mapping does NOT match the save")
m15.to_csv(OUT, index_label="idx")
print(f"[m15] -> {OUT}")
