"""Reviewer C, script 8 - the candle rows of two NOTE examples (real candles, features by apply_candle_classification, no seed)."""
import sys
sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd
from engine_v2.features.candle_classifier import apply_candle_classification
from engine_v2.patterns.structure_patterns import BreakoutPatterns, PATTERN_ORDER
h1 = pd.read_csv("artifacts/debug/NZD_USD_H1_2025-11-15_2026-01-20_raw.csv"); h1["time"] = pd.to_datetime(h1["time"], utc=True)
m15 = pd.read_csv("engine_v2/plans/thesis_oq_inputs/m15_candles_S_X1.csv").drop(columns=["idx"]); m15["time"] = pd.to_datetime(m15["time"], utc=True)
cols = ["time", "o", "h", "l", "c", "candle_type", "direction", "vol_dir", "is_big_normal_as0", "is_big_normal_as1", "is_big_normal_as2", "is_big_maru_as0"]
dh = apply_candle_classification(h1).df; dm = apply_candle_classification(m15).df
print("1. `continuous` pending on its second candle with its third-candle FAIL already certain - H1 first candle 6, up")
print(dh.loc[6:8, cols].to_string())
bp = BreakoutPatterns(dh)
print("   status at k=6,7,8:", [bp.status_at("continuous", 6, 1, None, k) for k in (6, 7, 8)], " continuous(6,+1):", bp.continuous(6, 1, None))
print("   shape:", bp._continuous_shape(bp._row(6), bp._row(7)))
print()
print("2. a later first candle succeeds first (S10's shape) - M15 first candle 860 vs 861, up, T=None")
print(dm.loc[859:863, cols].to_string())
bp = BreakoutPatterns(dm)
for i in (860, 861):
    ev = bp.detect_best_for_anchor(i, 1, None)
    print(f"   watch from {i}:", None if ev is None else (ev.name, ev.status.value, "end", ev.end_idx, "confirm", ev.confirmation_idx),
          {p: [bp.status_at(p, i, 1, None, k) for k in range(i, 864)] for p in PATTERN_ORDER})
