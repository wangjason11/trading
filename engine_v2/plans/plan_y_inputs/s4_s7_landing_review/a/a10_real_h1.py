"""Reviewer A: real candles (READ-ONLY: the saved S7 reference replay's H1 `*_final.csv`, features included).
 (1) the frame's first row: vol_dir;
 (2) the range-candle test at market_structure.py:1089-1091 reads the RAW candle direction: on how many candles would
     the agreed direction answer otherwise (either structure direction)?
 (3) `continuous` shape 2, condition 2 (within 1.5 pips): closes EXACTLY 15 ticks from the first candle's extreme, and
     what the float test says about them.
"""
import sys
import numpy as np, pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
from engine_v2.features.candles_v2 import agreed_direction, AGREED_SPLIT
from engine_v2.patterns.structure_patterns import BreakoutPatterns, in_direction

df = pd.read_csv("artifacts/replay/s7_ref/debug/NZD_USD_H1_2025-11-15_2026-01-20_final.csv")
print(f"H1 final.csv: {len(df)} candles; has vol_dir {'vol_dir' in df.columns}, direction {'direction' in df.columns}")
print(f"(1) row 0: time {df.loc[0, 'time']} direction {int(df.loc[0, 'direction'])} vol_dir {int(df.loc[0, 'vol_dir'])}")
ag = agreed_direction(df["direction"].to_numpy(), df["vol_dir"].to_numpy())
split = int((ag == AGREED_SPLIT).sum()); vdoji = int(((df["direction"] == 0) & (df["vol_dir"] != 0)).sum())
print(f"    split candles {split}, volume-only dojis {vdoji}, true dojis {int(((df['direction'] == 0) & (df['vol_dir'] == 0)).sum())}")
print("(2) the range-candle test `(pinbar and direction == sd) or (direction != sd)`: raw candle direction vs agreed direction")
for sd in (1, -1):
    d = df["direction"].to_numpy(); pin = (df["candle_type"] == "pinbar").to_numpy()
    raw = (pin & (d == sd)) | (d != sd)
    agr = (pin & (ag == sd)) | (ag != sd)
    lab = (df["is_range"] == 1).to_numpy() if "is_range" in df.columns else np.ones(len(df), bool)
    print(f"    sd {sd:+d}: candles where the two readings differ: {int((raw != agr).sum())} of {len(df)}; of them with the range label (is_range = 1): {int(((raw != agr) & lab).sum())}")
print("(3) shape 2's second condition on real H1 candles")
bp = BreakoutPatterns(df)
exact = flips = n2 = 0
for i in range(len(df) - 2):
    for dd in (1, -1):
        c0, c1, c2 = bp._row(i), bp._row(i + 1), bp._row(i + 2)
        if not all(in_direction(c, dd) for c in (c0, c1, c2)) or c0.candle_type != "pinbar" or c2.candle_type != "maru":
            continue
        n2 += 1
        ref = float(c0.h) if dd == 1 else float(c0.l)
        ticks = round(abs(float(c1.c) - ref) * 1e5)
        if ticks == 15:
            exact += 1
            code = abs(float(c1.c) - ref) <= 0.00015
            flips += (not code)
            print(f"    i={i} d={dd:+d} extreme {ref} close {float(c1.c)}: exactly 1.5 pips; the code's test says within = {code}")
print(f"    shape-2 triples (three candles in the direction, pinbar first, maru third): {n2}; second close exactly 1.5 pips away: {exact}; judged NOT within by float: {flips}")
