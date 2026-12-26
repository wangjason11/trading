"""Reviewer A, check 6: can a frame reach BreakoutPatterns with `direction` and a wrong / defaulted `vol_dir`?

(i)   a frame WITHOUT a `volume` column: `compute_volume_features` writes vol_dir = 0 on every row (a placeholder),
      BreakoutPatterns does not raise, and every candle is read on its candle direction alone - the rule is off;
(ii)  the frame's FIRST row: vol_dir = 0 (no previous close), so a pattern's first candle on row 0 is read on its
      candle direction alone;
(iii) a frame with `vol_dir` and no `direction` column: no error, every candle is read on its volume direction alone.
"""
import sys

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

from engine_v2.features.candle_params import CandleParams
from engine_v2.features.candles_v2 import compute_candle_features
from engine_v2.patterns.structure_patterns import BreakoutPatterns, in_direction
from engine_v2.tests.test_plan_y_s4_first_success import _frame, _k

P = 0.0001


def raw(rows, volume=True):
    t0 = pd.Timestamp("2024-01-01", tz="UTC")
    recs = [dict(time=t0 + pd.Timedelta(hours=i), o=o, h=h, l=l, c=c, **({"volume": 100} if volume else {}))
            for i, (o, h, l, c) in enumerate(rows)]
    return pd.DataFrame(recs)


# six small marus up (the prior-maru pool), then: a big maru up (c0), a SPLIT candle (body up by 0.2 pip, closing 3
# pips UNDER c0's close: a gap down open), then filler
rows = []
p = 0.6000
for _ in range(6):
    rows.append((p, p + 11 * P, p - 1 * P, p + 10 * P)); p += 10 * P
c0 = (p, p + 31 * P, p - 1 * P, p + 30 * P)                # big maru up, close p + 30
c1 = (p + 26.8 * P, p + 28 * P, p + 26 * P, p + 27 * P)    # opens p+26.8, closes p+27.0: candle up, close < prev close
rows += [c0, c1] + [(p + 27 * P, p + 28 * P, p + 26 * P, p + 26.5 * P)] * 6
rows = [tuple(round(x, 5) for x in r) for r in rows]

print("(i) the same candles with and without a `volume` column")
for volume in (True, False):
    df = compute_candle_features(raw(rows, volume), CandleParams(), anchor_shifts=(0, 1, 2), body_floor=np.full(len(rows), 0.0))
    bp = BreakoutPatterns(df)                                # no ValueError in either case
    r7 = bp._row(7)
    ev = bp.detect_best_for_anchor(6, 1, None)
    print(f"  volume column: {volume!s:5}  vol_dir unique = {sorted(set(df['vol_dir']))}  candle 7: direction "
          f"{int(r7.direction):+d} vol_dir {int(r7.vol_dir):+d} agreed {int(r7.agreed)} in_direction(up) "
          f"{in_direction(r7, 1)}  ->  watch from 6 (up): "
          f"{None if ev is None else (ev.name, ev.status.value, ev.end_idx, ev.confirmation_idx)}")

print("(ii) the frame's first row")
df = compute_candle_features(raw(rows), CandleParams(), anchor_shifts=(0, 1, 2), body_floor=np.full(len(rows), 0.0))
print(f"  row 0: direction {int(df.loc[0, 'direction']):+d} vol_dir {int(df.loc[0, 'vol_dir'])} "
      f"-> agreed {int(BreakoutPatterns(df)._row(0).agreed)} (its candle direction, whatever the close before the frame was)")
cut = compute_candle_features(raw(rows[7:]), CandleParams(), anchor_shifts=(0, 1, 2), body_floor=np.full(len(rows) - 7, 0.0))
print(f"  the SPLIT candle 7 as the first row of a frame built from candle 7 on: vol_dir {int(cut.loc[0, 'vol_dir'])} "
      f"agreed {int(BreakoutPatterns(cut)._row(0).agreed)} in_direction(up) {in_direction(BreakoutPatterns(cut)._row(0), 1)}")
sl = df.iloc[7:].reset_index(drop=True)
print(f"  the same candle as the first row of a SLICE of the prepared frame (how sub frames are built): vol_dir "
      f"{int(sl.loc[0, 'vol_dir'])} agreed {int(BreakoutPatterns(sl)._row(0).agreed)}")

print("(iii) `vol_dir` without `direction`")
REST = _k(1.000, 1.001, 0.990, 0.992, "pinbar")
BIG0 = _k(1.100, 1.150, 1.098, 1.148, "maru", is_big_maru_as0=1, is_big_normal_as0=1)
UP1 = _k(1.148, 1.156, 1.140, 1.152, "pinbar")
full = _frame(REST, BIG0, UP1, REST, REST)
# every candle's volume direction set to UP, the candle directions dropped
nodir = full.drop(columns=["direction"]).assign(vol_dir=1)
bp = BreakoutPatterns(nodir)                                 # no ValueError
ev = bp.detect_best_for_anchor(1, 1, None)
print(f"  no error; agreed = {[int(bp._row(i).agreed) for i in range(len(nodir))]}; watch from 1 (up): "
      f"{None if ev is None else (ev.name, ev.status.value)}")
down = full.copy()
down.loc[2, ["o", "c"]] = [1.152, 1.148]                     # candle 2's body now points DOWN (direction column absent)
bp = BreakoutPatterns(down.drop(columns=["direction"]).assign(vol_dir=1))
ev = bp.detect_best_for_anchor(1, 1, None)
print(f"  with candle 2's body down (o 1.152 c 1.148) and vol_dir +1: watch from 1 (up): "
      f"{None if ev is None else (ev.name, ev.status.value)}  <- read as a continuation candle")
