"""PLAN_Y stage 2, S9 step 0: one trend-side watch set traced candle by candle (the example of the case
`stage2-s9-trend-edge`). Reads the saved H1 table of a replay (`*_final.csv`): each watch's four patterns with the
candles up to k only (`status_at`), against the watch's own lock.

    PYTHONIOENCODING=utf-8 PYTHONPATH=. python engine_v2/plans/plan_y_inputs/s9_trace.py FINAL_CSV DIRECTION FIRST LAST WATCH:LOCK [WATCH:LOCK ...]
"""
import sys

import pandas as pd

from engine_v2.patterns.structure_patterns import PATTERN_ORDER, BreakoutPatterns

sys.stdout.reconfigure(encoding="utf-8")
df = pd.read_csv(sys.argv[1])
d, first, last = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
watches = [(int(w.split(":")[0]), float(w.split(":")[1])) for w in sys.argv[5:]]
bp = BreakoutPatterns(df)
for i in range(first, last + 1):
    r = df.iloc[i]
    print(f"candle {i} {str(r.time)[:16]}  o {r.o:.5f}  h {r.h:.5f}  l {r.l:.5f}  c {r.c:.5f}  {str(r.candle_type):6s} direction {int(r.direction):+d} volume direction {int(r.vol_dir):+d}")
for s, lock in watches:
    print(f"watch from candle {s} ({str(df.iloc[s].time)[:16]}), lock {lock:.5f}:")
    for k in range(s, min(last, s + 6) + 1):
        print(f"    with candles up to {k} ({str(df.iloc[k].time)[11:16]}): " + ", ".join(f"{p} {bp.status_at(p, s, d, lock, k)}" for p in PATTERN_ORDER))
