"""The S8 landing review's three constructed examples: each watch's four patterns, read candle by candle with the
candles up to that candle only (`BreakoutPatterns.status_at`), against the watch's own lock.

    PYTHONIOENCODING=utf-8 PYTHONPATH=. python -W ignore engine_v2/plans/plan_y_inputs/s8_review_cases/watch_statuses.py
"""
import re
import sys
from pathlib import Path

from engine_v2.patterns.structure_patterns import PATTERN_ORDER, BreakoutPatterns
from engine_v2.tests.test_unified_probe import _prepare_df

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).parent
CASES = [("fail_on_reversal_candle", [(4, 0.60095, 5), (6, 0.60207, 8), (7, 0.60269, 8)]),
         ("confirm_and_reverse", [(8, 0.62020, 10)]),
         ("close_break_no_pattern", [(26, 0.62220, 26), (27, 0.62320, 28)])]
for name, watches in CASES:
    text = (HERE / f"{name}_engine_dump.txt").read_text(encoding="utf-8")
    sd = int(re.search(r"'sd': (-?1)", text).group(1))
    rows = [dict(zip("ohlc", map(float, m.groups()))) for m in
            re.finditer(r"^\s+\d+ o=([\d.]+) h=([\d.]+) l=([\d.]+) c=([\d.]+)", text, re.M)]
    df = _prepare_df(rows)
    bp = BreakoutPatterns(df)
    print(f"=== {name}: structure direction {sd:+d}, so a reversal breaks {'up' if sd < 0 else 'down'}")
    last = max(w[2] for w in watches)
    for i in range(max(0, min(w[0] for w in watches) - 3), last + 1):
        r = df.iloc[i]
        print(f"  candle {i:2d}  o {r.o:.5f}  h {r.h:.5f}  l {r.l:.5f}  c {r.c:.5f}  {str(r.candle_type):6s} direction {int(r.direction):+d} volume direction {int(r.vol_dir):+d}")
    for first, lock, until in watches:
        print(f"  watch from candle {first}, lock {lock:.5f}:")
        for k in range(first, until + 1):
            print(f"    with candles up to {k}: " + ", ".join(f"{p} {bp.status_at(p, first, -sd, lock, k)}" for p in PATTERN_ORDER))
