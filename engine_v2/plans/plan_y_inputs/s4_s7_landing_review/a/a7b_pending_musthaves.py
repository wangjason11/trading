"""Reviewer A, check 1 (the pending phase), second half: PENDING / FAIL while a pattern's candles do not all exist,
against the user's must-have list (PLAN_Y §10.6b, with §10.6d item 3's maru second candle and the direction rule),
written here independently of the code."""
import sys
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
from engine_v2.patterns.structure_patterns import FAIL, PATTERN_CANDLES, PATTERN_ORDER, PENDING, BreakoutPatterns
from engine_v2.tests.test_plan_y_s4_first_success import _random_frame

def agreed(r):
    d, v = int(r["direction"]), int(r["vol_dir"])
    return v if d == 0 else (d if v in (0, d) else None)

def musts(df, name, i, d, T, k):
    c0 = df.iloc[i]
    if agreed(c0) != d or not (T is None or (c0["c"] > T if d == 1 else c0["c"] < T)):
        return False
    if name != "continuous":
        return c0["candle_type"] == "maru"
    if c0["candle_type"] not in ("normal", "maru", "pinbar"):
        return False
    if k == i:
        return True
    c1 = df.iloc[i + 1]
    if agreed(c1) != d:
        return False
    return c0["candle_type"] == "pinbar" or c1["candle_type"] in ("pinbar", "normal", "maru")

n = bad = 0
for seed in range(300):
    df = _random_frame(seed)
    rng = np.random.default_rng(70_000 + seed)
    m = rng.random(len(df)) < 0.25
    df.loc[m, "vol_dir"] = rng.choice([-1, 0, 1], size=int(m.sum()))
    bp = BreakoutPatterns(df)
    for i in range(len(df) - 3):
        for d in (1, -1):
            c = float(df.at[i, "c"])
            for T in (None, c - d * 0.0005, c + d * 0.0005):
                for name in PATTERN_ORDER:
                    for k in range(i, i + PATTERN_CANDLES[name] - 1):
                        n += 1
                        bad += (bp.status_at(name, i, d, T, k) == PENDING) != musts(df, name, i, d, T, k)
print(f"{n} pending-phase statuses on 300 random frames; PENDING != 'the must-haves of the candles that exist hold': {bad}")
