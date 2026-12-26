"""Reviewer A, check 1 (the pending phase): `status_at` on a candle where the pattern's candles do not all exist.
The user (PLAN_Y §10.6b / §10.6c): pending = the must-haves of the candles that exist hold, the missing candles are
assumed not to fail; else fail. Checked both ways on random frames:
  sound    - FAIL while pending  => the pattern function is None on the real frame (whatever came next);
  complete - PENDING             => some continuation exists on which the pattern function is NOT None
             (the missing candles replaced by ideal ones: in the direction, big, a maru third / a small opposite or
             a strong same-direction second candle).
"""
import sys
import numpy as np, pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
from engine_v2.patterns.structure_patterns import FAIL, PATTERN_CANDLES, PATTERN_ORDER, PENDING, BreakoutPatterns
from engine_v2.tests.test_plan_y_s4_first_success import _FLAGS, _k, _random_frame

ALL = {f: 1 for f in _FLAGS}

def ideal(prev, d, kind):
    c = float(prev["c"])
    if kind == "same_maru":      # a big maru in the direction, beyond everything
        return _k(c, c + 0.0102, c - 0.0001, c + 0.0100, "maru", **ALL) if d == 1 else _k(c, c + 0.0001, c - 0.0102, c - 0.0100, "maru", **ALL)
    if kind == "same_pin":       # a pinbar in the direction closing near the previous extreme
        return _k(c, c + 0.0003, c - 0.00001, c + 0.00002, "pinbar", **ALL) if d == 1 else _k(c, c + 0.00001, c - 0.0003, c - 0.00002, "pinbar", **ALL)
    # a tiny opposite pinbar
    return _k(c, c + 0.00002, c - 0.00003, c - 0.00001, "pinbar") if d == 1 else _k(c, c + 0.00003, c - 0.00002, c + 0.00001, "pinbar")

n_pending = n_fail = unsound = incomplete = 0
for seed in range(20):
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
                        s = bp.status_at(name, i, d, T, k)
                        real = getattr(bp, name)(i, d, T, do_confirm=False)
                        if s == FAIL:
                            n_fail += 1
                            unsound += real is not None
                            continue
                        assert s == PENDING
                        n_pending += 1
                        ok = False
                        kinds = ["same_maru", "same_pin", "opp"]
                        for k1 in kinds:
                            for k2 in kinds:
                                rows = [df.iloc[j].to_dict() for j in range(i, k + 1)]
                                for kind in (k1, k2)[: PATTERN_CANDLES[name] - len(rows)]:
                                    rows.append(ideal(rows[-1], d, kind))
                                rows.append(ideal(rows[-1], d, "opp"))
                                if getattr(BreakoutPatterns(pd.DataFrame(rows)), name)(0, d, T, do_confirm=False) is not None:
                                    ok = True
                        incomplete += not ok
print(f"pending-phase statuses: {n_pending} PENDING, {n_fail} FAIL; FAIL but the pattern function is not None: {unsound}; "
      f"PENDING but no ideal continuation gives a pattern: {incomplete}")
