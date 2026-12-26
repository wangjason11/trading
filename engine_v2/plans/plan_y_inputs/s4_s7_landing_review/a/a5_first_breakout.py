"""Reviewer A, check 3: the first-breakout routine (`structure/true_first_breakout.py`) against the rule
(PLAN_Y §10.8.10 item 8: "in the first-breakout search a pattern without a new extreme is not a breakout at all, so it
wins nothing and closes nothing"; MARKET_STRUCTURE_SPEC: ranks by the earliest candle it takes effect, then the
earliest first candle, then PATTERN_ORDER).

(A) a hand-built frame: the candles a waiting pattern SKIPS between its last candle and its confirming candle count
    toward "the pattern's extreme" - a pattern whose own candles + confirming candle make no new extreme is returned
    as the first breakout on a skipped pinbar's wick.
(B) random frames: wherever the routine's answer is not its first candle's watch winner, is the reason always "the
    watch winner made no strict new extreme"? And is the routine's answer always the minimum of (effect candle, first
    candle, PATTERN_ORDER rank) over every (first candle, pattern) that succeeds with a strict new extreme?
"""
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")

from engine_v2.common.types import PatternStatus
from engine_v2.patterns.structure_patterns import PATTERN_ORDER, WATCH_REACH, BreakoutPatterns, pattern_extreme
from engine_v2.structure.true_first_breakout import _is_strict_new_extreme, find_true_first_breakout
from engine_v2.tests.test_plan_y_s4_first_success import _frame, _k, _random_frame


def ap(ev):
    return ev.confirmation_idx if ev.status == PatternStatus.CONFIRMED else ev.end_idx


print("(A) a skipped candle's wick as the pattern's extreme")
REST = _k(1.000, 1.001, 0.990, 0.992, "pinbar")
PRIOR_SPIKE = _k(1.050, 1.300, 1.049, 1.052, "pinbar")            # candle 1: the prior high 1.300, in no pattern
C0 = _k(1.100, 1.150, 1.098, 1.148, "maru")                        # candle 2: a maru up, NOT big -> the pattern waits
C1 = _k(1.148, 1.156, 1.140, 1.152, "pinbar")                      # candle 3: low above c0's mid
SKIPPED = _k(1.152, 1.310, 1.150, 1.154, "pinbar")                 # candle 4: a pinbar, wick to 1.310 - cannot confirm
CONFIRMS = _k(1.154, 1.180, 1.152, 1.170, "normal")                # candle 5: closes 1.170 >= 1.156, high 1.180
df = _frame(REST, PRIOR_SPIKE, C0, C1, SKIPPED, CONFIRMS, REST, REST)
bp = BreakoutPatterns(df)
tfb = find_true_first_breakout(bp, 0, len(df) - 1, 1, 1.090)
print(f"  routine: {tfb.pattern.name} {tfb.pattern.status.value} first candle {tfb.pattern_anchor_idx} takes effect "
      f"{tfb.est_idx}; pattern_extreme_idx {tfb.pattern_extreme_idx} price {tfb.pattern_extreme_price}")
own = max(df.loc[i, "h"] for i in (2, 3, 5))
print(f"  the pattern's own candles 2, 3 + its confirming candle 5: highest high {own} (the prior high is 1.300 at "
      f"candle 1) -> a new extreme by its own candles: {own > 1.300}")
print(f"  candle {tfb.pattern_extreme_idx} is type {df.loc[tfb.pattern_extreme_idx, 'candle_type']}: not a pattern "
      f"candle, not the confirming candle")

print("(B) random frames")
n_calls = n_found = n_not_watch = n_bad_reason = n_not_min = 0
for seed in range(440):
    df = _random_frame(seed)
    rng = np.random.default_rng(10_000 + seed)             # a volume direction drawn apart from the candle's on 20 %
    m = rng.random(len(df)) < 0.2
    df.loc[m, "vol_dir"] = rng.choice([-1, 0, 1], size=int(m.sum()))
    bp = BreakoutPatterns(df)
    highs, lows = df["h"].to_numpy(float), df["l"].to_numpy(float)
    for d in (1, -1):
        for start in (0, len(df) // 3):
            for T in (None, float(df.at[start, "c"]) + d * 0.0005, float(df.at[start, "c"]) - d * 0.002):
                n_calls += 1
                tfb = find_true_first_breakout(bp, start, len(df) - 1, d, T)
                # the rule, brute force: every (first candle, pattern) that succeeds (own function, confirmed in its
                # reach) with a strict new extreme over [start, extreme idx)
                best = None
                for i in range(start, len(df)):
                    for rank, name in enumerate(PATTERN_ORDER):
                        ev = getattr(bp, name)(i, d, T, do_confirm=True)
                        if ev is None or ev.status not in (PatternStatus.SUCCESS, PatternStatus.CONFIRMED):
                            continue
                        x = pattern_extreme(highs, lows, ev, d)
                        if x is None or not _is_strict_new_extreme(df, start, x[0], x[1], d):
                            continue
                        key = (ap(ev), i, rank)
                        if best is None or key < best[0]:
                            best = (key, ev)
                if (tfb is None) != (best is None) or (tfb is not None and (
                        tfb.est_idx, tfb.pattern_anchor_idx, tfb.pattern.name) != (best[0][0], best[0][1], best[1].name)):
                    n_not_min += 1
                if tfb is None:
                    continue
                n_found += 1
                w = bp.detect_best_for_anchor(tfb.pattern_anchor_idx, d, T)
                if w is not None and (w.name, ap(w)) == (tfb.pattern.name, tfb.est_idx):
                    continue
                n_not_watch += 1
                # the watch's winner from that first candle: did it make a strict new extreme?
                x = pattern_extreme(highs, lows, w, d)
                if _is_strict_new_extreme(df, start, x[0], x[1], d):
                    n_bad_reason += 1
                    print("   NOT explained by the rule:", seed, d, T, start, tfb, w)
print(f"  {n_calls} calls, {n_found} with a first breakout; the routine's answer != the brute-force minimum over the "
      f"patterns with a new extreme: {n_not_min}")
print(f"  answers that are not their first candle's watch winner: {n_not_watch}; of them the watch winner DID make a "
      f"strict new extreme (would break 'first success wins'): {n_bad_reason}")
