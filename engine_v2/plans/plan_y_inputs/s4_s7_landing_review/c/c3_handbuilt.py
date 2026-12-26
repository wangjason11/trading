"""Reviewer C, script 3 - hand-built counterexample attempts (detector level).
 A. the direction rule on a frame WITHOUT a `volume` column (compute_volume_features' placeholder)
 B. a frame's first row: vol_dir has no previous close
 C. scan loops: a LATER first candle that succeeds EARLIER (cross_limit_watch, true_first_breakout)
 D. threshold None vs a number on the same candles (the re-ask at a breakout's apply)
"""
import sys
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, pandas as pd
from engine_v2.features.candle_classifier import apply_candle_classification
from engine_v2.features.candles_v2 import compute_candle_features, agreed_direction
from engine_v2.features.candle_params import CandleParams
from engine_v2.common.types import PatternStatus
from engine_v2.patterns.structure_patterns import BreakoutPatterns, PATTERN_ORDER, WATCH_REACH
from engine_v2.patterns.cross_limit_watch import find_cross_limit_break
from engine_v2.structure.true_first_breakout import find_true_first_breakout

def raw(rows, volume=True):
    t0 = pd.Timestamp("2024-01-01", tz="UTC")
    recs = []
    for j, (o, h, l, c) in enumerate(rows):
        r = dict(time=t0 + pd.Timedelta(hours=j), o=o, h=h, l=l, c=c)
        if volume: r["volume"] = 100
        recs.append(r)
    df = pd.DataFrame(recs); df.attrs["pair"] = "NZD_USD"
    return df

def show(df, cols=("o", "h", "l", "c", "candle_type", "direction", "vol_dir", "is_big_maru_as0", "is_big_normal_as0", "is_big_normal_as1")):
    x = df[list(cols)].copy(); x["agreed"] = agreed_direction(df["direction"].to_numpy(), df["vol_dir"].to_numpy())
    print(x.to_string())

def ans(ev):
    if ev is None: return None
    return (ev.name, ev.status.value, "first", ev.start_idx, "end", ev.end_idx, "confirm", ev.confirmation_idx)

print("=" * 100); print("A. a frame with no `volume` column")
# two prior marus (so big flags exist), then: a maru up (c0), then a SPLIT candle: body up, closes UNDER c0's close
rows = [(0.6000, 0.6021, 0.5999, 0.6020), (0.6020, 0.6041, 0.6019, 0.6040),
        (0.6040, 0.6071, 0.6039, 0.6070),            # 2: big maru up, close 0.6070, mid 0.6055
        (0.6062, 0.6069, 0.6061, 0.6068),            # 3: opens with a gap under, body UP, closes 0.6068 < 0.6070 -> candle +1 / volume -1 = split
        (0.6068, 0.6069, 0.6050, 0.6052), (0.6052, 0.6053, 0.6040, 0.6041)]
with_v = apply_candle_classification(raw(rows, True)).df
no_v = apply_candle_classification(raw(rows, False)).df
print("with volume:"); show(with_v)
print("without volume:"); show(no_v)
for name, df in (("with volume", with_v), ("without volume", no_v)):
    bp = BreakoutPatterns(df)      # does NOT raise on the volume-less frame: the column exists, all 0
    print(f"  {name}: vol_dir values {sorted(set(df['vol_dir']))};  detect_best_for_anchor(2, +1, None) ->", ans(bp.detect_best_for_anchor(2, 1, None)))
    print(f"      one_maru_continuous(2,+1) ->", ans(bp.one_maru_continuous(2, 1, None)), "| one_maru_opposite(2,+1) ->", ans(bp.one_maru_opposite(2, 1, None)))

print("=" * 100); print("B. the first row of a frame")
prev = (0.6090, 0.6092, 0.6069, 0.6070)              # the candle BEFORE the window: closes 0.6070
win = [(0.6040, 0.6066, 0.6039, 0.6065),             # window row 0: a maru UP that closes under the previous close (split)
       (0.6065, 0.6072, 0.6062, 0.6070),             # up, above the mid of row 0
       (0.6070, 0.6101, 0.6069, 0.6100),             # normal/maru up closing above both highs -> confirms
       (0.6100, 0.6101, 0.6090, 0.6091)]
fl = np.full(5, 0.00022)
long_ = compute_candle_features(raw([prev] + win), CandleParams(), body_floor=fl)
short = compute_candle_features(raw(win), CandleParams(), body_floor=fl[:4])
print("with the candle before it (the window's row 0 is row 1 here):"); show(long_)
print("the window alone:"); show(short)
for d in (1,):
    print("  first candle = the same market candle, +1, T=None:")
    print("    frame with the previous candle :", ans(BreakoutPatterns(long_).detect_best_for_anchor(1, d, None)),
          [BreakoutPatterns(long_).status_at(p, 1, d, None, 1) for p in PATTERN_ORDER])
    print("    the window alone (row 0)       :", ans(BreakoutPatterns(short).detect_best_for_anchor(0, d, None)),
          [BreakoutPatterns(short).status_at(p, 0, d, None, 0) for p in PATTERN_ORDER])

print("=" * 100); print("C. a later first candle that succeeds earlier (hand-built feature rows)")
_FLAGS = ("is_big_normal_as0", "is_big_normal_as1", "is_big_normal_as2", "is_big_maru_as0", "is_big_maru_as1")
def k(o, h, l, c, t, vol=None, **flags):
    row = dict(o=o, h=h, l=l, c=c, candle_type=t, direction=int(np.sign(c - o)), candle_len=h - l, body_len=abs(c - o), mid_price=(h + l) / 2)
    row["vol_dir"] = row["direction"] if vol is None else vol
    row.update({f: 0 for f in _FLAGS}); row.update(flags); return row
rest = k(1.000, 1.001, 0.990, 0.992, "pinbar")
rowsC = [rest, rest,
         k(1.100, 1.150, 1.098, 1.148, "maru"),                                             # 2: first candle A, NOT big -> A can only wait
         k(1.148, 1.200, 1.146, 1.198, "maru", is_big_maru_as0=1, is_big_normal_as0=1),     # 3: A's 2nd candle; first candle B, big
         k(1.198, 1.199, 1.180, 1.1985, "pinbar"),                                          # 4: B's 2nd candle: low 1.180 > mid(3)=1.173 -> B succeeds HERE
         k(1.1985, 1.1990, 1.190, 1.1987, "pinbar"),                                        # 5
         k(1.1987, 1.230, 1.197, 1.228, "normal"),                                          # 6: closes >= max(h2,h3)=1.200 -> confirms A
         rest, rest, rest]
dfC = pd.DataFrame(rowsC)
bp = BreakoutPatterns(dfC)
print("  watch from 2:", ans(bp.detect_best_for_anchor(2, 1, 1.09)), "  watch from 3:", ans(bp.detect_best_for_anchor(3, 1, 1.09)))
print("  find_cross_limit_break(thr 1.09, +1, start 0) ->", find_cross_limit_break(dfC, 1.09, 1, 0), "  (pattern_anchor_idx, confirmed_idx)")
for t in range(2, 8):
    print(f"     known_at={t}: {find_cross_limit_break(dfC, 1.09, 1, 0, known_at=t)}   cut frame: {find_cross_limit_break(dfC.iloc[:t+1], 1.09, 1, 0)}")
tfb = find_true_first_breakout(bp, 0, len(dfC) - 1, 1, 1.09)
print("  find_true_first_breakout ->", None if tfb is None else (tfb.pattern.name, "first", tfb.pattern_anchor_idx, "est", tfb.est_idx))
for t in range(2, 8):
    bpt = BreakoutPatterns(dfC, end_idx=t); x = find_true_first_breakout(bpt, 0, t, 1, 1.09)
    print(f"     bounded at {t}:", None if x is None else (x.pattern.name, x.pattern_anchor_idx, x.est_idx))

print("=" * 100); print("D. the same candles against T=None and against a number")
# one_maru_continuous: with T=None the alternative success path (c1_tail_check) is switched off, body_check passes.
c0 = k(1.100, 1.150, 1.098, 1.148, "maru", is_big_maru_as0=1, is_big_normal_as0=1)          # mid 1.124
c1 = k(1.148, 1.190, 1.120, 1.188, "normal", is_big_normal_as1=1)                            # low 1.120 < mid -> main path cand2 False; closes above c0.h
c2 = k(1.188, 1.189, 1.170, 1.172, "pinbar")
c3 = k(1.172, 1.215, 1.171, 1.212, "normal")                                                  # confirms (>= 1.190)
dfD = pd.DataFrame([rest, c0, c1, c2, c3, rest, rest, rest])
bp = BreakoutPatterns(dfD)
for T in (None, 1.110, 1.140, 1.147):
    print(f"  T={T}: winner {ans(bp.detect_best_for_anchor(1, 1, T))}   statuses at k=2: " +
          str({p: bp.status_at(p, 1, 1, T, 2) for p in PATTERN_ORDER}))
