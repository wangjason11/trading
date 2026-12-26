"""Reviewer C, script 4 - the callers, instrumented (monkeypatched in this process only; nothing in the repo changes).
Natural-end single-structure runs (compute_bounded_structure) on real candles (the H1 raw CSV of the reference window,
the M15 frame of plans/thesis_oq_inputs) from many starts, both directions, and on random frames.
Records:
  - every step winner (anchor, kind, pattern, apply, the threshold it was asked against);
  - the re-ask at a breakout's apply (market_structure ~1363): how often entered, what `again` is;
  - S10's shape: a winner applying at a >= i+2 while a first candle j in (i, a) has, against the SAME threshold, a
    pattern that succeeds before a (hidden today) / on a (tie -> the earliest first candle, today's result);
  - `continuous` PENDING on its second candle although 2 of its shape's 3 conditions are already false (it cannot
    reach 2 of 3: its FAIL on the third candle is already certain).
"""
import sys, io, contextlib, collections, time
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, pandas as pd
from engine_v2.features.candle_classifier import apply_candle_classification
from engine_v2.patterns.pattern_engine import detect_patterns
from engine_v2.patterns.imbalance import compute_imbalance
from engine_v2.common.types import PatternStatus
from engine_v2.structure import market_structure as msmod
from engine_v2.structure.market_structure import MarketStructure
from engine_v2.structure.structure_engine import compute_bounded_structure
from engine_v2.patterns.structure_patterns import BreakoutPatterns, PATTERN_ORDER, PENDING, in_direction
from engine_v2.tests._cross_fib_limits import NO_P
sys.path.insert(0, r"<review-scratch>/c")
from c2_ms_bounds import rand_rows

REC = dict(winners=collections.Counter(), lagdist=collections.Counter(), reask=[], hidden_earlier=[], hidden_tie=0,
           winners_ge2=0, runs=0, raised=[])
CUR = {}

orig_best = MarketStructure._best_bopb_pattern_at_anchor
def best(self, *, i, breakout_th, pullback_th, D):
    out = orig_best(self, i=i, breakout_th=breakout_th, pullback_th=pullback_th, D=D)
    if out is not None:
        ev, apply_idx, kind = out
        REC["winners"][(kind, ev.name, ev.status.value)] += 1
        REC["lagdist"][int(apply_idx) - int(i)] += 1
        if kind in ("breakout", "pullback") and not (self.enforce_cts0_new_extreme and self.state.cts is None):
            T = breakout_th if kind == "breakout" else pullback_th
            if apply_idx - i >= 2:
                REC["winners_ge2"] += 1
                for j in range(i + 1, apply_idx):
                    e2 = self._bp.detect_best_for_anchor(j, ev.direction, T)
                    if e2 is None: continue
                    a2 = e2.confirmation_idx if e2.status == PatternStatus.CONFIRMED else e2.end_idx
                    if a2 < apply_idx:
                        REC["hidden_earlier"].append((CUR.get("name"), kind, "winner", ev.name, i, int(apply_idx), "hidden", e2.name, j, int(a2), "T", T))
                    elif a2 == apply_idx:
                        REC["hidden_tie"] += 1
    return out
MarketStructure._best_bopb_pattern_at_anchor = best

orig_apply = MarketStructure._apply_pattern_at_apply_idx
def apply(self, ev, apply_idx, kind):
    st = self.state
    if kind == "breakout" and st.cts is not None and st.cts_phase == "CONFIRMED" and st.winner_break_th != st.cts_threshold:
        again = self._bp.detect_best_for_anchor(int(ev.start_idx), self.struct_direction, st.cts_threshold)
        a2 = None if again is None else (again.name, again.confirmation_idx if again.status == PatternStatus.CONFIRMED else again.end_idx)
        REC["reask"].append((CUR.get("name"), "first ask T", st.winner_break_th, (ev.name, int(ev.start_idx), int(self._apply_idx(ev))),
                             "re-ask T", st.cts_threshold, a2, "c0 close", float(self._c[int(ev.start_idx)]),
                             "cts", (st.cts.idx, st.cts.price), "confirmed by", st.cts_confirmed_method, "at", st.cts_confirmed_idx))
    return orig_apply(self, ev, apply_idx, kind)
MarketStructure._apply_pattern_at_apply_idx = apply

def prep(raw):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        df = compute_imbalance(detect_patterns(apply_candle_classification(raw).df).df)
    df.attrs["pair"] = "NZD_USD"
    return df

def run(df, start, sd, end=None, name="", tf="H1"):
    CUR["name"] = f"{name} start {start} sd {sd}"
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            compute_bounded_structure(df, start, sd, end_idx=end, timeframe=tf, cross_fib_limit=NO_P)
        REC["runs"] += 1
    except Exception as e:
        REC["raised"].append((CUR["name"], repr(e)[:160]))
    if "breakout VOID" in buf.getvalue():
        REC.setdefault("void_lines", []).extend(l for l in buf.getvalue().splitlines() if "VOID" in l)

def doomed_pending(df, label):
    bp = BreakoutPatterns(df); n = len(df)
    pend = doomed = 0; ex = []
    for i in range(n - 2):
        for d in (1, -1):
            if bp.status_at("continuous", i, d, None, i + 1) != PENDING: continue
            pend += 1
            c0, c1 = bp._row(i), bp._row(i + 1)
            shape = bp._continuous_shape(c0, c1)
            big0 = int(c0.is_big_normal_as0) == 1
            if shape == 1: c1c = True
            elif shape == 2: c1c = abs(float(c1.c) - float(c0.h if d == 1 else c0.l)) <= 0.00015
            else: c1c = int(c1.is_big_normal_as1) == 1
            if not big0 and not c1c:
                doomed += 1
                if len(ex) < 2: ex.append((i, d, "shape", shape))
    print(f"  [{label}] `continuous` pending on its 2nd candle (T=None, both directions): {pend}; of them already unable to reach 2 of 3: {doomed}  e.g. {ex}")

def main():
    t0 = time.time()
    root = "."
    h1 = pd.read_csv(f"{root}/artifacts/debug/NZD_USD_H1_2025-11-15_2026-01-20_raw.csv")
    h1["time"] = pd.to_datetime(h1["time"], utc=True); h1.attrs["pair"] = "NZD_USD"
    m15 = pd.read_csv(f"{root}/engine_v2/plans/thesis_oq_inputs/m15_candles_S_X1.csv").drop(columns=["idx"])
    m15["time"] = pd.to_datetime(m15["time"], utc=True); m15.attrs["pair"] = "NZD_USD"
    print("H1 rows", len(h1), " M15 rows", len(m15))
    dh = prep(h1); print(f"  H1 prepared {time.time()-t0:.0f}s")
    dm = prep(m15); print(f"  M15 prepared {time.time()-t0:.0f}s")
    for lab, df in (("H1", dh), ("M15", dm)):
        d_, v_ = df["direction"].to_numpy(), df["vol_dir"].to_numpy()
        print(f"  [{lab}] row 0: o {df.at[0,'o']} c {df.at[0,'c']} type {df.at[0,'candle_type']} direction {d_[0]} vol_dir {v_[0]};"
              f" candles: split {int(((d_!=0)&(v_==-d_)).sum())}, candle-dir with vol 0 {int(((d_!=0)&(v_==0)).sum())},"
              f" doji with a vol dir {int(((d_==0)&(v_!=0)).sum())}, doji+0 {int(((d_==0)&(v_==0)).sum())} of {len(df)};"
              f" first row with any big flag: {int(np.argmax((df[['is_big_normal_as0','is_big_maru_as0']].to_numpy()!=0).any(axis=1)))}")
        doomed_pending(df, lab)
    for s in range(0, len(dh) - 30, 25):
        for sd in (1, -1):
            run(dh, s, sd, name="H1", tf="H1")
    print(f"  H1 runs done {time.time()-t0:.0f}s  runs {REC['runs']}")
    for s in range(0, len(dm) - 60, 120):
        for sd in (1, -1):
            run(dm, s, sd, end=min(len(dm) - 1, s + 700), name="M15", tf="M15")
    print(f"  M15 runs done {time.time()-t0:.0f}s  runs {REC['runs']}")
    from engine_v2.tests.test_bounded_structure import _prepare_df
    for seed in range(2000, 2120):
        for adv in (False, True):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                df = _prepare_df(rand_rows(seed, adv))
            for sd in (1, -1):
                run(df, 0, sd, name=f"rand{seed}{'adv' if adv else ''}")
    print(f"  random runs done {time.time()-t0:.0f}s  runs {REC['runs']}  (seeds 2000..2119, plain + adversarial)")
    print("\nstep winners (kind, pattern, status):")
    for k_, v in sorted(REC["winners"].items(), key=str): print("   ", k_, v)
    print("apply - first candle:", dict(sorted(REC["lagdist"].items())))
    print(f"\nthe re-ask at a breakout's apply: entered {len(REC['reask'])} times; `again` not None: "
          f"{sum(1 for r in REC['reask'] if r[6] is not None)}")
    for r in REC["reask"][:8]: print("   ", r)
    print("VOID lines:", len(REC.get("void_lines", [])))
    print(f"\nwinners (breakout/pullback, outside the first-breakout routine) applying >= 2 candles after their first candle: {REC['winners_ge2']}")
    print(f"  a later first candle with a pattern (same direction, same threshold) succeeding BEFORE the winner: {len(REC['hidden_earlier'])};"
          f" on the same candle: {REC['hidden_tie']}")
    for r in REC["hidden_earlier"][:8]: print("   ", r)
    print("raised:", REC["raised"][:5], len(REC["raised"]))
    print(f"elapsed {time.time()-t0:.0f}s")

if __name__ == "__main__":
    main()
