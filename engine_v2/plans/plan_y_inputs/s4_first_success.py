"""PLAN_Y stage 2 S4: the first pattern to succeed in real time wins (`BreakoutPatterns.detect_best_for_anchor`), and
the first-breakout routine ranks a tie by the earliest first candle, then the one pattern order
(`true_first_breakout.find_true_first_breakout`). Measured per window, the code BEFORE S4 emulated in the same
process (`continuous` first, then the two-candle successes, then the confirmations; the routine's own order):

    PYTHONIOENCODING=utf-8 PYTHONPATH=. python -W ignore engine_v2/plans/plan_y_inputs/s4_first_success.py WORK...

- the pattern reads of the run before S4 (one per frame, first candle, direction, edge, visible end): how many S4
  answers otherwise, by kind; which of those the market structure APPLIED (its events);
- the first-breakout routine's answers: how many the new order changes; how many winners are not the pattern their
  own first candle's watch returns;
- the output tables (structure events, KL / POI zones, the sub tables), before against after.
`--hash` prints one md5 per window of the emulated "before" tables (the same call on the commit before S4, with
`--hash --as-is`, must print the same: the emulation is the old code).
"""
import contextlib
import hashlib
import io
import pickle
import sys
from collections import Counter
from pathlib import Path

import engine_v2.multitf.data_bridge as db
import engine_v2.pipeline.orchestrator as orch
import engine_v2.replay_viewer.check_tape as ct
import engine_v2.structure.market_structure as msm
import engine_v2.structure.true_first_breakout as tfb
import engine_v2.structure.unified_probe as up
from engine_v2.common.types import PatternStatus as PS
from engine_v2.patterns.structure_patterns import BreakoutPatterns

sys.stdout.reconfigure(encoding="utf-8")
BP, MS = BreakoutPatterns, msm.MarketStructure
NEW_DETECT, NEW_TFB, APPLY = BP.detect_best_for_anchor, tfb.find_true_first_breakout, MS._apply_pattern_at_apply_idx
OLD_RANK = {"continuous": 0, "double_maru": 1, "one_maru_continuous": 2, "one_maru_opposite": 3}


def old_detect(self, idx, direction, break_threshold=None):
    """`detect_best_for_anchor` as it was before S4."""
    cont = self.continuous(idx, direction, break_threshold, do_confirm=False)
    if cont is not None and cont.status == PS.SUCCESS:
        return cont
    two = [getattr(self, p)(idx, direction, break_threshold, do_confirm=False)
           for p in ("one_maru_opposite", "one_maru_continuous", "double_maru")]
    for ev in two:
        if ev is not None and ev.status == PS.SUCCESS:
            return ev
    confirmed = [e for e in (self._confirm_if_needed(ev) for ev in [cont] + two if ev is not None
                             and ev.status == PS.FAIL_NEEDS_CONFIRM) if e.status == PS.CONFIRMED]
    return min(confirmed, key=lambda e: e.confirmation_idx) if confirmed else None     # min keeps the first of a tie


def old_tfb(bp, current_start, upper_idx, direction, bos0_inner):
    """`find_true_first_breakout` as it was before S4: the key (the candle it takes effect, the routine's own order)."""
    df = bp.df
    highs, lows = df["h"].to_numpy(dtype=float), df["l"].to_numpy(dtype=float)
    lo, hi = int(current_start), min(int(upper_idx), len(df) - 1)
    best = best_key = None
    for idx in range(lo, hi + 1):
        if best_key is not None and idx >= best_key[0]:
            break
        for pat, _ in tfb._anchor_candidates(bp, idx, direction, bos0_inner):
            est = tfb._apply_idx(pat)
            if est is None or int(est) > hi:
                continue
            found = tfb.pattern_extreme(highs, lows, pat, direction)
            if found is None or not tfb._is_strict_new_extreme(df, lo, found[0], found[1], direction):
                continue
            key = (int(est), OLD_RANK[str(pat.name)])
            if best_key is None or key < best_key:
                best_key = key
                best = tfb.TrueFirstBreakout(pattern=pat, pattern_anchor_idx=int(pat.start_idx), est_idx=int(est),
                                             pattern_extreme_idx=int(found[0]), pattern_extreme_price=float(found[1]))
    return best


def short(ev):
    if ev is None:
        return None
    return (ev.name, int(ev.confirmation_idx if ev.status == PS.CONFIRMED else ev.end_idx))


def outputs(res):
    out = {"H1 events": [event_row(e) for e in res.df.attrs.get("structure_events", [])],
           "H1 kl": [repr(z) for z in res.meta.get("kl_zones", [])],
           "H1 poi": [repr(z) for z in res.meta.get("poi_zones", []) or []]}
    for lens, df in (res.meta.get("sub_lens_dfs") or {}).items():
        out[f"{lens} events"] = [event_row(e) for e in df.attrs.get("events", []) or []]
        for name, key in (("kl", "kl_zones"), ("poi", "poi_zones"), ("subs", "sids")):
            out[f"{lens} {name}"] = [repr(x) for x in df.attrs.get(key, []) or []]
    return out


def event_row(e):
    """One event as text: what a reader needs first (type, candle, sub, cycle, pattern), then the whole event."""
    m = e.meta or {}
    head = " ".join(f"{k}={m[k]}" for k in ("sub_id", "cycle_id", "via", "pattern_name", "pattern_anchor_idx",
                                           "cts_anchor_idx", "bos_anchor_idx", "to", "reason") if k in m)
    return f"{e.type} @{int(e.idx)} price={e.price} {head} || {e!r}"


def run(work: Path, before: bool, as_is: bool = False):
    d = pickle.load(open(work / "data.pkl", "rb"))
    h1, m15 = d["h1"], d["m15"]
    h1.attrs["pair"] = d["pair"]

    def cached(pair, tf, s, e, chunk_days=14):
        o = m15.copy()
        o.attrs["pair"] = pair
        return o

    db.fetch_lower_tf_data = cached
    assert ct.hand_over_pick(work, "base", h1)
    stat = dict(reads={}, differ={}, applied={}, tfb={}, tfb_differ={}, tfb_not_watch={})

    def frame_key(df):
        return (df.attrs.get("timeframe"), str(df["time"].iloc[0])[:16], len(df))

    def detect(self, idx, direction, break_threshold=None):
        old = old_detect(self, idx, direction, break_threshold)
        key = frame_key(self.df) + (int(idx), int(direction), None if break_threshold is None else round(float(break_threshold), 6), int(self.n_visible))
        if key not in stat["reads"]:
            new = NEW_DETECT(self, idx, direction, break_threshold)
            stat["reads"][key] = short(old)
            if short(old) != short(new):
                cont = self.continuous(idx, direction, break_threshold, do_confirm=False)
                kind = ("a two-candle pattern on the second candle, before the continuous on the third"
                        if old is not None and new is not None and old.name == "continuous" and old.status == PS.SUCCESS
                        and int(new.end_idx) == int(idx) + 1 and new.status == PS.SUCCESS and cont is not None else "OTHER")
                stat["differ"][key] = (kind, short(old), short(new), str(self.df["time"].iloc[int(idx)])[:16])
        return old

    def apply(self, ev, apply_idx, kind):
        void = APPLY(self, ev, apply_idx, kind)
        th = ev.break_threshold_used
        key = frame_key(self.df) + (int(ev.start_idx), int(ev.direction), None if th is None else round(float(th), 6), int(self._bp.n_visible))
        if key in stat["differ"] and not void:
            when = str(self.df["time"].iloc[int(ev.start_idx)])[:16]
            stat["applied"][(self.df.attrs.get("timeframe"), when, kind)] = stat["differ"][key][1:3]
        return void

    def first_breakout(bp, current_start, upper_idx, direction, bos0_inner):
        old = old_tfb(bp, current_start, upper_idx, direction, bos0_inner)
        key = frame_key(bp.df) + (int(current_start), int(upper_idx), int(direction), None if bos0_inner is None else round(float(bos0_inner), 6), int(bp.n_visible))
        if key not in stat["tfb"]:
            new = NEW_TFB(bp, current_start, upper_idx, direction, bos0_inner)
            sig = lambda r: None if r is None else (r.pattern.name, r.pattern_anchor_idx, r.est_idx)   # noqa: E731
            stat["tfb"][key] = sig(old)
            if sig(old) != sig(new):
                stat["tfb_differ"][key] = (sig(old), sig(new))
            if new is not None:
                watch = NEW_DETECT(bp, new.pattern_anchor_idx, direction, bos0_inner)
                if short(watch) != short(new.pattern):
                    stat["tfb_not_watch"][key] = (sig(new), short(watch), str(bp.df["time"].iloc[new.pattern_anchor_idx])[:16])
        return old

    if before and not as_is:
        BP.detect_best_for_anchor, MS._apply_pattern_at_apply_idx = detect, apply
        tfb.find_true_first_breakout = up.find_true_first_breakout = first_breakout
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            res = orch.run_pipeline(h1, lower_timeframes=d["lower"], floor_seeds=d["seeds"])
    finally:
        BP.detect_best_for_anchor, MS._apply_pattern_at_apply_idx = NEW_DETECT, APPLY
        tfb.find_true_first_breakout = up.find_true_first_breakout = NEW_TFB
    return outputs(res), stat


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if "--hash" in sys.argv:
        for w in args:
            out, _ = run(Path(w), True, as_is="--as-is" in sys.argv)
            print(Path(w).name, hashlib.md5(repr(sorted(out.items())).encode()).hexdigest())
        sys.exit(0)
    tot = Counter()
    for w in args:
        work = Path(w)
        old_out, st = run(work, True)
        new_out, _ = run(work, False)
        kinds = Counter(v[0] for v in st["differ"].values())
        print(f"== {work.name}")
        print(f"   pattern reads: {len(st['reads'])} ({sum(v is not None for v in st['reads'].values())} with a pattern); "
              f"S4 answers otherwise on {len(st['differ'])}: {dict(kinds)}")
        for key, v in sorted(st["differ"].items())[:0 if "--quiet" in sys.argv else 400]:
            if v[0] == "OTHER":
                print(f"      OTHER {key} {v}")
        print(f"   of those, applied by the market structure before S4 (events): {len(st['applied'])}")
        for (tf, when, kind), (o, n) in sorted(st["applied"].items()):
            print(f"      {tf} {when} {kind}: {o[0]} taking effect on candle {o[1]} -> {n[0]} on candle {n[1]}")
        print(f"   first-breakout answers: {len(st['tfb'])}; the new order changes {len(st['tfb_differ'])}; winners that "
              f"are not their own first candle's watch result: {len(st['tfb_not_watch'])}")
        for key, v in list(sorted(st["tfb_differ"].items()))[:10]:
            print(f"      changed {key[:3]} start {key[3]}: {v[0]} -> {v[1]}")
        for key, v in list(sorted(st["tfb_not_watch"].items()))[:10]:
            print(f"      not the watch's {key[:3]} start {key[3]}: routine {v[0]}, the watch from {v[2]} gives {v[1]}")
        changed = {k: (len(set(old_out.get(k, [])) - set(new_out.get(k, []))), len(set(new_out.get(k, [])) - set(old_out.get(k, []))),
                       len(old_out.get(k, [])), len(new_out.get(k, [])))
                   for k in sorted(set(old_out) | set(new_out)) if old_out.get(k) != new_out.get(k)}
        print(f"   output tables changed: {len(changed)}")
        for k, (gone, came, n0, n1) in changed.items():
            print(f"      {k}: {n0} -> {n1} rows; {gone} only before, {came} only after")
            if k.endswith("events"):
                for mark, a, b in (("-", old_out, new_out), ("+", new_out, old_out)):
                    for row in a.get(k, []):
                        if row not in set(b.get(k, [])):
                            print(f"         {mark} {row.split(' || ')[0]}")
        tot["reads"] += len(st["reads"]); tot["differ"] += len(st["differ"]); tot["other"] += kinds.get("OTHER", 0)
        tot["applied"] += len(st["applied"]); tot["tfb"] += len(st["tfb"]); tot["tfb_differ"] += len(st["tfb_differ"])
        tot["tfb_not_watch"] += len(st["tfb_not_watch"]); tot["tables"] += len(changed)
    print(f"== all windows: {tot['reads']} pattern reads, S4 answers otherwise on {tot['differ']} ({tot['other']} of a kind "
          f"other than the expected one); {tot['applied']} of them applied before S4; first-breakout answers {tot['tfb']}, "
          f"{tot['tfb_differ']} changed by the new order, {tot['tfb_not_watch']} not their watch's result; "
          f"{tot['tables']} output tables changed")
