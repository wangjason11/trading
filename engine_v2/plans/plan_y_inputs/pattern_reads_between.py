"""PLAN_Y stage 2, S5-S7: what a change of the pattern rules (`patterns/structure_patterns.py`) does, measured inside
the run itself - the working tree's rules against the rules of a BASE commit, per window:

    PYTHONIOENCODING=utf-8 PYTHONPATH=. python -W ignore engine_v2/plans/plan_y_inputs/pattern_reads_between.py BASE WORK...

BASE = a commit (its `engine_v2/patterns/structure_patterns.py` is loaded with `git show` and its `BreakoutPatterns`
methods are put in the live class for the "before" run); WORK = `replay_viewer.check_tape` work dirs (`data.pkl`).

- the pattern reads of the BEFORE run (one per frame, first candle, direction, edge, visible end): how many the
  working tree answers otherwise, by kind; which of those the market structure APPLIED before (its events);
- the first-breakout routine's answers (it calls the four pattern functions itself): how many change;
- the output tables (structure events, KL / POI zones, the sub tables), before against after.
`--examples N` prints N reads of each kind (default 2). `--hash` prints one md5 per window of the BEFORE tables: on
a checkout of BASE the same call with `--hash --as-is` must print the same (the "before" run IS the base's rules).
Only the pattern module is taken from BASE: a landing that also changes another module is not measured by this.
"""
import contextlib
import hashlib
import io
import pickle
import subprocess
import sys
import types
from collections import Counter
from pathlib import Path

import engine_v2.multitf.data_bridge as db
import engine_v2.patterns.structure_patterns as sp
import engine_v2.pipeline.orchestrator as orch
import engine_v2.replay_viewer.check_tape as ct
import engine_v2.structure.market_structure as msm
import engine_v2.structure.true_first_breakout as tfb
import engine_v2.structure.unified_probe as up
from engine_v2.common.types import PatternStatus as PS
from engine_v2.plans.plan_y_inputs.s4_first_success import outputs

sys.stdout.reconfigure(encoding="utf-8")
BP, MS = sp.BreakoutPatterns, msm.MarketStructure
ROUTINE, APPLY = tfb.find_true_first_breakout, MS._apply_pattern_at_apply_idx
NEW = {k: v for k, v in vars(BP).items() if not (k.startswith("__") and k != "__init__")}


def base_rules(commit):
    """The BASE commit's `BreakoutPatterns` attributes (its functions keep their own module globals)."""
    src = subprocess.run(["git", "show", f"{commit}:engine_v2/patterns/structure_patterns.py"], capture_output=True,
                         check=True).stdout.decode("utf-8")
    mod = types.ModuleType("structure_patterns_base")
    mod.__dict__["__name__"] = "structure_patterns_base"
    sys.modules[mod.__name__] = mod                      # dataclasses / typing look the module up by name
    exec(compile(src, f"{commit}:structure_patterns.py", "exec"), mod.__dict__)
    return {k: v for k, v in vars(mod.BreakoutPatterns).items() if not (k.startswith("__") and k != "__init__")}


def use(rules):
    for k in set(NEW) | set(rules):
        if k in rules:
            setattr(BP, k, rules[k])
        elif k in vars(BP):
            delattr(BP, k)


def short(ev):
    """(pattern, the candle it takes effect on, how) or None."""
    if ev is None or ev.status not in (PS.SUCCESS, PS.CONFIRMED):
        return None
    return (ev.name, int(ev.confirmation_idx if ev.status == PS.CONFIRMED else ev.end_idx),
            "on its last candle" if ev.status == PS.SUCCESS else "confirmed")


def kind_of(old, new):
    say = lambda r: "no pattern" if r is None else f"{r[0]} {r[2]}"   # noqa: E731
    when = "" if old is None or new is None else (", the same candle" if old[1] == new[1] else
                                                  f", {abs(new[1] - old[1])} candle(s) {'EARLIER' if new[1] < old[1] else 'LATER'}")
    return f"{say(old)} -> {say(new)}{when}"


def run(work: Path, old, before: bool, as_is: bool = False):
    d = pickle.load(open(work / "data.pkl", "rb"))
    h1, m15 = d["h1"], d["m15"]
    h1.attrs["pair"] = d["pair"]

    def cached(pair, tf, s, e, chunk_days=14):
        o = m15.copy()
        o.attrs["pair"] = pair
        return o

    db.fetch_lower_tf_data = cached
    assert ct.hand_over_pick(work, "base", h1)
    stat = dict(reads={}, differ={}, applied={}, tfb={}, tfb_differ={})
    state = {}

    def frame_key(df):
        return (df.attrs.get("timeframe"), str(df["time"].iloc[0])[:16], len(df))

    def with_new(bp, fn):
        """`fn` on a reader of the working tree's rules over the same frame and visible end."""
        use(NEW)
        try:
            return fn(BP(bp.df, end_idx=bp.n_visible - 1))
        finally:
            use(state["before"])

    def detect(self, idx, direction, break_threshold=None):
        was = old["detect_best_for_anchor"](self, idx, direction, break_threshold)
        key = frame_key(self.df) + (int(idx), int(direction), None if break_threshold is None else round(float(break_threshold), 6), int(self.n_visible))
        if key not in stat["reads"]:
            now = with_new(self, lambda nb: nb.detect_best_for_anchor(idx, direction, break_threshold))
            stat["reads"][key] = short(was)
            if short(was) != short(now):
                # each candle from the first to the one the later answer takes effect on (at least 3): its type, then
                # candle direction / volume direction (S7: the direction rule reads both)
                last = max([int(idx) + 2] + [r[1] for r in (short(was), short(now)) if r is not None])
                span = range(int(idx), min(last + 1, self.n_visible))
                vol = self.df["vol_dir"].to_numpy()
                rows = [(self._row(j), int(vol[j])) for j in span]
                stat["differ"][key] = (kind_of(short(was), short(now)), short(was), short(now), str(self.df["time"].iloc[int(idx)])[:16],
                                       " / ".join(f"{r.candle_type} {int(r.direction):+d}/{v:+d}" for r, v in rows))
        return was

    def apply(self, ev, apply_idx, kind):
        void = APPLY(self, ev, apply_idx, kind)
        th = ev.break_threshold_used
        key = frame_key(self.df) + (int(ev.start_idx), int(ev.direction), None if th is None else round(float(th), 6), int(self._bp.n_visible))
        if key in stat["differ"] and not void:
            when = str(self.df["time"].iloc[int(ev.start_idx)])[:16]
            stat["applied"][(self.df.attrs.get("timeframe"), when, kind)] = stat["differ"][key][:3]
        return void

    def first_breakout(bp, current_start, upper_idx, direction, bos0_inner):
        was = ROUTINE(bp, current_start, upper_idx, direction, bos0_inner)
        key = frame_key(bp.df) + (int(current_start), int(upper_idx), int(direction), None if bos0_inner is None else round(float(bos0_inner), 6), int(bp.n_visible))
        if key not in stat["tfb"]:
            now = with_new(bp, lambda nb: ROUTINE(nb, current_start, upper_idx, direction, bos0_inner))
            sig = lambda r: None if r is None else (r.pattern.name, r.pattern_anchor_idx, r.est_idx)   # noqa: E731
            stat["tfb"][key] = sig(was)
            if sig(was) != sig(now):
                stat["tfb_differ"][key] = (sig(was), sig(now))
        return was

    if before:
        state["before"] = dict(old) if as_is else {**old, "detect_best_for_anchor": detect}
        use(state["before"])
        if not as_is:
            MS._apply_pattern_at_apply_idx = apply
            tfb.find_true_first_breakout = up.find_true_first_breakout = first_breakout
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            res = orch.run_pipeline(h1, lower_timeframes=d["lower"], floor_seeds=d["seeds"])
    finally:
        use(NEW)
        MS._apply_pattern_at_apply_idx = APPLY
        tfb.find_true_first_breakout = up.find_true_first_breakout = ROUTINE
    return outputs(res), stat


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    n_ex = int(sys.argv[sys.argv.index("--examples") + 1]) if "--examples" in sys.argv else 2
    if "--examples" in sys.argv:
        args.remove(str(n_ex))
    base, works = args[0], args[1:]
    old = base_rules(base)
    if "--hash" in sys.argv:
        for w in works:
            out, _ = run(Path(w), old if "--as-is" not in sys.argv else NEW, True, as_is="--as-is" in sys.argv)
            print(Path(w).name, hashlib.md5(repr(sorted(out.items())).encode()).hexdigest())
        sys.exit(0)
    print(f"the pattern rules of the working tree against commit {base}'s")
    tot, kinds_all = Counter(), Counter()
    for w in works:
        work = Path(w)
        old_out, st = run(work, old, True)
        new_out, _ = run(work, old, False)
        kinds = Counter(v[0] for v in st["differ"].values())
        kinds_all.update(kinds)
        print(f"== {work.name}")
        print(f"   pattern reads: {len(st['reads'])} ({sum(v is not None for v in st['reads'].values())} with a pattern); "
              f"answered otherwise: {len(st['differ'])}")
        shown = Counter()
        for kind, n in sorted(kinds.items()):
            print(f"      {n:4d}  {kind}")
            # the edge of a read can be None: order None after every number (a bare sort raised on None against a float)
            for key, v in sorted(st["differ"].items(), key=lambda kv: tuple((x is None, 0 if x is None else x) for x in kv[0])):
                if v[0] == kind and shown[kind] < n_ex:
                    shown[kind] += 1
                    print(f"            e.g. {key[0]} first candle {key[3]} ({v[3]}) direction {key[4]:+d}: {v[1]} -> {v[2]}; candles {v[4]}")
        print(f"   of those, applied by the market structure before (events): {len(st['applied'])}")
        for (tf, when, kind), (label, o, n) in sorted(st["applied"].items()):
            print(f"      {tf} {when} {kind}: {label} ({o} -> {n})")
        print(f"   first-breakout answers: {len(st['tfb'])}; changed: {len(st['tfb_differ'])}")
        for key, v in sorted(st["tfb_differ"].items()):
            print(f"      changed {key[:3]} start {key[3]}: {v[0]} -> {v[1]}")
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
        tot["reads"] += len(st["reads"]); tot["differ"] += len(st["differ"]); tot["applied"] += len(st["applied"])
        tot["tfb"] += len(st["tfb"]); tot["tfb_differ"] += len(st["tfb_differ"]); tot["tables"] += len(changed)
    print(f"== all windows: {tot['reads']} pattern reads, {tot['differ']} answered otherwise; {tot['applied']} of them applied "
          f"before; first-breakout answers {tot['tfb']}, {tot['tfb_differ']} changed; {tot['tables']} output tables changed")
    for kind, n in sorted(kinds_all.items()):
        print(f"   {n:4d}  {kind}")
