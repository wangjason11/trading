"""PLAN_Y stage 2 S8 - the BUILD against step 0: with the watch sets the only reversal path (the look-ahead
scheduling and the reversal step winner removed), every table of the five windows must equal step 0's switch-on run
(`s8_step0.py` at commit 9bf15c3, `WATCH_SETS = True`) except what the build adds on purpose:
  * `REVERSAL_WATCH_END` events (new);
  * `expires_idx` on `REVERSAL_WATCH_START` / `REVERSAL_CANDIDATE` (a watch's own last candle, no longer clamped at
    the run's data edge);
  * `winning_lock` on the reversal's `STATE_CHANGED` (new; on the candidate since step 0);
  * the H1 columns `pending_reversal_*` (removed) and `watch_tracker` / `watch_tracker_idx` (added).
Both sides are normalised for exactly these and compared; anything else is printed.

    # step 0's side, from a worktree of 9bf15c3 (its own engine_v2 first on the path):
    PYTHONPATH=<worktree> python engine_v2/plans/plan_y_inputs/s8_build_check.py dump --sets OUT_A WORK...
    # the build's side:
    PYTHONPATH=. python engine_v2/plans/plan_y_inputs/s8_build_check.py dump OUT_B WORK...
    PYTHONPATH=. python engine_v2/plans/plan_y_inputs/s8_build_check.py diff OUT_A OUT_B
"""
import pickle
import re
import sys
import warnings
from collections import Counter
from pathlib import Path

warnings.simplefilter("ignore")
sys.stdout.reconfigure(encoding="utf-8")

END_REPR = re.compile(r"StructureEvent\(idx=\d+, category='STRUCTURE', type='REVERSAL_WATCH_END', price=[^,]+, meta=\{[^{}]*\}\)(, )?")
EXPIRES = re.compile(r"'expires_idx': \d+(, )?|expires_idx=\d+ ?|\('expires_idx', \d+\)(, )?")
WINNING = re.compile(r", 'winning_lock': [0-9.]+|, \('winning_lock', [0-9.]+\)")
COLS_OFF = ("pending_reversal_pattern_anchor_idx", "pending_reversal_apply_idx", "watch_tracker", "watch_tracker_idx")


def dump(out: Path, works, sets: bool):
    import engine_v2.plans.plan_y_inputs.s8_step0 as t
    out.mkdir(parents=True, exist_ok=True)
    for w in works:
        res = t.run(Path(w), sets)
        tabs = t.tables(res)
        cols = {c: [repr(v) for v in res.df[c].tolist()] for c in res.df.columns}
        ends = Counter()
        for name, attrs in [("H1", res.df.attrs)] + [(l, d.attrs) for l, d in (res.meta.get("sub_lens_dfs") or {}).items()]:
            for e in (attrs.get("structure_events") or attrs.get("events") or []):
                if e.type == "REVERSAL_WATCH_END":
                    ends[(name, e.meta["outcome"])] += 1
        pickle.dump(dict(tables=tabs, cols=cols, ends=dict(ends)), open(out / (Path(w).name + ".pkl"), "wb"))
        print(f"dumped {Path(w).name}: {len(tabs)} tables, watch ends {dict(ends)}", flush=True)


def norm(rows):
    out = []
    for r in rows:
        if r.startswith("REVERSAL_WATCH_END @"):
            continue
        r = END_REPR.sub("", r)
        out.append(WINNING.sub("", EXPIRES.sub("", r)))
    return out


def diff(a: Path, b: Path):
    total = 0
    for fa in sorted(a.glob("*.pkl")):
        A, B = pickle.load(open(fa, "rb")), pickle.load(open(b / fa.name, "rb"))
        ta, tb = A["tables"], B["tables"]
        bad = []
        for k in sorted(set(ta) | set(tb)):
            if k not in ta or k not in tb:
                bad.append((k, "only on one side"))
                continue
            x, y = norm(ta[k]), norm(tb[k])
            if x != y:
                ca, cb = Counter(x), Counter(y)
                bad.append((k, f"rows {len(x)} -> {len(y)}; -{sum((ca - cb).values())} +{sum((cb - ca).values())}",
                            sorted((ca - cb).elements())[:6], sorted((cb - ca).elements())[:6]))
        cols = sorted((set(A["cols"]) | set(B["cols"])) - set(COLS_OFF))
        col_bad = [c for c in cols if A["cols"].get(c) != B["cols"].get(c)]
        print(f"\n== {fa.stem}: {len(ta)} tables; differing after the normalisation: {len(bad)}; H1 columns differing: {col_bad}")
        print(f"   REVERSAL_WATCH_END in the build: {B['ends']}")
        print(f"   H1 columns: removed {sorted(set(A['cols']) - set(B['cols']))}, added {sorted(set(B['cols']) - set(A['cols']))}")
        raw_changed = [k for k in sorted(set(ta) & set(tb)) if ta[k] != tb[k]]
        print(f"   tables differing BEFORE the normalisation: {raw_changed}")
        for item in bad:
            print("   !!", item[0], item[1])
            for rows, mark in ((item[2:3], "-"), (item[3:4], "+")):
                for group in rows:
                    for r in group:
                        print(f"        {mark} {r[:420]}")
        total += len(bad) + len(col_bad)
    print(f"\ndifferences beyond the build's own: {total}")
    return total


if __name__ == "__main__":
    if sys.argv[1] == "dump":
        args = sys.argv[2:]
        sets = "--sets" in args
        args = [x for x in args if x != "--sets"]
        dump(Path(args[0]), args[1:], sets)
    else:
        sys.exit(1 if diff(Path(sys.argv[2]), Path(sys.argv[3])) else 0)
