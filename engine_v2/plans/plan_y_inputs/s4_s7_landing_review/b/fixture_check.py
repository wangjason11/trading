"""The two market-structure fixtures S7 moved: old / new fixture under one pattern module (HEAD, or `--sp FILE` = another
commit's structure_patterns.py installed in memory). Read-only.

    PYTHONPATH=. python fixture_check.py [--sp path/to/old/structure_patterns.py]
"""
import importlib.abc
import importlib.machinery
import importlib.util
import io
import os
import sys
from contextlib import redirect_stdout

sys.dont_write_bytecode = True
sys.stdout.reconfigure(encoding="utf-8")
NAME = "engine_v2.patterns.structure_patterns"
REAL = os.path.join(os.getcwd(), "engine_v2", "patterns", "structure_patterns.py")
label = "HEAD"
if "--sp" in sys.argv:
    path = sys.argv[sys.argv.index("--sp") + 1]
    SRC = open(path, encoding="utf-8").read()
    label = "874bb62 (S6)"

    class Loader(importlib.machinery.SourceFileLoader):
        def get_code(self, fullname):
            return compile(SRC, self.path, "exec")

    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, p, target=None):
            if fullname == NAME:
                return importlib.util.spec_from_file_location(fullname, REAL, loader=Loader(fullname, REAL))

    sys.meta_path.insert(0, Finder())

import numpy as np  # noqa: E402
import engine_v2.patterns.structure_patterns as sp  # noqa: E402
from engine_v2.structure.structure_engine import compute_bounded_structure  # noqa: E402
from engine_v2.tests import test_ms_bounded_equals_truncated as tb  # noqa: E402
from engine_v2.tests import test_ms_reversal_on_expiry as tr  # noqa: E402
from engine_v2.tests._cross_fib_limits import NO_P  # noqa: E402

print(f"#### pattern module: {label}; has in_direction: {hasattr(sp, 'in_direction')}")
_R = tb._R


def show(df, lo, hi):
    for j in range(lo, hi + 1):
        r = df.iloc[j]
        print(f"      {j}: o {r.o:.5f} h {r.h:.5f} l {r.l:.5f} c {r.c:.5f}  {r.candle_type:6s} dir {int(r.direction):+d} vol_dir {int(r.vol_dir):+d}  "
              f"big_n0 {int(r.is_big_normal_as0)} big_n1 {int(r.is_big_normal_as1)} big_n2 {int(r.is_big_normal_as2)} big_m0 {int(r.is_big_maru_as0)} big_m1 {int(r.is_big_maru_as1)}")


def pats(df, i, d, T=None):
    bp = sp.BreakoutPatterns(df)
    out = {}
    for p in ("continuous", "one_maru_continuous", "one_maru_opposite", "double_maru"):
        ev = getattr(bp, p)(i, d, T, do_confirm=True)
        out[p] = None if ev is None else (ev.status.name, ev.end_idx, ev.confirmation_idx)
    w = bp.detect_best_for_anchor(i, d, T)
    out["WINNER"] = None if w is None else (w.name, w.status.name, w.end_idx, w.confirmation_idx)
    return out


def events(rows, sd, B=None):
    with redirect_stdout(io.StringIO()):
        res = compute_bounded_structure(tb._prepare_df(rows), 0, sd, end_idx=B, cross_fib_limit=NO_P)
    return res


# ---- (a) _make_l3_priority_preemption, candle 6
new_a = tb._make_l3_priority_preemption()
old_a = list(new_a)
old_a[6] = _R(1.00940, 1.01000, 1.00880, 1.00950)
assert new_a[6] == _R(1.01003, 1.01015, 1.00895, 1.01013)
for name, rows in (("OLD fixture (candle 6 = 1.00940 1.01000 1.00880 1.00950)", old_a), ("NEW fixture (candle 6 = 1.01003 1.01015 1.00895 1.01013)", new_a)):
    df = tb._prepare_df(rows)
    print(f"  (a) L3 {name}")
    show(df, 5, 7)
    print("      patterns from candle 5, up, no edge:", pats(df, 5, 1))
    for B in (6, 7, 9):
        res = events(rows, 1, B)
        est = [(e.type, int(e.idx), e.meta.get("pattern_name"), e.meta.get("confirmed_at")) for e in res.events if e.type == "CTS_ESTABLISHED"]
        upd = [(e.type, int(e.idx), e.meta.get("via")) for e in res.events if e.type == "CTS_UPDATED"]
        print(f"      MS bound {B}: {est} {upd}")

# ---- (b) _p3_review_rows, candle 8
new_b = tr._p3_review_rows()
old_b = list(new_b)
assert new_b[8] == _R(0.59511, 0.59531, 0.59391, 0.59395)
old_b[8] = _R(0.59511, 0.59531, 0.59391, 0.59411)
for name, rows in (("OLD fixture (candle 8 closes .59411)", old_b), ("NEW fixture (candle 8 closes .59395)", new_b)):
    df = tr._prepare_df(rows)
    print(f"  (b) P3 review {name}")
    show(df, 6, 10)
    print("      patterns from candle 7, down, no edge:", pats(df, 7, -1))
    for sd in (-1,):
        res = events(rows, sd)
        key = [(e.type, int(e.idx), e.meta.get("pattern_name") or e.meta.get("via") or e.meta.get("pat") or e.meta.get("to"))
               for e in res.events if e.type in ("CTS_ESTABLISHED", "CTS_CONFIRMED", "REVERSAL_WATCH_START", "REVERSAL_CANDIDATE", "BOS_CONFIRMED")
               or (e.type == "STATE_CHANGED" and e.meta.get("to") == "reversal")]
        print(f"      MS sd {sd}: {key}")
        print(f"      watches {tr._watches(res)} reversals {tr._reversals(res)}")
