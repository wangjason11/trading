"""Differential run: the original pattern code against each mutant on random frames (nothing written into the repo).

    PYTHONPATH=. python diff_run.py MUTANTS.py OUT.json [--jobs N] [--only id,id]

Per mutant: how many (frame, first candle, direction, edge) keys get another answer from any of
  - the four pattern functions (do_confirm=True): status, last candle, confirming candle, confirmation threshold;
  - status_at for every k of the watch; detect_best_for_anchor;
and how many first-breakout calls / cross-limit calls answer otherwise. Three frame families:
  T1 = the tests' own `_random_frame` (vol_dir = candle direction), T2 = the tests' `_two_direction_frame`,
  G  = reviewer B's grid frames (prices on a 1-pip grid so closes fall AT edges / mids / thresholds; vol_dir computed
       from the closes; gaps between candles so candle and volume direction differ).
"""
import importlib.util
import json
import multiprocessing as mp
import os
import sys
import types

import numpy as np
import pandas as pd

REPO = os.getcwd()
MODS = [("engine_v2/features/candles_v2.py", "engine_v2.features.candles_v2"),
        ("engine_v2/patterns/structure_patterns.py", "engine_v2.patterns.structure_patterns"),
        ("engine_v2/structure/true_first_breakout.py", "engine_v2.structure.true_first_breakout"),
        ("engine_v2/patterns/cross_limit_watch.py", "engine_v2.patterns.cross_limit_watch")]
_FLAGS = ("is_big_normal_as0", "is_big_normal_as1", "is_big_normal_as2", "is_big_maru_as0", "is_big_maru_as1")


def build(replaced):
    """Fresh module objects of the four modules (dependency order), `replaced` = {relpath: mutated source}."""
    import engine_v2.features.candles_v2, engine_v2.patterns.structure_patterns  # noqa: F401,E401
    import engine_v2.structure.true_first_breakout, engine_v2.patterns.cross_limit_watch  # noqa: F401,E401
    saved = {name: sys.modules[name] for _, name in MODS}
    out = {}
    try:
        for rel, name in MODS:
            src = replaced.get(rel) or open(os.path.join(REPO, rel), encoding="utf-8").read()
            mod = types.ModuleType(name)
            mod.__file__ = os.path.join(REPO, rel)
            sys.modules[name] = mod
            exec(compile(src, rel, "exec"), mod.__dict__)
            out[name.rsplit(".", 1)[1]] = mod
    finally:
        for name, m in saved.items():
            sys.modules[name] = m
    return out


def grid_frame(seed, n=80):
    rng = np.random.default_rng(5000 + seed)
    f = lambda x: round(x * 1e-4, 5)                     # noqa: E731
    rows, price, trend, prev_c = [], 10000, 1, None
    while len(rows) < n:
        if rng.random() < 0.15:
            trend = -trend
        d = trend if rng.random() < 0.75 else -trend
        body = int(rng.choice([0, 1, 2, 3, 6, 12, 30], p=[.08, .17, .2, .15, .15, .15, .1]))
        o, c = price, price + d * body
        h = max(o, c) + int(rng.choice([0, 1, 2, 5, 15], p=[.3, .25, .2, .15, .1]))
        l = min(o, c) - int(rng.choice([0, 1, 2, 5, 15], p=[.3, .25, .2, .15, .1]))
        row = dict(o=f(o), h=f(h), l=f(l), c=f(c), candle_type=str(rng.choice(["normal", "maru", "pinbar"], p=[.3, .45, .25])),
                   direction=int(np.sign(c - o)), candle_len=f(h - l), body_len=f(abs(c - o)), mid_price=round((h + l) / 2 * 1e-4, 6),
                   vol_dir=0 if prev_c is None else int(np.sign(c - prev_c)))
        row.update({k: int(rng.random() < 0.6) for k in _FLAGS})
        rows.append(row)
        prev_c = c
        price = c + int(rng.choice([0, 0, 0, 1, -1, 2, -2]))
    return pd.DataFrame(rows)


def frames():
    from engine_v2.tests.test_plan_y_s4_first_success import _random_frame, _thresholds
    from engine_v2.tests.test_plan_y_s7_direction_rule import _two_direction_frame
    out = []
    for s in range(20):
        df = _random_frame(s)
        out.append(("T1", s, df, lambda df, i, d: _thresholds(df, i, d)))
    for s in range(20):
        df = _two_direction_frame(s)
        out.append(("T2", s, df, lambda df, i, d: _thresholds(df, i, d)))

    def grid_T(df, i, d):
        c, o = float(df.at[i, "c"]), float(df.at[i, "o"])
        return (None, c, round(c - d * 1e-4, 5), round(c - d * 4e-4, 5), o)
    for s in range(36):
        out.append(("G", s, grid_frame(s), grid_T))
    return out


def _ev(ev):
    if ev is None:
        return None
    th = ev.confirmation_threshold
    return (ev.name, ev.status.name, int(ev.end_idx), None if ev.confirmation_idx is None else int(ev.confirmation_idx),
            None if th is None else round(float(th), 6))


def _try(fn):
    try:
        return fn()
    except Exception as e:                                # a mutant that raises: an answer of its own
        return f"EXC:{type(e).__name__}"


def answers(mods, fr):
    sp, tf, cl = mods["structure_patterns"], mods["true_first_breakout"], mods["cross_limit_watch"]
    pat, tfb, clw = {}, {}, {}
    for fam, s, df, Tf in fr:
        n = len(df)
        bp = _try(lambda: sp.BreakoutPatterns(df))
        if isinstance(bp, str):
            pat[(fam, s)] = bp
            continue
        for i in range(n):
            for d in (1, -1):
                for T in Tf(df, i, d):
                    a = []
                    for p in ("continuous", "one_maru_opposite", "one_maru_continuous", "double_maru"):
                        a.append(_try(lambda: _ev(getattr(bp, p)(i, d, T, do_confirm=True))))
                        a.append(tuple(_try(lambda: bp.status_at(p, i, d, T, k)) for k in range(i, min(i + 5, n - 1) + 1)))
                    a.append(_try(lambda: _ev(bp.detect_best_for_anchor(i, d, T))))
                    pat[(fam, s, i, d, T)] = tuple(a)
        closes = df["c"].to_numpy(dtype=float)
        for start in range(0, n - 3, 2):
            for d in (1, -1):
                for bos in (None, float(closes[start]), round(float(closes[start]) + d * 3e-4, 5)):
                    for upper in (n - 1, start + 9):
                        def call():
                            r = tf.find_true_first_breakout(bp, start, upper, d, bos)
                            return None if r is None else (r.pattern.name, r.pattern_anchor_idx, r.est_idx, r.pattern_extreme_idx,
                                                           round(r.pattern_extreme_price, 6), r.pattern.status.name)
                        tfb[(fam, s, start, d, bos, upper)] = _try(call)
        for sd in (1, -1):
            for base in (10, 30, 50):
                for off in (0.0, 2e-4, 2e-3):
                    thr = round(float(closes[base]) + sd * off, 5)
                    clw[(fam, s, sd, thr, None)] = _try(lambda: cl.find_cross_limit_break(df, thr, sd, 5))
                    for t in range(base, min(base + 14, n), 3):
                        clw[(fam, s, sd, thr, t)] = _try(lambda: cl.find_cross_limit_break(df, thr, sd, 5, known_at=t))
    return pat, tfb, clw


_BASE = None


def work(mut):
    global _BASE
    sys.stdout.reconfigure(encoding="utf-8")
    fr = frames()
    if _BASE is None:
        _BASE = answers(build({}), fr)
    mid, rel, old, new = mut
    src = open(os.path.join(REPO, rel), encoding="utf-8").read()
    assert src.count(old) == 1, mid
    got = answers(build({rel: src.replace(old, new)}), fr)
    res = dict(id=mid)
    for label, base, mine in zip(("pattern", "tfb", "clw"), _BASE, got):
        by = {}
        for k in base:
            if base[k] != mine.get(k):
                by[k[0]] = by.get(k[0], 0) + 1
        res[label] = by
        res[label + "_n"] = len(base)
        if label == "pattern":
            # which part of the answer differs
            parts = dict(functions=0, statuses=0, winner=0, raises=0)
            for k in base:
                b, m = base[k], mine.get(k)
                if b == m or isinstance(b, str) or isinstance(m, str) or m is None:
                    continue
                parts["functions"] += any(b[j] != m[j] for j in (0, 2, 4, 6))
                parts["statuses"] += any(b[j] != m[j] for j in (1, 3, 5, 7))
                parts["winner"] += b[8] != m[8]
                parts["raises"] += "EXC" in repr(m)
            res["parts"] = parts
    return res


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    a = sys.argv[1:]
    spec = importlib.util.spec_from_file_location("mutants", a[0])
    mm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mm)
    only = set(a[a.index("--only") + 1].split(",")) if "--only" in a else None
    muts = [m for m in mm.MUT if only is None or m[0] in only]
    jobs = int(a[a.index("--jobs") + 1]) if "--jobs" in a else 12
    with mp.Pool(jobs) as pool:
        res = pool.map(work, muts, chunksize=1)
    json.dump(res, open(a[1], "w"), indent=1)
    for r in res:
        print(f"{r['id']:58s} pattern {sum(r['pattern'].values()):6d} {r['pattern']}  parts {r.get('parts')}  tfb {sum(r['tfb'].values()):5d} {r['tfb']}  clw {sum(r['clw'].values()):4d} {r['clw']}")
    print("keys:", res[0]["pattern_n"], res[0]["tfb_n"], res[0]["clw_n"])
