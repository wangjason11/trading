"""Reviewer C, script 2 - MarketStructure on random frames.
(A) bounded == truncated (features recomputed on the truncated frame) at EVERY bound, beyond the suite's fixtures.
(B) the 'first knowable' lag of every event of the natural-end run: the smallest bound B >= ev.idx at which the
    bounded run (= what a live reader has at B) holds the same event. lag > 0 = stamped before it is knowable.
    And the events a bounded run holds at idx <= B - 6 (older than every 5-candle horizon) that the natural run never has.
"""
import sys, time, json, io, contextlib, collections
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, pandas as pd
from engine_v2.structure.structure_engine import compute_bounded_structure
from engine_v2.tests.test_bounded_structure import _prepare_df, _make_reversing_data
from engine_v2.tests.test_unified_probe import _make_multicycle_data
from engine_v2.tests._cross_fib_limits import NO_P
from engine_v2.tests.test_ms_bounded_equals_truncated import OUT_COLS, _ev_sig

def rand_rows(seed, adv):
    rng = np.random.default_rng(seed)
    rows, price = [], 0.60000
    def seg(n, d, step, noise):
        nonlocal price
        for _ in range(n):
            body = step + rng.uniform(0, noise)
            if adv and rng.random() < 0.12: body = float(rng.choice([0.0, 0.00001, 0.00003]))      # doji / tiny
            gap = float(rng.choice([-0.0003, -0.00002, 0.00002, 0.0003])) if (adv and rng.random() < 0.25) else 0.0
            o = price + gap; c = o + d * body
            if adv and rows and rng.random() < 0.08: c = rows[-1]["c"]                              # vol_dir 0
            h = max(o, c) + rng.choice([0.0, 0.0001, 0.0004, 0.0012]); l = min(o, c) - rng.choice([0.0, 0.0001, 0.0004, 0.0012])
            rows.append({"o": round(o, 5), "h": round(h, 5), "l": round(l, 5), "c": round(c, 5)})
            price = rows[-1]["c"]
    d = 1
    while len(rows) < 46:
        seg(int(rng.integers(2, 7)), d, float(rng.choice([0.0010, 0.0020, 0.0030])), 0.0006)
        if rng.random() < 0.75:
            seg(int(rng.integers(1, 4)), -d, float(rng.choice([0.0003, 0.0008, 0.0015])), 0.0004)
        if rng.random() < 0.2:
            d = -d
    return rows[:46]

def quiet(fn, *a, **k):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        return fn(*a, **k)

def sig(ev):
    m = ev.meta
    return (ev.type, int(ev.idx), None if ev.price is None else round(float(ev.price), 6),
            m.get("via"), m.get("reason"), m.get("pat"), m.get("pattern"), m.get("pattern_anchor_idx"), m.get("cycle_id"))

def run_frame(name, raw, sd, mode, stats, examples):
    full = quiet(_prepare_df, raw)
    kw = {}
    if mode == "scan":
        kw = {"enforce_cts0_new_extreme": True,
              "bos0_inner": float(full["l"].iloc[0]) if sd == 1 else float(full["h"].iloc[0])}
    n = len(raw)
    try:
        nat = quiet(compute_bounded_structure, full, 0, sd, end_idx=None, cross_fib_limit=NO_P, **kw)
    except Exception as e:
        stats["natural_run_raised"] += 1
        if len(examples) < 12: examples.append(("RAISED natural", name, sd, mode, repr(e)[:200]))
        return
    nat_sigs = [sig(e) for e in nat.events]
    by_B = {}
    for B in range(3, n - 1):
        try:
            b = quiet(compute_bounded_structure, full, 0, sd, end_idx=B, cross_fib_limit=NO_P, **kw)
            t = quiet(compute_bounded_structure, quiet(_prepare_df, raw[: B + 1]), 0, sd, end_idx=None, cross_fib_limit=NO_P, **kw)
        except Exception as e:
            stats["bounded_run_raised"] += 1
            if len(examples) < 12: examples.append(("RAISED bounded", name, sd, mode, B, repr(e)[:200]))
            continue
        stats["bounds"] += 1
        bad = _ev_sig(b.events) != _ev_sig(t.events) or b.reversal_idx != t.reversal_idx
        if not bad:
            try:
                pd.testing.assert_frame_equal(b.df.iloc[: B + 1][OUT_COLS].reset_index(drop=True),
                                              t.df.iloc[: B + 1][OUT_COLS].reset_index(drop=True), check_dtype=False)
            except AssertionError:
                bad = True
        if bad:
            stats["bounded_ne_truncated"] += 1
            if len(examples) < 12: examples.append(("bounded!=truncated", name, sd, mode, B))
        by_B[B] = set(sig(e) for e in b.events)
    # (B) lags
    for s in nat_sigs:
        idx = s[1]
        if idx < 3 or idx > n - 2: continue
        first = next((B for B in range(max(3, idx), n - 1) if B in by_B and s in by_B[B]), None)
        lag = None if first is None else first - idx
        key = (s[0], s[3] or s[4] or "")
        stats["lag"][key][lag] += 1
        if lag not in (0,) and len(stats["lag_examples"][key]) < 3:
            stats["lag_examples"][key].append((name, sd, mode, s, "first B", first))
    nat_set = set(nat_sigs)
    for B, sigs in by_B.items():
        for s in sigs:
            if s[1] <= B - 6 and s not in nat_set:
                key = (s[0], s[3] or s[4] or "")
                stats["bounded_only_old"][key] += 1
                if len(stats["bo_examples"][key]) < 2:
                    stats["bo_examples"][key].append((name, sd, mode, "B", B, s))

def main():
    t0 = time.time()
    stats = dict(bounds=0, bounded_ne_truncated=0, natural_run_raised=0, bounded_run_raised=0,
                 lag=collections.defaultdict(collections.Counter), lag_examples=collections.defaultdict(list),
                 bounded_only_old=collections.Counter(), bo_examples=collections.defaultdict(list))
    examples = []
    seeds = list(range(int(sys.argv[1]), int(sys.argv[2]))) if len(sys.argv) > 2 else list(range(500, 508))
    print("seeds", seeds)
    frames = [("reversing", _make_reversing_data()), ("multicycle", _make_multicycle_data())]
    for s in seeds:
        frames.append((f"rand{s}", rand_rows(s, adv=False)))
        frames.append((f"adv{s}", rand_rows(s, adv=True)))
    for name, raw in frames:
        for sd in (1, -1):
            for mode in ("plain", "scan"):
                run_frame(name, raw, sd, mode, stats, examples)
        print(f"  {name}: bounds so far {stats['bounds']}, bounded!=truncated {stats['bounded_ne_truncated']}, "
              f"raised {stats['natural_run_raised']}+{stats['bounded_run_raised']}  ({time.time()-t0:.0f}s)", flush=True)
    print("\n(A) bounds", stats["bounds"], " bounded != truncated:", stats["bounded_ne_truncated"],
          " raised:", stats["natural_run_raised"], stats["bounded_run_raised"])
    print("examples:", examples if examples else "none")
    print("\n(B) first-knowable lag of the natural run's events, by (type, via/reason): {lag: count}  (None = at no bound)")
    for key in sorted(stats["lag"], key=str):
        print("  ", key, dict(sorted(stats["lag"][key].items(), key=lambda kv: (kv[0] is None, kv[0]))))
        for ex in stats["lag_examples"][key]:
            print("        e.g.", ex)
    print("\n    events of a bounded run at idx <= B-6 that the natural run never has, by (type, via/reason):")
    for key, v in sorted(stats["bounded_only_old"].items(), key=str):
        print("  ", key, v, stats["bo_examples"][key])
    print(f"elapsed {time.time()-t0:.0f}s")

if __name__ == "__main__":
    main()
