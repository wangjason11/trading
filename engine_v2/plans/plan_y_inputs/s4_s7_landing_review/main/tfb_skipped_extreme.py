"""S4-S7 landing review, finding A2, measured on the five windows: of every first-breakout answer, how many take their
"new extreme" from a candle that is neither one of the pattern's own candles nor its confirming candle (a candle the
confirmation skipped), and for those: would the pattern still make a strict new extreme on its own candles + the
confirming candle alone?

    PYTHONIOENCODING=utf-8 PYTHONPATH=. python -W ignore tfb_skipped_extreme.py WORK [WORK ...]
"""
import contextlib
import io
import pickle
import sys
from pathlib import Path

import engine_v2.multitf.data_bridge as db
import engine_v2.pipeline.orchestrator as orch
import engine_v2.replay_viewer.check_tape as ct
import engine_v2.structure.true_first_breakout as tfb
import engine_v2.structure.unified_probe as up

sys.stdout.reconfigure(encoding="utf-8")
ROUTINE = tfb.find_true_first_breakout


def run(work):
    d = pickle.load(open(work / "data.pkl", "rb"))
    h1, m15 = d["h1"], d["m15"]
    h1.attrs["pair"] = d["pair"]

    def cached(pair, tf, s, e, chunk_days=14):
        o = m15.copy()
        o.attrs["pair"] = pair
        return o

    db.fetch_lower_tf_data = cached
    assert ct.hand_over_pick(work, "base", h1)
    seen = {}

    def hook(bp, current_start, upper_idx, direction, bos0_inner):
        r = ROUTINE(bp, current_start, upper_idx, direction, bos0_inner)
        df = bp.df
        key = (df.attrs.get("timeframe"), str(df["time"].iloc[0])[:16], len(df), int(current_start), int(upper_idx), int(direction),
               None if bos0_inner is None else round(float(bos0_inner), 6), int(bp.n_visible))
        if key in seen or r is None:
            seen.setdefault(key, None)
            return r
        p = r.pattern
        own = set(range(int(p.start_idx), int(p.end_idx) + 1))
        conf = getattr(p, "confirmation_idx", None)
        if conf is not None:
            own.add(int(conf))
        ext = int(r.pattern_extreme_idx)
        row = dict(tf=key[0], when=str(df["time"].iloc[int(p.start_idx)])[:16], name=p.name, start=int(p.start_idx), end=int(p.end_idx),
                   conf=conf, ext=ext, skipped=ext not in own, confirmed=conf is not None, gap=(0 if conf is None else int(conf) - int(p.end_idx) - 1))
        if row["skipped"]:
            col = "h" if direction > 0 else "l"
            prior = df[col].iloc[int(current_start):int(p.start_idx)]
            own_ext = max(df[col].iloc[j] for j in own) if direction > 0 else min(df[col].iloc[j] for j in own)
            prior_ext = (prior.max() if direction > 0 else prior.min()) if len(prior) else None
            row["own_new_extreme"] = prior_ext is None or (own_ext > prior_ext if direction > 0 else own_ext < prior_ext)
            row["detail"] = f"own extreme {own_ext:.5f}, prior {prior_ext}, skipped candle {ext} {df[col].iloc[ext]:.5f}"
        seen[key] = row
        return r

    tfb.find_true_first_breakout = up.find_true_first_breakout = hook
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            orch.run_pipeline(h1, lower_timeframes=d["lower"], floor_seeds=d["seeds"])
    finally:
        tfb.find_true_first_breakout = up.find_true_first_breakout = ROUTINE
    return seen


tot = dict(calls=0, answers=0, confirmed=0, with_gap=0, skipped=0, skipped_own_ok=0)
for w in sys.argv[1:]:
    seen = run(Path(w))
    rows = [r for r in seen.values() if r is not None]
    sk = [r for r in rows if r["skipped"]]
    print(f"== {Path(w).name}: calls {len(seen)}, answers {len(rows)}, confirmed {sum(r['confirmed'] for r in rows)}, "
          f"confirmed with a skipped candle before the confirming one {sum(r['gap'] > 0 for r in rows)}, "
          f"extreme ON a skipped candle {len(sk)}")
    for r in sk:
        print("   ", r)
    tot["calls"] += len(seen); tot["answers"] += len(rows); tot["confirmed"] += sum(r["confirmed"] for r in rows)
    tot["with_gap"] += sum(r["gap"] > 0 for r in rows); tot["skipped"] += len(sk)
    tot["skipped_own_ok"] += sum(bool(r.get("own_new_extreme")) for r in sk)
print("== all windows:", tot)
