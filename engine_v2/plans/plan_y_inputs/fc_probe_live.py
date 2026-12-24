"""PLAN_Y stage 2, design point 2 (sec. 10.3): could a first_confluence probe's answer be known at its finalize stamp?

The engine runs a first_confluence probe only once the parent's CTS is confirmed, bounded at the parent CTS anchor, and
stamps the record at the probe's finalize candle (earlier). This replays every first_confluence probe that RAN in the
full run (a cache miss) on the M15 candles up to k only, for every k from its input to past its end bound, two ways:
  `open`  - NO end bound (`probe_end_idx=None`, the code's own live-mode path: Phase 1 skips its retrace check);
  `now`   - the end bound = k ("nothing after now exists": Phase 1 checks the retrace window up to k).
It prints, per probe and way: the full run's answer and every k at which the as-of answer changes.

Usage:  PYTHONPATH=. python engine_v2/plans/plan_y_inputs/fc_probe_live.py WORK      (WORK holds cut_rerun's data.pkl)
"""
import concurrent.futures as cf
import contextlib
import io
import pickle
import sys
from pathlib import Path

import pandas as pd


def capture(work: Path) -> list:
    import engine_v2.multitf.data_bridge as db
    import engine_v2.pipeline.orchestrator as orch
    import engine_v2.structure.unified_probe as up
    d = pickle.load(open(work / "data.pkl", "rb"))
    h1, m15 = d["h1"], d["m15"]
    h1.attrs["pair"] = d["pair"]

    def cached_m15(pair, lower_tf, start, end, chunk_days=14):
        out = m15.copy(); out.attrs["pair"] = pair
        return out
    db.fetch_lower_tf_data = cached_m15
    calls, orig = [], up.unified_probe

    def spy(df, **kw):
        res = orig(df, **kw)
        if kw.get("enable_phase2"):
            calls.append(dict(df=df.copy(), kw=kw, res=(res.status, res.finalize_condition, int(res.starting_idx), res.finalize_idx)))
        return res
    up.unified_probe = spy
    with contextlib.redirect_stdout(io.StringIO()):
        orch.run_pipeline(h1, lower_timeframes=d["lower"], floor_seeds=d["seeds"])
    up.unified_probe = orig
    return calls


def live(args):
    path, i, k, mode = args
    from engine_v2.structure.unified_probe import unified_probe
    c = pickle.load(open(path, "rb"))[i]
    df = c["df"].iloc[:k + 1].copy()
    df.attrs.update(c["df"].attrs)
    kw = dict(c["kw"]); kw["probe_end_idx"] = None if mode == "open" else k
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            r = unified_probe(df, **kw)
        return k, (r.status, r.finalize_condition, int(r.starting_idx), r.finalize_idx)
    except Exception as e:                       # a live call that cannot run is a finding
        return k, ("error", type(e).__name__ + ": " + str(e)[:120], -1, None)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    work = Path(sys.argv[1])
    path = work / "fc_probe_calls.pkl"
    if not path.exists():
        pickle.dump(capture(work), open(path, "wb"))
    calls = pickle.load(open(path, "rb"))
    print(f"first_confluence probes that ran in the full run (cache misses): {len(calls)}\n")
    for i, c in enumerate(calls):
        kw, df = c["kw"], c["df"]
        t = lambda k: (pd.Timestamp(df["time"].iloc[k]) + pd.Timedelta(minutes=15)).strftime("%m-%d %H:%M")
        end = int(kw["probe_end_idx"])
        print(f"probe {i}: direction {kw['direction']:+d}, input M15 {kw['input_idx']}, end bound M15 {end} (the parent CTS anchor, closes {t(end)})")
        print(f"  the full run's answer: {c['res']}")
        lo, hi = int(kw["input_idx"]) + 2, min(len(df) - 1, end + 200)
        ks = list(range(lo, hi + 1))
        for mode in ("open", "now"):
            with cf.ProcessPoolExecutor(16) as ex:
                out = dict(ex.map(live, [(str(path), i, k, mode) for k in ks], chunksize=8))
            print(f"  -- end bound: {'none' if mode == 'open' else 'the last candle (k)'}; (status, condition, starting_idx[, finalize_idx])")
            prev = None
            for k in ks:
                r = out[k] if mode == "open" else out[k][:3]      # with the bound = k the finalize stamp is k itself
                if r != prev:
                    print(f"  data up to M15 {k} (closes {t(k)}): {r}")
                    prev = r
        print()


if __name__ == "__main__":
    main()
