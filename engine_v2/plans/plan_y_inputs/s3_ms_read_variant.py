"""PLAN_Y stage 2 S3 finding: the market structure's in-flight POI read (`poi_zones.poi_inner_for_fib`) runs the IC
selection on its whole frame, so at a moment m it can count an imbalance whose first c3 closes after m. VARIANT: the
same read on the candles up to m, with the imbalances formed by m (what the S3 as-of asks do). Measured, no engine
code changed:

    PYTHONIOENCODING=utf-8 PYTHONPATH=. python -W ignore engine_v2/plans/plan_y_inputs/s3_ms_read_variant.py WORK...

Per window: every read (all market-structure runs: mains, sub geometries, probes, proximity views) where the two
answers differ, and what the variant run changes in the outputs (structure events, KL / POI zones, the sub tables).
"""
import contextlib
import io
import pickle
import sys
from pathlib import Path

import engine_v2.multitf.data_bridge as db
import engine_v2.pipeline.orchestrator as orch
import engine_v2.replay_viewer.check_tape as ct
import engine_v2.structure.structure_engine as se
import engine_v2.zones.poi_zones as pz

sys.stdout.reconfigure(encoding="utf-8")
REAL = pz.poi_inner_for_fib
SITES = [se]


def cut_frame(df, t):
    bare = df.copy(deep=False)
    bare.attrs = {}
    frame = bare.iloc[: t + 1]
    frame.attrs = {**{k: v for k, v in df.attrs.items() if isinstance(v, (str, int, float, bool))},
                   "imbalances": [i for i in df.attrs.get("imbalances", []) if i.formed_at <= t]}
    return frame


def make(use_cut: bool, differing: list, n: list):
    def read(df, fib_state, fill_threshold, *, tracker, evaluated_at):
        whole = REAL(df, fib_state, fill_threshold, tracker=tracker, evaluated_at=evaluated_at)
        if fib_state is None:
            return whole
        t = int(evaluated_at)
        cut = REAL(cut_frame(df, t), fib_state, fill_threshold, tracker=tracker, evaluated_at=t)
        n[0] += 1
        if cut != whole:
            differing.append((df.attrs.get("timeframe"), str(df["time"].iloc[0])[:16], len(df), str(df["time"].iloc[t])[:16],
                              int(fib_state.structure_id), int(fib_state.cycle_id), int(fib_state.bos_idx),
                              int(fib_state.cts_idx), t, whole, cut))
        return cut if use_cut else whole
    return read


def outputs(res):
    out = {}
    out["H1 events"] = [repr(e) for e in res.df.attrs.get("structure_events", [])]
    out["H1 kl"] = [repr(z) for z in res.meta.get("kl_zones", [])]
    out["H1 poi"] = [repr(z) for z in res.meta.get("poi_zones", []) or []]
    for lens, df in (res.meta.get("sub_lens_dfs") or {}).items():
        out[f"{lens} events"] = [repr(e) for e in df.attrs.get("events", []) or []]
        out[f"{lens} kl"] = [repr(z) for z in df.attrs.get("kl_zones", []) or []]
        out[f"{lens} poi"] = [repr(z) for z in df.attrs.get("poi_zones", []) or []]
        out[f"{lens} subs"] = [repr(s) for s in df.attrs.get("sids", []) or []]
    return out


def run(work: Path, use_cut: bool):
    d = pickle.load(open(work / "data.pkl", "rb"))
    h1, m15 = d["h1"], d["m15"]
    h1.attrs["pair"] = d["pair"]

    def cached(pair, tf, s, e, chunk_days=14):
        o = m15.copy()
        o.attrs["pair"] = pair
        return o

    db.fetch_lower_tf_data = cached
    assert ct.hand_over_pick(work, "base", h1)
    differing, n = [], [0]
    for m in SITES:
        m.poi_inner_for_fib = make(use_cut, differing, n)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            res = orch.run_pipeline(h1, lower_timeframes=d["lower"], floor_seeds=d["seeds"])
    finally:
        for m in SITES:
            m.poi_inner_for_fib = REAL
    return outputs(res), differing, n[0]


if __name__ == "__main__":
    for w in sys.argv[1:]:
        work = Path(w)
        base, diff_b, n_b = run(work, False)
        var, diff_v, n_v = run(work, True)
        print(f"== {work.name}: {n_b} in-flight reads with a fib in the run as it is; the whole-frame answer differs "
              f"from the as-of answer on {len(diff_b)} ({len(set(diff_b))} distinct)")
        for r in sorted(set(diff_b)):
            print(f"   {r[0]} frame from {r[1]} ({r[2]} candles), structure {r[4]} cycle {r[5]}, fib {r[6]}..{r[7]}, "
                  f"moment {r[8]} = {r[3]}: whole frame {r[9]} | as of the moment {r[10]}")
        changed = 0
        for key in sorted(set(base) | set(var)):
            a, b = base.get(key, []), var.get(key, [])
            if a != b:
                changed += 1
                gone = [x for x in a if x not in b]
                new = [x for x in b if x not in a]
                print(f"   VARIANT changes {key}: {len(a)} -> {len(b)} rows; {len(gone)} only before, {len(new)} only after")
                for x in gone[:6]:
                    print("      - " + x[:330])
                for x in new[:6]:
                    print("      + " + x[:330])
        print(f"   the variant run (the read as of its moment): {n_v} reads, {len(set(diff_v))} distinct where the "
              f"whole frame would have answered otherwise; output tables changed: {changed}")
