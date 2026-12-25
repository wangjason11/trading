"""PLAN_Y stage 2 S3b: the market structure's own POI read asked AS OF its candle (`poi_zones.poi_inner_for_fib` on
the candles up to the asked candle and the gaps formed by it), and asked again on the first candle after the CTS
anchor that uses it (`market_structure._maybe_confirm_cts_via_proximity`). Measured per window, the code BEFORE
S3b emulated in the same process (the read on the whole frame, no second ask):

    PYTHONIOENCODING=utf-8 PYTHONPATH=. python -W ignore engine_v2/plans/plan_y_inputs/s3b_ms_read.py WORK...

- the reads: at a CTS event / the second asks; how many answer otherwise than the whole-frame read; how many second
  asks answer otherwise than the first;
- the value the zone-proximity test READS, candle by candle, before and after S3b (every tested candle of every
  market-structure run: mains, sub geometries, probes, proximity views);
- the output tables (structure events, KL / POI zones, the sub tables).
"""
import contextlib
import io
import pickle
import sys
from pathlib import Path

import engine_v2.multitf.data_bridge as db
import engine_v2.pipeline.orchestrator as orch
import engine_v2.replay_viewer.check_tape as ct
import engine_v2.structure.market_structure as msm
import engine_v2.structure.structure_engine as se
import engine_v2.zones.poi_zones as pz

sys.stdout.reconfigure(encoding="utf-8")
NEW_READ = pz.poi_inner_for_fib
MS = msm.MarketStructure
REFRESH, CHECK, CONFIRM = (MS._refresh_poi_inners_for_cycle, MS._check_proximity_at_candle,
                           MS._maybe_confirm_cts_via_proximity)


def whole_frame_read(df, fib_state, fill_threshold, *, tracker, evaluated_at):
    """The read as it was before S3b: the selection on the whole frame and its whole gap list."""
    df.attrs["timeframe"]
    if fib_state is None:
        return None
    ref = tracker.ic_reference(fib_state, df, evaluated_at=int(evaluated_at))
    sel = pz.select_ic(df, fib_state, pz.POIConfig(fill_threshold=fill_threshold), ic_reference=ref)
    if sel.pick is None:
        return None
    ic = int(sel.pick.ic_idx)
    return float(df.loc[ic, "h"]) if int(fib_state.struct_direction) == 1 else float(df.loc[ic, "l"])


def where(df, t):
    return f"{df.attrs.get('timeframe')} frame from {str(df['time'].iloc[0])[:16]} ({len(df)} candles), candle {t} = {str(df['time'].iloc[t])[:16]}"


def outputs(res):
    out = {"H1 events": [repr(e) for e in res.df.attrs.get("structure_events", [])],
           "H1 kl": [repr(z) for z in res.meta.get("kl_zones", [])],
           "H1 poi": [repr(z) for z in res.meta.get("poi_zones", []) or []]}
    for lens, df in (res.meta.get("sub_lens_dfs") or {}).items():
        for name, key in (("events", "events"), ("kl", "kl_zones"), ("poi", "poi_zones"), ("subs", "sids")):
            out[f"{lens} {name}"] = [repr(x) for x in df.attrs.get(key, []) or []]
    return out


def run(work: Path, before: bool):
    d = pickle.load(open(work / "data.pkl", "rb"))
    h1, m15 = d["h1"], d["m15"]
    h1.attrs["pair"] = d["pair"]

    def cached(pair, tf, s, e, chunk_days=14):
        o = m15.copy()
        o.attrs["pair"] = pair
        return o

    db.fetch_lower_tf_data = cached
    assert ct.hand_over_pick(work, "base", h1)
    stat = dict(event_reads=0, second_asks=0, event_differs=[], second_differs=[], tested=[])
    asking_again = [False]

    def read(df, fib_state, fill_threshold, *, tracker, evaluated_at):
        if before:
            return whole_frame_read(df, fib_state, fill_threshold, tracker=tracker, evaluated_at=evaluated_at)
        new = NEW_READ(df, fib_state, fill_threshold, tracker=tracker, evaluated_at=evaluated_at)
        if fib_state is not None and not asking_again[0]:
            stat["event_reads"] += 1
            whole = whole_frame_read(df, fib_state, fill_threshold, tracker=tracker, evaluated_at=evaluated_at)
            if whole != new:
                stat["event_differs"].append(f"{where(df, int(evaluated_at))}, structure {fib_state.structure_id} cycle "
                                             f"{fib_state.cycle_id}, fib {fib_state.bos_idx}..{fib_state.cts_idx}: "
                                             f"whole frame {whole} | as of the candle {new}")
        return new

    def refresh(self, moment):
        st = self.state
        again = asking_again[0]                        # called from the proximity test = the second ask
        was = list(st.poi_inners_for_cycle)
        REFRESH(self, moment)
        if before:
            st.poi_inners_evaluated_at = None          # the code before S3b never asks again
        elif again:
            stat["second_asks"] += 1
            assert before is False and int(moment) > st.cts.idx
            if list(st.poi_inners_for_cycle) != was:
                stat["second_differs"].append(f"{where(self.df, int(moment))}, structure {st.structure_id} cycle "
                                              f"{st.cts_cycle_id}, CTS anchor {st.cts.idx}: first ask {was} | asked "
                                              f"again {st.poi_inners_for_cycle}")

    def confirm(self, i):
        asking_again[0] = True
        try:
            return CONFIRM(self, i)
        finally:
            asking_again[0] = False

    def check(self, i):
        st = self.state
        stat["tested"].append((self.df.attrs.get("timeframe"), str(self.df["time"].iloc[0]), len(self.df),
                               int(st.structure_id), int(st.cts_cycle_id), int(i), tuple(st.poi_inners_for_cycle)))
        return CHECK(self, i)

    se.poi_inner_for_fib = read
    MS._refresh_poi_inners_for_cycle, MS._check_proximity_at_candle = refresh, check
    MS._maybe_confirm_cts_via_proximity = confirm
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            res = orch.run_pipeline(h1, lower_timeframes=d["lower"], floor_seeds=d["seeds"])
    finally:
        se.poi_inner_for_fib = NEW_READ
        MS._refresh_poi_inners_for_cycle, MS._check_proximity_at_candle = REFRESH, CHECK
        MS._maybe_confirm_cts_via_proximity = CONFIRM
    return outputs(res), stat


if __name__ == "__main__":
    tot = dict(event_reads=0, second_asks=0, event_differs=0, second_differs=0, tested=0, tested_differ=0, tables=0)
    for w in sys.argv[1:]:
        work = Path(w)
        old_out, old = run(work, True)
        new_out, new = run(work, False)
        differ = [(a, b) for a, b in zip(old["tested"], new["tested"]) if a != b]
        same_len = len(old["tested"]) == len(new["tested"])
        changed = [k for k in sorted(set(old_out) | set(new_out)) if old_out.get(k) != new_out.get(k)]
        print(f"== {work.name}")
        print(f"   reads at a CTS event: {new['event_reads']}; answering otherwise than the whole-frame read: "
              f"{len(new['event_differs'])}")
        for line in new["event_differs"]:
            print("      " + line)
        print(f"   asked again on the first candle after the CTS anchor that uses the read: {new['second_asks']}; "
              f"answering otherwise than the first ask: {len(new['second_differs'])}")
        for line in new["second_differs"]:
            print("      " + line)
        print(f"   candles the zone-proximity test ran on: {len(old['tested'])} before, {len(new['tested'])} after; "
              f"the POI edge it read differs on {len(differ) if same_len else 'N/A (other candles tested)'}")
        for a, b in differ[:8]:
            print(f"      {a} | {b}")
        print(f"   output tables changed: {len(changed)} {changed if changed else ''}")
        tot["event_reads"] += new["event_reads"]; tot["second_asks"] += new["second_asks"]
        tot["event_differs"] += len(new["event_differs"]); tot["second_differs"] += len(new["second_differs"])
        tot["tested"] += len(new["tested"]); tot["tested_differ"] += len(differ) if same_len else 10**9
        tot["tables"] += len(changed)
    print(f"== all windows: {tot['event_reads']} reads at a CTS event, {tot['event_differs']} answer otherwise than "
          f"the whole-frame read; {tot['second_asks']} second asks, {tot['second_differs']} answer otherwise than the "
          f"first; {tot['tested']} tested candles, the POI edge read differs on {tot['tested_differ']}; "
          f"{tot['tables']} output tables changed")
