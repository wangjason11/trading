"""PLAN_Y stage 2 S3: where the IC selection on the WHOLE frame (the market structure's own in-flight read,
`poi_zones.poi_inner_for_fib`) picks another candle than the selection on the candles up to the moment it is asked.

    PYTHONIOENCODING=utf-8 PYTHONPATH=. python -W ignore engine_v2/plans/plan_y_inputs/s3_whole_frame_pick.py WORK

Prints each such ask with its frame, the two selections' checks, the imbalances that differ, and every in-flight read
the market structure runs made for that fib (moment, the inner it got).
"""
import contextlib
import io
import pickle
import sys
from pathlib import Path

import engine_v2.multitf.data_bridge as db
import engine_v2.pipeline.orchestrator as orch
import engine_v2.replay_viewer.check_tape as ct
import engine_v2.structure.market_structure as ms
import engine_v2.zones.poi_zones as pz

sys.stdout.reconfigure(encoding="utf-8")
work = Path(sys.argv[1])
d = pickle.load(open(work / "data.pkl", "rb"))
h1, m15 = d["h1"], d["m15"]
h1.attrs["pair"] = d["pair"]


def cached(pair, tf, s, e, chunk_days=14):
    out = m15.copy()
    out.attrs["pair"] = pair
    return out


db.fetch_lower_tf_data = cached
assert ct.hand_over_pick(work, "base", h1)
real_asks, real_select, real_refresh = pz._pick_asks, pz.select_ic, ms.MarketStructure._refresh_poi_inners_for_cycle
asking, found, reads = [], [], []


def describe(sel):
    return [(int(c.ic_idx), "IC candidate" if c in sel.ic_candidates else "no") for c in sel.checks]


def select_both(frame, fs, config, **kw):
    sel = real_select(frame, fs, config, **kw)
    if asking and len(frame) < len(asking[-1]):
        df = asking[-1]
        whole = real_select(df, fs, config, **kw)
        a = None if sel.pick is None else int(sel.pick.ic_idx)
        b = None if whole.pick is None else int(whole.pick.ic_idx)
        if a != b:
            t = len(frame) - 1
            known = {(i.start_idx, i.end_idx) for i in frame.attrs["imbalances"]}
            later = [i for i in df.attrs["imbalances"] if (i.start_idx, i.end_idx) not in known
                     and i.start_idx <= fs.cts_idx + 1]
            found.append(dict(
                tf=df.attrs.get("timeframe"), first=str(df["time"].iloc[0]), t=t, t_time=str(df["time"].iloc[t]),
                sid=fs.structure_id, cycle=fs.cycle_id, bos=fs.bos_idx, cts=fs.cts_idx, cut=a, whole=b,
                cut_checks=describe(sel), whole_checks=describe(whole),
                later=[(i.start_idx, i.end_idx, i.formed_at, i.direction) for i in later],
                candles=[(k, str(df["time"].iloc[k])[5:16], float(df["o"].iloc[k]), float(df["h"].iloc[k]),
                          float(df["l"].iloc[k]), float(df["c"].iloc[k])) for k in range(max(0, fs.bos_idx - 1), min(len(df), fs.cts_idx + 4))],
            ))
    return sel


def asks_twice(df, tracker, config, est, life):
    out = real_asks(df, tracker, config, est, life)
    asking.append(df)
    pz.select_ic = select_both
    try:
        real_asks(df, tracker, config, est, life)
    finally:
        pz.select_ic = real_select
        asking.pop()
    return out


def refresh(self, moment):
    real_refresh(self, moment)
    st = self.state
    df = self._resolver_df()
    fib = None if self._fib_tracker is None else self._fib_tracker.representative_fib(int(st.structure_id), int(st.cts_cycle_id))
    reads.append((df.attrs.get("timeframe"), str(df["time"].iloc[0]), len(df), int(st.structure_id), int(st.cts_cycle_id),
                  int(moment), None if fib is None else (int(fib.bos_idx), int(fib.cts_idx)), tuple(st.poi_inners_for_cycle)))


pz._pick_asks = asks_twice
ms.MarketStructure._refresh_poi_inners_for_cycle = refresh
with contextlib.redirect_stdout(io.StringIO()):
    orch.run_pipeline(h1, lower_timeframes=d["lower"], floor_seeds=d["seeds"])
print(f"== {work.name}: {len(found)} ask(s) where the whole-frame selection picks another candle")
for f in found:
    print(f"\n{f['tf']} frame from {f['first']}, structure {f['sid']} cycle {f['cycle']}, fib {f['bos']}..{f['cts']}; "
          f"asked as of candle {f['t']} ({f['t_time']})")
    print(f"  candles up to the ask: pick {f['cut']}   checks {f['cut_checks']}")
    print(f"  whole frame:           pick {f['whole']}   checks {f['whole_checks']}")
    print(f"  imbalances the whole frame has and the cut frame has not (c1, c3, formed at, direction): {f['later']}")
    for c in f["candles"]:
        print(f"    {c[0]:>5} {c[1]}  o {c[2]:.5f} h {c[3]:.5f} l {c[4]:.5f} c {c[5]:.5f}")
    mine = sorted({r for r in reads if r[0] == f["tf"] and r[1] == f["first"] and r[3] == f["sid"] and r[4] == f["cycle"]},
                  key=lambda r: (r[5], r[2]))
    print("  the market structure runs' own reads for this cycle (frame length, moment, fib, inner):")
    for r in mine:
        print(f"    frame {r[2]:>5} candles  moment {r[5]:>5}  fib {r[6]}  inner {r[7]}")
