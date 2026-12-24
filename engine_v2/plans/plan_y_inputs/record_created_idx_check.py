"""PLAN_Y stage 2 (sec. 10.4): the user's proposed field `created_idx = max(trigger_idx, parent_floor_idx)` on every
TriggerRecord - measured on a window (fetched like run_replay; nothing written to artifacts/).

    PYTHONIOENCODING=utf-8 PYTHONPATH=. python engine_v2/plans/plan_y_inputs/record_created_idx_check.py START END

Checks: (1) start_idx == max(created_idx, probe_finalize_idx); (2) sorted by `seq` (the logged creation order), is
created_idx non-decreasing; (3) ties - records sharing one created_idx (where only `seq` orders them); (4) how many
records have the floor above the trigger (a historical trigger), a probe final before / at / after creation.
"""
import dataclasses
import io
import sys
from collections import Counter, defaultdict
from contextlib import redirect_stdout
from datetime import datetime, timezone

import engine_v2.run_replay as rr

start, end = sys.argv[1], sys.argv[2]
rr.CONFIG = dataclasses.replace(rr.CONFIG, start=datetime.strptime(start, "%Y-%m-%d").replace(tzinfo=timezone.utc),
                                end=datetime.strptime(end, "%Y-%m-%d").replace(tzinfo=timezone.utc))
with redirect_stdout(io.StringIO()):
    df, eff, _ = rr.fetch_history_with_auto_extend(
        pair=rr.CONFIG.pair, timeframe=rr.CONFIG.timeframe, start=rr._floor_to_day_start(rr.CONFIG.start),
        end=rr.CONFIG.end, lookback_days=183, min_history=50, extend_days=4, max_extend_iters=8)
    df.attrs["pair"] = rr.CONFIG.pair
    seeds = rr.fetch_floor_seeds(rr.CONFIG.pair, rr.CONFIG.timeframe, df["time"].iloc[0], rr.CONFIG.lower_timeframes)
    res = rr.run_pipeline(df, lower_timeframes=rr.CONFIG.lower_timeframes, floor_seeds=seeds)
sys.stdout.reconfigure(encoding="utf-8")
recs = {}
for lens, ldf in (res.meta.get("sub_lens_dfs") or {}).items():
    for r in ldf.attrs.get("triggers", []) or []:
        recs[r.seq] = r
recs = [recs[s] for s in sorted(recs)]
cr = lambda r: max(int(r.trigger_idx), int(r.parent_floor_idx))
print(f"window {start} -> {end}: {len(df)} H1 candles, {len(recs)} trigger records")
bad = [r for r in recs if int(r.start_idx) != max(cr(r), int(r.probe_finalize_idx))]
print(f"  (1) start_idx == max(created_idx, probe_finalize_idx): {len(recs) - len(bad)} of {len(recs)}")
viol = [(a, b) for a, b in zip(recs, recs[1:]) if cr(b) < cr(a)]
print(f"  (2) created_idx non-decreasing in seq order: {len(viol)} step(s) go backwards")
for a, b in viol:
    for r in (a, b):
        print(f"        seq {r.seq} {r.lens} parent=({r.parent_sid},{r.parent_cycle_id}) {r.trigger_type} trigger={r.trigger_idx} floor={r.parent_floor_idx} "
              f"created={cr(r)} finalize={r.probe_finalize_idx} start={r.start_idx} zero_length={r.is_zero_length}")
groups = defaultdict(list)
for r in recs:
    groups[cr(r)].append(r)
ties = {k: v for k, v in groups.items() if len(v) > 1}
print(f"  (3) created_idx shared by 2+ records: {len(ties)} candle(s), {sum(len(v) for v in ties.values())} records")
for k, v in sorted(ties.items()):
    print(f"        created={k}: " + "; ".join(f"seq {r.seq} {r.lens} ({r.parent_sid},{r.parent_cycle_id}) {r.trigger_type} trig={r.trigger_idx} start={r.start_idx}" for r in v))
c = Counter()
for r in recs:
    c["floor above the trigger"] += int(r.parent_floor_idx) > int(r.trigger_idx)
    f = int(r.probe_finalize_idx)
    c["probe final BEFORE creation (a duplicate / cached probe)" if f < cr(r) else "probe final AT creation" if f == cr(r) else "probe final AFTER creation"] += 1
    if f > cr(r):
        c[f"  after: {r.trigger_type} ({r.probe_finalize_condition})"] += 1
print("  (4) " + "; ".join(f"{k}: {v}" for k, v in sorted(c.items())))
un = Counter((u.trigger_type, u.reason) for ldf in list((res.meta.get('sub_lens_dfs') or {}).values())[:1] for u in ldf.attrs.get("unresolved_triggers", []) or [])
print("  unresolved triggers (no record): " + ("; ".join(f"{t} {r}: {n}" for (t, r), n in sorted(un.items())) or "none"))
