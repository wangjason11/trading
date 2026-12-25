"""PLAN_Y stage 2, S3 - the landing review's fix measured on cached windows (no fetch).

The fix (2026-12-25): the POI selection is ALSO asked on the candles a record's IC reference changes on
(`FibTracker.ic_reference_changes`), and a final selection whose pick is not the last ask's closes the history with a
WARNING. Per window, on every frame the pick history runs on:

  1. the reference-change asks: how many, where (after the cycle's last record change? how far before its end),
     and whether the pick as of that candle differs from the ask before it;
  2. the records `select_ic_records` returns WITH the reference-change asks vs WITHOUT them (the code as landed in
     S3): any record that differs;
  3. each gated final record's reference as of the run's cap vs as of its cycle's last candle (the final selection
     reads the cap's: a difference = a final pick read with something after the cycle's end);
  4. the `[poi_picks] WARNING` lines and the "several gated records" lines of the run.

    PYTHONIOENCODING=utf-8 PYTHONPATH=. python -W ignore engine_v2/plans/plan_y_inputs/s3_review_fix_check.py WORK...
"""
import contextlib
import io
import pickle
import sys
from collections import Counter
from pathlib import Path

import engine_v2.multitf.data_bridge as db
import engine_v2.pipeline.orchestrator as orch
import engine_v2.replay_viewer.check_tape as ct
import engine_v2.zones.poi_zones as pz
from engine_v2.zones.fib_tracker import FibTracker
from engine_v2.zones.structure_lifecycle import compute_cycle_lifecycle, compute_reversal_idx_by_sid

sys.stdout.reconfigure(encoding="utf-8")
TOTAL = Counter()


def _row(r):
    return (int(r.fib_state.structure_id), int(r.fib_state.cycle_id),
            None if r.selection.pick is None else int(r.selection.pick.ic_idx), r.picked_idx, r.earlier,
            r.replaced_idx, r.not_picked)


def run(work: Path):
    d = pickle.load(open(work / "data.pkl", "rb"))
    h1, m15 = d["h1"], d["m15"]
    h1.attrs["pair"] = d["pair"]

    def cached(pair, tf, s, e, chunk_days=14):
        out = m15.copy()
        out.attrs["pair"] = pair
        return out

    db.fetch_lower_tf_data = cached
    assert ct.hand_over_pick(work, "base", h1)
    real_select, real_changes = pz.select_ic_records, FibTracker.ic_reference_changes
    seen, lines = set(), []

    def spy(df, events, tracker, config, *, lifecycle_floor=None, lifecycle_cap=None, cap_reason="lifecycle_end",
            pick_history=True):
        kw = dict(lifecycle_floor=lifecycle_floor, lifecycle_cap=lifecycle_cap, cap_reason=cap_reason,
                  pick_history=pick_history)
        out = real_select(df, events, tracker, config, **kw)
        tf = df.attrs.get("timeframe", "?")
        ident = (tf, str(df["time"].iloc[0]), len(df), lifecycle_floor, lifecycle_cap)
        if tracker is None or not pick_history or ident in seen:
            return out
        seen.add(ident)
        name = f"{tf} frame from {str(df['time'].iloc[0])[:16]}"
        TOTAL["frames"] += 1
        life = compute_cycle_lifecycle(events, compute_reversal_idx_by_sid(events), lifecycle_floor, lifecycle_cap, cap_reason)
        est = {(int(e.meta["structure_id"]), int(e.meta["cycle_id"])): int(e.meta["confirmed_at"])
               for e in events if e.type == "CTS_ESTABLISHED"}
        with contextlib.redirect_stdout(io.StringIO()):
            asks = pz._pick_asks(df, tracker, config, est, life)
            FibTracker.ic_reference_changes = lambda self, fs, frame, *, after, until: []
            try:
                before_asks = pz._pick_asks(df, tracker, config, est, life)
                before = real_select(df, events, tracker, config, **kw)
            finally:
                FibTracker.ic_reference_changes = real_changes
        # 1. the reference-change asks
        last_change = {}
        for moment, records in tracker.record_history():
            for fs in records.values():
                last_change[(int(fs.structure_id), int(fs.cycle_id))] = int(moment)      # an upper bound: any entry
        for key in sorted(asks):
            TOTAL["cycles"] += 1
            TOTAL["asks"] += len(asks[key])
            old = {t for t, *_ in before_asks.get(key, [])}
            for n, (t, ic, _fs, _sel) in enumerate(asks[key]):
                if t in old:
                    continue
                TOTAL["reference asks"] += 1
                prev = asks[key][n - 1][1] if n else None
                TOTAL["reference asks that move the pick"] += prev != ic
                end = life[key][1] if key in life else None
                after_last = all(x <= t for x in old)
                TOTAL["reference asks after the cycle's last record-change ask"] += after_last
                lines.append(f"   REF ASK   {name} cycle {key[1]}: candle {t} ({str(df['time'].iloc[t])[:16]}); the "
                             f"pick {ic} (the ask before: {prev}); the cycle's last record-change ask "
                             f"{max(old) if old else None}, its end {end}")
        # 2. the records with vs without
        a, b = [_row(r) for r in out], [_row(r) for r in before]
        TOTAL["records"] += len(a)
        if a != b:
            TOTAL["frames whose records differ"] += 1
            lines.append(f"   RECORDS DIFFER {name}: with {[r for r in a if r not in b]} / without {[r for r in b if r not in a]}")
        # 3. the final reference: the cap's vs the cycle's last candle's
        for fs in tracker.get_fibs_for_charting():
            key = (int(fs.structure_id), int(fs.cycle_id))
            if not pz._poi_record_gate(fs) or key not in est or key not in life or life[key][1] is None:
                continue
            TOTAL["ended cycles' final records"] += 1
            last = int(life[key][1]) - 1
            at_cap = tracker.ic_reference(fs, df, evaluated_at=lifecycle_cap)
            at_end = tracker.ic_reference(fs, df, evaluated_at=last)
            if at_cap != at_end:
                TOTAL["final reference differs from the cycle's last candle's"] += 1
                lines.append(f"   FINAL REF {name} cycle {key[1]}: as of the cap ({lifecycle_cap}) {at_cap}; as of the "
                             f"cycle's last candle {last}: {at_end}")
        return out

    pz.select_ic_records = orch.select_ic_records = spy      # the orchestrator imports the name
    buf = io.StringIO()
    out_stream = sys.stdout
    try:
        with contextlib.redirect_stdout(buf):
            sys.stdout = buf
            orch.run_pipeline(h1, lower_timeframes=d["lower"], floor_seeds=d["seeds"])
    finally:
        sys.stdout = out_stream
        pz.select_ic_records = orch.select_ic_records = real_select
    log = [l for l in buf.getvalue().splitlines() if "[poi_picks]" in l and ("WARNING" in l or "gated fib records" in l)]
    TOTAL["[poi_picks] WARNING / several-records lines in the run's log"] += len(log)
    print(f"== {work.name}")
    for line in lines + ["   LOG       " + l for l in log]:
        print(line)


if __name__ == "__main__":
    for w in sys.argv[1:]:
        run(Path(w))
    print("\n=== TOTAL")
    for k in ("frames", "cycles", "asks", "reference asks", "reference asks after the cycle's last record-change ask",
              "reference asks that move the pick", "records", "frames whose records differ",
              "ended cycles' final records", "final reference differs from the cycle's last candle's",
              "[poi_picks] WARNING / several-records lines in the run's log"):
        print(f"   {k}: {TOTAL[k]}")
