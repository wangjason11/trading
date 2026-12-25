"""PLAN_Y stage 2 S3, deviation 1 (sec. 10.8.3): the current POI record keeps the FINAL selection's fields. How
often do a final pick's fields differ from the selection AS OF THE CANDLE IT BECAME THE PICK?

On cached windows (no fetch). For every cycle whose current record has a `picked_idx`: the first ask of the pick's
last unbroken run (the ask it became the pick on) against the record's final selection and fib state -
  selection   the pick's pattern result, the tiebreak, Step 2's outcome, the ranking, the band, Step 1B's outcome and
              outranked IC, the number of checks and of IC candidates
  fib         the record's BOS / CTS anchors and CTS price

    PYTHONIOENCODING=utf-8 PYTHONPATH=. python -W ignore engine_v2/plans/plan_y_inputs/s3_pick_fields.py WORK...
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

sys.stdout.reconfigure(encoding="utf-8")
TOTAL = Counter()
SEL = ("pick", "tiebreak", "ip_outcome", "ranking", "ic_zone_band", "prior_imbalance_outcome", "prior_imbalance_outranked")


def _sel_fields(sel):
    out = {name: repr(getattr(sel, name)) for name in SEL}
    out["checks"] = len(sel.checks)
    out["ic_candidates"] = sum(c.is_ic_candidate for c in sel.checks)
    return out


def _fib_fields(fs):
    return dict(bos_idx=int(fs.bos_idx), cts_idx=int(fs.cts_idx), cts_price=float(fs.cts_price))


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
    real = pz._cycle_pick_records
    rows, seen = [], set()

    def spy(asks, current, cts_established_idx, live_from, live_to, log_key):
        earlier, cur = real(asks, current, cts_established_idx, live_from, live_to, log_key)
        if cur is not None and cur.picked_idx is not None and cur.selection.pick is not None:
            ic = int(cur.selection.pick.ic_idx)
            run_start = None
            for n in range(len(asks) - 1, -1, -1):                  # the last unbroken run of asks with this IC
                if asks[n][1] == ic:
                    run_start = n
                elif asks[n][1] is not None:
                    break
            ident = (log_key, ic, int(cur.picked_idx), int(cur.fib_state.cts_idx))
            if run_start is not None and ident not in seen:
                seen.add(ident)
                _t, _ic, fs, sel = asks[run_start]
                a, b = _sel_fields(sel), _sel_fields(cur.selection)
                fa, fb = _fib_fields(fs), _fib_fields(cur.fib_state)
                rows.append((log_key, ic, int(cur.picked_idx), [k for k in a if a[k] != b[k]], [k for k in fa if fa[k] != fb[k]],
                             {k: (a[k], b[k]) for k in a if a[k] != b[k] and k != "pick"}))
        return earlier, cur

    pz._cycle_pick_records = spy
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            orch.run_pipeline(h1, lower_timeframes=d["lower"], floor_seeds=d["seeds"])
    finally:
        pz._cycle_pick_records = real
    print(f"== {work.name}: {len(rows)} current picks with a picked candle")
    for key, ic, picked, sel_diff, fib_diff, detail in rows:
        TOTAL["picks"] += 1
        TOTAL["selection differs"] += bool(sel_diff)
        TOTAL["fib anchors differ"] += bool(fib_diff)
        TOTAL["either differs"] += bool(sel_diff or fib_diff)
        for k in sel_diff + fib_diff:
            TOTAL[f"  field {k}"] += 1
        if sel_diff or fib_diff:
            print(f"   {key} IC {ic} picked {picked}: selection {sel_diff or '='}, fib {fib_diff or '='} {str(detail)[:260] if detail else ''}")


if __name__ == "__main__":
    for w in sys.argv[1:]:
        run(Path(w))
    print(f"\n== TOTAL, {len(sys.argv) - 1} windows")
    for k in ("picks", "either differs", "selection differs", "fib anchors differ"):
        print(f"   {TOTAL[k]:>4}  {k}")
    for k, n in sorted(TOTAL.items()):
        if k.startswith("  field"):
            print(f"   {n:>4}  {k}")
