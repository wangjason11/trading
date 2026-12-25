"""Review A, experiment 2 (read-only).
(a) `_cycle_pick_records` on three ask lists where the FINAL selection is not the last ask's answer.
(b) the same on a real run: the reference window's H1 main, one cycle with a pick and a CTS confirmation; the IC
    reference of that cycle is INJECTED to reject every candidate only when read at the final moment (evaluated_at
    None = the main's cap) - i.e. a reference that changed after the cycle's last ask. What the run records, whether
    anything is printed, and what the proximity ladder takes as that cycle's POI rung.
usage: python exp2.py WORK [H1_CYCLE]
"""
import contextlib
import io
import pickle
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as NS

import engine_v2.multitf.data_bridge as db
import engine_v2.pipeline.orchestrator as orch
import engine_v2.zones.poi_zones as pz
import engine_v2.zones.zone_proximity as zp
from engine_v2.zones.fib_tracker import FibTracker

sys.stdout.reconfigure(encoding="utf-8")


def rec(ic):
    return pz.ICRecordSelection(fib_state=NS(structure_id=0, cycle_id=0), cts_established_idx=100,
                                selection=NS(pick=None if ic is None else NS(ic_idx=ic)))


def part_a():
    fs, sel5 = NS(structure_id=0, cycle_id=0), NS(pick=NS(ic_idx=5))
    cases = {
        "1 last ask picks IC 5, the final selection picks IC 7": ([(100, 5, fs, sel5), (110, 5, fs, sel5)], rec(7)),
        "2 last ask picks IC 5, the final selection has NO pick": ([(100, 5, fs, sel5), (110, 5, fs, sel5)], rec(None)),
        "3 last ask has NO pick (IC 5 before it), the final selection picks IC 5":
            ([(100, 5, fs, sel5), (110, None, None, None)], rec(5)),
    }
    for name, (asks, current) in cases.items():
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            earlier, cur = pz._cycle_pick_records(asks, current, 100, 100, 200, "sid=0 cycle=0")
        print(f"(a) case {name}")
        print(f"     printed: {buf.getvalue().strip()[:160] or '(nothing)'}")
        for r in earlier:
            open_gap = bool(r.not_picked and r.not_picked[-1][1] is None)
            reads_current = r.replaced_idx is None and not open_gap
            print(f"     earlier record: IC {r.selection.pick.ic_idx} picked {r.picked_idx} replaced {r.replaced_idx} "
                  f"not_picked {r.not_picked} -> derive_poi_zones gives end_reason != 'repicked', not_picked_idx "
                  f"{'None' if not open_gap else r.not_picked[-1][0]} -> is_current_pick = {reads_current}")
        if cur is not None:
            p = cur.selection.pick
            open_gap = bool(cur.not_picked and cur.not_picked[-1][1] is None)
            print(f"     current record: IC {None if p is None else p.ic_idx} picked {cur.picked_idx} not_picked "
                  f"{cur.not_picked} -> is_current_pick = {p is not None and not open_gap}")


def part_b(work: Path, cycle: int):
    d = pickle.load(open(work / "data.pkl", "rb"))
    h1, m15 = d["h1"], d["m15"]
    h1.attrs["pair"] = d["pair"]

    def cached(pair, tf, s, e, chunk_days=14):
        out = m15.copy()
        out.attrs["pair"] = pair
        return out

    db.fetch_lower_tf_data = cached
    real_ref = FibTracker.ic_reference
    real_rungs = zp._parent_rungs
    n_h1 = len(h1)
    seen = []

    def ref(self, fs, df, *, evaluated_at):
        r = real_ref(self, fs, df, evaluated_at=evaluated_at)
        if (INJECT[0] and evaluated_at is None and len(df) == n_h1 and df.attrs.get("timeframe") == "H1"
                and int(fs.structure_id) == SID and int(fs.cycle_id) == cycle):
            price = 0.0 if int(fs.struct_direction) == 1 else 999.0      # every candidate is past it
            return replace(r, price=price, source=r.source or "prev_cycle_cts") if r.price is not None else \
                type(r)(price, "prev_cycle_cts")
        return r

    def rungs(sd, bos_zone, cts_zone, cycle_poi_zones):
        if int(bos_zone.meta["structure_id"]) == SID and int(bos_zone.meta["cycle_id"]) == cycle \
                and bos_zone.meta.get("sub_id") is None:
            seen.append([(int(p.ic_idx), p.meta.get("picked_idx"), p.meta.get("end_idx"), p.meta.get("end_reason"),
                          p.meta.get("not_picked_idx")) for p in cycle_poi_zones])
        return real_rungs(sd, bos_zone, cts_zone, cycle_poi_zones)

    for inject in (False, True):
        INJECT[0] = inject
        seen.clear()
        FibTracker.ic_reference = ref
        zp._parent_rungs = rungs
        buf = io.StringIO()
        err = None
        res = None
        try:
            with contextlib.redirect_stdout(buf):
                res = orch.run_pipeline(h1, lower_timeframes=d["lower"], floor_seeds=d["seeds"])
        except BaseException as e:                                  # an assertion is a finding too
            err = e
        finally:
            FibTracker.ic_reference = real_ref
            zp._parent_rungs = real_rungs
        lines = buf.getvalue().splitlines()
        print(f"(b) H1 sid {SID} cycle {cycle}, final reference injected = {inject}")
        if err is not None:
            print(f"     the run raised: {type(err).__name__}: {str(err)[:300]}")
        print(f"     [poi_picks] lines of the main run: "
              f"{[x[:260] for x in lines if 'poi_picks' in x and 'PROX' not in x and 'SUB' not in x.upper()][:4]}")
        print(f"     [poi_picks] WARNING lines (all derivations): {sum('poi_picks' in x and 'WARNING' in x for x in lines)}")
        if res is not None:
            for z in res.meta.get("poi_zones") or []:
                m = z.meta
                if int(m["structure_id"]) == SID and int(m["cycle_id"]) == cycle:
                    print(f"     POI row: IC {int(z.ic_idx)} picked {m['picked_idx']} not_picked_idx {m['not_picked_idx']} "
                          f"end {m['end_idx']} ({m['end_reason']}) status {m.get('status')} history "
                          f"{[(a['idx'], 'on' if a['active'] else 'off') for a in m['activation_history']]} "
                          f"is_current_pick {pz.is_current_pick(z)}")
        print(f"     the cycle's POIs handed to the proximity ladder (IC, picked, end, end_reason, not_picked_idx): {seen}")


INJECT = [False]
SID = 0
if __name__ == "__main__":
    part_a()
    if len(sys.argv) > 1:
        if len(sys.argv) > 3:
            SID = int(sys.argv[3])
        part_b(Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 1)
