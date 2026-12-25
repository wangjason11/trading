"""PLAN_Y stage 2, S1 step 0 (sec. 10.8.3): how often is a trigger processed BEFORE its parent cycle's floor?

The sweep queues a trigger's FIRE at its `trigger_idx`. A record's real-time creation is `created_idx` =
max(trigger_idx, parent_floor_idx) (the user, sec. 10.4). This runs the pipeline on each window (the check tool's cached
data) with a spy on the sweep and lists every trigger handed to `_resolve_and_record` with its floor: how many have
floor > trigger, and what became of each (a record, absorbed into a record, unresolved and why).

Run (repo root):  PYTHONPATH=. python engine_v2/plans/plan_y_inputs/s1_floor_vs_trigger.py WORK [WORK ...]
                  (WORK = a check_tape work folder holding data.pkl)
"""
import contextlib
import io
import pickle
import sys
from collections import Counter
from pathlib import Path


def run(work: Path) -> list:
    import engine_v2.multitf.data_bridge as db
    import engine_v2.multitf.lifecycle_sweep as ls
    import engine_v2.pipeline.orchestrator as orch
    d = pickle.load(open(work / "data.pkl", "rb"))
    h1, m15 = d["h1"], d["m15"]
    h1.attrs["pair"] = d["pair"]

    def cached_m15(pair, lower_tf, start, end, chunk_days=14):
        out = m15.copy()
        out.attrs["pair"] = pair
        return out
    db.fetch_lower_tf_data = cached_m15
    rows, orig, orig_un = [], ls._Sweep._resolve_and_record, ls._Sweep._unresolved
    last = {}

    def unresolved(self, t, reason, detail, probe_input_idx=None):
        last["why"] = reason
        return orig_un(self, t, reason, detail, probe_input_idx)

    def spy(self, t, idx, reversing_sub=None):
        S, C = t.cycle
        floor = int(self.tables.floor(S, C)) if self.tables.has_cycle(S, C) else None
        n, last["why"] = len(self._by_seq), None
        absorbed = sum(len(r.extra_trigger_idxs) for r in self._by_seq.values())
        out = orig(self, t, idx, reversing_sub)
        if len(self._by_seq) > n:
            rec = self._by_seq[max(self._by_seq)]
            what = f"record (start {rec.start_idx}, finalize {rec.probe_finalize_idx})"
        elif sum(len(r.extra_trigger_idxs) for r in self._by_seq.values()) > absorbed:
            what = "absorbed into its record"
        else:
            what = f"unresolved: {last['why']}"
        rows.append(dict(lens=t.lens, parent=(S, C), type=t.trigger_type, trigger=int(t.trigger_idx), fired_at=int(idx),
                         floor=floor, collapsed=bool(self.tables.is_collapsed(S, C)), what=what))
        return out
    ls._Sweep._resolve_and_record, ls._Sweep._unresolved = spy, unresolved
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            orch.run_pipeline(h1, lower_timeframes=d["lower"], floor_seeds=d["seeds"])
    finally:
        ls._Sweep._resolve_and_record, ls._Sweep._unresolved = orig, orig_un
    return rows


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    total = Counter()
    for work in map(Path, sys.argv[1:]):
        rows = run(work)
        early = [r for r in rows if r["floor"] is not None and r["floor"] > r["trigger"]]
        kinds = Counter((r["collapsed"], r["what"].split(" (")[0].split(":")[0]) for r in early)
        print(f"window {work.name}: {len(rows)} triggers resolved by the sweep (pending first_confluence fires are not counted), "
              f"{len(early)} with the parent floor after the trigger")
        for (collapsed, what), n in sorted(kinds.items()):
            print(f"    {'collapsed parent cycle' if collapsed else 'LIVE parent cycle':<22} -> {what}: {n}")
        for r in early:
            if not r["collapsed"]:
                print(f"      {r['lens']} parent {r['parent']} {r['type']} trigger M15 {r['trigger']}, floor {r['floor']}, fired at {r['fired_at']} -> {r['what']}")
        total.update({"triggers": len(rows), "floor after trigger": len(early),
                      "of them in a live parent cycle": sum(1 for r in early if not r["collapsed"]),
                      "of them a record": sum(1 for r in early if r["what"].startswith("record"))})
    print("\nfive windows:", dict(total))


if __name__ == "__main__":
    main()
