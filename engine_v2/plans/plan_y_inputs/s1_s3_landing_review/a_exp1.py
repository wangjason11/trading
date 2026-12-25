"""Review A, experiment 1 (read-only): on a cached window, inside every derivation that builds a pick history:
  R1  each ask's IC reference read on the WHOLE frame (what `_pick_asks` hands `ic_reference`) vs on the frame cut at t
  R2  the IC reference between two ask moments / after the last ask: does it change on a candle that is no ask moment
      (same fib record)?  if so, does the selection on the cut frame at that candle pick another candle?
  R3  cycles whose history is skipped (several gated final records) and whether their asks changed pick
  R4  asks with >= 2 gated records of one cycle at once
  R5  every current pick: picked_idx <= its cycle's CTS_CONFIRMED moment; earlier picks ending after it
usage: python exp1.py WORK...
"""
import contextlib
import io
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path

import engine_v2.multitf.data_bridge as db
import engine_v2.pipeline.orchestrator as orch
import engine_v2.zones.poi_zones as pz
from engine_v2.structure import event_fields as ef
from engine_v2.zones.fib_tracker import FibTracker

sys.stdout.reconfigure(encoding="utf-8")
OUT = []


def say(s):
    OUT.append(s)


def run(work: Path):
    d = pickle.load(open(work / "data.pkl", "rb"))
    h1, m15 = d["h1"], d["m15"]
    h1.attrs["pair"] = d["pair"]

    def cached(pair, tf, s, e, chunk_days=14):
        out = m15.copy()
        out.attrs["pair"] = pair
        return out

    db.fetch_lower_tf_data = cached
    c = defaultdict(int)
    real_asks = pz._pick_asks
    real_ref = FibTracker.ic_reference
    real_sel_records = pz.select_ic_records
    state = {"in_asks": False, "bare": None, "stamps": None, "n": 0}

    def cut_frame(df, t):
        if state["bare"] is None or state["bare"][0] is not df:
            bare = df.copy(deep=False)
            bare.attrs = {}
            stamps = {k: v for k, v in df.attrs.items() if isinstance(v, (str, int, float, bool))}
            state["bare"] = (df, bare, stamps)
        _df, bare, stamps = state["bare"]
        fr = bare.iloc[: t + 1]
        fr.attrs = {**stamps, "imbalances": [i for i in df.attrs.get("imbalances", []) if i.formed_at <= t]}
        return fr

    def ref_both(self, fs, df, *, evaluated_at):
        ref = real_ref(self, fs, df, evaluated_at=evaluated_at)
        if state["in_asks"] and evaluated_at is not None:
            c["R1 asks' references"] += 1
            c[f"R1 source {ref.source}"] += 1
            if evaluated_at < len(df) - 1:
                ref2 = real_ref(self, fs, cut_frame(df, int(evaluated_at)), evaluated_at=evaluated_at)
                if ref2 != ref:
                    c["R1 whole-frame reference != cut-frame reference"] += 1
                    say(f"   R1 DIFF sid={fs.structure_id} cycle={fs.cycle_id} t={evaluated_at}: whole {ref} | cut {ref2}")
        return ref

    def asks_wrapped(df, tracker, config, est, life):
        state["in_asks"] = True
        FibTracker.ic_reference = ref_both
        try:
            out = real_asks(df, tracker, config, est, life)
        finally:
            FibTracker.ic_reference = real_ref
            state["in_asks"] = False
        last_idx = int(df.index.max())
        # the changes per cycle, as `_pick_asks` builds them
        changes, prev = defaultdict(list), {}
        for moment, records in tracker.record_history():
            by = defaultdict(list)
            for fs in records.values():
                by[(int(fs.structure_id), int(fs.cycle_id))].append(fs)
            for key, lst in by.items():
                now, was = tuple(lst), prev.get(key)
                if was is None or len(was) != len(now) or any(a is not b for a, b in zip(was, now)):
                    changes[key].append((int(moment), now))
                    prev[key] = now
        for key, asks in out.items():
            end = life[key][1] if key in life else None
            horizon = (int(end) - 1) if end is not None else last_idx
            horizon = min(horizon, last_idx)
            lst = changes[key]
            ask_ts = [a[0] for a in asks]
            # R4
            for t in ask_ts:
                recs = [r for (m, r) in lst if m <= t][-1] if any(m <= t for m, _ in lst) else ()
                gated = [fs for fs in recs if pz._poi_record_gate(fs)]
                if len(gated) >= 2:
                    c["R4 asks with >= 2 gated records of the cycle"] += 1
            # R2: the stretch after each ask up to the candle before the next ask (or the horizon)
            for n, (t, ic, fs_pick, sel) in enumerate(asks):
                nxt = ask_ts[n + 1] if n + 1 < len(asks) else horizon + 1
                last_before = min(nxt - 1, horizon)
                if last_before <= t:
                    continue
                recs = [r for (m, r) in lst if m <= t]
                if not recs:
                    continue
                recs = recs[-1]
                # the record must be the same up to last_before (no change in between by construction of the asks,
                # except a change skipped because t >= end)
                for fs in recs:
                    if not pz._poi_record_gate(fs):
                        continue
                    c["R2 stretches checked"] += 1
                    r0 = real_ref(tracker, fs, df, evaluated_at=t)
                    r1 = real_ref(tracker, fs, df, evaluated_at=last_before)
                    if r0 == r1:
                        continue
                    k = t + 1
                    while real_ref(tracker, fs, df, evaluated_at=k) == r0:
                        k += 1
                    c["R2 reference changes on a candle that is no ask moment"] += 1
                    sel_k = pz.select_ic(cut_frame(df, k), fs, config,
                                         ic_reference=real_ref(tracker, fs, df, evaluated_at=k))
                    pick_k = None if sel_k.pick is None else int(sel_k.pick.ic_idx)
                    sel_t = pz.select_ic(cut_frame(df, t), fs, config, ic_reference=r0)
                    pick_t = None if sel_t.pick is None else int(sel_t.pick.ic_idx)
                    tail = "after the cycle's LAST ask" if n + 1 == len(asks) else f"next ask {nxt}"
                    say(f"   R2 sid={fs.structure_id} cycle={fs.cycle_id} fib {fs.bos_idx}..{fs.cts_idx} locked={fs.locked}: "
                        f"ask t={t} ref {r0.source}@{r0.price} brk=({r0.break_pattern_anchor_idx},{r0.break_confirmed_idx})"
                        f" -> at {k} ref {real_ref(tracker, fs, df, evaluated_at=k)} ({tail}, horizon {horizon}); "
                        f"pick at ask {pick_t}, pick at {k}: {pick_k}")
                    if pick_k != pick_t:
                        c["R2 ... and the pick differs there"] += 1
        return out

    def sel_records_wrapped(df, structure_events, fib_tracker, config, **kw):
        captured = {}

        def cap_asks(df_, tracker, config_, est, life):
            o = asks_wrapped(df_, tracker, config_, est, life)
            captured["asks"] = o
            return o
        pz._pick_asks = cap_asks
        try:
            recs = real_sel_records(df, structure_events, fib_tracker, config, **kw)
        finally:
            pz._pick_asks = asks_wrapped
        if not kw.get("pick_history", True):
            c["derivations without the history (views)"] += 1
            return recs
        c["derivations with the history"] += 1
        conf = {}
        for ev in structure_events:
            if ev.type == "CTS_CONFIRMED":
                conf[(int(ev.meta["structure_id"]), int(ev.meta["cycle_id"]))] = int(ef.event_moment(ev))
        per = defaultdict(list)
        for r in recs:
            if not r.earlier:
                per[(int(r.fib_state.structure_id), int(r.fib_state.cycle_id))].append(r)
        for key, lst in per.items():
            if len(lst) > 1:
                c["R3 cycles with several gated final records (history skipped)"] += 1
                seq = []
                for a in captured.get("asks", {}).get(key, []):
                    if not seq or seq[-1] != a[1]:
                        seq.append(a[1])
                if len(seq) > 1:
                    c["R3 ... whose asks change pick"] += 1
                    say(f"   R3 {key}: {len(lst)} final records, the asks' picks {seq}")
        for r in recs:
            key = (int(r.fib_state.structure_id), int(r.fib_state.cycle_id))
            m = conf.get(key)
            if r.earlier:
                c["earlier records"] += 1
                if m is not None and (r.replaced_idx is None and not (r.not_picked and r.not_picked[-1][1] is None)):
                    c["R5 earlier record with no end and no open gap (reads as current)"] += 1
                    say(f"   R5 {key} earlier IC {r.selection.pick.ic_idx} picked {r.picked_idx}: no end, no open gap")
                if m is not None and r.replaced_idx is not None and r.replaced_idx > m:
                    c["R5 earlier pick replaced AFTER its cycle's CTS confirmation"] += 1
                    say(f"   R5 {key} earlier IC {r.selection.pick.ic_idx} replaced {r.replaced_idx} > confirmed {m}")
            elif r.selection.pick is not None:
                c["current picks"] += 1
                if r.picked_idx is None:
                    c["current picks without picked_idx"] += 1
                elif m is not None and r.picked_idx > m:
                    c["R5 current pick's picked_idx AFTER its cycle's CTS confirmation (clamped to the floor or real)"] += 1
                if m is not None:
                    raw = captured.get("asks", {}).get(key, [])
                    before = [a[1] for a in raw if a[0] <= m]
                    after = [(a[0], a[1]) for a in raw if a[0] > m]
                    base = before[-1] if before else "no ask"
                    if any(ic != base for _t, ic in after):
                        c["R5 the asks change pick AFTER the cycle's CTS confirmation"] += 1
                        say(f"   R5 {key} confirmed {m}: pick as of it {base}, asks after it {after}")
                if m is not None and any(g[0] > m or g[1] is None or g[1] > m for g in r.not_picked):
                    c["R5 current pick without a pick on a candle after its CTS confirmation"] += 1
        return recs

    pz._pick_asks = asks_wrapped
    pz.select_ic_records = sel_records_wrapped
    orch.select_ic_records = sel_records_wrapped
    buf = io.StringIO()
    t0 = time.time()
    try:
        with contextlib.redirect_stdout(buf):
            orch.run_pipeline(h1, lower_timeframes=d["lower"], floor_seeds=d["seeds"])
    finally:
        pz._pick_asks = real_asks
        pz.select_ic_records = real_sel_records
        orch.select_ic_records = real_sel_records
    lines = buf.getvalue().splitlines()
    print(f"== {work.name}: {time.time() - t0:.1f} s; [poi_picks] WARNING lines "
          f"{sum('poi_picks' in x and 'WARNING' in x for x in lines)}")
    for k in sorted(c):
        print(f"   {k}: {c[k]}")
    for s in OUT:
        print(s[:700])
    OUT.clear()


if __name__ == "__main__":
    for w in sys.argv[1:]:
        run(Path(w))
