"""PLAN_Y stage 2, S3 step 0 (sec. 10.8.3): the POI pick AS OF EVERY CANDLE, against today's one pick per cycle.

Today a cycle's POI is selected once, on the cycle's final fib; the user's rule (sec. 10.5): the CURRENT pick is the
POI, live from the candle it is picked, and a replaced pick ends there ("re-picked"). This measures, on a finished run
and without changing the engine, what the pick was at every candle:

  for every structure the run derives zones for (the H1 main; every pooled M15 sub), at every candle k of its life
  (from its lifecycle start, or its first CTS if later, to its end or the data edge),
  the run's OWN downstream derivation (`orchestrator._run_downstream_pipeline`) is called again on what a run that
  stopped at k would hand it: the candles 0..k (the imbalances formed by k) and the events known by k
  (`pooled_structure_build.clip_events_to_window`, the engine's own as-of clip).

    capture  PYTHONPATH=. python engine_v2/plans/plan_y_inputs/s3_poi_picks.py capture WORK
             WORK = a folder holding `data.pkl` (written by `replay_viewer.check_tape`); writes WORK/s3_picks.pkl
    report   PYTHONIOENCODING=utf-8 PYTHONPATH=. python engine_v2/plans/plan_y_inputs/s3_poi_picks.py report WORK [WORK ...]

Limit: the events are the FINISHED run's, clipped at k. A run that really stops at k can hold other events near k (a
pattern still forming, a probe still running: the other landings of the plan); the hourly check on cut data
(`replay_viewer.check_tape`) stays the judge after the build.
"""
import contextlib
import copy
import io
import pickle
import sys
import time
import traceback
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd


def _zone_row(z):
    ah = z.meta.get("activation_history") or []
    return dict(
        sid=int(z.meta["structure_id"]), cyc=int(z.meta["cycle_id"]), ic=int(z.ic_idx), top=float(z.top), bottom=float(z.bottom),
        side=z.side, bos_anchor=int(z.meta["bos_anchor_idx"]), cts_anchor=int(z.meta["cts_anchor_idx"]),
        status=z.meta["status"], first_act=(int(ah[0]["idx"]) if ah else None),
        confirmed=z.meta["confirmed_idx"], end=z.meta["end_idx"], end_reason=z.meta["end_reason"],
        ip_outcome=z.meta["ip_outcome"], band=z.meta["ic_zone_band"], prior=z.meta["prior_imbalance_outcome"],
        history=[(int(e["idx"]), bool(e["active"])) for e in ah],
    )


def capture(work: Path) -> None:
    import engine_v2.multitf.data_bridge as db
    import engine_v2.pipeline.orchestrator as orch
    import engine_v2.replay_viewer.check_tape as ct
    from engine_v2.multitf.pooled_structure_build import clip_events_to_window
    from engine_v2.multitf.sub_structure_pool import knowable_at_idx

    d = pickle.load(open(work / "data.pkl", "rb"))
    h1, m15 = d["h1"], d["m15"]
    h1.attrs["pair"] = d["pair"]

    def cached_m15(pair, lower_tf, start, end, chunk_days=14):
        out = m15.copy()
        out.attrs["pair"] = pair
        return out
    db.fetch_lower_tf_data = cached_m15

    real = orch._run_downstream_pipeline
    entities = []
    busy = [False]

    def spy(df, events, struct_direction, **kw):
        out = real(df, events, struct_direction, **kw)
        label = kw.get("log_prefix") or "H1 main"
        if busy[0] or label.startswith("PROX_VIEW"):
            return out
        busy[0] = True
        try:
            t0 = time.time()
            n = len(df)
            attrs = dict(df.attrs)
            imbalances = list(attrs.get("imbalances", []))
            floor, cap = kw.get("lifecycle_floor"), kw.get("lifecycle_cap")
            moments = [int(knowable_at_idx(e)) for e in events]
            est = [int(knowable_at_idx(e)) for e in events if e.type == "CTS_ESTABLISHED"]
            ent = dict(label=label, path=kw.get("structure_path_id", "H1.main"), tf=kw.get("timeframe", "H1"), n=n,
                       floor=floor, cap=cap, cap_reason=kw.get("cap_reason"), sd=int(struct_direction),
                       times=[str(t) for t in df["time"]],
                       base=[_zone_row(z) for z in out["poi_zones"]],
                       events=[(int(knowable_at_idx(e)), e.type, int(e.meta.get("structure_id", 0)), int(e.meta.get("cycle_id", 0)))
                               for e in events],
                       per_k={}, errors={})
            if est:
                # from the structure's lifecycle start: before it no POI can be live (and a frame cut before the
                # start candle does not hold it)
                k0 = max(min(est), int(floor) if floor is not None else 0)
                k1 = (int(cap) - 1) if cap is not None else n - 1
                bare = df.copy(deep=False)
                bare.attrs = {}
                kw_k = {**kw, "lifecycle_cap": None, "cap_reason": "lifecycle_end", "wvmi": "off", "log_prefix": "ASOF"}
                for k in range(k0, k1 + 1):
                    frame = bare.iloc[:k + 1]
                    frame.attrs = {**attrs, "imbalances": copy.deepcopy([i for i in imbalances if int(i.formed_at) <= k])}
                    try:
                        with contextlib.redirect_stdout(io.StringIO()):
                            o = real(frame, clip_events_to_window(events, k), struct_direction, **kw_k)
                        ent["per_k"][k] = [{kk: v for kk, v in _zone_row(z).items() if kk != "history"} for z in o["poi_zones"]]
                    except Exception:
                        ent["errors"][k] = traceback.format_exc().strip().splitlines()[-1]
                ent["k0"], ent["k1"] = k0, k1
            ent["seconds"] = round(time.time() - t0, 1)
            entities.append(ent)
            print(f"[s3] {label}: candles {ent.get('k0')}..{ent.get('k1')}, {len(ent['errors'])} errors, {ent['seconds']} s",
                  file=sys.stderr, flush=True)
        finally:
            busy[0] = False
        return out

    orch._run_downstream_pipeline = spy
    assert ct.hand_over_pick(work, "base", h1)
    with contextlib.redirect_stdout(io.StringIO()):
        orch.run_pipeline(h1, lower_timeframes=d["lower"], floor_seeds=d["seeds"])
    m15_idx = {str(t): i for i, t in enumerate(pd.to_datetime(m15["time"], utc=True))}
    h1_idx = {str(t): i for i, t in enumerate(pd.to_datetime(h1["time"], utc=True))}
    for ent in entities:
        table = h1_idx if ent["tf"] == "H1" else m15_idx
        ent["abs"] = [table.get(str(pd.to_datetime(t, utc=True))) for t in ent["times"]]
    pickle.dump(dict(window=work.name, entities=entities), open(work / "s3_picks.pkl", "wb"))


# ---------------------------------------------------------------------------------------------------------------------
def _runs(ent, key):
    """The as-of pick of one (structure, cycle) over the entity's candles, as runs [k_from, k_to, pick | None]."""
    runs = []
    for k in range(ent["k0"], ent["k1"] + 1):
        if k in ent["errors"]:
            cur = ("error",)
        else:
            zs = [z for z in ent["per_k"][k] if (z["sid"], z["cyc"]) == key and z["status"] != "ended"]
            cur = tuple(sorted((z["ic"], z["bos_anchor"]) for z in zs)) or None
        if runs and runs[-1][2] == cur:
            runs[-1][1] = k
        else:
            runs.append([k, k, cur])
    return runs


def report(works) -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    tot = Counter()
    lines_changes = []
    act_lines = []
    for work in works:
        data = pickle.load(open(Path(work) / "s3_picks.pkl", "rb"))
        print(f"\n================ window {data['window']}")
        for ent in data["entities"]:
            if "k0" not in ent:
                continue
            tf = ent["tf"]
            ab = ent["abs"]

            def at(k, ent=ent, ab=ab, tf=tf):
                if k is None:
                    return "-"
                return f"{tf} {ab[k]} ({ent['times'][k][5:16]})"
            floor = ent["floor"] if ent["floor"] is not None else ent["k0"]
            keys = sorted({(z["sid"], z["cyc"]) for k in ent["per_k"] for z in ent["per_k"][k]} | {(z["sid"], z["cyc"]) for z in ent["base"]})
            ev_at = defaultdict(list)
            for m, typ, sid, cyc in ent["events"]:
                ev_at[m].append((typ, sid, cyc))
            head = f"-- {ent['label']} ({ent['path']}), life {at(ent['floor']) if ent['floor'] is not None else 'from its first candle'} .. " \
                   f"{at(ent['cap']) if ent['cap'] is not None else 'the data edge'}; as-of candles {at(ent['k0'])} .. {at(ent['k1'])}"
            printed = False
            tot["structures"] += 1
            tot["errors"] += len(ent["errors"])
            for key in keys:
                runs = _runs(ent, key)
                base = [z for z in ent["base"] if (z["sid"], z["cyc"]) == key]
                picks = [r for r in runs if r[2] not in (None, ("error",))]
                live = [r for r in picks if r[1] >= floor]            # a pick held on or after the structure's lifecycle start
                final = tuple(sorted((z["ic"], z["bos_anchor"]) for z in base)) or None
                tot["cycles with a pick at some candle"] += bool(picks)
                tot["cycles with a POI today"] += bool(base)
                interesting = len({r[2] for r in live}) > 1 or (live and final is None) or (final and not live) \
                    or (live and final and live[-1][2] != final) or any(r[2] == ("error",) for r in runs)
                # today's record against the as-of read, candle by candle: is the POI active at k?
                for z in base:
                    today_active, on = set(), False
                    flips = dict(z["history"])
                    for k in range(min([k for k in flips] or [ent["k0"]]), ent["k1"] + 1):
                        on = flips.get(k, on)
                        if on and k >= ent["k0"] and (z["end"] is None or k < z["end"]):
                            today_active.add(k)
                    asof_active = {k for k in range(ent["k0"], ent["k1"] + 1) if k not in ent["errors"] and any(
                        (y["sid"], y["cyc"], y["ic"], y["bos_anchor"]) == (z["sid"], z["cyc"], z["ic"], z["bos_anchor"]) and y["status"] == "active"
                        for y in ent["per_k"][k])}
                    tot["today's POIs compared candle by candle"] += 1
                    if today_active == asof_active:
                        tot["  active on exactly the candles the as-of read says"] += 1
                    else:
                        only_today, only_asof = sorted(today_active - asof_active), sorted(asof_active - today_active)
                        tot["  active on other candles than the as-of read"] += 1
                        act_lines.append(f"{data['window']} {ent['label']} s{key[0]} c{key[1]} IC {at(z['ic'])}: active today only at "
                                         f"{len(only_today)} candles {[at(k) for k in only_today[:3]]}; as-of only at {len(only_asof)} {[at(k) for k in only_asof[:3]]}")
                # (ii) today's first activation against the candle the final pick became the pick
                early = None
                for z in base:
                    became = [r[0] for r in picks if r[2] and (z["ic"], z["bos_anchor"]) in r[2]]
                    last_run_start = max(became) if became else None
                    if z["first_act"] is not None and last_run_start is not None and z["first_act"] < last_run_start:
                        early = (z["first_act"], last_run_start)
                        tot["today's POI active before it became the pick (ii)"] += 1
                if early:
                    interesting = True
                if not interesting:
                    tot["cycles: one pick, = today's"] += bool(live)
                    continue
                if not printed:
                    print(head)
                    printed = True
                print(f"   s{key[0]} c{key[1]}: today {'no POI' if not base else ', '.join('IC ' + at(z['ic']) + ' first active ' + at(z['first_act']) + ' end ' + at(z['end']) for z in base)}")
                prev = "start"
                for r in runs:
                    if r[1] < floor and r[2] is None:
                        continue
                    what = "no pick" if r[2] is None else ("ERROR " + ent["errors"][r[0]] if r[2] == ("error",) else ", ".join("IC " + at(ic) for ic, _b in r[2]))
                    evs = [f"{t}{'' if (s, c) == key else f'(s{s}c{c})'}" for t, s, c in ev_at.get(r[0], [])]
                    act = ""
                    if r[2] not in (None, ("error",)):
                        st = Counter(z["status"] for k in range(r[0], r[1] + 1) for z in ent["per_k"][k] if (z["sid"], z["cyc"]) == key and (z["ic"], z["bos_anchor"]) in r[2])
                        act = f"  [{', '.join(f'{v} candles {s}' for s, v in st.items())}]"
                    before = " (before the lifecycle start)" if r[1] < floor else ""
                    print(f"      {at(r[0])} .. {at(r[1])}: {what}{act}{before}   on {evs or 'no event of the structure'}")
                    if prev != "start" and r[1] >= floor and prev != r[2]:
                        kind = ("pick -> another pick" if prev and r[2] and prev != ("error",) and r[2] != ("error",) else
                                "pick -> no pick" if prev and not r[2] else "no pick -> pick" if r[2] and not prev else "error")
                        own = sorted({t for t, s, c in ev_at.get(r[0], []) if (s, c) == key})
                        other = sorted({t for t, s, c in ev_at.get(r[0], []) if (s, c) != key})
                        tot[f"change: {kind}"] += 1
                        tot[f"change on: {'+'.join(own) if own else ('other cycle: ' + '+'.join(other) if other else 'NO EVENT')}"] += 1
                        lines_changes.append(f"{data['window']} {ent['label']} s{key[0]} c{key[1]} {at(r[0])}: {kind}; events {own or other or 'none'}")
                    prev = r[2]
                if early:
                    print(f"      (ii) today's record is first active at {at(early[0])}, before the pick was made at {at(early[1])}")
                n_live = len({r[2] for r in live})
                tot["cycles with more than one pick over time"] += n_live > 1
                tot["extra picks (replaced ones)"] += max(0, len(live) - 1) if live else 0
                tot["cycles: a pick at some candle, no POI today"] += bool(live and final is None)
                tot["cycles: POI today, never the as-of pick"] += bool(final and not live)
    print("\n================ totals, the five windows" if len(works) > 1 else "\n================ totals")
    for k, v in sorted(tot.items()):
        print(f"  {v:5d}  {k}")
    print("\nevery change of pick on or after the structure's lifecycle start:")
    for line in lines_changes:
        print("  " + line)
    print("\ntoday's POIs whose active candles differ from the as-of read:")
    for line in act_lines or ["none"]:
        print("  " + line)


if __name__ == "__main__":
    if sys.argv[1] == "capture":
        capture(Path(sys.argv[2]))
    else:
        report(sys.argv[2:])
