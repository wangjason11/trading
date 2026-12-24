"""PLAN_Y stage 2, step 1 (the user's order, 2026-12-24: "Measure first") — re-run the pipeline on data CUT at a few
moments and list what differs from the tape there.

A cut at H1 candle T = the world at the close of that hour: H1 candles 0..T, M15 candles up to that hour's last one
(clock step k), the same history before the frame. The engine runs on it in memory (`run_pipeline`, the M15 fetch served
from a cache; nothing written to `artifacts/`), its output goes through the replay's own tape builder, and the result
is compared with the PLAYED tape (save S_X1) as of step k: everything the replay shows at k — zones (bounds, active /
ended, hover), event marks, the market-structure lines — against what the engine had with no later candle.
  "only on the tape"   the replay shows it at k, the cut run does not have it      -> a look-ahead candidate
  "only in the cut"    the cut run has it, the replay shows it later or never
  "differs"            both have it, a value differs
Subs are matched by (direction, first candle), never by `sub_id` (the numbering is the finished run's).
`base` = no cut: must give the played tape exactly (the check that this script's run + writer = the save).

Run (repo root; WORK = a scratch dir, the runs are cached there):
  python engine_v2/plans/plan_y_inputs/cut_rerun.py WORK base 902 905 ... > engine_v2/plans/plan_y_inputs/cut_rerun.txt
"""
import concurrent.futures as cf
import json
import os
import pickle
import re
import subprocess
import sys
import traceback
from collections import defaultdict
from pathlib import Path

import pandas as pd

SAVE = Path("artifacts/commits/week9-entries-decisions/20261028_195331_ebbf223")
M15_CSV = Path("engine_v2/plans/thesis_oq_inputs/m15_candles_S_X1.csv")
KL_HEADER = "start_time,end_time,side,top,bottom,source_kind,source_time,source_price,strength,meta\n"
EV_HEADER = "idx,category,type,price,meta\n"
WORKERS = 16


def fetch(work: Path) -> None:
    """The run's data, fetched once the way `run_replay.main` fetches it, and checked against the save's frames."""
    import engine_v2.run_replay as rr
    from engine_v2.config import CONFIG
    from engine_v2.multitf.data_bridge import fetch_lower_tf_data
    from engine_v2.replay_viewer.export_tape import RAW
    h1, _, _ = rr.fetch_history_with_auto_extend(pair=CONFIG.pair, timeframe=CONFIG.timeframe, start=rr._floor_to_day_start(CONFIG.start),
                                                 end=CONFIG.end, lookback_days=183, min_history=50, extend_days=4, max_extend_iters=8)
    seeds = rr.fetch_floor_seeds(CONFIG.pair, CONFIG.timeframe, h1["time"].iloc[0], CONFIG.lower_timeframes)
    m15 = fetch_lower_tf_data(CONFIG.pair, "M15", pd.to_datetime(h1["time"].iloc[0], utc=True), pd.to_datetime(h1["time"].iloc[-1], utc=True))
    for name, got, path in (("H1", h1, SAVE / f"{RAW}_raw.csv"), ("M15", m15, M15_CSV)):
        ref = pd.read_csv(path)
        same = len(ref) == len(got) and (pd.to_datetime(ref["time"], utc=True).to_numpy() == pd.to_datetime(got["time"], utc=True).to_numpy()).all() \
            and (abs(ref[["o", "h", "l", "c"]].to_numpy() - got[["o", "h", "l", "c"]].to_numpy()) < 1e-9).all()
        assert same, f"the fetched {name} frame is not the save's ({path})"
    pickle.dump(dict(h1=h1, seeds=seeds, m15=m15, pair=CONFIG.pair, lower=CONFIG.lower_timeframes), open(work / "data.pkl", "wb"))


def apply_variant(variant: str) -> None:
    """What-if variants, patched IN MEMORY for this process only (no engine file is changed). Chosen with the
    environment variable CUT_VARIANT; give each variant its own WORK folder.

    `fc_dup_at_trigger` (PLAN_Y sec. 10.3, the user 2026-12-24): a first_confluence trigger whose parent CTS is not
    confirmed yet looks in the probe cache FIRST - the key is (direction, the parent BOS anchor mapped to M15), known
    at the trigger. A hit = the probe would be skipped as a duplicate of an existing sub anyway, so the record is
    written at the trigger; a miss stays pending as today."""
    if not variant:
        return
    assert variant == "fc_dup_at_trigger", variant
    import engine_v2.multitf.entity_df_mutation as edm
    import engine_v2.multitf.lifecycle_sweep as ls
    from engine_v2.multitf.data_bridge import map_candle_to_lower_tf
    orig_resolver = edm._resolve_first_confluence_via_unified_probe

    def resolver(trigger, parent_df, m15_df, *, pool=None, parent_path="H1.main", **kw):
        if trigger.meta.get("parent_cts_anchor_idx") is not None:
            return orig_resolver(trigger, parent_df, m15_df, pool=pool, parent_path=parent_path, **kw)
        anchor = int(trigger.meta["parent_input_idx"])
        t = pd.to_datetime(parent_df.loc[anchor, "time"], utc=True)
        m15_input = map_candle_to_lower_tf(t, -trigger.lower_sd, m15_df)
        hit = None if m15_input is None else pool.get_cached_probe(parent_path, trigger.lower_tf, int(trigger.lower_sd), int(m15_input))
        if hit is None:
            return ls.ProbeFailure("probe pending", None if m15_input is None else int(m15_input))
        print(f"[variant fc_dup_at_trigger] sid={trigger.parent_sid} cycle={trigger.parent_cycle_id} key=({trigger.lower_sd},{m15_input}) "
              f"-> starting_idx={hit.starting_idx} finalize={hit.finalize_idx} cond={hit.finalize_condition}")
        return ls.ResolvedStart(starting_idx=int(hit.starting_idx), parent_bos_anchor_idx=anchor, bos0_inner=hit.bos0_inner,
                                finalize_idx=int(hit.finalize_idx), finalize_condition=str(hit.finalize_condition),
                                probe_input_idx=int(m15_input), cache_hit=True)
    edm._resolve_first_confluence_via_unified_probe = resolver
    orig_fire = ls._Sweep._phase0_fire

    def fire(self, t, idx):
        if t.pending and not self.tables.is_collapsed(*t.cycle):
            peek = self.resolve_start(t, int(t.trigger_idx), cycle0_proximity_blocked=ls.cycle0_proximity_blocked_for(
                t.trigger_type, t.cycle, self.parent_path))
            if isinstance(peek, ls.ResolvedStart):
                self.log(f"[sweep] fire (pending, duplicate found at the trigger) parent=({t.parent_sid},{t.parent_cycle_id}) trigger_idx={t.trigger_idx}")
                return self._resolve_and_record(t, idx)
        return orig_fire(self, t, idx)
    ls._Sweep._phase0_fire = fire


def one(work: Path, name: str) -> None:
    """One run: the pipeline on the data cut at H1 `name` (`base` = no cut) -> the tape's CSVs -> the tape."""
    import contextlib
    import io
    import engine_v2.multitf.data_bridge as db
    import engine_v2.pipeline.orchestrator as orch
    from engine_v2.debug.export_events import export_structure_events
    from engine_v2.debug.export_sub_tables import export_sub_tables
    from engine_v2.debug.export_zones import export_kl_zones, export_poi_zones
    from engine_v2.replay_viewer.export_tape import PRE, RAW, build_tape
    d = pickle.load(open(work / "data.pkl", "rb"))
    h1, m15 = d["h1"], d["m15"]
    if name != "base":
        h1 = h1.iloc[:int(name) + 1].copy().reset_index(drop=True)
        hour_end = pd.to_datetime(h1["time"].iloc[-1], utc=True) + pd.Timedelta(hours=1)
        m15 = m15[pd.to_datetime(m15["time"], utc=True) < hour_end].copy().reset_index(drop=True)
    h1.attrs["pair"] = d["pair"]

    def cached_m15(pair, lower_tf, start, end, chunk_days=14):
        assert lower_tf == "M15" and pd.Timestamp(start) == pd.to_datetime(h1["time"].iloc[0], utc=True), (lower_tf, start)
        out = m15.copy()
        out.attrs["pair"] = pair
        return out
    db.fetch_lower_tf_data = cached_m15        # the orchestrator imports it at call time
    apply_variant(os.environ.get("CUT_VARIANT", ""))
    out = work / f"cut_{name}"
    out.mkdir(exist_ok=True)
    result = dict(name=name, n_h1=len(h1), n_m15=len(m15), error=None)
    try:
        log = io.StringIO()
        with contextlib.redirect_stdout(log):
            res = orch.run_pipeline(h1, lower_timeframes=d["lower"], floor_seeds=d["seeds"])
        (out / "run.log").write_text(log.getvalue(), encoding="utf-8")
        h1[["time", "o", "h", "l", "c", "volume"]].to_csv(out / f"{RAW}_raw.csv", index=False)
        m15[["time", "o", "h", "l", "c", "volume"]].to_csv(out / "m15.csv", index_label="idx")
        export_kl_zones(res.meta.get("kl_zones", []), out / f"{PRE}_kl_zones.csv")
        export_poi_zones(res.meta.get("poi_zones", []) or [], out / f"{PRE}_poi_zones.csv")
        export_structure_events(res.df.attrs.get("structure_events", []), out / f"{PRE}_structure_events.csv")
        lens_dfs = dict(res.meta.get("sub_lens_dfs") or {})
        export_sub_tables(lens_dfs, PRE, out)
        for lens in ("confluence", "counter"):
            attrs = lens_dfs[lens].attrs if lens in lens_dfs else {}
            export_kl_zones(attrs.get("kl_zones", []) or [], out / f"{PRE}_M15_{lens}_kl_zones.csv")
            export_poi_zones(attrs.get("poi_zones", []) or [], out / f"{PRE}_M15_{lens}_poi_zones.csv")
            export_structure_events(attrs.get("events", []) or [], out / f"{PRE}_M15_{lens}_structure_events.csv")
            if lens not in lens_dfs:
                (out / f"{PRE}_M15_{lens}_subs.csv").write_text("sub_id,direction,starting_idx,start_idx,end_idx\n")
        for p in out.glob("*.csv"):                     # an empty list is written without its header
            if p.stat().st_size < 5:
                p.write_text(KL_HEADER if p.name.endswith("kl_zones.csv") else EV_HEADER)
        tape = build_tape(out, out / "m15.csv", None)
        result.update(elements=tape["elements"], ms=tape["ms"], subs=sub_names(out), skipped=tape["meta"]["skipped"])
    except Exception:                                    # a run / tape that cannot be built at this cut is a finding
        result["error"] = traceback.format_exc()
    json.dump(result, open(out / "tape.json", "w"))
    for p in out.glob("*.csv"):                          # the tape is what is compared; the CSVs are rebuilt by a re-run
        p.unlink()


def sub_names(folder: Path) -> dict:
    from engine_v2.replay_viewer.export_tape import PRE
    names = {}
    for lens in ("confluence", "counter"):
        for r in pd.read_csv(folder / f"{PRE}_M15_{lens}_subs.csv").itertuples():
            names[str(int(r.sub_id))] = f"[{int(r.direction):+d} from M15 {int(r.starting_idx)}]"
    return names


def state_at(tape: dict, k: int) -> dict:
    """Everything the page can show at clock step k, flat: {(what, owner, part): value}. Nothing stamped after k."""
    def stable(owner):
        return re.sub(r"M15 sub (\d+)", lambda m: "M15 sub" + tape["subs"][m.group(1)], owner)
    st = {}
    groups = defaultdict(list)
    for z in tape["elements"]:
        if z["type"] == "zone" and z["known_k"] <= k:
            groups[(stable(z["owner"]), z["kind"])].append(z)
    for (owner, kind), g in groups.items():
        for n, z in enumerate(sorted(g, key=lambda z: (z["left_time"], z["known_k"]))):
            key = ("zone", owner, kind if len(g) == 1 else f"{kind} #{n}")
            steps = [s for s in z["steps"] if s[0] <= k]
            ended = z["end_k"] is not None and z["end_k"] <= k
            stretches = [[a, b if b is not None and b <= k else None] for a, b in z["active"] if a <= k]
            st[key + ("exists",)] = True
            st[key + ("known from step",)] = z["known_k"]
            st[key + ("base / IC candle",)] = z["left_time"]
            st[key + ("side",)] = z["side"]
            st[key + ("top, bottom now",)] = [steps[-1][2], steps[-1][3]]
            st[key + ("bound steps so far",)] = [[s[0], s[2], s[3], s[4]] for s in steps]
            st[key + ("active stretches so far",)] = stretches
            st[key + ("ended",)] = [z["end_k"], z["end_reason"]] if ended else None
            st[key + ("collapsed",)] = z["collapsed"]
            for h, v in z["hover"].items():
                st[key + (f"hover {h}",)] = v
    for e in tape["elements"]:
        if e["type"] == "event" and e["known_k"] <= k:
            key = ("event", stable(e["owner"]), f"c{e['cycle']} {e['ev']} at step {e['moment_k']}")
            st[key + ("exists",)] = True
            st[key + ("known from step",)] = e["known_k"]
            st[key + ("price",)] = e["price"]
            st[key + ("hover",)] = e["hover"]
    for line in tape["ms"]:
        if line["known_k"] > k:
            continue
        owner = stable(line["owner"])
        st[("line", owner, "structure", "exists")] = True
        st[("line", owner, "structure", "known from step")] = line["known_k"]
        st[("line", owner, "structure", "ended at step")] = line["end_k"] if line["end_k"] is not None and line["end_k"] <= k else None
        for c in line["cycles"]:
            for part in ("bos", "conf"):
                p = c[part]
                st[("line", owner, f"c{c['c']}", part)] = p if p and p[0] <= k else None
            for part in ("cts", "cand"):
                st[("line", owner, f"c{c['c']}", part)] = [p for p in c[part] if p[0] <= k]
    return {key: v for key, v in st.items() if v not in (None, [])}


def compare(played: dict, cut: dict, k: int, clock) -> list:
    a, b = state_at(played, k), state_at(cut, k)
    lines = []
    for side, st, other in (("only on the tape", a, b), ("only in the cut", b, a)):      # a whole structure: one line
        for owner in sorted({key[1] for key in st if key == ("line", key[1], "structure", "exists") and key not in other}):
            mine = lambda key: key[1] == owner or key[1].startswith(owner + " c")
            n = defaultdict(int)
            for key in st:
                if mine(key) and key[3] == "exists":
                    n[key[0]] += 1
            lines.append((side, ("structure", owner, "all of it", ""),
                          f"known from step {st[('line', owner, 'structure', 'known from step')]}; {n['zone']} zones, {n['event']} event marks, its line"))
            for key in [key for key in list(a) + list(b) if mine(key)]:
                a.pop(key, None), b.pop(key, None)
    gone = {key[:3] for key in a if key[3] == "exists" and key not in b}
    new = {key[:3] for key in b if key[3] == "exists" and key not in a}
    for key in sorted(gone):
        lines.append(("only on the tape", key, describe(a, key, clock)))
    for key in sorted(new):
        lines.append(("only in the cut", key, describe(b, key, clock)))
    for key in sorted(set(a) | set(b)):
        if key[:3] in gone or key[:3] in new or a.get(key) == b.get(key):
            continue
        va, vb = a.get(key), b.get(key)
        if isinstance(va, list) and isinstance(vb, list) and va and vb and all(isinstance(x, list) for x in va + vb):
            text = (f"{sum(x in vb for x in va)} entries the same; tape only {json.dumps([x for x in va if x not in vb])}"
                    f"  |  cut only {json.dumps([x for x in vb if x not in va])}")
        else:
            text = f"tape {show(va, clock)}  |  cut {show(vb, clock)}"
        lines.append(("differs", key, text))
    return lines


def show(v, clock):
    return json.dumps(v) if not isinstance(v, int) or isinstance(v, bool) or v < 100000 else clock(v)


def describe(st, key, clock):
    parts = []
    for name in ("known from step", "base / IC candle", "top, bottom now", "price", "ended"):
        v = st.get(key + (name,))
        if v is not None:
            parts.append(f"{name} {clock(v) if name == 'base / IC candle' else json.dumps(v)}")
    return "; ".join(parts)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    work = Path(sys.argv[1])
    if sys.argv[2] == "--one":
        return one(work, sys.argv[3])
    names = sorted(set(sys.argv[2:]), key=lambda n: -1 if n == "base" else int(n))
    if not (work / "data.pkl").exists():
        fetch(work)
    todo = [n for n in names if not (work / f"cut_{n}" / "tape.json").exists()]
    env = {**os.environ, "PYTHONPATH": ".", "PYTHONIOENCODING": "utf-8"}
    with cf.ThreadPoolExecutor(WORKERS) as ex:
        for n, r in zip(todo, ex.map(lambda n: subprocess.run([sys.executable, __file__, str(work), "--one", n], capture_output=True, text=True, env=env), todo)):
            if r.returncode:
                print(f"RUN {n} FAILED\n{r.stderr[-2000:]}")

    from engine_v2.replay_viewer.export_tape import build_tape
    played = build_tape(SAVE, M15_CSV, None)
    played["subs"] = sub_names(SAVE)
    hour_of = played["hour_of"]
    m15_times = [pd.Timestamp(r[0], unit="s").strftime("%m-%d %H:%M") for r in played["m15"]]
    clock = lambda v: pd.Timestamp(v, unit="s").strftime("%Y-%m-%d %H:%M")
    print(f"the played tape: save {SAVE.name}, {len(played['m15'])} M15 / {len(played['h1'])} H1 candles, {len(played['elements'])} elements, {len(played['ms'])} lines\n")
    detail = len(names) <= 40             # many cuts: only the grouped report
    summary, seen = [], defaultdict(list)
    for n in names:
        cut = json.load(open(work / f"cut_{n}" / "tape.json"))
        if n == "base":
            if cut["error"]:
                print("=== base FAILED\n" + cut["error"])
                continue
            same = json.dumps(cut["elements"], sort_keys=True) == json.dumps(played["elements"], sort_keys=True) and \
                json.dumps(cut["ms"], sort_keys=True) == json.dumps(played["ms"], sort_keys=True)
            print(f"=== base (no cut): this script's run through the tape builder {'IS' if same else 'IS NOT'} the played tape"
                  f" ({len(cut['elements'])} elements, {len(cut['ms'])} lines)\n")
            continue
        k = max(i for i, h in enumerate(hour_of) if h <= int(n))
        assert cut["n_m15"] == k + 1, (n, cut["n_m15"], k)
        head = f"=== cut at H1 {n} = {clock(played['h1'][int(n)][0])} (clock step {k}, M15 {m15_times[k]})"
        if cut["error"] and "min() arg is an empty sequence" in cut["error"] and not state_at(played, k):
            cut = dict(elements=[], ms=[], subs={}, error=None)          # nothing on either tape yet
        if cut["error"]:
            why = cut["error"].strip().splitlines()[-1]
            if detail:
                print(head + "  THE RUN / ITS TAPE FAILED:\n  " + why + "\n")
            summary.append((int(n), "FAILED " + why[:160]))
            seen[("FAILED", ("run", why[:160], "", ""))].append((int(n), ""))
            continue
        lines = compare(played, cut, k, clock)
        counts = defaultdict(int)
        for kind, key, text in lines:
            counts[(kind, key[0], key[3] if kind == "differs" else "")] += 1
            seen[(kind, key if kind == "differs" else key[:3] + ("",))].append((int(n), text))
        if detail:
            print(head + f": {len(lines)} differences" + ("" if lines else " — the tape at this step = the cut run"))
            for kind, key, text in lines:
                print(f"  {kind:<17} {key[0]} | {key[1]} | {key[2]}" + (f" | {key[3]}" if kind == "differs" else "") + f": {text}")
            print()
        summary.append((int(n), f"{len(lines)} differences  " + "; ".join(f"{c} x {kind} {what} {field}".strip() for (kind, what, field), c in sorted(counts.items()))))

    def spans(cuts):                       # consecutive cuts (in the order run) as "a–b"
        order = [c for c, _ in summary]
        out, start, prev = [], None, None
        for c in order:
            if c in cuts:
                start = c if start is None else start
                prev = c
            elif start is not None:
                out.append(f"{start}" if start == prev else f"{start}–{prev}")
                start = None
        if start is not None:
            out.append(f"{start}" if start == prev else f"{start}–{prev}")
        return ", ".join(out)

    print(f"=== every difference, with the cuts (H1 candles) it shows at — {len(summary)} cuts, {sum(1 for _, t in summary if not t.startswith('0 '))} with a difference")
    for (kind, key), hits in sorted(seen.items(), key=lambda kv: (kv[1][0][0], kv[0])):
        print(f"  {kind:<17} {key[0]} | {key[1]} | {key[2]}" + (f" | {key[3]}" if key[3] else ""))
        print(f"      at cuts {spans({c for c, _ in hits})} ({len(hits)} cuts)")
        print(f"      first: {hits[0][1][:600]}")
        if hits[-1][1] != hits[0][1]:
            print(f"      last:  {hits[-1][1][:600]}")
    print("\n=== per cut")
    texts = defaultdict(set)
    for c, t in summary:
        texts[t].add(c)
    for t, cuts in sorted(texts.items(), key=lambda kv: min(kv[1])):
        print(f"  H1 {spans(cuts)}: {t}")


if __name__ == "__main__":
    main()
