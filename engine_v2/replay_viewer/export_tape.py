"""PLAN_Y — the replay viewer: build the as-of tape from a SAVE and write a self-contained replay
HTML (the vendored Lightweight Charts library + the viewer page + the tape, inlined so it opens from disk).

The tape (PLAN_Y §2, §4): the clock = the M15 frame (step k = "M15 candle k has CLOSED"); every element carries the
clock step it became known (`known_k`) and its later state changes (bound steps, active / inactive stretches, its end).
Recorded moments taken as given here (stage 2 verifies them against cut-off re-runs):
  * KL zone: known at `meta["confirmed_idx"]`; bounds per `bounds_steps` (an expansion is known at its `expanded_idx`,
    never before the confirmation); ends at `end_idx`; an empty `activation_history` (confirmed and ended on one
    candle) -> `collapsed` (behind the page's "collapsed zones" box), and so is a POI of its cycle;
  * POI: known at its FIRST activation in `activation_history` (none -> never known -> not on the tape), which also
    gives its active / inactive stretches. Never `meta["confirmed_idx"]`: that is the LAST activation (PLAN_Y §8.3);
  * event (CTS_ESTABLISHED / CTS_CONFIRMED / BOS_CONFIRMED / REVERSAL_WATCH_START): happened at its `ev.idx` (= the
    moment), KNOWN no earlier than its structure exists — an H1 structure from its first KL zone's confirmation (a
    post-reversal structure's earlier history is built at the reversal), a sub from its lifecycle start (`start_idx`;
    its history from `starting_idx` is built when the sub starts);
  * a reversal watch (PLAN_Y stage 2 S8): ONE mark per watch, from its `REVERSAL_WATCH_START` (the candle that
    closed beyond the edge - known on that candle), with the candle that decided it and the outcome (`end_k`,
    `outcome`, from its `REVERSAL_WATCH_END`; a winning watch's pattern from the `REVERSAL_CANDIDATE`, which is
    written on the deciding candle) - shown only from `end_k` on. A watch still open at the run's last candle has
    neither. A save from BEFORE S8 (no watch row carries `set_start_idx`) keeps what it showed: the mark from its
    `REVERSAL_CANDIDATE`, stamped on the watch's first candle - a reversal decided up to five candles later, the
    look-ahead the casebook's stage 2 cases show;
  * a trend-side (breakout) watch (PLAN_Y stage 2 S9; written only by a run with the trend-side switch on): the
    same ONE mark per watch, from its `BREAKOUT_WATCH_START` (the candle that closed beyond the range's breakout
    bound; `price` = its lock), decided by its `BREAKOUT_WATCH_END` (`outcome` failed / broke_out / closed /
    superseded; the winner's `pattern` is on that row);
  * the market-structure lines (`tape["ms"]`, PLAN_Y §9.2): per structure and cycle the BOS, every CTS anchor
    (established, then each update), the confirmed CTS and every candidate for the next BOS, each with the step it is
    known from — the page draws them as of the clock.
An H1 index i is known at the close of its hour's last M15 candle; a sub's indices are M15 frame indices.

Usage (repo root):
  python -m engine_v2.replay_viewer.export_tape --save <save dir> --m15 <m15 candles csv> [--out <html>] [--start-k K]
"""
from __future__ import annotations

import argparse
import ast
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from engine_v2.charting.style_registry import STYLE
from engine_v2.multitf.data_bridge import map_candle_to_lower_tf
from engine_v2.structure import event_fields as ef

HERE = Path(__file__).resolve().parent
RAW = "NZD_USD_H1_2025-11-15_2026-01-20"
PRE = RAW + "_sd-1_eps0p0001_rk2-5"
WATCH, CANDIDATE = "REVERSAL_WATCH_START", "REVERSAL_CANDIDATE"
TREND_WATCH = "BREAKOUT_WATCH_START"         # PLAN_Y stage 2 S9 (a run with the trend-side switch on)
EVENT_TYPES = {"CTS_ESTABLISHED": "CTS est", "CTS_CONFIRMED": "CTS conf", "BOS_CONFIRMED": "BOS", WATCH: "Rev watch",
               CANDIDATE: "Rev watch",       # one of the two per save: `events` (the save's format)
               TREND_WATCH: "BO watch"}
# The viewer's own drawing values (the user, 2026-12-24 — PLAN_Y §8.2 1c-7), by ROLE, never by timeframe: `parent` = a
# structure with a lower timeframe under it. Line width, dot radius and zone border in px; `light` = the opacity of a
# segment touching an anchor that is not locked; `up` / `down` = the line colours (darker than the candles'). `fill` /
# `fill_ended` = a live / an ended zone's fill opacity (the charts' are 0.4, 0.9 / 0.15, 0.12), `border_live` /
# `border_ended` = its border's, always solid (the user's answer in `viewer-demo-ms-lines` + the values after it, 2026-12-24).
ROLES = {"H1": "parent", "M15": "sub"}
VIEW_STYLE = dict(parent=dict(line=5, dot=5, border=4), sub=dict(line=2, dot=2, border=1), light=0.3,
                  up="0,105,92", down="183,28,28",
                  fill=dict(kl=0.5, poi=1.0), fill_ended=dict(kl=0.15, poi=0.3), border_live=0.9, border_ended=0.35)


def _epoch(ts) -> int:
    return int(pd.Timestamp(ts).timestamp())


def _meta(s):
    return ast.literal_eval(s) if isinstance(s, str) else {}


class Clock:
    def __init__(self, h1: pd.DataFrame, m15: pd.DataFrame):
        self.h1, self.m15 = h1, m15
        self.m15_ns = m15["time"].to_numpy(dtype="datetime64[ns]")
        self.h1_ns = h1["time"].to_numpy(dtype="datetime64[ns]")

    def h1_to_k(self, i):
        """H1 candle i is known at the close of its hour's last M15 candle."""
        if i is None or (isinstance(i, float) and np.isnan(i)):
            return None
        end = self.h1_ns[int(i)] + np.timedelta64(1, "h")
        return int(np.searchsorted(self.m15_ns, end, side="left")) - 1

    def m15_k(self, i):
        if i is None or (isinstance(i, float) and np.isnan(i)):
            return None
        return int(i)

    def h1_time(self, i):
        return _epoch(self.h1["time"].iloc[int(i)])

    def m15_time(self, i):
        return _epoch(self.m15["time"].iloc[int(i)])


def _stretches(hist, to_k, known_k, end_k):
    """[[from_k, to_k|None]] active stretches from an activation_history, clipped to known_k .. end_k."""
    out, cur = [], None
    for a in sorted(hist, key=lambda a: a["idx"]):
        k = max(to_k(a["idx"]), known_k)
        if a["active"] and cur is None:
            cur = k
        elif not a["active"] and cur is not None:
            out.append([cur, k])
            cur = None
    if cur is not None:
        out.append([cur, end_k])
    return [s for s in out if s[1] is None or s[1] > s[0]]


def _zone(layer, owner, kind, side, known_k, end_k, end_reason, left_time, steps, active, hover, collapsed=False):
    return dict(type="zone", layer=layer, owner=owner, kind=kind, side=side, known_k=known_k, end_k=end_k,
                end_reason=end_reason, left_time=left_time, steps=steps, active=active, hover=hover,
                collapsed=collapsed, label=f"{owner} {kind}")


def kl_zones(df: pd.DataFrame, layer: str, clock: Clock, seen: dict):
    to_k = clock.h1_to_k if layer == "H1" else clock.m15_k
    to_t = clock.h1_time if layer == "H1" else clock.m15_time
    out = []
    for r in df.itertuples():
        m = _meta(r.meta)
        owner = (f"H1 s{m['structure_id']} c{m['cycle_id']}" if layer == "H1"
                 else f"M15 sub {m['sub_id']} c{m['cycle_id']}")
        key = (owner, r.source_kind, m["bounds_steps"][0]["base_idx"])
        if key in seen:
            seen[key]["hover"]["lenses"] += f" + {m.get('structure_path_id', '').split('.')[-1]}"
            continue
        known = to_k(m["confirmed_idx"])
        end = to_k(m.get("end_idx"))
        collapsed = not m["activation_history"]
        assert not collapsed or known == end, f"{owner} {r.source_kind}: never active but not confirmed and ended at once"
        steps = []
        for s in m["bounds_steps"]:
            src_idx = s.get("expanded_idx", s.get("base_idx"))
            kf = known if "expanded_idx" not in s else max(known, to_k(s["expanded_idx"]))
            steps.append([kf, to_t(src_idx), s["top"], s["bottom"], s["event"]])
        hover = dict(lenses=m.get("structure_path_id", "H1.main").split(".")[-1], base_pattern=m.get("base_pattern"),
                     started_by=m.get("started_by"), struct_dir="buy" if m.get("struct_direction") == 1 else "sell")
        z = _zone(layer, owner, r.source_kind, r.side, known, end, m.get("end_reason"), to_t(m["bounds_steps"][0]["base_idx"]),
                  steps, _stretches(m["activation_history"], to_k, known, end), hover, collapsed)
        seen[key] = z
        out.append(z)
    return out


def poi_zones(df: pd.DataFrame, layer: str, clock: Clock, seen: dict, skipped: list):
    to_k = clock.h1_to_k if layer == "H1" else clock.m15_k
    to_t = clock.h1_time if layer == "H1" else clock.m15_time
    out = []
    for r in df.itertuples():
        m = _meta(r.meta)
        owner = (f"H1 s{m['structure_id']} c{m['cycle_id']}" if layer == "H1"
                 else f"M15 sub {m['sub_id']} c{m['cycle_id']}")
        # One zone per PICK (PLAN_Y stage 2 S3): a cycle's selection can pick a candle, pick another, and pick the
        # first again — two POIs on one IC candle, told apart by the candle each became the pick (`picked_idx`;
        # absent on a save from before S3).
        picked = m.get("picked_idx")
        key = (owner, "POI", int(r.ic_idx), picked)
        if key in seen:
            seen[key]["hover"]["lenses"] += f" + {m.get('structure_path_id', '').split('.')[-1]}"
            continue
        first_active = min((a["idx"] for a in m["activation_history"] if a["active"]), default=None)
        if first_active is None:
            skipped.append(f"{owner} POI (IC {int(r.ic_idx)}: never confirmed)")
            seen[key] = dict(hover=dict(lenses=""))  # the other lens's copy is the same zone
            continue
        known = to_k(first_active)
        end = to_k(m.get("end_idx"))
        hover = dict(lenses=m.get("structure_path_id", "H1.main").split(".")[-1], ip_rank=m.get("ip_rank"),
                     ic_band=m.get("ic_zone_band"), struct_dir="buy" if m.get("struct_direction") == 1 else "sell")
        z = _zone(layer, owner, "POI", r.side, known, end, m.get("end_reason"), to_t(r.ic_idx),
                  [[known, to_t(r.ic_idx), float(r.top), float(r.bottom), "INIT"]],
                  _stretches(m["activation_history"], to_k, known, end), hover)
        z["picked_time"] = None if picked is None else to_t(picked)
        seen[key] = z
        out.append(z)
    return out


def events(df: pd.DataFrame, layer: str, clock: Clock, seen: set, exists: dict):
    to_k = clock.h1_to_k if layer == "H1" else clock.m15_k
    to_t = clock.h1_time if layer == "H1" else clock.m15_time
    out = []
    owner_of = lambda m: f"H1 s{m['structure_id']}" if layer == "H1" else f"M15 sub {m['sub_id']}"   # noqa: E731
    # the save's format: since PLAN_Y stage 2 S8 every watch row carries `set_start_idx` and the mark is the watch's;
    # before, the mark is the candidate's (a watch row was written on every close beyond the edge, with no outcome)
    watch_sets = any("set_start_idx" in _meta(m) for m in df.loc[df["type"] == WATCH, "meta"])
    not_a_mark = CANDIDATE if watch_sets else WATCH
    decided, won_by = {}, {}            # a watch = (owner, its first candle): where it was decided + how; the winner's pattern
    for r in df[df["type"].isin(("REVERSAL_WATCH_END", CANDIDATE) if watch_sets else ())].itertuples():
        m = _meta(r.meta)
        watch = (owner_of(m), int(m["pattern_anchor_idx"]))
        if r.type == CANDIDATE:
            won_by[watch] = m.get("pattern")
            continue
        end = (int(r.idx), m["outcome"])
        assert decided.setdefault(watch, end) == end, f"{watch}: decided twice, {decided[watch]} and {end}"
    trend_decided = {}                  # a trend-side watch = (owner, its first candle): where it was decided, how, the winner's pattern
    for r in df[df["type"] == "BREAKOUT_WATCH_END"].itertuples():
        m = _meta(r.meta)
        watch = (owner_of(m), int(m["pattern_anchor_idx"]))
        end = (int(r.idx), m["outcome"], m.get("pattern") if m["outcome"] == "broke_out" else None)
        assert trend_decided.setdefault(watch, end) == end, f"{watch}: decided twice, {trend_decided[watch]} and {end}"
    for r in df[df["type"].isin(EVENT_TYPES) & (df["type"] != not_a_mark)].itertuples():
        m = _meta(r.meta)
        owner = owner_of(m)
        key = (owner, m.get("cycle_id"), r.type, int(r.idx))
        if key in seen:
            continue
        seen.add(key)
        moment = to_k(r.idx)
        floor = exists[(layer, m["structure_id"] if layer == "H1" else m["sub_id"])]
        out.append(dict(type="event", layer=layer, owner=owner, cycle=m.get("cycle_id"), ev=r.type,
                        text=EVENT_TYPES[r.type], moment_k=moment, known_k=max(moment, floor),
                        time=to_t(r.idx), price=float(r.price),
                        dir=m.get("struct_direction"),
                        label=f"{owner} c{m.get('cycle_id')} {r.type}",
                        hover=dict(via=m.get("via"), pattern=m.get("pattern_name"),
                                   method=m.get("confirmation_method"), source=m.get("source"))))
        if r.type == WATCH:
            end_idx, outcome = decided.get((owner, int(r.idx)), (None, None))
            out[-1].update(label=f"{owner} reversal watch", end_k=None if end_idx is None else to_k(end_idx),
                           outcome=outcome, outcome_pattern=won_by.get((owner, int(r.idx))) if outcome == "reversed" else None)
        elif r.type == TREND_WATCH:
            end_idx, outcome, pattern = trend_decided.get((owner, int(r.idx)), (None, None, None))
            out[-1].update(label=f"{owner} breakout watch", end_k=None if end_idx is None else to_k(end_idx),
                           outcome=outcome, outcome_pattern=pattern)
    return out


def mark_collapsed_pois(zones: list):
    """A POI of a collapsed cycle is collapsed too — the charts' rule (`_zone_render.collapsed_cycles`: the cycle whose
    BOS KL zone is collapsed), keyed by the owner (structure + cycle)."""
    gone = {z["owner"] for z in zones if z["kind"] == "BOS" and z["collapsed"]}
    for z in zones:
        if z["kind"] == "POI" and z["owner"] in gone:
            z["collapsed"] = True


def _structure_events(csv: Path) -> list:
    return [SimpleNamespace(idx=int(r.idx), type=r.type, price=float(r.price), meta=_meta(r.meta))
            for r in pd.read_csv(csv).itertuples()]


def ms_line(evs: list, layer: str, owner: str, clock: Clock, known_k: int, end_k: int | None) -> dict:
    """One structure's market-structure line (PLAN_Y §9.2): every point `[k, t_h1, t_m15, price, how]` = the clock step it
    is known from, its anchor candle's open time on the H1 / the M15 view, its price, how it came (the hover). An event's
    step is its MOMENT, its place its ANCHOR (`event_fields`). Per cycle:
      bos   the confirmed BOS (= the cycle's CTS_ESTABLISHED moment)
      cts   the CTS_ESTABLISHED, then every CTS_UPDATED
      conf  the CTS_CONFIRMED (None = never confirmed)
      cand  the candidates for the next BOS: each new furthest pullback extreme from the confirmation's candle on (a tie
            keeps the first), up to the next BOS_CONFIRMED (exclusive) or the structure's end (the user: PLAN_Y §8.2 (a))
    """
    frame = clock.h1 if layer == "H1" else clock.m15
    to_k = clock.h1_to_k if layer == "H1" else clock.m15_k
    sd = evs[0].meta["struct_direction"]

    def point(k, i, high, price, how=None):
        if layer == "M15":
            return [k, clock.h1_time(np.searchsorted(clock.h1_ns, clock.m15_ns[i], side="right") - 1), clock.m15_time(i),
                    float(price), how]
        last = clock.h1_to_k(i)      # the hour's M15 candles: the canonical price-extreme mapper picks one of them
        j = map_candle_to_lower_tf(clock.h1["time"].iloc[i], 1 if high else -1, clock.m15.iloc[max(last - 3, 0):last + 1])
        if j is None:                # an H1 candle with no M15 candle in its hour (a gap in the M15 data): the last M15 candle
            j = last                 # before the hour's end stands in for it on the M15 view
        return [k, clock.h1_time(i), clock.m15_time(j), float(price), how]

    cycles = {}
    corners = ("BOS_CONFIRMED", "CTS_ESTABLISHED", "CTS_UPDATED", "CTS_CONFIRMED")
    for e in sorted((e for e in evs if e.type in corners), key=ef.event_moment):
        c = cycles.setdefault(e.meta["cycle_id"], dict(c=e.meta["cycle_id"], bos=None, cts=[], conf=None, cand=[]))
        moment, via = ef.event_moment(e), e.meta.get("via")
        if e.type == "BOS_CONFIRMED":
            c["bos"], c["bos_moment"] = point(to_k(moment), ef.bos_anchor_idx(e), sd == -1, e.price, e.meta.get("source")), moment
        elif e.type == "CTS_CONFIRMED":
            how = "sd_zone_proximity" if via == "sd_zone_proximity" else f"{e.meta.get('confirmation_method')}: {via}"
            c["conf"], c["conf_moment"] = point(to_k(moment), ef.cts_anchor_idx(e), sd == 1, e.price, how), moment
        else:
            how = f"established: {via}" if e.type == "CTS_ESTABLISHED" else "updated" if via == "replay_raw" else f"updated: {via}"
            c["cts"].append(point(to_k(moment), ef.cts_anchor_idx(e), sd == 1, e.price, how))
    out = [cycles[c] for c in sorted(cycles)]
    prices = frame["l" if sd == 1 else "h"].to_numpy()
    for c, nxt in zip(out, out[1:] + [None]):
        assert c["bos"] and c["cts"] and c["bos"][0] == c["cts"][0][0], f"{owner} c{c['c']}: no BOS + CTS at one moment"
        moment = c.pop("conf_moment", None)
        if moment is None:
            continue
        best = None
        for i in range(moment, nxt["bos_moment"] if nxt else len(frame)):
            if end_k is not None and to_k(i) > end_k:
                break
            if best is None or (prices[i] < best if sd == 1 else prices[i] > best):
                best = prices[i]
                c["cand"].append(point(to_k(i), i, sd == -1, best))
    for c in out:
        del c["bos_moment"]
    return dict(role=ROLES[layer], layer=layer, owner=owner, sd=sd, known_k=known_k, end_k=end_k, cycles=out)


def ms_lines(save: Path, clock: Clock, exists: dict, skipped: list) -> list:
    """Every structure's line: one per H1 sid, one per unique sub (a sub on both lenses: its copies must be equal).
    A sub with a record but no structure event yet (its probe ran to the data's last candle: no CTS) has no line —
    it is listed in `skipped` (seen on a run cut at the candle the sub is created on, 2026-12-25)."""
    out = []
    h1 = _structure_events(save / f"{PRE}_structure_events.csv")
    for sid in sorted(s for layer, s in exists if layer == "H1"):
        evs = [e for e in h1 if e.meta.get("structure_id") == sid]
        rev = [e.idx for e in evs if e.type == "STATE_CHANGED" and e.meta["to"] == "reversal"]
        out.append(ms_line(evs, "H1", f"H1 s{sid}", clock, exists[("H1", sid)], clock.h1_to_k(rev[0]) if rev else None))
    subs = {}
    for lens in ("confluence", "counter"):
        evs = _structure_events(save / f"{PRE}_M15_{lens}_structure_events.csv")
        for r in pd.read_csv(save / f"{PRE}_M15_{lens}_subs.csv").itertuples():
            sub = int(r.sub_id)
            own = [e for e in evs if e.meta["sub_id"] == sub]
            if not own:
                note = f"M15 sub {sub} line (no structure event yet)"
                if note not in skipped:
                    skipped.append(note)
                continue
            line = ms_line(own, "M15", f"M15 sub {sub}", clock,
                           exists[("M15", sub)], clock.m15_k(r.end_idx))
            assert subs.setdefault(sub, line) == line, f"sub {sub}: its two lens copies give different lines"
    return out + [subs[s] for s in sorted(subs)]


def _stamp(epoch: int) -> str:
    return pd.Timestamp(epoch, unit="s").strftime("%Y-%m-%dT%H:%M")


def stable_keys(elements: list, lines: list, sub_first: dict) -> dict:
    """A stable string key `sid_key` on every element and line (PLAN_Y §10.8.2): the same thing has the same key in
    another run of the same window, whatever that run numbers its structures. -> {owner label: owner key}.
      owner    `main:<±1>@<its first BOS anchor's H1 candle>` / `sub:<±1>@<its first M15 candle>` (the pool's own key)
      a zone   `<TF>|<owner>|c<cycle>|BOS` / `CTS` / `POI@<its IC candle>[@<the candle it became the pick>]`
               (the second stamp since PLAN_Y stage 2 S3 — a tape from an older save has none)
      an event `<TF>|<owner>|c<cycle>|<type>@<its candle>`;   a line `<TF>|<owner>|line`"""
    owners = {}
    for line in lines:
        if line["layer"] == "H1":
            owners[line["owner"]] = f"main:{line['sd']:+d}@{_stamp(line['cycles'][0]['bos'][1])}"
        else:
            owners[line["owner"]] = f"sub:{line['sd']:+d}@{_stamp(sub_first[line['owner']])}"
        line["sid_key"] = f"{line['layer']}|{owners[line['owner']]}|line"
    for e in elements:
        if e["type"] == "zone":
            owner, cycle = e["owner"].rsplit(" c", 1)
            kind = e["kind"] if e["kind"] != "POI" else f"POI@{_stamp(e['left_time'])}"
            if e.get("picked_time") is not None:
                kind += f"@{_stamp(e['picked_time'])}"
            e["sid_key"] = f"{e['layer']}|{owners[owner]}|c{cycle}|{kind}"
        else:
            e["sid_key"] = f"{e['layer']}|{owners[e['owner']]}|c{e['cycle']}|{e['ev']}@{_stamp(e['time'])}"
    return owners


def trigger_records(save: Path, clock: Clock, owners: dict) -> list:
    """The sub trigger records as of the clock (PLAN_Y §10.8.2; compared by the check, not drawn yet): each is known
    from its lifecycle start (`known_k`); `created_k` = the candle it was created on (its trigger, or the parent
    cycle's lifecycle floor if later - PLAN_Y §10.4), compared from the lifecycle start on. `parent` = the H1 structure's label; `sid_key` holds lens + parent (structure, cycle) +
    trigger type + trigger candle + direction."""
    out = []
    for lens in ("confluence", "counter"):
        path = save / f"{PRE}_M15_{lens}_triggers.csv"
        if not path.exists():
            continue
        for r in pd.read_csv(path).itertuples():
            parent = f"H1 s{int(r.parent_sid)}"
            end = None if pd.isna(r.end_idx) else int(r.end_idx)
            out.append(dict(
                lens=lens, parent=parent, parent_cycle=int(r.parent_cycle_id), trigger_type=r.trigger_type,
                trigger_k=int(r.trigger_idx), dir=int(r.direction), sub=f"M15 sub {int(r.sub_id)}", seq=int(r.seq),
                known_k=int(r.start_idx), end_k=end, end_reason=None if pd.isna(r.end_reason) else r.end_reason,
                # the candle the record was created on (S1; a save from before it has no such column)
                created_k=int(r.created_idx) if hasattr(r, "created_idx") and not pd.isna(r.created_idx) else None,
                zero_length=bool(r.is_zero_length),
                sid_key=(f"rec|{lens}|{owners.get(parent, parent)}|c{int(r.parent_cycle_id)}|{r.trigger_type}"
                         f"@{_stamp(clock.m15_time(r.trigger_idx))}|{int(r.direction):+d}")))
    return sorted(out, key=lambda r: (r["known_k"], r["lens"], r["seq"]))


def build_tape(save: Path, m15_csv: Path, start_k: int | None):
    h1 = pd.read_csv(save / f"{RAW}_raw.csv")
    h1["time"] = pd.to_datetime(h1["time"], utc=True)
    m15 = pd.read_csv(m15_csv)
    m15["time"] = pd.to_datetime(m15["time"], utc=True)
    clock = Clock(h1, m15)

    # each M15 candle's hour (an index into the H1 frame) and whether it closes that hour
    hour_of = np.searchsorted(clock.h1_ns, m15["time"].dt.floor("h").to_numpy(dtype="datetime64[ns]"))
    assert (clock.h1_ns[hour_of] == m15["time"].dt.floor("h").to_numpy(dtype="datetime64[ns]")).all(), \
        "an M15 candle whose hour has no H1 candle"
    closes_hour = np.r_[hour_of[1:] != hour_of[:-1], True]
    # the H1 candles the engine read vs the M15 aggregation the forming candle is built from
    agg = m15.groupby(hour_of).agg(o=("o", "first"), h=("h", "max"), l=("l", "min"), c=("c", "last"))
    mism = int((np.abs(agg[["o", "h", "l", "c"]].to_numpy() - h1.loc[agg.index, ["o", "h", "l", "c"]].to_numpy())
                > 1e-9).any(axis=1).sum())

    seen_z, skipped, seen_e = {}, [], set()
    elements = []
    elements += kl_zones(pd.read_csv(save / f"{PRE}_kl_zones.csv"), "H1", clock, seen_z)
    elements += poi_zones(pd.read_csv(save / f"{PRE}_poi_zones.csv"), "H1", clock, seen_z, skipped)
    for lens in ("confluence", "counter"):
        elements += kl_zones(pd.read_csv(save / f"{PRE}_M15_{lens}_kl_zones.csv"), "M15", clock, seen_z)
        elements += poi_zones(pd.read_csv(save / f"{PRE}_M15_{lens}_poi_zones.csv"), "M15", clock, seen_z, skipped)
    mark_collapsed_pois(elements)
    # when each structure exists: an H1 structure from its first KL zone's confirmation; a sub from its lifecycle start
    exists = {}
    for r in pd.read_csv(save / f"{PRE}_kl_zones.csv").itertuples():
        m = _meta(r.meta)
        k0 = clock.h1_to_k(m["confirmed_idx"])
        exists[("H1", m["structure_id"])] = min(exists.get(("H1", m["structure_id"]), k0), k0)
    for lens in ("confluence", "counter"):
        for r in pd.read_csv(save / f"{PRE}_M15_{lens}_subs.csv").itertuples():
            exists[("M15", int(r.sub_id))] = int(r.start_idx)
    elements += events(pd.read_csv(save / f"{PRE}_structure_events.csv"), "H1", clock, seen_e, exists)
    for lens in ("confluence", "counter"):
        elements += events(pd.read_csv(save / f"{PRE}_M15_{lens}_structure_events.csv"), "M15", clock, seen_e, exists)
    for i, e in enumerate(elements):
        e["id"] = i
    lines = ms_lines(save, clock, exists, skipped)
    sub_first = {}
    for lens in ("confluence", "counter"):
        for r in pd.read_csv(save / f"{PRE}_M15_{lens}_subs.csv").itertuples():
            sub_first[f"M15 sub {int(r.sub_id)}"] = clock.m15_time(r.starting_idx)
    owners = stable_keys(elements, lines, sub_first)

    # the fills = the charts' colours; the border = the KL zones' line colour of the zone's SIDE, a POI's too (the user 2026-12-24)
    style = {}
    for kind in ("kl", "poi"):
        for side in ("buy", "sell"):
            s, kl = STYLE[f"zone.{kind}.{side}"], STYLE[f"zone.kl.{side}"]
            line = kl.get("confirm_line_rgb", kl["rgb"])
            style[f"{kind}.{side}"] = dict(active=f"rgba({s['rgb']}, {VIEW_STYLE['fill'][kind]})",
                                           ended=f"rgba({s['rgb']}, {VIEW_STYLE['fill_ended'][kind]})",
                                           line=f"rgba({line}, {VIEW_STYLE['border_live']})",
                                           line_ended=f"rgba({line}, {VIEW_STYLE['border_ended']})")

    first_known = min(e["known_k"] for e in elements)
    tape = dict(
        meta=dict(source=str(save.name), m15_csv=m15_csv.name, built_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                  n_m15=len(m15), n_h1=len(h1), h1_vs_m15_agg_mismatch=mism, skipped=skipped,
                  start_k=start_k if start_k is not None else max(first_known - 40, 0)),
        m15=[[_epoch(t), o, h, l, c] for t, o, h, l, c in m15[["time", "o", "h", "l", "c"]].itertuples(index=False)],
        h1=[[_epoch(t), o, h, l, c] for t, o, h, l, c in h1[["time", "o", "h", "l", "c"]].itertuples(index=False)],
        hour_of=hour_of.tolist(), closes_hour=closes_hour.astype(int).tolist(),
        elements=elements, ms=lines, records=trigger_records(save, clock, owners), roles=ROLES, style=style,
        view_style=VIEW_STYLE,
    )
    return tape


def _inline_json(obj) -> str:
    """JSON safe inside a <script>: every '<', '>' and '&' as a \\u escape, so no string (a user's note) can close the
    script element or open an HTML comment inside it ('</script>', '<!--<script>')."""
    return (json.dumps(obj, separators=(",", ":"))
            .replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026"))


def page_html(tape: dict, ctx: dict | None = None) -> str:
    """The self-contained page: the library, the tape and the context (stage 1b: the scenario, the feedback, the mode
    — PLAN_Y §7.2; None = the plain replay, read-only) substituted in ONE pass, so inserted text is never re-scanned."""
    page = (HERE / "viewer_template.html").read_text(encoding="utf-8")
    parts = {"/*__LWC__*/": (HERE / "vendor" / "lightweight-charts.standalone.production.js").read_text(encoding="utf-8"),
             "/*__TAPE__*/null": _inline_json(tape),
             "/*__CTX__*/null": _inline_json(ctx)}
    for key in parts:
        assert page.count(key) == 1, f"viewer_template.html must hold {key} exactly once"
    return re.sub("|".join(re.escape(key) for key in parts), lambda m: parts[m.group(0)], page)


def write_html(tape: dict, out: Path, ctx: dict | None = None):
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page_html(tape, ctx), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--save", required=True, type=Path)
    ap.add_argument("--m15", required=True, type=Path)
    ap.add_argument("--out", type=Path, default=Path("artifacts/replay/replay_S_X1.html"))
    ap.add_argument("--start-k", type=int, default=None)
    a = ap.parse_args()
    tape = build_tape(a.save, a.m15, a.start_k)
    write_html(tape, a.out)
    z = [e for e in tape["elements"] if e["type"] == "zone"]
    ev = [e for e in tape["elements"] if e["type"] == "event"]
    print(f"[tape] {tape['meta']['n_m15']} M15 / {tape['meta']['n_h1']} H1 candles; {len(z)} zones "
          f"(H1 {sum(e['layer'] == 'H1' for e in z)}, M15 {sum(e['layer'] == 'M15' for e in z)}; collapsed {sum(e['collapsed'] for e in z)}), {len(ev)} events, "
          f"{len(tape['ms'])} market-structure lines; "
          f"H1 vs the M15 aggregation: {tape['meta']['h1_vs_m15_agg_mismatch']} candles differ; "
          f"not drawn: {len(tape['meta']['skipped'])}")
    for s in tape["meta"]["skipped"]:
        print(f"[tape]   not drawn: {s}")
    print(f"[tape] -> {a.out} ({a.out.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
