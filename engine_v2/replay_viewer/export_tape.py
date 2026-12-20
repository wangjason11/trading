"""PLAN_Y stage 1 — the replay viewer PROTOTYPE: build the as-of tape from a SAVE and write a self-contained replay
HTML (the vendored Lightweight Charts library + the viewer page + the tape, inlined so it opens from disk).

The tape (PLAN_Y §2, §4): the clock = the M15 frame (step k = "M15 candle k has CLOSED"); every element carries the
clock step it became known (`known_k`) and its later state changes (bound steps, active / inactive stretches, its end).
Recorded moments taken as given here (stage 2 verifies them against cut-off re-runs):
  * KL zone: known at `meta["confirmed_idx"]`; bounds per `bounds_steps` (an expansion is known at its `expanded_idx`,
    never before the confirmation); ends at `end_idx`; an empty `activation_history` (confirmed and ended on one
    candle) -> not drawn;
  * POI: known at `confirmed_idx` (None -> never confirmed -> not drawn); `activation_history` = active / inactive;
  * event (CTS_ESTABLISHED / CTS_CONFIRMED / BOS_CONFIRMED / REVERSAL_CANDIDATE): happened at its `ev.idx` (= the
    moment), KNOWN no earlier than its structure exists — an H1 structure from its first KL zone's confirmation (a
    post-reversal structure's earlier history is built at the reversal), a sub from its lifecycle start (`start_idx`;
    its history from `starting_idx` is built when the sub starts). Such an event is drawn at its own candle once known.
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

import numpy as np
import pandas as pd

from engine_v2.charting.style_registry import STYLE

HERE = Path(__file__).resolve().parent
RAW = "NZD_USD_H1_2025-11-15_2026-01-20"
PRE = RAW + "_sd-1_eps0p0001_rk2-5"
EVENT_TYPES = {"CTS_ESTABLISHED": "CTS est", "CTS_CONFIRMED": "CTS conf", "BOS_CONFIRMED": "BOS",
               "REVERSAL_CANDIDATE": "Rev cand"}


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


def _zone(layer, owner, kind, side, known_k, end_k, end_reason, left_time, steps, active, hover):
    return dict(type="zone", layer=layer, owner=owner, kind=kind, side=side, known_k=known_k, end_k=end_k,
                end_reason=end_reason, left_time=left_time, steps=steps, active=active, hover=hover,
                label=f"{owner} {kind}")


def kl_zones(df: pd.DataFrame, layer: str, clock: Clock, seen: dict, skipped: list):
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
        if not m.get("activation_history"):
            skipped.append(f"{owner} {r.source_kind} (confirmed and ended on one candle: never active)")
            seen[key] = dict(hover=dict(lenses=""))  # the other lens's copy is the same zone
            continue
        known = to_k(m["confirmed_idx"])
        end = to_k(m.get("end_idx"))
        steps = []
        for s in m["bounds_steps"]:
            src_idx = s.get("expanded_idx", s.get("base_idx"))
            kf = known if "expanded_idx" not in s else max(known, to_k(s["expanded_idx"]))
            steps.append([kf, to_t(src_idx), s["top"], s["bottom"], s["event"]])
        hover = dict(lenses=m.get("structure_path_id", "H1.main").split(".")[-1], base_pattern=m.get("base_pattern"),
                     started_by=m.get("started_by"), struct_dir="buy" if m.get("struct_direction") == 1 else "sell")
        z = _zone(layer, owner, r.source_kind, r.side, known, end, m.get("end_reason"), to_t(m["bounds_steps"][0]["base_idx"]),
                  steps, _stretches(m["activation_history"], to_k, known, end), hover)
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
        key = (owner, "POI", int(r.ic_idx))
        if key in seen:
            seen[key]["hover"]["lenses"] += f" + {m.get('structure_path_id', '').split('.')[-1]}"
            continue
        if m.get("confirmed_idx") is None:
            skipped.append(f"{owner} POI (IC {int(r.ic_idx)}: never confirmed)")
            seen[key] = dict(hover=dict(lenses=""))  # the other lens's copy is the same zone
            continue
        known = to_k(m["confirmed_idx"])
        end = to_k(m.get("end_idx"))
        hover = dict(lenses=m.get("structure_path_id", "H1.main").split(".")[-1], ip_rank=m.get("ip_rank"),
                     ic_band=m.get("ic_zone_band"), struct_dir="buy" if m.get("struct_direction") == 1 else "sell")
        z = _zone(layer, owner, "POI", r.side, known, end, m.get("end_reason"), to_t(r.ic_idx),
                  [[known, to_t(r.ic_idx), float(r.top), float(r.bottom), "INIT"]],
                  _stretches(m.get("activation_history", []), to_k, known, end), hover)
        seen[key] = z
        out.append(z)
    return out


def events(df: pd.DataFrame, layer: str, clock: Clock, seen: set, exists: dict):
    to_k = clock.h1_to_k if layer == "H1" else clock.m15_k
    to_t = clock.h1_time if layer == "H1" else clock.m15_time
    out = []
    for r in df[df["type"].isin(EVENT_TYPES)].itertuples():
        m = _meta(r.meta)
        owner = (f"H1 s{m['structure_id']}" if layer == "H1" else f"M15 sub {m['sub_id']}")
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
    return out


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
    elements += kl_zones(pd.read_csv(save / f"{PRE}_kl_zones.csv"), "H1", clock, seen_z, skipped)
    elements += poi_zones(pd.read_csv(save / f"{PRE}_poi_zones.csv"), "H1", clock, seen_z, skipped)
    for lens in ("confluence", "counter"):
        elements += kl_zones(pd.read_csv(save / f"{PRE}_M15_{lens}_kl_zones.csv"), "M15", clock, seen_z, skipped)
        elements += poi_zones(pd.read_csv(save / f"{PRE}_M15_{lens}_poi_zones.csv"), "M15", clock, seen_z, skipped)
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

    def rgba(key, opacity_key):
        s = STYLE[key]
        return f"rgba({s['rgb']}, {s[opacity_key]})"

    style = {f"{kind}.{side}": dict(active=rgba(f"zone.{kind}.{side}", "fill_opacity_active"),
                                    inactive=rgba(f"zone.{kind}.{side}", "fill_opacity_inactive"),
                                    line=f"rgba({STYLE[f'zone.{kind}.{side}'].get('confirm_line_rgb', STYLE[f'zone.{kind}.{side}']['rgb'])}, 0.9)")
             for kind in ("kl", "poi") for side in ("buy", "sell")}

    first_known = min(e["known_k"] for e in elements)
    tape = dict(
        meta=dict(source=str(save.name), m15_csv=m15_csv.name, built_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                  n_m15=len(m15), n_h1=len(h1), h1_vs_m15_agg_mismatch=mism, skipped=skipped,
                  start_k=start_k if start_k is not None else max(first_known - 40, 0)),
        m15=[[_epoch(t), o, h, l, c] for t, o, h, l, c in m15[["time", "o", "h", "l", "c"]].itertuples(index=False)],
        h1=[[_epoch(t), o, h, l, c] for t, o, h, l, c in h1[["time", "o", "h", "l", "c"]].itertuples(index=False)],
        hour_of=hour_of.tolist(), closes_hour=closes_hour.astype(int).tolist(),
        elements=elements, style=style,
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
          f"(H1 {sum(e['layer'] == 'H1' for e in z)}, M15 {sum(e['layer'] == 'M15' for e in z)}), {len(ev)} events; "
          f"H1 vs the M15 aggregation: {tape['meta']['h1_vs_m15_agg_mismatch']} candles differ; "
          f"not drawn: {len(tape['meta']['skipped'])}")
    for s in tape["meta"]["skipped"]:
        print(f"[tape]   not drawn: {s}")
    print(f"[tape] -> {a.out} ({a.out.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
