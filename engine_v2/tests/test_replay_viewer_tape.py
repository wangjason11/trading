"""PLAN_Y stage 1c — the replay tape: the market-structure lines, the zones' known steps, collapsed zones, and the page's
boxes / speeds against the scenario defaults (PLAN_Y §9.2–§9.7).

The drawing itself is checked in headless Chrome by `plans/plan_y_inputs/e2e_ms_lines_check.mjs`; these pin the Python side.
"""
from __future__ import annotations

import importlib.util
import re
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from engine_v2.replay_viewer import scenario as sc
from engine_v2.replay_viewer import serve
from engine_v2.replay_viewer import export_tape as xt
from engine_v2.replay_viewer.export_tape import Clock, build_tape, mark_collapsed_pois, ms_line

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def tape():
    d = serve.DEFAULT_REPLAY_TAPE
    return build_tape(Path(d["save"]), Path(d["m15"]), None)


def _zones(tape):
    return [e for e in tape["elements"] if e["type"] == "zone"]


# ------------------------------------------------------------------ the lines on the reference save, against a second computation
def _path(s, kk, view, tape):
    """The page's `msPath` + `segFull` in Python: the corners as of clock step kk."""
    if s["known_k"] > kk:
        return None
    ended = s["end_k"] is not None and s["end_k"] <= kk
    K, v = s["end_k"] if ended else kk, []
    at = lambda a, kind, c, lock: v.append([kind, c, a[1] if view == "H1" else a[2], a[3], lock])
    for i, c in enumerate(s["cycles"]):
        if c["bos"][0] > K:
            break
        at(c["bos"], "BOS", c["c"], True)
        lock = c["conf"] is not None and c["conf"][0] <= K
        at(c["conf"] if lock else [a for a in c["cts"] if a[0] <= K][-1], "CTS", c["c"], lock)
        nxt = s["cycles"][i + 1] if i + 1 < len(s["cycles"]) else None
        if lock and not (nxt and nxt["bos"][0] <= K):
            at([a for a in c["cand"] if a[0] <= K][-1], "pb", c["c"], False)
    now = tape["h1"][tape["hour_of"][kk]][0] if view == "H1" else tape["m15"][kk][0]
    if not ended and v[-1][2] != now:
        v.append(["now", None, now, tape["m15"][kk][4], False])
    return dict(ended=ended, v=v, full=[a[0] == "BOS" or (a[4] and b[4]) for a, b in zip(v, v[1:])])


def test_the_lines_equal_a_brute_force_computation_as_of_each_step(tape, monkeypatch):
    monkeypatch.chdir(ROOT)
    spec = importlib.util.spec_from_file_location("ms_lines_expected", "engine_v2/plans/plan_y_inputs/ms_lines_expected.py")
    exp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(exp)
    lines = {s["owner"]: s for s in tape["ms"]}
    assert set(lines) == {s[0] for s in exp.structures} and len(lines) == 11
    n = 0
    for owner, layer, evs, known, end in exp.structures:
        s = lines[owner]
        steps = {a[0] + d for c in s["cycles"] for a in [c["bos"], *c["cts"], *([c["conf"]] if c["conf"] else [])] for d in (-1, 0)}
        steps |= {known - 1, known, len(tape["m15"]) - 1} | ({end - 1, end} if end is not None else set())
        for k in sorted(x for x in steps if 0 <= x < len(tape["m15"])):
            for view in ("M15", "H1"):
                want, got = exp.line(owner, layer, evs, known, end, k, view), _path(s, k, view, tape)
                assert (want is None) == (got is None), (owner, k, view)
                if want:
                    assert {f: want[f] for f in got} == got, (owner, k, view)
                    n += 1
    assert n > 500


def test_a_line_carries_its_role_never_its_timeframe_as_its_size(tape):
    assert {(s["layer"], s["role"]) for s in tape["ms"]} == {("H1", "parent"), ("M15", "sub")}
    v = tape["view_style"]                                         # the user's values (PLAN_Y §8.2)
    assert v == dict(parent=dict(line=5, dot=5, border=4), sub=dict(line=2, dot=2, border=1), light=0.3, up="0,105,92", down="183,28,28",
                     fill=dict(kl=0.5, poi=1.0), fill_ended=dict(kl=0.15, poi=0.3), border_live=0.9, border_ended=0.35)
    st = tape["style"]                                             # one border colour per SIDE, a POI's too
    assert st["poi.buy"]["line"] == st["kl.buy"]["line"] != st["kl.sell"]["line"] == st["poi.sell"]["line"]
    alpha = lambda c: float(c.rstrip(")").split(",")[-1])
    for z in st.values():                                          # an ended zone: the same colours, lighter
        assert z["line_ended"].rsplit(",", 1)[0] == z["line"].rsplit(",", 1)[0] and alpha(z["line_ended"]) < alpha(z["line"])
        assert z["ended"].rsplit(",", 1)[0] == z["active"].rsplit(",", 1)[0] and alpha(z["ended"]) < alpha(z["active"])


# ------------------------------------------------------------------ one structure's points, on small frames
def _clock(m15_h, m15_l, start="2026-01-05 00:00"):
    t = pd.date_range(start, periods=len(m15_h), freq="15min", tz="UTC")
    m = pd.DataFrame(dict(time=t, o=1.0, h=m15_h, l=m15_l, c=1.0))
    g = m.groupby(m["time"].dt.floor("h"))
    h1 = g.agg(o=("o", "first"), h=("h", "max"), l=("l", "min"), c=("c", "last")).reset_index()
    return Clock(h1, m)


def _ev(type_, idx, price, cycle=0, **meta):
    return SimpleNamespace(type=type_, idx=idx, price=price, meta=dict(dict(struct_direction=1, cycle_id=cycle, confirmed_at=idx), **meta))


def _sub(evs, lows, highs=None, end_k=None):
    return ms_line(evs, "M15", "M15 sub 9", _clock(highs or [2.0] * len(lows), lows), 0, end_k)["cycles"]


OPEN = [_ev("BOS_CONFIRMED", 2, 0.5, bos_anchor_idx=0, source="x"), _ev("CTS_ESTABLISHED", 2, 2.0, cts_anchor_idx=2, via="p")]
CONF = _ev("CTS_CONFIRMED", 5, 2.0, cts_anchor_idx=3, via="p", confirmation_method="pullback")


def _cand(cycles):
    return [(a[0], a[3]) for a in cycles[0]["cand"]]


def test_the_next_bos_candidate_is_the_furthest_pullback_since_the_confirmation():
    #        0    1    2    3    4    5    6    7    8    9    10   11
    lows = [0.5, 1.0, 1.0, 1.0, 0.6, 0.9, 0.95, 0.8, 0.8, 0.85, 0.7, 0.9]
    # from the confirming candle itself (5), not the deeper low before it (4); a tie (8) keeps the first; never steps back
    assert _cand(_sub(OPEN + [CONF], lows)) == [(5, 0.9), (7, 0.8), (10, 0.7)]
    # up to the next BOS's moment, that candle not included
    nxt = [_ev("BOS_CONFIRMED", 10, 0.8, 1, bos_anchor_idx=7, source="x"), _ev("CTS_ESTABLISHED", 10, 2.1, 1, cts_anchor_idx=10, via="p")]
    assert _cand(_sub(OPEN + [CONF] + nxt, lows)) == [(5, 0.9), (7, 0.8)]
    # up to the structure's end
    assert _cand(_sub(OPEN + [CONF], lows, end_k=9)) == [(5, 0.9), (7, 0.8)]


def test_a_cts_never_confirmed_has_no_candidate():
    c = _sub(OPEN + [_ev("CTS_UPDATED", 4, 2.2, cts_anchor_idx=4, via="replay_raw")], [1.0] * 8)[0]
    assert c["conf"] is None and c["cand"] == [] and [(a[0], a[3], a[4]) for a in c["cts"]] == [(2, 2.0, "established: p"), (4, 2.2, "updated")]


def test_a_down_structure_mirrors():
    down = [_ev(e.type, e.idx, e.price, **dict(e.meta, struct_direction=-1)) for e in
            [SimpleNamespace(type=x.type, idx=x.idx, price=x.price, meta={k: v for k, v in x.meta.items() if k != "cycle_id"}) for x in OPEN + [CONF]]]
    highs = [1.0, 1.0, 1.0, 1.0, 1.9, 1.2, 1.3, 1.3, 1.1, 1.5]
    assert _cand(_sub(down, [0.5] * 10, highs)) == [(5, 1.2), (6, 1.3), (9, 1.5)]


def test_an_h1_anchor_sits_on_the_hours_extreme_candle_the_last_on_a_tie_and_is_known_at_the_hours_close():
    highs = [1.0, 1.4, 1.4, 1.1] + [2.0, 1.9, 2.0, 1.8] + [1.5] * 4
    lows = [0.6, 0.5, 0.7, 0.5] + [0.9] * 4 + [0.8, 0.7, 0.75, 0.9]
    evs = [_ev("BOS_CONFIRMED", 1, 0.5, bos_anchor_idx=0, source="x"), _ev("CTS_ESTABLISHED", 1, 2.0, cts_anchor_idx=1, via="p"),
           _ev("CTS_CONFIRMED", 2, 2.0, cts_anchor_idx=1, via="p", confirmation_method="pullback")]
    clock = _clock(highs, lows)
    c = ms_line(evs, "H1", "H1 s0", clock, 0, None)["cycles"][0]
    at = lambda a: (a[0], (a[1] - clock.h1_time(0)) // 3600, (a[2] - clock.m15_time(0)) // 900)      # known step, H1 bar, M15 bar
    assert at(c["bos"]) == (7, 0, 3)            # the low 0.5 twice (1, 3) -> the last
    assert at(c["conf"]) == (11, 1, 6)          # the high 2.0 twice (4, 6) -> the last; known when hour 2 closes
    assert at(c["cand"][0]) == (11, 2, 9)       # hour 2's low


# ------------------------------------------------------------------ the zones: known from the first activation, collapsed ones kept
def test_a_zone_is_known_from_the_first_step_it_is_active(tape):
    for z in _zones(tape):
        assert z["steps"][0][0] == z["known_k"], z["label"]
        if not z["collapsed"]:
            assert z["active"][0][0] == z["known_k"], z["label"]
        assert "confirmed_idx" not in z["hover"], z["label"]        # a POI's is its LAST activation: a look-ahead
    known = {z["label"]: z["known_k"] for z in _zones(tape) if z["kind"] == "POI"}
    # the four POIs that switched off and on again: known at their FIRST activation (PLAN_Y §8.3)
    assert {o: known[f"{o} POI"] for o in ("H1 s1 c2", "M15 sub 0 c4", "M15 sub 1 c2", "M15 sub 4 c0")} == {
        "H1 s1 c2": 3611, "M15 sub 0 c4": 1793, "M15 sub 1 c2": 1940, "M15 sub 4 c0": 3283}


def test_collapsed_zones_are_on_the_tape_flagged(tape):
    gone = [z for z in _zones(tape) if z["collapsed"]]
    assert len(gone) == 12 and all(z["active"] == [] and z["known_k"] == z["end_k"] for z in gone)
    assert all(z["active"] for z in _zones(tape) if not z["collapsed"])
    assert [s.split(" (")[0] for s in tape["meta"]["skipped"]] == ["M15 sub 0 c0 POI", "M15 sub 1 c1 POI"]      # never active at all


def test_a_poi_is_collapsed_with_its_cycles_bos_zone_only():
    z = lambda owner, kind, collapsed=False: dict(owner=owner, kind=kind, collapsed=collapsed)
    zones = [z("a c0", "BOS", True), z("a c0", "POI"), z("a c1", "BOS"), z("a c1", "CTS", True), z("a c1", "POI"), z("b c0", "POI")]
    mark_collapsed_pois(zones)
    assert [x["collapsed"] for x in zones] == [True, True, False, True, False, False]


# ------------------------------------------------------------------ the page against the scenario's defaults
def test_the_pages_boxes_and_speeds_are_the_scenarios():
    html = (ROOT / "engine_v2/replay_viewer/viewer_template.html").read_text(encoding="utf-8")
    box = dict(re.findall(r"(\w+): \"(t\w+)\"", re.search(r"const LAYER_BOX = \{(.*?)\};", html, re.S).group(1)))
    checked = {i: bool(c) for i, c in re.findall(r'<input type="checkbox" id="(\w+)"( checked)?>', html)}
    assert {layer: checked[i] for layer, i in box.items()} == sc.VIEW_DEFAULTS["layers"]
    zone_boxes = {a: on for a, on in sc.VIEW_DEFAULTS["layers"].items() if a.endswith(("_parent", "_sub"))}      # PLAN_Y §9.4b
    assert zone_boxes == dict(CTS_parent=True, CTS_sub=False, ended_parent=False, ended_sub=False, collapsed_parent=False,
                              collapsed_sub=False)
    speeds = re.search(r'<select id="speed".*?</select>', html, re.S).group(0)
    assert tuple(float(x) for x in re.findall(r"<option[^>]*>([\d.]+)</option>", speeds)) == sc.SPEEDS
    assert float(re.search(r"<option selected>([\d.]+)</option>", speeds).group(1)) == sc.VIEW_DEFAULTS["speed"] == 16


# ------------------------------------------------------------------ stable keys + the trigger records (PLAN_Y §10.8.2, S0)
def test_every_element_and_line_has_a_unique_stable_key_that_names_no_run_numbering(tape):
    keys = [e["sid_key"] for e in tape["elements"]] + [s["sid_key"] for s in tape["ms"]] + [r["sid_key"] for r in tape["records"]]
    assert len(keys) == len(set(keys)), sorted(k for k in set(keys) if keys.count(k) > 1)
    import re
    assert not [k for k in keys if re.search(r"sub \d|\bs\d", k)], "a key holds a structure / sub number of this run"
    by_label = {e["label"]: e["sid_key"] for e in tape["elements"]}
    assert by_label["H1 s0 c0 BOS"] == "H1|main:+1@2025-11-20T22:00|c0|BOS"
    assert by_label["M15 sub 0 c1 POI"].startswith("M15|sub:+1@2025-11-21T15:30|c1|POI@")


def test_the_trigger_records_are_the_save_s_rows_known_from_their_lifecycle_start(tape):
    d = serve.DEFAULT_REPLAY_TAPE
    from engine_v2.replay_viewer.export_tape import PRE
    import pandas as pd
    rows = pd.concat([pd.read_csv(Path(d["save"]) / f"{PRE}_M15_{lens}_triggers.csv") for lens in ("confluence", "counter")])
    assert len(tape["records"]) == len(rows) > 0
    assert sorted(r["known_k"] for r in tape["records"]) == sorted(int(x) for x in rows["start_idx"])
    first = next(r for r in tape["records"] if r["trigger_type"] == "first_confluence" and r["sub"] == "M15 sub 0")
    assert (first["trigger_k"], first["known_k"], first["end_k"], first["end_reason"]) == (463, 1020, 1940, "reversal")
    assert first["sid_key"] == "rec|confluence|main:+1@2025-11-20T22:00|c0|first_confluence@2025-11-21T17:45|+1"
    lines = {s["owner"] for s in tape["ms"]}
    assert all(r["sub"] in lines and r["parent"] in lines for r in tape["records"])


def test_the_default_tapes_records_have_no_creation_step_its_save_is_from_before_s1(tape):
    assert {r["created_k"] for r in tape["records"]} == {None}


def test_a_sub_with_a_record_but_no_structure_event_yet_has_no_line_and_is_listed(tape, tmp_path):
    """A run cut on the candle a sub is created on: the sub has its record, its probe ran to the last candle, no CTS
    yet — so no event, no zone, and no line can be drawn. The lines are still built; the sub is named in the skipped
    list, once though it sits on both lenses' tables (2026-12-25)."""
    from engine_v2.replay_viewer import export_tape as xt
    d = serve.DEFAULT_REPLAY_TAPE
    save = Path(d["save"])
    h1, m15 = pd.read_csv(save / f"{xt.RAW}_raw.csv"), pd.read_csv(d["m15"])
    h1["time"], m15["time"] = pd.to_datetime(h1["time"], utc=True), pd.to_datetime(m15["time"], utc=True)
    clock = Clock(h1, m15)
    exists = {("H1", int(s["owner"].split("s")[-1])): s["known_k"] for s in tape["ms"] if s["layer"] == "H1"}
    last = max(int(s["owner"].split()[-1]) for s in tape["ms"] if s["layer"] == "M15")
    on = 0
    for f in save.glob(f"{xt.PRE}*_structure_events.csv"):
        rows = pd.read_csv(f)
        if "_M15_" in f.name:
            rows = rows[[xt._meta(m)["sub_id"] != last for m in rows["meta"]]]
        rows.to_csv(tmp_path / f.name, index=False)
    for lens in ("confluence", "counter"):
        subs = pd.read_csv(save / f"{xt.PRE}_M15_{lens}_subs.csv")
        subs.to_csv(tmp_path / f"{xt.PRE}_M15_{lens}_subs.csv", index=False)
        on += int((subs["sub_id"] == last).any())
        exists.update({("M15", int(r.sub_id)): int(r.start_idx) for r in subs.itertuples()})
    skipped = []
    lines = xt.ms_lines(tmp_path, clock, exists, skipped)
    assert on == 2, "the fixture's last sub is no longer on both lenses: pick another"
    assert skipped == [f"M15 sub {last} line (no structure event yet)"]
    strip = lambda ls: [{k: v for k, v in s.items() if k != "sid_key"} for s in ls]
    assert strip(lines) == strip([s for s in tape["ms"] if s["owner"] != f"M15 sub {last}"])


# ------------------------------------------------------------------ one zone per POI pick (PLAN_Y stage 2 S3)
def _poi_rows(rows):
    meta = lambda picked, end, reason, on: repr(dict(
        sub_id=9, cycle_id=1, struct_direction=1, structure_path_id="M15.confluence", ip_rank=None, ic_zone_band="61.8-80",
        end_idx=end, end_reason=reason, activation_history=[dict(idx=on, active=True, reason="initial")],
        **({} if picked is None else dict(picked_idx=picked))))
    return pd.DataFrame([dict(ic_idx=ic, side="buy", top=1.5, bottom=1.4, meta=meta(picked, end, reason, on))
                         for ic, picked, end, reason, on in rows])


def test_each_pick_of_a_cycle_is_its_own_zone_keyed_by_the_candle_it_was_picked():
    """A cycle picks candle 4, then 5, then 4 again: three zones, the two on candle 4 told apart by `picked_idx`; the
    other lens's copy of a pick is the same zone."""
    clock = _clock([2.0] * 16, [1.0] * 16)
    rows = _poi_rows([(4, 6, 8, "repicked", 6), (5, 8, 10, "repicked", 8), (4, 10, None, None, 10)])
    seen, skipped = {}, []
    zones = xt.poi_zones(rows, "M15", clock, seen, skipped)
    assert [(z["left_time"], z["picked_time"], z["known_k"], z["end_k"]) for z in zones] == [
        (clock.m15_time(4), clock.m15_time(6), 6, 8), (clock.m15_time(5), clock.m15_time(8), 8, 10),
        (clock.m15_time(4), clock.m15_time(10), 10, None)]
    assert xt.poi_zones(rows, "M15", clock, seen, skipped) == [] and skipped == []           # the other lens: no new zone
    for z in zones:
        z.update(type="zone")
    line = dict(layer="M15", owner="M15 sub 9", sd=1, cycles=[])
    xt.stable_keys(zones, [line], {"M15 sub 9": clock.m15_time(2)})
    assert [z["sid_key"] for z in zones] == [
        "M15|sub:+1@2026-01-05T00:30|c1|POI@2026-01-05T01:00@2026-01-05T01:30",
        "M15|sub:+1@2026-01-05T00:30|c1|POI@2026-01-05T01:15@2026-01-05T02:00",
        "M15|sub:+1@2026-01-05T00:30|c1|POI@2026-01-05T01:00@2026-01-05T02:30"]


def test_a_poi_of_a_save_without_picked_idx_keeps_its_old_key():
    clock = _clock([2.0] * 16, [1.0] * 16)
    zones = xt.poi_zones(_poi_rows([(4, None, None, None, 6)]), "M15", clock, {}, [])
    assert zones[0]["picked_time"] is None
    zones[0].update(type="zone")
    xt.stable_keys(zones, [dict(layer="M15", owner="M15 sub 9", sd=1, cycles=[])], {"M15 sub 9": clock.m15_time(2)})
    assert zones[0]["sid_key"] == "M15|sub:+1@2026-01-05T00:30|c1|POI@2026-01-05T01:00"


# --- PLAN_Y stage 2 S8: a reversal watch on the tape - one mark per watch, its outcome from the deciding candle -----

def _event_rows(rows):
    return pd.DataFrame([dict(idx=i, category="STRUCTURE", type=t, price=p, meta=repr(dict(dict(structure_id=0, sub_id=4, struct_direction=1), **m)))
                         for t, i, p, m in rows])


def _watch_marks(rows, layer="M15", floor=0):
    clock = _clock([2.0] * 40, [1.0] * 40)
    out = xt.events(_event_rows(rows), layer, clock, set(), {(layer, 0 if layer == "H1" else 4): floor})
    return [(e["ev"], e["moment_k"], e["known_k"], e["price"], e.get("end_k"), e.get("outcome"), e.get("outcome_pattern")) for e in out]


_SET = [   # one set: the watch of 10 fails on 12 (its lock released), the watch of 11 reverses on 14, the watch of 13 is closed by it
    ("REVERSAL_WATCH_START", 10, 1.50, dict(pattern_anchor_idx=10, bos_frozen=1.50, set_start_idx=10, expires_idx=15)),
    ("REVERSAL_WATCH_START", 11, 1.48, dict(pattern_anchor_idx=11, bos_frozen=1.48, set_start_idx=10, expires_idx=16)),
    ("REVERSAL_WATCH_END", 12, 1.50, dict(pattern_anchor_idx=10, bos_frozen=1.50, set_start_idx=10, outcome="failed")),
    ("REVERSAL_WATCH_START", 13, 1.47, dict(pattern_anchor_idx=13, bos_frozen=1.47, set_start_idx=10, expires_idx=18)),
    ("REVERSAL_CANDIDATE", 11, 1.48, dict(pattern_anchor_idx=11, apply_idx=14, pattern="one_maru_opposite", set_start_idx=10)),
    ("REVERSAL_WATCH_END", 14, 1.48, dict(pattern_anchor_idx=11, bos_frozen=1.48, set_start_idx=10, outcome="reversed")),
    ("REVERSAL_WATCH_END", 14, 1.47, dict(pattern_anchor_idx=13, bos_frozen=1.47, set_start_idx=10, outcome="closed")),
]


def test_each_watch_is_one_mark_known_on_its_own_candle_with_the_candle_that_decided_it():
    """The mark is the WATCH's (the candle that closed beyond the edge, its lock as the price); what decided it sits in
    `end_k` / `outcome` - the deciding candle - and the winner's pattern only on the winner. The candidate (written on
    the deciding candle, `idx` = the first candle) is no mark: read as one it would say on candle 11 what is known on 14."""
    assert _watch_marks(_SET) == [
        ("REVERSAL_WATCH_START", 10, 10, 1.50, 12, "failed", None),
        ("REVERSAL_WATCH_START", 11, 11, 1.48, 14, "reversed", "one_maru_opposite"),
        ("REVERSAL_WATCH_START", 13, 13, 1.47, 14, "closed", None),
    ]


def test_a_watchs_outcome_is_its_own_structures_and_its_label_names_the_watch():
    """The S8 landing review: two subs with a watch on the SAME candle index - each mark takes the outcome of its own
    structure's watch (the lookup is (owner, first candle), never the first candle alone); the mark's label is
    `<owner> reversal watch`."""
    other = dict(sub_id=7)
    rows = [("REVERSAL_WATCH_START", 10, 1.50, dict(pattern_anchor_idx=10, bos_frozen=1.50, set_start_idx=10)),
            ("REVERSAL_WATCH_START", 10, 1.30, dict(other, pattern_anchor_idx=10, bos_frozen=1.30, set_start_idx=10)),
            ("REVERSAL_WATCH_END", 11, 1.50, dict(pattern_anchor_idx=10, bos_frozen=1.50, set_start_idx=10, outcome="failed")),
            ("REVERSAL_CANDIDATE", 10, 1.30, dict(other, pattern_anchor_idx=10, apply_idx=13, pattern="continuous", set_start_idx=10)),
            ("REVERSAL_WATCH_END", 13, 1.30, dict(other, pattern_anchor_idx=10, bos_frozen=1.30, set_start_idx=10, outcome="reversed"))]
    clock = _clock([2.0] * 40, [1.0] * 40)
    out = xt.events(_event_rows(rows), "M15", clock, set(), {("M15", 4): 0, ("M15", 7): 0})
    assert [(e["owner"], e["label"], e["price"], e["end_k"], e["outcome"], e["outcome_pattern"]) for e in out] == [
        ("M15 sub 4", "M15 sub 4 reversal watch", 1.50, 11, "failed", None),
        ("M15 sub 7", "M15 sub 7 reversal watch", 1.30, 13, "reversed", "continuous")]


def test_a_watch_still_open_at_the_runs_last_candle_has_no_outcome():
    assert _watch_marks(_SET[:2]) == [("REVERSAL_WATCH_START", 10, 10, 1.50, None, None, None),
                                      ("REVERSAL_WATCH_START", 11, 11, 1.48, None, None, None)]


def test_an_h1_watch_is_known_and_decided_at_its_hours_close():
    rows = [("REVERSAL_WATCH_START", 2, 1.5, dict(pattern_anchor_idx=2, set_start_idx=2)),
            ("REVERSAL_WATCH_END", 4, 1.5, dict(pattern_anchor_idx=2, set_start_idx=2, outcome="superseded"))]
    assert _watch_marks(rows, "H1") == [("REVERSAL_WATCH_START", 11, 11, 1.5, 19, "superseded", None)]   # hour 2 closes at step 11, hour 4 at 19


def test_a_save_from_before_the_watch_sets_keeps_its_candidate_mark():
    """Before S8 a watch row was written on every close beyond the edge (no `set_start_idx`, no outcome) and the mark
    was the reversal candidate, stamped on the watch's first candle - what the casebook's stage 2 cases show."""
    rows = [("REVERSAL_WATCH_START", 10, 1.50, dict(pattern_anchor_idx=10, bos_frozen=1.50, expires_idx=15)),
            ("REVERSAL_WATCH_START", 20, 1.40, dict(pattern_anchor_idx=20, bos_frozen=1.40, expires_idx=25)),
            ("REVERSAL_CANDIDATE", 20, 1.40, dict(pattern_anchor_idx=20, apply_idx=23, pattern="continuous"))]
    assert _watch_marks(rows) == [("REVERSAL_CANDIDATE", 20, 20, 1.40, None, None, None)]


def test_the_default_tape_is_a_save_from_before_the_watch_sets(tape):
    marks = {e["ev"] for e in tape["elements"] if e["type"] == "event" and e["text"] == "Rev watch"}
    assert marks == {"REVERSAL_CANDIDATE"}


def test_the_page_draws_a_watchs_outcome_only_from_the_candle_that_decided_it():
    """The template's rule, by its text: the outcome label, the lighter dot and the hover's outcome line all hang on
    `watchDone(e, k)` = the clock has reached `end_k`."""
    page = (Path(xt.__file__).parent / "viewer_template.html").read_text(encoding="utf-8")
    assert "const watchDone = (e, k) => e.end_k !== null && e.end_k !== undefined && e.end_k <= k;" in page
    assert page.count("watchDone(e, k)") == 2 and 'done ? " · " + (trend ? TREND_OUTCOME : WATCH_OUTCOME)[e.outcome] : ""' in page
    assert '"open — not decided yet"' in page and "const watchSays = e => (IS_TREND(e) ? TREND_SAYS : WATCH_SAYS)[e.outcome];" in page
    assert page.count("watchSays(e)") == 2          # the hover's outcome line and the stretch list, both kinds of watch
    for outcome in ("failed", "reversed", "closed", "superseded"):
        assert re.search(rf"WATCH_OUTCOME = \{{[^}}]*\b{outcome}:", page) and re.search(rf"WATCH_SAYS = \{{[^}}]*\b{outcome}:", page)
    for outcome in ("failed", "broke_out", "closed", "superseded"):      # PLAN_Y stage 2 S9: the trend-side watch's four outcomes
        assert re.search(rf"TREND_OUTCOME = \{{[^}}]*\b{outcome}:", page) and re.search(rf"TREND_SAYS = \{{[^}}]*\b{outcome}:", page)
    assert 'above = trend ? e.dir === 1 : e.dir === -1' in page and '${trend ? "bo" : "rev"} watch' in page


# --- PLAN_Y stage 2 S9: a trend-side (breakout) watch on the tape - the same one mark per watch -----------------------

_TREND_SET = [   # one set: the watch of 10 fails on 12, the watch of 11 breaks out on 14, the watch of 13 is closed by it
    ("BREAKOUT_WATCH_START", 10, 1.50, dict(pattern_anchor_idx=10, lock=1.50, set_start_idx=10, expires_idx=15)),
    ("BREAKOUT_WATCH_START", 11, 1.52, dict(pattern_anchor_idx=11, lock=1.52, set_start_idx=10, expires_idx=16)),
    ("BREAKOUT_WATCH_END", 12, 1.50, dict(pattern_anchor_idx=10, lock=1.50, set_start_idx=10, outcome="failed", pattern=None)),
    ("BREAKOUT_WATCH_START", 13, 1.53, dict(pattern_anchor_idx=13, lock=1.53, set_start_idx=10, expires_idx=18)),
    ("BREAKOUT_WATCH_END", 14, 1.52, dict(pattern_anchor_idx=11, lock=1.52, set_start_idx=10, outcome="broke_out", pattern="double_maru")),
    ("BREAKOUT_WATCH_END", 14, 1.53, dict(pattern_anchor_idx=13, lock=1.53, set_start_idx=10, outcome="closed", pattern="double_maru")),
]


def test_each_trend_watch_is_one_mark_with_the_candle_that_decided_it():
    """The mark is the watch's own (its first candle, its lock as the price); the deciding candle and the outcome come
    from its END row, the pattern only on the watch that broke out (a `closed` row's `pattern` names the winner's - not
    this watch's - and is not shown)."""
    assert _watch_marks(_TREND_SET) == [
        ("BREAKOUT_WATCH_START", 10, 10, 1.50, 12, "failed", None),
        ("BREAKOUT_WATCH_START", 11, 11, 1.52, 14, "broke_out", "double_maru"),
        ("BREAKOUT_WATCH_START", 13, 13, 1.53, 14, "closed", None),
    ]


def test_a_trend_watch_and_a_reversal_watch_keep_their_own_outcomes():
    """Both kinds in one table (a structure has both edges): each mark is decided by its own kind's END row, and the
    label names the kind. An open trend-side watch (a sub that ends with it open) has no end."""
    rows = _SET + _TREND_SET + [("BREAKOUT_WATCH_START", 20, 1.60, dict(pattern_anchor_idx=20, lock=1.60, set_start_idx=20, expires_idx=25))]
    clock = _clock([2.0] * 40, [1.0] * 40)
    out = xt.events(_event_rows(rows), "M15", clock, set(), {("M15", 4): 0})
    got = sorted((e["label"], e["moment_k"], e.get("end_k"), e.get("outcome"), e.get("outcome_pattern")) for e in out)
    assert got == sorted([
        ("M15 sub 4 reversal watch", 10, 12, "failed", None), ("M15 sub 4 reversal watch", 11, 14, "reversed", "one_maru_opposite"),
        ("M15 sub 4 reversal watch", 13, 14, "closed", None),
        ("M15 sub 4 breakout watch", 10, 12, "failed", None), ("M15 sub 4 breakout watch", 11, 14, "broke_out", "double_maru"),
        ("M15 sub 4 breakout watch", 13, 14, "closed", None), ("M15 sub 4 breakout watch", 20, None, None, None)])
