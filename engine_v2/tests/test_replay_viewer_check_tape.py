"""The no-look-ahead check's comparison (PLAN_Y sec. 10.8.2, S0), on small hand-made tapes: an identical pair passes,
and each kind of difference the check exists for is found, as of the step asked and not before."""
import copy
from types import SimpleNamespace

import pytest

from engine_v2.replay_viewer import check_tape as ct

CLOCK = lambda v: f"t{v}"


def _zone(owner, kind, known_k, top, bottom, *, end=None, active=((None, None),), hover=None, left=1000):
    return dict(type="zone", owner=owner, kind=kind, known_k=known_k, left_time=left, side="buy",
                steps=[[known_k, 0, top, bottom, "confirmed"]], active=[list(a) for a in active if a[0] is not None],
                end_k=end, end_reason="broken" if end is not None else None, collapsed=False, hover=dict(hover or {}))


def _event(owner, cycle, ev, moment_k, known_k, price=1.0):
    return dict(type="event", owner=owner, cycle=cycle, ev=ev, moment_k=moment_k, known_k=known_k, price=price, hover="h")


def _line(owner, known_k, cts, *, conf=None, end=None):
    return dict(owner=owner, known_k=known_k, end_k=end,
                cycles=[dict(c=0, bos=[known_k, 1, 2, 0.5], conf=conf, cts=[list(p) for p in cts], cand=[])])


def _tape(sub_first=454):
    return dict(subs={"0": f"[+1 from M15 {sub_first}]"},
                elements=[_zone("H1 s0", "kl", 10, 0.58, 0.57, active=((10, None),)),
                          _zone("M15 sub 0", "poi", 40, 0.575, 0.574, active=((45, 60),), end=80, hover={"lenses": "confluence"}),
                          _event("H1 s0", 0, "CTS est", 20, 22)],
                ms=[_line("H1 s0", 10, [[20, 5, 20, 0.59]]), _line("M15 sub 0", 40, [[50, 12, 50, 0.576]], end=90)])


def kinds(lines):
    return sorted((kind, key[0], key[3]) for kind, key, _ in lines)


@pytest.mark.parametrize("k", [0, 15, 30, 50, 70, 85, 100])
def test_an_identical_pair_has_no_difference_at_any_step(k):
    assert ct.compare(_tape(), _tape(), k, CLOCK) == []


def test_the_sub_numbering_is_not_compared_only_direction_and_first_candle():
    cut = _tape()
    cut["subs"] = {"3": cut["subs"].pop("0")}                       # the cut run numbers the same sub 3
    for e in cut["elements"]:
        e["owner"] = e["owner"].replace("sub 0", "sub 3")
    for line in cut["ms"]:
        line["owner"] = line["owner"].replace("sub 0", "sub 3")
    assert ct.compare(_tape(), cut, 100, CLOCK) == []
    assert ct.compare(_tape(), _tape(sub_first=470), 100, CLOCK) != []     # another first candle = another sub


def test_a_zone_the_cut_run_does_not_have_yet_is_only_on_the_tape_from_its_known_step():
    cut = _tape()
    cut["elements"] = [e for e in cut["elements"] if e["kind" if e["type"] == "zone" else "ev"] != "poi"]
    assert ct.compare(_tape(), cut, 39, CLOCK) == []
    assert kinds(ct.compare(_tape(), cut, 40, CLOCK)) == [("only on the tape", "zone", "")]
    assert kinds(ct.compare(cut, _tape(), 40, CLOCK)) == [("only in the cut", "zone", "")]


def test_a_stamp_earlier_on_the_tape_than_in_the_cut_run_is_found_until_the_cut_run_has_it():
    cut = _tape()
    cut["elements"][2]["known_k"] = 25                              # the event: on the tape from 22, in a cut run from 25
    assert ct.compare(_tape(), cut, 21, CLOCK) == []
    assert kinds(ct.compare(_tape(), cut, 23, CLOCK)) == [("only on the tape", "event", "")]
    assert kinds(ct.compare(_tape(), cut, 30, CLOCK)) == [("differs", "event", "known from step")]


def test_bounds_an_end_an_active_stretch_and_a_hover_are_each_compared_as_of_the_step():
    for change, field, first_k in (
            (lambda z: z["steps"].append([70, 0, 0.576, 0.574, "expanded"]), "bound steps so far", 70),
            (lambda z: z.update(end_k=75), "ended", 75),
            (lambda z: z["active"].__setitem__(0, [45, 55]), "active stretches so far", 55),
            (lambda z: z["hover"].update(lenses="confluence, counter"), "hover lenses", 40)):
        cut = _tape()
        change(cut["elements"][1])
        assert ct.compare(_tape(), cut, first_k - 1, CLOCK) == [], field
        assert ("differs", "zone", field) in kinds(ct.compare(_tape(), cut, first_k, CLOCK)), field


def test_a_line_corner_and_a_structure_only_one_run_has():
    cut = _tape()
    cut["ms"][0]["cycles"][0]["cts"].append([30, 7, 30, 0.6])       # the cut run moves the CTS at step 30
    assert ct.compare(_tape(), cut, 29, CLOCK) == []
    assert kinds(ct.compare(_tape(), cut, 30, CLOCK)) == [("differs", "line", "cts")]
    cut = _tape()
    cut["ms"], cut["elements"] = cut["ms"][:1], [e for e in cut["elements"] if e["owner"] == "H1 s0"]
    lines = ct.compare(_tape(), cut, 60, CLOCK)                    # the whole sub: one line, not one per zone / mark
    assert [(kind, key[0]) for kind, key, _ in lines] == [("only on the tape", "structure")]
    assert "1 zones" in lines[0][2]


def test_spans_groups_consecutive_cuts_in_the_order_run():
    assert ct.spans({60, 61, 62, 70, 80, 81}, [60, 61, 62, 63, 70, 71, 80, 81]) == "60–62, 70, 80–81"
    assert ct.spans({60, 84}, [60, 84, 108]) == "60–84"            # consecutive among the cuts that were run


def test_the_sample_takes_every_24th_hour_and_the_hours_around_every_stamp():
    base = _tape()
    base.update(hour_of=[k // 4 for k in range(4 * 200)], h1_t=list(range(200)))
    hours = ct.sample_cuts(base)
    assert {60, 84, 108, 132, 156, 180} <= set(hours) and min(hours) == ct.FIRST_CUT and max(hours) < 200
    base["elements"].append(_zone("H1 s0", "poi", 4 * 100, 0.6, 0.59, end=4 * 150 + 1))
    more = set(ct.sample_cuts(base)) - set(hours)
    assert more == {99, 100, 101, 149, 150, 151}


def test_the_sample_takes_the_hour_a_reversal_watch_is_decided_on():
    """The S8 landing review: a watch's mark is stamped on its first candle and its outcome on `end_k` - an H1
    watch that fails hours after it opened, with nothing else stamped there, was not cut at."""
    base = _tape()
    base.update(hour_of=[k // 4 for k in range(4 * 200)], h1_t=list(range(200)))
    hours = set(ct.sample_cuts(base))
    base["elements"].append(dict(_event("H1 s0", None, "REVERSAL_WATCH_START", 4 * 120, 4 * 120), end_k=4 * 125 + 3,
                                 outcome="failed", outcome_pattern=None))
    assert set(ct.sample_cuts(base)) - hours == {119, 120, 121, 124, 125, 126}
    base["elements"][-1]["end_k"] = None                     # still open at the tape's end: its first candle only
    assert set(ct.sample_cuts(base)) - hours == {119, 120, 121}


def _record(known_k, end_k=None):
    return dict(lens="confluence", parent="H1 s0", parent_cycle=0, trigger_type="first_confluence", trigger_k=30, dir=1,
                sub="M15 sub 0", seq=0, known_k=known_k, end_k=end_k, end_reason="reversal" if end_k else None,
                zero_length=False, sid_key="rec")


def test_a_trigger_record_is_compared_from_its_lifecycle_start():
    base, cut = _tape(), _tape()
    base["records"], cut["records"] = [_record(40, 90)], [_record(55, 90)]      # the cut run starts it later
    assert ct.compare(base, cut, 39, CLOCK) == []
    assert kinds(ct.compare(base, cut, 45, CLOCK)) == [("only on the tape", "record", "")]
    assert kinds(ct.compare(base, cut, 60, CLOCK)) == [("differs", "record", "known from step")]
    cut["records"] = [_record(40, 95)]
    assert ct.compare(base, cut, 89, CLOCK) == []
    assert kinds(ct.compare(base, cut, 92, CLOCK)) == [("differs", "record", "ended")]


# --------------------------------------------------------------------------- every value the page can show is compared
# (the landing review of S1-S3, 2026-12-25: 18 of 20 hand mutants of the comparison passed the tests above)

def _full():
    """`_tape` + a second POI of the sub (one owner + kind with two zones: `poi #0`, `poi #1`), a trigger record and a
    line with every kind of corner."""
    t = _tape()
    t["elements"].append(_zone("M15 sub 0", "poi", 42, 0.573, 0.572, active=((46, None),), left=1100,
                               hover={"lenses": "counter", "ic_band": "61.8-80"}))
    t["records"] = [_record(40, 90)]
    t["ms"][1]["cycles"][0].update(conf=[55, 13, 55, 0.577], cand=[[52, 13, 52, 0.5765]])
    return t


def _other_sub(t):
    t["subs"]["1"] = "[-1 from M15 500]"
    t["records"][0]["sub"] = "M15 sub 1"


@pytest.mark.parametrize("change, expected", [
    (lambda t: t["elements"][1].update(side="sell"), [("zone", "poi #0", "side")]),
    (lambda t: t["elements"][1].update(collapsed=True), [("zone", "poi #0", "collapsed")]),
    (lambda t: t["elements"][1].update(left_time=1001), [("zone", "poi #0", "base / IC candle")]),
    (lambda t: t["elements"][1].update(known_k=39), [("zone", "poi #0", "known from step")]),
    (lambda t: t["elements"][1].update(end_reason="next_cycle"), [("zone", "poi #0", "ended")]),
    (lambda t: t["elements"][1]["steps"][0].__setitem__(2, 0.5751),
     [("zone", "poi #0", "bound steps so far"), ("zone", "poi #0", "top, bottom now")]),
    (lambda t: t["elements"][1]["hover"].update(ic_reason="pattern"), [("zone", "poi #0", "hover ic_reason")]),
    (lambda t: t["elements"][3]["hover"].update(ic_band="80-100"), [("zone", "poi #1", "hover ic_band")]),
    (lambda t: t["elements"][3]["active"].__setitem__(0, [47, None]), [("zone", "poi #1", "active stretches so far")]),
    (lambda t: t["elements"][3].update(end_k=95, end_reason="repicked"), [("zone", "poi #1", "ended")]),
    (lambda t: t["elements"][2].update(price=1.1), [("event", "c0 CTS est at step 20", "price")]),
    (lambda t: t["elements"][2].update(hover="another"), [("event", "c0 CTS est at step 20", "hover")]),
    (lambda t: t["ms"][1]["cycles"][0].update(bos=[40, 1, 2, 0.6]), [("line", "c0", "bos")]),
    (lambda t: t["ms"][1]["cycles"][0].update(conf=[56, 13, 56, 0.577]), [("line", "c0", "conf")]),
    (lambda t: t["ms"][1]["cycles"][0]["cand"].append([53, 13, 53, 0.5766]), [("line", "c0", "cand")]),
    (lambda t: t["ms"][1].update(end_k=95), [("line", "structure", "ended at step")]),
    (_other_sub, [("record", "first_confluence +1 at step 30", "its sub")]),
    (lambda t: t["records"][0].update(end_reason="parent_end"), [("record", "first_confluence +1 at step 30", "ended")]),
    # the landing review's additions (2026-12-25): the candle a POI became the pick, a line's direction, the step a
    # trigger record was created on
    (lambda t: t["elements"][3].update(picked_time=1234), [("zone", "poi #1", "picked at")]),
    (lambda t: t["ms"][1].update(sd=-1), [("line", "structure", "direction")]),
    (lambda t: t["records"][0].update(created_k=31), [("record", "first_confluence +1 at step 30", "created at step")]),
])
def test_each_value_the_page_can_show_is_compared(change, expected):
    cut = _full()
    change(cut)
    lines = ct.compare(_full(), cut, 100, CLOCK)
    assert sorted((key[0], key[2], key[3]) for kind, key, _ in lines if kind == "differs") == sorted(expected)
    assert len(lines) == len(expected)                                  # and nothing else


def test_a_zone_only_the_cut_run_has_is_reported_beside_its_group():
    cut = _full()
    cut["elements"].append(_zone("M15 sub 0", "poi", 60, 0.571, 0.570, left=1200))
    lines = ct.compare(_full(), cut, 100, CLOCK)
    assert [(kind, key[0], key[2]) for kind, key, _ in lines] == [("only in the cut", "zone", "poi #2")]


# --------------------------------------------------------------------------- the report's count and verdict

def _work(tmp_path, cuts, both=lambda t: None):
    """A work folder with a base tape (`_full`, 30 hours of 4 steps) and the given cuts: {H1 n: change(tape) | error
    text}. `both` = a change made to the base tape and to every cut's."""
    import json
    base = dict(_full(), error=None, hour_of=[k // 4 for k in range(120)], h1_t=[3600 * h for h in range(30)],
                m15_t=[900 * k for k in range(120)])
    both(base)
    (tmp_path / "cut_base").mkdir()
    json.dump(base, open(tmp_path / "cut_base" / "tape.json", "w"))
    json.dump(dict(start_idx=2, struct_direction=1, reason="r", time="2025-01-01 02:00:00+00:00"), open(tmp_path / "pick.json", "w"))
    for n, change in cuts.items():
        cut = dict(_full(), error=None, n_h1=n + 1, n_m15=4 * n + 4, name=str(n))
        both(cut)
        if isinstance(change, str):
            cut["error"] = change
        elif change is not None:
            change(cut)
        (tmp_path / f"cut_{n}").mkdir()
        json.dump(cut, open(tmp_path / f"cut_{n}" / "tape.json", "w"))
    return tmp_path


def _report(work, names, allowed=()):
    import io
    out = io.StringIO()
    bad = ct.report(work, names, set(allowed), out)
    return bad, out.getvalue()


def test_the_report_passes_when_every_cut_equals_the_tape_as_of_its_step(tmp_path):
    bad, text = _report(_work(tmp_path, {10: None, 20: None, 25: None}), [10, 20, 25])
    assert bad == 0 and text.rstrip().splitlines()[-1] == "=== RESULT: PASS — 3 cuts, 0 differ"


def test_a_cut_that_differs_fails_the_report_unless_it_is_allowed(tmp_path):
    work = _work(tmp_path, {10: None, 20: lambda t: t["elements"][1].update(side="sell"), 25: None})
    bad, text = _report(work, [10, 20, 25])
    assert bad == 1 and text.rstrip().splitlines()[-1] == "=== RESULT: FAIL — 3 cuts, 1 differ; not allowed: H1 20"
    assert "differs           zone | M15 sub[+1 from M15 454] | poi #0 | side" in text
    bad, text = _report(work, [10, 20, 25], allowed={20})
    assert bad == 0 and text.rstrip().splitlines()[-1] == "=== RESULT: PASS — 3 cuts, 1 differ (1 allowed)"
    bad, text = _report(work, [10, 20, 25], allowed={10})                # another cut allowed: no help
    assert bad == 1 and text.rstrip().splitlines()[-1].endswith("1 differ (0 allowed); not allowed: H1 20")


def test_a_difference_shows_only_from_the_step_it_exists(tmp_path):
    """The second POI is known from step 42: a cut at H1 9 (step 39) cannot see a change of it, H1 10 (step 43) does."""
    change = lambda t: t["elements"][3]["hover"].update(ic_band="80-100")
    bad, text = _report(_work(tmp_path, {9: change, 10: change}), [9, 10])
    assert bad == 1 and text.rstrip().splitlines()[-1] == "=== RESULT: FAIL — 2 cuts, 1 differ; not allowed: H1 10"


def test_a_cut_run_that_failed_is_a_cut_that_differs(tmp_path):
    work = _work(tmp_path, {10: None, 20: "Traceback (most recent call last):\n  File x\nValueError: boom"})
    bad, text = _report(work, [10, 20])
    assert bad == 1 and "FAILED ValueError: boom" in text
    assert text.rstrip().splitlines()[-1] == "=== RESULT: FAIL — 2 cuts, 1 differ; not allowed: H1 20"


def test_only_a_cut_before_anything_is_on_the_tape_may_fail_on_an_empty_run(tmp_path):
    """Nothing is on the base tape before step 10: a cut run there that cannot build a tape from nothing is clean. The
    same error where the tape shows something is a failed cut."""
    empty = "Traceback (most recent call last):\nValueError: min() arg is an empty sequence"
    bad, text = _report(_work(tmp_path, {1: empty, 20: empty}), [1, 20])
    assert bad == 1 and text.rstrip().splitlines()[-1] == "=== RESULT: FAIL — 2 cuts, 1 differ; not allowed: H1 20"
    assert "H1 20: FAILED ValueError: min() arg is an empty sequence" in text      # failed, not "the tape has more"


def _dir(tmp_path, name):
    (tmp_path / name).mkdir()
    return tmp_path / name


def test_the_report_counts_the_difference_lines_over_all_cuts(tmp_path):
    """A NEW difference inside a cut that already differs cannot move "N cuts differ": the line total does."""
    one = lambda t: t["elements"][0].update(side="sell")
    def two(t):
        one(t)
        t["elements"][2].update(price=1.1)
    line = lambda text: next(l for l in text.splitlines() if l.startswith("=== difference lines"))
    _bad, a = _report(_work(_dir(tmp_path, "a"), {20: one}), [20])
    _bad, b = _report(_work(_dir(tmp_path, "b"), {20: two}), [20])
    assert line(a) == "=== difference lines over all cuts: 1 (0 only on the tape, 0 only in the cut, 1 differs)"
    assert line(b) == "=== difference lines over all cuts: 2 (0 only on the tape, 0 only in the cut, 2 differs)"
    assert a.rstrip().splitlines()[-1] == b.rstrip().splitlines()[-1]            # the cut count cannot tell them apart


def test_a_cut_run_on_other_engine_code_than_the_base_run_stops_the_report(tmp_path):
    work = _work(tmp_path, {20: lambda t: t.update(code="another")}, both=lambda t: t.update(code="one"))
    with pytest.raises(AssertionError, match="was run on engine code another, the base run on one"):
        _report(work, [20])
    assert "engine code one" in _report(_work(_dir(tmp_path, "same"), {20: lambda t: None}, both=lambda t: t.update(code="one")), [20])[1]


def test_the_code_digest_moves_with_an_engine_file_and_not_with_a_test_or_a_plan_or_line_endings(tmp_path):
    root = tmp_path / "engine_v2"
    for rel, text in (("zones/a.py", "x = 1\n"), ("tests/t.py", "y = 1\n"), ("plans/p.py", "z = 1\n"), ("b.py", "w = 1\n")):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(text.encode())
    first = ct.code_digest(root)
    (root / "tests/t.py").write_bytes(b"y = 2\n")
    (root / "plans/p.py").write_bytes(b"z = 2\n")
    (root / "zones/a.py").write_bytes(b"x = 1\r\n")
    assert ct.code_digest(root) == first and len(first) == 12
    (root / "zones/a.py").write_bytes(b"x = 2\n")
    second = ct.code_digest(root)
    assert second != first
    (root / "zones/a.py").rename(root / "zones/c.py")                # the same bytes under another name
    assert ct.code_digest(root) not in (first, second)


def test_run_cuts_runs_again_a_cut_whose_tape_is_of_another_code_state(tmp_path, monkeypatch):
    import json
    monkeypatch.setattr(ct, "code_digest", lambda *a: "now")
    ran = []
    monkeypatch.setattr(ct.subprocess, "run", lambda cmd, **kw: ran.append(cmd[-1]) or SimpleNamespace(returncode=0))
    for n, code in ((5, "now"), (6, "before"), (7, None)):
        (tmp_path / f"cut_{n}").mkdir()
        json.dump(dict(code=code) if code else {}, open(tmp_path / f"cut_{n}" / "tape.json", "w"))
    ct.run_cuts(tmp_path, [5, 6, 7, 8], jobs=2)
    assert sorted(ran) == ["6", "7", "8"]


def test_any_other_failure_before_anything_is_on_the_tape_is_a_failed_cut(tmp_path):
    bad, text = _report(_work(tmp_path, {1: "Traceback (most recent call last):\nKeyError: 'x'"}), [1])
    assert bad == 1 and text.rstrip().splitlines()[-1] == "=== RESULT: FAIL — 1 cuts, 1 differ; not allowed: H1 1"


def test_a_cut_is_compared_as_of_its_own_last_step_not_the_next(tmp_path):
    """H1 10 ends at step 43. A zone both runs know from step 44 differs between them: not seen at H1 10, seen at 11."""
    def later_zone(t):
        t["elements"].append(_zone("H1 s0", "poi", 44, 0.6, 0.59, left=1300))
    change = lambda t: t["elements"][-1].update(side="sell")
    bad, text = _report(_work(tmp_path, {10: change, 11: change}, both=later_zone), [10, 11])
    assert bad == 1 and text.rstrip().splitlines()[-1] == "=== RESULT: FAIL — 2 cuts, 1 differ; not allowed: H1 11"


def test_the_report_refuses_a_cut_tape_that_holds_more_candles_than_its_cut(tmp_path):
    work = _work(tmp_path, {10: lambda t: t.update(n_m15=120)})          # a cut run that saw the whole M15 frame
    with pytest.raises(AssertionError):
        _report(work, [10])


# --------------------------------------------------------------------------- a cut run: its data and its first structure

def _frames():
    import pandas as pd
    h1 = pd.DataFrame({"time": pd.date_range("2025-01-01", periods=30, freq="h", tz="UTC")})
    m15 = pd.DataFrame({"time": pd.date_range("2025-01-01", periods=120, freq="15min", tz="UTC")})
    for df in (h1, m15):
        for col in ("o", "h", "l", "c", "volume"):
            df[col] = 1.0
    return h1, m15


def _start_spy(monkeypatch):
    """The engine's first-structure pick replaced by a spy (restored after the test: `hand_over_pick` patches it)."""
    import engine_v2.structure.structure_engine as se
    from engine_v2.structure.identify_start import StartDecision
    calls = []

    def own(df, **kw):
        calls.append(len(df))
        return StartDecision(start_idx=5, struct_direction=-1, reason="own", meta={})

    monkeypatch.setattr(se, "identify_start_scenario_1", own)
    return se, calls


def test_the_base_run_records_its_first_structure_pick_for_the_main_frame_only(tmp_path, monkeypatch):
    import json
    se, _calls = _start_spy(monkeypatch)
    h1, m15 = _frames()
    assert ct.hand_over_pick(tmp_path, "base", h1) is True
    assert se.identify_start_scenario_1(m15).reason == "own" and not (tmp_path / "pick.json").exists()   # a sub's frame
    assert se.identify_start_scenario_1(h1).reason == "own"
    assert json.load(open(tmp_path / "pick.json")) == dict(start_idx=5, struct_direction=-1, reason="own",
                                                           time="2025-01-01 05:00:00+00:00")


def test_a_cut_run_starts_from_the_handed_pick_and_a_cut_before_it_has_no_structure(tmp_path, monkeypatch):
    import json
    se, calls = _start_spy(monkeypatch)
    h1, m15 = _frames()
    json.dump(dict(start_idx=7, struct_direction=1, reason="r", time="t"), open(tmp_path / "pick.json", "w"))
    assert ct.hand_over_pick(tmp_path, "6", h1.iloc[:7]) is False        # ends before the pick's start candle
    cut = h1.iloc[:8].copy()
    assert ct.hand_over_pick(tmp_path, "7", cut) is True
    d = se.identify_start_scenario_1(cut)
    assert (d.start_idx, d.struct_direction, d.meta) == (7, 1, {"handed_over": True}) and calls == []
    assert se.identify_start_scenario_1(m15).reason == "own" and calls == [120]      # every other frame picks itself


def test_one_cut_run_sees_the_candles_up_to_its_hour_and_no_further(tmp_path, monkeypatch):
    """`one` at H1 10: the pipeline gets H1 0..10, and its M15 fetch the candles before 11:00 (44) - the whole frame
    is never handed over. The run's failure is recorded on its tape, not raised."""
    import json
    import pickle
    import pandas as pd
    import engine_v2.multitf.data_bridge as db
    import engine_v2.pipeline.orchestrator as orch
    _start_spy(monkeypatch)
    monkeypatch.setattr(db, "fetch_lower_tf_data", db.fetch_lower_tf_data)           # `one` patches it: restore after
    h1, m15 = _frames()
    pickle.dump(dict(h1=h1, m15=m15, pair="NZD_USD", lower=("M15",), seeds={}), open(tmp_path / "data.pkl", "wb"))
    json.dump(dict(start_idx=5, struct_direction=1, reason="r", time="t"), open(tmp_path / "pick.json", "w"))
    seen = {}

    def pipeline(frame, **kw):
        got = db.fetch_lower_tf_data("NZD_USD", "M15", frame["time"].iloc[0], frame["time"].iloc[-1])
        seen.update(h1=len(frame), m15=len(got), last=str(got["time"].iloc[-1]), pair=frame.attrs["pair"])
        raise RuntimeError("stop here")

    monkeypatch.setattr(orch, "run_pipeline", pipeline)
    ct.one(tmp_path, "10")
    tape = json.load(open(tmp_path / "cut_10" / "tape.json"))
    assert seen == dict(h1=11, m15=44, last="2025-01-01 10:45:00+00:00", pair="NZD_USD")
    assert (tape["n_h1"], tape["n_m15"]) == (11, 44) and "RuntimeError: stop here" in tape["error"]
    assert tape["code"] == ct.code_digest()                       # which engine code the run was made on
    assert len(pd.read_pickle(tmp_path / "data.pkl")["m15"]) == 120                   # the cached data is not cut

    ct.one(tmp_path, "3")                                                            # before the pick: nothing runs
    tape = json.load(open(tmp_path / "cut_3" / "tape.json"))
    assert (tape["n_h1"], tape["n_m15"], tape["error"], tape["before_pick"], tape["elements"]) == (4, 16, None, True, [])
    assert seen["h1"] == 11


def test_the_tape_carries_the_candle_a_trigger_record_was_created_on_when_the_save_has_it(tmp_path):
    """`created_k` (PLAN_Y §10.4, S1) = the save's `created_idx` - what the check compares as "created at step"; None
    on a save from before S1 (no such column). Here, not with the tape's tests: those need the saved outputs."""
    import pandas as pd
    from engine_v2.replay_viewer import export_tape as et
    row = dict(lens="counter", parent_sid=0, parent_cycle_id=1, sub_id=3, trigger_type="first_counter", trigger_idx=5,
               direction=-1, start_idx=7, end_idx=None, end_reason=None, seq=0, is_zero_length=False, created_idx=6)
    pd.DataFrame([row]).to_csv(tmp_path / f"{et.PRE}_M15_counter_triggers.csv", index=False)
    clock = SimpleNamespace(m15_time=lambda i: 1_700_000_000 + 900 * int(i))
    (rec,) = et.trigger_records(tmp_path, clock, {})
    assert (rec["trigger_k"], rec["created_k"], rec["known_k"], rec["end_k"]) == (5, 6, 7, None)
    pd.DataFrame([{k: v for k, v in row.items() if k != "created_idx"}]).to_csv(
        tmp_path / f"{et.PRE}_M15_counter_triggers.csv", index=False)
    assert et.trigger_records(tmp_path, clock, {})[0]["created_k"] is None


# --- PLAN_Y stage 2 S8: a reversal watch - its outcome is compared from the step that decided it, not before ---------

def _watch_tape(end_k, outcome, pattern=None, known_k=30):
    t = _tape()
    t["elements"].append(dict(_event("H1 s0", None, "REVERSAL_WATCH_START", 30, known_k, price=0.57), end_k=end_k, outcome=outcome,
                              outcome_pattern=pattern))
    return t


@pytest.mark.parametrize("k, found", [(30, []), (33, []), (34, [("differs", "event", "decided")]), (60, [("differs", "event", "decided")])])
def test_a_watchs_outcome_is_compared_from_the_step_that_decided_it(k, found):
    """The tape's watch reverses at step 34; the cut run's is still open (cut inside it) or fails: equal up to 33."""
    played = _watch_tape(34, "reversed", "continuous")
    assert kinds(ct.compare(played, _watch_tape(None, None), k, CLOCK)) == found
    assert kinds(ct.compare(played, _watch_tape(34, "failed"), k, CLOCK)) == found
    assert kinds(ct.compare(played, _watch_tape(34, "reversed", "double_maru"), k, CLOCK)) == found
    assert ct.compare(played, _watch_tape(34, "reversed", "continuous"), k, CLOCK) == []


def test_a_watch_decided_before_its_structure_is_known_is_compared_at_once():
    """A sub's history: the watch (step 30) and its end (34) are built when the sub starts (step 50)."""
    a, b = _watch_tape(34, "failed", known_k=50), _watch_tape(34, "superseded", known_k=50)
    assert ct.compare(a, b, 49, CLOCK) == [] and kinds(ct.compare(a, b, 50, CLOCK)) == [("differs", "event", "decided")]
