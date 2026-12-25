"""The no-look-ahead check's comparison (PLAN_Y sec. 10.8.2, S0), on small hand-made tapes: an identical pair passes,
and each kind of difference the check exists for is found, as of the step asked and not before."""
import copy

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

