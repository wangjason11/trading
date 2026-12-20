"""PLAN_Y stage 1b — the replay viewer's scenarios, casebook and local server (PLAN_Y §7.3, §7.5–§7.7, §7.10).

The browser side (cue playback, cards, answering in the page) is checked end to end by
`plans/plan_y_inputs/e2e_feedback_check.mjs` (headless Chrome); these tests pin the Python side.
"""
from __future__ import annotations

import copy
import http.client
import json
import shutil
import threading
from datetime import datetime, timezone
from pathlib import Path

import pytest

from engine_v2.replay_viewer import casebook as cb
from engine_v2.replay_viewer import scenario as sc
from engine_v2.replay_viewer import serve
from engine_v2.replay_viewer.export_tape import _inline_json, page_html

A, B = "viewer-demo-m15-zones-known-late", "viewer-demo-h1-reversal"
T0 = int(datetime(2026, 1, 5, 0, 0, tzinfo=timezone.utc).timestamp())       # a Monday 00:00 UTC


@pytest.fixture(scope="module")
def demo():
    return {cid: cb.resolved_case(cb.CASEBOOK, cid) for cid in (A, B)}


# ------------------------------------------------------------------ the demo scenarios (PLAN_Y §7.9's moments)
def test_demo_scenarios_resolve_to_the_predicted_moments(demo):
    got = {cid: [(c["id"], c["k"], c["clock"]) for c in r["cues"]] for cid, (_, r) in demo.items()}
    assert got[A] == [("intro", 2975, "2025-12-30 22:00"), ("bos-known", 2992, "2025-12-31 02:15"),
                      ("h1-poi-touch", 3007, "2025-12-31 06:00"), ("poi-known", 3027, "2025-12-31 11:00"),
                      ("drawn-back", 3027, "2025-12-31 11:00")]
    assert got[B] == [("intro", 3591, "2026-01-09 08:00"), ("reversal-forming", 3608, "2026-01-09 12:15"),
                      ("s0-ends", 3611, "2026-01-09 13:00"), ("s1-appears", 3611, "2026-01-09 13:00"),
                      ("ended-default", 3611, "2026-01-09 13:00")]
    assert (demo[A][1]["start_k"], demo[A][1]["end_k"]) == (2975, 3031)
    assert (demo[B][1]["start_k"], demo[B][1]["end_k"]) == (3591, 3623)


def test_every_demo_question_lists_its_options_and_a_recommendation(demo):
    for _, r in demo.values():
        for c in r["cues"]:
            if c["kind"] == "question":
                assert len(c["options"]) >= 2 and c["recommend"]["option"] in c["options"] and c["recommend"]["why"]


# ------------------------------------------------------------------ resolution rules on a synthetic tape
def _tape(n=40):
    m15 = [[T0 + 900 * i, 1.0, 1.1, 0.9, 1.0] for i in range(n)]
    h1 = [[T0 + 3600 * j, 1.0, 1.1, 0.9, 1.0] for j in range(n // 4)]
    zone = dict(type="zone", id=0, label="M15 sub 9 c1 BOS", left_time=T0 + 900 * 2, known_k=5, end_k=30,
                steps=[[5, T0, 1.2, 1.1, "INIT"], [5, T0 + 900 * 4, 1.2, 1.09, "X"], [12, T0, 1.2, 1.08, "X"],
                       [12, T0, 1.2, 1.07, "X"], [20, T0, 1.2, 1.06, "X"]],
                active=[[5, 9], [11, 18], [22, 30]])
    twin = dict(zone, id=1, left_time=T0 + 900 * 3)
    return dict(m15=m15, h1=h1, elements=[zone, twin])


def _scn(**cue):
    return dict(id="t", title="t", tape={}, start=sc.fmt(T0 + 900 * 4), end=sc.fmt(T0 + 900 * 40),
                cues=[dict(dict(id="c", kind="note", title="x", text="y"), **cue)])


def _k(tape, **on):
    return sc.resolve(_scn(on=dict(dict(zone="M15 sub 9 c1 BOS", base=sc.fmt(T0 + 1800)), **on)), tape)["cues"][0]["k"]


def test_on_rules_known_bounds_active_inactive_ended():
    t = _tape()
    assert _k(t, change="known") == 5
    # bounds: the n-th DISTINCT moment after the zone is known (the step clamped to known_k is not a change)
    assert [_k(t, change="bounds", n=n) for n in (1, 2)] == [12, 20]
    assert [_k(t, change="active", n=n) for n in (1, 2, 3)] == [5, 11, 22]
    # inactive: a stretch's end that is not the zone's end (the third stretch ends AT the end)
    assert [_k(t, change="inactive", n=n) for n in (1, 2)] == [9, 18]
    assert _k(t, change="ended") == 30
    with pytest.raises(sc.ScenarioError, match="turns inactive 2 time"):
        _k(t, change="inactive", n=3)
    with pytest.raises(sc.ScenarioError, match="2 bound change"):
        _k(t, change="bounds", n=3)


@pytest.mark.parametrize("cue, msg", [
    (dict(clock="2026-01-05 01:00"), None),
    (dict(clock="2026-01-05 01:07"), "not an M15 close"),
    (dict(clock="2026-1-5 01:00"), "is not a UTC time"),
    (dict(clock="2026-01-05 01:00", on=dict(zone="M15 sub 9 c1 BOS", change="known")), "exactly one of"),
    (dict(on=dict(zone="M15 sub 9 c1 BOS", change="known")), "give 'base'"),
    (dict(on=dict(zone="nope", change="known")), "no zone 'nope'"),
    (dict(on=dict(event="H1 s0 c1 BOS_CONFIRMED", change="known")), "names a 'zone'"),
    (dict(clock="2026-01-05 00:30"), "outside start..end"),
    (dict(clock="2026-01-05 01:00", options=["a", "b"]), "a note has no"),
    (dict(clock="2026-01-05 01:00", pause=False), "can only be true"),
    (dict(clock="2026-01-05 01:00", pause=True), None),
    (dict(clock="2026-01-05 01:00", kind="question"), "'options' = 2-6"),
    (dict(clock="2026-01-05 01:00", kind="question", options=["a", "b"]), "'recommend'"),
    (dict(clock="2026-01-05 01:00", kind="question", options=["a", "b"], recommend=dict(option="c", why="w")), "'recommend'"),
    (dict(clock="2026-01-05 01:00", kind="question", options=["a", "b"], recommend=dict(option="a", why="w")), None),
    (dict(clock="2026-01-05 01:00", pin=dict(candle="2026-01-05 01:00")), "has not opened by"),   # look-ahead
    (dict(clock="2026-01-05 01:00", pin=dict(candle="2026-01-05 00:45")), None),                  # just closed
    (dict(clock="2026-01-05 01:00", pin=dict(zone="M15 sub 9 c1 BOS", base="2026-01-05 00:30")), "known only at"),
    (dict(clock="2026-01-05 02:00", pin=dict(zone="M15 sub 9 c1 BOS", base="2026-01-05 00:30")), None),
    (dict(clock="2026-01-05 01:00", pin=dict(price="0.5")), "must be a number"),
    (dict(clock="2026-01-05 01:00", colour="red"), "unknown key"),
])
def test_scenario_validation(cue, msg):
    if msg is None:
        sc.resolve(_scn(**cue), _tape())
    else:
        with pytest.raises(sc.ScenarioError, match=msg):
            sc.resolve(_scn(**cue), _tape())


def test_the_tape_source_is_a_field_with_its_kind(tmp_path):
    with pytest.raises(sc.ScenarioError, match="'kind': 'save'"):
        sc.tape_paths(dict(tape=dict(save="x", m15="y")), tmp_path)


# ------------------------------------------------------------------ the page: inlined JSON cannot break the script
@pytest.mark.parametrize("text", ["</script><b>x</b>", "<!--<script>", "a & b > c"])
def test_inlined_json_has_no_markup_and_round_trips(text):
    out = _inline_json(dict(t=text))
    assert not set("<>&") & set(out) and json.loads(out) == dict(t=text)


def test_placeholders_are_substituted_once_and_user_text_is_never_rescanned(demo):
    tape, r = demo[A]
    html = page_html(tape, dict(mode="disk", case=A, scenario=r, tape_src=r["tape"],
                                feedback=[dict(kind="note", text="/*__LWC__*/ and /*__TAPE__*/null")]))
    assert html.count("const T = {") == 1 and "/*__CTX__*/" not in html
    assert html.count("/*__LWC__*/ and /*__TAPE__*/null") == 1         # the note's text survives verbatim


# ------------------------------------------------------------------ the casebook
def test_front_matter_and_filed_ids():
    meta, body = cb.parse_front_matter("---\ntitle: M15: a: b\ntopic: viewer, OQ-19\n---\n# x\n\n## Filed\n"
                                       "- 20261220T101010Z-1 → PLAN_Y §4 (abc1234)\n\n## Later\n- not-an-id x\n")
    assert meta == {"title": "M15: a: b", "topic": "viewer, OQ-19"} and body.startswith("# x")
    assert cb.filed_ids(body) == {"20261220T101010Z-1"}
    assert cb.parse_front_matter("no front matter") == ({}, "no front matter")


@pytest.fixture
def book(tmp_path):
    d = tmp_path / "casebook"
    shutil.copytree(cb.CASEBOOK, d, ignore=shutil.ignore_patterns("feedback.jsonl"))
    return d


def _answer(r, **over):
    q = next(c for c in r["cues"] if c["kind"] == "question")
    e = dict(case=r["id"], kind="answer", cue=q["id"], cue_clock=q["clock"], question=q["text"], options=q["options"],
             choice=[q["options"][1]], text="ok", clock=q["clock"], k=q["k"],
             view=dict(tf="M15", step="tf", layers=dict(H1=True)),
             anchors=[dict(zone="M15 sub 3 c2 POI", base="2025-12-30 10:30",
                           as_of=dict(known="2025-12-31 11:00", active=True, ended=False, inner=0.58096, outer=0.58118)),
                      dict(candle="2025-12-31 10:45", tf="M15"), dict(price=0.5811, from_cue=True)],
             tape=dict(r["tape"]))
    e.update(over)
    return e


def test_append_status_index(book, demo):
    r = demo[A][1]
    now = datetime(2026, 12, 20, 15, 30, 12, tzinfo=timezone.utc)
    s1 = cb.append_entry(book, _answer(r), now)
    note = {k: v for k, v in _answer(r, kind="note", text="a note").items()
            if k not in ("cue", "cue_clock", "question", "options", "choice")}
    s2 = cb.append_entry(book, note, now)
    assert (s1["id"], s2["id"]) == ("20261220T153012Z-1", "20261220T153012Z-2")
    raw = (book / A / "feedback.jsonl").read_bytes()
    assert raw.count(b"\n") == 2 and b"\r" not in raw                     # LF on every OS, one line per entry
    out = "\n".join(cb.status(book))
    assert out.count("[unfiled]") == 2
    md = book / A / "case.md"
    md.write_text(md.read_text(encoding="utf-8") + f"- {s1['id']} → PLAN_Y §4 (test)\n", encoding="utf-8")
    assert "\n".join(cb.status(book)).count("[unfiled]") == 1
    idx = cb.write_index(book).read_text(encoding="utf-8")
    assert f"[{A}]({A}/case.md)" in idx and "| 1 / 1 | 2 | 1 |" in idx


def test_append_refuses_a_file_not_ending_in_a_newline(book, demo):
    (book / A / "feedback.jsonl").write_bytes(b'{"id": "x"}')
    with pytest.raises(cb.FeedbackError, match="does not end with a newline"):
        cb.append_entry(book, _answer(demo[A][1]))


@pytest.mark.parametrize("over, msg", [
    (dict(kind="vote"), "kind"),
    (dict(choice=["not an option"]), "not among"),
    (dict(choice=[]), None),
    (dict(choice=[], text=" "), "a choice or text"),
    (dict(cue="intro"), "not a question"),
    (dict(question="edited"), "do not match"),
    (dict(options=["a", "b"]), "do not match"),
    (dict(text="x" * (cb.MAX_TEXT + 1)), "text"),
    (dict(anchors=[dict(zone="z", base="b", as_of=dict(known="k", active="yes", ended=False, inner=1, outer=1))]), "true / false"),
    (dict(anchors=[dict(candle="2025-12-31 10:45", tf="M5")]), "candle anchor"),
    (dict(view=dict(tf="M15", step="tf")), "view"),
    (dict(tape=dict(save="s", m15="m")), "tape"),
    (dict(extra=1), "unknown field"),
])
def test_entry_validation(demo, over, msg):
    r = demo[A][1]
    if msg is None:
        cb.validate_entry(_answer(r, **over), r)
    else:
        with pytest.raises(cb.FeedbackError, match=msg):
            cb.validate_entry(_answer(r, **over), r)


def test_the_inbox_takes_notes_only(demo):
    with pytest.raises(cb.FeedbackError, match="notes only"):
        cb.validate_entry(_answer(demo[A][1], case="_inbox"), None)


@pytest.mark.parametrize("case", ["../x", "A", "", "nope", "_inboxx"])
def test_case_ids_are_checked(book, case):
    with pytest.raises(cb.FeedbackError):
        cb.case_dir(book, case)


# ------------------------------------------------------------------ the local server
@pytest.fixture
def server(book):
    httpd = serve.make_server(book, 0)
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()
    yield httpd, book
    httpd.shutdown()
    httpd.server_close()


def _req(httpd, method, path, body=None, headers=None):
    port = httpd.server_address[1]
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    h = {"Host": f"127.0.0.1:{port}"}
    if body is not None:
        h.update({"Content-Type": "application/json", "Origin": f"http://127.0.0.1:{port}"})
    h.update(headers or {})
    data = json.dumps(body).encode() if isinstance(body, dict) else body
    c.request(method, path, body=data, headers=h)
    r = c.getresponse()
    return r.status, r.read().decode("utf-8")


def test_server_pages(server):
    httpd, _ = server
    st, html = _req(httpd, "GET", "/")
    assert st == 200 and A in html and B in html and "How to play a case" in html
    st, html = _req(httpd, "GET", f"/case/{A}")
    assert st == 200 and '"mode":"served"' in html and A in html
    assert _req(httpd, "GET", "/case/..%2Fx")[0] == 404
    assert _req(httpd, "GET", "/", headers={"Host": "evil.example"})[0] == 403


def test_server_appends_a_valid_answer_and_refuses_the_rest(server, demo):
    httpd, book = server
    r = demo[A][1]
    good = _answer(r)
    port = httpd.server_address[1]
    assert _req(httpd, "POST", "/feedback", good, {"Origin": "http://evil.example"})[0] == 403
    assert _req(httpd, "POST", "/feedback", good, {"Origin": f"http://localhost:{port}"})[0] != 403
    assert _req(httpd, "POST", "/feedback", good, {"Host": "evil.example:80"})[0] == 403
    assert _req(httpd, "POST", "/feedback", good, {"Content-Type": "text/plain"})[0] == 415
    assert _req(httpd, "POST", "/feedback", b"x" * (serve.MAX_BODY + 1))[0] == 413
    assert _req(httpd, "POST", "/feedback", b"{not json")[0] == 400
    assert _req(httpd, "POST", "/feedback", dict(good, case="../x"))[0] == 422
    assert _req(httpd, "POST", "/feedback", dict(good, choice=["nope"]))[0] == 422
    st, body = _req(httpd, "POST", "/feedback", good)
    assert st == 200 and json.loads(body)["id"].endswith("-2")
    assert len(cb.read_feedback(book / A)) == 2                              # the localhost one + this one


def test_a_second_server_cannot_share_the_port(server):
    httpd, book = server
    with pytest.raises(OSError):
        serve.make_server(book, httpd.server_address[1])


def test_a_single_choice_question_takes_one_distinct_choice(demo):
    r = demo[A][1]
    q = next(c for c in r["cues"] if c["kind"] == "question")
    assert not q["multi"]
    for choice in (q["options"][:2], [q["options"][0]] * 2):
        with pytest.raises(cb.FeedbackError, match="not among"):
            cb.validate_entry(_answer(r, choice=choice), r)
