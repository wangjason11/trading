"""PLAN_Y stage 1b — the CASEBOOK (PLAN_Y §7.7; the user's decisions D2 + D4).

`engine_v2/casebook/<case-id>/` = `scenario.json` (Claude's) + `feedback.jsonl` (the user's answers and notes, one JSON
line each, appended by the local server, never edited) + `case.md` (front matter + what it shows + `## Filed`, where
each entry was filed). `casebook/_inbox/` takes notes made outside a case. `casebook/INDEX.md` is generated.

CLI (repo root):
  python -m engine_v2.replay_viewer.casebook status            every entry not yet filed (run at every session start)
  python -m engine_v2.replay_viewer.casebook index             rewrite casebook/INDEX.md
  python -m engine_v2.replay_viewer.casebook build <case-id>   the case's page, read-only -> artifacts/replay/<id>.html
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path

from engine_v2.replay_viewer import scenario as sc
from engine_v2.replay_viewer.export_tape import build_tape, page_html

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent                       # the repo root (scenario tape paths are relative to it)
CASEBOOK = HERE.parent / "casebook"
INBOX = "_inbox"
CASE_RE = re.compile(r"^[a-z0-9][a-z0-9-]*$")
MAX_TEXT = 20_000
MAX_ANCHORS = 20
FRONT_KEYS = ("title", "topic", "pair", "tf", "status", "chosen", "created")
_append_lock = threading.Lock()


class FeedbackError(ValueError):
    pass


# ---------------------------------------------------------------- case records
def parse_front_matter(text: str) -> tuple[dict, str]:
    """Flat `key: value` lines between two `---` lines at the top of case.md (no YAML)."""
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, text
    meta = {}
    for i, line in enumerate(lines[1:], 1):
        if line.strip() == "---":
            return meta, "\n".join(lines[i + 1:])
        if ":" in line:
            key, val = line.split(":", 1)
            meta[key.strip()] = val.strip()
    return {}, text                              # no closing '---': not front matter


def filed_ids(case_md: str) -> set[str]:
    """The entry ids listed under `## Filed` (`- <entry id> → <doc §> (<commit>)`)."""
    out, inside = set(), False
    for line in case_md.splitlines():
        if line.startswith("## "):
            inside = line.strip() == "## Filed"
        elif inside and line.lstrip().startswith("- "):
            out.add(line.lstrip()[2:].split()[0])
    return out


def case_dir(casebook: Path, case_id: str) -> Path:
    if case_id != INBOX and not CASE_RE.match(case_id or ""):
        raise FeedbackError(f"case {case_id!r}: not a case id")
    d = casebook / case_id
    if not d.is_dir() or (case_id != INBOX and not (d / "scenario.json").is_file()):
        raise FeedbackError(f"case {case_id!r}: no such case in {casebook}")
    return d


def case_ids(casebook: Path) -> list[str]:
    return sorted(p.name for p in casebook.iterdir() if p.is_dir() and CASE_RE.match(p.name)
                  and (p / "scenario.json").is_file())


def read_feedback(d: Path) -> list[dict]:
    p = d / "feedback.jsonl"
    if not p.is_file():
        return []
    out = []
    for n, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise FeedbackError(f"{p} line {n}: not JSON ({exc})") from None
    return out


def resolved_case(casebook: Path, case_id: str) -> tuple[dict, dict]:
    """(the tape, the resolved scenario) of a case — built now (0.1 s)."""
    if case_id == INBOX:
        raise FeedbackError("the inbox has no scenario — its notes are made on the full-window replay (/replay)")
    scn = sc.load(case_dir(casebook, case_id) / "scenario.json")
    if scn.get("id") != case_id:
        raise sc.ScenarioError(f"{case_id}/scenario.json: its id is {scn.get('id')!r}, not the folder's name")
    save, m15 = sc.tape_paths(scn, ROOT)
    tape = build_tape(save, m15, None)
    return tape, sc.resolve(scn, tape)


# ---------------------------------------------------------------- feedback entries (D4)
def _str(v, what, max_len=200, empty=False):
    if not isinstance(v, str) or len(v) > max_len or (not empty and not v.strip()):
        raise FeedbackError(f"{what}: a {'(possibly empty) ' if empty else ''}string of at most {max_len} characters")
    return v


def _num(v, what):
    if not isinstance(v, (int, float)) or isinstance(v, bool):
        raise FeedbackError(f"{what}: a number")
    return v


def _anchor(a, what):
    if not isinstance(a, dict):
        raise FeedbackError(f"{what}: an object")
    extra = {"from_cue"}
    if "zone" in a:
        if set(a) - {"zone", "base", "as_of"} - extra:
            raise FeedbackError(f"{what}: a zone anchor has zone / base / as_of")
        _str(a["zone"], f"{what} zone"); _str(a.get("base"), f"{what} base")
        s = a.get("as_of")
        if not isinstance(s, dict) or set(s) != {"known", "active", "ended", "inner", "outer"}:
            raise FeedbackError(f"{what}: as_of = known / active / ended / inner / outer")
        _str(s["known"], f"{what} as_of.known")
        if not isinstance(s["active"], bool) or not isinstance(s["ended"], bool):
            raise FeedbackError(f"{what}: as_of.active / ended are true / false")
        _num(s["inner"], f"{what} as_of.inner"); _num(s["outer"], f"{what} as_of.outer")
    elif "candle" in a:
        if set(a) - {"candle", "tf"} - extra or a.get("tf") not in ("M15", "H1"):
            raise FeedbackError(f"{what}: a candle anchor has candle + tf (M15 / H1)")
        sc.parse_time(a["candle"], f"{what} candle")
    elif "price" in a:
        if set(a) - {"price"} - extra:
            raise FeedbackError(f"{what}: a price anchor has price")
        _num(a["price"], f"{what} price")
    else:
        raise FeedbackError(f"{what}: names a zone, a candle or a price")
    if "from_cue" in a and not isinstance(a["from_cue"], bool):
        raise FeedbackError(f"{what}: from_cue is true / false")
    return a


def _anchor_on_tape(ix: sc.TapeIndex, a: dict, k: int, what: str):
    """No look-ahead in what an entry records (landing review 2026-12-23): a zone known at the entry's clock step k,
    its `as_of` exactly the zone's state at k; a candle on the tape that has opened by the entry's clock reading."""
    try:
        if "zone" in a:
            z = ix.element("zone", a["zone"], a["base"], what)
            snap = ix.zone_as_of(z, k)
            if snap is None:
                raise FeedbackError(f"{what}: {z['label']} is not known at {ix.clock(k)} (known from {ix.clock(z['known_k'])})")
            if a["as_of"] != snap:
                raise FeedbackError(f"{what}: as_of {a['as_of']} is not {z['label']}'s state at {ix.clock(k)} ({snap})")
        elif "candle" in a:
            t = sc.parse_time(a["candle"], f"{what} candle")
            if t not in (ix.m15_opens if a["tf"] == "M15" else ix.h1_opens):
                raise FeedbackError(f"{what}: no {a['tf']} candle opening {a['candle']} on the tape")
            if t >= ix.m15_open[k] + sc.M15_SECONDS:
                raise FeedbackError(f"{what}: the {a['tf']} candle {a['candle']} has not opened at {ix.clock(k)}")
    except sc.ScenarioError as exc:
        raise FeedbackError(str(exc)) from None


def validate_entry(e, resolved: dict | None, tape: dict, tape_src: dict) -> dict:
    """An entry as the page posts it (PLAN_Y §7.5, §7.6) — returned unchanged, or FeedbackError with the reason.
    `resolved` = the case's resolved scenario (None for the inbox: notes only); `tape` = the page's tape, built from
    `tape_src` (the scenario's tape source, or the server's for the inbox) — the entry's clock, k and anchors are
    checked on it."""
    if not isinstance(e, dict):
        raise FeedbackError("the entry is a JSON object")
    common = {"case", "kind", "text", "clock", "k", "view", "anchors", "tape"}
    answer_only = {"cue", "cue_clock", "question", "options", "choice"}
    if set(e) - common - answer_only:
        raise FeedbackError(f"unknown field(s): {sorted(set(e) - common - answer_only)}")
    if common - set(e):
        raise FeedbackError(f"missing field(s): {sorted(common - set(e))}")
    if e["kind"] not in ("answer", "note"):
        raise FeedbackError("kind: 'answer' or 'note'")
    _str(e["text"], "text", MAX_TEXT, empty=True)
    sc.parse_time(e["clock"], "clock")
    if not isinstance(e["k"], int) or isinstance(e["k"], bool) or e["k"] < 0:
        raise FeedbackError("k: a clock step (integer >= 0)")
    v = e["view"]
    if not isinstance(v, dict) or v.get("tf") not in ("M15", "H1") or v.get("step") not in ("tf", "m15") \
            or not isinstance(v.get("layers"), dict) or set(v) != {"tf", "step", "layers"}:
        raise FeedbackError("view: {tf: M15|H1, step: tf|m15, layers: {...}}")
    if not all(isinstance(b, bool) for b in v["layers"].values()):
        raise FeedbackError("view.layers: true / false values")
    if not isinstance(e["anchors"], list) or len(e["anchors"]) > MAX_ANCHORS:
        raise FeedbackError(f"anchors: a list of at most {MAX_ANCHORS}")
    for i, a in enumerate(e["anchors"]):
        _anchor(a, f"anchor {i + 1}")
    t = e["tape"]
    if not isinstance(t, dict) or set(t) != {"kind", "save", "m15"}:
        raise FeedbackError("tape: {kind, save, m15}")
    _str(t["kind"], "tape.kind"); _str(t["save"], "tape.save"); _str(t["m15"], "tape.m15")
    if t != tape_src:
        raise FeedbackError(f"tape {t}: not this page's tape ({tape_src})")
    ix = sc.TapeIndex(tape)
    if ix.k_of_close.get(sc.parse_time(e["clock"], "clock")) != e["k"]:
        raise FeedbackError(f"clock {e['clock']} / k {e['k']}: not one clock step on the tape")
    for i, a in enumerate(e["anchors"]):
        _anchor_on_tape(ix, a, e["k"], f"anchor {i + 1}")
    if e["kind"] == "note":
        if set(e) & answer_only:
            raise FeedbackError("a note has no cue / cue_clock / question / options / choice")
        if not e["text"].strip():
            raise FeedbackError("a note needs text")
        return e
    if resolved is None:
        raise FeedbackError("the inbox takes notes only")
    if answer_only - set(e):
        raise FeedbackError(f"an answer needs {sorted(answer_only - set(e))}")
    cue = next((c for c in resolved["cues"] if c["id"] == e["cue"]), None)
    if cue is None or cue["kind"] != "question":
        raise FeedbackError(f"cue {e['cue']!r}: not a question of case {resolved['id']}")
    if e["cue_clock"] != cue["clock"] or e["question"] != cue["text"] or e["options"] != cue["options"]:
        raise FeedbackError(f"cue {e['cue']!r}: cue_clock / question / options do not match the scenario")
    if e["k"] < cue["k"]:
        raise FeedbackError(f"an answer is written at or after its question's moment ({cue['clock']}), not {e['clock']}")
    if not isinstance(e["choice"], list) or any(c not in cue["options"] for c in e["choice"]) \
            or len(set(e["choice"])) != len(e["choice"]) or (len(e["choice"]) > 1 and not cue["multi"]):
        raise FeedbackError(f"choice {e['choice']!r}: not among the question's options")
    if not e["choice"] and not e["text"].strip():
        raise FeedbackError("an answer needs a choice or text")
    return e


def append_entry(casebook: Path, entry: dict, now: datetime | None = None, inbox_tape: dict | None = None) -> dict:
    """Validate + append one entry to its case's feedback.jsonl; the server sets `id` and `written_at`.
    `inbox_tape` = the full-window replay's tape source (the server's), against which an inbox note is checked."""
    case_id = entry.get("case") if isinstance(entry, dict) else None
    d = case_dir(casebook, case_id if isinstance(case_id, str) else "")
    if case_id == INBOX:
        if inbox_tape is None:
            raise FeedbackError("the inbox takes notes made on the full-window replay (no replay tape given)")
        save, m15 = sc.tape_paths(dict(tape=inbox_tape), ROOT)
        tape, resolved, src = build_tape(save, m15, None), None, inbox_tape
    else:
        tape, resolved = resolved_case(casebook, case_id)
        src = resolved["tape"]
    validate_entry(entry, resolved, tape, src)
    now = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    with _append_lock:
        p = d / "feedback.jsonl"
        n = len(read_feedback(d)) + 1
        stored = dict(id=f"{now:%Y%m%dT%H%M%SZ}-{n}", case=case_id, written_at=now.isoformat(timespec="seconds"),
                      **{k: v for k, v in entry.items() if k != "case"})
        if p.is_file() and p.stat().st_size and not p.read_bytes().endswith(b"\n"):
            raise FeedbackError(f"{p} does not end with a newline — refusing to append (check the file by hand)")
        with open(p, "ab") as f:                  # binary: '\n' on every OS, one line per entry, never rewritten
            f.write((json.dumps(stored, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8"))
    return stored


# ---------------------------------------------------------------- status / index / build
def case_summary(casebook: Path, case_id: str) -> dict:
    """One case's line for the home page / INDEX / status; a case that cannot be read gets an `error` (it never takes
    the others down — landing review 2026-12-23)."""
    try:
        return _case_summary(casebook, case_id)
    except (ValueError, OSError) as exc:         # FeedbackError / ScenarioError / a JSON or encoding error
        return dict(id=case_id, meta={}, entries=0, unfiled=[], title=f"UNREADABLE: {exc}", questions=0,
                    answered=0, error=str(exc))


def _case_summary(casebook: Path, case_id: str) -> dict:
    d = casebook / case_id
    md = (d / "case.md").read_text(encoding="utf-8") if (d / "case.md").is_file() else ""
    meta, _ = parse_front_matter(md)
    fb = read_feedback(d)
    filed = filed_ids(md)
    out = dict(id=case_id, meta=meta, entries=len(fb), unfiled=[e for e in fb if e.get("id") not in filed])
    if case_id != INBOX:
        scn = sc.load(d / "scenario.json")
        if not isinstance(scn, dict) or not isinstance(scn.get("cues"), list):
            raise sc.ScenarioError(f"{d / 'scenario.json'}: not a scenario (an object with a 'cues' list)")
        qs = {c.get("id"): c for c in scn["cues"] if isinstance(c, dict) and c.get("kind") == "question"}
        answered = {e.get("cue") for e in fb if e.get("kind") == "answer" and e.get("cue") in qs   # its wording now
                    and e.get("question") == qs[e["cue"]].get("text") and e.get("options") == qs[e["cue"]].get("options")}
        out.update(title=meta.get("title") or str(scn.get("title", "")), questions=len(qs), answered=len(answered))
    else:
        out.update(title="Notes made outside a case", questions=0, answered=0)
    return out


def status(casebook: Path) -> list[str]:
    lines = []
    for cid in case_ids(casebook) + ([INBOX] if (casebook / INBOX).is_dir() else []):
        s = case_summary(casebook, cid)
        if s.get("error"):
            lines.append(f"[error] {cid}: {s['error']} — its entries cannot be listed until this is fixed")
        for e in s["unfiled"]:
            lines.append(f"[unfiled] {cid} {e.get('id')} ({e.get('kind')}, clock {e.get('clock')}):")
            lines.append("  " + json.dumps(e, ensure_ascii=False))
    return lines or ["[casebook] every entry is filed"]


def write_index(casebook: Path) -> Path:
    rows: dict[str, list[str]] = {}
    for cid in case_ids(casebook):
        s = case_summary(casebook, cid)
        m = s["meta"]
        for topic in [t.strip() for t in m.get("topic", "untagged").split(",") if t.strip()] or ["untagged"]:
            rows.setdefault(topic, []).append(
                f"| [{cid}]({cid}/case.md) | {s['title']} | {m.get('pair', '')} | {m.get('tf', '')} | "
                f"{m.get('status', '')} | {m.get('chosen', '')} | {s['answered']} / {s['questions']} | "
                f"{s['entries']} | {len(s['unfiled'])} |")
    inbox = case_summary(casebook, INBOX) if (casebook / INBOX).is_dir() else None
    out = ["# Casebook index", "",
           "Generated by `python -m engine_v2.replay_viewer.casebook index` — do not edit by hand. The rules:",
           "[README.md](README.md). Play a case: `python -m engine_v2.replay_viewer.serve`, then http://127.0.0.1:8765/.",
           ""]
    for topic in sorted(rows):
        out += [f"## {topic}", "",
                "| Case | Title | Pair | TF | Status | How chosen | Questions answered | Entries | Unfiled |",
                "|---|---|---|---|---|---|---|---|---|", *rows[topic], ""]
    if inbox:
        out += ["## Inbox (notes made outside a case)", "",
                f"{inbox['entries']} entries, {len(inbox['unfiled'])} unfiled — [_inbox/case.md](_inbox/case.md).", ""]
    p = casebook / "INDEX.md"
    p.write_bytes("\n".join(out).encode("utf-8"))
    return p


def build_page(casebook: Path, case_id: str, mode: str) -> str:
    """A case's page: the tape + the resolved scenario + its feedback so far; mode 'served' | 'disk'."""
    tape, resolved = resolved_case(casebook, case_id)
    ctx = dict(mode=mode, case=case_id, scenario=resolved, feedback=read_feedback(casebook / case_id),
               tape_src=resolved["tape"])
    return page_html(tape, ctx)


def main():
    sys.stdout.reconfigure(encoding="utf-8")       # a Windows console / pipe defaults to cp1252
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("status", "index", "build"))
    ap.add_argument("case", nargs="?")
    ap.add_argument("--casebook", type=Path, default=CASEBOOK)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    if a.command == "status":
        print("\n".join(status(a.casebook)))
    elif a.command == "index":
        print(f"[casebook] -> {write_index(a.casebook)}")
    else:
        if not a.case:
            ap.error("build needs a case id")
        tape, resolved = resolved_case(a.casebook, a.case)
        print("\n".join(sc.report(resolved)))
        out = a.out or ROOT / "artifacts" / "replay" / f"{a.case}.html"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(build_page(a.casebook, a.case, "disk"), encoding="utf-8")
        print(f"[casebook] -> {out} ({out.stat().st_size / 1e6:.2f} MB, read-only)")


if __name__ == "__main__":
    main()
