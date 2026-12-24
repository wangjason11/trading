"""PLAN_Y stage 1b — a SCENARIO (PLAN_Y §7.3): load one, validate it against its tape, resolve every cue's moment and
pins into the form the viewer page plays.

A scenario is a JSON file (the user's decision D1) — `engine_v2/casebook/<case-id>/scenario.json`. Every time string
is UTC `YYYY-MM-DD HH:MM`. `start` / `end` / a cue's `clock` are CLOCK READINGS — the moment an M15 candle closes, as
the viewer's clock bar shows it; a pinned candle is named by its OPEN time, as the chart's time axis labels it.

A cue fires either at a `clock` reading or `on` a zone's change (D3a), resolved here from the tape so the cue follows
its zone on another tape / logic variant:
  known    -> the element's known moment          bounds   -> its n-th bound change (n >= 1)
  active   -> the start of its n-th active stretch inactive -> the end of its n-th stretch that is not its end
  ended    -> its end
Every failure raises ScenarioError naming the cue — a scenario that does not resolve is never played.
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

TIME_RE = re.compile(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}$")
SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9-]*$")
M15_SECONDS = 900
CHANGES = ("known", "bounds", "active", "inactive", "ended")
VIEW_DEFAULTS = dict(tf="M15", step="tf", speed=16, pause_on_notes=True, zoom=160,
                     # the page's boxes: events = the dots; ms_lines = the lines; moment_marks = the diamonds at the
                     # confirmations; collapsed = zones confirmed and ended on one candle (PLAN_Y §9.3, §9.4); a zone
                     # filter is split by role: parent | sub (§9.4b)
                     layers=dict(H1=True, M15=True, CTS_parent=True, CTS_sub=False, ended_parent=False, ended_sub=False,
                                 collapsed_parent=False, collapsed_sub=False, events=True, ms_lines=True,
                                 ended_sub_lines=False, moment_marks=False))
SPEEDS = (0.5, 1, 2, 4, 8, 16, 32, 64, 128)


class ScenarioError(ValueError):
    pass


def parse_time(s, what: str) -> int:
    """A strict UTC `YYYY-MM-DD HH:MM` -> epoch seconds."""
    if not isinstance(s, str) or not TIME_RE.match(s):
        raise ScenarioError(f"{what}: {s!r} is not a UTC time 'YYYY-MM-DD HH:MM'")
    try:
        return int(datetime.strptime(s, "%Y-%m-%d %H:%M").replace(tzinfo=timezone.utc).timestamp())
    except ValueError as exc:
        raise ScenarioError(f"{what}: {s!r} is not a valid time ({exc})") from None


def fmt(epoch: int) -> str:
    return datetime.fromtimestamp(epoch, timezone.utc).strftime("%Y-%m-%d %H:%M")


class TapeIndex:
    """Lookups on a tape (export_tape.build_tape): clock readings, candles, elements by label."""

    def __init__(self, tape: dict):
        self.tape = tape
        self.m15_open = [b[0] for b in tape["m15"]]
        self.k_of_close = {t + M15_SECONDS: k for k, t in enumerate(self.m15_open)}
        self.m15_opens = set(self.m15_open)
        self.h1_opens = {b[0] for b in tape["h1"]}
        self.by_label: dict[tuple[str, str], list[dict]] = {}
        for e in tape["elements"]:
            self.by_label.setdefault((e["type"], e["label"]), []).append(e)

    def clock(self, k: int) -> str:
        return fmt(self.m15_open[k] + M15_SECONDS)

    def zone_as_of(self, z: dict, k: int) -> dict | None:
        """A zone's state as of clock step k — the page's `zoneAsOf` (viewer_template.html), the snapshot a feedback
        anchor records (D4 4b); None while the zone is not known yet."""
        if z["known_k"] > k:
            return None
        ended = z["end_k"] is not None and z["end_k"] <= k
        active = any(a <= k and (b is None or k < b) for a, b in z["active"]) and not ended
        top, bottom = [s for s in z["steps"] if s[0] <= k][-1][2:4]
        inner, outer = (top, bottom) if z["side"] == "buy" else (bottom, top)
        return dict(known=self.clock(z["known_k"]), active=active, ended=ended, inner=inner, outer=outer)

    def k_at(self, s, what: str) -> int:
        t = parse_time(s, what)
        if t not in self.k_of_close:
            raise ScenarioError(f"{what}: {s} is not an M15 close on the tape (a clock reading = a candle's open + 15 min)")
        return self.k_of_close[t]

    def element(self, kind: str, label, base, what: str) -> dict:
        if not isinstance(label, str):
            raise ScenarioError(f"{what}: the {kind} label must be a string")
        found = self.by_label.get((kind, label), [])
        if base is not None:
            t = parse_time(base, f"{what} base")
            found = [e for e in found if (e["left_time"] if kind == "zone" else e["time"]) == t]
        if not found:
            raise ScenarioError(f"{what}: no {kind} {label!r}" + (f" with base {base}" if base else "") + " on the tape")
        if len(found) > 1:
            raise ScenarioError(f"{what}: {len(found)} {kind}s are labelled {label!r} — give 'base' (its base candle)")
        return found[0]


def _moment_on(ix: TapeIndex, on, what: str) -> int:
    if not isinstance(on, dict):
        raise ScenarioError(f"{what}: 'on' must be an object")
    if "zone" not in on:
        raise ScenarioError(f"{what}: 'on' names a 'zone' (stage 1b: zones only)")
    kind = "zone"
    unknown = set(on) - {kind, "base", "change", "n"}
    if unknown:
        raise ScenarioError(f"{what}: unknown key(s) in 'on': {sorted(unknown)}")
    change, n = on.get("change"), on.get("n", 1)
    if change not in CHANGES:
        raise ScenarioError(f"{what}: 'change' must be one of {CHANGES}")
    if "n" in on and change in ("known", "ended"):
        raise ScenarioError(f"{what}: 'n' counts bounds / active / inactive changes — a zone is known and ends once")
    if not isinstance(n, int) or isinstance(n, bool) or n < 1:
        raise ScenarioError(f"{what}: 'n' must be an integer >= 1")
    e = ix.element(kind, on[kind], on.get("base"), what)
    if change == "known":
        return e["known_k"]
    if change == "ended":
        if e["end_k"] is None:
            raise ScenarioError(f"{what}: {e['label']} never ends on the tape")
        return e["end_k"]
    if change == "bounds":        # the n-th distinct moment AFTER the zone is known (steps before it are clamped to it)
        changes = sorted({s[0] for s in e["steps"] if s[0] > e["known_k"]})
        if len(changes) < n:
            raise ScenarioError(f"{what}: {e['label']} has {len(changes)} bound change(s) after it is known, not {n}")
        return changes[n - 1]
    if change == "active":
        if len(e["active"]) < n:
            raise ScenarioError(f"{what}: {e['label']} has {len(e['active'])} active stretch(es), not {n}")
        return e["active"][n - 1][0]
    # change == "inactive": a stretch ends at a deactivation or at the zone's end; one exactly AT the end is the end
    ends = [s[1] for s in e["active"] if s[1] is not None and s[1] != e["end_k"]]
    if len(ends) < n:
        raise ScenarioError(f"{what}: {e['label']} turns inactive {len(ends)} time(s) before its end, not {n}")
    return ends[n - 1]


def _pins(ix: TapeIndex, pin, what: str, k: int) -> list[dict]:
    """A cue's pins, each knowable at the cue's moment k: a zone known by then, a candle opened by then (no look-ahead;
    the library would otherwise snap a marker to the nearest bar silently)."""
    if pin is None:
        return []
    out = []
    for i, p in enumerate(pin if isinstance(pin, list) else [pin]):
        w = f"{what} pin {i + 1}"
        if not isinstance(p, dict):
            raise ScenarioError(f"{w}: a pin is an object")
        if "zone" in p:
            if set(p) - {"zone", "base"}:
                raise ScenarioError(f"{w}: a zone pin has only 'zone' and 'base'")
            z = ix.element("zone", p["zone"], p.get("base"), w)
            if z["known_k"] > k:
                raise ScenarioError(f"{w}: {z['label']} is known only at {ix.clock(z['known_k'])}, after the cue")
            out.append(dict(type="zone", id=z["id"]))
        elif "candle" in p:
            if set(p) - {"candle", "tf"}:
                raise ScenarioError(f"{w}: a candle pin has only 'candle' and 'tf'")
            tf = p.get("tf", "M15")
            t = parse_time(p["candle"], w)
            if tf not in ("M15", "H1") or t not in (ix.m15_opens if tf == "M15" else ix.h1_opens):
                raise ScenarioError(f"{w}: no {tf} candle opening {p['candle']} on the tape")
            if t >= ix.m15_open[k] + M15_SECONDS:
                raise ScenarioError(f"{w}: the {tf} candle {p['candle']} has not opened by the cue's moment {ix.clock(k)}")
            out.append(dict(type="candle", t=t, tf=tf))
        elif "price" in p:
            if set(p) - {"price", "label"}:
                raise ScenarioError(f"{w}: a price pin has only 'price' and 'label'")
            if not isinstance(p["price"], (int, float)) or isinstance(p["price"], bool):
                raise ScenarioError(f"{w}: 'price' must be a number")
            out.append(dict(type="price", p=float(p["price"]), label=str(p.get("label", ""))))
        else:
            raise ScenarioError(f"{w}: a pin names a 'zone', a 'candle' or a 'price'")
    return out


def _text(v, what: str) -> str:
    if not isinstance(v, str) or not v.strip():
        raise ScenarioError(f"{what} must be a non-empty string")
    return v


def resolve(scn: dict, tape: dict) -> dict:
    """The scenario as the page plays it: every moment a clock step k, every pin an element id / epoch / price."""
    ix = TapeIndex(tape)
    for key in ("id", "title", "tape", "start", "end", "cues"):
        if key not in scn:
            raise ScenarioError(f"the scenario has no '{key}'")
    unknown = set(scn) - {"id", "title", "tape", "start", "end", "view", "cues"}
    if unknown:
        raise ScenarioError(f"unknown scenario key(s): {sorted(unknown)}")
    if not isinstance(scn["id"], str) or not SLUG_RE.match(scn["id"]):
        raise ScenarioError(f"id {scn['id']!r}: a lowercase slug (letters, digits, '-')")
    start_k, end_k = ix.k_at(scn["start"], "start"), ix.k_at(scn["end"], "end")
    if end_k <= start_k:
        raise ScenarioError("'end' must be after 'start'")
    view = dict(VIEW_DEFAULTS, layers=dict(VIEW_DEFAULTS["layers"]))
    v = scn.get("view", {})
    unknown = set(v) - set(VIEW_DEFAULTS)
    if unknown:
        raise ScenarioError(f"unknown view key(s): {sorted(unknown)}")
    view.update({a: b for a, b in v.items() if a != "layers"})
    if set(v.get("layers", {})) - set(VIEW_DEFAULTS["layers"]):
        raise ScenarioError(f"unknown layer(s): {sorted(set(v['layers']) - set(VIEW_DEFAULTS['layers']))}")
    view["layers"].update(v.get("layers", {}))
    if view["tf"] not in ("M15", "H1") or view["step"] not in ("tf", "m15") \
            or isinstance(view["speed"], bool) or view["speed"] not in SPEEDS \
            or not isinstance(view["pause_on_notes"], bool) \
            or not isinstance(view["zoom"], int) or isinstance(view["zoom"], bool) or view["zoom"] < 1 \
            or not all(isinstance(b, bool) for b in view["layers"].values()):
        raise ScenarioError(f"view {view}: tf M15|H1, step tf|m15, speed one of {SPEEDS}, pause_on_notes true / false, "
                            f"zoom an integer >= 1, every layer true / false")

    cues, ids = [], set()
    for i, c in enumerate(scn["cues"]):
        if not isinstance(c, dict):
            raise ScenarioError(f"cue {i + 1}: a cue is an object")
        what = f"cue {i + 1} ({c.get('id', '?')})"
        unknown = set(c) - {"id", "kind", "clock", "on", "pin", "title", "text", "options", "multi", "recommend", "pause"}
        if unknown:
            raise ScenarioError(f"{what}: unknown key(s) {sorted(unknown)}")
        if not isinstance(c.get("id"), str) or not SLUG_RE.match(c["id"]) or c["id"] in ids:
            raise ScenarioError(f"{what}: 'id' must be a unique lowercase slug")
        ids.add(c["id"])
        if c.get("kind") not in ("note", "question"):
            raise ScenarioError(f"{what}: 'kind' is 'note' or 'question'")
        if ("clock" in c) == ("on" in c):
            raise ScenarioError(f"{what}: exactly one of 'clock' / 'on'")
        k = ix.k_at(c["clock"], what) if "clock" in c else _moment_on(ix, c["on"], what)
        if not start_k <= k <= end_k:
            raise ScenarioError(f"{what}: its moment {ix.clock(k)} is outside start..end ({scn['start']} .. {scn['end']})")
        cue = dict(id=c["id"], kind=c["kind"], k=k, clock=ix.clock(k), title=_text(c.get("title"), f"{what} title"),
                   text=_text(c.get("text"), f"{what} text"), pins=_pins(ix, c.get("pin"), what, k),
                   on=c.get("on"), order=i)
        if c["kind"] == "question":
            opts = c.get("options")
            if not isinstance(opts, list) or not 2 <= len(opts) <= 6 \
                    or any(not isinstance(o, str) or not o.strip() for o in opts) or len(set(opts)) != len(opts):
                raise ScenarioError(f"{what}: 'options' = 2-6 distinct non-empty strings (every candidate, the user's rule)")
            if not isinstance(c.get("multi", False), bool):
                raise ScenarioError(f"{what}: 'multi' is true / false")
            rec = c.get("recommend")
            if not isinstance(rec, dict) or set(rec) != {"option", "why"} or rec["option"] not in opts:
                raise ScenarioError(f"{what}: 'recommend' = {{'option': <one of the options>, 'why': <one line>}}")
            if "pause" in c:
                raise ScenarioError(f"{what}: a question always pauses — no 'pause'")
            cue.update(options=opts, multi=c.get("multi", False),
                       recommend=dict(option=rec["option"], why=_text(rec["why"], f"{what} recommend.why")))
        else:
            if "options" in c or "multi" in c or "recommend" in c:
                raise ScenarioError(f"{what}: a note has no 'options' / 'multi' / 'recommend'")
            if "pause" in c and c["pause"] is not True:
                raise ScenarioError(f"{what}: 'pause' can only be true (a note that pauses even with the checkbox off)")
            cue.update(pause=c.get("pause", False))
        cues.append(cue)
    cues.sort(key=lambda c: (c["k"], c["order"]))
    for n, c in enumerate(cues, 1):
        c["n"] = n
    return dict(id=scn["id"], title=_text(scn["title"], "title"), tape=scn["tape"], start_k=start_k, end_k=end_k,
                start=ix.clock(start_k), end=ix.clock(end_k), view=view, cues=cues)


def load(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        try:
            return json.load(f)
        except json.JSONDecodeError as exc:
            raise ScenarioError(f"{path}: not valid JSON ({exc})") from None


def tape_paths(scn: dict, root: Path) -> tuple[Path, Path]:
    """The scenario's tape source (§6 addition: a field). Stage 1b: a save + the M15 frame, repo-relative."""
    src = scn.get("tape")
    if not isinstance(src, dict) or set(src) != {"kind", "save", "m15"} or src["kind"] != "save":
        raise ScenarioError("'tape' = {'kind': 'save', 'save': <save dir>, 'm15': <M15 frame csv>} (stage 1b; stage 2 adds "
                            "'kind': 'run')")
    save, m15 = root / src["save"], root / src["m15"]
    if not save.is_dir() or not m15.is_file():
        raise ScenarioError(f"tape source not found: {save} / {m15}")
    return save, m15


def report(resolved: dict) -> list[str]:
    """One line per cue: its resolved clock reading (printed by every build — PLAN_Y §7.3)."""
    lines = [f"[scenario] {resolved['id']}: {resolved['start']} (k {resolved['start_k']}) .. {resolved['end']} "
             f"(k {resolved['end_k']}), {len(resolved['cues'])} cues"]
    for c in resolved["cues"]:
        how = f"on {c['on']}" if c["on"] else "clock"
        lines.append(f"[scenario]   {c['n']:>2} {c['clock']} (k {c['k']}) {c['kind']:<8} {c['id']}  [{how}]")
    return lines
