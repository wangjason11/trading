# The casebook — replays with their questions, answers and notes

The shared workspace of the replay viewer (`plans/PLAN_Y_replay_viewer.md` §6, agreed by the user 2026-12-20; the
design: §7.1). Claude shows a point AS IT HAPPENS in a replay; the question sits on the chart at the candle / zone it
is about; the user answers there; the answer is saved here with its moment; Claude files it into the docs.

## A case

`<case-id>/` — a descriptive lowercase slug (`viewer-demo-h1-reversal`, `oq19-stop-beyond-outer-edge`), never a bare
number:

| File | Written by | What |
|---|---|---|
| `scenario.json` | Claude | the replay: its tape source, start / end, view settings and cues (notes + questions at their moments, pinned to candles / zones / prices) — the format: PLAN_Y §7.3 |
| `feedback.jsonl` | the user, through the viewer | one JSON line per answer or note, appended by the local server, **never edited** (a re-answer is a new line; the latest counts) — the fields: PLAN_Y §7.5 |
| `case.md` | Claude | front matter (below), what the case shows, the decisions it fed, and `## Filed` — where each entry went |

`case.md` front matter, flat `key: value` lines between `---` lines:

```
---
title: <one line>
topic: <comma-separated: viewer, OQ-19, zone-strength, …>
pair: NZD_USD
tf: M15
status: provisional        (until the no-look-ahead check — PLAN_Y stage 2 — passes; then trusted)
chosen: <how this case was chosen: "finder hit 3 of 41 (<query>)" or "hand-picked: <why this one>">
created: YYYY-MM-DD
---
```

`chosen` is required (PLAN_Y §6.2, "census before case"): a library of hand-picked examples is evidence that overfits,
so every case says how it was picked.

`_inbox/` — notes the user makes OUTSIDE a case (the full-window replay); Claude turns each into a case or files it.

## Playing a case

```
python -m engine_v2.replay_viewer.serve          (repo root; leave it running — Ctrl+C stops it)
```

then open http://127.0.0.1:8765/ — the casebook home lists every case; a click plays it. A link straight to a cue:
`http://127.0.0.1:8765/case/<case-id>#cue=<cue-id>`. A page opened from a file (`casebook build`) plays but is
read-only.

## Filing (Claude, at every session start and at every checkpoint)

1. `python -m engine_v2.replay_viewer.casebook status` — every entry not yet filed, in full.
2. File each entry where it belongs (the thesis, a plan's decision record, GOTCHAS / LANDMINES, the viewer's defaults)
   — the user's words verbatim + why it matters, as every decision is filed.
3. Add its line under `## Filed` in the case's `case.md` — `- <entry id> → <doc §> (<commit>)` — in the SAME commit
   as the doc it went to.
4. `python -m engine_v2.replay_viewer.casebook index` — rewrites `INDEX.md`.
