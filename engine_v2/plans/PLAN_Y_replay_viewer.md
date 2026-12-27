# PLAN_Y — The live-style replay viewer (Week 9 Part 2a)

**Status:** stage 1 (the prototype) BUILT and REVIEWED 2026-12-19 (the user: "exactly what I'm looking for"); §6 — the guided replay and the case library — AGREED 2026-12-20 with two additions; **stage 1b (guided scenarios + feedback) BUILT 2026-12-20** (§7) and ACCEPTED 2026-12-23 (§8.1); **stage 1c** (the user's feedback, §8) BUILT 2026-12-24 (§9; as built + results: §9.10), played by the user the same day; the zone filters split parent / sub (the user, §9.4b) BUILT 2026-12-24; **stage 2 ⇧ OPEN** (§10): step 1, the measurement, DONE 2026-12-24 (§10.1: 503 of 998 hourly re-runs differ from the replay, five kinds; shown in the case `stage2-replay-vs-rerun`); NEXT: the design points one kind at a time (§10.2; the first two ANSWERED 2026-12-24, §10.3 / §10.4; the third ANSWERED, §10.5; the fourth ANSWERED, §10.6 + the user's real-time watch rule §10.6b + their watch sets §10.6c, three points asked there; next: the fifth, the window's first structure), then the plan.

## 1. Why (the user, 2026-12-19)

The user asked for an "integrated visualization system / engine that mimics live trading scenarios & environment":
every example SHOWN as it would unfold live, candle by candle, instead of described by candle index ("show, don't
tell" — verbatim in `strategy/BUILD_REMINDERS.md`, addendum 2026-12-19). "This should look maybe like something
similar to TradingView where depending on the TF we are operating in, each new candle can / would appear as the time
unit passes"; patterns, market structure, zone triggers and activation "in sync". It comes BEFORE the thesis baseline
questions continue (Appendix B: OQ-1…4 re-opened as provisional on 2026-12-19; OQ-19, the stop-loss / take-profit spec,
added).

## 2. Decisions (the user, 2026-12-19 — "Plan + TradingView library")

- **The renderer:** TradingView's open-source charting library, Lightweight Charts™ (npm `lightweight-charts` 5.4.0,
  Apache-2.0), vendored in `engine_v2/replay_viewer/vendor/`; a standalone HTML page (no server; opens by double-click).
  Its attribution requirement (a link to tradingview.com) is met by the chart's `attributionLogo` (left on). The
  existing Plotly charts stay as they are — the full-window views.
- **How the replay knows what was knowable:** the AS-OF TAPE. One engine run; every element carries the clock moment
  it became known and each later state change (bounds, active / inactive, end); the viewer reveals and updates elements
  as the clock passes those moments. NOT a re-run per candle (~1 min × ~4,200 M15 candles). The tape's correctness is
  checked against cut-off re-runs at sampled moments (stage 2) — a mismatch is a look-ahead or a missing stamp.
- **The clock** = the finest candles loaded (M15 now; M5 once Part 2a's 5M candles exist). Clock step `k` = "M15
  candle k has CLOSED". Viewing H1 while the clock steps M15: the current H1 candle builds up across its four steps,
  as on TradingView; H1 elements change only at H1 closes. OANDA serves historical candles (down to 5 s), not ticks.
- **An element known late is drawn where it belongs:** e.g. a BOS zone appears at its confirmation, its box starting
  at its base candle — what a live platform does. Refined by the user 2026-12-23 (§8.1 item 1c-1, to build in stage
  1c): the part before the known moment is an outline, unshaded — the fill only where the zone is active (the charts'
  rule).
- Every engine element type eventually; style values from `charting/style_registry.py` so the colours match.

## 3. Stages (each one something the user looks at)

1. **Prototype on S_X1** (this session): H1 + M15 candles with the forming H1 candle; play / pause / step / speed,
   the TF switch, jump to a time or index; CTS / BOS events and KL / POI zones appearing, updating (bounds as of the
   clock, POI active / inactive) and ending at their recorded moments. The tape is built from a SAVE (the S_X1 CSVs +
   `plans/thesis_oq_inputs/m15_candles_S_X1.csv`), a prototype shortcut. **Acceptance:** the user's review of the look
   and the controls — chart rules need a rendered example before they are locked.
2. **The full as-of tape + the no-look-ahead check** ⇧ (its design: escalation candidate — the escalation model at `high`):
   the tape exported from the run itself (`run_replay` / the orchestrator's attrs + events), every element type's
   knowable-from stamp audited (the scope: §7.1 D6); the check re-runs the pipeline on data cut at sampled moments and compares with the
   tape's state there. Absorbs Part 2a's "zones as of candle t" + "the causality test"; the stable zone IDs land here.
3. **Full coverage:** candle patterns, imbalances, fibs, wave candles, WVMI, proximity triggers, the sub lifecycle;
   hovers as of the clock; 5M candles (Part 2a).
4. **The trade layer** (after OQ-19 and the first simulator, Part 2b): entry windows opening / closing, the lock, the
   fill, the stop / TP, the R — every rule option switchable, so each baseline question is re-asked by PLAYING its
   options on the example.

## 4. Stage 1 — the prototype

Code: `engine_v2/replay_viewer/` — `export_tape.py` (the tape + the self-contained HTML), `viewer_template.html`
(the page; the library and the tape are inlined into the output so it opens from disk), `vendor/` (the library + its
LICENSE). Output: `artifacts/replay/<name>.html` (gitignored like every artifact).

Recorded moments the prototype takes as given (stage 2 verifies them): a KL zone is known at `meta["confirmed_idx"]`,
its bounds change at each `bounds_steps[*].expanded_idx` (never before the confirmation), it ends at `end_idx`; a POI
is known at its FIRST activation in `activation_history` (none → not drawn), which also gives its active / inactive
stretches (stage 1 read `confirmed_idx`, its LAST activation: wrong, §8.3); an event is known at its `ev.idx` (= the moment, Plan E). An H1 index `i` maps to the clock at
the close of its hour's last M15 candle (`_map_parent_idx_to_m15_hour_end`'s rule); a sub's indices are M15 frame
indices (checked: 80 / 80 base / IC index-time pairs, `plans/thesis_oq_inputs/fetch_m15_frame.py`). A KL zone with
an empty `activation_history` (confirmed and ended on the same candle) is not drawn.

## 5. Log

- 2026-12-19 — the plan agreed by the user ("Plan + TradingView library"); stage 1 started.
- 2026-12-19 — **stage 1 BUILT**, awaiting the user's review: `python -m engine_v2.replay_viewer.export_tape --save
  artifacts/commits/week9-entries-decisions/20261028_195331_ebbf223 --m15
  engine_v2/plans/thesis_oq_inputs/m15_candles_S_X1.csv` → `artifacts/replay/replay_S_X1.html` (0.53 MB). Tape: 4,228
  M15 / 1,058 H1 candles, 59 zones (H1 8, M15 51), 86 events; the engine's H1 candles = the M15 aggregation (0 differ);
  14 zones not drawn (12 KL zones confirmed and ended on one candle — the collapsed cycles — and 2 POIs never
  confirmed). A link opens a moment: `#t=2025-12-31 15:00&tf=M15` (or `#k=` / `#h1=`; `&unit=m15`, `&ended_sub=1` — any box by its layer name, §7.3 —,
  `&zoom=N`). Checked by headless Chrome renders + the suite (2,176 passed). Found while building:
  * **A look-ahead caught by the first render:** an event was first stamped "known at its moment" — but a structure's
    early history is built when the structure starts (an H1 structure after a reversal; a sub from `starting_idx` at
    its `start_idx`), so H1 structure 1's events showed on Dec 30–31, nine days before its reversal (Jan 9 12:00).
    Fixed: an event is known no earlier than its structure exists (the H1 structure's first KL confirmation; the
    sub's `start_idx`) and is drawn back on its own candle; the side panel marks it "built now, back-dated to …".
    31 of the 86 events are back-dated. Zones need no such floor — their `confirmed_idx` is already floored.
  * The library's `logicalToCoordinate` returns 0 for a fractional bar position: edges = whole bars ± half a bar.
  * Stage 2 must audit: a KL bound expansion's `expanded_idx` (some are `range_sync` back-fills — the moment the
    engine KNEW the expansion may be later than the candle it is stamped on); the zones' `confirmed_idx` floors; the
    POI activation toggles.
- 2026-12-19 — **the user's review of stage 1:** "This is a great prototype and exactly what I'm looking for." The
  walkthrough format (applied at once): the exact settings and the user's steps; a slow default speed (the speed
  list gains 0.5 / s, default 1 / s — rebuilt; the user 2026-12-24: default 16 / s); commentary live at its moment. And the vision: the replay as the
  shared workspace — §6 (verbatim: `strategy/BUILD_REMINDERS.md` "Addendum 2026-12-19 (2)").
- 2026-12-20 — **§6 AGREED** by the user, with Claude's two additions (a case records how it was chosen; the
  scenario's tape source is a field). Stage 1b's design points settled one at a time with the user → §7.1.
- 2026-12-20 — **stage 1b BUILT** (§7.2–§7.10; cold plan review §7.12): scenarios (`scenario.py`), the casebook
  (`casebook.py`, `engine_v2/casebook/`), the local server (`serve.py`), the cue layer in the page; the two demo
  cases. Engine code unchanged; the plain replay's tape byte-identical to stage 1's; suite 2,231 (+55); mutants 6 / 6;
  the end-to-end check 39 / 39 in headless Chrome. Play: `python -m engine_v2.replay_viewer.serve`, then
  http://127.0.0.1:8765/.
- 2026-12-23 — the landing review (1 lens, 197k tokens): 1 MUST (an entry could record a zone / candle not knowable
  at its clock), 4 SHOULD, 5 NIT fixed (§7.12); suite 2,253; mutants 12 / 12; the end-to-end check 48 / 48. One
  finding (the Script list shows upcoming cues' times + titles) put to the user.
- 2026-12-24 — **stage 1c BUILT and played by the user** (§9; results §9.10): the market-structure lines, fills only while
  active, collapsed zones, 20-candle skips, a POI known from its first activation; after playing, the user's final look in
  four short rounds (§9.4). Engine code unchanged. Next: stage 2 (§10).

## 6. AGREED 2026-12-20 — the guided replay and the case library

Proposed 2026-12-19; agreed by the user 2026-12-20 ("Agree + 2 additions", Claude's recommendation): §6 as written
plus the two additions marked **(added 2026-12-20)** in §6.1 and §6.2 — each case records how it was chosen; a
scenario names its tape source as a field.

The user's review of stage 1 and their vision, verbatim: `strategy/BUILD_REMINDERS.md` "Addendum 2026-12-19 (2)".
The replay becomes the shared workspace: Claude shows a point AS IT HAPPENS, the question sits on the chart at the
candle / zone it is about, the user answers there, the answer is saved with its moment, and a logic change is
replayed as a visual before / after. Claude's response: achievable with ordinary parts — the engine already produces
every element; the work is correctness (no look-ahead), identity across runs and the discipline of filing.

### 6.1 The parts

| Part | What it is | Status |
|---|---|---|
| Tape | one engine run (any pair / TF / window / logic variant) → every element with the moments it became known, changed and ended | have (stage 1); made exact in stage 2 |
| Scenario | a JSON file: which tape, the start / end moment, the view settings (TF, step unit, layers, speed) and CUES — at a moment, a note or a question pinned on the chart at a candle / zone / price; a question auto-pauses and waits. **(added 2026-12-20)** The tape source is a FIELD of the scenario (stage 1b: a save + the M15 frame; from stage 2: a run), so a case recorded now keeps working when stage 2 changes how the tape is built | new |
| Feedback | the user's answer or note at any moment, anchored to that moment + the elements selected, saved as a file in the repo. A page opened from disk cannot write files → a local server: `python -m engine_v2.replay_viewer.serve` (Python standard library, localhost only, no new dependency) | new |
| Casebook | `engine_v2/casebook/`: each case = scenario + the user's feedback + the decision it fed + the engine commit / save it ran on, tagged by topic (OQ-n, zone strength, …), with an index. Claude reads new feedback at every session start and files it (thesis, GOTCHAS / LANDMINES, the decision record) | new |
| Finder | a query over a run's output that lists EVERY window showing a pattern (e.g. an imbalance with a gap ≥ x pips inside an active zone) and writes a scenario per hit | new, one per topic when needed |
| A/B replay | the same scenario on two runs (the baseline and a logic variant): both drawn, the differences listed and cued | new, with the first logic variant |
| Regression | after a logic change, every case re-run; the cases whose outcome changed are flagged for review | later |

### 6.2 Design rules

- **Anchor to time + element identity, never a bare idx:** an idx shifts with the window start; a cue or feedback
  item anchored to the candle time and the element's stable ID (stage 2) can be found again in another run, window or
  logic variant.
- **The no-look-ahead check gates trust:** a case recorded before stage 2 passes is marked provisional. Its scope (the
  user 2026-12-23, §7.1 D6): the MS elements that change when we can / cannot act and anything with a lifecycle —
  not Claude's annotations of a replay.
- **Census before case:** a decision is checked on the finder's full population (later the backtest); the replay shows
  representative cases, including the ones that go against the proposed rule. A library of hand-picked examples is
  evidence that overfits. **(added 2026-12-20)** Every case records HOW it was chosen — "finder hit 3 of 41 (query
  …)" or "hand-picked: <why this one>" — so the selection stays visible in the library.
- **View-only vs engine changes (the user 2026-12-23, verbatim in `strategy/BUILD_REMINDERS.md` "Addendum
  2026-12-23"):** a change that only alters how the data is SHOWN stays in the viewer (no `/compare`); one that alters
  the logic, data, events, structures or logs is made in the ENGINE — every downstream output (the CSVs, the Plotly
  charts, the replay's tape) moves with it, through `/compare` + `/commit-save`. The viewer only reads a run's outputs.
- **The viewer inspects, the backtest measures:** parameter optimisation runs headless over many pairs / years (Week
  10); every backtest trade opens in the viewer.
- **The clock is candles, not ticks:** OANDA history goes down to 5-second candles; a finer clock (M5 / M1) where
  fills need it.

### 6.3 Proposed order (revises §3)

1. **Stage 1b — guided scenarios + feedback** (one session): the scenario format and cue playback (notes pinned on
   the chart, auto-pause on a question, a cue list to jump between), the local server, feedback files, the casebook
   folder + index. Demo: stage 1's two walkthroughs as scripted scenarios. Acceptance: the user plays both, answers a
   question in the viewer, and the answer lands in the repo.
2. **Stage 2 — the full tape + the no-look-ahead check** ⇧ (§3 stage 2; one or two sessions).
3. **The thesis questions resume IN the viewer:** OQ-19 (the stop-loss / take-profit spec), then OQ-1…6 re-asked as
   scenarios.
4. **Built when a question needs them:** finders (first: the entry windows for OQ-1…6; the imbalance gap for zone
   strength, Part 2d), the A/B replay (the first logic variant), full element coverage (§3 stage 3), the trade layer
   (§3 stage 4), other pairs / windows (an engine run per pair: config + the OANDA fetch).

Escalation: stage 2's design — the escalation model at `high`; everything else the default model at `xhigh` (always
the latest models, the user 2026-12-23 — the current versions: memory `feedback_token_budget.md` point 8); this
plan's agreement, then a cold plan review (multi-agent allowed: plan review).

## 7. Stage 1b — guided scenarios + feedback

### 7.1 Design decisions (the user, 2026-12-20 — one at a time, each with every option + Claude's recommendation)

The clock convention every decision below uses: **the clock reading** = the moment an M15 candle CLOSES (UTC), as the
viewer's clock bar shows it ("M15 #2992 closed 2025-12-31 02:15 UTC" = the candle that opened at 02:00 has closed); a
**candle** is named by its OPEN time, as the chart's time axis labels it.

**D1 — the scenario file format: JSON, one file per scenario** (the user 2026-12-20, Claude's recommendation).
Candidates shown: JSON; YAML (readable + comments, but PyYAML is not installed and the browser needs JSON anyway); a
Markdown "script" (cue headings + text — a custom parser, a malformed line silently becomes text); Python code
(computes moments, but code not data — hard to diff, finders cannot emit it). Why JSON: no new dependency, Python and
the browser read it natively, strict (a typo fails the build loudly), the same format as the feedback; the user
never writes the file by hand — the viewer's cue list shows the script readably. Fields: `id`, `title`, `tape`
(`save` + `m15` in stage 1b — the §6 addition), `start` / `end` (clock readings), `view` (`tf`, `step`, `speed`,
`layers`), `cues` (each `id`, `kind` note | question, its moment, `pin`, `text`, a question's `options`).

**D2 — where it lives: one folder per case under `engine_v2/casebook/`** (the user 2026-12-20, Claude's
recommendation). `casebook/<case-id>/` = `scenario.json` (Claude's) + `feedback.jsonl` (the user's answers and notes,
appended by the viewer, never edited) + `case.md` (what it shows, how it was chosen, tags, the decisions it fed, where
each answer was filed); `casebook/INDEX.md` generated from the case records; `casebook/README.md` the rules (how a case
is made, played, filed); the built page `artifacts/replay/<case-id>.html` (gitignored, rebuilt from the scenario + the
save). Tags from day one: topic, pair, TF, status (`provisional` until stage 2), how chosen; case IDs are descriptive
slugs, never bare numbers. Candidates not taken: scenarios split from the casebook by role (one case in two places);
each case in the asking plan's `*_inputs/` folder (no single index; a two-topic case has no home); feedback outside
git (fails the ask that feedback lands in the project files). A plan that asks a question links to its case — the
case folder IS that question's saved example + script (the `*_inputs/` rule, satisfied by the link).

**D3 — how a cue is anchored and shown** (the user 2026-12-20, Claude's recommendation on all three):
- **3a, when it fires — both forms:** `"on": {"zone": "<label>", "change": "known" | "bounds" | "active" | "inactive"
  | "ended"}` when the note is ABOUT that change (resolved from the tape at build time, so the cue moves with its
  element on another tape / logic variant — what the later A/B replay and regression need); `"clock": "<UTC clock
  reading>"` for everything else (e.g. price trading into a zone over hours). The build prints each resolved moment
  and FAILS if an `on` element is not on the tape. Not taken: `clock` only (a cue would not follow its element),
  `on` only (general observations have no element to hang on).
- **3b, how a note shows — a card at its pin:** a card on the chart next to the pinned candle / zone / price with a
  thin leader line, following the pin as the chart scrolls, docked at the chart's edge with an arrow when the pin is
  off-screen; it stays until the next cue fires or the user closes it. Not taken: text drawn on the canvas (no
  buttons, clutters), the side panel only (eyes travel), a subtitle banner.
- **3c, notes pausing — a "Pause at each note" checkbox, default ON** (a scenario may set its own default); a
  QUESTION always pauses and waits. Not taken: default OFF (two close cues — the first replaced unread), per-cue
  `pause` only.
- Built in any case (stated to the user with the question, not objected to): a cue's `pin` = one or more of a candle
  (its open time; a numbered marker above it; on the H1 view the H1 candle holding an M15 pin), a zone (its label; a
  thick outline), a price (a dashed line + label); the cue list at the top of the side panel — every cue in order,
  an upcoming one shows its title only (its text revealed at its moment), an answered question ✓, a click jumps
  there; stepping back before a cue hides its card; play always stops at an UNANSWERED question, never again at an
  answered one; a jump never stops at a cue.

**D4 — answering, commenting, and what is saved** (the user 2026-12-20, Claude's recommendation on all four):
- Built in any case (stated with the question): a question card = its options as buttons (single / multi-select per
  the question) + always a free-text box + Submit / Skip for now; a re-answer is a NEW entry (the latest counts, the
  history kept); **Add note** (button or key N) at any moment, with chart clicks attaching a zone (a click inside its
  box), a candle or a price (each listed in the box, removable); Claude never edits an entry — at every session start
  `python -m engine_v2.replay_viewer.casebook status` lists the unfiled feedback, Claude files each item (thesis,
  decision record, GOTCHAS …) and logs where in the case's `case.md`, by the entry's ID.
- **4a — `feedback.jsonl` per case, one JSON line per entry, append-only.** Not taken: one file per entry; Markdown
  appended to `case.md` (mixes the user's words with Claude's record, parsed unreliably).
- **4b — an attached zone records a SNAPSHOT as of the moment:** label + base candle + `as_of` (known since, active,
  inner, outer) — self-contained after a rebuild or a logic change; the regression's baseline. Not taken: the
  reference only.
- **4c — a replayed case shows the user's saved feedback at its moments** as the user's own cards (a different
  colour), behind a "Show my feedback" checkbox, default ON. Not taken: feedback in the file only.
- **4d — notes made outside a case go to `casebook/_inbox/feedback.jsonl`;** at the next session start Claude turns
  each into a case (a scenario around its moment) or files it. Not taken: the plain replay read-only.
- The entry's fields: `id` (UTC timestamp + a counter), `case`, `written_at`, `kind` (answer | note), `cue` (+ the
  question's text and the `choice` labels, copied — the entry reads without the scenario), `text`, `clock` + `k`,
  `view` (TF, step, layers), `anchors` (zone with `as_of` / candle with its TF / price), `tape` (save, M15 frame).

**D5 — the local server: `python -m engine_v2.replay_viewer.serve`** (the user 2026-12-20, Claude's recommendation).
Python standard library only (no new dependency), bound to 127.0.0.1 (default port 8765). `/` = the casebook home page
(every case: title, topic, status, answers saved, open questions; a click plays it); a case's page is built when it is
opened; each answer / note is appended as one line to that case's `feedback.jsonl` after validation (a known case,
valid JSON, a sane size; nothing outside `engine_v2/casebook/` is ever written). A page opened from disk still plays,
read-only, with a banner ("start the server to save your answers"). Either the user (their own terminal — it outlives
Claude's session, Ctrl+C stops it) or Claude (a background task while playing together) starts it. Not taken: the
browser writing the file itself (File System Access API — a folder dialog at every open, Chrome-only, no validation);
answers in browser storage + an Export button (a manual step, answers stuck in one browser); a web framework (a new
dependency for nothing the standard library cannot do).

**D6 — the Script list keeps every cue's time + title; the titles vaguer. And WHAT the no-look-ahead rule covers**
(the user 2026-12-23, after the landing review's finding 6 — the list shows upcoming cues' times + titles, e.g. "④
01-09 13:00 Structure 1" from 08:00). The options: (1) upcoming cues as number + icon only (Claude's recommendation);
(2) titles without times; (3) upcoming cues hidden; (4) keep times + titles, the titles vaguer. The user picked (4):
"I think for this we can go with 4. Keep times and titles, but make the titles vaguer. The Script usage is for making
notes for debugging. From that perspective, it does not need to adhere to being not known ahead of time. Generally the
things we care about that we should not know ahead of time are MS elements that change when we can/cannot act (ie when
zones become active, when new cycles / structures form), and things that specifically have lifecycles. Things like
this script that notates certain events are not relevant."
Why it matters: it SCOPES the no-look-ahead rule — for the viewer, the casebook and stage 2's check (§3 stage 2,
§6.2): what must never be shown or recorded before it is knowable = the MS elements that change when we can / cannot
act (a zone becoming known / active, a new cycle or structure forming) and anything with a lifecycle; Claude's
annotations of a replay (the Script list, a cue's time and title) are debugging notes, outside the rule. Applied: the
demo cues' titles name where to look, not what happens ("Watch sub 3", "At the H1 close"); a question's title names
its topic.

### 7.2 What gets built (planned 2026-12-20, cold-reviewed §7.12, BUILT the same day — this text = the code as built)

Scope: `engine_v2/replay_viewer/` + the new `engine_v2/casebook/` + tests + docs. **The engine code does not change**
(no `/compare`; if it ever does: `/compare` vs S_X1, then `/commit-save`). The tape builds in 0.1 s (+ 0.3 s of
imports), so a case's page is rebuilt on every open — no tape cache.

| File | Role |
|---|---|
| `replay_viewer/export_tape.py` | the tape unchanged; `page_html(tape, ctx=None) -> str` substitutes the library, the tape and the context (scenario, feedback, mode, case, tape source) in ONE pass (inserted text is never re-scanned); every inlined JSON has `<` `>` `&` as `\u` escapes (a note holding `</script>` or `<!--<script>` cannot break the page); `write_html` wraps it; the CLI still writes the plain full-window replay (read-only) |
| `replay_viewer/scenario.py` (new) | load + validate a scenario against its tape; resolve every cue's moment and pins; every failure names the cue (`ScenarioError`) |
| `replay_viewer/casebook.py` (new) | case records (`case.md` front matter, `## Filed`), `feedback.jsonl` (read; validate + append), `status`, `index`, `build <case-id>` |
| `replay_viewer/serve.py` (new) | the local server (D5) |
| `replay_viewer/viewer_template.html` | the cue layer: cards, pins, the Script list, answering, notes, the two modes (§7.4, §7.5) |
| `casebook/README.md`, `INDEX.md` (generated), `_inbox/case.md`, the two demo cases (§7.8) | the casebook |
| `.gitattributes` | `engine_v2/casebook/**/*.jsonl text eol=lf` — the repo checks out CRLF (`core.autocrlf=true`); an LF append to a CRLF checkout would mix line endings |
| `tests/test_replay_viewer_casebook.py` | 55 tests (§7.10) |
| `plans/plan_y_inputs/e2e_feedback_check.mjs` + `.txt` | the end-to-end check in headless Chrome and its output (§7.10) |

### 7.3 The scenario file (D1) — exact schema

```json
{ "id": "<case-id>", "title": "<one line>",
  "tape": { "kind": "save", "save": "<repo-relative save dir>", "m15": "<repo-relative M15 frame csv>" },
  "start": "YYYY-MM-DD HH:MM", "end": "YYYY-MM-DD HH:MM",
  "view": { "tf": "M15" | "H1", "step": "tf" | "m15", "speed": 0.5|1|2|4|8|16|32|64|128, "pause_on_notes": true, "zoom": 160,
            "layers": { "H1": true, "M15": true, "CTS_parent": true, "CTS_sub": false, "ended_parent": false, "ended_sub": false,
                        "collapsed_parent": false, "collapsed_sub": false, "events": true, "ms_lines": true,
                        "ended_sub_lines": false, "moment_marks": false } },
  "cues": [ { "id": "<slug>", "kind": "note" | "question",
              "clock": "YYYY-MM-DD HH:MM"  |  "on": { "zone": "<label>", "base": "<optional>",
                                                      "change": "known" | "bounds" | "active" | "inactive" | "ended",
                                                      "n": 1 },
              "pin": <pin> | [<pin>, …],
              "title": "<topic; shown in the Script list before its moment>", "text": "<revealed at its moment>",
              "options": ["…", "…"], "multi": false,
              "recommend": { "option": "<one of the options>", "why": "<one line>" },
              "pause": true } ] }
```

- Every time string is UTC `YYYY-MM-DD HH:MM`, parsed strictly. `start` / `end` / `clock` are CLOCK READINGS (§7.1);
  a reading that is no M15 close on the tape fails. Every unknown key fails.
- `tape.kind` = `"save"` (stage 1b); stage 2 adds `"run"` (the §6 addition). Paths are relative to the repo root.
- `id` = the case folder's name (checked); cue ids unique slugs. `title` + `text` required; a TITLE is listed with its
  time from the start (D6: the Script list is a debugging aid, outside the no-look-ahead rule) — kept vague, where to
  look, not what happens; the TEXT shows at its moment (addendum (2)). `text` is plain text
  (escaped) with `**bold**` and blank-line paragraphs.
- `on` (D3a), zones only in 1b: exactly one of `clock` / `on`. More than one zone with the label → `base` (its base
  candle, open time) required. `known` → its known moment; `bounds` → the n-th DISTINCT moment after it is known at
  which its bounds change (a step stamped before the confirmation is clamped to the known moment and is not a change);
  `active` → the start of its n-th active stretch (n = 1 is the known moment on every S_X1 zone); `inactive` → the end
  of its n-th stretch that is not its end (a deactivation exactly AT the end cannot be told from the end); `ended` →
  its end. `n` (default 1) is refused on `known` / `ended` (each happens once). The build prints every cue's resolved
  clock reading. `view`: `speed` one of the listed speeds, `zoom` an integer ≥ 1, `pause_on_notes` and every layer
  true / false.
- `pin` (D3), checked against the cue's moment (no look-ahead in a pin): a zone `{"zone", "base"?}` — known by the
  cue's moment; a candle `{"candle": "<open time>", "tf": "M15" | "H1"}` — on the tape and OPENED before the cue's clock
  reading (an M15 candle has then closed; an H1 candle may be forming); a price `{"price": <number>, "label"}`.
  Optional.
- A QUESTION has `options` (2–6 distinct labels — every candidate, the user's decision rule) and `recommend` (one of
  them + why — shown on the card, the option marked ★); `multi` = several may be chosen. A NOTE has `pause: true`
  optionally — it then pauses even with "Pause at each note" unticked; nothing can stop a note from pausing when the
  box is ticked (the user's 3c pick). A cue outside start..end fails.

### 7.4 Cue playback (D3)

- **What shows (as of the clock k):** the CUES at the latest cue moment ≤ k (several at one moment stack), and — with
  "Show my feedback" — the user's saved NOTES at their latest moment ≤ k unless a cue fired after them (the end card
  is not a cue: a note made after the last cue stays at the end): a note shows BESIDE the cues, never replaces them. A saved note is placed by its CLOCK READING resolved on the current tape (never
  its stored `k` — §6.2 "never a bare idx"); one whose reading is not on the tape is listed under the Script list
  ("Your notes not on this tape"). The scenario's end shows a small card at exactly `end`. A closed card (×) re-opens
  once the clock goes back before it.
- **Pausing:** a forward step from k₀ to k₁ (1 M15, up to 4 when the H1 view steps by H1) that passes a PAUSING cue
  lands exactly on that cue's moment (on the H1 view, a forming H1 candle) and stops. Pausing = a question not yet
  ANSWERED (skipping it closes its card and marks it ⚠, but it pauses again on the next pass — D3 "always stops at an
  unanswered question"); a note with `pause: true` or while "Pause at each note" is ticked; the end, once per pass.
  The user's own notes never pause. A jump (jump box, Script list, link, ⏮ = the scenario's start) never stops; ◀
  never pauses. Space / ▶ at a stopped question continues (it stays unanswered).
- **The card:** a DOM card in the chart pane (a note 340 px wide, a question 380 px) with a header (cue number ·
  `HH:MM` · note / question · title · ×), the text, and a thin orange leader line (SVG) from its nearest edge to its
  first pin: a zone — its drawn box's left edge clipped to the pane, at the inner edge (docked ◀ only when none of the
  zone's boxes is visible); a candle — above its high; a price — the line's right end. Placed above the anchor (else
  below), inside the PANE (the time-scale width × the container height minus the time-scale height); when it would
  cover a card already placed it tries below, right of, above and left of that card. A pinned zone hidden by a layer
  box draws no outline and its card has no leader line. The header drags a card (the offset kept per cue).
  Re-placed after every render, scroll / zoom, resize and paint. Edges: Claude's note blue, a question amber, the
  user's note green.
- **Pins:** a pinned zone — a 3 px orange outline on all its boxes; a pinned candle — an orange ▼ marker with the cue's
  number (✎ for a candle attached to the user's saved note) (on the H1 view at the H1 candle holding an M15 pin; on M15 at an H1 pin's first M15 candle), merged into the
  event-marker list; a pinned price — an orange dashed price line with its label (`createPriceLine`, removed when the
  cue leaves). Pins show while their card does.
- **The Script list** (the side panel's top, with a scenario): every cue — number, `MM-DD HH:MM`, 📝 / ❓, title; an
  upcoming cue greyed; the CURRENT cue(s) highlighted with their text; status ✓ answered / ⚠ skipped / ? fired and
  unanswered. A click jumps there (keeps the zoom width; widens — up to 400 bars — only for a candle pin).
- **Links:** `#cue=<id>` (and stage 1's `#t=` / `#k=` / `#h1=` with `&tf=` `&unit=` `&ended=` `&zoom=`) work on load
  AND on an open page (`hashchange`).
- **Keys:** Space play / pause, ← → step, N add a note, Esc cancels an attach — all ignored while typing (an input,
  a text box, a select, editable content).
- **The bar:** the scenario title; `Pause at each note` (the scenario's `pause_on_notes`; hidden without a scenario);
  `Show my feedback` (on); `Add note (N)`; a status chip (`answers save to the casebook` / `notes → the inbox` /
  `read-only` / `saved ✓ <id>` / `not saved`).

### 7.5 Answering and noting (D4)

- **A question card** (unanswered): Claude's recommendation (the option + why), the option buttons (★ on the
  recommended one; one or several per `multi`), a text box, `+ zone` / `+ candle` / `+ price` (each arms the NEXT
  chart click — a zone = the top-most box under it; a candle = the bar under it, in the view's TF; a price = the
  click's price; the cursor turns to a crosshair, Esc cancels), the attachments listed with × — each AS OF THE CLOCK
  NOW, in red when it is not knowable at this clock (a zone not known yet, a candle not opened yet: the draft survives
  clock moves); `Submit` (enabled once
  an option is chosen or text written) and `Skip for now`. After Submit: "Your answer (YYYY-MM-DD HH:MM UTC): choice —
  text", the attachments, `Answer again` (a new entry). A saved answer shows the same way on replay (with "Show my
  feedback" off: "Answered ✓"). An answer counts only for the wording it answered (its `question` + `options`): a
  reworded question is unanswered again — it pauses, and shows "Your earlier answer was to another wording".
- **Add note** (button or N, any moment, served pages only): a green card at the pane's top-right (clear of the hover
  box) with the text box, the attach buttons, `Save` / `Cancel`; it stops playback.
- **The entry** (one JSON line): `id` + `written_at` set by the SERVER (`YYYYMMDDTHHMMSSZ-<n>`, n = the line number;
  UTC ISO); `case`; `kind` (answer | note); on an answer `cue`, `cue_clock`, `question` (the text), `options` (all of
  them — the alternatives not taken stay on record), `choice`; `text`; `clock` + `k` (when written; `k` a cross-check
  only); `view` (`tf`, `step`, `layers`); `anchors` — the user's attachments, then an answer's cue pins
  (`from_cue: true`): a zone `{zone, base, as_of: {known, active, ended, inner, outer}}` as of `k`; a candle
  `{candle, tf}`; a price `{price}` (5 decimals); `tape` (`kind`, `save`, `m15`). **Every attachment is snapshotted
  when the entry is SAVED, at the entry's clock** (an attachment is a reference until then); one not knowable at that
  clock refuses the save with the reason ("step forward to it, or remove it") — no look-ahead in what an entry records
  (landing review 2026-12-23).
- **Read-only** (a page opened from a file): it plays; Add note and the answer controls are disabled; with a scenario a
  banner gives the server command and URL.
- **An answer that asks for a viewer change** is filed as a decision (PLAN_Y + the register) and built in a later
  landing — never folded into the session that filed it unasked.

### 7.6 The server (D5)

`python -m engine_v2.replay_viewer.serve [--port 8765] [--open] [--save DIR --m15 CSV] [--casebook DIR]` — a
`ThreadingHTTPServer` subclass bound to 127.0.0.1 with `allow_reuse_address = False` (on Windows SO_REUSEADDR lets a
second server share the port silently — the second now fails); `--port 0` = any free port (the bound URL is printed);
`--save` / `--m15` = the full-window replay's tape (default: S_X1); `--casebook` = the casebook root (default
`engine_v2/casebook/`; another root only for tests). Routes: `GET /` the casebook home (every case: title, topic,
pair / TF, status, questions answered, entries, unfiled; the full-window replay; "How to play a case", the steps);
`GET /case/<id>` the case's page built now; `GET /replay` the full-window replay (notes → `_inbox`); `POST /feedback`.
Every request: `Host` ∈ {`127.0.0.1:P`, `localhost:P`} (P = the bound port; refuses DNS rebinding). A POST: `Origin`,
when sent (Chrome sends it on every POST, never on a GET), ∈ {`http://127.0.0.1:P`, `http://localhost:P`};
`Content-Type`'s media type `application/json` (a page on another site then needs a preflight; the server has NO
`do_OPTIONS` / CORS headers — the refused preflight is the guard); body 1 … 64 KB; JSON; `case` a case folder or
`_inbox`; the entry valid (§7.5; an answer's cue a question of that case, `cue_clock` / `question` / `options` equal to
the scenario's, `choice` distinct options — one unless `multi`; `text` ≤ 20,000 characters) AND checked on the page's
tape (the landing review: the server is the backstop for look-ahead, not the page): `tape` = the scenario's tape
source (an inbox note: the server's `--save` / `--m15`); `clock` an M15 close on it and `k` its step; an answer at or
after its question's moment; a zone anchor known at `k` with `as_of` EXACTLY its state at `k` (`TapeIndex.zone_as_of`
= the page's `zoneAsOf`); a candle anchor on the tape, opened by the clock reading. The append: under a lock,
binary (`\n` on every OS), refused if the file does not end with a newline. 400 / 403 / 413 / 415 / 422 / 500 carry
the reason (500 = an unexpected error, its trace on the server's console; a too-deeply-nested body = 400); nothing is
written. The server never writes anything else and never edits a line. Every response: `X-Frame-Options: DENY` +
`Content-Security-Policy: frame-ancestors 'none'` (no other site can frame a page and click its buttons) +
`nosniff`; a request that stalls ends after 30 s. ONE server per casebook: the append lock is per process (a second
server on another port over the same casebook could interleave appends).

### 7.7 The casebook (D2)

- `casebook/<case-id>/case.md` starts with front matter between `---` lines, flat `key: value` (split at the FIRST
  colon; no YAML): `title`, `topic` (comma-separated), `pair`, `tf`, `status` (`provisional` until stage 2 passes /
  `trusted`), `chosen` (how it was chosen — the §6.2 addition), `created`. Then prose (what it shows, the question it
  asks, the decisions it fed) and `## Filed` — `- <entry id> → <doc §> (<date>)` (the date, not a hash: the line is in
  the commit that files it; `git log` on the case.md finds it).
- `python -m engine_v2.replay_viewer.casebook status` — every entry not listed under its case's `## Filed`, in full.
  **Run at every session start** — the rule lives in memory `MEMORY.md` (loaded at every start) beside the `_INBOX`
  rule, and in `casebook/README.md`; then file each entry and add its `## Filed` line in the same commit as the doc.
- A case that cannot be read (its scenario or its `feedback.jsonl` — e.g. a half-written last line) never takes the
  others down: `status` prints `[error] <case>: <reason>`, the home page and INDEX show it `UNREADABLE: <reason>`;
  opening a case whose scenario does not resolve shows the reason (404). "Questions answered" counts answers to the
  question's CURRENT wording.
- `… casebook index` rewrites `INDEX.md` (cases by topic: title, pair, TF, status, how chosen, questions answered,
  entries, unfiled; the inbox count). `… casebook build <case-id> [--out]` → the read-only page
  `artifacts/replay/<case-id>.html`.

### 7.8 The demo cases — the stage-1 walkthroughs, scripted (moments read from the S_X1 tape 2026-12-20)

Both `chosen: hand-picked: the first / second of the two walkthroughs given with the stage-1 prototype`, topic
`viewer`, status `provisional`. Trimmed after the spec review to what the acceptance describes (a cue on an M15 close
beyond the H1 POI's outer edge — the thesis's broken-zone question, re-asked after OQ-19 — and one on the cycle's CTS
zone were cut).

**(a) `viewer-demo-m15-zones-known-late`** — M15 view, step tf, speed 1, layers default; 2025-12-30 22:00 → 2025-12-31
12:00.

| # | Moment (clock) | Kind | Pin | Content |
|---|---|---|---|---|
| 1 | 2025-12-30 22:00 (start) | note | — | the settings (already set) + what the replay shows + the keys |
| 2 | `on` sub 3 c2 BOS known → 2025-12-31 02:15 | note | zone sub 3 c2 BOS + candle 2025-12-30 06:45 | the sell BOS zone (0.58170–0.58196) known as the 02:00 candle closes; its box from its base candle 19.5 h back; cycle 1's three zones end (`next_cycle`) |
| 3 | 2025-12-31 06:00 | note | zone H1 s0 c1 POI + candle 2025-12-31 05:45 | price trades into H1 structure 0 cycle 1's buy POI (0.57676–0.57712; the 05:45 low 0.57703) |
| 4 | `on` sub 3 c2 POI known → 2025-12-31 11:00 | note | zone sub 3 c2 POI + candle 2025-12-30 10:30 | the POI (0.58096–0.58118) known 8 h 45 m after the BOS zone, drawn back to its IC candle |
| 5 | 2025-12-31 11:00 | question | zones sub 3 c2 BOS + POI | re-confirming the 2026-12-19 rule "drawn where it belongs": keep (from the base candle) / the part before the known moment shaded lighter ★ / a marker at the known moment / only from the known moment |

**(b) `viewer-demo-h1-reversal`** — H1 view, step m15, speed 1, layers + `ended`; 2026-01-09 08:00 → 16:00.

| # | Moment (clock) | Kind | Pin | Content |
|---|---|---|---|---|
| 1 | 2026-01-09 08:00 (start) | note | — | the settings (already set): each step closes an M15 candle, the H1 candle builds in 4 steps, H1 changes only at H1 closes |
| 2 | 2026-01-09 12:15 | note | H1 candle 2026-01-09 12:00 | the reversal candle starts forming (1 / 4) |
| 3 | `on` H1 s0 c1 BOS ended → 13:00 | note | zones H1 s0 c1 BOS + POI | the candle closes; structure 0's zones end (`reversal`), drawn dashed |
| 4 | `on` H1 s1 c2 BOS known → 13:00 | note | zone H1 s1 c2 BOS + H1 candle 2026-01-06 08:00 | structure 1 appears, built now: its BOS zone drawn back to 2026-01-06 08:00, its events back-dated to 2025-12-29 — none knowable before 13:00 |
| 5 | 13:00 | question | zone H1 s0 c1 BOS | ended zones by default after a reversal: hidden on every view (the current behaviour) ★ / shown on every view / shown on H1 only / the just-ended structure's for a number of H1 candles, then hidden — untick "ended zones" to compare |

Each question is a real viewer decision; its answer is filed into this plan (§2 / §4) and the viewer's defaults.

### 7.9 Predictions (before code) and what was measured

| Prediction | Measured |
|---|---|
| the engine code and outputs unchanged | no engine file touched |
| the plain replay's tape JSON byte-identical to stage 1's apart from `built_at` | identical (312,575 characters, parsed equal) |
| (a) 22:00 k 2975, 02:15 k 2992, 06:00 k 3007, 11:00 k 3027 (×2), end 12:00 k 3031 (after the trim; the plan's first version also had 07:15 k 3012 and 2026-01-02 01:45 k 3086, end k 3087 — measured equal before they were cut) | equal |
| (b) 08:00 k 3591, 12:15 k 3608, 13:00 k 3611 (×3), end 16:00 k 3623 | equal |
| the end-to-end check: one line in a TEST copy's `feedback.jsonl`, none in the real casebook | one line; the real casebook unchanged |
| the suite: 2,176 + the new tests, all passing | 2,231 passed at the landing; 2,253 after the landing review's fixes (§7.10) |

### 7.10 Verification (2026-12-20)

- `tests/test_replay_viewer_casebook.py` — 55 tests at the landing, 77 after the landing review (+ the look-ahead
  guard on an entry's anchors / clock / tape, the as-of snapshot, the wording rule, per-case isolation, the inbox
  tape, `/case/_inbox`, deep JSON, the framing headers, the view / `n` validation): the demo moments; the `on` rules on a synthetic tape (incl. the
  clamped bound step, `inactive` vs the end); 21 scenario validations; the tape source's `kind`; the inlined-JSON
  escaping (`</script>`, `<!--<script>`, `&`) and the one-pass substitution; front matter + `## Filed`; append (LF, the
  server id), `status`, `index`; the newline-terminated guard; 13 entry validations; single-choice; case ids; the
  server (pages, Host, Origin incl. `localhost`, Content-Type, size, JSON, case, choice; a valid POST appends; a second
  server on the port fails). Mutants 6 / 6 killed (the clamped bound step; the port sharing; the Origin check; the `<`
  escaping; a look-ahead candle pin; the choice validation — the last needed the single-choice test); after the landing
  review 12 / 12 more (the `as_of` equality; the zone known at the clock; the candle opened by it; clock / k; the page's
  tape; an answer at or after its question; the wording rule; per-case isolation; deep JSON → 400; the framing header;
  `n` on a one-time change; `zoom`).
- `plans/plan_y_inputs/e2e_feedback_check.mjs` → `.txt`: 39 / 39 in headless Chrome (Node 24, no package): every cue of
  both cases at its exact clock step with its card and pinned zones; playback stops at 2992 → 3007 → 3027 → 3031 (each
  note, the question, the end) and, with "Pause at each note" off, still at the unanswered question; an answer typed
  with real key events (a space did not start the replay), a zone attached by a real chart click, Submit → the entry's
  every field; on reload the answer in its card and the question no longer pausing; key N → a note with an H1 candle →
  shown beside the cues at its clock reading; an inbox note from `/replay`; the read-only page; a price pin's line
  appears and goes; a zone pinned before it is known refuses the page; the server's refusals (403 / 415 / 422 ×3) with
  nothing appended; no page error. After the landing review 48 / 48: a zone attached at 11:15 and the clock stepped
  back to 02:15 → the card says it is not known yet, Save refuses, nothing appended; back at 11:15 it saves with the
  zone as of 11:15 (the server's exact re-check of the page's snapshot passes — the two as-of computations agree); an
  H1 13:00 candle attached at 15:00, submitted at 13:00 → refused; a reworded question asks again (the earlier answer
  shown) and stops the replay; a note after the last cue stays at the end, its candle marker ✎. Screenshots:
  `artifacts/replay/shots/` (inspected).
- Found by the end-to-end check: a `#cue=` link opened on an already-open page only changes the hash — the page did
  not follow it (fixed: `hashchange`); the first check passed anyway because it asked only for "a card" (tightened:
  the exact clock step + the cue's title). Found in the screenshots: three cards at one moment overlapped (fixed: the
  placement search); the question card scrolled inside (now 380 px wide, 440 px tall).

### 7.11 Out of scope (each where it is parked)

Stage 2 (the full tape, the no-look-ahead check, stable element IDs — the labels used as identity here are
provisional: a sub's number can change with the logic; `export_tape` still names this window's files); finders, the
A/B replay, regression, full coverage, the trade layer, other pairs (§6.3 item 4); authoring cues in the viewer (the
user's notes are feedback, not cues); `on` for events.

### 7.12 Cold plan review (2026-12-20; 2 read-only lenses, ≈0.31M tokens — 153k + 154.5k; estimate 0.5M)

**(a) Spec fidelity** — taken: saved feedback placed by its clock reading, not its idx (MUST); a wrong number in the
table (0.57654 is the close, 0.57676 the outer edge) (MUST); the demo trimmed to the acceptance (the broken-zone cue
previewed a question placed after OQ-19); every question lists all candidates + Claude's recommendation (`recommend`,
options required); `pause` can only force a pause (no silencing the user's checkbox); a skipped question still
pauses (D3); the user's notes never evict a cue or pause; neutral titles; descriptive slugs (no sub number); the
casebook drain rule in MEMORY.md (loaded at every start); the play steps on the home page + each case's first note
states its settings; `tape.kind`; the options copied into the answer; ⏮ = the scenario's start; a viewer change asked
by an answer is filed, not built unasked. Not taken: cutting the card drag (12 lines — the one sure fix when a card
covers the price action); `on.event` was cut instead (unused).
**(b) Code path / feasibility** — every predicted k and every §7.8 fact recomputed equal; every API exists in 5.4.0.
Taken: keys ignored while typing (MUST — handled, + contentEditable); the zone leader anchor clipped to the pane,
docked only when nothing is visible, the range widened only for a candle pin; `bounds` = distinct moments after the
known moment; `allow_reuse_address = False` + `--port 0`; LF appends + `.gitattributes` + the newline guard; the
Origin comparison with its scheme, the media type, no OPTIONS; every `<` `>` `&` escaped (the `<!--` case); `--save` /
`--m15` for `/replay`, tape paths from the repo root; pins checked against the cue's moment (no look-ahead); the
end-to-end check's method (a temp profile, `Input.insertText`, `Input.dispatchMouseEvent` at a box); the pane size;
the note card clear of the hover box; `view.speed` validated.

**Landing review (2026-12-23; 1 read-only lens on `4f947ac`, 197k tokens — the estimate 0.3M; the user: "do you
recommend running it? if so then please do").** Each finding re-checked against the code before acting. Taken (fixed,
the follow-up commit):
1. MUST — an entry could record a zone / candle not knowable at its own clock: attachments were snapshotted at the
   CLICK, the entry's clock read at the SAVE, and a draft survives clock moves (verified by the reviewer in headless
   Chrome on both the note and the question path). Fixed: an attachment is a reference until saved, snapshotted at the
   save's clock, refused with the reason when not knowable there; the draft's list shows each as of the clock now.
2. SHOULD — the server checked an entry's shape, not its tape: fixed, the server re-checks clock / k / tape / every
   anchor on the tape, the zone snapshot exactly (§7.6) — the backstop.
3. SHOULD — a reworded question kept its old answer (never paused again, against D3): fixed, an answer counts only for
   its wording (page + the casebook's count).
4. SHOULD — one unreadable case took the home page and `casebook status` down (and a non-object cue raised an
   `AttributeError` before its own check): fixed, per-case isolation + `[error]` lines; the check order.
5. SHOULD — an unexpected error in a POST closed the connection with no status: fixed, 500 with its reason; deep JSON
   → 400.
7–11. NITs — the end card hid a note made after the last cue (fixed); a saved note's candle marker read "(0)" (✎);
   `GET /case/_inbox` → 500 (now 404 with the reason); `view.layers` / `zoom` / `speed` / `on.n` gaps (validated);
   no framing guard / no request timeout (headers + 30 s); two servers over one casebook could interleave appends
   (documented: one server per casebook, §7.6).
Put to the user (a viewer-behaviour change): 6. the Script list shows every UPCOMING cue's time + title, and an `on`
cue's time IS the element's change moment ("④ 01-09 13:00 Structure 1" is listed from 08:00) — DECIDED 2026-12-23
(§7.1 D6): keep the times + titles, the titles vaguer; the Script list is a debugging aid, outside the no-look-ahead
rule, whose scope the user set there.
Checked sound by the reviewer: the inlined-JSON escaping; every user / scenario string escaped in the page; Host /
Origin / media type / size / path traversal; the LF append + newline guard + `.gitattributes`; pausing on both views
incl. the forming H1 candle and speed 32; pin look-ahead; the as-of snapshot on both views; `validate_entry`'s
refusals; `resolve`'s rules.

## 8. Stage 1c — the user's feedback after playing stage 1b (2026-12-23): the list the next session builds from

Status: CAPTURED 2026-12-23 (verbatim), settled 2026-12-23 / 24, BUILT 2026-12-24 (§9). Each item: the user's words, where they came from, Claude's reading, what is open.

### 8.1 The two demo questions — answered in the viewer 2026-12-23

The acceptance loop worked end to end: both answered in the page, appended by the server to the cases'
`feedback.jsonl`, read back with `casebook status`, filed here. Both were answered in words with no option picked (the
form allows it); the first answer is a fifth option the question did not offer.

**1c-1 — a zone known late: outlined before its known moment, shaded only where it is active** (case
`viewer-demo-m15-zones-known-late`, entry `20261223T232539Z-1`, clock 2025-12-31 11:00). The user: "The preferred behavior would be from the base candle, the part before the known moment is not shaded at all, the shading should start only from the moment it became known. Similar to chart behavior, anytime we have a zone where the entirety of the zone is not shaded (or in other words zone was never active), then those should also be hidden. However, they may still contain useful information down the line (e.g. for future TP references, amongst other things), so we should perhaps also have a filter for collapsed zones (this would be separate from ended zones, though all collapsed zones are ended zones)"
Claude's reading: the box still starts at the base candle (§2 "drawn where it belongs" stands), but only as an
OUTLINE until the known moment; the fill = the zone's ACTIVE stretches — the Plotly charts' rule (CHARTING_SPEC KL
"Fill (Item 5)": only the active stretch is filled, the pre-activation region outline only; POI: inactive stretches
outline only). The viewer today fills the whole box from the base candle and fills inactive stretches lighter
(`fill_opacity_inactive`) — the divergence 1c fixes. Confirmed by the user 2026-12-23 ("Correct on inactive
stretches"): an inactive stretch after the known moment is an outline too — the fill = the active stretches only.

**1c-2 — collapsed zones hidden by default, viewable behind their own filter** (same entry). The user's words above:
hidden by default, "a filter for collapsed zones (this would be separate from ended zones, though all collapsed zones
are ended zones)" — kept for later uses ("future TP references"). WHICH zones are collapsed — settled 2026-12-23,
after the comparison below: the user, "let's just keep the viewer definition. That should be the correct collapsed
definition, I think my definition was not as carefully worded." So collapsed = the set the viewer leaves out today =
the charts' rule: a KL zone confirmed and ended on one candle (its cycle collapsed; never active in real time); a POI
never confirmed is never known and stays out. A POI confirmed inside a live cycle that never activates is NOT
collapsed: an outline while live (1c-1), an ordinary ended zone after its end. What 1c builds: those zones (12 KL zones
on S_X1, now left out of the tape entirely) drawn only when a "collapsed zones" box is ticked — separate from "ended
zones", off by default. Detail for 1c's plan (0 cases on S_X1): the charts also hide the POIs of a collapsed cycle
(`collapsed_cycles`); the viewer has no such rule yet — align with the charts. The charts' collapsed rule is narrower:
a KL zone confirmed and ended on one candle + the POIs of that cycle (`_zone_render.is_collapsed_cycle_zone`,
`collapsed_cycles`); "a zone inactive for any OTHER reason (a POI that never met its activation conditions inside a
live window …) is NOT collapsed and is still drawn as an outline" (its docstring). Where they differ (measured on
S_X1 2026-12-23, `plans/plan_y_inputs/collapsed_definitions.py` + `.txt`): NOWHERE on this window — the 59 zones the
viewer draws were all active at some point; the 14 left out are the 12 KL zones confirmed and ended on one candle +
2 POIs never confirmed. In principle only a POI can differ (a KL zone is active from its confirmation to its end, so
for KL "never active" = "confirmed and ended on one candle"): a POI confirmed inside a live cycle that never meets
its activation conditions before it ends — the charts draw it as an outline, the user's first wording hid it —
the user chose the charts' / the viewer's rule (above).

**Ended zones stay hidden by default on every view** (case `viewer-demo-h1-reversal`, entry `20261223T232551Z-1`,
clock 2026-01-09 13:00). The user: "Yes we should hide ended zones by default. For ended zones filter, I think we may need some additional hierarchical filtering in the future when the data gets larger and we have numerous ended zones. Specifically, we should be able to filter for current parent structure, and each previous parent structure (multi-select). Within the current parent structure, we should have one filter for inactive zones since the most recent previous parent cycle, one filter for all remaining inactive zones in the current parent structure (again multiselect). Then separately, we should also be able to filter for POI & KL zones." — the current behaviour, kept (no change; the option Claude recommended,
answered in words).

**1c-P1 — a hierarchical ended-zones filter — PARKED** (same entry; the user: "in the future when the data gets larger
and we have numerous ended zones"; register §D.3): by parent structure (the current one + each previous, multi-select);
within the current parent structure, "inactive zones since the most recent previous parent cycle" and "all remaining
inactive zones in the current parent structure" (multi-select); separately POI / KL. To clarify when it is built:
whether "inactive" here means the ENDED zones the filter is for, and what "since the most recent previous parent
cycle" bounds (the zones that ended since the parent's previous cycle began?).

### 8.2 The user's other feedback (2026-12-23)

**Two questions, answered 2026-12-23.**
- "Is the viz always running and always accessible via http://127.0.0.1:8765/? When does it turn off?" — No: it is a
  process. Started by Claude (a background task), it runs until Claude stops it, the Claude Code session ends, or the
  computer restarts / shuts down (sleep pauses it). Started by the user in their own terminal (`python -m
  engine_v2.replay_viewer.serve` at the repo root; `--open` opens the browser), it runs until Ctrl+C or that terminal
  closes. A page already open keeps playing without it (self-contained) but cannot save ("not saved");
  `casebook build <case-id>` writes a read-only page.
- "Can you clarify what are the current dots you are plotting? I’m a bit confused as to what the difference sizes and
  coloring mean." — Each dot = one MS event: `CTS est` (CTS_ESTABLISHED), `CTS conf` (CTS_CONFIRMED), `BOS`
  (BOS_CONFIRMED), `Rev cand` (REVERSAL_CANDIDATE; relabelled `Rev watch` 2026-12-24, §10.6); the label's prefix = whose: `H1` the parent structure, `s<N>` M15
  sub N. Size = the layer (H1 1.4, M15 0.9). Colour = the layer + the type, NOT the direction: black every H1 event;
  an M15 sub's BOS blue, its other events grey. Position: on the candle of the event's MOMENT (`ev.idx`), at the
  event's price = its ANCHOR candle's extreme; shown once known. So a CTS est dot lands on its anchor (on all 5 H1
  cycles of S_X1 the CTS est anchor IS the moment candle), but a BOS or CTS conf dot sits at its moment, right of its
  anchor by hours to days (s0 c0's BOS: the dot at 2025-11-21 17:00 at 0.55808, its anchor 2025-11-20 22:00) —
  `plans/plan_y_inputs/ms_line_events.py` + `.txt` table A. CTS_UPDATED (55 on H1) is not drawn.

**1c-3 — the MS lines** (the user, verbatim):

> "I think everything generally looks good. The one thing still missing are the market structure lines connecting BOS
> & CTS anchors. The current MS event dots you charted are good, the viz would be more helpful if we have the MS lines
> as well. The end of the MS line should always be the current moment.
>
> The lines should start initially at the very first confirmed BOS. The start of the line should be based on the
> anchor_idx however, at the moment when BOS is confirmed, the line should connect from the BOS anchor to the
> anchor_idx of CTS_established, which happens simultaneously as BOS confirmed. Note that the moment for
> CTS_established may not always be the same as the CTS_established anchor. In the event that the anchor idx is before
> the moment, at the moment of BOS confirmed / CTS established, we should have a line connecting from BOS anchor to the
> CTS established anchor, then another line from the CTS anchor to the close of the moment. This follows our previous
> rule that end of the MS line should always be on the current moment.
>
> At this point the current cycle CTS anchor is not locked (not yet confirmed), and each subsequent CTS event (CTS
> updated) will update the current cycle CTS anchor to the new anchor candle. In between each of these CTS_updated, the
> price will be moving below the previous CTS_updated or the initial CTS_established. The line behavior should then
> still be connecting the CTS anchor to the current moment (so if MS is up, it would look like a mini retracement).
> This is similar behavior to the abovementioned CTS established where the anchor is prior to the moment candle.
>
> When we reach CTS confirmed, the current cycle’s CTS anchor will be locked and will no longer move. Again, the
> locking of the anchor happens at the moment CTS is confirmed (when chart elements are updated), and the locked CTS
> will be the CTS_confirmed anchor, which resides in the past.
>
> At this point the next anchor would be the BOS. However, the confirmed BOS will not be found until the CTS
> established of the next cycle. However, there are still candidates for the next BOS that we will use as anchors
> (essentially unlocked anchors). The logic should be the mirror of the unlocked CTS anchor logic for the lines. After
> CTS confirmed, each time the pullback goes further, we move the next BOS candidate anchor the same way we do each
> time we have a CTS_updated. There should be an equivalent event (I think called pullback?) we are currently logging
> that outputs the label “pb” in the current charts. The end of the MS line will again always connect the last moment
> candle to the most recent pb candidate anchor. Finally, when we do have a new CTS established, then the BOS anchor
> will lock, and in that moment we immediately have a new line from the BOS anchor to the new CTS anchor from the CTS
> established event.
>
> For all MS lines, the color should be based on the direction of the structure. The colors can be the same as the
> candle colors. The parent line thickness should be higher than sub lines. We can play around with the values to see
> what’s good.
>
> Next, all lines connected to an unlocked anchor (CTS updated or pullback), should have a lighter shade. Once those
> anchors lock, the lines will update to the full shade. If a line is connected 1 locked anchor and another unlocked
> anchor, it should have a lighter shade. The exception would be any line that starts with a confirmed BOS (locked BOS)
> will always have the full fill (regardless whether the ending CTS anchor is locked or not). The rationale here is
> that whenever anchors are not locked, we do not have true market structure, and the current line structures are
> somewhat “projected”. When things “lock” then those structures are confirmed, so the lines should now have the full
> fill to replace the previous lighter filled structures. This will probably also coincide with zones appearing as well
> since zone activeness is often tied to anchor locking / confirmation events.
>
> Finally, I believe some of the current dots will be the anchors that connect the MS lines. But in general, the
> thickness of the lines should match the dots they are connected to, so be sure to adjust these in accordance to what
> thickness we use for the lines once you answer my previous questions around the dots to help me get a better idea of
> what they actually are."

Claude's reading — one state machine per structure (an up structure; a down one mirrors); the line's vertices are
ANCHORS (the anchor candle at the anchor's price) and its last vertex is the CURRENT close:
1. Nothing before the structure's first BOS_CONFIRMED.
2. At a BOS_CONFIRMED (= the same cycle's CTS_ESTABLISHED moment): BOS anchor → CTS anchor [full: starts at a locked
   BOS]; CTS anchor → the current close [lighter].
3. Each CTS_UPDATED: the CTS anchor moves to the new extreme; BOS → CTS redrawn [full]; CTS → current close [lighter]
   (a mini retracement between updates).
4. CTS_CONFIRMED: the CTS anchor locks at the CTS_CONFIRMED anchor (in the past); BOS → CTS [full]; CTS → the BOS
   candidate (the pullback's extreme so far) [lighter]; the candidate → current close [lighter]; the candidate moves
   as the pullback extends.
5. The next CTS_ESTABLISHED + BOS_CONFIRMED: the BOS anchor locks (that BOS's `bos_anchor_idx`); CTS (previous) →
   BOS [full, both locked]; BOS → the new CTS anchor [full]; back to 2.

Facts + points to settle at 1c's plan (data: `plans/plan_y_inputs/ms_line_events.txt`):
- (a) **No event marks each new pullback extreme.** The charts' "PB" = a STATE_CHANGED event `to: pullback` (the
  engine toggling pullback ⇄ pullback_range); the M15 chart takes the latest one and draws it at that candle's low /
  high. The BOS anchor that locks at the next CTS_ESTABLISHED is not one of those candles (s0 c0 → c1: entries to
  pullback 12-15 03:00, 12-16 01:00, 12-18 03:00, 12-19 07:00, 12-19 11:00; the BOS anchor locked 2025-12-24 02:00 =
  2025-12-19 13:00, low 0.57360). So the unlocked BOS candidate as of the clock must be DERIVED (the pullback's
  running extreme since the CTS confirmation, checked against the engine's BOS-anchor rule — MARKET_STRUCTURE_SPEC)
  or LOGGED by the engine (an event mirroring CTS_UPDATED — an engine change: the rule below applies). Claude's
  recommendation: the derivation first, accepted only if it equals the locked BOS anchor on every cycle of S_X1 (H1 +
  subs); any mismatch → the engine event.
  **MEASURED 2026-12-23** (`plans/plan_y_inputs/bos_candidate_derivation.py` + `.txt`): the derivation equals the locked
  anchor on 16 of 16 cycles (H1 3, subs 13), and the candidate one candle before each lock is already the anchor that
  locks. Two windows for "the extreme so far" pass alike: (i) the ENGINE's rule (`_select_bos_on_breakout`) — from the
  candle the cycle's pullback pattern applied, else from the sd-proximity confirmation; at most one pullback pattern
  applies per cycle (none is looked for in the PULLBACK states; 31 of 31 confirmed or re-confirmed cycles carry one)
  and it is always logged (a CTS_CONFIRMED by pullback, or the CTS_RECONFIRMED), so (i) needs no new event; (ii) since
  the CTS confirmation, the user's wording. They differ only when a pullback pattern applies AFTER a proximity
  confirmation: (i) restarts at that candle and can step back to a shallower one. On S_X1: 27 of 4,082 candles (sub 8
  c0 26 — 2026-01-16 15:30 0.57420 → 15:45 0.57444; sub 1 c1 1), all BEFORE the sub is known, so 0 in a replay.
  **DECIDED 2026-12-23 (the user: "option 2. ok to park engine question"): (ii)** — the unlocked BOS candidate = the
  furthest pullback extreme since the CTS confirmation moment (its candle included), a tie keeping the first; it never
  steps back; at the lock the line takes the engine's locked anchor. Options not taken: (i) the engine's rule (Claude's
  recommendation: always what the engine would lock now, but it can step back); an engine event per new extreme (an
  engine change that adds nothing). The ENGINE question this raised — in that shape the engine can lock a BOS shallower
  than the pullback's true extreme, 0 of 16 on S_X1 — is PARKED: register §E "The next BOS after a re-confirmed CTS".
- (b) **The dots vs the vertices:** the lines pass through ANCHORS; a BOS / CTS conf dot sits at its MOMENT. Options:
  each dot moved to its anchor once known (on the line, as the Plotly charts draw them; drawn back like a zone), the
  moment kept in the hover / side panel; or the dots kept at the moment, beside the line. Claude's recommendation:
  the dots at the anchors. 1c-6 then sizes the vertices. **DECIDED 2026-12-23** (shown on a rendered draft,
  `plans/plan_y_inputs/ms_lines_draft.py`; the gaps: `dot_anchor_gaps.txt` — all 53 BOS / CTS conf dots are off their
  anchor's candle, H1 BOS median 20 candles, a sub's BOS up to 411) — the user: "Let's go with option 3 for now." =
  BOTH: one dot per line vertex at its ANCHOR (BOS, CTS, the unlocked pullback candidate; hollow while unlocked, filled
  once locked; the cycle's one CTS dot moves with each update and stays at the confirmation) + a small mark at each
  confirmation's MOMENT; the reversal candidate's dot stays at its own candle (no vertex). "For now" = open to change
  after it is played. Not taken: the anchors only (Claude's recommendation: less clutter); the moments only.
- (c) A CTS anchor ON the moment candle (all 5 H1 cycles of S_X1): "CTS anchor → the close of the moment" runs from the
  candle's extreme to its close on one candle. Settled by the user's own words above ("In the event that the anchor idx is
  before the moment … then another line from the CTS anchor to the close of the moment"): no closing line while the
  newest anchor sits on the view's CURRENT candle — the line already ends on it; it is drawn from the next candle on. The
  same for a pullback candidate on the current candle (the mirror).
- (d) A structure known late (H1 s1: built at the 2026-01-09 13:00 reversal, its events back-dated to 2025-12-29): its
  lines appear when it becomes known, drawn back to its anchors, each locked / unlocked as of that moment; its
  collapsed cycles (s1 c0, c1 — their zones behind 1c-2's box): their lines too? **DECIDED 2026-12-23** (shown on the
  rendered draft at the 2026-01-09 13:00 reversal) — the user: "Let's draw them all, on both charts": every cycle's
  line, from the structure's first BOS, on the H1 and the M15 view, whatever the "collapsed zones" box says (S_X1: 6
  such cycles — H1 s1 c0 / c1, sub 0 c0, sub 1 c0 / c1, sub 3 c0); their ZONES stay behind the box. Not taken: hidden
  with their zones; the Plotly rule (H1's hidden on the M15 chart only — CHARTING_SPEC "H1 overlay structure lines").
- (e) At a reversal: what happens to the ended structure's unlocked tail. **DECIDED 2026-12-23** (rendered at the
  2026-01-09 13:00 reversal) — the user: "Let's go with option 4 for now" = an ended H1 structure's lines stay, faded;
  an ended sub's lines go. **REFINED 2026-12-24** on the plan (§9) — the user, verbatim:

  > "It should include the last piece that never locked. On that note, I would also like the parent structure (not just
  > 1H, but in the future when we have other TFs, it should always reference parent) to not be faded, even ones that
  > ended. When it comes to parent structure lines, even ended structures provide key historical high level view of
  > market structure (big picture). Therefore, it is not necessary to hide them OR shade them differently than active
  > parent structures. This way, the piece that never locked would also naturally have the not locked fading that would
  > differentiate from overlapping locked structures.
  >
  > Additionally, I would still like to have the option of being able to see ended sub structure lines, but by default
  > they can be hidden. There is also no need to fade these.
  >
  > The diamond markers are much smaller than the dots, they can be the same size as the anchor dot they correspond to.
  > The sub dots should be smaller (parent dots size looks good). The parent lines can also be thicker."

  = an ended PARENT structure draws exactly like a live one — never hidden, never faded, its never-locked piece in the
  light shade every unlocked piece has; the rule is keyed on the ROLE (parent), never on "H1". An ended SUB's lines sit
  behind a box, off by default; shown, they are not faded either. Not taken: the unlocked piece left out (Claude's
  recommendation); ended structures faded.

  **After the redrawn draft (2026-12-24)** — the user, verbatim: "Ok let’s actually hide the moment diamonds by default
  since it gets a bit crowded. I like setting both parent lines and dots to 4 and sub lines and dots to 2. Finally,
  let’s also try a darker green and a darker red." = (b)'s moment marks go behind a box of their own, off by default;
  the values as typed in the draft's boxes (line width / dot radius); darker colours for the LINES, dots and marks, the
  candles keep theirs. Three shades rendered; the user picked "darker": green #00695c, red #b71c1c (1c-7).
- (f) An H1 anchor on the M15 view → the price-extreme M15 candle (`map_candle_to_lower_tf`, the structural-anchor
  mapper; never the last-of-hour one). Settled 2026-12-23: stated to the user with (e), no objection.
- (g) A layer box for the lines. Settled 2026-12-23 (stated with (e), no objection): "MS lines", on by default.

**1c-4 — colour + thickness:** the structure's direction, in the candle colours; the parent (H1) thicker than the subs;
the values tuned on a rendered example (a chart rule needs one before it is locked). Final values: 1c-7. 2026-12-24 (the user, on the first
draft's 3 px): "The parent lines can also be thicker." → parent 4 px, sub 2 px, the user's values on the redrawn draft;
the colours no longer the candles' own but darker ones ((e) above).

**1c-5 — locked vs unlocked:** lighter for a line touching an unlocked anchor (a CTS updated, the pullback candidate),
full once its anchors lock; a line starting at a confirmed (locked) BOS always full. The rationale (the user):
"whenever anchors are not locked, we do not have true market structure, and the current line structures are somewhat
“projected”".

**1c-6 — the dots match the lines:** dot sizes and line thickness consistent per layer, after (b) and 1c-4. 2026-12-24
(the user, verbatim in (e) above): dot radius parent 4 px, sub 2 px — the same number as the line's width; a moment
mark the size of the dot it belongs to, hidden by default.

**1c-7 — faster navigation, zone borders, the final line values (2026-12-24)** — the user, verbatim:

> "Darker looks good. The light fade parameter should also now default to 0.3. The dots and lines look good now with
> these settings. A few additional changes:
>
> For speed, add 64s and 128s options. For navigation, also add buttons that allow skipping forward and backwards by 20
> candles. This would help getting to different parts of the viewer faster. The single steps can then be used to micro
> adjust the position.
>
> Finally, I think we also need to differentiate parent and sub zones via formatting. For all parent zones, let’s make
> sure they have a border with 4 thickness. For all sub zones, let’s make sure they have borders with 2 thickness."

Rendered and tried on the draft (round 4). Claude's readings, told to the user: 20 candles = of the CHART's timeframe,
whatever "Step by" says; a skip forward stops at a note / question that pauses the replay, as a single step does; the
border the same on all four sides, so today's heavier inner edge goes (colour + hover still tell inner from outer). The
page keeps up: 128 / s asked, ≈ 143 / s played, both views (headless Chrome, the draft page).

**The values, updated by the user (2026-12-24, after round 4)** — verbatim: "Ok some updated settings. Let’s have parent
zone dots, lines, and zone borders all be set to 5 thickness. For sub borders let’s do 1 thickness instead. Sub dots &
lines can remain at 2. Finally, for POI zone borders, use the same red as sell zone borders for sell POI zones (orange
filled) and use the same green as buy zone borders for buy POI zones (yellow filled)" = these replace every earlier
number above: **parent line 5, dot 5, zone border 5; sub line 2, dot 2, zone border 1**; a border's colour = the zone's
SIDE, KL and POI alike — the fill alone tells a POI (orange / yellow) from a KL zone. Rendered on the draft (round 5).
The viewer only: `style_registry.py` and the Plotly charts keep their POI borders. Seen there: at 5 px the border covers
much of a thin parent zone when zoomed far out (H1 s0 c1's POI, 3.6 pips).

**The viewer vs the engine — a standing rule (the user 2026-12-23):** verbatim in `strategy/BUILD_REMINDERS.md`
"Addendum 2026-12-23"; §6.2. Every 1c item is view-only (no engine change, no `/compare`) — except (a)'s engine-event
fallback, which would be an engine change.

### 8.3 A POI shown 52 H1 candles late — found by the user playing the draft (2026-12-24)

> "I noticed an issue with the H1 s1 c2 POI. It appears at 2026-01-13 16:45 moment. Looking at the charts, the confirmed
> idx is 954 based on the hover. However, the POI zone became active as early as 902. I want to double check why the
> confirmed idx is much after. This is more of a logic issue rather than viewer change, so we don’t necessarily have to
> address it immediately in this session. However, it is an important investigation we need to do to ensure our
> lifecycles are correctly implemented. This also highlights again the importance of the viewer we are building as this
> was something I was able to catch while playing with it."

And the go, the same message: "I think the formatting looks good. I have no further edits. … You can choose how we should
proceed, and whether starting stage 1c makes sense and whether we should continue in this current session, but I’m
giving my sign-off on the replay viewer (at least this current iteration)."

Measured (`plans/plan_y_inputs/poi_known_from.py` + `.txt`):
- **The engine's record:** active 902 (2026-01-09 12:00) → inactive 952 (01-13 14:00) → active 954 (01-13 16:00). A
  POI's `confirmed_idx` is by definition its LATEST activation (POI_ZONES_SPEC "Meta"; GOTCHAS "POI `confirmed_idx` Is
  a Lossy Scalar"), so 954 is the documented value, not the first moment.
- **The viewer's error (stage 1, Claude's):** `export_tape.poi_zones` reads `confirmed_idx` as "known from". 4 of S_X1's
  20 POIs have more than one activation and appear late: H1 s1 c2 52 H1 candles, sub 0 c4 139, sub 1 c2 290, sub 4 c0
  119 M15 candles. **Fixed in stage 1c** (§9.4): known from the FIRST activation.
- **Why it switched off and on:** a POI is active while at least one unfilled imbalance in its direction, formed after
  its IC candle, exists (condition 3). At 952 the last two open ones filled (gaps 2.7 and 11.0 pips below the POI); at
  954 a NEW one formed (0.57496–0.57580, 20.6 pips below it, four days after the IC). The code does what the spec says.
- **OPEN, the user's call (register §D.3 "A POI revived by a later imbalance"):** whether ANY later imbalance, however
  far from the POI, should bring it back.
- **Not checked yet (stage 2):** whether the pick itself (IC 859) was knowable at 902 — the IC is identified on the
  cycle's fib after its last CTS update (905 here), while its activation is stamped from 902.

## 9. Stage 1c — the plan (written 2026-12-23, after the user settled §8.2's open points one at a time; the user's changes of 2026-12-24 in)

Status: the user's go 2026-12-24 (§8.3); cold-reviewed (§9.9 — its corrections are in the text below) and BUILT the same day (§9.10). View-only: no engine file changes, no `/compare` (§6.2). Decisions: §8.1
(zones), §8.2 (a)–(g) (lines). A rendered draft was shown for every line decision
(`plans/plan_y_inputs/ms_lines_draft.py`); the build replaces it.

### 9.1 What gets built

| File | Change |
|---|---|
| `replay_viewer/export_tape.py` | `ms_lines(...)`: one record per structure, `tape["ms"]` (§9.2); the 12 collapsed KL zones enter the tape with `collapsed: true` (today skipped), every other zone `collapsed: false`; a POI of a collapsed cycle is collapsed too (the charts' rule `_zone_render.collapsed_cycles`, keyed by owner; 0 on S_X1); a POI never confirmed stays out; `view_style` = the line, dot and border values per role (§9.3), `roles` = the timeframe → role map; the never-used inactive fill renamed `ended` (what it is used for) |
| `replay_viewer/viewer_template.html` | the line layer, the dots and moment marks, the zone fill rule and borders, the skip buttons, the speeds, the boxes "MS lines", "ended sub lines", "moment marks" and "collapsed zones" (§9.3, §9.4) |
| `replay_viewer/scenario.py` | `view.layers` gains `ms_lines` (default true), `ended_sub_lines`, `moment_marks` and `collapsed` (all three default false); a page's entry records all four; `SPEEDS` gains 64 and 128 |
| `casebook/viewer-demo-ms-lines/` | the demo case (§9.6); the two older cases: only the NOTE texts the build makes false (a question's text or options are never touched — its answer counts only for its wording, §7.5) |
| `tests/test_replay_viewer_tape.py` (new), `tests/test_replay_viewer_casebook.py`; `plans/plan_y_inputs/`: `e2e_feedback_check.mjs`, `e2e_ms_lines_check.mjs`, `e2e_browser.mjs` (what the two share), `ms_lines_expected.py`, `mutants_1c.py` | §9.7, §9.10 |

### 9.2 The tape's line record — as-of by construction

`{role, layer, owner, sd, known_k, end_k, cycles: [{c, bos, cts: […], conf, cand: […]}]}`. Every point = `[k, t_h1, t_m15,
price, how]`: the clock step it is known from, the anchor candle's open time on each view, its price, and how it came
(the event, its `via` / pattern — for the hover; a pullback candidate has none).
- `role` = `parent` | `sub`: every drawing rule and value below is keyed on it, never on the timeframe. Set in ONE place
  (today: the main structures = parent, the M15 subs = sub). With a third timeframe, a middle structure is a parent of
  one and a sub of another: ask the user then.
- `known_k` = the structure's existing floor (`build_tape`'s `exists`); `end_k` = H1: the `STATE_CHANGED` to reversal; a
  sub: its `end_idx`. A structure is one H1 sid / one unique sub (a sub on both lenses once; the copies must be equal —
  asserted: 3 subs on S_X1, equal).
- Indices only through `structure/event_fields.py`: `bos` at `event_moment`, anchor `bos_anchor_idx`; `cts` = the
  CTS_ESTABLISHED + every CTS_UPDATED at `event_moment`, anchor `cts_anchor_idx`; `conf` = the CTS_CONFIRMED, anchor
  `cts_anchor_idx`.
- `cand` = the unlocked next BOS (§8.2 (a), the user's option 2): each new STRICT extreme against the direction (a tie
  keeps the first), from the CTS_CONFIRMED candle itself to the candle before the next cycle's BOS_CONFIRMED, else to
  the structure's end. At the lock the line takes that BOS's own anchor.
- An H1 point on the M15 view: `data_bridge.map_candle_to_lower_tf` with the side of the price (+1 for a high, −1 for a
  low; its tie rule: the last — it decides one drawn corner on S_X1, s1 c0's CTS: 12-29 12:45, not 12:30), never the
  last-of-hour mapper. A sub point on the H1 view: the H1 candle holding it.

### 9.3 The lines, dots and marks (the page)

The vertices at clock k — nothing before `known_k`; else, over the cycles whose BOS is confirmed by k: BOS, then the CTS
(its latest anchor; the confirmed one once confirmed), then — CTS confirmed, next BOS not yet — the pullback candidate;
last the close of the current candle, left out while the newest vertex sits on the view's current candle.
- **Every cycle** is drawn, past cycles of a late structure included, on both views (the user's option 1).
- **Full** = a segment that starts at a BOS, or joins two locked anchors; **light** = every other one.
- **Ended** (§8.2 (e), the user 2026-12-24): frozen at the vertices of its end moment, the never-locked piece included
  (light, as every unlocked piece); no line to a "current close", it has none. Drawn exactly like a live one — same
  width, shades, dots, marks. A PARENT is always shown; a SUB only while "ended sub lines" is ticked.
- **Dots:** one per vertex (BOS, CTS, pb), filled when locked, hollow when not; label `H1 s1 BOS c1` / `s3 pb c1` (the H1 structure's
  number too: ended structures stay, so `H1 BOS c1` would appear twice).
- **Moment marks:** a diamond beside the candle that confirmed a BOS (= the cycle's CTS established) or a CTS, on the
  side away from the dot, the SAME AREA as its dot (half-diagonal = 1.25 × the dot's radius); hidden by default (the
  user 2026-12-24: "a bit crowded"), the moment always in the dot's hover. The reversal candidate keeps its own dot.
- **Ended with its CTS never confirmed:** the last segment is BOS → CTS, full by the user's rule for a line that starts at
  a BOS; the hollow dot says it never locked (0 cases on S_X1).
- **Draw order:** all lines, parents first, then all dots, parents first (a sub on a shared corner stays visible), then
  the marks, the cues' candle pins (moved above a dot on their candle), then the labels.
- **Today's event dots go** (CTS est / CTS conf / BOS at their moments); their rows in "What changed" stay. The reversal
  candidate: a dark grey dot of its role's size at its own candle; it hides with its ended sub's lines.
- **Labels never print over each other** (the drafts showed it wherever two corners share a candle, e.g. s0's pb and
  s1's CTS at the reversal low, and where a corner meets a zone's label): labels that would overlap stack.
- **Hover** on a dot or a mark (every one within reach is listed): the event, its anchor candle, and only what is known at
  the clock — the confirmation's moment and how once locked, "not confirmed yet" before.
- **Values** (one dict in `export_tape.py`, per role; the user's, 2026-12-24): line width and dot radius parent 5 px,
  sub 2 px; light 0.3; colours by direction, darker than the candles: up #00695c, down #b71c1c.
- Boxes: "MS lines" (on) = the lines; "events" (on) = the dots and reversal candidates; "moment marks" (off) = the
  diamonds, with "events" on; "ended sub lines" (off) = an ended sub's lines WITH its dots and marks; "H1 layer" /
  "M15 sub layer" apply to all of them.

### 9.4 The zones

- The outline keeps today's box (base candle → now / its end), a solid line. The FILL covers a candle iff the zone
  was active at one of that candle's M15 closes: per active stretch `[a, b)`, from a's bar to the bar of `b − 1` (now,
  while live; through the end candle for the stretch the zone ended in, like the charts), intersected with each bound
  step's x-range, bars merged so that none is painted twice. Nothing before the known candle, nothing on an inactive one.
  **An ended zone** (the user's answer in the demo, 2026-12-24: "Keep it. However the dashed borders look messy. Instead
  let's apply lighter to both fill and the borders keeping the straight line borders. To further differentiate, the
  non-ended zones should also have slightly darker fills (borders are fine)"): a lighter fill on its active
  candles, a SOLID border at 0.35. **A live zone:** a stronger fill, border 0.9 unchanged. The values, after the user saw
  them (2026-12-24: "let's also try slightly darker from 0.5 to 0.6. Also the ended zones shading should also be a bit
  darker since some of the yellows and oranges are barely visible to see"): **live KL 0.5, POI 1.0; ended KL 0.15, POI 0.3, in
  the charts' colours, the same live and ended** (the user, the same day, their last word: "let's keep the original yellow
  and orange, same yellow / orange for live & ended.. For ended yellow / orange, let's change strength to 0.3. Keep live
  yellow / orange strength at 1.0"). Tried on the way and dropped: KL 0.6 / 0.2, POI 0.75 live, 0.4 ended, a darker
  yellow / orange. A parent's fills × 0.75, as before. A live but
  inactive zone keeps its dotted outline.
- **Borders** by role (the user 2026-12-24, 1c-7): every parent zone 4 px (5 until the user played it), every sub zone 1 px, all four sides alike
  (today 2 / 1 with a heavier inner edge). Colour by side, a POI's = the KL zones' (sell red, buy green), set in
  `export_tape.py`'s `style`, never in `style_registry.py`. ONE outline around the whole zone, no line between its bound steps (16 of the
  59 zones have several, up to 17). The dots' lengths scale with the width; a cue's orange pin outline sits outside it.
- "collapsed zones" (off; parent and sub apart since §9.4b), independent of "ended zones" (neither box shows the other's zones): an ended zone's light outline, never filled, from its base candle to the
  moment its structure became known (the moment it is recorded as confirmed AND ended).
- "What changed" lists a collapsed zone once, only while its box is ticked; "Zones live now" never.

- **A POI is known from its FIRST activation** (§8.3), not from `confirmed_idx`: `known_k` = the clock step of the first
  `active: true` entry of `activation_history` (floored as today); its later flips stay active / inactive stretches, now
  all inside the known window. `confirmed_idx` enters neither the tape nor the hover (it is the run's last activation, a
  look-ahead); the hover says when the latest stretch as of the clock began. 13 of the 18 confirmed POIs now appear before
  their cycle's last CTS update (9 before the fix): whether the PICK was knowable then is stage 2's check (the About text
  says so).

### 9.4a Navigation (the user 2026-12-24, 1c-7)

- Speeds 64 and 128 / s added. Default 16 / s (the user 2026-12-24, after playing; was 1), the three demo cases too.
- Two buttons, back 20 and forward 20 (Shift + ← / →): 20 candles of the chart's timeframe, whatever "Step by" says; on
  H1 from inside an hour, the first one forward closes that hour, the first one back is the previous hour's close. Clamped at the replay's ends; playback stops.
- Forward stops on the first pausing cue inside the 20, exactly as a step does (`firstPauseIn`, §7.4), so no question is
  jumped over; the next press goes on. "What changed" lists everything that changed over the skipped candles.

### 9.4b The zone filters split parent / sub (the user 2026-12-24, before stage 2) — BUILT the same day

> "For CTS zones, ended zones, collapsed zones, they should all have separate filtering for parent & sub. In other words, I
> can filter out just sub CTS zones while keeping parent CTS zones (this should actually be default). For ended and
> collapsed zones, by default they should all be off. However, I should have the option to show only parent collapsed
> zones or only sub ended zones."

View-only: the tape already carries each zone's role, kind and state; no engine file, no `/compare`. The three boxes become
six (`CTS_parent` on; `CTS_sub`, `ended_parent`, `ended_sub`, `collapsed_parent`, `collapsed_sub` off), keyed on the role,
never on the timeframe.
- **A CTS zone that has ended or collapsed needs BOTH its boxes** (the user, in the case `viewer-zone-filters-parent-sub`,
  entries `20261224T082819Z-1` and `20261224T083044Z-2`: the recommended option, then "Yes, finish it as shown"): an
  unticked box always hides its zones. The other option (the ended / collapsed box alone) would bring back 9 hidden sub CTS
  zones under "ended zones: sub" at 2025-12-29 13:30 (25 zones instead of 16).
- "What changed" and "Zones live now" follow the CTS and collapsed boxes, as before: a hidden sub CTS zone is not listed.
- The layer keys `CTS` / `ended` / `collapsed` are gone (a scenario that names one is refused, no alias); a saved entry
  keeps the keys it was written with. The two older demos use the defaults, the H1 one + `ended_parent`; their notes that
  named the old boxes were corrected (no question's text or options touched).
- Checked: all 64 settings of the six boxes, at a moment holding all 12 kinds of zone, draw exactly the zones a second
  filter of the tape gives (`e2e_ms_lines_check`, 26 checks; `e2e_feedback_check`, 63); 5 new mutants on the split.

### 9.5 Predictions (before code)

- The 59 zones and 86 events on the tape: equal field by field to today's, apart from `id` and the new
  `collapsed` — except the four POIs of §8.3, whose `known_k`, first step's clock and active stretches change: H1 s1 c2 → k 3611 (clock
  2026-01-09 13:00), sub 0 c4 → 1793, sub 1 c2 → 1940, sub 4 c0 → 3283; zones 59 → 71 (+12); "not drawn" 14 → 2 (the two POIs never confirmed); the candles equal.
- `tape["ms"]`: 11 structures, 27 cycles; for all 16 locks, the last candidate before the lock = the locked BOS anchor
  (`bos_candidate_derivation.txt`).
- The vertices and each segment's shade at 15 moments of subs 2 / 3 and H1 s0 / s1:
  `plans/plan_y_inputs/ms_lines_predictions.txt`, written before the build (two of them just after an end: sub 2, s0). E.g. sub 3 at 2025-12-29 09:30 (its first moment): BOS c0, CTS c0, BOS c1 locked, CTS c1 unlocked at the
  09:00 candle, one before the moment candle; at 13:15 the CTS locks; at 2025-12-31 02:15 the 12-30 06:45 candidate
  locks as BOS c2.
- The two older demo cases: every cue at the same clock step; both saved answers still count. Visible in the H1 one: s1
  c2's POI appears at 13:00 with the BOS zone (its note names only the BOS zone → updated). Both intro notes say "every
  layer on" → updated.

### 9.6 The demo case `viewer-demo-ms-lines`

M15 view, step tf, 1 / s (16 since the user's play-through), 2025-12-29 08:30 → 2025-12-31 03:00 (170 steps); hand-picked: sub 3 shows a late structure
with a past cycle, CTS updates, both locks and a late zone in one stretch, the H1 parent's own line above it. Cues: the
settings; sub 3 appears (its past cycle's lines drawn, its BOS zone an outline until now) as sub 2 ends + the "ended sub
lines", "moment marks" and "collapsed zones" boxes to try; the CTS locks; the pullback candidate at its furthest; the
BOS locks (its zone's outline before the known candle, its fill after); one question. The line formatting is signed off
(§8.3), so the question is the one thing the draft never showed: how an ENDED zone is filled — lighter on its active
candles (built; recommended) / like a live zone, dashed / outline only.

### 9.7 Verification

- pytest: the §9.5 predictions; the record's rules on synthetic events (up and down; a tie; a re-confirmed CTS never
  steps the candidate back; an unconfirmed last cycle; a structure's end); a POI of a collapsed cycle; no point known
  before its candle closes; the new layers. Mutants on each rule.
- The end-to-end check, extended: the page's vertices and shades at the 15 predicted moments; an ended H1 structure
  still drawn, not faded, its never-locked piece light; an ended sub hidden until its box is ticked, then not faded;
  stepping back undoes a lock and an end; no fill left of the known candle; the four boxes and their defaults; the zone borders 4 / 1 px, a POI's in its side's KL border colour; 20 forward then 20 back returns to the same candle (on
  H1: from an hour's close), a skip stops at an unanswered question and at both ends; playback at 64 and 128 / s stops at a cue exactly; no two labels overlapping
  at the reversal; the hover on a dot; no page error. Screenshots inspected on both views.
- **No look-ahead, by comparison:** at sampled clock steps the page's vertices, marks, fills and hovers from the full
  tape = those from the same tape with everything after the step cut off.
- The predicted vertices recomputed in the test from the events CSV by separate code; both views, the closing vertex too.
- `SPEEDS` = the page's options; the boxes' HTML defaults = `VIEW_DEFAULTS`; every layer box recorded in an entry; the
  keys still work after ticking a box (today Space re-ticks it); the page's zone snapshot = the server's.
- The end-to-end check starts from a copy WITHOUT the saved answers (it failed at HEAD: both questions are answered).
- The server restarted; the user plays the case.

### 9.8 Out of scope

The hierarchical ended-zones filter (1c-P1, parked); the lines' as-of values audited
against cut-off re-runs (stage 2 — until then provisional like every tape element), and the POI picks (§9.4); the parked engine question.

### 9.9 Cold plan review (2026-12-24; 2 read-only lenses, 465k tokens — 210k + 255k; estimate 0.5M)

Confirmed by both: the line rules and every value in §9 = the user's latest words; the vertices at 15 of 15 moments
recomputed from the events CSVs; all 765 line points sit on their anchor candle's extreme, none ahead of its clock step.
Corrected in the text above: the POI hover leaked the run's last activation; the fix's effect on `steps` and on the H1
demo's note; labels without the structure number; the old dots' fate; the end-to-end check failing at HEAD; skip back
from inside an hour; collapsed zones leaking through "ended zones"; double-painted H1 bars; pins buried under dots; Space
dead after ticking a box; the demo question re-asking a settled point; the missing checks (§9.7).

### 9.10 As built (2026-12-24)

**Every §9.5 prediction held, none was adjusted:** 59 → 71 zones (12 collapsed), "not drawn" 14 → 2, only the four POIs of
§8.3 changed and to the predicted steps, the 86 events and the candles equal; 11 structures, 27 cycles, 765 line points
(the draft's, all equal); the two older demos at the same clock steps, both saved answers still counted.

| Check | Result |
|---|---|
| pytest, the full suite | 2,266 passed (2,253 + 10 tape tests + 3 view cases) |
| `e2e_ms_lines_check` (22 checks; 24 with the ended zones' look) | all pass: 2,002 lines (6,136 corners; 3,898 full + 1,000 light segments) = `ms_lines_expected.py`, a second computation from the CSVs as of each step; 7,384 zone snapshots = the server's; nothing shown changes when the tape is cut off at the step (1,353 lines, 3,057 zones, both views); filled bars exact, none painted twice; the boxes, skips, keys, hovers; 32 / 64 / 128 per s measured as 32 / 66 / 142 |
| `e2e_feedback_check` (57 checks) | all pass, the third demo's six cues included |
| `mutants_1c.py` (33: 17 tape, 16 page) | all killed; two more left out as unable to change anything (the reasons are in the file) |

"No look-ahead" here means the DRAWING shows nothing the tape stamps later than the clock. Whether the tape's own stamps
are right is stage 2's check (§9.8).

**Built beyond the text above:** every checkbox and list gives the keyboard back after a change; a zone that switched off
and on says in its hover when its latest active stretch began; a page's test hook breaks one function on purpose
(`e2e_browser.mjs`, `MUTANT`). `plan_y_inputs/collapsed_definitions.py` read the stage-1b tape: its `.txt` stands as the
record of the decision and no longer reproduces.

**No landing review** (the user 2026-12-24, on Claude's recommendation: "we can skip"): the change only draws, and the checks
above caught every rule broken on purpose.

**Played by the user 2026-12-24** and its question answered (entry `20261224T073236Z-1`): the ended zones' look changed and
built the same day (§9.4). Next: stage 2 ⇧.

## 10. Stage 2 — where it starts (written 2026-12-24); the design points §10.2–§10.7; THE PLAN §10.8 (2026-12-25)

**The question:** are the tape's stamps right? Stage 1c showed only that the page draws nothing stamped later than its
clock. Scope: §7.1 D6 (what changes when we can / cannot act, and anything with a lifecycle; Claude's notes exempt).

**Known suspects to measure first** (a cheap script: re-run the pipeline on data cut at a few moments, list what differs
from the tape there):
1. **The POI's pick.** The IC is identified on the cycle's final fib, its activation can be stamped earlier: 13 of the 18
   confirmed POIs appear before their cycle's last CTS update (§9.4). H1 s1 c2: IC 859, active from 902, last CTS update
   905 (§8.3). Was that candle, and its band, the pick at 902?
2. **A POI's hover rank** (`ip_rank`) is the finished run's value, shown from the POI's first moment.
3. **The zones' bounds** at each step, and a zone's first known step (`confirmed_idx` and the structure floors).
4. **The H1 structure's known step** (its first KL zone's confirmation) and the subs' `start_idx`.
5. **MS back-fills:** a range back-fill looks ahead and its effects are undone (LANDMINES); a bounded MS run uses
   truncation semantics, not prefix equivalence.

**Then built** (§3 stage 2): the tape exported from the run itself (`tape.kind` = `"run"`), the stable zone IDs, the check
on sampled cuts. **A look-ahead that is found** is shown to the user in the viewer with its numbers before anything is
fixed; a fix in the engine = `/compare` against S_X1.

### 10.1 Step 1 — measured (2026-12-24): the replay against re-runs on cut data

**The instrument:** `plan_y_inputs/cut_rerun.py` (+ `cut_rerun.txt`, its full output). A CUT at H1 candle T = the world at
that hour's close: H1 candles 0..T, M15 candles up to the hour's last one (clock step k), the same history before the frame.
`run_pipeline` runs on it in memory (the M15 fetch served from a cache; nothing written to `artifacts/`), its output goes
through `export_tape.build_tape`, and the result is compared with the PLAYED tape (S_X1) as of step k: every zone (bounds,
active stretches, end, hover), event mark and market-structure line the page can show at k. Subs are matched by
(direction, first candle), never by `sub_id`. Self-check: the uncut run through the same writer IS the played tape (157
elements, 11 lines). One cut = one process; 998 cuts (every H1 candle 60..1057) ≈ 10 minutes at 16 at a time, cached.

**Result:** 495 of the 998 moments are identical; 503 differ, in five kinds:

| Kind | What the replay shows vs the re-run | Where (H1 cuts) | The code that does it |
|---|---|---|---|
| 1. The window's first structure | The replay: H1 structure 0 = BUY from H1 115 (step 463). The re-runs up to H1 171: a SELL structure 0 from 11-19 (BOS zone 0.56586–0.56595, a confirmed CTS, a sub of its own); from H1 172 the buy one, dated back | 60–171 (112) | `structure_engine` Scenario 1: `identify_start_scenario_1(df, input_idx=df.index.max())` — the furthest-back of the frame's highest high / lowest low; the frame's high was before its low until H1 172 made a new high |
| 2. A first_confluence sub dated back | sub 0: live on the replay from step 1020 to 1940, in no re-run before H1 485 (its whole life is over 3 M15 candles before the engine can build it). sub 2 / sub 5: the re-runs END them at the parent cycle's end (2611 / 3611, `parent_end`) and bring them back at H1 683 / 935; the replay shows them unbroken (+ sub 2's CTS_CONFIRMED and CTS zone at 2612) | 255–484 (230), 652–682 (31), 902–934 (33) | `first_confluence_trigger.detect_first_confluence_triggers`: the trigger is at the parent BOS_CONFIRMED moment and `pending` until that cycle's CTS_CONFIRMED (H1 485 / 683 / 935); the record then starts at the dated-back moment |
| 3. A POI picked, later replaced | sub 3 c1: the re-runs have a POI 0.58279–0.58318 (IC 12-29 04:00) from step 2829, replaced at 2841 by 0.58182–0.58233. sub 3 c2: the same candle again from 2992, replaced at 3027 by 0.58096–0.58118. The finished run keeps only the last pick, so the replay shows no POI in between | 707–709 (3), 748–755 (8) | the pick is re-made while the cycle's CTS (its fib) still moves; the exports hold the final pick |
| 4. A pattern still forming | H1 897–901: the replay has the Rev cand mark at 897 (its pattern completes at 902) and holds the H1 BOS zone's bottom at 0.5736; the re-runs have no mark and move the bottom 0.57305 → 0.57272 → 0.57264 → 0.57263. The same on three sub marks (cuts 616, 706, 1049). Three cuts where a breakout pattern was forming: the re-run widened a CTS zone the replay leaves alone (651, 747, 1038) | 897–901 (5) + 6 single cuts | `market_structure._schedule_reversal_from_anchor` stamps REVERSAL_CANDIDATE at the pattern's FIRST candle (`detect_best_for_anchor` reads its later candles); at a data edge the pattern is not found, so the anchor counts as failed and the threshold moves |
| 5. Hovers | a sub zone's hover names both lens charts before the sub has a record on the second; once a POI's fib band (`ic_band`: tape 80-100, re-run 61.8-80, cuts 1044–1045) | 81 + 2 | `export_tape` hover fields = the finished run's values |

**§10's suspects:** (1) the pick: no POI is on the replay before a re-run has it — H1 s1 c2 (IC 859) is the pick in every
cut from 902; found instead: kind 3, the earlier pick that is lost. (2) `ip_rank`: no difference at any cut; `ic_band`:
kind 5. (3) bounds and first known steps: only inside kinds 1 and 4. (4) the structures' known steps: kinds 1 and 2.
(5) MS back-fills: kind 4.

**What this instrument cannot see:** (a) anything shorter than an hour (an M15-level cut is not built); (b) a decision
taken with later candles where the cut run assumes the same outcome — a close-break whose reversal pattern never confirms
is stamped at the close-break candle in both, though live it is certain only when the watch window closes; (c) each cut
run is itself a batch run: inside it the sweep still processes a dated-back trigger at its dated-back moment.

**Shown to the user before anything is fixed** (the rule above): the case `casebook/stage2-replay-vs-rerun` — one note
per kind 1–4 with its numbers, and the first design point as its question: what the replay (and later the backtest)
shows at a moment — the re-run's reading, the finished record with late stamps, or today's. Nothing is changed in the
engine or the tape yet.

### 10.2 The design points — one kind at a time (opened 2026-12-24)

**The first question was too broad.** The case `stage2-replay-vs-rerun` closed with one bundled question (what the
replay shows at a moment: the re-run's reading / the finished record with late stamps / today's). The user (2026-12-24,
no option chosen):

> "I'm not sure I understand the issue here. Can you explain more? Can you also provide more details on the different
> options?
>
> For sub 5, what do you mean it ended and came back? Remember subs can persist across parents, and that's the whole
> point, so correct behavior should be sub5 c0 POI was continuously active throughout the entire period. That is not
> something we would know ahead of time as before the re-write, that zone was valid and active."

**What it changes.** Two questions were mixed in one: (i) what the CORRECT reading at a moment is — the user's rule, per
kind; (ii) whether the engine, given only the candles up to that moment, produces that reading. For sub 5 the finished
record IS the user's rule (a sub persists across parents; PART4 §17.1), and the re-run is what is wrong: the engine's own
log of the run cut at H1 915 has `sub_id=5 … end=3611 reason=parent_end` and `unresolved … parent=(1,2)
type=first_confluence trigger_idx=3611 reason=pending`; the run cut at H1 935 has `end=None` and the new record dated back
to 3611. So "exactly what a re-run gives" is not a safe target while the engine's as-of reading differs from the rule.
Each kind of §10.1 is therefore brought on its own: the correct reading first (the user's), then which side is fixed —
the engine's reading at that moment, or the record's stamp.

| # | Design point | Case | Status |
|---|---|---|---|
| 1 | A live sub at its parent's end (subs 2 and 5): what the engine says until the new parent's first_confluence search can run | `stage2-sub-at-parent-end` | ANSWERED 2026-12-24 (§10.3): the user's rule — live without a break; a duplicate probe is known at its trigger |
| 2 | A first_confluence probe that RUNS (sub 0): its two weeks of life are written after the fact; what the cycle's confluence sub is before the probe is final | `stage2-first-confluence-probe` | ANSWERED 2026-12-24 (§10.4): nothing to trade before the probe is final; known ≠ actionable; a record creation idx |
| 3 | A POI picked, then replaced (sub 3, twice): what a cycle's POI is while its CTS is still extending | `stage2-poi-pick-replaced` | ANSWERED 2026-12-24 (§10.5): the current pick is live; a replaced pick ends as re-picked, both on the record |
| 4 | A pattern still forming: the Rev cand mark and the zone edge during an open reversal watch (and a breakout pattern on the CTS side) | `stage2-pattern-forming` (+ `stage2-failed-break`) | ANSWERED 2026-12-24 (§10.6): undecided while the pattern forms — the edge held, a watch mark, the outcome stamped where it is decided; + the user's real-time watch rule (§10.6b, case `stage2-watch-rule`) and their WATCH SETS (§10.6c, case `stage2-watch-set`: overlapping watches, each with its own lock, a tracker of the edge as if unlocked; the first success wins everywhere) and their FINAL real-time pattern rules (§10.6d: one evaluator for all four patterns, `continuous` on its own shape, shape 3 accepts a maru second candle, the tie order) — CLOSED |
| 5 | The window's first structure (Scenario 1 reads the whole frame) | `stage2-first-structure` | ANSWERED 2026-12-25 (§10.7): the rule stays (the input candle, half a year back, the earlier of the two extremes); the input candle = the last knowable candle, everything up to it is history; today's replay window is all history, knowingly; the backtest mode (pull = the backtest window + half a year before it) comes later (register §F). In the stage 2 check a cut re-run is given the finished run's pick |
| 6 | Hovers (lens names, the POI's fib band) | — | view-only, with the build |

### 10.3 Design point 1 answered — a duplicate probe is known at its trigger; the first_confluence checks (2026-12-24)

**The user's answer** (the case `stage2-sub-at-parent-end`, "Something else"; sent twice, entries `20261224T172834Z-1` /
`…172836Z-2`, the same text):

> Ok on this particular issue, there are some things I would need to clarify. First specifically for sub 5 lifecycle,
> what is the start & end. If everything was implemented correctly, then its lifecycle start should be 2026-01-08 07:00
> and lifecycle end should be 2026-01-13 16:30. If that is the case, then from a lifecycle perspective, it would be
> known in that entire period that this zone was active. If I recall correctly, the logic that governs this notes that
> when the unique sub has multiple triggerrecords where one record’s end is on the same idx as another record’s start,
> then the lifecycle extends.
>
> However, I think your point here is still valid in that there will be a period where although the new structure has
> started, the final structure would not be “known” until a later time. I think this is an issue specific to first
> confluence triggers because the probe it uses to finalize structure runs and updates in realtime such that the
> finalize idx will often be far out in the future from the trigger idx (other triggers do not have this issue because
> trigger idx will generally fall on finalize idx, so we “know” as soon as they are triggered). The first confluence
> probe starts as soon as parent CTS established, but would have to wait for either 2 CTS or CTS confirmed to finalize.
> The final structure shape cannot be known at parent CTS established. However, at the moment parent CTS is established,
> it guarantees that a new parent cycle was confirmed. As a result we also know that a confluence sub must exist at this
> point which is why we started running the probe, but we just don’t know its final structure yet until probe is
> finalized. So although the final structure is not known, assignment to parent can be known at that point because we’ve
> started the probe. Therefore, it shouldn’t break the rule of knowing before the moment.
>
> We can take this a step further even. Please check my logic & understanding. But I think it may be the case that the
> probe that runs for the first confluence here is actually a duplicate of a prior existing structure (in this case the
> existing sub 5). If I recall correctly, we should have logic around if we have the same starting idx, direction, and
> TF for a retrigger, it would be a duplicate of an existing structure and we can bypass/skip. Do we also have this
> logic for the probe. If so, then it’s even more reason that it indicates the structure persists and should be known
> this whole time. So any time you have a probe run that’s skipped because of a duplicate already existing structure, it
> effectively immediately indicates that everything should already be “known”, and any assignment / mapping or
> downstream logic can happen immediately. If the previous existing structure is still active, then it will keep
> persisting via its own MS run.
>
> Now from a logging perspective, I’m also curious how we would account for this. What are we currently logging in
> triggerRecords? I think we do have a record dt currently for triggerRecords. Remind me again what that’s logging? Is
> it also a realtime or a historical dt log? If it’s realtime, and indicates realtime a record is created, then we can
> leverage this. Record creation would be tied to when we know a triggerRecord WILL exist, and that should be at trigger
> (with parent floor). Assignment can then happen then even if the finalized structure (and potentially other data
> columns) is not known yet. For probes that are skipped due to being duplicate, then most of the information / data
> should be known immediately at probe trigger since we are copying over from an existing record.

**Each point, checked against the code and the save (S_X1):**

| The user's point | What the engine has |
|---|---|
| Sub 5's lifecycle is 01-08 07:00 → 01-13 16:30, known throughout | Start M15 3491 (the candle that closes 01-08 07:00) — yes. End M15 3819 = the candle that opens 01-13 16:45 and closes 17:00 (`same_dir_replacement` by sub 7), not 16:30. Three records: counter `[3491, 3611] parent_end`, confluence `[3589, 3611] parent_end`, the new parent's first_confluence `[3611, 3819]` |
| A record that starts on the idx another one ends extends the sub's lifecycle | Yes — PART4 §17.5; the reason the FINISHED run has sub 5 unbroken |
| The first_confluence probe runs in real time from the trigger and finalizes on 2 CTS or the parent's CTS confirmed; other triggers finalize at the trigger | The STAMPS say so (`trigger_idx`, `probe_finalize_idx`; for the other types the sweep asserts finalize == trigger). The CODE does not run it that way: `detect_first_confluence_triggers` marks the trigger `pending` until the parent cycle's CTS_CONFIRMED exists, `_Sweep._phase0_fire` logs a pending trigger as unresolved without calling the resolver, and the probe then runs once, bounded at the parent CTS anchor, and is stamped at its (earlier) finalize candle |
| A probe that is a duplicate of an existing structure is skipped, so everything is known at once | Yes, the probe cache (`_probe_with_cache`, §17.8): key = (parent path, TF, direction, the probe's INPUT candle); for a first_confluence the input is the parent BOS anchor price-mapped to M15 — known at the trigger. The full run's log: `[probe_cache] APPROX hit first_confluence sid=1 cycle=2 key=(-1,3304) … -> starting_idx=3304 finalize=3491 cond=no_retrace` (sub 5) and `… sid=0 cycle=1 key=(1,2365) …` (sub 2): both probes were skipped. What kept the engine from saying so at the trigger: the pending check comes BEFORE the cache lookup |
| What a TriggerRecord logs; is there a record datetime | No datetime and no "created at". Candle indices: `trigger_idx`, `probe_finalize_idx` + `probe_finalize_condition`, `parent_floor_idx`, `start_idx` = the latest of those three, `trigger_end_idx` / `end_idx` / `end_reason` / `ended_by_sub_id`, `seq` (creation order within the sweep), + the historical `probe_input_idx`, `starting_idx`, `parent_bos_anchor_idx`. Each is DEFINED as a real-time moment; none records the candle at which the engine was first able to write the record |

**Measured — the duplicate looked up at the trigger** (`cut_rerun.py`, `CUT_VARIANT=fc_dup_at_trigger`: an in-memory
patch, no engine file changed — a pending first_confluence looks in the probe cache first; a hit writes the record at
the trigger, a miss stays pending). 92 runs (the full run + H1 645–690 + 895–940): the full run is still the played
tape; H1 652–690 and 902–940 have **0 differences** (before: 31 + 33 hours with sub 2 / sub 5 ended). What is left in
those ranges is the other kinds (651, 895–896, 897–901).

**Measured — the one probe that RUNS on this window** (sub 0; `fc_probe_live.py` → `fc_probe_live.txt`): the probe
replayed on the M15 candles up to k, for every k. Full run: start 454, `second_cts_reached`, finalize 1020 (bound 1794).
- End bound = k ("nothing after now exists"): start 454 at every k ≥ 458 — before the trigger (463) — and
  `second_cts_reached` from k = 1020. So the record's answer WAS knowable at its stamp, and the candidate never changed.
- No end bound (`probe_end_idx=None`, the code's own live-mode path): start **385**, finalized at 433 — a DIFFERENT
  sub, because that path skips Phase 1's retrace reset. The live-mode path is not equivalent to the batch one (for
  Week 10's live mode).
- In principle: Phase 1 reads the retrace window up to the parent CTS anchor (1794), i.e. past the 2-CTS finalize
  (1020); a deeper qualifying retrace in 1021..1794 would move the start after the stamp says it is final. 0 here.
- On 11-25 11:30 (M15 630) the low 0.55914 is 2.8 pips inside the candidate's cycle-0 BOS zone (0.55874–0.55942); the
  sub is on the record only from 1020.

**For the stage 2 plan** (engine changes, each its own `/compare`): (1) a pending first_confluence whose probe is a
cache hit is recorded at its trigger (expected: no change to a finished run); (2) a first_confluence probe that runs is
evaluated as the candles arrive, final at the 2nd CTS or the parent's CTS confirmation — and final means final (Phase 1's
window ends there too); (3) a logged candle "the record was first knowable" per TriggerRecord, which the no-look-ahead
check asserts against. Open with the user: what the cycle's confluence sub is between the trigger and the probe's
final answer (the case `stage2-first-confluence-probe`).

### 10.4 Design point 2 answered — known is not the same as actionable; the record's creation idx (2026-12-24)

**The user's answer** (the case `stage2-first-confluence-probe`, entry `20261224T175530Z-1`): the first option —
"Nothing to trade yet. The record exists from the trigger (probe running); the sub and its zones start when the probe
is final, as the replay shows today". With it, in the chat (verbatim):

> I was not aware that probe does not run until CTS confirmed along with the duplicate check. I’m not sure why we
> implemented it that way and it should not be the case. Given that we are now in a live environment, the probe logic
> should also be running in realtime. Therefore, probes should run as soon as they are triggered. When trigger dt =
> finalize dt, then all data would be historical and it should be instant. But when trigger <> finalize, the probe would
> need to run at trigger (assuming trigger dt is realtime and not historical). CTS confirmed is simply a cap on the
> length the probe can run, but the probe can end before reaching that cap.
>
> For trigger record logs, are these all the data? Are we logging anything else? Can you provide me with the actual
> column names?
>
> But based on what you provided, I think what I’m looking for would be something like record creation idx (realtime),
> and it would be the latest (max) between trigger candle and parent cycle’s start. This would be similar to record
> start (lifecycle) but removes finalize idx. I think this in theory should also be the same as creation order. Please
> help double check, but if we order this creation idx it should match the creation order. If that is the case, then we
> can replace creation order with this new field instead. This should indicate the realtime the probe starts running,
> and at that moment assignment can be known while other things may not be finalized. In the event that the probe is a
> duplicate and skipped, then at creation idx, we should also already know assignment along with any other existing data
> from the existing sub.
>
> So here we separate the idea of lifecycle start from when something is known. It preserves the definition that
> lifecycle start & end indicate real time when decisions / actions can be made. But certain things can be known before
> lifecycle start, but we cannot act on it. This is consistent with my answer of “nothing to trade yet”. Does that make
> sense?

**The rule (the user's):** a record's lifecycle `start_idx` / `end_idx` stay the real-time moments at which decisions
and actions can be made. Something can be KNOWN before the lifecycle start without being actionable: a record is
created — its assignment to the parent cycle known — at `max(trigger candle, parent cycle's start)`; its structure is
known when its probe is final; it is actionable from the later of the two (= today's `start_idx`). A probe runs from
its trigger, candle by candle; the parent's CTS confirmation is only a cap on how long it may run. A probe that is a
duplicate of an existing sub is known in full at the record's creation.

**Checked** (`plan_y_inputs/record_created_idx_check.py` → `.txt`; 5 distinct windows — PLAN_X's five, of which
2025-12-01 → 2026-01-20 extends to the reference window's frame — 35 trigger records):
- `start_idx == max(created_idx, probe_finalize_idx)` with `created_idx = max(trigger_idx, parent_floor_idx)`: 35 of 35.
- Sorted by `seq` (the logged creation order), `created_idx` never goes backwards: 0 steps on every window. The user's
  expectation holds.
- Two records sharing one `created_idx`: 0. The floor above the trigger on a record: 0 (the triggers of a dated-back
  parent cycle that precede its floor are all `collapsed_parent_cycle`, no record).
- The probe final BEFORE creation (a duplicate / cached probe): 11; AT creation: 19; AFTER: 5 — all `first_confluence`
  (2 `second_cts_reached`, 3 `no_retrace`).
- `seq` cannot simply be replaced: it is the sweep's deterministic tie-break — `(start_idx, seq)` sorts in
  `lifecycle_sweep`, `cross_fib_limit`, `entity_df_mutation`, the M15 chart, the heap's order keys — and two records
  CAN be created on one candle (both lenses, or a sub's reversal and a parent trigger). Recommendation: add
  `created_idx`, keep `seq` as the within-candle order.

**The TriggerRecord's logged columns** (`*_M15_<lens>_triggers.csv`, 24): `lens`, `parent_sid`, `parent_cycle_id`,
`trigger_sub_sid`, `sub_id`, `trigger_type`, `trigger_idx`, `probe_finalize_idx`, `probe_finalize_condition`,
`parent_bos_anchor_idx`, `probe_input_idx`, `starting_idx`, `direction`, `sub_tf`, `relative_dir`, `parent_floor_idx`,
`start_idx`, `trigger_end_idx`, `end_idx`, `end_reason`, `ended_by_sub_id`, `seq`, `extra_trigger_idxs`,
`is_zero_length`. In memory only: `pool_idx`, `ended_by_pool_idx`, `source_trigger`. No datetime column.

**For the stage 2 plan** (replaces §10.3's list): (1) a first_confluence probe runs from its trigger, as the candles
arrive — a duplicate (probe-cache hit) resolves at the trigger; one that runs is final at the 2nd CTS or at the cap
(the parent's CTS confirmation), and final means final: Phase 1's retrace window ends there too; the `pending` gate in
`detect_first_confluence_triggers` / `_phase0_fire` goes; (2) `created_idx` on every TriggerRecord (logged, exported);
(3) a record between `created_idx` and `start_idx` takes part in nothing (no incumbent test, no reference ladder, no
zone); (4) the no-look-ahead check asserts, per record, that everything it holds at `start_idx` is computable from the
candles up to `start_idx`. Each engine change its own `/compare`.

**Confirmed by the user (2026-12-24: "agreed on all three"):** final means final (nothing after the finalize candle
moves the starting candle); `created_idx` is ADDED and `seq` kept as the within-candle order; the name `created_idx`,
and a record between `created_idx` and `start_idx` takes part in nothing.

### 10.5 Design point 3 asked — a POI while its cycle's CTS is still extending (2026-12-24)

**The mechanism** (POI_ZONES_SPEC §2 "Anchor 2 (CTS) UPDATES as CTS moves", §4 "Lifecycle"): a cycle's fib runs from its
BOS anchor to its CTS anchor, and the CTS anchor moves while the CTS extends, until the cycle's CTS is confirmed and the
fib LOCKS. The IC selection reads that fib. The export derives each cycle's POI ONCE, on the final fib, and then
computes that pick's `activation_history` candle by candle ("not a re-run of the IC selection"). So the record has
the final pick from its first activation; a pick the engine had earlier, on the as-of fib, is not on the record.

**The example (sub 3, the only two changes of pick in the 998 hourly re-runs, §10.1 kind 3):**

| Cycle | New cycle (M15) | The as-of pick | The pick changes | The final pick | Fib locked | Price vs the first pick |
|---|---|---|---|---|---|---|
| 1 | 2829 (12-29 09:30) | IC 2808, 0.58279–0.58318 | 2841 (12-29 12:30) | IC 2821, 0.58182–0.58233 (Step 1B preferred it; `prior_imbalance_outranked_ic_idx` = 2808) | 2844 | high 0.58112, 16.7 pips under |
| 2 | 2992 (12-31 02:15) | IC 2808 again | 3027 (12-31 11:00) | IC 2930, 0.58096–0.58118 | 3086 (01-02 01:45) | high 0.57841, 43.8 pips under |

**Measured** (`plan_y_inputs/poi_before_lock.py` → `.txt`, the S_X1 save): 16 of the window's 18 POIs have their first
activation BEFORE their fib locks (3 to 252 candles before); for 3 of them price came inside the entry window (8 pips
on an H1 zone / 5 on an M15 zone, the OQ-3 values) before the lock: H1 s1 c2 (3.6 pips), sub 4 c0 (3.0), sub 7 c0
(1.5). A POI that is only actionable once its pick is final would have missed those. (This window only.)

**Asked** (the case `stage2-poi-pick-replaced`): while a cycle's CTS is still extending, what is its POI — the current
pick, live and tradeable, ended with reason "re-picked" when the selection changes (recommended: it is what the engine
itself reads at each candle); or known but not tradeable until the pick is final. Today's record (only the last pick,
from the candle it was first picked) cannot be known live.

**Answered by the user (2026-12-24, entry `20261224T183801Z-1`, the first option):** "The current pick is the POI: live
and tradeable from the candle it is picked. When the pick changes it ends there (reason: re-picked) and the new one
starts. Both stay on the record". For the plan: the POI derivation keeps every as-of pick of a cycle as its own zone —
the superseded one ended at the candle the selection changes, with a new end reason (name to settle in the plan; an
event-contract addition, not a rename) — and the last pick's first activation stays where it is. An engine change
(`/compare`): on the reference window it ADDS two POIs (sub 3 c1 and c2, IC 2808) and changes no other.

### 10.6 Design point 4 asked — a candle closes beyond a zone and its pattern is still forming (2026-12-24)

**The mechanism** (`market_structure.py`): on a CLOSE beyond the BOS threshold at candle i the watch starts
(`REVERSAL_WATCH_START` at i — real-time) and `_schedule_reversal_from_anchor` asks `detect_best_for_anchor(i, …)` for a
reversal pattern anchored at i, which reads the candles AFTER i (apply within `range_max_k` = 5). Found →
`REVERSAL_CANDIDATE` is emitted with `idx = i` and `meta["apply_idx"]`, the threshold stays frozen until the apply.
Not found → at once `BOS_THRESHOLD_UPDATED(reason="rv_anchor_failed")` at i (the edge := the candle's wick) and the
watch is cleared, so i+1… are processed against the moved edge. Both outcomes are stamped at i and both are decidable
only when the pattern completes or can no longer complete. The CTS side is the same: a breakout pattern anchored at i
that applies later (CTS_ESTABLISHED moment = the apply, real-time) vs a threshold expansion stamped at i. On a frame
cut inside the stretch the pattern is not found, so a re-run takes the "failed" branch — the §10.1 kind 4 differences.
MS never rewinds (`221b420`): the look-ahead is what replaced the rewind.

**The example:** H1 897 (01-09 07:00, close 0.57334 < the H1 s0 c1 BOS bottom 0.5736); `REVERSAL_WATCH_START` 897,
expires 902; `REVERSAL_CANDIDATE` idx 897, `apply_idx` 902, pattern `continuous`; the reversal at 902 (13:00). Re-runs
cut at 897…901: no candidate, the bottom 0.57305 → 0.57272 → 0.57264 → 0.57263. CTS side: H1 651 (12-24 01:00, close
0.58488 above the CTS threshold 0.58448), `one_maru_opposite` anchored 651, CTS_ESTABLISHED at 652; the cut at 651 has
a `CTS_THRESHOLD_UPDATED` the record lacks (also 747, 1038).

**How often** (the S_X1 save's events): H1 — 1 watch (the candidate completes 5 candles later); 5 CTS_ESTABLISHED with
a pattern, 4 applying 1 candle after the pattern's first, 1 five (the reversal's own). Subs (the confluence lens; the
counter lens has no watch) — 8 watches: 5 candidates (1, 4, 4, 5, 5 candles), 3 `rv_anchor_failed`; 18 wick-only edge
moves (`probe_no_break`, decided on their own candle). The hourly cuts sample one M15 candle in four, so the sub-level
stretches are mostly unsampled in §10.1.

**Asked** (the case `stage2-pattern-forming`): from the candle that closes beyond a zone until its pattern completes
or fails — undecided, the edge frozen, a watch mark from the close-break candle, the outcome stamped on the candle that
decides it (recommended: the engine's own rule — "while active, bos_threshold MUST NOT update"); or a failed break at
once, the edge moving each candle as the re-runs do.

**Answered by the user (2026-12-24, entry `20261224T184644Z-1`, the first option — undecided, the edge stays, a watch
mark, the outcome stamped on the candle that decides it), with, in the chat (verbatim):**

> see my response. For the H1 s0 rev cand label, I'm wondering if the cand indiciates candidate rather than candle. The
> mark is meant to indicate that this is where a potential reversal pattern may be forming, that is not too much to
> know. The behavior is also correct that BOS should be held at 0.5736 during the "watch" period (that's still the most
> up to date information we have). If reversal is successful, then no updates needed on the BOS (it already ends at the
> previous 0.5736 value). If not successful, then at that moment the price would immediately jump from 0.5736 up to the
> previous candle, to the new lower BOS outer. On appearance, the replay seems to be doing the right thing based on the
> results, but I'll take your word for it that it's still not right. Finally, for the current H1 s0 rev cand mark (and
> any other reversal candidate marks), let's replace "cand" with "watch" so it's more clear

**What follows from it:**
- `cand` = candidate, yes. The mark the viewer draws comes from `REVERSAL_CANDIDATE`, which the engine emits only when
  the pattern from that candle WILL complete; a close-break whose pattern fails gets `REVERSAL_WATCH_START` only (not
  drawn) and its edge moved on the same candle. So the replay is right where a watch ends in a reversal (the edge held,
  as the user describes) and too early where it fails: 3 of the window's 9 watches (sub 1 M15 2455 and 2460, sub 2 M15
  2816) — shown in the case `stage2-failed-break` (2460: the top 0.57897 → 0.57926 on the close-break candle itself).
- The user's rule for the failed outcome: the edge is held during the watch ("still the most up to date information we
  have") and jumps at the moment the failure is known, to the new outer over the candles up to then. For the plan: the
  candle at which a pattern anchored at i can no longer complete (≤ i + `range_max_k`); the catch-up over i+1…that
  candle (a later close-break inside it opens its own watch — 2460 → 2465 above); the watch mark from
  `REVERSAL_WATCH_START` (every close-break, real-time) rather than from the candidate; the same on the CTS side.
- **Relabelled (view-only, done 2026-12-24):** the reversal mark reads `rev watch` (`export_tape.EVENT_TYPES`
  "Rev watch"; the MS-line label in `viewer_template.html`), on the H1 and on every sub.

### 10.6b The user's real-time watch rule (2026-12-24, their notes on the case `stage2-failed-break`)

Four entries (`20261224T192039Z-1` … `211402Z-4`), verbatim.

At M15 2455 (12-22 12:00):

> Question here on this candle. Why was this not a reversal candidate? Is it because it does not meet the qualification to be an anchor candle of a breakout pattern?

At M15 2460 (13:15):

> I see. It looks like for this candle there is not even a marker for reversal candidate. This candle should have a marker correct (one that would now say "watch")?

At M15 2465 (14:30) — saved twice; this is the later save (`…211402Z-4`). The earlier one (`…211145Z-3`) is the same text
except its end: "Afterwards, I would like to see this same case again with the corrected logic. It should cover the 2 other
notes I made previously as well: … I would expect to see more watch markers now." (shown again as the case
`stage2-watch-rule`):

```text
So here's the first reversal watch marker I see. I think I have a better idea now what you mean by bringing in values that are known in the future. Here we have reversal watch labeled because this was a reversal that succeeded, which then retroactively wrote in rev watch.

The correct behavior in realtime should be that each candle that closes beyond the previous threshold can start a reversal watch, provided that they meet the conditions of being an anchor candle candidate. Those should be stored in the pattern's logic in structure_patterns.py. Each pattern will have must have conditions and then failable conditions that can wait for confirmation. A candidate is only disqualified from watch if it does not meet all the must have conditions as an anchor candle for any potential pattern.

These are the must have conditions for each pattern:

continuous
        if not all(int(c.direction) == int(direction) for c in [c0, c1, c2]):
            return None

        # Keep: only require the first candle to respect break_threshold
        if not self.check_break(c0, break_threshold, direction):
            return None

        # --- your "3 valid pattern shapes" (keep as the gate) ---
        valid_pattern1 = (
            c0.candle_type in ["normal", "maru"]
            and c1.candle_type == "pinbar"
            and c2.candle_type == "maru"
        )

        valid_pattern2 = (
            c0.candle_type == "pinbar"
            and c2.candle_type == "maru"
        )

        valid_pattern3 = (
            c0.candle_type in ["normal", "maru"]
            and c1.candle_type == "normal"
            and c2.candle_type == "maru"
        )

        if not (valid_pattern1 or valid_pattern2 or valid_pattern3):
            return None


double_maru
        if not (c0.candle_type == "maru" and (c1.candle_type == "maru" or c1.candle_type == "normal")):
            return None

        if not (c0.direction == direction and c1.direction == direction):
            return None

        if not self.check_break(c0, break_threshold, direction):
            return None


one_maru_continuous
        if not c0.candle_type == "maru":
            return None

        if not (c0.direction == direction and c1.direction == direction):
            return None

        if not self.check_break(c0, break_threshold, direction):
            return None


one_maru_opposite
        if not c0.candle_type == "maru":
            return None

        if not (c0.direction == direction and c1.direction != direction):
            return None

        if not self.check_break(c0, break_threshold, direction):
            return None

        if c1.candle_type == "maru" and (int(c1.is_big_maru_as1) == 1 or c1.candle_len >= c0.candle_len):
            return None


Notice how all these have the logic around:
if not self.check_break(c0, break_threshold, direction):
            return None

Or that the anchor candle must break the threshold, if there is one. This is essentially equivalent “each candle that closes beyond the previous threshold can start a reversal watch”, and is thus built in as a must have condition to be considered a reversal candidate. These must have conditions may also reference candles after the anchor candle. It’s important to note that at the potential reversal watch / pattern anchor candle in realtime, we would not know anything about future candles. If the pattern does not have the minimum number of candles available yet, it is effectively still “pending”. Thus at the potential watch candidate candle (or c0), it will always be pending because valid breakout patterns require at least 2 candles. When pending, at that point in time, we can only evaluate the must have conditions for c0 of a potential pattern. We must assume all other must have conditions related to c1, c2, etc. are met (or rather did not fail). If the must have c0 conditions are all valid for at least one of the patterns, then the candidate is a valid reversal watch (reversal_candidate). If there are more than one potential pattern, all of them are carried over to the next candle for analysis. Any patterns where c0 must have conditions fail can be immediately discarded. If must have c0 conditions fail for all patterns, then reversal watch does not start (pattern check fail), and BOS would immediately update at the candidate candle’s end. The next candle becomes another potential watch candidate, but again has to meet the must have c0 conditions. Each time the candidate fails, we immediately update BOS, and keep doing this until we find a valid reversal watch start. 

We then move onto the next candle during the “watch” after the initial watch candle, and now we can do the full check for all 2 candle patterns. At this point, we would either succeed, fail, or wait for confirm on the 2 candle patterns. For continuous pattern, we are still in pending, so we check the must have conditions for c0 & c1 while assuming c2 is true / does not fail. It is potentially possible that after 2 candles, we still have multiple potential patterns. E.g. something like this

double maru: wait for confirm
one maru continuous: success
continuous: pending (still waiting for 3rd candle)

Our established rules should always use the first successful pattern that happens in realtime (in the above example one maru continuous). At that point, the watch would be over, and updated information would be known (BOS never updated and ends since reversal successful). In the event that success happens at the same time for multiple patterns, I believe we should have some priority documented somewhere. Can you find that for me?

The watch would end if all carried over patterns fail on the 2nd candle, or in other words none can be carried over to the next candle. E.g. let’s say only 2 patterns were carried over this time from rev watch candle:

one maru continuous: fails (no wait for confirm)
continuous: fails c1 must conditions

At this point, the watch would end, and BOS would be jump immediately after the 2nd candle (but no updates in any of the previous candles from start of watch). If any patterns status at the 2nd candle’s end remains wait for confirm or pending (and no pattern is success), then the watch continues and those wait for confirm & pending patterns are carried over to the next candle. 

The remainder of the watch for future candles would follow the same flow. Any carried over patterns would first have their status updated. If there are any successes, watch ends and reversal is confirmed (BOS ends with no additional updates). If only remaining statuses are wait for confirm and / or pending, then watch continues to the next candle with those patterns. When watch continues, we do not update the BOS and it is effectively locked. If everything fails, watch ends and BOS gets updated while BOS of previous candles from start of watch remain locked & unchanged (do not retroactively go update). This continues until we either reach a success or every pattern fails / no patterns left. The max length of the watch is capped at 6 candles (2 candle pattern + up to 4 for confirm; 3 candle pattern + up to 3 for confirm). So any time the watch makes it to the 6th candle, at the end of the candle all remaining patterns will have to either fail or succeed. 

Now that was a lot of information. Please let me know if you have questions or want things clarified. It should cover the 2 other notes I made previously as well: the updated logic should determine whether the different candles are true reversal watch candles, and how long the watch lasts. I would expect to see more watch markers with this logic.
```

**Answers to the two short notes.** 2455 WAS a valid first candle (a maru up closing above the edge: all four patterns can
start). It got no mark because its patterns fail on the NEXT candle: 2456 is a big maru down — `continuous`,
`one_maru_continuous` and `double_maru` need a second candle in the reversal's direction, and `one_maru_opposite` rejects a
strong opposite maru. Today the engine reads 2456 while it stamps the result on 2455. 2460: yes, it gets a watch mark
under the rule (same story, 2461 is a big maru down).

**The priority the user asked for.** `BreakoutPatterns.detect_best_for_anchor` (docstring, `patterns/structure_patterns.py`;
ARCHITECTURE "Pattern priority rules are defined in BreakoutPatterns"; MARKET_STRUCTURE_SPEC "ONE pattern per anchor by
priority"): 1 `continuous` (SUCCESS), 2 `one_maru_opposite`, 3 `one_maru_continuous`, 4 `double_maru`, then the
confirmations — the earliest confirming candle first, ties in the same order. **It is more than a same-candle tie-break
today:** `continuous` is read first although it completes one candle later than the two-candle patterns ("continuous has
precedence even though it needs idx+2"; LANDMINES L3 records it as a look-ahead). The user's rule — the first SUCCESS in
real time wins — makes it a pure same-candle tie-break (the only ties possible: `one_maru_continuous` and `double_maru` on
the 2nd candle; `continuous` SUCCESS and a two-candle pattern's confirmation on the 3rd; confirmations later).

**Measured (`plan_y_inputs/watch_realtime.py` → `watch_realtime.txt`; five windows, one in-memory run each; the rule's
per-candle status of each pattern = the detector re-read with the candles up to that candle only):**

| What | Five windows (06–07 / 08–09 / 10–11 2025, the reference 11-15 → 01-20, 02–03 2026) |
|---|---|
| Close-breaks of a BOS edge (every `REVERSAL_WATCH_START`) | 31 (3 / 14 / 0 / 9 / 5) |
| … that open a watch under the rule | 31 — every candle type (normal, maru, pinbar) can start `continuous`, so the first-candle gates leave only "closes beyond, in the reversal's direction" |
| … watch succeeds | 13 — the same pattern on the same candle as today's 13 reversals (0 differ) |
| … watch fails | 18 (today: the edge moved on the close-break candle). Length: 15 fail on the 2nd candle, 1 on the 3rd, 2 on the 6th (a two-candle pattern waiting for a confirmation that never comes) |
| A later candle INSIDE a failed watch that today is its own close-break | 4 watches, 5 candles (H1 821 → 822, H1 844 → 846, M15 3264 → 3265 and 3268, M15 3287 → 3288, all 08–09; none on the reference window); in 3 of the 4 the candle is the failing candle itself; M15 3288 is the anchor of today's reversal (applied 3291) |
| Every pattern detection (breakouts, pullbacks, reversals): today's pick vs the first SUCCESS in real time | 3,894 detections with a pattern; 3,820 the same; **74** = today `continuous` (3rd candle) where `one_maru_continuous` already succeeded on the 2nd. Detections, not results: of the 12 checked on the reference window none sits on a CTS / BOS / reversal event (to measure as a variant) |
| `continuous`: the variant the code picks has 2 of 3 conditions (→ needs a confirmation) while the candles' own variant has 3 of 3 | **109** anchors of 1,486 passing its gates (e.g. H1 333: pinbar-pinbar-maru read as variant 1, confirmed at 337 instead of SUCCESS at 335; H1 626: never confirmed, no pattern). The variants are tried in order 1, 2, 3 and the first with ≥ 2 conditions is taken, whatever the candles' shape |

**On the case's three close-breaks (shown in `stage2-watch-rule`):** watch 1 = 2455..2456 (fail; the edge 0.57884 →
0.57897 at 2456), watch 2 = 2460..2461 (fail; → 0.57926 at 2461), watch 3 = 2465..2470 (`continuous`, complete at 2467
with 2 of 3, confirmed at 2470 = today's reversal). Against today: two more marks, the edge one candle later twice.

**Claude's reading, stated to the user (2026-12-24):**
- The must-have conditions = the gates each detector returns `None` on (the user's list); the failable ones = its scored
  conditions (all → SUCCESS; one missing → waits for a confirming candle; else FAIL). A pending pattern FAILS at the
  first candle where it can no longer succeed (a gate on a candle that exists fails, or its score can no longer reach
  "one missing").
- The cap of 6 candles = the anchor + `range_max_k` (5) = the code's confirmation windows (4 candles after a two-candle
  pattern, 3 after `continuous`).
- The whole anchor step of MS reads later candles the same way (`_step_anchor`: detect → back-fill → apply; breakouts,
  pullbacks, range labels) — the plan lists which of those show something before its candle.

**Open, asked in the chat (2026-12-24) — ANSWERED the same day, §10.6c (1: the user's watch sets; 2: yes, everywhere; 3: explained, still open):**
1. *A candle inside a failed watch.* Example (M15, 2025-09-18, edge 0.59054 after the first failure): 3287 (normal)
   closes below 0.59081 → watch; 3288 (maru, closes 0.58982) fails it — and today 3288 is itself the first candle of the
   reversal applied at 3291. Options: (A, recommended) when a watch fails, its candles are read in order as today's
   engine reads them — the edge to the first candle's wick, then each later candle against the edge as it then stands,
   opening its own watch if it closes beyond; everything stamped on the failing candle or later — the finished run
   keeps today's reversals; (B) every close beyond the HELD edge opens its own watch at once, watches overlap;
   (C) the edge jumps to the furthest wick of the watch and the next candidate is the next candle — 3288's reversal is
   lost.
2. *The first SUCCESS wins, for breakouts and pullbacks too?* It changes 74 of 3,894 detections (above).
3. *The `continuous` variant order* (109 anchors): intended, or should the candles' own variant be scored? Its own cause.

### 10.6c The user's watch sets + their answers on the three points (2026-12-24, the chat)

**The user's message, verbatim** (their first line quotes Claude's sentence from the chat):

```text
How I will read "pending": a pattern fails at the first candle where it can no longer succeed.
Sorry where are you getting this definition. What I intend to use pending for is for a specific pattern, we do not have the minimum number of candles yet. So for the 2 candle patterns, we only have pending on the watch candidate. Effectively, at the watch candidate, the only statuses possible are pending and fail (either c0 must conditions are all met, resulting in pending, or they are not met resulting in fail). All the pending patterns can move forward while all fails are discarded. However, once the minimum candles are met for a pattern, it can no longer have the pending status, and only success, fail, and wait for confirm are possible. Thus 2 candle patterns can no longer be pending 1 candle after the watch candle, while 3 candle patterns can no longer be pending 2 candles after the watch candle.

1. I’d like to try something a bit more advanced. It won’t be re-reading candles or overlapping watches but something that will allow multiple overlapping active watches that have separate & independent locked windows & values.

First I want to create an active watch BOS threshold tracker. This basically serves as a temp tracker of BOS threshold during active watches when the knowable value would be locked. We will only use this temp tracker anytime locks and watches are active. Whenever a watch starts and bos locks, the tracker will start with the idx and threshold of the watch candle. Then it will keep track of each new extreme threshold and threshold idx after each candle in realtime as if no lock was in place. When watches end and locks are removed, the tracker will no longer update. When the next watch starts and bos locks, the tracker will clear existing data and start again with the idx and threshold as of the new watch candle.

What this then enables us to do is run simultaneous watches after the initial watch, as long as the subsequent watch candidates qualifies and closes beyond the most recent threshold logged by the new temp tracker. This effectively allows us to track “what would have been additional watch starts assuming bos was not locked”. Now we would not need to re-read candles, but instead do it live in realtime. After adding simultaneous watches, that would also create what I would call watch sets. A watch set is one where multiple watches run simultaneously, and it starts by the first watch starting when no other watches are active. The watch set ends when either one of the watches in the set succeeds or all active watches fail. If a new watch starts after every previous one has failed (or ended) with no overlap, then this creates a new watch set. A watch set may often only have 1 watch in it if no other watches overlapped with it. Applying what I have above regarding the temp BOS tracker: the tracker would stop updating once the watch set ends. It would then clear & reset when the next watch set begins. While a watch set is active, it will keep updating in realtime.

The key with running simultaneous watches is that each will keep track of their own isolated threshold lock. When multiple watches and locks actively overlap, we always respect the bos lock value of the active watch that started the earliest as the knowable value. When a particular watch ends, it does not retroactively change / update anything. Instead, it simply removes its bos lock from contention going forward. This ensures the overlapping locking mechanism works in realtime and represent accurate historical information. I will explain further with 2 specific watch set examples

Set 1: watch1 start, watch2 start, watch1 end, watch2 end
Set 2: watch1 start, watch2 start, watch2 end, watch1 end

The end (or final status) of a watch can be either success (confirmed reversal) or fail (no valid pattern).

The logic for fail is more complicated so I will start with that first. For the 2 sets above, imagine every end is actually a fail.

Set 1:
When watch1 starts, it locks its threshold bos and we begin tracking bos changes using the temp tracker. Between watch1 start and watch2 start, since watch1 is the only active watch, the knowable threshold will use watch1’s locked value. When watch2 starts, it’ll lock it’s own bos based on the most recent threshold from the temp BOS tracker. But when watch2 & watch1 are active simultaneously, the knowable threshold will always prioritize the lock of the watch that started the earliest, in this case watch1. When watch1 fails, it removes its lock from contention, and going forward watch2 becomes the active watch with the earliest start and so its locked bos becomes the knowable threshold. Now normally without simultaneous watches, when watch1 fails, it completely unlocks the bos threshold (allow it to be update after) and gets to update the knowable threshold. In this case, as long as there are active watches remaining after one fails, the threshold remains locked, and the watch that just failed cannot update the bos_threshold. When watch2 fails, all locks are then removed, updated bos_threshold is known, and and going forward bos_threshold can be updated. Thus, only the last active watch failing can totally unlock the bos and resume threshold updates (also equivalent to the watch set ending). This also simultaneously pauses the update of the temp tracker since bos is no longer locked and can update itself.

Set 2
Watch1 start begins the bos threshold lock and clears and resets the temp tracker. Watch1’s lock is the only 1 in contention at this point so it is the knowable threshold. When watch2 starts, it tracks its own lock based on most recent threshold from the temp tracker, but due to watch1 being active (the earliest), we still default to watch1 as the knowable lock. When watch2 fails, effectively nothing happens: bos remains locked via watch1 and watch2 lock is discarded from future contention. When watch 1 fails, the bos is fully unlocked, and bos_threshold updates along with temp tracker stopping.


The logic for success will be simpler because regardless when a watch in a watch set started, the watch that succeeds first in realtime will always get to confirm the reversal since it is the earliest point the reversal is known. Any other active watches in the set can be stopped and no longer matter. The prev BOS will end at the most recent pre-reversal locked value (which would have used the prioritizing earliest watch logic). Again, no retroactively changing anything and keeping everything live. Any historical locked values are respected since they are what was known at the time; the update in knowable happens at the success candle and afterwards.

Set 1:
watch1 start, watch2 start, watch1 fail, watch2 success: here everything stays the same up until watch2 success. At this point only remaining lock ends and reversal is confirmed. Most recent locked bos prior to reversal should be from watch2

watch1 start, watch2 start, watch1 success, watch2 fail: here when watch1 success happens, we can stop all other watches (and locks), and reversal is confirmed. Most recent locked bos prior to reversal should be from watch1

Set 2:
watch1 start, watch2 start, watch2 fail, watch1 success: here everything stays the same up until watch1 success. At this point only remaining lock ends and reversal is confirmed. Most recent locked bos prior to reversal should be from watch1

watch1 start, watch2 start, watch2 success, watch1 fail: here when watch2 success happens, we can stop all other watches (and locks), and reversal is confirmed. Most recent locked bos prior to reversal should be from watch1


Again, a watch set can end when any watch succeeds or when all watches fail. When a watch set ends in failure, the bos_threshold becomes unlocked from the watch set failure/end until the start of the next watch set. During that time period we also stop updating the temp bos tracker since bos_threshold is unlocked and live. When the new set starts, we restart the temp tracker and subsequent locking mechanisms, both of which persist until the end of this set. We keep creating new watch sets like this until we reach a success. When a watch set succeeds, the structure ends entirely and no more watch sets are needed.

Let me know if this makes sense and if you have any questions or feedback on it. Is it a good logic to build?


2. First success wins: yes in all instances where candle patterns are being used, we should apply all this to mimic live scenario.


3. Hmm I’m not quite sure what you mean by scoring order. What do you mean code tries shape 1 first, finds 2 of 3, and waits for confirmation? So which pattern is it waiting confirmation for? What are the other 2? I would need more details here.
```

**"Pending" — the user's definition stands.** A pattern is PENDING only while its minimum number of candles does not
exist yet; then the only statuses are pending and fail (the must-have conditions of the candles that exist are met →
pending; not met → fail). Once its candles exist (two-candle patterns: one candle after the watch candle; the
three-candle pattern: two candles after) it is success, fail or wait-for-confirm, never pending. Claude's sentence ("a
pattern fails at the first candle where it can no longer succeed") was a loose wording of ONE sub-case, not another
definition: the three-candle pattern on its SECOND candle — still pending by the definition — may it already FAIL there
when the second candle breaks a must-have (a candle against the direction; a maru after a normal / maru first candle),
as the first candle's check does, or does it stay pending until the third candle exists? Asked (below); both readings
replayed.

**Their answers.** Point 1 (a candle inside a failed watch): none of A / B / C — the WATCH SETS above. Point 2: yes,
"in all instances where candle patterns are being used" the first success in real time wins. Point 3: they asked what
"scoring order" means → explained in the chat (below), still open.

**Claude's reading of the watch sets, stated to the user:**
- The tracker starts on the watch candle's wick (the high for a reversal up, the low for a reversal down — where
  today's engine moves the edge when a close-break fails) and moves to every further wick. A later candle opens its own
  watch when it closes beyond the tracker's value BEFORE that candle and can start a pattern; its lock = that value.
- Within one candle: (1) the watches already open are read; a success ends the set there and no watch opens on that
  candle; (2) otherwise the candle may open a watch; (3) failed watches drop their locks. A watch failing on the candle
  where another opens stays ONE set (the values are the same either way: M15 3288 below).
- Two watches succeeding on one candle: the earliest-started one gets the reversal (0 cases on five windows).
- A breakout in the structure's direction that confirms a new BOS ends an open watch today; it ends the whole set (0
  sets with one inside on five windows).

**Measured (`plan_y_inputs/watch_sets.py` → `watch_sets.txt`; the same five windows; each set starts on one of today's
`REVERSAL_WATCH_START` candles with today's frozen edge and is compared with today's run):**

| What | The 3-candle pattern may fail on its 2nd candle ("early") | … stays pending until its 3rd candle ("strict") |
|---|---|---|
| Watch sets | 26 (3 / 9 / 0 / 9 / 5) | 24 |
| Watches | 32 = today's 31 close-breaks + 1 (M15 1937, inside a watch that succeeds) | 32 |
| Sets with more than one watch | 5 (four of them 08–09 2025; one with 3 watches) | 6 |
| Most watches open at once | 2 | 2 |
| Sets ending in a reversal | 13 — each = today's reversal (same first candle, pattern, candle) | 13, the same |
| … of them from a watch that is not the set's first | 1 (M15 3288, 2025-09-18) | 1 |
| Sets that fail | 13 — each ends on the edge today's run has at that candle | 11, the same |
| Longest set | 6 candles | 7 candles |
| Candles on which the edge is held where today's has moved | 58 | 70 |
| Two watches succeed on one candle / another structure event inside a set | 0 / 0 | 0 / 0 |

So on these windows the design changes WHEN an edge moves and adds watch marks; the finished run's reversals and edges
are today's. Examples: a real "Set 2" (watch 1, watch 2, watch 2 fails, watch 1 succeeds) = M15 sub 0, 2025-12-15,
1936 / 1937 / 1939 / 1940 — the case `stage2-watch-set`; a real "Set 1" = H1 2025-09-18 05:00, 821 (lock 0.59108) →
822 opens (lock 0.59054 = 821's low) as 821 fails → 823 fails, the edge := 0.58940; the stale-edge example = M15
2025-09-18 00:00, 3264..3269: the edge held at 0.59322 through five closes while the low reaches 0.59120 (20 pips beyond), then := 0.59114 on the sixth; the inner locks
(0.59272, 0.59211) never knowable.

**Claude's feedback, given in the chat:** good logic to build — real-time, no re-read, and it reproduces today's
finished run on five windows; overlapping is rare but needed (1 of 13 reversals). One caution: the knowable edge can
trail the price for a whole set (the earliest lock always wins) — log the tracker and draw it in the viewer next to the
held edge, and decide at the entry logic which one a trade reads. Build order: three engine changes, one cause per
`/compare` — the watch sets; the first success wins everywhere (74 detections); the `continuous` shapes if changed.

**`continuous`, explained to the user (point 3).** One pattern, three accepted candle shapes, each scored on three
conditions (3 of 3 = SUCCESS on the third candle; 2 of 3 = wait for a confirming candle: a normal / maru candle in the
direction closing at or beyond the three candles' extreme, within 3 candles):

| Shape | 1st candle | 2nd candle | 3rd candle |
|---|---|---|---|
| 1 | normal or maru, big | a pinbar | a big maru closing beyond the first two candles |
| 2 | a pinbar, big | closes within 1.5 pips of the 1st candle's extreme | the same |
| 3 | normal, big | normal, big | the same |

The code computes all three scores for any three candles that pass the shape gate, then takes shape 1 if it has ≥ 2,
else shape 2 if ≥ 2, else shape 3 — whatever the candles' own shape. Consequence: shape 3 can NEVER succeed outright
(whenever it has 3 of 3, shape 1 has exactly 2 of 3 — its 1st and 3rd conditions are shape 3's — and is taken first),
and shape 2 with a pinbar second candle cannot either. Example H1 626 (2025-12-23 00:00): normal big, normal big, big
maru closing 0.58158 above both highs = shape 3 with 3 of 3; read as shape 1 with 2 of 3, it waits for a normal / maru
up candle closing ≥ 0.58169 within 3 candles; 03:00–05:00 are pinbars → no pattern at all. 109 of 1,486 anchors on five
windows (§10.6b).

**Open, asked in the chat (2026-12-24) — ANSWERED the same day, §10.6d (1: it can fail there; 2: all stand; 3: no order and no cross-shape scoring — each pattern read in real time on its own shape):**
1. The three-candle pattern on its second candle: early (recommended — the first candle's rule applied to the second)
   or strict.
2. The four within-candle / ending defaults above (stand unless the user objects).
3. The `continuous` shapes: score the candles' own shape (recommended), or keep today's order.


### 10.6d The user's final real-time pattern rules (2026-12-24, the chat) — design point 4 CLOSED

**The user's message, verbatim** (their reply to §10.6c's three open points):

```text
Tracker: sounds good
A later candle opens its own watch…: yes correct
Order within one candle: sounds good.
Two watches succeed on same candle: sounds good
Breakout confirms a new BOS: sounds good. This would happen if there are false breaks, but no true reversal and then the price rebounds and makes a new high. In this case at some point the last watch ended, and afterwards no new ones are created since the price rebounded and did not go lower. So in most cases, it’s likely there would be no more active watch and / or new set anyways. But either way your logic makes sense and adds extra safeguard

Your caution sounds good.

Ok thanks for the explanation on the continuous and 3 shapes.

Question 1
Yes it can fail by the second candle. In your example if c0 is normal and c1 is maru, and in the current logic that’s impossible to form any of the valid continuous patterns so it fails at the 2nd candle and is no longer pending. To be extra safe, when we are on c1, we should recheck c0 along with c1 as well, and only assume c2 would not cause any fails. If c1 does not break a must have, then status remains pending until we evaluate c2, the next candle. With regards to the logic though, I think I want to replace c1.candle_type == "normal" with c1.candle_type in ["normal", "maru"] instead inside valid_pattern3. After this change, then your example’s 2nd candle would not fail a must, and you would remain in pending.

Question 2
I think rather than implementing some ordering and scoring, when we evaluate in realtime, at each candle we need to simultaneously evaluate for all 3 shapes. I think my stated logic of, i.e. at candle after watch (2nd candle) checking c0 and c1 do not fail any must conditions, is able to achieve this. This way, for continuous, failing one of the valid shapes does not disqualify from the other 2 shapes, as long as the (valid_pattern1 or valid_pattern2 or valid_pattern3) statement does not break due to c0 and c1. In most cases, at candle 1 only 2 shapes at max are possible simultaneously, and by candle 2 if there were 2 shapes possible, only 1 can still remain possible and the other must fail. When we evaluate in realtime, we’ll get to the final shape we should be evaluating by the 2nd candle. From there, only this shape is possible and so we only need to evaluate this shape’s 3 conditions. By evaluating sequentially and in realtime, we don’t need the ordering and scoring.

This should be unified along with 2 candle patterns as well. Basically at each candle, we evaluate simultaneously for all patterns still possible. Each pattern still possible will have either pending or wait for confirm end status. Patterns with these 2 ending statuses will move on to be evaluated simultaneously again at the next candle, and so on until we get a success or all remaining patterns end in fail status (or equivalent of no wait for confirms OR pendings to move forward). On watch candle, all patterns where c0 passes become pending and possible patterns for the next candle (all patterns where c0 fails fail and are no longer possible). So at the end of candle 1 only pending & fail are possible. At watch candle+1, all pending 2 candle patterns can be evaluated and can no longer end in pending status (eval outcomes: fail, wait for confirm, success). Continuous pattern can either fail or remain pending (already went into detail in Question 1). If at this point the watch does not end (end via >0 success OR all previously pending patterns now fail), then there must at least be 1 pattern in wait for confirm or pending status at the end of candle 2. All remaining pending & wait for confirm patterns would move on as potential patterns for candle 3 evaluation. At candle 3, we start with either 2 candle patterns waiting for confirmation, or continuous pattern (one of its shapes) still pending to see if c2 meets the must conditions along with c0 and c1. At end of candle 3, pending status is no longer possible for the remaining continuous pattern. All pattern status must now end in fail, wait for confirm, or success.

The first pattern to succeed in realtime will always be the winning pattern. If more than 1 pattern succeeds at the exact same time, the winning pattern should be the one with the earliest anchor. The earliest anchor would mean this pattern succeeded from the earliest watch & earliest lock. If both success happen on the same idx and both anchors are also on the same idx, then we use this priority:

1. continuous
2. one maru opposite
3. one maru continuous
4. double maru
5. confirmations (within confirmations, use the same above order)

Really only overlap possibilities are:
1. double maru and one maru continuous can overlap as successful 2 candle patterns
2. continuous, double maru, and one maru continuous can overlap in any combination, with or without confirmation, so long as the total pattern candle count is the same (fulfills requirement for same anchor and same success)
    Ex 1. continuous, double maru & one maru continuous each with confirm candle at +1
    Ex 2. continuous confirmed at +2, double maru & one maru continuous confirmed at +3

In this case the above order would always produce the right order:
Ex 1. continuous > one maru continuous + 1 > double maru + 1
Ex 2. continuous confirmed at + 2 > one maru continuous confirmed at + 3 > double maru confirmed at +3 (all 5. confirmations, but ranked by the base pattern).
```

**What it decides.**

1. **The watch-set details of §10.6c all stand** (the tracker; a later candle's own watch; the order within one
   candle; two watches succeeding on one candle → the earliest-started; a breakout that confirms a new BOS ends the
   whole set — the user: it "adds extra safeguard", since by then the last watch has usually ended). The caution too:
   the tracker is logged and drawn beside the held edge.
2. **The three-candle pattern on its second candle can fail** ("early", §10.6c). On the second candle the first is
   re-checked WITH it; only the third candle is assumed not to fail. No must-have broken → still pending.
3. **A pattern-definition change (the user's):** in `continuous`, `valid_pattern3` accepts a maru second candle —
   `c1.candle_type in ["normal", "maru"]` instead of `== "normal"`.
4. **`continuous` has no variant order and no cross-shape scoring.** Read in real time, its shape is fixed by its first
   two candles, and from there only that shape's three conditions are read:

   | 1st candle | 2nd candle (in the direction) | The only shape left |
   |---|---|---|
   | a pinbar | any | 2 |
   | normal or maru | a pinbar | 1 |
   | normal or maru | normal or maru (maru: the change of item 3) | 3 |

   So after item 3, `continuous` fails on its second candle only when that candle is against the direction.
5. **One real-time evaluator for all four patterns**, the two-candle ones included. Per candle, every pattern still
   possible is read at once:

   | Candle | Two-candle patterns | `continuous` |
   |---|---|---|
   | The watch candle | pending (the first candle's must-haves hold) or fail | pending or fail |
   | +1 | success, wait-for-confirm or fail — never pending again | pending or fail |
   | +2 | (waiting) a confirming candle → success | success, wait-for-confirm or fail — never pending again |
   | +3 … +5 | (waiting) a confirming candle → success; no confirmation by +5 → fail | the same |

   Patterns in pending or wait-for-confirm move on to the next candle; the watch ends at the first success, or when
   every pattern has failed.
6. **Ties, in this order:** the first success in real time; on the same candle, the pattern with the EARLIEST first
   candle (the earliest watch and lock); from the same first candle: `continuous`, `one_maru_opposite`,
   `one_maru_continuous`, `double_maru`, then the confirmations in that same order. Claude's check: this is the same
   as ranking by the base pattern alone — an outright two-candle success falls on candle +1, where no confirmation and
   no `continuous` result can fall, and an outright `continuous` success (candle +2) is the top rank. The user's two
   examples follow from it: `continuous` > `one_maru_continuous` confirmed at +1 > `double_maru` confirmed at +1;
   `continuous` confirmed at +2 > `one_maru_continuous` confirmed at +3 > `double_maru` confirmed at +3.

**Measured (`plan_y_inputs/watch_final_rules.py` → `watch_final_rules.txt`, the same five windows).** Four rule sets,
each adding one thing: `today` = today's pattern functions read in real time (§10.6b / §10.6c "early"); `own` = +
`continuous` read on its own shape (item 4); `final` = + the maru second candle of item 3 — the rules as the user
wrote them; `final_m` = a reading the user did NOT ask for, where a big maru also counts in shape 3's first / second
condition (see "Flagged" below).

*The watch sets (§10.6c)* are the same under all four: 26 sets, 32 watches, 5 sets with more than one watch, at most 2
open at once, the longest 6 candles; 13 end in a reversal — each today's (same first candle, pattern, candle) — and 13
fail, each on today's edge at that candle. The one thing that moves under `final`: on 2 candles a first watch stays
open one candle longer, so the knowable edge is its lock there (H1 822 on 2025-09-18 06:00: 0.59108 instead of 0.59054;
M15 3288 the same day: 0.59081 instead of 0.59054) — the watch's `continuous` is pending on a maru second candle
instead of failing.

*Every pattern detection of the run* (`detect_best_for_anchor` — breakouts, pullbacks, reversals; 84,382 detections,
3,894 of them with a pattern today): today's pick against the rule set's first success in real time.

| | `today` | `own` | `final` | `final_m` |
|---|---|---|---|---|
| Same result (same pattern on the same candle, or none in both) | 84,308 | 84,186 | 84,156 | 84,095 |
| A two-candle pattern one candle EARLIER than today's `continuous` success (the first success wins) | 74 | 74 | 74 | 74 |
| `continuous` succeeds on its third candle where today it is confirmed later | – | 54 | 54 | 54 |
| A `continuous` where today has no pattern | – | 55 | 85 | 122 |
| No pattern where today has a confirmed `continuous` | – | 13 | 13 | 13 |
| `continuous` on the same candle as today's confirmed two-candle pattern | – | – | – | 24 |
| Detections with a pattern | 3,894 | 3,936 | 3,966 | 4,003 |

*`continuous` alone*, at the 5,783 detection anchors with three candles in the direction and a first candle closing
beyond: by shape 1,409 / 2,836 / 1,538 (shape 3: 595 with a normal second candle + 943 with a maru one, which have no
shape today). Under `final` 5,559 keep today's result; 54 confirmed-later → success on the third candle; 55 waited,
never confirmed → success on the third candle; 17 confirmed-later → nothing and 39 waited → nothing (item 4, below);
30 nothing → confirmed later and 29 nothing → waited, never confirmed (item 3).

These are counts of pattern READS at the anchors the engine asked about today; what a change does to the structures
is seen only in its `/compare`.

**Flagged to the user in the chat — ANSWERED 2026-12-25, §10.6e (a big maru now counts in shape 3's conditions; the
own-shape reading is confirmed; + the direction rule):**
- **A maru in shape 3 passes the must-haves but does not count toward a condition.** Item 3 changes the gate only;
  shape 3's second condition stays "a big normal candle" (and its first "a big normal candle": a maru FIRST candle
  already passes the gate without counting, today). So a shape-3 pattern with a maru in its first or second place can
  at best wait for a confirmation, and with marus in both it has at most 1 of 3 (two marus are `double_maru`'s
  ground anyway). Of the 943 anchors with a maru second candle: 884 no pattern, 30 confirmed later, 29 waited without
  a confirmation. Example, M15 2025-11-19 11:15 (up): a big normal (close 0.56273, high 0.56286), a small maru (close
  0.56288, high 0.56294), a big maru closing 0.56314 above both highs (high 0.56322) → 2 of 3, waits for a normal /
  maru up candle closing ≥ 0.56322; 12:00 (normal up, close 0.56328) confirms. If a big maru should also COUNT
  (`final_m`): 152 of the 943 succeed outright on the third candle.
- **Reading a pattern on its own shape also removes some.** Today a pinbar-first pattern can be scored as shape 1
  ("the second candle is a pinbar" + the third candle = 2 of 3) although shape 1 needs a normal / maru first candle.
  On its own shape (2) it has 1 of 3 → no pattern. 13 detections lose today's confirmed `continuous` this way.
  Example, M15 2025-11-25 21:45 (up): a small pinbar, a second pinbar closing 0.56180 — 2.5 pips from the first one's
  high 0.56205 — and a big maru closing 0.56210 above both; today: confirmed at 23:00 (a maru closing 0.56258 ≥
  0.56223); own shape: first candle not big, second close not within 1.5 pips → 1 of 3 → no pattern.

**For the plan — the engine changes design point 4 now holds, one cause per `/compare`:** (a) the watch sets (the
tracker, overlapping watches with their own locks, the earliest active lock = the knowable edge, the marks, the
outcome stamped where it is decided); (b) the one real-time evaluator with the first success winning everywhere —
breakouts and pullbacks have the same detect-then-stamp-back shape as reversals; (c) `continuous` read on its own
shape; (d) shape 3's maru second candle. Whether (b) and (c) can be one landing (the evaluator replaces
`detect_best_for_anchor`'s order and `continuous`'s variant order together) is the plan's call; each must stay
attributable. Design point 4 is closed; nothing is open on it.

### 10.6e The user's update — shape 3 counts a maru, own-shape reading confirmed, the direction rule (2026-12-25, the chat)

**The user's message, verbatim (its part on the patterns; the part on the first structure is their case answer, §10.7):**

> "The callout on the shape 3 of continuous is a good one. I'll also need to update the other conditions logic.
> v3_c0 = (c0.candle_type == "normal") and (int(getattr(c0, "is_big_normal_as0", 0)) == 1)
> Should be replaced with:
> v3_c0 = (c0.candle_type in ["normal", "maru"]) and (int(getattr(c0, "is_big_normal_as0", 0)) == 1)
>
> v3_c1 = (c1.candle_type == "normal") and (int(getattr(c1, "is_big_normal_as1", 0)) == 1)
> Should be replaced with:
> v3_c1 = (c1.candle_type  in ["normal", "maru"]) and (int(getattr(c1, "is_big_normal_as1", 0)) == 1)
>
> Now there's a path for shape 3 to be successful without needing confirmation. If only 2 of the conditions are true,
> then pattern is allowed to wait for confirmation.
>
> On your second point of reading each pattern on its own shape:
> Today's behavior is definitely not correct. It should not be scored as shape 1 since it does not pass the must
> conditions as shape 1. If it can only pass must haves as shape 2, then evaluation must be done as shape 2. If
> multiple shapes are possible, they are all simultaneously evaluated based on sequential candle order and in
> realtime. Only patterns that meet the must conditions are eligible for evaluation. Evaluation then assigns success,
> wait for confirm, and fail statuses. So patterns that do not meet must conditions fail before evaluation, which
> means they are not even eligible to be assigned wait for confirm. Patterns that return wait for confirm must meet
> all the must have conditions & meet the wait for confirm conditions. In your example, no patterns are eligible to
> wait for confirm. Either the must haves are not met which removes wait for confirm eligibility from the start, or
> must haves are met but wait for confirm conditions are not met (2 of 3 conditions need to be true).
>
> Separately based on this example though, it also reminds me that we need to make an update to our direction logic
> in patterns that is similar to the update we've made elsewhere. Whenever we reference a candle direction required
> to equal a specific reference direction, to meet the condition, both the candle direction & volume direction must
> both equal the reference direction and each other. I believe the volume direction rules are currently missing. If
> the volume direction logic was included, then the pattern would fail before we even consider the shape. Here the
> 2nd pinbar although is in the same candle direction as the anchor, it is not in the same volume direction. Thus, it
> does not pass the must have condition that all 3 candles must be in the same direction and matching the required
> direction. This change will need to be updated across all our breakout pattern logic (and potentially need to also
> do this for anywhere else that references candle directions; just a note to make we don't need to tackle now).
> Anywhere where we only reference the candle direction to be used to check for direction conditions must now be
> replaced with using both candle direction and volume direction to satisfy the direction conditions."

**What is decided.**

1. **Shape 3's first and second condition take a maru.** Both read "normal or maru, and big". The big flag
   (`is_big_normal_as0` / `_as1`) is ratio-only — the candle's range against the largest range of the prior marus
   (`candles_v2.classify_big_flags`) — so a maru can carry it. With §10.6d's item 3 (the maru second candle as a
   must-have) shape 3 is now: first candle normal / maru and big; second candle normal / maru and big; third candle
   the big maru closing beyond the first two. 3 of 3 = success on the third candle; 2 of 3 = waits for a confirmation.
2. **Reading `continuous` on its own shape is confirmed**, with the rule stated in full: must-haves first; only a
   pattern that meets its must-haves is evaluated; evaluation gives success / wait for confirm / fail; a pattern that
   fails a must-have is never eligible to wait. Several shapes still possible are all evaluated, candle by candle.
3. **NEW — the direction rule.** Wherever a pattern requires a candle to be in a given direction, the candle
   direction (close against open) AND the volume direction (close against the previous close, `vol_dir`) must both
   be that direction. Scope now: all the breakout pattern logic (`BreakoutPatterns`: the candles of the four patterns
   and their confirming candles). Every other place that reads a candle direction: a note only ("we don't need to
   tackle now") — register `IDEA_PARKING_LOT.md` §D.3.

**The two examples re-read under these rules.**
- M15 2025-11-25 21:45 (the user's): the second pinbar (22:00) opens 0.56176 and closes 0.56180 — an up candle — but
  the previous close is 0.56199, so its volume direction is down. It fails the must-have "all three candles in the
  direction" on the second candle, before any shape is considered.
- M15 2025-11-19 11:15: big normal, SMALL maru (its big flag is 0), big maru. Under item 1 the second condition still
  fails (not big) → 2 of 3 → waits, and 12:00 confirms it: unchanged. The new path is for a BIG maru.

**How the direction rule is read where one of the two directions is 0 (flagged to the user, asked in the chat).** The
text says both must equal the reference direction; the engine's existing rule for "the update we've made elsewhere"
is the AGREED DIRECTION (`candles_v2.agreed_direction`, GLOSSARY "agreed direction"; the user, PLAN_H §1 item 2:
"When one of them is 0, we can simply take the direction of the other"): candle d with volume d or 0 → d; a doji with
volume d → d; candle d with volume −d → a split candle, no direction. The two readings differ only on:

| Candle | Example (reference window) | Agreed direction (the engine's rule elsewhere) | Strict (both equal d) |
|---|---|---|---|
| Closes exactly on the previous close (volume direction 0) | M15 2026-01-05 05:45: opens 0.57546, closes 0.57547 = the 05:30 maru's close | an up candle → `one_maru_continuous` from 05:30, as today | no direction → no pattern |
| A doji (open = close) that closed beyond the previous close | H1 2026-01-05 13:00: opens and closes 0.57566, previous close 0.57563 | an up candle → with the three marus after it, a `continuous` from 13:00 (confirmed by 16:00); today: none | no direction → no pattern |

Claude's default for the plan, until the user says otherwise: **the agreed direction** — one direction rule across
the engine, through the one existing helper. `one_maru_opposite`'s second candle ("not in the direction", today
`c1.direction != direction`) is not an equality read: it keeps today's test, and additionally must not be in the
direction under the rule (so a doji that closed beyond the previous close in the direction is a continuation candle,
not an opposite one).

**Measured — the rules replayed on the five windows** (`plan_y_inputs/watch_final_rules.py`, rule sets `final_m`,
`final_v`, `final_vs`, `final_vo` added; output `watch_final_rules.txt`, sums `watch_final_rules_totals.txt` by
`watch_final_rules_totals.py`; 84,382 detections, 3,894 with a pattern today):

- **The watch sets do not change** under any of the rule sets: 26 sets, 32 watches, 13 reversals each = today's (same
  first candle, pattern, candle), 13 failed sets each on today's edge, the same 2 candles of §10.6d where the knowable
  edge is held one candle longer.
- **Each step alone, at the detections:**

| Step | Detections that change | What changes |
|---|---|---|
| Shape 3's conditions take a maru (`final` → `final_m`) | 87 | 37 a `continuous` where there was none; 26 a `continuous` succeeds on its third candle instead of being confirmed later; 24 a `continuous` succeeds on the same candle as a two-candle pattern from the same first candle and wins the tie |
| The direction rule, agreed reading (`final_m` → `final_v`) | 67 | 43 lose their pattern (23 `one_maru_continuous`, 12 `continuous`, 5 `one_maru_opposite`, 3 `double_maru`); 15 gain one through a doji that takes its volume direction (12 `continuous`, 3 `one_maru_continuous`); 9 `one_maru_opposite` → `one_maru_continuous` (a doji second candle is now in the direction; 5 of them one candle earlier) |
| The strict reading instead (`final_v` → `final_vs`) | 69 | 60 more lose their pattern (38 `continuous`, 22 `one_maru_continuous`); 9 `one_maru_continuous` → `one_maru_opposite` (5 one candle later) |
| `one_maru_opposite`'s second candle must be opposite under the rule (`final_v` → `final_vo`; not proposed) | 15 | 15 `one_maru_opposite` → no pattern |

- **Against today's pick:** `final_m` 84,095 the same (287 differ), `final_v` 84,036 (346 differ), `final_vs` 84,025
  (357 differ); detections with a pattern 3,894 → 4,003 / 3,975 / 3,915.
- **`continuous` with a maru second candle** (943 anchors under today's direction test): under `final_m` 152 succeed on
  the third candle, 26 are confirmed later, 28 wait without a confirmation, 737 no pattern (§10.6d's `final`: 0 / 30 /
  29 / 884).

As in §10.6d these are counts of pattern READS at the anchors the engine asked about today; what a change does to the
structures is seen only in its `/compare`.

**For the plan.** Item 1 joins §10.6d's engine change (d) (shape 3: the maru second candle as a must-have AND in the
conditions — one cause). The direction rule is its own engine change (e): `vol_dir` joins the pattern row
(`_ROW_FIELDS`), one helper reads "in direction d", every `== direction` read of `BreakoutPatterns` goes through it;
its own `/compare`.

### 10.7 Design point 5 — the window's first structure (asked 2026-12-24, ANSWERED 2026-12-25)

**How structure 0 is chosen today.** `structure_engine` calls `identify_start_scenario_1(df, input_idx=df.index.max(),
lookback_days=183)`: from the frame's LAST candle, 183 days back, the highest high and the lowest low; the structure
starts at the one further back (the low first → a BUY structure from the low; the high first → a SELL structure from
the high). A replay frame starts at the window's first day and is shorter than 183 days
(`fetch_history_with_auto_extend` only steps 4 days earlier when the pick lands inside the frame's first 50 candles),
so the pick reads the WHOLE window, its end included.

**Measured (`plan_y_inputs/first_structure_pick.py` → `first_structure_pick.txt`).**

*1. The pick of a run that ends at each H1 candle (the frame's candles only):*

| Window | The picks, in order | Final from | The finished run's structure 0 |
|---|---|---|---|
| 2025-06-01 → 07-20 (840 H1) | BUY H1 0 · SELL H1 257 · BUY H1 374 | H1 498 (06-30 15:00) | BUY from the 06-23 low |
| 2025-08-01 → 09-20 (861) | SELL H1 0 · SELL H1 12 · BUY H1 12 · SELL H1 201 · BUY H1 366 | H1 810 (09-17 18:00), 51 candles before the end | BUY from the 08-22 low |
| 2025-10-01 → 11-15 (789) | SELL H1 0 · BUY H1 1 · SELL H1 91 | H1 121 (10-08 01:00) | SELL from the 10-06 high |
| 2025-11-15 → 2026-01-20 (1,058, the reference) | SELL H1 1 · BUY H1 5 · SELL H1 10 (H1 21–171) · BUY H1 96 | H1 172 (11-26 02:00) | BUY from the 11-20 22:00 low 0.55808 |
| 2026-02-01 → 03-20 (819) | 7 picks | H1 490 (03-02 08:00) | SELL from the 02-12 high |

On the reference window this is §10.1's kind 1: the replay draws the BUY structure from step 463 (H1 115, its first
event), while every run ending at H1 21–171 has a SELL structure from the 11-17 08:00 high 0.56892 (BOS zone
0.56586–0.56595 known from step 207, CTS confirmed 0.55900 at step 295, a selling sub from M15 200). H1 172's high
0.56920 passes 0.56892 and the pick becomes the BUY one, dated back.

*2. The same pick with the half-year before the frame* (the rule as its docstring states it, 183 days back from each
candle): one pick over the whole window on three windows; on the reference window a SELL from the 2025-07-01 high
0.61204 until 12-31, then it drifts as that high leaves the 183 days (12 picks); 19 picks on 10-01 → 11-15. A rolling
lookback is a rule for ONE moment, not one to re-read.

*3. The engine switched on ONCE at the reference frame's first candle (2025-11-16 22:00), with N days of candles
behind it, never choosing again* (one H1-only run per N; `today` = the frame only, 324 distinct H1 events; the candle
types inside the frame are the same in every run):

| N days behind | Its pick | What it carries into the window | H1 events inside the frame shared with today's |
|---|---|---|---|
| 14 | SELL from the 11-03 06:00 high | that SELL structure (BOS 0.57302, CTS 0.56062 confirmed 11-10), reversed at H1 306 (12-03 16:00) | 300 of 324; none differs after H1 306 |
| 30 | SELL from 10-29 15:00 | SELL (BOS 0.58015), reversed at H1 430 (12-10 20:00) | 300; none differs after H1 430 |
| 60 | SELL from 09-17 22:00 | SELL (BOS 0.58450 confirmed 11-04), reversed at H1 652 (12-24 02:00) | 300; none differs after H1 652 |
| 90 | SELL from 09-17 18:00 | the same structure as with 60 days | 300; none differs after H1 652 |
| 120 | SELL from 07-24 03:00 | two reversals before the window (08-07, 08-20), then a SELL structure from 08-14 that is still open at the frame's end (102 events inside the frame) | 0 |
| 183 | SELL from 07-01 10:00 | the same structure from 08-14 as with 120 days | 0 |

With 14–90 days the reversal creates a BUY structure whose first event is H1 172 (BOS_CONFIRMED 0.56158; today's has
H1 115, BOS 0.55808 — a reversal's start comes from the probe, not from Scenario 1); it is KNOWN only at the reversal
(H1 306 / 430 / 652) and dated back, and after the reversal the run logs exactly today's events (its BUY structure =
today's structure 0 from there, then today's structure 1). With 120 / 183 days the window is read inside one bigger
SELL structure and none of today's events exists.

**What it means.** (a) Today's first structure is chosen with hindsight: no run could have it before the hour in the
table's third column. (b) Without hindsight the engine arrives in the window with whatever structure the earlier
candles gave it, and the first weeks read differently from today's replay under every N. (c) How far back the engine
looks when it is switched on sets the size of the structure it reads; the readings do not converge within this window
once N ≥ 120.

**Asked** — the case `casebook/stage2-first-structure` (two notes, one question): what a backtest's first structure
should be — (1) the engine switched on once at the window's first candle, from earlier candles only, never choosing
again (recommended: the only reading with no candle from the future, and what a live engine does); (2) today's pick
with a warm-up until the hour it is final; (3) re-picked at every candle; (4) something else. How many days behind
the switch-on candle is the NEXT question, to be asked with each reading playable in the viewer (a variant tape per
reading). Nothing is changed in the engine or the tape.

**ANSWERED 2026-12-25 — the case entry `20261225T072806Z-1` (the fourth option, "something else"). The user:**

> "What is the rule's own text says half a year? Is this rule I previously created? I need a refresher on what it
> exactly is, but my hunch is that I selected this for a reason. I think I want to keep what we have today.
>
> What I originally had in mind in terms of how we would backtest would be I provide a specific time / dt / idx input.
> We assume this input is the last available / active / knowable candle & price. From that point, we would look back
> half a year, then use the max & min logic to understand the big picture historical shape up to the input candle,
> which is where we are ready to start trading. We would then trigger the start trading trigger / probe which then
> creates the first structure, but everything after is also pretty much done instantaneously because everything is
> historical. By the input idx, we should have moved away from the first structure & cycles enough that we wouldn't be
> making decisions on those anyways. The live backtesting will then begin after the input index with a half year of
> historical pretext and existing structures for reference. That's my end thinking, which is not currently reflected
> in the replay build because currently the data pull is the full data without distinction between what's historical
> and what's going to be used for backtest, so yes technically everything is just warm-up. But that sufficed for my
> purpose of helping visualize the build where I can simultaneously consider everything as historical, but also mimic
> live elements. This also helps to keep each replay build lean by using way less data.
>
> In the future, as we get ready to backtest the data pull start & end parameters will likely instead mean the start &
> end of the backtest window. The engine will then reference the start to get the last knowable candle. From then it
> would pull half a year of data prior to that candle to build the historical structures. This full combined data will
> then naturally have the delineation between historical & backtest. The data pull end parameter can be set to
> whenever after the start depending on how long we want to backtest."

**The refresher they asked for.** The rule is theirs, from Week 6 (`structure/identify_start.py`, commits `ac15b37` /
`4659cc0`, 2026-01-26 / 27). Its text: "Scenario 1 (HTF): from input_idx (input candle), go back ~half-year, find
extremes in the window: high extreme: max(h), low extreme: min(l) … Regardless of shape: start candle is ALWAYS the
furthest-back extreme — low before high ⇒ start at low extreme, direction +1; high before low ⇒ start at high extreme,
direction −1." The engine calls it with 183 days. It is exactly what they describe: an INPUT candle, half a year
behind it, the highest high and the lowest low, the structure starts at whichever came first.

**What is decided.**
1. **The first-structure rule stays as it is** — the input candle, half a year back, the two extremes, the earlier one.
2. **The input candle is the last knowable candle, where trading starts.** Everything up to it is history, built at
   once; the live backtest runs on the candles after it, with half a year of structures behind it.
3. **Today's replay build has no such split, knowingly:** the pull is the window alone and the input candle is its
   last candle, so the whole window is history ("technically everything is just warm-up"). Kept as it is for the
   build: it visualizes the engine, mimics the live elements, and stays lean.
4. **Later, when backtesting is prepared:** the pull's start / end become the BACKTEST window; the engine takes the
   start as the last knowable candle, pulls half a year before it for the historical structures, and the combined data
   carries the history / backtest line. Not built now — register `IDEA_PARKING_LOT.md` §F.

**What it means for stage 2 (Claude).**
- No engine change for the first structure. In the no-look-ahead check, a re-run on cut data is GIVEN the finished
  run's first-structure pick (its start candle and direction) instead of picking again: under the user's model the
  pick belongs to the history before the input candle, not to the candles being replayed. A cut that ends before the
  pick's start candle has no structure. The kind "the first structure differs" of §10.1
  thereby leaves the check; every other kind is still measured from the first candle on.
- To carry into the backtest-mode item: with 183 days behind this window's first candle the engine arrives in one SELL
  structure from 2025-08-14 that stays open through the whole window (102 H1 events inside it, none of today's 324 —
  the third table above). A backtest of this window under the user's end model will not read like today's replay of
  it; the user saw this figure on the question card and kept the rule.

### 10.8 The stage 2 plan (written 2026-12-25; revision 2, after its cold review — 10.8.9)

**What stage 2 delivers.** (1) The engine follows the user's real-time rules of §10.3–§10.7: nothing is stamped on a
candle before that candle could have decided it. (2) The tape is written from a run (`tape.kind` = `"run"`) and its
elements carry stable IDs. (3) A check that re-runs the engine on data cut at sampled moments and must find the
played tape identical at each of them; it is the gate on trust (a case loses `provisional` when it passes).

**Scope of the check (§7.1 D6: "MS elements that change when we can / cannot act … and anything with a lifecycle").**
The check compares what the tape DRAWS: zones (KL, POI), event marks, MS lines, and from S0 the trigger records. Not
compared, because the tape does not draw them yet: fib and WVMI lifecycles, ranges / the market state per candle,
proximity triggers, imbalance fills. Each joins the check with the stage that draws it. The check finds a stamp that
is too EARLY or a value that later changes; it cannot find a stamp that is too LATE, nor anything the base run and a
cut run both get wrong in the same way.

**Not in stage 2** (each has its register line): the backtest-mode data pull (§10.7; register §F); the direction rule
outside the breakout patterns (§10.6e; register §D.3); the range label's look-ahead and a per-candle live driver
(register §F); M5; the H1 1035 reference-zone question and the "any later imbalance revives a POI" question (register
§D.3, before the entry logic); every Plotly chart / hover item (long-term parked — the Plotly charts draw whatever
the exports hold).

**Rules that bind every landing.** An engine landing = its own commit, `/compare` against the save before it (the
first against S_X1), the user's review in the viewer, then the next; one cause per `/compare`. A view-only landing
needs no `/compare`. Event contracts: types and meta keys are only ADDED; a meaning change of an existing key is an
atomic migration (LANDMINES "Event Contract Rules"). A new mutable attribute the per-candle MS step writes lives in
`self.state` and joins `_snapshot_state` / `_restore_state`. Every landing states its numbers before it is built and
re-measures them on the landed code; its pins are mutation-tested; each engine landing lists the existing tests it
keeps / rewrites. After every landing: `python engine_v2/tests/run_suite_parallel.py`, both browser checks, the
stage 2 check, `/remember` Continuous mode.

#### 10.8.1 The landings, in order

| # | Landing | Kind | The user's rule | Expected on the finished run | The check's cuts it must clear (§10.1) |
|---|---|---|---|---|---|
| S0 | The check as a tool + stable IDs + trigger records on the tape + the first-structure pick handed to a cut run | view-only | §10.7 | none | kind 1 (112 cuts) leaves; the yardstick re-measured, hourly, on all five windows |
| S1 | `created_idx` on every trigger record; a trigger is processed at it | engine | §10.4 | zero change (one CSV column added) | – |
| S2 | A duplicate first_confluence probe is recorded at its trigger | engine | §10.3, §10.4 | zero change (measured with the variant) | kind 2: H1 652–682, 902–934 (64) |
| S3 | Every as-of POI pick kept; a replaced pick ends `repicked` | engine | §10.5 | + 3 POI records on the reference window (sub 3 c1, c2: IC 2808 replaced; H1 c0: IC 112 dropped), + 8 on five windows; none of today's 53 changes (step 0, §10.8.3) | kind 3: H1 707–709, 748–755 (11) |
| S4 | Patterns: the first success in real time wins (the one evaluator) | engine | §10.6c, §10.6d | 74 of 84,382 pattern reads on five windows | – |
| S5 | Patterns: `continuous` on its own shape, failing on its 2nd candle | engine | §10.6d | 122 reads | – |
| S6 | Patterns: shape 3 takes a maru (2nd candle as a must-have; 1st / 2nd condition) | engine | §10.6d, §10.6e | 91 reads | – |
| S7 | Patterns: the direction rule (candle + volume direction), the agreed direction where one of the two is 0 (the user 2026-12-25, §10.8.10) | engine | §10.6e | 67 reads | – |
| S8 | The reversal watch sets, with their marks on the tape | engine + view | §10.6, §10.6b, §10.6c | 13 of 13 reversals and 13 of 13 failed sets end as today (five windows); the events INSIDE the 26 sets change (step 0 lists them) | kind 4: H1 897–901 + cuts 616, 706, 1049 |
| S9 | The trend-side edge while a breakout forms | engine | §10.6 | measured first, shown to the user, then built | kind 4: cuts 651, 747, 1038 |
| S10 | A pattern from a later candle that succeeds first | engine | §10.6d | re-measured after S9 (first count: 3 of 242 applied patterns, without the trend-side tracker) | – |
| S11 | A first_confluence probe that runs: from its trigger, final at the sub's own cycle 0 CTS confirmation (the user 2026-12-25, §10.8.10) | engine | §10.4 | sub 0 actionable from M15 802 (11-27 06:45), 218 M15 candles before today's stamp | kind 2: H1 255–484 (230) |
| S12 | The tape from a run; the tracker line, `repicked`, as-of hovers | view-only | §10.6c, design point 6 | – | kind 5 (81 + 2) |
| S13 | The full check passes; cases; docs | view-only | §6 | – | all |

The figures in "expected" are pattern READS at the anchors today's run asks about (`watch_final_rules_totals.txt`) or
replayed outcomes (`watch_sets.txt`, `anchor_overlap.txt`); what a landing does to structures, zones and subs is seen
in its `/compare`. Order: S1–S3 are independent of the rest and clear most of the check. S4–S7 come before S8 because
the watch sets read the evaluator's per-candle statuses. S9 comes before S10 because a later candle's pattern on the
trend side needs the trend-side tracker rule. S11 comes last among the engine landings because the probe's second
phase is a bounded MS run: its answer at a candle depends on how the MS treats a pattern still forming at its data
edge (S8–S10), and "final means final" would freeze whatever that gives.

#### 10.8.2 S0 — the check (`engine_v2/replay_viewer/check_tape.py`)

- **From** `plan_y_inputs/cut_rerun.py` (kept as §10.1's record). `python -m engine_v2.replay_viewer.check_tape
  [--window START END] [--cuts hourly | sample | H1,H1,…] [--jobs N]`: one base run + one process per cut (H1 candles
  0..T, the M15 candles up to that hour's last one, the same history before the frame); cached under
  `artifacts/replay/check/` (the key holds the engine commit). Per cut it compares, as of step k, every zone (bounds,
  active stretches, end, end reason, hover), event mark, MS line and trigger record of the cut run with the base
  run's tape. Output: a report (the differing cuts by kind, each difference with both values) and exit code 0 only
  when no cut differs or every differing cut is on the approved exception list (S13). The window's file names are
  parameters (`export_tape` hard-codes them today).
- **The first-structure pick is handed over** (§10.7): the cut run starts from the base run's pick (start candle and
  direction) — patched inside the check's process (`structure_engine`'s call of `identify_start_scenario_1`), as its
  M15 fetch already is; no engine file changes. A cut that ends before the pick's start candle has no structure.
- **Trigger records join the tape in S0** (a new element type with their as-of fields; `created_idx` is added to them
  in S1).
- **Stable IDs** — a new string key `sid_key` beside the tape's integer `id`:
  - a zone = `<TF>|<owner>|c<cycle>|<kind>`; owner = `main:<±1>@<the structure's start candle time>` or `sub:<±1>@<the
    sub's first candle time>` (the pool's own key — direction + first candle — never `sub_id`); kind = `BOS`, `CTS` or
    `POI@<the IC candle's time>@<the candle it was picked>` (a cycle can hold several POIs after S3, and a pick can
    return to an earlier candle);
  - an event mark = type + owner + cycle + candle time (+ the watch's first candle for a watch event);
  - an MS line = its owner; a trigger record = lens + parent (structure, cycle) + trigger type + trigger candle time +
    direction.
  The label (`H1 s0 c0 BOS`) stays the display name; scenario pins accept either. Test: unique on each of the five
  windows' tapes; equal between the base run and an uncut re-run. (As built, noted by the landing review
  2026-12-25: ONE uniqueness test on the reference tape — its 185 keys are unique; the five-window form and the
  base / uncut pair come with S12, the tape from a run.)
- **Sampling.** `hourly` = every H1 candle from 60 on (998 on the reference window, ≈ 10 minutes at 16 at a time).
  Run ONCE on all five windows in S0 (the five kinds of §10.1 come from one window; the other four may hold a sixth),
  and on the reference window after every engine landing. `sample` = every 24th hour + the hour of, before and after
  every watch set, pattern taking effect 2 or more candles after its first candle, record `created_idx` /
  `start_idx` / end, POI pick change, structure start (the fast gate; its own command, not part of the unit suite).
- **What it still cannot see, and what covers it.** (a) Moments inside an hour: S0 probes whether `run_pipeline` and
  `build_tape` (its hour assertion) accept a cut that ends inside an hour. If they do, `--m15` cuts are added around
  every sub watch set; if not, the per-candle property rests on the evaluator's pins (a status at k reads no candle
  after k) and on the hourly cuts that fall inside sets. Recorded in the report either way. (b) §10.1's "the cut run
  assumes the same outcome" is removed by S8. (c) "the cut run processes a dated-back trigger at its dated-back
  moment" is removed by S1 (a trigger is processed at `created_idx`), S2 and S11.
- **Yardstick.** S0 records the number of differing cuts per kind per window; every later landing states the cuts it
  clears and is held to it.
- **Tests:** the comparison on a small synthetic tape pair (one difference per kind found, an identical pair passes);
  the stable-ID tests above.

- **As built 2026-12-25 (commit `c0713b8`, view-only).** `replay_viewer/check_tape.py` (`--window`, `--cuts hourly |
  sample | list`, `--jobs`, `--work`, `--allow`, `--out`; exit code 0 only when no cut differs outside the allowed
  ones); the pick hand-over (`hand_over_pick`: the base run writes `pick.json`, a cut run is given it; a cut before the
  pick's start candle is not run); `sid_key` on every element, line and record (`export_tape.stable_keys`; the POI key
  is `POI@<IC candle>` — the picked-at candle joins it in S3, when a cycle can hold more than one); the tape's new
  `records` list (`export_tape.trigger_records`: each record known from its lifecycle start; compared by the check,
  not drawn). Tests: `tests/test_replay_viewer_check_tape.py` (15), two in `test_replay_viewer_tape.py`.
  - **The yardstick, reference window, hourly, without the records** (`check_tape` before the records joined):
    **393 of 998 cuts differ** (503 before, §10.1). The 112 first-structure cuts are gone. Two cuts are NEW, hidden
    until now behind the first-structure difference: **H1 115–116** — a cut run has an H1 structure 0 cycle 0 POI
    (IC 11-21 14:00, 0.55914–0.56064, active from M15 463) that the finished run never has (from H1 117 no cut run
    has it either). It is the POI-pick kind with no successor: a pick that was live for two hours and then dropped —
    S3 must clear it, and S3's rule needs an end reason for a pick that ends with no new pick.
    Per kind: the running probe H1 255–484 (230); the duplicate probe 652–682, 902–934 (64); the POI pick 115–116,
    707–709, 748–755 (13); a pattern still forming 616, 651, 706, 747, 897–901, 1038, 1049 (11); hovers only
    710–746, 872–896, 1035–1037, 1039–1048 (75).
  - **With the records, hourly, on all five windows** (`plan_y_inputs/check_tape_s0_<window>.txt`, run 2026-12-25) —
    1,288 of 4,067 cuts differ; no kind beyond the five above:

    | window | cuts | differ | at H1 |
    |---|---|---|---|
    | 2025-11-15 → 2026-01-20 (reference) | 998 | 393 | the ranges above (the records add no cut) |
    | 2025-06-01 → 07-20 | 780 | 289 | 378–392, 488–761 |
    | 2025-08-01 → 09-20 | 801 | 150 | 390–410, 448–505, 631–662, 784–821, 859 |
    | 2025-10-01 → 11-15 | 729 | 127 | 101–120, 126–133, 580–678 |
    | 2026-02-01 → 03-20 | 759 | 329 | 212–319, 513–732, 813 (212–303 include a POI `ic_band` hover difference) |

    Two tape-builder cases came out of these runs, both view-only fixes: an H1 hour with no M15 candle (`8188cf3`),
    and a sub that has its record but no structure event yet — a run cut on the candle the sub is created on, its
    probe ran to the last candle (August, H1 815–819): `ms_lines` gives it no line and names it in `meta.skipped`.
  - Not done in S0: the probe of a cut that ends inside an hour (the hourly cuts stand until it is done).
  - **After the S1–S3 landing review (2026-12-25, view-only; §10.8.3 "The S1–S3 landing review"):** the check also
    compares a POI's picked candle (`picked at`), a line's direction and a trigger record's creation step
    (`created at step` — the tape's `created_k`, S1's `created_idx`); every run's tape carries `code` = a digest of
    the engine code it was made on (`code_digest`), a cut of another code state is run again and the report stops
    when a cut and the base run differ; the report's header names the code and it ends with `=== difference lines
    over all cuts: N (… only on the tape, … only in the cut, … differs)` above the RESULT line. Tests 15 → 53;
    mutants `plan_y_inputs/mutants_s0_check.py` 50 / 50.

#### 10.8.3 S1–S3 — records, the duplicate probe, POI picks

- **S1 `created_idx`.** `TriggerRecord.created_idx = max(trigger_idx, parent_floor_idx)`, set where the sweep creates
  the record (beside `seq`), exported as a new column of `*_triggers.csv`; `seq` stays the within-candle order. The
  sweep queues a trigger's FIRE at `trigger_idx` today (`lifecycle_sweep`): a trigger of a dated-back parent cycle is
  processed before its parent floor. All such triggers on five windows are `collapsed_parent_cycle` (no record), so
  nothing changes — S1 makes it a rule: FIRE at `created_idx`, with an assertion that no resolved trigger has its
  floor above its trigger unless it fired at the floor. Pins: `created_idx` never decreases in `seq` order (0 steps on
  five windows, `record_created_idx_check.py`); a record takes part in nothing (no incumbent test, no reference
  ladder, no zone) before its `start_idx`. (`start_idx == max(created_idx, probe_finalize_idx)` is how the sweep
  computes `start_idx`, not a pin.)
  - **As built 2026-12-25 (engine; zero behaviour change).** `created_idx` is a derived PROPERTY of `TriggerRecord`
    (one formula, never stored — the plan said "set where the sweep creates the record"; a stored copy could disagree
    with its two inputs), exported as the LAST column of both `*_triggers.csv`. `lifecycle_sweep._Sweep._fire_idx`: a
    trigger's FIRE is queued at `max(trigger_idx, parent floor)`, from the first list and from the proximity tick
    alike; a trigger of a missing or collapsed cycle keeps its trigger candle (it creates nothing, and the unresolved
    table keeps its row order); `_resolve_and_record` asserts that no trigger is processed before that candle.
    - Step 0 (`plan_y_inputs/s1_floor_vs_trigger.py` / `.txt`, five windows): 40 resolved triggers, 4 with the floor
      after the trigger, all 4 in a collapsed cycle → zero change predicted.
    - The landing replay against S_X1 (`plan_y_inputs/s1_compare.txt`) = the prediction: 28 / 30 CSVs byte-equal; the
      two lens `*_triggers.csv` = S_X1's cell for cell + the new column (`created_idx` = `trigger_idx` on all 14 rows;
      below `start_idx` on one — sub 0's first_confluence record, created 463, lifecycle start 1020); the three
      figures' full JSON and the PNGs equal; chart counts 79 / 232, 192 / 154, 424 / 372; the gate PASS, skip grep 33.
      **A save-format boundary from the next save on:** against S_X1 the two `*_triggers.csv` differ by that column
      alone — compare them by column name.
    - Tests: `test_lifecycle_sweep_unit.py` (+5: processed at the floor from the list and from a tick; a collapsed
      cycle's trigger logged at its trigger candle; the assertion; the three shapes of `created_idx`), the shared
      `_assert_sweep_invariants` (+ `created_idx` never steps back in `seq` order, `created_idx <= start_idx`),
      `test_sub_tables_export.py` (the column, last, = the formula on every row). Suite 2,292. Mutants 11 / 11
      (`plan_y_inputs/mutants_s1.py`).
    - **The mutant runner read three live mutants as killed** (the tick's push, the collapsed cycle's candle, the
      assertion): its scratch copy holds no `plans/` and no save, so 43 replay-viewer tests fail in every copy. Fixed
      in `plan_e_inputs/review_scripts/mutant_runner.py`: a CONTROL copy with no change runs beside the mutants and its
      failures are taken out of every mutant's list. Earlier "n / n KILLED" lines from runs after the viewer tests
      joined the suite (2026-12-19) were not re-checked.
- **S2 the duplicate at its trigger.** In the first_confluence path the `pending` test comes before the probe-cache
  lookup; the lookup moves first — a hit writes the record at the trigger, a miss stays pending until S11. Measured
  (`CUT_VARIANT=fc_dup_at_trigger`): the full run unchanged, H1 652–690 and 902–940 0 differences.
  - **As built 2026-12-25 (engine; the finished runs unchanged, the cut runs fixed).** The rule was built wider than
    "pending": **the lookup comes before the probe's bound.** `_resolve_first_confluence_via_unified_probe` maps the
    input, works out the bound (or why there is none: the parent CTS not confirmed yet = `"probe pending"`; its
    anchor outside the frame; the end not mapping; an empty window), builds the reference zone, and when there is no
    bound asks the probe cache alone (`_cached_probe_hit`, the hit branch of `_probe_with_cache` as a helper): a hit
    resolves with `cache_hit=True` (log `[probe_cache] hit … no probe bound (<why>) …`, the reference tripwire still
    runs), a miss is the `ProbeFailure` it was (a pending miss prints no warning — it is normal). With a bound the
    path is `_probe_with_cache`'s, unchanged. The sweep (`_phase0_fire`): a pending first_confluence in a cycle
    that exists and is not collapsed asks the resolver ONCE; a `ResolvedStart` (asserted `cache_hit` — no probe may
    run without its bound) goes to `_resolve_and_record(…, resolved=)`, anything else stays the `pending` row,
    which keeps no M15 input, as before.
    - Step 0 (`plan_y_inputs/s2_fc_duplicates.py` / `.txt`, the five finished runs): 13 first_confluence triggers —
      3 duplicates of a known probe (reference (0,1) and (1,2), August (0,1)), 8 with their own probe, 2 in a
      collapsed cycle; 0 pending at a window's end, 0 failing a bound check → the finished runs do not change.
    - The landing replay (`plan_y_inputs/s2_compare.txt`) = the prediction: every CSV byte-equal to S1's replay
      (= S_X1 + S1's `created_idx` column), the three figures' full JSON and the PNGs equal to S_X1, `run.log` equal
      to S1's line for line (timings apart), gate PASS, skip grep 33.
    - **The hourly check, reference window: 393 → 329 cuts differ** (`plan_y_inputs/check_tape_s2_2025-11-15_2026-01-20.txt`).
      Exactly the duplicate-probe kind is gone — H1 652–682 and 902–934, 64 cuts, 17 of the 58 difference groups —
      none new, none changed. Left: the running probe 255–484 (230), the POI pick 115–116, 707–709, 748–755 (13),
      a pattern still forming 616, 651, 706, 747, 897–901, 1038, 1049 (11), hovers only (75).
    - Tests: `test_first_trigger_migration.py` (pending = `"probe pending"` with its M15 input and no probe; a
      duplicate resolves for each kind of missing bound, each fails without the cache entry; the reference tripwire),
      `test_lifecycle_sweep_unit.py` (the pending duplicate's record = the finished run's, asked once; not asked in
      a collapsed cycle; a probe without its bound raises). Suite 2,299. Mutants 16 / 16 (`plan_y_inputs/mutants_s2.py`).
    - A behaviour the finished runs could show one day (0 on five windows): a first_confluence whose bound FAILS
      (anchor outside the frame, an empty window) and whose key is in the cache is now a record, not a
      `probe_failed` row.
  - **The user, 2026-12-25, on S1 + S2:** "yes save now, review after the POI-pick change" — S1 and S2 are saved
    together (one save, the new `/compare` baseline: it holds the `created_idx` column), and the landing review
    (two read-only reviewers) runs ONCE after S3, covering S1–S3. **The save: S_Y2 `20261225_054500_b3ac5ec`**
    (source `b3ac5ec`, save `47d4a39`, trunk `07c0f93`; run mode, gate PASS, skip grep 33; against S_X1: 28 / 30
    CSVs byte-equal, the two `*_triggers.csv` = S_X1 + `created_idx`, figures + PNGs equal; its commit message says
    "S_S2" — not PLAN_S step 2's save). **From S3 on, "`/compare` against S_X1" in this plan reads "against S_Y2".**
    The viewer's default tape (`serve.DEFAULT_REPLAY_TAPE`) and the casebook's scenarios stay on S_X1 — the tape
    built from either save is the same (the trigger table's new column is not on the tape).
- **S3 the POI picks.** Today each cycle's POI is derived once, on the final fib and with the IC reference read as of
  the structure's END (`poi_zones`: `evaluated_at=lifecycle_cap`), then its activation is walked candle by candle.
  The MS's own read refreshes at each CTS establishment / update. New: the selection is asked as of every moment the
  pick can change, and EVERY pick — the last one included — holds the fields of the selection as of the candle it
  became the pick; when the picked IC changes, the old POI ends on that candle (`end_reason = "repicked"`, a new
  value) and the new one starts there.
  - Step 0, on five windows: (i) the selection as of EVERY candle of each cycle against the selection at CTS moves
    only against today's final pick — where the pick can change (the hourly cuts saw 2 changes, both on a CTS update:
    M15 2841, 3027); (ii) final picks whose first activation precedes the candle they became the pick;
    (iii) the reader table. Known readers that assume one POI per (structure, cycle) or a POI living to its cycle's
    scan end, each an assertion today: `multitf/proximity_overlay.py` (`assert len(pz) == 1`),
    `pipeline/orchestrator.py` (`assert inners == [rung.inner]`), `zones/zone_proximity.py` (a POI's end must be past
    the scan end; `_parent_rungs` makes every cycle POI a rung); + the MS's `_refresh_poi_inners_for_cycle`, WVMI's
    trigger attribution (through the proximity triggers), the CSV exports, both Plotly charts, `export_tape`
    (`mark_collapsed_pois`), the scenario labels (`M15 sub 3 c2 POI` becomes two zones). The user's rule decides each:
    the CURRENT pick is the POI, so a reader as of a moment reads the pick live at that moment.
  - The prediction "+ 2 POIs, no other" was the hourly cuts' finding only; step 0 replaced it (below).
  - **Step 0 as measured 2026-12-25** (`plan_y_inputs/s3_poi_picks.py` → `s3_poi_picks.txt`; the two dropped picks in
    detail: `s3_dropped_pick.py` → `.txt`). The run's own downstream derivation, called again on the candles up to k
    with the events knowable at k, for EVERY candle k of the H1 main and of every unique sub's life, five windows
    (31 structures, 0 errors):
    - **(i) Where the pick changes: 14 changes, every one on a candle with an event of the cycle** — its
      CTS_ESTABLISHED (3: the first pick), a CTS_UPDATED (9 — one of them a FIRST pick too: the 10–11 2025 window's
      H1 cycle 0 has no pick at its CTS_ESTABLISHED, H1 97–100, and its first at the CTS update of H1 101), the next
      cycle's start (2: the POI's normal end) — `s3_poi_picks.txt`'s totals; corrected by the landing review
      2026-12-25 (the text said 4 / 8 / 2). **0 on a
      candle without one.** The mechanism: the selection reads the fib record (its anchors; the fill horizon is the
      fib's CTS anchor, `evaluated_at=None`) and the IC reference, and both change only on the cycle's events. So
      the selection is asked at each event the fib tracker handles for the record — the moments the MS's own read
      already refreshes on (`_refresh_poi_inners_for_cycle`) — never per candle.
    - **6 picks are REPLACED by another candle** (the user's rule: they end `repicked`): reference sub 3 c1 IC M15
      2808 (live 2829–2840), sub 3 c2 IC 2808 (2992–3026); 06–07 2025 H1 c0 IC 375 (377–392); 08–09 2025 sub 2 c0
      IC 1785 (1795–2023, 229 candles), c1 IC 2419 (2525–2541); 10–11 2025 H1 c1 IC 508 (584–595). Every change
      is on a CTS_UPDATED.
    - **2 picks are DROPPED with no new pick, in cycles that have no POI today:** reference H1 c0 IC 112
      (0.55914–0.56064, live H1 115–116; at 117 the CTS moves and the fib deactivates, `all_imbalances_filled`; it
      reactivates at 172 with no IC — price was inside the zone on both live candles); 10–11 2025 H1 c0 IC 98
      (0.58320–0.58383, live 101–120; at 121 a 56-pip candle moves the CTS, the candle no longer touches the band and
      the only other candidate is a pinbar — `all_ic_candidates_pinbar`; the fib stays active). **How such a pick
      ends = the open question, asked in the viewer: case `stage2-poi-pick-dropped`** — inactive like every POI
      whose conditions stop holding (Claude's recommendation), or ended with a new reason.
    - **(ii) = 0.** All 53 POIs of today's runs are active on exactly the candles the as-of read has them active
      (compared candle by candle); none is active before it became the pick; none was never the as-of pick. S3 ADDS
      records, it changes none of today's: + 8 POIs on five windows (3 / 1 / 2 / 2 / 0), 53 → 61.
    - **The prediction, reference window:** + 3 POI records — sub 3 c1 IC 2808 and sub 3 c2 IC 2808 (each on both
      lenses' tables), H1 c0 IC 112 (drawn on the H1 chart and both lenses' H1 overlay); today's 18 keep every
      value except the new picked-at fields; no structure, KL, fib, trigger, sub or WVMI change (the reader table:
      every reader as of a moment after its cycle's CTS confirmation still reads the one final pick). The hourly
      check: the cuts 115–116, 707–709, 748–755 clear (13).
    - **(iii) The reader table** (the rule for each: a reader as of a moment reads the pick LIVE at that moment):

      | Reader | Assumes today | After S3 |
      |---|---|---|
      | `poi_zones.select_ic_records` / `derive_poi_zones` / `derive_ic_candidates` | one selection per fib record, on its final state, IC reference as of the structure's end; the record gate reads the FINAL `active OR locked` | one selection per event the tracker handled for the record (the record as of that event, the IC reference as of its moment); consecutive equal picks = one POI; the gate asked as of each event |
      | `fib_tracker` | keeps each record's final state only | keeps each record's state after every handled event (the selection's input; `FibState` is immutable, so a list of references) |
      | `market_structure._refresh_poi_inners_for_cycle` | the current pick's inner at each CTS event | unchanged — already the as-of pick; a tripwire: the drawn pick live at an event's moment == this read. **Measured 2026-12-25: NOT quite as-of — 1 of 1,350 reads counts an imbalance one candle early ("S3 as built", the last point but one; case `stage2-ms-read-one-candle-early`) — FIXED by S3b ("S3b as built": asked as of its candle, asked again after the CTS anchor); the tripwire was not built (the census replaced it)** |
      | `zone_proximity.build_cycle_proximity_scans` / `_parent_rungs` | every POI of the cycle is a rung at every candle of the scan; asserts its end is past the scan | the rung = the pick live at the scan start (the fib is locked from the cycle's CTS confirmation, so it is the final pick); a pick ended before the scan is skipped; the assertion stays for the live one |
      | `multitf/proximity_overlay.build_sub_zone_view` (`assert len(pz) == 1`) | one POI per sub cycle in the as-of projection | the one pick live at the read's moment |
      | `orchestrator` overlay check (`assert inners == [rung.inner]`) | one POI per sub cycle in the sub's projection | compares with the pick live at the rung's usable moment |
      | WVMI's trigger attribution | through the proximity triggers | unchanged |
      | `entity_df_mutation` mirror (`*_META_IDX_KEYS`) | the POI meta's index keys | + the new picked-at key (and the dropped pick's, per the answer) |
      | `debug` exports (`*_poi_zones.csv`, `*_ic_candidates.csv`) | one row / one candidate block per record | one row per pick; the candidate block per selection, keyed by its moment (a save-format boundary) |
      | `export_plotly`, `export_m15_chart` | one POI per cycle | every pick drawn over its own stretch (LONG-TERM PARKED items stay parked: only what keeps the charts correct) |
      | `replay_viewer.export_tape` (`mark_collapsed_pois`, zone ids) | zone id `POI@<IC candle>` | `POI@<IC candle>@<picked-at candle>`; the scenario label `M15 sub 3 c2 POI` names the pick live at the cue's clock |
      | tests, `check_tape` | — | the allowed-cuts list loses 115–116, 707–709, 748–755 |
  - **S3 as built 2026-12-25 (engine; + 3 POI records on the reference window, every other value unchanged).**
    - **The tracker's record log.** `FibTracker.record_history()` — every record as it stood after each handled event
      that changed one (`_log_records` at the end of the four public handlers; FIB_LIFECYCLE_SPEC §11 "Update
      2026-12-25").
    - **The asks** (`poi_zones._pick_asks`). At each logged moment m that changed a record of the cycle, and at
      m + 1, from the cycle's CTS-established moment (a record that stood before it: asked AT it; 0 such on five
      windows) to the cycle's end: the selection on the record as it was, the candles up to t, the imbalances formed
      by t, the IC reference as of t. The m + 1 ask is an addition to this plan's "one selection per event": when
      the CTS anchor is the moment's own candle, the next candle is the first that can complete a gap or a pattern on
      it. Measured (`plan_y_inputs/s3_landing_runs.txt`): 0 of 508 m + 1 asks answer otherwise than m's — kept as a
      guard, with the tripwire below for any other candle.
    - **The records** (`_cycle_pick_records` → `select_ic_records` → `derive_poi_zones`). Consecutive asks with one
      IC = one pick; another IC → the earlier record ends there, `end_reason = "repicked"`; no pick → the open
      record goes inactive from that candle (`activation_history` off, reason `"not_picked"`; meta `not_picked_idx`)
      and resumes if picked again — **CONFIRMED by the user 2026-12-25 (§10.8.10 item 6; case
      `stage2-poi-pick-dropped`): "inactive, stays on the record"; no separate ending for a pick that cannot
      qualify again (measured, the user: "agreed, keep what is built").** A pick that is the pick on no
      candle of the cycle's life gets no record. New POI meta keys `picked_idx`, `not_picked_idx` (right after
      `cts_established_idx`; in the mirror's `_ZONE_META_IDX_KEYS`); `poi_zones.is_current_pick(poi)`.
    - **Two deviations from the plan text above, both to keep every pre-S3 POI row byte-stable** (register §D.3 "A
      POI pick's fields as of the candle it became the pick…"): (1) the CURRENT record's fields are the FINAL
      selection's, as before S3 — not "the fields of the selection as of the candle it became the pick" (five
      windows, `plan_y_inputs/s3_pick_fields.py` → `.txt`: of the 43 current picks with a picked candle, 35 end
      on another fib CTS anchor than the one they were picked on, 31 with another list of checked candles, 12 with
      another number of IC candidates, 4 in another band, 2 with another pattern result / ranking — re-measured
      after the landing review; the "29 of 53" written here first had no evidence file); its `picked_idx` and its activation limited to its picked
      candles are the as-of part. A final pick that is not the last ask's = a change on a candle that is no ask
      moment → `[poi_picks] WARNING`, and since the landing review (below) the history is CLOSED on the final
      selection at the cycle's last candle (0 on five windows). (2) `*_ic_candidates.csv` keeps the current selection's
      rows only (the reader table said "the candidate block per selection, keyed by its moment").
    - **The readers** (the table above, as built): the proximity ladders (`zone_proximity.build_cycle_proximity_scans`),
      the sub zone view (`proximity_overlay.build_sub_zone_view`) and the orchestrator's overlay check filter
      `is_current_pick`; exports, both charts and the tape take every pick. The tape's zone key:
      `POI@<IC candle>@<picked-at candle>` (the suffix only when the save has `picked_idx` — an older save's tape is
      unchanged).
    - **The proximity views run without the history** (not in the plan): `project_sub_as_of` passes
      `poi_pick_history=False` (→ `project_to_window` → `_run_downstream_pipeline` → `select_ic_records(pick_history=
      False)`). The first build asked in all 55 views: the sub stage took 55–68 s (14 s at S_Y2), 94 of 99 s of the
      asks inside the views. Their one POI reader takes the pick current at the view's cap, which needs no history;
      what the history adds to a current pick — its activation cut to its picked candles — is watched by a
      `[poi_picks] WARNING … cut from its activation history` in `derive_poi_zones` (0 on five windows).
    - **Cost:** reference window 604 asks in 10 derivations. Measured back to back in one process during a slow
      spell of the machine: the pipeline 30.3 / 30.0 s with the asks, 22.9 / 23.1 s without (+ 7 s). The clean landing
      replay: `multi_tf_dual` 15.8 s (13.7 at the S_Y2 save), `downstream` 0.6 s, total 83.7 s (79.8). The charts: the
      confluence export 38.5 s with every pick, 37.6 s with the current picks alone (three pairs in one run,
      `plan_y_inputs/s3_chart_ab.py` → `.txt`) — four replays in the slow spell read 73–78 s there and looked like a
      chart regression; the committed code's replay in the same spell (134.8 s total) and the A/B showed the machine.
    - **The landing replay against S_Y2 = the prediction** (`plan_y_inputs/s3_compare.py` → `.txt`: "AS PREDICTED";
      `s3_fig_multiset.txt`, `s3_fig_named_diff.txt`): 27 of 30 CSVs byte-equal; the 3 `*_poi_zones.csv`: every base
      row unchanged but for the two new keys; + H1 IC 112 (sid 0 c0, 0.55914–0.56064, picked 115, `not_picked_idx`
      117, history 115 on / 117 off `imbalance_filled`, end 652 `next_cycle`), + on both lens tables sub 3 c1 IC M15
      2808 (picked 2829, end 2841 `repicked`) and sub 3 c2 IC 2808 (picked 2992, end 3027 `repicked`): H1 2 → 3 rows,
      confluence 17 → 19, counter 7 → 9. Charts: 0 traces / shapes removed or changed, layouts equal; added H1 + 2
      traces / + 3 shapes, each M15 chart + 6 / + 9 → 81 / 235, 198 / 163, 430 / 381 (the three PNGs differ). Gate
      PASS, skip grep 33 (the same families), 0 `[poi_picks] WARNING`. **A save-format boundary from the next save
      on:** every POI row's `meta` cell gains the two keys — ACROSS the boundary (a base from before S3) compare the
      POI tables keyed (`s3_compare.py`: it fails on any added row but the three above, and exits 2 on a base that
      already holds the keys — from there the positional compare reads them again).
    - **Five windows** (`s3_landing_runs.txt`): + 8 records = the prediction (3 / 1 / 2 / 2 / 0); 0 WARNING lines.
    - **The hourly check, reference window: 329 → 323 cuts differ** (`plan_y_inputs/check_tape_s3_2025-11-15_2026-01-20.txt`).
      Every "zone only in the cut" difference is gone (13 cuts → 0): H1 115–116 and 752–755 are clean (6 cuts). The
      prediction "the 13 cuts clear" was wrong for 7 of them, which keep a HOVER-only difference: 707–709 the lens
      label of sub 3 c1's POIs (the kind those cuts already had — the counter lens's record does not exist yet), and
      748–751 one new line, `hover ic_band` of sub 3 c2's earlier pick — tape `80-100`, cut `61.8-80`: the same candle
      stayed the pick while the band its selection found it in moved at H1 752, and an earlier pick's record holds
      its LAST ask's selection (deviation 1; the same line stands at 1044–1045 on a current pick since S2). Nothing
      new outside those cuts. Left: the running probe 255–484 (230), a pattern still forming 616, 651, 706, 747,
      897–901, 1038, 1049 (11), hovers only (82) — the hovers are S12's.
    - **Every earlier pick's recorded stretch = step 0's candle-by-candle census** on the five windows
      (`s3_landing_runs.txt`, the `recorded:` lines against `s3_poi_picks.txt`): 8 of 8, to the candle (06–07 2025 H1
      c0 IC 375: picked 377, active 378–392 — the census's "1 candle inactive, 15 active").
    - **Tests:** `tests/test_plan_y_s3_poi_picks.py` (57: the records from the asks; the asks themselves on a scripted
      record log and on the fixture — each on the candles up to t, the imbalances formed by t, the reference as of t;
      the history's place in `select_ic_records`; the mask; the tracker's log; `derive_poi_zones` on handed records;
      the switch down to `project_sub_as_of`), `test_proximity_reference_ladders.py` (+1: an earlier and a dropped
      pick are no reference), `test_proximity_overlay.py` (+2: the sub view and the projection check take the current
      pick), `test_replay_viewer_tape.py` (+2: one zone per pick, the key), + the three pins that moved
      (`test_institutional_pattern.py`, `test_plan_h_landing_b.py`, `test_plan_k_landing_a.py`). Suite 2,361
      (`run_suite_parallel.py`, 30 s). **Mutants 76 / 76** (`plan_y_inputs/mutants_s3.py`): 56 killed on the first
      run, the 20 survivors (the asks' moments and cut frames, the history's wiring, the log's two writes, the three
      reader filters) by the tests added for them. Both end-to-end viewer checks pass (26 + 114; the feedback check
      failed 1 of 114 once while the mutants ran beside it — a fixed 0.8 s wait — and passed alone).
    - **A look-ahead found while landing S3 — measured, shown, nothing changed (the user's rule: show before
      fixing).** The reader table's row for `market_structure._refresh_poi_inners_for_cycle` said "already the as-of
      pick". It is not quite: `poi_zones.poi_inner_for_fib` runs the IC selection on MS's WHOLE resolver frame, so
      at a moment m IC condition 3 can count an imbalance whose first c3 closes after m. Five windows
      (`plan_y_inputs/s3_ms_read_variant.py` → `.txt`): 1,350 in-flight reads with a fib (every MS run: mains, sub
      geometries, probes, proximity views), **1 differs** from the same read on the candles up to its moment —
      02–03 2026, the M15 frame from 03-17 21:30 (sub 3's, selling), cycle 0, fib 3124..3132 at the CTS update of
      M15 3132 (03-18 12:00): the read answers IC 3131 (inner 0.58499), as of 3132 the only IC candidate is 3128
      (0.58568); 3131 qualifies through the gap 3131 / 3132 / 3133, formed at 3133; the read at 3133 is right
      (`s3_whole_frame_pick.py` → `.txt`). The VARIANT (the read on the candles up to its moment, the imbalances
      formed by it) changes 0 output tables on all five windows. Asked in the viewer: **case
      `stage2-ms-read-one-candle-early`** (its tape = the 02–03 2026 window, `plan_y_inputs/tapes/2026-02-01_2026-03-20`,
      built by `plan_y_inputs/make_window_tape.py`) — fix it (the c3 knowability rule; Claude's recommendation) or
      leave it. **ANSWERED 2026-12-25: fix it (§10.8.10 item 7)** — its own landing S3b, one cause, `/compare`
      (prediction: nothing moves on the reference window).
    - **The S1–S3 landing review (2026-12-25; two read-only reviewers, 287k + 267k = 554k tokens; their reports
      and scripts: `plan_y_inputs/s1_s3_landing_review/`) and its fixes — ZERO change of any output; suite 2,361 →
      2,423; mutants 52 / 52 (`plan_y_inputs/mutants_s3_review.py`) + the check tool's 50 / 50.**
      - **S1 and S2: no finding** (`_fire_idx` on both push sites, `created_idx` on every path; only a cache hit
        resolves without a bound).
      - **S3, the real hole (reviewer A 1): the final selection was not tied to the cycle's last ask.**
        `_cycle_pick_records` took the history from the asks and the current record from the FINAL selection, and
        when the two disagreed a wrong record was written — the last ask IC X / the final IC Y: X kept with no end
        beside Y (two current picks; the one case with a WARNING); X / no final pick: X live to the cycle's end and
        a proximity rung, silent; no pick / final X: X marked dropped and out of the ladders, silent. Natural
        occurrences: none found; reproduced by injection. **Fixed:** when the final pick is not the last ask's, the
        history is closed on the final selection at the cycle's LAST candle (the candle before its end; the
        frame's last while open) and `[poi_picks] WARNING … the final selection's pick (…) is not the pick as of
        the cycle's last ask (…) - the history is closed on the final selection at candle N; the candle of the
        change is not known` names both — one current pick at most, nothing silent.
      - **The asks were not complete (A 2): the IC reference moves on candles that change no fib record** — a
        cross limit's break becoming known at its confirmation, a counter sub's limit moving with its parent's
        BOS threshold. **Fixed:** `FibTracker.ic_reference_changes(record, frame, after, until)` (between two moves
        of the limit price the reference changes at most once — found by halving; each move's candle is compared
        with the one before) and `_pick_asks` asks on every such candle of each stretch, to the cycle's last
        candle. Measured on five windows (`plan_y_inputs/s3_review_fix_check.py` → `.txt`): 31 frames, 75 cycles,
        1,524 asks, **8 of them on a reference change** (08–09 2025: one sub's cycle 0 at M15 356, another's open
        cycle 0 at 191 and 192; 10–11 2025: one sub's cycles 0 / 2 / 3 at 391; 02–03 2026: one sub's cycles 0 / 1
        at 347 — reviewer A's six stretches + the open cycle), all after their cycle's last record-change ask,
        **0 move a pick, 0 of 83 records differ** with and without them, 0 WARNING.
      - **Smaller engine items:** the record log's time order is asserted per cycle (A 3; 0 of 1,078 entries step
        back); a cycle with several gated fib records prints `[poi_picks] … N gated fib records - no pick history`
        instead of skipping silently (A 5; 0 cases). NOT changed, with the reason: the asks hand `ic_reference` the
        whole frame (A 4) — the reference's watch reads a pattern by MS's convention (confirmation ≤ t on the
        whole frame, PLAN_K §11.2 LA1); how a pattern is read in real time is S4–S7's subject for every watch (0
        of 1,501 asks differ between the two frames). The `… cut from its activation history` WARNING on a
        returning pick (A 6): kept — it states a fact (a proximity view keeps those candles) and a returning pick
        is a case to look at (0 cases; the user: a pick that returns "ends and restarts").
      - **A measured side-finding — the final selection reads the reference as of the run's cap, also for a cycle
        that ended before it.** Of 64 ended cycles' final records on five windows, **1** reads another reference
        than as of its cycle's last candle: 06–07 2025, the M15 frame from 07-16 02:00, cycle 0 — the cross
        limit's break (anchor M15 226) is confirmed at 227, the candle cycle 1 starts; as of 226 the reference has
        no known break. The pick is the same (no WARNING); the difference can only show in the record's check
        fields (the IC table's `ic_ref_reason`, the hover) — the hovers' landing S12 owns it (deviation 1, register
        §D.3). The fix above is the guard: a final pick that this ever moves closes the history loudly.
      - **The check tool was almost unpinned (reviewer B 1):** 18 of 20 hand mutants of `check_tape.py` passed its
        15 tests (the comparison's fields, `report`, `one`, `hand_over_pick`). **Fixed:** + 38 tests
        (`tests/test_replay_viewer_check_tape.py`, 15 → 53: every value the page can show, one case each; the
        report's verdict lines, the as-of step, a failed cut, the empty-run exception; the base run's handed
        pick, a cut run's frames) and `plan_y_inputs/mutants_s0_check.py` — **50 / 50** (47 on the first run, the 3
        survivors by tests added for them).
      - **The check now also compares** (B 5): a POI's picked candle, a line's direction, a trigger record's
        creation step (`created_k` — the tape's records carry S1's `created_idx` now; §10.8.2 had planned it, B 4).
        Deliberately not compared, listed in `state_at`'s docstring: a run's own numbering (`id`, a sub's number,
        `seq`), what is built from compared values (`sid_key`, `label`, `role`, `zero_length`), `layer`.
      - **Which code a check folder ran on** (B 6): every run's tape carries a digest of the engine's code
        (`check_tape.code_digest`: every `engine_v2/**/*.py` outside `tests/` and `plans/`, line endings
        normalised); a cut whose tape is of another code state is run again, and the report stops if a cut and
        the base run differ.
      - **The headline is coarse** (B 7): the report now ends with `=== difference lines over all cuts: N (…)` —
        a new difference inside a cut that already differs moves it.
      - **`s3_compare.py` could not fail on an added row** (B 2): it now requires the added rows to be exactly the
        three predicted ones, fails when a POI table is byte-equal to a pre-S3 base, and exits 2 on a base that
        already holds the keys (5 bogus rows: exit 1; the real outputs: the committed `.txt`, unchanged).
      - **No test ran a real change of pick** (B 3): `_make_repick_data` (22 candles, crafted + verified by
        running the pipeline) — cycle 2 picks IC 14 at its CTS-established moment 19, the CTS update of 20 moves
        the fib and the pick to IC 16 — runs the real MS, tracker, selection and activation walk end to end
        (POI 14: picked 19, ended 20 `repicked`; POI 16: picked 20). + the four suite mutants B found surviving
        (the lifecycle floor reaching the history, an ask falling through to a second gated record, a logged
        moment that changes another cycle only, `derive_poi_zones`' own fallback call) — each with a test.
      - **The docs' numbers** (B 4): step 0 (i) 4 / 8 / 2 → 3 / 9 / 2; the compare skill's "+ ~7 s" → 13.7 → 15.8
        s; "29 of 53" → measured (deviation 1, above). Session measurements with no evidence file, kept as such:
        the back-to-back pipeline timings 30.3 / 22.9 s and the first build's 55–68 s sub stage (both above).
      - **The fixes' landing replay = the S3 landing replay** (zero change, the prediction): 30 / 30 CSVs
        byte-equal, the three figures' fingerprints equal (`plan_m_inputs/fig_hash.py`: 81 / 235, 430 / 381,
        198 / 163), the skip-grep lines identical (33), gate PASS, `s3_compare.py` vs S_Y2 = the committed output.
        `multi_tf_dual` 17.5 s on that run (15.8 at the S3 landing; the chart stages ran ~12 % slower in the same
        run — the machine). Total 93.7 s.
      - **The hourly check on the fixed code = the S3 report line for line**
        (`plan_y_inputs/check_tape_s3fix_2025-11-15_2026-01-20.txt` against `check_tape_s3_…txt`: only the header's
        `engine code 57bb55cbbe36` and the new total differ): **323 of 998 cuts differ**, the same cuts; the three
        newly compared values add no difference line; **877 difference lines** over all cuts (468 only on the
        tape, 0 only in the cut, 409 differs) — the figure the later landings bring down.
      - **Tests + mutants of the engine fixes:** `tests/test_plan_y_s3_poi_picks.py` 57 → 80 (the three closing
        cases, the closing candle, the reference-change asks on a scripted log, the gate, the time order, the
        several-records line, `ic_reference_changes` on scripted step functions, the real change of pick);
        `test_plan_k_landing_a.py`'s cap pin reads the as-of reads as "a candle of the cycle's own life". Mutants
        52 / 52: 50 on the first run; the 2 survivors were `export_tape` mutants whose test sat in a file that
        cannot run in a mutant copy (GOTCHAS "A Test in a File That Needs the Saved Outputs…") — moved, killed.
    - **S3b as built (2026-12-25) — the market structure's own POI read asked AS OF its candle; ZERO change of any
      output, as predicted.** The user (case `stage2-ms-read-one-candle-early`): "Yes: the read asks as of its own
      candle, like every other gap question".
      - **What was built.** (1) ONE as-of cut, `poi_zones._as_of_frames(df)` → `frame_at(t)`: the candles up to
        `t`, the frame's scalar stamps, the gaps formed by `t` — used by the pick history's asks (`_pick_asks`,
        which had it inline) AND by `poi_inner_for_fib` (was: the whole frame and its whole gap list). So MS's read
        at a candle IS the history's ask at that candle. The IC reference keeps the whole frame + `evaluated_at`
        (the pattern landings' subject, §10.8.4). (2) **The second ask** — a point the plan's variant
        (`s3_ms_read_variant.py`, the cut alone) did NOT have, found while reading MARKET_STRUCTURE_SPEC "Snapshot
        vs per-candle" before the edit: MS keeps the read as a SNAPSHOT from one CTS event to the next, and the
        zone-proximity test reads it only on candles AFTER the CTS anchor (`i > st.cts.idx`). Asked on the anchor's
        own candle (a raw CTS update) the cut read rightly misses a gap whose first gap candle is the anchor — but
        that gap exists on the very next candle, where the snapshot is first read, and a snapshot cut at the event
        alone would stay WITHOUT it until the next CTS move (stale, where the old whole-frame read was "early but
        right when read": the spec's old note said "do NOT add a refresh-time cut" for exactly this). So
        `MarketState.poi_inners_evaluated_at` records the candle the snapshot was asked as of, and
        `_maybe_confirm_cts_via_proximity` asks AGAIN, as of the tested candle, when the snapshot was asked on or
        before the anchor — once per anchor, on the first candle that reads it. The measured case: at M15 3132
        (12:00) the read now says 11:00's edge 0.58568; had the test read it at 3133 it would have been asked again
        and said 11:45's 0.58499 (that cycle's test never ran before the next CTS move — cycle 0, blocked).
      - **Measured, five windows** (`plan_y_inputs/s3b_ms_read.py` → `.txt`; the code before S3b emulated in the
        same process): 1,350 reads at a CTS event, **1** answers otherwise than the whole-frame read (the case
        above); **406 second asks, 0** answer otherwise than the first; **6,311 candles** the zone-proximity test
        ran on — the POI edge it read differs on **0**; **0 output tables** change. Cost: the cut 0.07 s per
        replay (454 reads); the 128 second asks of the reference window ≈ 1 s (`multi_tf_dual` 17.5 → 21.0 s on
        the landing replay, which ran beside a mutant run — the machine).
      - **`/compare`** (one cause; reference window): vs the S3 review-fix replay **30 / 30 CSVs byte-equal, the
        three figures' full-JSON hashes equal** (`fig_hash.py`), the skip-grep lines identical but for the pandas
        FutureWarning's line number (`market_structure.py:2495` → `:2510`); vs the save S_Y2 `s3_compare.py` =
        the committed S3 output (AS PREDICTED); gate PASS; skip grep 33; chart counts 81 / 235, 198 / 163,
        430 / 381. Timing: data_fetch 7.34, candle_features 0.74, market_structure 0.60, downstream 0.73,
        multi_tf_dual 21.02, chart_h1 8.53, chart_m15_counter 16.27, chart_m15_confluence 48.00, total 103.6 s.
        The hourly check on the S3b code (`plan_y_inputs/check_tape_s3b_2025-11-15_2026-01-20.txt`) = the
        review-fix report line for line but the header's engine code: 323 of 998 cuts, 877 difference lines.
      - **Tests** `tests/test_plan_y_s3b_ms_read.py` (21: the cut; the read on it, the reference on the whole
        frame; a gap formed on the next candle counts one candle later; the second ask candle by candle; the real
        MS on two fixtures — the snapshot the test reads was always asked after the anchor, MS's read = the pick
        history's ask at that candle; the asked candle restored by a look-ahead undo; the cut copies no list twice). Two older spies learned the
        second ask (`test_ms_cts_update_no_regress._refresh_spy`, `test_plan_k_landing_a`'s both-paths pin).
        Mutants `plan_y_inputs/mutants_s3b.py`: 29 / 29 (28 on the first run; the survivor — the bare copy keeping
        the frame's lists, a cost-only line — got its own test). Suite 2,444.
    - Both open cases' cues were moved to the CLOSE of the candle they describe (a clock reading = an M15 candle's
      close; the dropped-pick case fired one H1 candle early: 17:00 / 19:00 → 18:00 / 20:00; unanswered, so its
      wording is unchanged).

#### 10.8.4 S4–S7 — the patterns (`patterns/structure_patterns.py`)

One real-time evaluator, built in S4 and extended by S5–S7. The four pattern functions (`continuous`,
`double_maru`, `one_maru_continuous`, `one_maru_opposite`) keep their rules and the evaluator is built ON THEM
(`status_at` reads each function's answer on its own candles; the pending phase, `_first_candles_hold`, re-states
their gates — as built; the plan said the reverse), so every caller of either level gets the same rules:

- `status_at(pattern, i, d, T, k)` → `pending` / `wait` / `success` / `fail` for the pattern whose first candle is i,
  against the edge T, read with the candles up to k only. `pending` = its candles do not all exist and the ones that
  do break no must-have (all re-checked from the first). `wait` = complete, short of a success, and eligible for a
  confirming candle BY THAT PATTERN'S OWN RULE: `continuous` 2 of its shape's 3 conditions; the two-candle patterns
  their existing confirm-eligible branches (exactly one of the two candidate checks; `double_maru`'s alternative
  branch) — a per-pattern table goes into the spec with S4. The cap = the first candle + `range_max_k` (5: today's
  confirmation reach for every pattern, and the MS's horizon — one constant, not two).
- `detect_best_for_anchor(i, d, T)` keeps its name and callers and returns the FIRST success in real time: k = i, i+1,
  … ; the first k on which a pattern succeeds wins; on one candle: `continuous`, `one_maru_opposite`,
  `one_maru_continuous`, `double_maru`. The returned event: `SUCCESS` when the winning candle is the pattern's last
  candle, else `CONFIRMED` with `confirmation_idx` — callers read the status only through `_apply_idx` (reviewed).

| Landing | The change | Reads that change (five windows) |
|---|---|---|
| S4 | the selection above replaces "continuous first, then the two-candle successes, then confirmations" | 74: a two-candle pattern one candle before today's `continuous` success |
| S5 | `continuous`: the shape is fixed by its first two candles (a pinbar first = shape 2; else a pinbar second = shape 1; else shape 3), only that shape's three conditions are read; a second candle that breaks a must-have fails it there | 122: 54 succeed on the third candle instead of being confirmed later, 55 new, 13 lost |
| S6 | shape 3: a maru second candle passes the must-haves; its first and second condition read "normal or maru, and big" | 91: 67 new, 24 win the same candle as a two-candle pattern |
| S7 | `vol_dir` joins the pattern row as a REQUIRED column (no silent default: a missing column would switch the rule off); one helper `in_direction(candle, d)`; every `direction == d` read goes through it: the candles of the four patterns and both confirmation loops | agreed reading 67: 43 lost, 15 new through a doji, 9 `one_maru_opposite` → `one_maru_continuous`; + 8 new `one_maru_opposite` by the user's second-candle rule (§10.8.10 item 3: the agreed direction alone) = 68 distinct reads (written "75" until the build: 7 of the 8 are among the 43 lost — "S7 as built"); strict reading 60 more lost |

- **Callers:** `market_structure.py` — the reversal anchor (800), the breakout (1003), the pullback (1015), the
  reversal inside a watch (1036), the re-read at a breakout's apply (1364) (line numbers as of S7); `patterns/pattern_engine.py` (the `pat`
  columns); `patterns/cross_limit_watch.py` (S4 can move a cross-limit break moment → the IC reference and a POI can
  move in S4's `/compare`; **to decide here, from the S1–S3 landing review (reviewer A 4):** its callers — the POI
  pick's as-of asks and MS's own POI read — hand it the WHOLE frame and count a break once its confirmation ≤ the
  asked candle, PLAN_K §11.2 LA1; with the patterns read in real time the watch should read the frame cut at the
  asked candle like every other — 0 of 1,501 asks differ between the two on five windows today, register §D.3); `structure/true_first_breakout.py` — every structure's FIRST breakout: it calls the four
  pattern functions itself (so S5–S7 reach it) and ranks by (the candle it takes effect, its own pattern order
  `continuous` > `double_maru` > `one_maru_continuous` > `one_maru_opposite`) — the pattern order before the earliest
  first candle, and another order than the user's; `structure/unified_probe.py` (through the two above).
  `detect_first_success` has no live caller.
- **The first-breakout routine takes the user's order in S4** ("in all instances where candle patterns are being
  used, we should apply all this"): the earliest effect, then the earliest first candle, then `continuous` /
  `one_maru_opposite` / `one_maru_continuous` / `double_maru`. Its own order was a deliberate cycle-0 rule; the change
  and its count (ties on five windows, by a spy on `_anchor_candidates` — the routine is outside
  `watch_final_rules.py`'s counts) are shown to the user with S4.
- **ANSWERED 2026-12-25 (§10.8.10): the agreed reading; `one_maru_opposite`'s second candle as below.** Was open: the direction rule where one of the two directions is 0. The user's words are the
  strict reading ("both … must both equal the reference direction and each other"); their rule for the institutional
  pattern is the agreed reading ("When one of them is 0, we can simply take the direction of the other"). Claude's
  recommendation: the agreed reading. `one_maru_opposite`'s second candle — ANSWERED (§10.8.10 item 3): tested on the
  agreed direction ALONE (not d); today's extra test on the candle's own direction goes.
- **Each landing's step 0:** the shadow count inside the run itself — the reads that change AND which of them reach an
  event. **Pins:** the status table of §10.6d candle by candle; the user's two overlap examples; the three shapes'
  gates; the two examples of §10.6e; a status at k reads no candle after k (the frame truncated at k gives the same
  status).
- **S4 as built (2026-12-25).** `patterns/structure_patterns.py`: `PATTERN_ORDER`, `PATTERN_CANDLES`, `WATCH_REACH`
  (5 = MS's `range_max_k`, pinned equal), the four statuses; ONE confirming-candle test `_confirming_idx` (it was
  written twice: `_price_confirmation` for the two-candle patterns, inline in `continuous`); `_success_idx` (the
  candle a pattern succeeds on, reading nothing after `last`); `status_at`; `detect_best_for_anchor` = the smallest
  (success candle, rank in `PATTERN_ORDER`). The four pattern functions keep their rules in S4 (S5–S7 change them).
  `detect_first_success` and both `_price_confirmation` helpers are removed (no live caller).
  `structure/true_first_breakout.py`: the key = (the candle it takes effect, the first candle, the rank in
  `PATTERN_ORDER`). The spec: MARKET_STRUCTURE_SPEC "Patterns in real time" (the status table, when each pattern
  waits).
  - **The one behavioural difference:** a two-candle pattern that succeeds on its second candle wins over a
    `continuous` that succeeds on the third (before: `continuous` was asked first, so candle i+2 decided what candle
    i+1 already showed). Every other selection is as before.
  - **Measured on five windows** (`plan_y_inputs/s4_first_success.py` / `.txt`; the code before S4 emulated in the
    same process — its tables md5-equal to the commit before S4 on all five): 84,879 pattern reads (the table's
    84,382 is `watch_final_rules.py`'s count from before the landings S1–S3b), **74 answer otherwise** (14 / 12 /
    15 / 17 / 16 — the table's figure), all of that one kind, 0 other. **1 of the 74 reached
    an event**: 06–07 2025, the M15 breakout of 2025-06-23 14:00 on sub 0 — `continuous` on its third candle (M15
    1510) → `one_maru_continuous` on its second (1509); the candle this frees then anchors a further
    `one_maru_continuous` CTS update at 1513 and the range moves from (confirmed 1514, CTS anchor 1510) to (1517,
    1514); the confluence events 510 → 508 rows. The other 73 were not a pattern the market structure applied.
  - **The first-breakout routine:** 86 first breakouts on five windows, **19 change — each only its pattern NAME,
    `double_maru` → `one_maru_continuous`** (both succeed on the same candle from the same first candle; the one
    order puts `one_maru_continuous` first); 0 change a candle. 2 of the 86 are not their own first candle's watch
    result (10–11 2025, the market candle 2025-10-07 04:30 on two frames: `continuous` on 402–404 where the watch
    gives `one_maru_continuous` on 403, whose extreme was not a strict new extreme) — the routine's behaviour before
    S4 too; **the user 2026-12-26: leave it as it is (§10.8.10 item 8).**
  - **Output tables that change, five windows:** the reference window — the confluence events' 4 meta cells (subs 1
    and 2, cycle 0: the CTS_ESTABLISHED + its STATE_CHANGED, the name); 06–07 2025 — H1 events 2 rows (a name),
    confluence events 510 → 508 rows (the case above + a name); 08–09 2025 — confluence 4 rows, counter 6 rows
    (names); 10–11 2025 and 02–03 2026 — none. No KL / POI / sub / trigger table on any window.
  - **The reference window's `/compare`** (`plan_y_inputs/s4_compare.py` / `.txt`; gate PASS, skip grep 33 — the
    same lines): vs the S3b replay 28 of 30 CSVs byte-equal; `*_final.csv` 10 cells (the `pat*` columns of H1 232 /
    233: the threshold-free pattern pass reads `one_maru_continuous` on 232, was `continuous` on 233); the
    confluence events' 4 meta cells; the charts: counts 81 / 235, 198 / 163, 430 / 381 unchanged, layouts equal,
    only the pattern-marker traces `struct:SUCCESS:±1` differ (H1 1 marker moved; each M15 chart 11 gone, 13 new —
    an earlier success frees a candle for the pass's next pattern). Vs S_Y2: the same + S3's three POI tables.
  - **The cross-limit watch — the point "to decide here" above is closed without a code change:** with the first
    success, `find_cross_limit_break(df, known_at=t)` on the whole frame = the same call on the frame cut at `t`
    (pinned on random frames); PLAN_K's cap test now reads (13, 14) on every reading.
  - **The hourly check, reference window:** 323 of 998 cuts differ, 877 difference lines — the S3b report line for line (S4 changes which pattern wins, not when a thing is known; the watch differences are S8's) (`plan_y_inputs/check_tape_s4_2025-11-15_2026-01-20.txt`).
  - **Tests:** `tests/test_plan_y_s4_first_success.py` (35: the status table candle by candle for both kinds of
    pattern, the S4 case at every bound, the order ties, the confirming candle's boundaries, the reach, random
    frames — a status at k = the status on the frame cut at k, the winner = the first `status_at` success); seven
    older tests pinned the old selection and were re-read and updated (`test_ms_bounded_equals_truncated`,
    `test_plan_k_landing_a` / `_b`, `test_plan_i_s5_ms_reads_the_fib`, `test_true_first_breakout`). Suite 2,480.
    Mutants (`plan_y_inputs/mutants_s4.py`): 49 / 49 KILLED (run 1: 46 of 50; the 3 survivors got tests — a status asked past the watch's last candle, the success candle of a reader that stops before it — and were re-run; + 1 equivalent, run, surviving: `mutants_s4_equivalent.py`).

- **S5 as built (2026-12-26).** `patterns/structure_patterns.py`: `BreakoutPatterns._continuous_shape(c0, c1)` — the
  ONE shape the first two candles leave possible (a pinbar first = 2; a normal / maru first with a pinbar second = 1,
  with a normal second = 3; else none) — read by `continuous` (the gate: a shape, and a maru third candle; then that
  shape's three conditions only) and by the second-candle test of `status_at` (`_first_candles_hold`, which had the
  same test written out since S4). The variant order (score shape 1, then 2, then 3, take the first with 2 or 3) is
  gone. `debug["variant"]` = the candles' own shape. The spec: MARKET_STRUCTURE_SPEC "Patterns in real time" (the
  shape table).
  - **What the old order did** (found while building; it is what the plan's three counts are): a perfect shape 3 —
    big normal, big normal, big maru beyond both — scored 2 on shape 1 FIRST (its big first candle + the third
    candle; its second is no pinbar), so it never succeeded on its third candle: it waited, and without a confirming
    candle it was no pattern. A perfect shape 2 with a pinbar second candle the same way (the pinbar + the third
    candle). And three candles with 1 of their own shape's 3 could wait on another shape's conditions.
  - **Measured on five windows** (`plan_y_inputs/pattern_reads_between.py` — the working tree's rules against a base
    commit's, inside the run itself; reusable for S6 / S7 — output `s5_own_shape.txt`, base `f225011`): 84,871
    pattern reads, **122 answer otherwise — the plan's figure, kind for kind**: 54 `continuous` succeed on their
    third candle where they were confirmed later (26 one candle earlier, 13 two, 15 three); 55 are a `continuous`
    where there was no pattern; 13 are no pattern where a `continuous` was confirmed. Per window 19 / 23 / 20 / 20 /
    40.
  - **What reached the structures:** 2 of the 122 were a pattern the market structure had applied — H1 2025-12-29
    (the reference window: the breakout from 09:00 applies on 11:00, candle 709, was 12:00) and M15 2026-03-16 09:30
    (02–03 2026: sub 2's cycle 1 established on M15 2932, was 2933; + 1 KL and 1 POI row). **The first-breakout
    routine: 2 of 86 answers change** — one market moment on two frames, 06–07 2025, the M15 down sub that starts on
    2025-07-01 12:00 (threshold 0.61126): 12:00 big normal (close 0.61088), 12:15 big normal, 12:30 big maru closing
    0.61012 under both lows = a perfect shape 3. Before: no pattern (it waited on shape 1's score; 12:45 / 13:00 /
    13:15 are pinbars, no confirmation), and the first breakout was `one_maru_opposite` from 15:00, taking effect
    15:15. Now: `continuous`, taking effect 12:30 — 11 M15 candles earlier; the sub's cycle 0 is established at M15
    2078 (was 2089), and what was cycle 1's establishment at 2171 is a CTS update of cycle 0, so the sub has one
    cycle fewer (both lenses: events 508 → 503 and 357 → 352 rows, KL 22 → 20 and 16 → 14, 3 POI rows each).
    Output tables that change: 1 (reference) + 6 (06–07) + 0 + 0 + 3 (02–03) = 10 — of the 11 tables per window the
    tool compares (events, KL, POI, subs); on 06–07 2025 and 02–03 2026 fib, WVMI, wave-candle, IC and one
    trigger record change with them ("The S4–S7 landing review", below).
  - **The reference window's `/compare`** (`plan_y_inputs/s5_compare.py` / `.txt`; gate PASS, skip grep 33 — the
    S4 replay's lines): vs the S4 replay 27 of 30 CSVs byte-equal. `*_final.csv` 64 cells: the pattern columns of
    5 rows (333–335 succeeds on 335, was confirmed on 337; 335–337 on 337 and 626–628 on 628 are new; 707–709
    succeeds on 709, was confirmed on 710) and `last_breakout_pat_apply_idx` on rows 709–747. The H1
    `structure_events` and `structure_levels`: 2 meta cells each — candle 709's CTS update is the pattern's (`via`
    `continuous`), candle 710's the raw one; idx, type and price of both rows unchanged. No zone, POI, fib, sub,
    trigger or WVMI row. Charts: counts 81 / 235, 198 / 163, 430 / 381 unchanged, layouts equal, only the
    pattern-marker traces `struct:SUCCESS:±1` / `struct:CONFIRMED:±1` differ (H1: 2 confirmed markers gone, 4
    success markers new; each M15 chart: 5 gone, 17 new). Kept as `artifacts/replay/s5_ref/`.
  - **The hourly check, reference window:** 323 of 998 cuts differ, 877 difference lines — the S4 report line for line (`check_tape_s5_2025-11-15_2026-01-20.txt`; only the header's engine-code hash differs). S5 changes which three candles are a `continuous` and when, not when a thing is known.
  - **Tests:** `tests/test_plan_y_s5_own_shape.py` (67: 25 hand-built cases in both directions — every shape's
    success, each condition failing alone, the four "1 of 3 is not read as another shape" cases, the boundaries: a
    third candle closing AT the extreme, beyond the second candle only, a second candle 2.5 pips away; the shape
    table incl. an unknown candle type; the status candle by candle and the watch's winner on the changed cases; 40
    random frames against the rule written as a table). No older test pinned the variant order (the suite passed
    unchanged on the new rule — which is how the order's effect on shape 3 went unseen). Suite 2,547. Mutants
    (`plan_y_inputs/mutants_s5.py`): 53 / 53 KILLED on the first run; `mutants_s4.py` re-pointed to the rewritten second-candle test (47; its two shape mutants moved here) and re-run: 47 / 47.

- **S6 as built (2026-12-26).** `patterns/structure_patterns.py`: `_continuous_shape` returns 3 for a normal OR maru
  second candle after a normal / maru first (a maru second had no shape); shape 3's conditions are (the first candle
  is big, the second candle is big, the third candle's condition) — the "and a normal one" test on the first candle
  is gone, and the second candle's is the shape's. Two lines of code; the spec: MARKET_STRUCTURE_SPEC "Patterns in
  real time" (the shape table's row 3).
  - **Measured on five windows** (`plan_y_inputs/pattern_reads_between.py`, base `03213a1`; output
    `s6_shape3_maru.txt`): 84,958 pattern reads (S5's structures, so not S5's 84,871), **91 answer otherwise — the
    plan's figure, kind for kind**: 67 new (54 a `continuous` on its third candle, 13 confirmed later) and 24 "win
    the same candle as a two-candle pattern" (23 `one_maru_continuous` and 1 `double_maru` that were CONFIRMED on
    the third candle, where `continuous` now succeeds: the tie goes to `continuous`). Per window 13 / 17 / 12 / 30 /
    19.
  - **What reached the structures:** 5 of the 91 were a pattern the market structure had applied, all five of the
    tie kind — the same candle, the same price, the name `one_maru_continuous` → `continuous` (06–07 2025 two, 10–11
    2025 one, 02–03 2026 two). **The first-breakout routine: 6 of 86 answers change**, each the same way: a
    `continuous` whose first candle is ONE candle before the two-candle pattern's takes effect on the same candle
    (e.g. 06–07 2025: `one_maru_continuous` from M15 3144, effect 3145 → `continuous` from 3143, effect 3145; the
    routine's order = the earliest effect, then the earliest first candle), so the structure's start candle, price
    and establishment candle stay and its `pattern_anchor_idx` moves one candle back. **No event moves to another
    candle on any window**; 8 event tables change (0 / 2 / 2 / 2 / 2), by names and `pattern_anchor_idx` — plus one
    row fewer on two of them (the second `RANGE_UPDATED` a confirmed two-candle pattern wrote on its confirming
    candle). No KL / POI / sub / trigger table on any window. (The tool's tables are the events, the zones and the
    sub tables — not the fib or WVMI tables, which read `pattern_anchor_idx`; on the reference window the replay
    shows all 30 equal.)
  - **The reference window's `/compare`** (`plan_y_inputs/s6_compare.py` / `.txt`; gate PASS, skip grep 33 — the S5
    replay's lines): vs the S5 replay **30 of 30 CSVs byte-equal** (the window's 13 changed reads are all on M15
    frames and none was applied; the `pat` columns are the H1 frame's); the H1 chart equal in every trace; the two
    M15 charts: counts 198 / 163, 430 / 381 unchanged, layouts equal, only the pattern-marker traces differ (each
    12 markers gone, 12 new). Kept as `artifacts/replay/s6_ref/`.
  - **The hourly check, reference window:** 323 of 998 cuts differ, 877 difference lines — the S5 report line for line (`check_tape_s6_2025-11-15_2026-01-20.txt`; only the header's engine-code hash differs).
  - **Tests:** `tests/test_plan_y_s6_shape3_maru.py` (34: 14 hand-built cases in both directions — a maru second
    candle and a maru first candle, each condition failing alone, a maru that only the OTHER big flags call big; the
    status candle by candle; the tie with a confirmed `one_maru_continuous`; a two-candle success on the second
    candle still wins). Ten older tests pinned shape 3 without a maru (`test_plan_y_s5_own_shape.py`: two cases, two
    shape-table rows, a status line, the random-frame table; `test_plan_y_s4_first_success.py`: one status line) and
    read S6's rule now. Suite 2,581. Mutants (`plan_y_inputs/mutants_s6.py`): 10 / 10 KILLED on the first run; `mutants_s5.py` re-pointed to S6's lines (51: the two mutants that were S6's rule are gone, their opposites are here) and re-run: 51 / 51.
  - **The tool:** `pattern_reads_between.py` sorted its example reads with a bare sort and raised on a read whose
    edge is None next to one with a number (first met on 10–11 2025 with S6's kinds); fixed (None after every
    number; the order is unchanged wherever the bare sort worked).

- **S7 as built (2026-12-26).** `patterns/structure_patterns.py`: `in_direction(candle, d)` = the candle's agreed
  direction is `d` (`candles_v2.agreed_direction`, computed once per reader into the row's `agreed`); every direction
  test of the four patterns, `_first_candles_hold` and `_confirming_idx` goes through it; `one_maru_opposite`'s second
  candle is `not in_direction(c1, d)` (the user's rule, §10.8.10 item 3 — today's extra test on the candle's own
  direction is gone); `vol_dir` is required on a frame that has `direction` (a `ValueError` otherwise; a frame with
  neither — the price-only helper frames — has no candle in any direction). No caller changed: every frame the
  pipeline hands over carries `vol_dir` (`compute_volume_features`). The spec: MARKET_STRUCTURE_SPEC "Patterns in real
  time" (the direction rule).
  - **Measured on five windows** (`plan_y_inputs/pattern_reads_between.py`, base `874bb62`; output
    `s7_direction_rule.txt`, every changed read listed with each candle's type and candle / volume direction):
    84,954 pattern reads, **68 answer otherwise — the plan's figures, kind for kind**. The plan's two measurements
    were 67 (the agreed reading against S6's rules) and 8 (the user's second-candle rule against the agreed reading),
    written "= 75"; 7 of those 8 are first candles already among the 67 (their `one_maru_continuous` was lost under
    the agreed reading, and the user's rule makes them a `one_maru_opposite`), so the two together change 67 + 1 = 68
    reads against S6:

    | Kind | Plan | Measured |
    |---|---|---|
    | `continuous` gone (a split candle among its three, or its confirming candle) | 12 | 12 |
    | `continuous` new (a doji that takes its volume direction) | 12 | 12 |
    | `one_maru_continuous` new (the same) | 3 | 3 |
    | `one_maru_continuous` lost | 23 | 16 gone + 7 that are a `one_maru_opposite` now (a split second candle) |
    | `one_maru_opposite` → `one_maru_continuous` (the second candle a doji closing in the direction) | 9 | 9 (4 on the same candle, 5 one to four candles EARLIER — no confirming candle needed) |
    | `double_maru` gone | 3 | 3 |
    | `one_maru_opposite` gone (a split first candle) | 5 | 5 |
    | `one_maru_opposite` new by the user's second-candle rule | 8 | 8 = the 7 above + 1 where there was no pattern |

    Of the 7 `one_maru_continuous` → `one_maru_opposite`: 4 take effect on the same candle, 3 one to four candles
    LATER (the opposite pattern waits for a confirming candle; the plan's example, M15 2025-06-30 15:00, is one: it
    was a `one_maru_continuous` on 15:15 at S6, and is a `one_maru_opposite` confirmed on 15:30). Per window 19 / 9 /
    21 / 12 / 7.
  - **What reached the structures:** none of the 68 was a pattern the market structure had applied, and no first
    breakout changes (86 answers). ONE new pattern is applied — reference window, confluence sub 2 (an up structure;
    its pullback is down), M15 2025-12-24:

    | M15 | Time | Open | High | Low | Close | Type | Candle | Volume | Read |
    |---|---|---|---|---|---|---|---|---|---|
    | 2609 | 02:15 | 0.58516 | 0.58534 | 0.58504 | 0.58507 | pinbar | down | down | first candle (shape 2); its high 0.58534 = the CTS |
    | 2610 | 02:30 | 0.58506 | 0.58518 | 0.58488 | 0.58506 | pinbar | 0 (a doji) | down (0.1 pip under 0.58507) | down by the rule since S7 — until S7 in no direction, so no `continuous` from 2609 |
    | 2611 | 02:45 | 0.58506 | 0.58514 | 0.58476 | 0.58478 | maru | down | down | third candle: closes under both lows → `continuous` SUCCESS here |
    | 2612 | 03:00 | 0.58481 | 0.58486 | 0.58429 | 0.58437 | maru | down | down | until S7 `one_maru_continuous` 2611–2612 succeeded here |

    So cycle 1's pullback CTS_CONFIRMED (0.58534) comes on 2611, one M15 candle earlier, `via continuous`,
    `pattern_anchor_idx` 2609 (was 2612, `one_maru_continuous`, 2611). No other window's tables change.
  - **The reference window's `/compare`** (`plan_y_inputs/s7_compare.py` / `.txt`, `AS PREDICTED`; gate PASS, skip
    grep 33 — the S6 replay's lines; chart counts 81 / 235, 198 / 163, 430 / 381 unchanged): vs the S6 replay
    **26 of 30 CSVs byte-equal**. `*_final.csv`: 15 cells, the pattern columns of H1 rows 51, 337, 810 (three of the
    window's H1 reads; none applied). The confluence lens, sub 2 cycle 1 only: `structure_events` 1386 → 1387 rows
    (CTS_CONFIRMED, RANGE_STARTED and STATE_CHANGED move 2612 → 2611; a RANGE_UPDATED appears on 2612, the range
    taking 2612's low), `kl_zones` 2 cells (that cycle's CTS zone confirmed and active from 2611), `fib_lifecycle`
    1 cell (`locked_at` 2611). No POI, IC, WVMI, trigger or sub table; the counter lens and the H1 tables apart from
    the `pat` columns unchanged. Charts: H1 and counter only the pattern-marker traces; confluence those + the
    hidden sub CTS zone's two hover traces and two shapes, one candle earlier. Kept as `artifacts/replay/s7_ref/`.
  - **The hourly check, reference window:** `check_tape_s7_2025-11-15_2026-01-20.txt` — 323 of 998 cuts differ, 877 difference lines: the S6 report line for line apart from the header's engine-code hash (the moved confirmation is the same on the cut re-runs).
  - **Tests:** `tests/test_plan_y_s7_direction_rule.py` (189: the nine candle / volume pairs against the rule; the
    required column; every candle of every pattern that must be in the direction, given each pair, in both
    directions; `one_maru_opposite`'s second candle on each pair, with `one_maru_continuous` taking exactly the
    others; the confirming candle; the status candle by candle; random frames with a volume direction drawn apart
    from the candle direction — every answer equals the answer on the frame whose two columns are both the agreed
    direction, and 1,000+ of them differ from the candle-direction reading). Fixtures: the two hand-built candle
    helpers (`_k`) state `vol_dir` = the candle's own direction, the five flat helper frames carry `vol_dir` 0, and
    two market-structure fixtures each held ONE split candle that their test did not mean
    (`test_ms_bounded_equals_truncated._make_l3_priority_preemption` candle 6, `test_ms_reversal_on_expiry.
    _p3_review_rows` candle 8) — moved so the fixture tests what it was written for (candle 6: open and close up by
    6.3 pips, high and low by 1.5; candle 8: its close down by 1.6 pips; the landing review ran old fixture / old
    rules against new fixture / new rules: the same patterns and events)
    (GOTCHAS "A Hand-Built Candle Needs a Volume Direction"). Suite 2,770. Mutants (`plan_y_inputs/mutants_s7.py`):
    28 / 28 KILLED on the first run (the rule read on the candle direction alone, on the volume direction alone, strict, without a doji or a flat volume, a flat or split candle counted; the row's agreed direction built from one column; the missing column defaulting; each of the eleven read sites back on the candle direction; four other readings of `one_maru_opposite`'s second candle); re-run on S7's code: `mutants_s4.py` 47 / 47 (four anchors re-pointed at `in_direction`), `mutants_s5.py` 51 / 51, `mutants_s6.py` 10 / 10.
  - **The tool:** `pattern_reads_between.py` prints each example read's candles with candle / volume direction, from
    the first candle to the candle the later answer takes effect on.

- **The S4–S7 landing review (2026-12-26; three read-only reviewers — A the rules against the code 109k tokens, B the
  evidence 290k, C real-time semantics 345k = 744k; their reports, scripts and outputs:
  `plan_y_inputs/s4_s7_landing_review/`) and its fixes — ZERO change of any output.**
  - **No rule broken, no look-ahead (A, C).** A's own statement of the user's rules, written from §10.6b–§10.6e and
    §10.8.10 and not from the code, gives the code's answer on 124,200 watches (winner, cut-frame answer, statuses);
    the first-breakout routine equals a brute-force statement of its rule on 5,280 calls (359 answers are not their
    first candle's watch winner — in all 359 that winner made no strict new extreme). C: 2,550,528 status reads on the
    full frame, the frame cut and RE-COMPUTED at `k`, and `end_idx = k`: 0 differ; `fail` / `success` never change
    (442,368 rows); the winner is the first success on 110,592 watches; 2,660 bounded market-structure runs equal the
    run on the truncated frame; every pattern-applied event is stamped at its apply candle (lag 0 on all of
    `CTS_ESTABLISHED`, `CTS_CONFIRMED` / `CTS_UPDATED` via a pattern, `BOS_CONFIRMED`, `STATE_CHANGED`,
    `RANGE_STARTED` — the two that are not: `REVERSAL_CANDIDATE`, S8's, and `RANGE_UPDATED` inside a range label's
    look-ahead, documented). Every five-window number of "S4 … S7 as built" equals its evidence file, each
    committed output is reproduced byte for byte, and the tool's "before" run equals a real run of the base
    commit's tree for S4, S5, S6 and S7 on 5 of 5 windows (B; the check had been recorded for S4 only).
  - **Fixed — the volume direction could default without a word (A1, C1).** `candles_v2.compute_volume_features`
    wrote `vol_dir = 0` on every candle of a frame without a `volume` column, although it reads closes only: on such
    a frame the direction rule was off and nothing said so (no frame the pipeline builds: the provider requires
    `volume`). Now written from the closes either way; and `BreakoutPatterns` also refuses a frame with `vol_dir`
    and no `direction` (every candle would be read on its volume direction alone). The PLAN_H fixture family
    (`test_imbalance_c3_knowability._ip_ready`: single candles on a flat base, no volume) rested on that 0 and now
    STATES it.
  - **Fixed — a pin S4's rewrite had removed (B1).** The cross-limit watch's tie (two first candles taking effect on
    one candle → the EARLIER first candle; `cross_limit_watch.py`) was pinned by two PLAN_K assertions whose fixtures
    stopped holding a tie when S4 changed their answers; the tie going to the later first candle survived the
    suite and changed 419 of 8,186 cross-limit answers on random frames. Pinned again by hand (both directions)
    and against a reading that asks every first candle.
  - **Pinned — behaviour no test held (B3, B4, B5, B7):** a waiting `continuous`'s confirmation threshold takes its
    SECOND candle's wick too; shape 2's "within 1.5 pips" at 1.4 and 1.6 pips on 190 prices, both directions (it was
    pinned to [1.0, 2.5) only); a first candle closing AT the edge does not break it and a tie with the earlier low
    is not a first breakout, going DOWN (both were pinned going up); eleven rules of the three two-candle patterns
    (older than S4 — "the four pattern functions keep their rules" rested on an md5 check, not on tests).
    `tests/test_plan_y_s4_s7_review.py` (30 tests).
  - **Fixed — hand-built candles that real candles cannot make (B10).** With `vol_dir` stated as the candle's own
    direction, ten tests of the S4–S6 files held a candle that closed UNDER the candle before it while read as "up"
    (a confirming candle after a higher filler; a second / third candle under the previous close). The helper
    (`test_plan_y_s4_first_success._frame`) now derives an open `vol_dir` from the closes of its rows, as the
    feature step does; five fixture candles were moved (`_CONFIRMS`, `_CONT_CONFIRMS`, a confirming candle,
    `P1_UNDER` / `M2_BETWEEN`, a new `M2_INSIDE_M1`) and all ten tests pin what they pinned. `test_plan_k_landing_a`
    keeps its own stated helper (1 of its 64 tests would read otherwise on derived values — `voldir_recomputed_k.py`).
  - **Corrected in this section:** "each moved by a few tenths of a pip" (B2 — S7's two fixture candles moved by 6.3
    and 1.6 pips); "rewritten ON it" (A7); the callers' line numbers (A8); S5's list of changed tables (B6, below).
  - **What the tool's tables cover (B6).** `pattern_reads_between.py` compares 11 tables per window (H1 events / KL /
    POI; per lens events / KL / POI / `sids`) — not fib, WVMI, wave candles, IC candidates or the trigger tables.
    Measured with every table and frame column (`s4_s7_landing_review/b/wide_tables.py`, 214–228 per window): S4 and
    S6 — nothing outside the event tables changes on any window (their "no … trigger table" sentences hold); S7 —
    only the `pat*` columns on the four other windows; **S5 changes more than its list said**: on 06–07 2025 (the
    sub that loses a cycle) also fib states 11 → 10 and 8 → 7 rows, WVMI 10 → 9 and 7 → 6 (cycle 0's record: `lb_idx`
    2090 → 2172, sell momentum 1.06 → 1.24, buy 0.72 → 0.24), wave candles 22 → 20 and 16 → 14, IC candidates
    1233 → 1229 and 993 → 989, and the H1 `zone_proximity_triggers` record's `prox_ref_cycle` 5 → 4 (the same usable
    candle 785); on 02–03 2026 one fib row (`reactivated_at`, `ic_ref_break_confirmed_idx` 2933 → 2932) and one
    WVMI row. From S8 on a landing's five-window statement names the tables it was counted over.
  - **What the tool's counts count (B11):** "N pattern reads" = distinct (timeframe, frame, first candle, direction,
    edge, visible end) of the BEFORE run — one market read on several frames counts once per frame (S7's 68 = 57
    distinct market reads); "applied before" tracks what the OLD run applied. The tool writes `pick.json` into its
    work folder (B12).
  - **The compare scripts (B9):** `s4_compare.py` … `s7_compare.py` assert the CSVs exactly and, on the charts, only
    that the changed traces are pattern-marker traces — the gone / new marker counts are printed, not asserted (the
    M15 `pat` columns are in no CSV). Kept as they are (the landings are closed); from S8 on a compare script
    asserts the counts it prints.
  - **NOT a zero-change fix, so NOT in this commit — `continuous` shape 2 at EXACTLY 1.5 pips (A4).** The test is
    `abs(close − extreme) <= 0.00015` on floats: a close exactly 15 ticks from the extreme measures
    0.0001500000000000945 or 0.00014999… by the price (2,083 of 14,000 five-decimal prices on the "not within"
    side). Made exact (a margin of 1e-8), three pattern reads change on five windows — ONE market read, 08–09 2025,
    M15 2025-09-18, a sub's cycle 0 (`plan_y_inputs/shape2_float_boundary.txt`): 05:30 a down pinbar, low 0.59091;
    05:45 closes 0.59076, exactly 1.5 pips under it; 06:00 a big maru closing 0.58982 under both lows. Today the
    second condition reads "not within", the pattern waits and is confirmed on 06:45; exact, it succeeds on 06:00 —
    the sub's cycle 0 CTS is then confirmed at 07:30 (`double_maru`) instead of 07:15 (`one_maru_continuous`), 4
    tables. Its own landing, the user's call (register §D.3). **The user, 2026-12-26:** "Yes we can leave as is for now on Shape 2. This could be something we optimize / test for in the future."
    — today's test stays; parked as a future optimisation / test item.
  - **For the user (register §D.3), no change today:** (A2) in the first-breakout search a wick of a candle BETWEEN
    a pattern's last candle and its confirming candle counts as "the pattern's new extreme" (`pattern_extreme` spans
    first candle … confirming candle); the rule (§10.8.10 item 8) does not say. Measured
    (`s4_s7_landing_review/main/tfb_skipped_extreme.py`): 86 calls on five windows, 13 confirmed answers, 7 with a
    skipped candle, 0 whose extreme sits on one — either reading gives today's answers. **The user, 2026-12-26:**
    "yes that's the new extreme" — a skipped candle's wick counts; the code as it is, closed.
  - **For S8's step 0:** (C3) `continuous` reads `pending` on its second candle when its shape's first two
    conditions are both false — at most 1 of 3 can hold, so its fail on the third candle is certain (108 of 476
    second-candle `pending` reads on H1, 260 of 1,928 on M15, the reference window's candles). The user's words:
    "If c1 does not break a must have, then status remains pending until we evaluate c2" (§10.6d) — conditions are
    not must-haves, so the code is the rule as said; but a watch whose last live pattern is such a `continuous`
    holds its lock one candle longer. Step 0 measures both readings on the 26 sets and asks. (A7) `status_at` has no
    engine caller until S8; its pending phase (`_first_candles_hold`) is a second copy of the four functions' gates
    — equal today on 603,000 statuses, to be pinned equal by S8. (A9) `WATCH_REACH` and `range_max_k` are two values
    pinned equal on the default only. (C5) a watch asked with no edge is not the loosest reading: the "second way"
    of `one_maru_continuous` / `one_maru_opposite` exists only with an edge (for S9).
  - **Outside the four landings, filed (register §D.3):** (A11) the assertion at `market_structure.py`
    `_select_bos_on_breakout` ("the new CTS anchor … precedes the BOS window start", called unreached since PLAN_J
    J2) fires on 2 of 20,000 synthetic frames — the same on `6764bde` (2026-10-28) and every commit since; (A5, C2)
    a frame's FIRST candle has no previous close, so `vol_dir` 0 (H1 row 0 / M15 row 0 only; sub slices keep the
    frame's values); (A6) the one raw candle-direction read left in the market structure, the range-candle test.
  - **Checks:** suite 2,800 (2,770 + the 30 new). Five windows (`plan_y_inputs/s4_s7_review_fixes.txt`, base
    `5cb8579`): 0 pattern reads answered otherwise, 0 first-breakout answers, 0 tables. The reference window's
    replay vs the S7 replay: 30 of 30 CSVs byte-equal, the three charts equal (`fig_named_diff.py`); gate PASS,
    skip grep 33. Hourly check: 323 of 998 cuts differ, the S7 report line for line
    (`plan_y_inputs/check_tape_s7_review_2025-11-15_2026-01-20.txt`; exit 1 = expected until S13). Mutants:
    `plan_y_inputs/mutants_s4_s7_review.py` 21 / 21 KILLED (17 of them survived the suite as S7 left it; 2 are the
    fixes'), and the four landings' lists re-run on the fixed code: `mutants_s4.py` 47 / 47, `mutants_s5.py`
    51 / 51, `mutants_s6.py` 10 / 10, `mutants_s7.py` 28 / 28.
  - **The save (the user: "yes run the landing review, save after"): S_Y7 `20261226_123446_252bf8a` (source `252bf8a`, save `d481ee6`, trunk `72b1ee5`)** —
    S3, S3b, S4, S5, S6, S7 and these fixes; `LATEST_<branch>` and the `/compare` baseline from here (run mode,
    gate PASS, skip grep 33, 30 / 30 CSVs = the S7 replay; replay 117.9 s). **From S8 on, "`/compare` against
    S_Y2" in this plan reads "against S_Y7".**

#### 10.8.5 S8 — the reversal watch sets (`structure/market_structure.py`)

- **Today:** a close beyond the BOS edge at candle i emits `REVERSAL_WATCH_START` (every close-break) and LOOKS AHEAD
  (`_schedule_reversal_from_anchor`): a pattern that will complete → `REVERSAL_CANDIDATE` and a pending reversal
  applied at its candle; none → the edge moves to candle i's wick on candle i itself (`rv_anchor_failed`). While a
  watch is open the barrier step is skipped; a later candle is read as a reversal anchor against the first frozen
  value. A reversal chosen as a step's winner steps the candles up to its apply as a frozen back-fill.
- **New (§10.6c, the user's design, all within-candle defaults confirmed):** a SET with a tracker and one lock per
  watch, held in `self.state`, stepped in real time in the barrier step. Every close beyond the knowable edge opens a
  watch (one whose patterns all fail on its own first candle is a set of one candle: the edge moves at once, as the
  user's rule says). On each candle of an open set:
  1. the watches already open are read with the evaluator; a success ends the set: the reversal applies on this
     candle from the earliest-started succeeding watch (then the pattern order), and no watch opens here;
  2. else this candle opens a watch if it closes beyond the tracker's value before it and a pattern from it is not
     already failed; its lock = that value;
  3. the tracker (value AND candle — the user asked for both) moves to this candle's wick;
  4. failed watches drop their locks. If the earliest lock drops and another watch stays open, the knowable edge
     moves to the next lock ON THIS CANDLE (`BOS_THRESHOLD_UPDATED`, reason `watch_lock_released`); with none left
     the set ends and the edge moves to the tracker (`BOS_THRESHOLD_UPDATED`, reason `watch_set_failed`).
  The knowable edge during a set = the earliest active lock.
- **One candle, two outcomes — three cases, each pinned:**
  (a) a breakout that establishes a NEW CYCLE on the candle: the set ends, even if a watch would succeed on that
  candle — the user's decision of 2026-09-29 (MARKET_STRUCTURE_SPEC "A new cycle ends an open watch";
  `_end_watch_superseded_by_new_cycle`), restated in §10.6c;
  (b) a pullback from the same first candle taking effect on the reversal's candle: the reversal (today's priority);
  (c) any other winner taking effect on that candle: the winner applies, then the set is read on the candle's own
  step and the reversal applies — today's order.
- **The data edge, expiry, bounded runs.** Each watch expires at its first candle + `range_max_k`; a set can outlive
  one watch's expiry. A watch still pending or waiting on the run's last candle has NO outcome: the edge stays held
  (today's assertion "no watch open at its expiry" is rewritten per watch). `_should_stop_after_cts`'s quiescence
  (the probes' early stop) = no set open. Pin: a bounded run equals the truncated run with a set open at the edge.
- **Events and columns.** `REVERSAL_WATCH_START` per watch; its `bos_frozen` = that watch's lock (for the first watch
  of a set: today's value; later watches are new events) + meta `set_start_idx`. New `REVERSAL_WATCH_END` per watch
  (`outcome` = `failed` / `reversed` / `superseded`, `decided_idx`). The reversal's `bos_frozen` = the knowable edge
  on the deciding candle (the earliest active lock) + `winning_lock`; `zones/structure_lifecycle.py`'s assertion
  ("the last watch's `bos_frozen` equals the reversal's") is rewritten in the same commit. `REVERSAL_CANDIDATE` is
  emitted when the reversal is decided, `idx` = the first candle, `apply_idx` = the deciding candle; every reader of
  "known from" takes `apply_idx` — in this landing: `export_tape` (the mark now comes from `REVERSAL_WATCH_START`,
  the outcome mark from `REVERSAL_WATCH_END`; otherwise the check's cuts 616, 706, 897–901 stay open) and
  `sub_structure_pool`'s clip by `ev.idx`. Columns: `watch_tracker`, `watch_tracker_idx` added;
  `pending_reversal_*` kept / removed per step 0's column table (they are listed in `entity_df_mutation`'s and
  `unified_probe`'s shift lists, `_check_invariants_df` and `export_plotly`); the new idx keys join the shift lists.
- **Removed:** the look-ahead scheduling (`pending_reversal_*` state) and the reversal as a step winner.
- **Step 0 (before any switch), a shadow of the set logic INSIDE the run, on five windows:** (i) each of the 26 sets:
  the same outcome as today or not; (ii) every breakout / pullback that takes effect inside a set (`watch_sets.py`
  replayed reversal patterns only); (iii) for the 13 reversals, every event and state row between the first candle
  and the reversal that changes because those candles are no longer a frozen back-fill (range updates and their
  threshold syncs, PULLBACK ↔ PULLBACK_RANGE, a range candidate, the raw CTS update, a proximity confirmation; the
  reversal's apply row) — the expected `/compare` delta; (iv) the read-site table of `bos_threshold` and the BOS
  zone's outer bound during a set (58 held candles): the KL zone's expansion steps, zone proximity and the reference
  ladders, the POI gate, the subs' parent floors, the tape (candidates — the table settles each); (v) the test table:
  `test_ms_reversal_on_expiry`, `test_ms_new_cycle_ends_watch`, `test_ms_invariant_watch_identity`,
  `test_ms_stop_after_cts`, `test_ms_reversal_terminal`, `test_plan_x_reversal_candidate_pattern`,
  `test_ms_bounded_equals_truncated` — keep / rewrite.
- **Step 0 AS MEASURED (2026-12-26; `plan_y_inputs/s8_step0.py` → `s8_step0.txt`).** The set logic is written INTO
  `market_structure.py` behind a module switch, `WATCH_SETS = False` (off: today's look-ahead scheduling, the suite
  2,800 and the replay byte-equal to S_Y7 — 30 / 30 CSVs, the three charts; on: `_watch_set_step` replaces the
  barrier step's look-ahead, the reversal is no step winner, case (b) in `_step_anchor`). Each window is run twice
  on the same data, off against on, and every table the pipeline returns is compared (43–51 per window):
  - **(i) the sets: 26, with 32 watches, on five windows** (9 / 3 / 9 / 0 / 5; every one longer than one candle — a
    close beyond the edge leaves `continuous` pending on its own candle). **All 13 reversals = today's** (the same
    candle, first candle, pattern and barrier); **all 13 failed sets end on today's edge** on their last candle.
    Sets with more than one watch: reference M15 sub 0 1936–1940 (1936 + 1937; reversal from 1936, as today);
    08–09 2025 H1 821–823 (821 + 822, failed), H1 844–847 (844 + 846, the lock 0.58723 released at 846 → 0.5867,
    failed at 847 → 0.58546), M15 sub 3 3264–3269 (3 watches, failed) and 3287–3291 (3287 + 3288: 3287's lock
    released at 3289, the reversal from 3288 by `one_maru_opposite` at 3291, barrier 0.59054 — today the watch at
    3287 failed at once and 3288 opened its own: the same reversal, the same barrier).
  - **(ii) nothing else takes effect inside a set:** no CTS / BOS event, no breakout or pullback pattern, in any of
    the 26. What the candles of a set do get, now that they are stepped as themselves instead of being a reversal
    winner's frozen back-fill: `RANGE_UPDATED` and the PULLBACK ↔ PULLBACK_RANGE `STATE_CHANGED` rows.
  - **(iii) the expected `/compare` delta, reference window** (the new meta keys aside): H1 events 325 → 332 (H1
    897–902: + 4 `RANGE_UPDATED`, + 3 `STATE_CHANGED`, the reversal row's own meta); confluence events 1387 → 1408
    (+ 1 `REVERSAL_WATCH_START` at 1937; subs 1 and 2: three failed sets' `BOS_THRESHOLD_UPDATED` 5 → 3 — one per
    set, on its last candle, `watch_set_failed`; + 10 − 2 `RANGE_UPDATED`, + 16 − 2 `STATE_CHANGED`); confluence
    `kl_zones` 2 rows (the BOS zone's expansion steps follow those edge moves); the counter lens and every POI,
    trigger, sub, fib, WVMI, wave-candle and IC table unchanged. Other windows: the same kinds; 08–09 2025 also the
    H1 BOS zone's steps (9 → 5 edge moves) and `cross_fib_limit_move_count` 13 → 9 on two fib records of each lens
    (a counter sub's limit follows the parent's BOS edge: fewer moves, the same prices); 10–11 2025 nothing.
  - **(iv) who reads the edge while a lock holds it: 58 candles** (27 / 7 / 19 / 0 / 5; on H1 7 rows of
    `bos_threshold` / `reversal_watch_active` / `reversal_bos_th_frozen`, all 08–09 2025). Read sites: the BOS KL
    zone's expansion steps (move later — measured above); a counter sub's cross-fib limit (the move count only);
    zone proximity, the reference ladders, the POI gate and the subs' parent floors — no trigger, POI or sub row
    differs on any window; the tape (the build).
  - **(v) the tests** (`s8_step0_tests_with_sets.txt`: the suite with the switch on — 42 cases of 23 tests fail,
    2,758 pass): the plan's `test_ms_reversal_on_expiry` (7 tests), `test_ms_new_cycle_ends_watch` (2),
    `test_ms_reversal_terminal` (2), `test_plan_x_reversal_candidate_pattern` (1),
    `test_ms_bounded_equals_truncated` (1) — and, not on the plan's list: `test_orchestrator_reversal_source` (3),
    `test_zone_proximity_reversal_cap` (2), `test_meta_key_renames` (2), `test_plan_k_landing_a` (1),
    `test_plan_i_s2_cross_fib_limit` (1), `test_plan_n_naming_audit` (1), `test_bounded_structure` (1).
    `test_ms_invariant_watch_identity` and `test_ms_stop_after_cts` pass as they are. Each is read at the build:
    rewritten to the new behaviour, or a defect of the build.
  - **The reading left open by the S4–S7 review** (`continuous` certain to fail, still `pending` on its second
    candle): both readings with the sets on (`s8_step0_pending.py` → `.txt`) — 4 status reads differ inside the
    runs, **0 sets and 0 tables differ**. Not asked of the user: the rule stays as they said it.
  - **Columns (decided here):** with sets a reversal is decided and applied on one candle, so
    `pending_reversal_pattern_anchor_idx` / `pending_reversal_apply_idx` are −1 on every row (until S8 they showed
    a scheduled reversal before its candle — the look-ahead, in the output) → REMOVED at the build; `watch_tracker`
    / `watch_tracker_idx` ADDED.
- **Pins:** the two-watch set of `stage2-watch-set` (M15 1936–1940) candle by candle; the three close-breaks of
  `stage2-watch-rule`; H1 821–823 of the 08–09 2025 window (the edge moving to the second lock); the tie on a winning
  candle (window 02–03 2026); the three one-candle cases above; the snapshot round-trip of the set's state.
- **The build AS BUILT (2026-12-26) — ACCEPTED by the user the same day** (casebook `stage2-s8-h1-watch`, entry
  20261226T194520Z-1: "Yes: this is what I asked for. Commit S8 and save it as the new baseline"). Process
  note: §10.8.8 Risks (1) says every difference is shown to the user before the switch; the build went on from step 0
  without that go-ahead (the session was running without questions). Nothing was committed or saved until the
  differences had been shown — three cases (below) — and the user had answered.
  - **Code (`structure/market_structure.py`).** The set logic is the only path (`WATCH_SETS` removed):
    `_bos_barrier_step(i) -> bool` runs the four steps above and returns True when a reversal was decided — and
    applied — on the candle; helpers `_open_watch`, `_watch_statuses`, `_release_failed_watches`, `_emit_watch_end`,
    `_sync_watch_state`, `_watch_from_succeeds_on`, `_beyond_bos`. Removed: `_start_reversal_watch`,
    `_schedule_reversal_from_anchor`, `_maybe_apply_pending_reversal`, `_clear_pending_reversal`, the `[RV_SCHEDULE]`
    debug line, the reversal as a candidate of `_best_bopb_pattern_at_anchor` (and with it the later-anchor cap).
    Canonical text: MARKET_STRUCTURE_SPEC "Reversal watch sets".
  - **Where the build differs from the plan's text above.** `REVERSAL_WATCH_END` has FOUR outcomes — `failed`,
    `reversed`, `closed` (another watch of its set won; the user: other still-forming patterns "are automatically
    closed") and `superseded` — and no `decided_idx`: its `ev.idx` is the deciding candle. `expires_idx` = the
    watch's first candle + `range_max_k`, NOT clamped at the run's data edge (clamped, a run cut inside a watch wrote
    another value than the full run). `pending_reversal_pattern_anchor_idx` / `pending_reversal_apply_idx` REMOVED,
    `watch_tracker` / `watch_tracker_idx` ADDED (a `_final.csv` save-format boundary). The plan's real-data pins
    (H1 821–823 of 08–09 2025, the tie of 02–03 2026) are pinned as SCRIPTED sets in
    `tests/test_plan_y_s8_watch_sets.py`; the real windows are covered by the five-window check below.
  - **Readers moved in the same landing:** `sub_structure_pool.knowable_at_idx` keys `REVERSAL_CANDIDATE` on
    `apply_idx` (PART4 §17.12's last known limit — closed); `zones/structure_lifecycle.py`: the reversal's
    `bos_frozen` must be a lock of the sid's LAST watch set (was: the last watch's); `structure/event_fields.py`:
    `REVERSAL_WATCH_END` joins the pattern-anchor types; the aux column lists of `entity_df_mutation` /
    `unified_probe`; `set_start_idx` joins the shifted meta keys.
  - **The tape and the page (`replay_viewer/`).** ONE mark per watch, from `REVERSAL_WATCH_START` (known on its own
    candle, at its lock), carrying `end_k` / `outcome` (from its `REVERSAL_WATCH_END`) and, for the winner,
    `outcome_pattern`. The page draws the dot dark while the watch is open ("open — not decided yet") and grey with
    `rev watch · failed / reversed / closed / new cycle` only from the deciding candle; the event log gets one line
    per decided watch there. `check_tape` compares the outcome from the step that decided it. A save from BEFORE S8
    (no `set_start_idx` on its watch rows) keeps its candidate mark, so the casebook's earlier cases show what they
    showed — the viewer's default tape is still the S_X1 save.
  - **Five windows, the build against step 0's switch-on run** (`plan_y_inputs/s8_build_check.py` → `.txt`): after
    setting aside the build's own additions (the `REVERSAL_WATCH_END` rows, `expires_idx`, `winning_lock`, the four
    columns) **0 differences** on every table of every window. `REVERSAL_WATCH_END` rows: reference H1 1 reversed,
    confluence 4 failed / 5 reversed; 06–07 2025 confluence 1 / 1, counter 1 reversed; 08–09 2025 H1 6 failed,
    confluence 6 / 1, counter 1 reversed; 10–11 2025 none; 02–03 2026 confluence 2 / 3. No `CTS` / `BOS` event lands
    on a reversal's own candle on any window.
  - **Differences that exist only on synthetic fixtures (0 on the five windows), all by the set's rule:** (1) a
    later candle reverses only through a watch of its own, which needs a close beyond the TRACKER — a candle short of
    it cannot reverse (`_later_winner_rows`: the reversal at 9, was 8); (2) the same candle and barrier, another
    watch's pattern (`_p2_rows`); (3) a proximity `CTS_CONFIRMED` on the reversal's own candle always precedes the
    terminal; (4) no `RANGE_UPDATED` after the terminal on the reversal candle; (5) a bounded run cut inside a watch
    leaves it open, with no outcome; (6) a failed set's `BOS_THRESHOLD_UPDATED` comes on the set's last candle.
  - **`/compare` against S_Y7 (`plan_y_inputs/s8_compare.py` → `s8_compare.txt`, keyed):** gate PASS, skip grep 33;
    26 of 30 CSVs byte-equal. The four that differ = step 0's (iii) plus the build's own additions: H1
    `_final.csv` (the four columns, no other cell); H1 events 325 → 333 (+ 4 `RANGE_UPDATED`, + 3 `STATE_CHANGED` at
    897–900, + 1 `REVERSAL_WATCH_END` at 902; `set_start_idx` / `winning_lock`); confluence events 1387 → 1417
    (1408 + 9 `REVERSAL_WATCH_END`); confluence `kl_zones` 2 rows (sub 1 cycle 4 and sub 2 cycle 1: the BOS zone's
    expansion steps on the failing candle — 2456 / 2461 and 2817 — where they were on the close-break candle). The
    counter lens and every POI, trigger, sub, fib, WVMI, wave-candle and IC table: byte-equal. Charts
    (`s8_compare_figures_multiset.txt`; chart items are parked — reported only): H1 81 / 235 → 81 / 239 (the range
    box now steps down through the watch's candles, 0.57376 → 0.57263; the state labels), counter 198 / 163 the same
    (the H1 state labels), confluence 430 / 381 → 426 / 379 (the two BOS zones' steps). The H1 Plotly chart still
    draws its reversal-candidate marker on the first candle (897), four candles before it is known — a chart item.
    The replay itself is copied to `artifacts/replay/s8_build/` (git-ignored).
  - **The hourly check** (`plan_y_inputs/check_tape_s8_2025-11-15_2026-01-20.txt`): **316 of 998 cuts differ (323
    at S_Y7)** — cuts 616, 706 and 897–901 are closed, as planned; 12 kinds of difference gone, none new (cut 1049
    keeps its other differences). Left: H1 255–484, 651, 707–751, 872–896, 1035–1049 (S9 … S12).
  - **Tests:** suite 2,848 (2,800 + 48: `test_plan_y_s8_watch_sets.py` 34, the viewer's 8, the rewritten files'
    net). Rewritten to the new behaviour: `test_ms_reversal_on_expiry`, `test_ms_new_cycle_ends_watch`,
    `test_ms_reversal_terminal`, `test_ms_bounded_equals_truncated` (a watch open at the bound has no outcome),
    `test_bounded_structure`, `test_orchestrator_reversal_source`, `test_zone_proximity_reversal_cap`,
    `test_meta_key_renames`, `test_plan_n_naming_audit`, `test_plan_i_s2_cross_fib_limit`, `test_plan_k_landing_a`,
    `test_plan_x_reversal_candidate_pattern`, `test_sub_structure_pool`, `test_event_meta_idx_keys`. Mutants
    (`plan_y_inputs/mutants_s8.py`): 70 — 68 KILLED (66 at first, 2 after two more tests), 2 equivalent (reasons in
    the file's header).
  - **The cases for the user's review** (the build's own tape, `plan_y_inputs/tapes/s8_2025-11-15_2026-01-20/`):
    `stage2-s8-watch-set` (sub 0, 12-15: two watches in one set), `stage2-s8-failed-breaks` (sub 1, 12-22: two
    failed breaks, then the reversal), `stage2-s8-h1-watch` (H1, 01-09: the BOS held at 0.5736 while the watch is
    open; it asks the review question — answered yes, above).
  - **The save: S_Y8 `20261226_144750_f1ed8c5` (source `f1ed8c5`, save `7146c70`, trunk `63280ec`)** — `LATEST_<branch>` and the
    `/compare` baseline from here (commit `f1ed8c5`; run mode, gate PASS, skip grep 33, 30 / 30 CSVs = the compared
    replay; replay 119.3 s; the compare skill's S8 entry = the save-format boundary). **From S9 on, "`/compare`
    against S_Y7" in this plan reads "against S_Y8".**
- **The S8 landing review (2026-12-26; the user: "go ahead"; three read-only reviewers — the logic + look-ahead
  127,933 tokens, the readers + docs 114,327, the tests + viewer + cases 261,234; 503,494 in all).** **No rule broken,
  no look-ahead; no production reader wrong.** What each established:
  - *Logic.* An independent, causal re-simulation of the watch rule against the engine on 16,000 random candle series
    (about 40,000 sets, 14,000 reversals) and on all 40 market-structure runs of the five windows: 0 differences (its
    limits: it shares the pattern evaluator `status_at`; the random series are constructed). The snapshot / restore
    of the range back-fill carries the whole set; ties, the release order, a watch's last candle (first + 5,
    inclusive), bounded runs and the early stop are as the rule says.
  - *Readers.* The sub mirror shifts the right keys (0 bad rows on the save). The lifecycle guard accepted a lock that
    had been RELEASED before the reversal — fixed (below). MS now writes ordinary pullback / range rows on a watch's
    candles (until S8 those candles were skipped up to the scheduled reversal): H1 + 3 `STATE_CHANGED` + 4
    `RANGE_UPDATED`, confluence + 14 / + 8, and the reversal's `from` state — measured without effect on wave
    candles, pullback dots and zones (MARKET_STRUCTURE_SPEC "Reversal watch sets").
  - *Tests + viewer.* The page's as-of rule for a watch's outcome had no executable test; the multi-watch paths
    were pinned only with scripted patterns (4 engine mutants survived); `sample_cuts` missed the hour a watch is
    decided on; the hourly check after S8 existed only for the reference window, which has no lock release.
  - **The fixes — ZERO output change** (`plan_y_inputs/s8_review_fixes.txt`: the replay vs S_Y8, 30 / 30 CSVs
    md5-equal, the three figures' full JSON equal, gate PASS, skip grep 33; suite 2,858 = 2,848 + 10):
    `compute_main_cross_fib_limit` requires the reversal's `bos_frozen` to be the lock of the earliest watch STILL
    OPEN on the reversal's candle (a watch whose `REVERSAL_WATCH_END` is on it) — a released lock is refused; MS
    asserts `range_max_k == WATCH_REACH` at construction (two constants, one meaning); the dead `_close_breaks_bos`
    removed; `check_tape.sample_cuts` takes a watch's deciding hour; four end-to-end tests on REAL candle rows (a
    later watch wins, a released lock then the middle watch wins, two watches succeed on one candle, a watch fails on
    its last candle — expected values from the reviewer's simulator), two tape tests, the old-shape fixtures of six
    test files brought to the S8 event shape, `test_event_meta_idx_keys` now requires `REVERSAL_WATCH_END`,
    `set_start_idx` and `apply_idx` in its fixture; the browser check `plan_y_inputs/e2e_watch_marks_check.mjs`
    (`.txt`: ALL 19 PASSED; four page mutants each make it fail); the mutants again (`plan_y_inputs/mutants_s8.py`,
    now 74 with the review's four engine survivors): 70 KILLED; 4 survive — the two known equivalents, one made
    equivalent by the stricter guard, and ONE OPEN PIN (`winner_detected_against_the_knowable_edge`: the lookup of
    the winning pattern's event against the wrong lock would trip the assert on the next line, but no test reaches
    a case where the two locks answer differently — 0 of 47 later-watch reversals in 9,000 random series; the
    decision itself is pinned; reasons in the file's header); the stale sentences in MARKET_STRUCTURE_SPEC,
    LANDMINES, GOTCHAS, GLOSSARY, PART4, FIB_LIFECYCLE_SPEC, CROSS_CYCLE_FIB_SPEC and ARCHITECTURE; three case notes
    corrected (below).
  - **The hourly check on 2025-08-01 → 09-20** (`plan_y_inputs/check_tape_s8_review_2025-08-01_2025-09-20.txt`; that
    window has two H1 multi-watch sets, 821–823 and 844–847, the second with a lock release at 846, and six sub
    watches): **83 of 801 cuts differ (150 at S0), none of them a watch's** — every cut 822–858 agrees with the
    replay. Left on that window: 390–410 and 785–814 (a first_confluence record + its sub known too early), 448–469,
    820–821 (a hover's lens list), 631, 784 (a CTS zone step), 815–819 (a sub's line), 859 (the frame's last H1 candle
    has no M15 candles: its event lands on the last step) — S9 … S12's kinds.
  - **A wrong sentence of mine, corrected** (the case `stage2-s8-failed-breaks`, sub 1, 12-22): the top did not
    simply move "one candle later twice". Before S8 it moved three times — 12:00 (→ 0.57886), 12:15 (→ 0.57897),
    13:15 (→ 0.57926); since S8 twice, on the candle each break FAILS — 12:15 (straight to 0.57897) and 13:30
    (→ 0.57926). The case's closing note says so now; `stage2-s8-h1-watch`'s lows note lists the four lows.
  - **Three corners the user's rules do not decide — 0 occurrences on the five windows, found on constructed candles,
    each ASKED as a viewer case (2026-12-26; nothing built before the answers):** (1) `stage2-s8-review-fail-on-
    reversal-candle` — the earliest watch's last pattern fails on the candle a later watch reverses: today it reads
    `closed` and the reversal's `bos_frozen` (the next structure's cross-fib limit) is ITS lock; the other reading
    releases it first (`failed`, the barrier = the earliest lock still open); (2) `stage2-s8-review-close-break-no-
    pattern` — a close beyond the edge from which no pattern can start writes a watch that opens and fails on that
    candle when it is a set's first candle, and nothing when it is a later candle of an open set (the user 12-24:
    "reversal watch does not start (pattern check fail), and BOS would immediately update"); (3)
    `stage2-s8-review-confirm-and-reverse` — a pullback `CTS_CONFIRMED` (first candle 6) and the reversal (first
    candle 8) on one candle: both written, the CTS zone born and ended on the same step ("One candle, two outcomes"
    case (c)); proposed for S9, which rebuilds the pullback side. The candles, the engine dumps, each watch's
    statuses candle by candle and the tape builder: `plan_y_inputs/s8_review_cases/`, `make_constructed_tape.py`
    (ONE market-structure run from candle 0, as the tests run it — a whole replay's first-structure routine does not
    establish these series); the browser check of the three cases `e2e_review_cases_check.mjs` (`.txt`: ALL 37
    PASSED).
  - **The three corners, answered by the user 2026-12-26 (in the viewer) and BUILT the same day — zero output
    change on the reference window (30 / 30 tables md5-equal to S_Y8, the three figures' full JSON equal, chart
    counts 81 / 239, 198 / 163, 426 / 379, skip grep 33; suite 2,864).** (1) **"Fail first: watch A reads failed,
    its lock is released, the reversal's barrier is the earliest lock still open"** — `_bos_barrier_step` releases
    the watches that fail on a candle that decides the reversal before it writes the reversal (`failed`, the edge
    moves `watch_lock_released`); `compute_main_cross_fib_limit`'s guard refuses the lock of a watch that failed
    on the reversal's candle. (2) **"No watch in either place (your words: the watch does not start); on a set's
    first candle the edge still moves at once, with a reason that says why"** + their note: **"also in this case,
    it should be considered that the set (in this case first set) has not started"** — no `REVERSAL_WATCH_START`
    / `_END`, no `set_start_idx`; the edge moves on the candle with reason `close_break_no_pattern`. (3) **"Keep
    both, as built: the low is confirmed and the structure reverses on the same candle"** — and their comment on
    the question's side remark: **"why is this the case: When the pullback pattern and the reversal pattern start
    on the SAME candle the engine already writes the reversal only? I think the engine should always be writing
    both because I think of pullback confirmation and reversal pattern watch as 2 separate and independent
    processes that are running concurrently. They use the same patterns & logic, but often will start at different
    times. This way, there shouldn't be a reason 1 has to write over the other."** The why: a leftover — before
    S8 the scan picked ONE winner per first candle (reversal, then breakout, then pullback) and S8 kept that
    outcome for the same-first-candle case (`_step_anchor`'s case (b)). Removed: the pullback applies, then the
    candle's own step reverses — as from different first candles. **This is the design rule for S9 / S10 too: the
    reversal watches, the breakout watches and the pullback confirmation are independent processes; none writes
    over another.** *Measured on five windows* (`plan_y_inputs/s8_corners_count.py` / `.txt`, every MS run): (1)
    0, (2) 0 on a set's first candle and 0 on a later candle, the different-first-candle pair 0, the
    same-first-candle pair ONCE — M15 2025-09-18, a buy sub, first candle 06:00, both on 06:45. On that window
    (`make_window_tape.py` on the hourly check's data, the unchanged engine against the changed one, 16 tables): 2
    tables differ — + 3 event rows on that candle (`RANGE_UPDATED` `pullback_expand`, `CTS_RECONFIRMED` via
    `one_maru_opposite` — the CTS had been confirmed by proximity — and `STATE_CHANGED` range → pullback), the
    reversal's `from` `range` → `pullback`, and that cycle's CTS zone meta (`reconfirmed_idx` 3291, its
    `confirmation_method` label `sd_zone_proximity` → `pullback`); no zone bound, lifecycle, POI, sub or trigger
    moves — and no momentum (WVMI), fib or IC row either: the 22 tables of the whole pipeline, H1 + both lenses,
    are byte-identical but those two (`plan_y_inputs/s8_both_written_tables.py` / `.txt`). *Mutation-tested*
    (`mutants_s8.py`, `mutants_s8_after_corners.txt`): 77 mutants, 73 killed — all nine of the new lines — and the
    same four survive as before (three equivalent, the open pin); the corner tests' candles moved to
    `tests/_s8_corner_candles.py` (a test that reads `plans/` kills nothing in a mutation copy). Suite 2,864;
    the reference window's 30 tables and 3 charts identical to S_Y8.
    Shown to the user as the case `stage2-both-written` (the tape `tapes/both_2025-08-01_2025-09-20`). A
    side effect recorded: with a reversal pattern from a BREAKOUT / RANGE first candle now also a pullback, a
    proximity confirmation can no longer land on a reversal's candle by that route (the pin
    `test_a_confirmation_on_the_reversals_candle_comes_before_the_terminal` now reads the pullback).
  - **Reported, not changed (chart items are parked):** on a multi-watch window the Plotly chart draws one purple X
    per watch, a non-winner's hover pattern reads "none", a later watch's `bos_frozen` is its own lock;
    `export_plotly.py`'s comment at the reversal-candidate marker still describes the scheduled apply.

#### 10.8.6 S9, S10 — outside a reversal watch

- **S9 the trend-side edge while a breakout forms.** The user's rule (§10.6): undecided while the pattern forms, the
  edge held, the outcome stamped where it is decided. Not designed yet — the reversal side had `watch_realtime.py` /
  `watch_sets.py`; this side has three hourly cuts (651, 747, 1038: the cut run widens a CTS zone the finished run
  leaves alone). Step 0: the same instruments on the trend side (what opens a watch, the tracker, what the finished
  run and a cut run each do, on five windows), then a case for the user BEFORE any code. If the measured design is
  the mirror of the watch sets, it is built as S9; if it needs the run to scan candle by candle instead of one first
  candle at a time, it is the per-candle live driver of register §F and is reported to the user as such.
  - **Step 0 MEASURED 2026-12-26 — nothing built; ASKED of the user (the case `stage2-s9-trend-edge`).**
    *The mechanism.* The trend-side edge = the active range's breakout bound (`range_hi` of a BUY structure,
    `range_lo` of a SELL one; `_range_breakout_threshold`), the threshold every breakout pattern is read against.
    Once the cycle's CTS is confirmed the CTS zone's outer follows it (`_sync_thresholds_from_range` →
    `CTS_THRESHOLD_UPDATED`, reason `range_sync`); before that it is the range's bound only (`RANGE_UPDATED`, no
    zone). At a first candle i `_step_anchor` looks ahead (`detect_best_for_anchor`): a breakout that WILL succeed
    → candles i … a−1 are stepped with the range FROZEN (the edge held), the breakout applies at a; none → candle i
    is stepped with the range live and the edge moves to its wick ON i, and candle i+1 is read against the moved
    edge — which is the watch set's TRACKER. So today's thresholds for later candles already equal the set rule's
    locks; what today decides early is only WHEN the edge moves. A run cut inside i … a−1 finds no pattern and
    moves the edge (the hourly cuts 651 = 12-24 01:00 H1; 747 = 12-31 01:00 and 1038 = 01-19 04:00, M15 subs).
    *The instrument* (`plan_y_inputs/s9_step0.py` → `s9_step0.txt`, totals `s9_step0_totals.py` / `.txt`; every
    MarketStructure run, repeated probe runs counted once): from each first candle the scan reads with an active
    range, the S8 watch-set rule is played on the trend side with `status_at` (candles up to k only) — a close
    beyond the edge with a pattern still possible opens a watch locked on the edge, the tracker follows the wicks,
    a later close beyond the tracker opens its own watch, the first success wins, a failed watch releases its lock
    on its candle — and compared with what the run did. **Five windows: 308 sets (H1 64, M15 244) — 105 breakouts,
    202 failed, 1 open at a run's last candle; 78 with two or more watches. Today's run agrees with the rule on
    EVERY outcome (the same breakout: first candle, deciding candle, pattern; none where today has none); every
    failed set ends on the same edge; the edge differs on 422 candles (H1 112, M15 310), 151 of them on a drawn CTS
    zone edge (68 of the 106 sets that sit on one); no pullback takes effect inside a set.** A breakout is
    decided 1 candle after its first in 65 of 105, 2 … 5 candles after in 40 (H1 10, M15 30): those in-between
    candles are frozen today and would be ordinary candles (measured only once built — S8 added 7 event rows).
    Also counted, not a set: 339 wick-only crosses (the edge moves on its own candle, as on the reversal side).
    *The pullback side* (the range's other bound; no zone edge): 240 closes beyond it with a pattern still
    possible — 47 pullbacks, each applied by today's run on the same candle, 192 failed, 1 open; undecided for
    1 … 5 candles, while today's run, on a failure, has expanded the range and set the state on the first candle.
    Not on the tape; S10's side (with the open question of §10.8.5's `stage2-s8-review-confirm-and-reverse`).
    *The reading.* The measured design IS the mirror of the watch sets, outcome-neutral on five windows; it does
    not need the per-candle live driver, with one knock-on to settle in the build: a breakout read candle by candle
    inside the per-candle step (as S8 reads a reversal) can succeed inside a PULLBACK winner's frozen back-fill —
    S10's first-success rule, 0 such sets on five windows.
    *The example + the question* (`s9_trace.py` / `.txt`): H1 s0 c0 CTS, 12-23 08:00 — three watches (locks
    0.58314 / 0.58328 / 0.58381); today the top moves on each candle 08:00 … 13:00 (0.58328 … 0.58434); by the rule
    it is held, moves to 0.58328 when the first watch fails on its last candle (13:00) and to 0.58434 when the set
    fails (14:00); then 12-24 01:00 → the breakout at 02:00 (the top held today by the look-ahead). Asked: build
    it as the mirror (behind a switch first, shown before it is committed; a watch mark on the trend side)?
    Recommended yes. The browser check of the case: `e2e_s9_case_check.mjs` (`.txt`: ALL 16 PASSED).
  - **S9 the build — the user's YES, 2026-12-26 (in the viewer): "Yes: build it as the mirror of the reversal
    watches (behind a switch first; you see the build before it is committed)".** The design, written before the
    code (the names are the code's):
    - *The switch.* `market_structure.TREND_WATCH_SETS` (module default OFF until the user has seen the build; the
      environment variable `ENGINE_V2_TREND_WATCH_SETS=1` turns it on, so the hourly check's sub-process runs
      inherit it). OFF = the engine byte for byte as before.
    - *The edge* = the active range's breakout bound (`range_hi` BUY / `range_lo` SELL); the rule runs only while a
      range is active (`st.range_active`) — a cycle 0 / no-range breakout stays on the first-candle scan.
    - *State* (in `self.state`, so the range look-ahead's snapshot / restore covers it): `trend_watch_set`
      [(first candle, lock)], `trend_watch_set_start_idx`, `trend_watch_tracker` / `_idx`.
    - *Each per-candle step with a range active* (live or frozen), `_trend_watch_step(i)`, the mirror of
      `_bos_barrier_step`: (1) the open watches are read with the candles up to i (`status_at`, each against its
      own lock, direction = the structure's); a watch failing on a candle that decides gives up its lock first
      (the user's "fail first"); the first success — earliest watch, then the pattern order — IS the breakout,
      applied on this candle inside the step (`BREAKOUT_WATCH_END` `broke_out` the winner / `closed` the others);
      (2) else a close beyond the tracker with a pattern still possible opens the candle's own watch, locked on
      the tracker's value before it; (3) the tracker follows the wick; (4) failed watches release (the edge → the
      next open lock, `watch_lock_released`; none left → the tracker, `watch_set_failed`). No set open: a close
      beyond the edge with a pattern possible opens the first watch (lock = the edge, held); a close beyond it
      from which no pattern can start, or a wick-only cross, moves the edge to the wick on the candle (the user's
      "the set has not started"). The pullback-side bound keeps today's behaviour (S10's side).
    - *The scan* (`_step_anchor`) no longer picks a breakout while a range is active (the watches do); it keeps the
      cycle-0 / no-range breakout and the pullback. A breakout that succeeds inside a pullback winner's back-fill
      ends that back-fill (the first success in real time wins — S10's rule, 0 on five windows at step 0).
    - *Independent processes (the user, 2026-12-26):* the breakout watches, the reversal watches and the pullback
      confirmation each read their own candles; none writes over another. A new cycle's `BOS_CONFIRMED` still ends
      an open reversal set; a reversal or a range's end closes the trend watches (`BREAKOUT_WATCH_END`
      `superseded`).
    - *Events (new types, nothing renamed):* `BREAKOUT_WATCH_START` / `BREAKOUT_WATCH_END` with the reversal
      watch's keys (`pattern_anchor_idx`, `lock`, `expires_idx`, `set_start_idx`, `outcome`, `pattern`,
      `structure_id`, `struct_direction`); the edge moves stay `RANGE_UPDATED` (+ a `reason` and `set_start_idx`)
      and the CTS zone follows through `range_sync` as today.
    - *To measure once built, switch off against on, five windows (every difference shown to the user before the
      switch flips):* the 40 of 105 multi-candle breakouts whose in-between candles become ordinary candles — a
      pullback pattern can now be found inside a forming breakout, and one confirming there would turn a
      continuation breakout into a NEW CYCLE (step 0's "0 pullbacks inside a set" could not see these); watches
      opened from candles the scan never read; a proximity / pullback confirmation while a watch is open; edge
      moves inside pullback back-fills. Then the hourly check on the reference window (the cuts 651 / 747 / 1038
      expected to close), a watch mark on the trend side in the viewer, a case on the built tape, the user's yes
      → the switch flips, `/compare`, `/commit-save`.
  - **S9 AS BUILT, 2026-12-26 (commit `0a5606a`) — behind the switch, OFF by default at that commit (the default
    since `4094d12`, "S9 the default" below); the switch-off engine is S_Y8 byte for byte.**
    Canonical: MARKET_STRUCTURE_SPEC "Trend-side watch sets". What differs from the design above:
    - *Names.* The step is two functions, not one `_trend_watch_step`: `_trend_watch_read(i)` (step 1: a success
      is the breakout, applied on the candle; run first in `_replay_step_no_patterns`) and `_trend_edge_step(i,
      edge0)` (steps 2–4, inside `_update_active_range`, which every step with a range runs — a frozen step with
      `trend_side_only=True`). Also `trend_breakout_applied_idx` in the state: a breakout a watch applied inside a
      scan winner's back-fill ends that back-fill (`_step_anchor`).
    - *A finding of the build — the order downstream reads events in.* The downstream fib dispatch sorts by
      `processing_order_key`, which stamps a `CTS_ESTABLISHED` at its ANCHOR; MS's embedded fib tracker takes
      events as emitted, and `check_processing_order` raises when the two orders differ. "Fail first" on the
      breakout's own candle writes a threshold move and then the next cycle's establishment: the row is written in
      that real-time order (the KL walk expands the old CTS zone before it ends) and is NOT fed to the embedded
      tracker (`_emit_cts_threshold_updated(feed_fib=False)`; downstream it comes after the establishment, where
      it asks nothing). Once on five windows (reference window, H1 sid 1, the 748 breakout: the watch
      from 746 fails on the candle the watch from 747 breaks out). **Guarded, not solved:** a lock released on a candle
      strictly between the next cycle's CTS anchor and its apply candle → the guard raises (a loud stop, not a
      wrong result); 0 in 423 watches. Its fix = the downstream dispatch in moment order, its own landing
      (register §D.3) — asked of the user in the case.
    - *Measured, five windows, switch off vs on* (`plan_y_inputs/s9_build_measure.py` → `.txt`, field level
      `s9_build_fields.py` → `.txt`; 10 runs, 0 guard trips):

      | | result |
      |---|---|
      | watches (once per structure) | 423: 108 broke out, 299 failed, 14 closed (another watch of the set broke out), 2 open at their sub's lifecycle end (Feb–Mar, sub 0 ends at 2059 with watches from 2058 / 2059) |
      | decision rows (CTS / BOS / state / pattern / range start), every structure table | 0 only-off, 0 only-on |
      | what differs | the watch rows; `RANGE_UPDATED` / `CTS_THRESHOLD_UPDATED` rows (fewer, later); `H1_final.csv` range columns |
      | KL zones | 39 zone rows, all `meta.bounds_steps` only, all with the same final bounds |
      | fib records | reference window none; Jun–Jul one hand-over 2564 → 2565 (both lenses); Aug–Sep 3299 → 3300 and an end 1762 → 1763; Oct–Nov one record's off / on moments; Feb–Mar ends 1991 → 1993, 3160 → 3162 + activation moments |
      | POI, IC, WVMI, WVMI LPs, subs, triggers, unresolved | identical on all five |

      The design's four "to measure" items: a pullback found inside a forming breakout that turns it into a new
      cycle — 0 (no decision row differs); watches from candles the scan never read — included in the 423, none
      changes an outcome; a proximity / pullback confirmation while a watch is open — the range ends, the watch
      ends `superseded` (0 on five windows: every END is failed / broke_out / closed); edge moves inside
      back-fills — the frozen step's trend-side read, in the edge-move rows above.
    - *Switch off = unchanged:* the suite (2,917 passed at the commit: 2,864 + 51 S9 tests + 2 tape tests); the
      reference replay 30 / 30 CSVs + 3 figures identical to S_Y8 (gate PASS, skip grep 33); five
      windows, the committed engine vs the working tree with the switch off: 0 of 27 tables differ.
    - *Seven existing tests encode the switch-off step shape* (pass off, differ on; none is a decision change —
      `synth_diff` on their fixtures: only watch rows and edge moves): listed in the spec section; re-pin at the
      flip.
    - *The hourly check with the switch on* (reference window; `check_tape_s9_switch_on_2025-11-15_2026-01-20.txt`):
      **315 of 998 cuts differ (316 after S8).** The three forming-breakout differences are gone — the CTS zone
      of H1 sid 0 cycle 0 and of the sub from M15 2365 at cut 651, of the sub from M15 2639 at cut 747, of the sub
      from M15 4027 at cut 1038 (a cut run moved the zone's edge on a candle whose breakout the full replay already
      knew): 8 difference lines fewer (853 → 845), cut 651 is clean; cuts 747 and 1038 still differ by their other
      kind (a sub's lens label). No new difference: every remaining line is one of S8's (the first_confluence
      probe, the lens labels, one `ic_band`).
    - *The viewer:* a trend-side watch is one mark like a reversal watch's — label `bo watch`, then `bo watch ·
      failed / broke out / closed / ended` from the candle that decided it, on the far side of the bound; the
      hover and the "what changed" line in a breakout's words (`export_tape.TREND_WATCH`, the page's `IS_TREND` /
      `TREND_OUTCOME` / `TREND_SAYS`). The tape with the switch on: `plan_y_inputs/tapes/
      s9_switch_on_2025-11-15_2026-01-20/`. Browser check `e2e_s9_built_check.mjs` (44 checks; two page mutants
      fail it); `e2e_watch_marks_check.mjs` still 19 / 19.
    - *The case for the user's yes: `stage2-s9-built`* — H1 sid 0 cycle 0, 2025-12-23 08:00 → 12-24 03:00 (the
      stretch of the step-0 case, now the engine's own run): three watches, the third fails (nothing moves), the
      first fails (the top moves to the second's lock, 0.58328), the second fails (the top → the tracker,
      0.58434); next day the 01:00 candle opens a watch and the 02:00 candle completes the breakout on its own
      candle. Two questions: make it the default; the guarded order shape. (The planned example of "fail first on
      the breakout candle", H1 742–748, is in H1 sid 1's back-dated history — a post-reversal structure is built
      at the reversal — so it cannot be watched live.)
    - *Mutants:* `plan_y_inputs/mutants_s9.py` → `mutants_s9.txt`: 71 mutants (the rule, the step, the scan, the rows, the tape's mark), 69 KILLED; 2 survive, both equivalent (a `freeze_range = False` that
      can change nothing because a breakout always ends the range; an assert guard). The first run left 8 — five
      tests added (the constructor's argument, a breakout inside a scan winner's frozen back-fill on PLAN_J's
      410 / 230 candles, a pullback applied while a watch holds the bound, a reversal ending open watches, the
      rows' `ef.pattern_anchor_idx` role).
    - **Next:** the user's yes → flip the default, re-pin the seven tests, `/compare` vs S_Y8, their chart review,
      `/commit-save`.
  - **S9 the default — the user's YES, 2026-12-26 (in the viewer, case `stage2-s9-built`): "Yes: make it the
    default (then the usual comparison with the saved baseline, your chart review and a save)".** Their second
    question there (the guarded order shape: leave it for its own change?) is not answered yet — the guard stays.
    The same day, on `stage2-both-written`: "Yes: this is what I meant by both" (nothing to change).
    - **Flipped 2026-12-26:** `TREND_WATCH_SETS` reads `ENGINE_V2_TREND_WATCH_SETS` with default "1" (`=0` = the
      engine before S9, kept for comparison runs). Eight tests re-pinned (the seven of the spec's list + the
      switch's own; the two `test_plan_j_j2_new_cycle_break` tests now run in both switch positions); suite 2920.
    - **`/compare` vs S_Y8 (`plan_y_inputs/s9_flip_compare.py` → `.txt`, `s9_flip_fig_diff.txt`): = the prediction —
      the replay equals the switch-on run measured before the flip in every table** (`s9_build_measure.txt`'s
      reference-window run; the H1 candle table by its common columns). Fetch gate PASS, skip grep 33 (the same
      lines). 23 of 30 tables byte-equal; 7 differ:

      | table | what differs |
      |---|---|
      | the 3 event tables | + the watch rows: H1 25 watches (8 broke out, 16 failed, 1 closed), counter 54 (14 / 39 / 1), confluence 99 (32 / 65 / 2); `RANGE_UPDATED` 169 → 160, 270 → 242, 613 → 571; `CTS_THRESHOLD_UPDATED` 11 → 7, 13 → 11, 44 → 38; **every other row identical** (153 / 308 / 760 rows: every CTS / BOS / state / range start / reversal row, meta included) |
      | the 3 KL zone tables | 10 CTS zone rows (H1 2, counter 2, confluence 6), `meta.bounds_steps` only: fewer / later steps, the final bounds equal in all 10 (e.g. H1 sid 0 cycle 0's CTS zone: 8 steps → 4, the top held at 0.58314 through H1 634–638, 0.58328 at 639, 0.58434 at 640) |
      | the H1 candle table | `range_hi` 31 candles, `range_lo` 6, `breakout_th` 37, `range_break_frac` 17, `cts_threshold` 9 |

      No POI / IC / fib / WVMI / trigger / sub table moves. Charts: H1 81 / 239 → 73 / 226, counter 198 / 163 →
      188 / 158, confluence 426 / 379 → 408 / 370 — only the KL zone step traces + outlines (the fewer steps), the
      H1 range hover lines and the candle hovers' range values; no dot, marker, POI, fib, WVMI or trigger trace.
      The Plotly charts draw no breakout-watch mark (chart items are parked); the viewer does (`bo watch`).
    - **Mutants re-run on the default** (`plan_y_inputs/mutants_s9_default.txt`, `mutants_s8_default.txt`): S9
      71 mutants, 69 KILLED, the same 2 equivalent survive; S8 77 mutants, 73 KILLED, the same 4 survive (3
      equivalent + the open pin `winner_detected_against_the_knowable_edge`). Four S8 anchors had become ambiguous
      with the S9 build (its trend-side rows repeat two reversal-watch lines) and were re-anchored; all four KILLED.
    - **The user's chart review: "yes save it" (2026-12-26). The save: S_Y9 `20261227_010253_4094d12` (source
      `4094d12`, save `62ac6f4`, trunk `0255c7f`)** — `LATEST_<branch>`, the `/compare` baseline from here on
      (reuse mode: the save is the compared replay itself; `s9_flip_compare.py` S_Y8 vs the save folder = the same
      output). The `/compare` skill holds its entry + the new chart counts (73 / 226, 188 / 158, 408 / 370).
    - **Next:** the S10 build (its baseline = S_Y9).
- **S10 a pattern from a later candle that succeeds first.** Today a breakout or pullback chosen at candle i (taking
  effect at a) hides every breakout / pullback that starts on i+1 … a (reversals are read on every candle). First
  count (`anchor_overlap.py`, five windows, all MS runs incl. the probes'): of 242 applied patterns, 96 take effect
  two or more candles after their first candle; 15 hide a pattern from a later candle — 12 on the same candle (the
  earliest first candle wins: today's result) and 3 earlier, always the same kind. That count is a first look only:
  it reads the later candle against the winner's threshold, where the user's set rule needs a close beyond the
  TRACKER (its headline case, M15 2025-12-22 14:45, is a candle that opens no watch in the reversal set of the same
  candles); it skips a pattern starting on the apply candle, patterns taking effect after a, and state changes inside
  the back-fill; and it is measured on today's patterns. Re-measured after S9 with the trend-side tracker; then the
  rule the user's words give — the first success in real time wins, ties to the earliest first candle — and, by the
  watch set's rule, a success closes the other patterns still forming (shown to the user with the re-measured count).
  - **S10 step 0 — RE-MEASURED 2026-12-26 after the S9 build (nothing built; `plan_y_inputs/s10_step0.py` → `.txt`,
    five windows from the cached data, the trend-side switch ON and, for comparison, OFF).** What the watch sets
    already cover: reversals (S8) and, switch on, breakouts from an active range, frozen steps included (S9). What
    is left = the patterns the scan still picks ahead: pullbacks (with or without a range) and breakouts with no
    range active. For each such pattern (first candle i, applied on a > i; a structure's first breakout has its own
    routine) every skipped candle j in i+1 … a is read as the watch sets would: in the state the engine itself had
    when it stepped j (logged per frozen step; the pre-apply state for j = a), a breakout and — where a pullback
    may be read — a pullback; with a range active the candle must close beyond the side's TRACKER (the bound moved
    by the wicks of i … j−1) and is read against it; no range, no threshold; `status_at`, candles so far only.

    | switch ON, five windows, H1 + M15 | count |
    |---|---|
    | patterns picked ahead and applied after their first candle | 91 (44 one candle later, 47 two or more); + 32 first breakouts (not read) |
    | skipped candles whose breakout the trend-side watch set reads | 114 |
    | hidden pattern succeeds EARLIER than the one picked (the rule changes it) | **3** — all M15 |
    | … on the SAME candle (a tie: the earliest first candle wins = today's result) | 8 |
    | … LATER (closed by the winner's success = today's result) | 27 |
    | … never | 104 |

    The three: (1) reference window, M15 sub 3 cycle 0 (SELL), range active — the pullback `one_maru_continuous`
    from 2749 (12-26 13:15) is applied on 2752 (`CTS_CONFIRMED`, `pattern_anchor_idx` 2749); `one_maru_opposite`
    from 2750 (it closes beyond the tracker 0.58282) succeeds on 2751: the confirmation one candle earlier, from
    another first candle. It sits in sub 3's BACK-DATED history (the sub is created at 2829, 12-29 09:30, by sub 2's
    reversal) — which is why the hourly check never showed it. (2) Oct–Nov, M15 sub 0 (inside its probe, live),
    no range: a continuation breakout from 10-07 06:45 applied 07:30, hidden one from 07:00 succeeds 07:15.
    (3) Feb–Mar, M15 sub 1 (live), no range: 03-13 19:45 applied 20:45, hidden from 20:00 succeeds 20:15. Switch
    OFF (the saved engine): the same 3 + 0 from an active range (88 fail, 23 later, 2 same) — S9 adds none and
    removes none. The first look's 12 same / 3 earlier were read against the winner's threshold and without the
    apply candle; this count replaces it.
    **Why it still matters:** it is a look-ahead of the same kind — a run cut between a hidden pattern's success
    and the picked pattern's apply finds no winner at i, scans j and applies the hidden pattern; the full replay
    applies the picked one. Live, the hourly check would flag each.
    **Shown to the user as the case `stage2-s10-later-candle`** (notes only — the rule is theirs, §10.6c /
    §10.8.10; the reference-window example with sub 3's two prices pinned by hand; browser check
    `e2e_s10_case_check.mjs`). **The build (not started; after the S9 switch is the default, its own `/compare`):**
    every candle of a forming scan pattern may start its own; the first success wins (ties: the earliest first
    candle, then the pattern order), a success closes the rest — for pullbacks and for no-range breakouts, the
    pullback side read against its tracker. The independent-processes rule applies (the user, 2026-12-26).

#### 10.8.7 S11 — the first_confluence probe that runs

- **The user's rule:** the probe runs from its trigger as the candles arrive; the parent's CTS confirmation is only a
  cap; final means final (nothing after the finalize candle moves its start).
- **What "final" is — ANSWERED 2026-12-25 (§10.8.10): the sub's own cycle 0 CTS confirmation; it replaces the two-CTS condition.** As asked: The probe finalizes on four conditions (`unified_probe`): its 2nd CTS
  (`second_cts_reached`); its own cycle 0's CTS confirmed with no qualifying retrace (`no_retrace`); a reversal inside
  the probe; the bound reached. A probe bounded at candle k always reports "finalized", and which condition depends on
  how much it sees: sub 0's probe, with the data up to any k in M15 802..1019, says `no_retrace`, final at 802; with
  the data to its bound (the parent CTS anchor 1794) it says `second_cts_reached`, final at 1020 — the same start
  (454), another candle from which the sub is actionable. The user's words ("wait for either 2 CTS or CTS confirmed")
  fit both. A case shows 802 against 1020; the answer fixes a per-condition table (the real-time finalize candle and
  how far each phase may read).
- **The case for that question: `stage2-probe-final`** (built 2026-12-25). Checked live (the probe run on the candles
  up to k): before M15 802 its finalize candle is k itself (the bound); for every k in 802..1019 it is 802
  (`no_retrace`: the sub's own cycle 0 CTS is confirmed there, by a pullback pattern, and the window in which a retrace
  can move the start — CTS established + 1 .. the confirmed CTS's anchor − 1 — is closed); from 1020 the finished
  run's label `second_cts_reached` takes over and stamps 1020. So today's stamp is 218 M15 candles LATER than the first
  candle at which the start is certain. Claude's earlier case (`stage2-first-confluence-probe`) read the user's "CTS
  confirmed" as the PARENT's and told them "final on 12-01" — corrected in the new case's question. Claude's
  recommendation: final at the sub's cycle 0 CTS confirmation, or at its second CTS if that comes first.
- **Then:** the `pending` gate goes; a record exists from `created_idx` in a `probing` state (its probe fields empty,
  exported and masked as-of; `seq` taken at `created_idx`); the probe cache's "first to finalize is the truth" is
  restated for a key still probing. The ORACLE = the probe bounded at every k (`fc_probe_live.py`, extended to print
  the finalize candle and whether cycle 0 was confirmed), run on all five running probes of the five windows (only
  sub 0's has been replayed), and re-run after each of S4–S10. Step 0: the read-site table of what each phase reads
  after the finalize candle (Phase 1's retrace window; `_bos0_inner_at_start`'s 5 candles). Known trap: a bounded MS
  run is not the prefix of a longer one (LANDMINES "Bounded MS Runs…") — hence the oracle, not an argument.

#### 10.8.8 S12, S13 — the tape and the close; risks

- **S12.** `tape.kind` = `"run"`: the scenario names the run (pair, TF, window, variant, the engine commit) and the
  server builds and caches its tape through the path the check uses; the scenario loader and the feedback validator
  accept the new kind (`scenario.py`, `casebook.py`); `"save"` keeps working. The viewer: the tracker as a thin line
  beside the held edge, a `repicked` POI drawn to its end, `created_idx` and the per-candle pattern statuses in the
  hovers; hovers as of the step (a sub's lens names, the POI's fib band — kind 5).
- **S13.** The hourly check is clean on the reference window and on the other four, or every remaining cut is on an
  exception list the user approves (S9, if it turns out to be the live driver); a case touching an exception stays
  `provisional`. The nine `stage2-*` cases SHOW S_X1's look-ahead and their answered text is never edited: they stay
  on the save with a new status `historical`; the other cases are re-built on a run tape and lose `provisional`.
  Specs updated with each landing (MARKET_STRUCTURE_SPEC the watch sets, POI_ZONES_SPEC §4 `repicked`, PART4 §17
  `created_idx` / the probe, GLOSSARY); the session handoff.
- **Risks.** (1) S8 rewrites the reversal path inside a step scheme that back-fills and undoes look-aheads; step 0's
  shadow-in-the-run is the guard, and every difference is shown to the user before the switch. (2) Pattern reads are
  not structure changes; S4–S7 are four `/compare`s, each attributable; the save after S7 is S8's baseline. (3) The
  check is hourly unless the S0 probe succeeds. (4) S9 may not fit stage 2: measured and shown before promised.
  (5) Cost: 10 engine landings, each with the user's review; the four pattern landings can share ONE review round
  (their `/compare`s stay separate) if the user prefers.

#### 10.8.9 The cold review of revision 1 (2026-12-25)

Two read-only reviewers on revision 1 (commit `253f7cd`): the engine mechanisms (297k tokens) and the user's rules +
the check (353k). Their findings with evidence: `plan_y_inputs/stage2_plan_cold_review.md`. Claude verified the two
blockers and the two assertions against the code before folding anything in. What changed in revision 2:

| Finding | Change |
|---|---|
| "A reversal and a breakout on one candle → the reversal" reversed the user's 2026-09-29 decision (a new cycle ends an open watch, also one that would confirm on that candle) | S8's three one-candle cases |
| The probe's "final" is not well-posed: four finalize conditions, and sub 0 is final at 802 or 1020 depending on the data it sees | S11 waits for the user's answer; moved last (it also depends on S8–S10 through its bounded MS run) |
| `structure_lifecycle` asserts the last watch's `bos_frozen` equals the reversal's — would fail on a multi-watch reversal | `bos_frozen` defined on both events; the assertion rewritten in S8 |
| The knowable edge moving to a second lock had no event | `watch_lock_released` |
| "13 of 13 reversals unchanged" omitted the events inside the sets (the reversal's back-fill becomes ordinary candles) | S8 step 0 (iii) |
| The later-candle count presupposed the trend-side design and undercounts | S9 before S10; the count marked a first look |
| The first-breakout routine is outside every count and ranks the pattern order before the earliest first candle | it takes the user's order in S4, counted and shown |
| The watch mark stayed on the look-ahead event until the last landing | the tape's marks move into S8; trigger records into S0 |
| The data edge, per-watch expiry, the probes' quiescence, a close-break with no watch | S8 |
| The POI's final pick is read as of the structure's end; three assertions assume one POI per cycle | S3: every pick as of its own candle; the reader table |
| A trigger of a dated-back parent is processed before its floor | S1: fired at `created_idx` |
| The gate rested on one window's hourly audit; D6 is wider than the check; a stamp that is too late is invisible | S0: hourly on five windows; the scope paragraph |
| The direction default differs from the user's literal words | S7 waits for the answer |
| Stable IDs could collide (events without the cycle, a pick returning to a candle, records without the parent) | S0's ID definitions |
| The nine `stage2-*` cases cannot move to a run tape; the loader accepts only a save | S12, S13 |
| Smaller: "wait" worded for `continuous` only; `vol_dir` could default silently; the pending-reversal columns; the tests a landing invalidates; the tracker's candle; 13 reversals (`watch_sets.py`, lens events) vs 14 (`anchor_overlap.py`, incl. the probes' runs) | in place |

#### 10.8.10 The user's answers on the plan's open points (2026-12-25)

**In the viewer, case `stage2-probe-final`** (four entries; the last one counts, `20261225T091933Z-4`):

> Your recommendation on 11-27 is good. In fact the cycle 0 CTS confirmed can replace the 2 sub CTS condition. Now the
> parent CTS confirmed will serve as the max cap the probe can run, and the sub's cycle 0 CTS confirmed will also end
> the probe and star the live sub

**In the chat** (the numbers are Claude's questions of the two replies before it):

> Can you help me understand how earlier you mentioned the 9 switched from one maru opposite to one maru continuous?
>
> The three things you need from me for before
>
> 1. Yes agree use the earlier rule so it’s unified
>
> 2. Yes 15:00 should win. Other still forming patterns are automatically closed. When each watch is tracked separately
> but simultaneously, we would not have anything “hidden”. In some ways this is like Schrodinger's cat, we can preview
> every possible breakout pattern at once. But none of them is knowable before a success and each one could be the
> final winner. Once we get the first success, it’s equivalent to opening the box. All other possible patterns are
> closed and no longer possible.
>
> 3. Ok on review of the four pattern changes.
>
> Now the most recent Questions (which some are repeats)
>
> 1. See submitted response
>
> 2. Again we use the earlier rule
>
> 3. Sounds good.

**What they decide.**

1. **A first_confluence probe is final at the sub's OWN cycle 0 CTS confirmation** (S11). That candle ends the probe
   and starts the live sub; the parent's CTS confirmation is the cap on how long the probe can run. It REPLACES the
   "two CTS" condition. Checked: a new cycle needs the previous cycle's CTS confirmed (MARKET_STRUCTURE_SPEC; on the
   save, 20 of 20 cycles ≥ 1 are established after the previous cycle's CTS confirmation), so the second CTS can never
   come first — nothing is lost by dropping it. Sub 0: actionable from M15 802 (11-27 06:45), not 1020. Still to
   settle in S11's step 0 (the mechanism, not a question for the user unless it shows a choice): a probe whose start
   is moved by a qualifying retrace (it runs on from the new start), a reversal inside the probe, and a probe that
   reaches the cap with no cycle 0 CTS confirmed.
2. **The direction rule's 0 cases: the earlier rule** ("When one of them is 0, we can simply take the direction of the
   other"; the user: "so it's unified") — S7 = the agreed direction (`candles_v2.agreed_direction`), 67 reads on five
   windows. S7 no longer waits.
3. **`one_maru_opposite`'s second candle — ANSWERED by the user 2026-12-25 (the chat, after Claude stated its
   reading back):**

   > Also to answer some of your other outstanding questions: Yes we use the earlier definition where if one is 0 and
   > the other is in a particular direction, we take that direction. On your one maru opposite, the second candle’s
   > test of “not in the breakout direction”, here 3 variants can meet this (assuming breakout direction is up):
   > volume & candle both down, volume is down and candle not, candle is down and volume not. The 2nd & 3rd one
   > technically would have their direction undefined, which then meets the condition of not = breakout direction.
   > Here even when we deal with 0s, 0+0 and 0+down both would qualify.

   **The rule:** the second candle is tested on the rule's direction ALONE — it qualifies when its agreed direction
   (`candles_v2.agreed_direction`) is NOT the breakout direction d. With d = up:

   | candle direction | volume direction | the rule's direction | second candle of `one_maru_opposite`? |
   |---|---|---|---|
   | down | down | down | yes |
   | down | 0 | down (take the other) | yes |
   | 0 | down | down (take the other) | yes |
   | 0 | 0 | undefined | yes |
   | down | up | undefined (they disagree) | yes |
   | **up** | **down** | **undefined (they disagree)** | **yes — NEW against what Claude measured** |
   | up | 0, or 0 | up | no |
   | up | up | up | no |

   Claude's measured reading (`watch_final_rules.py` rule set `final_v`) kept today's test as well (the candle's own
   direction is not d), which rejects the row in bold: a second candle whose body is up while it closes under the
   previous close. The user's rule takes it. Rule set `final_va` (added 2026-12-25) = the user's rule. **Measured on
   the five windows (`watch_final_rules_totals.txt`, `final_v -> final_va`): 8 more reads, every one "no pattern →
   `one_maru_opposite`"** (3 in the 06–07 2025 window, 5 in 08–09 2025, 0 in the other three); the reversal watch
   sets do not change (26 sets, the same outcomes). So S7 = 67 + 8 = 75 reads (as built: 68 DISTINCT reads against S6 —
   7 of the 8 are first candles whose `one_maru_continuous` the agreed reading had already removed, "S7 as built").
   Example, M15 2025-06-30, breakout up:
   15:00 opens 0.60706, closes 0.60756 (up / up); 15:15 opens 0.60754, closes 0.60755 — its body is up by 0.1 pip and
   it closes 0.1 pip UNDER the previous close 0.60756, so candle up / volume down: undefined, "not up"; 15:30 closes
   0.60812 and confirms → `one_maru_opposite`, success on 15:30. Under Claude's earlier reading there was no pattern
   from 15:00 (and at S6, on the candle direction alone, a `one_maru_continuous` succeeding on 15:15). The stricter reading (opposite by candle AND volume, `final_vo`) is NOT the rule.
4. **A pattern from a later candle that succeeds first WINS, and every other pattern still forming is closed** (S10's
   rule; the example: M15 2025-12-22, the pattern from 14:45 succeeding at 15:00 against the one from 14:15 succeeding
   at 15:30). The user's picture: every possible pattern is tracked separately and simultaneously, none is knowable
   before a success, and the first success "opens the box". This also says what S9 / S10 must build on the trend
   side: simultaneous tracking from every candle, not one first candle at a time — so nothing is "hidden". What makes
   a later candle eligible to start a pattern there (against the same threshold, or beyond a moving tracker as in the
   reversal sets) is S9's measurement, shown to the user before the build.
5. **The four pattern changes (S4–S7) share one review round** with the user; their `/compare`s stay separate.
6. **A POI pick dropped with nothing replacing it — ANSWERED 2026-12-25 (viewer case `stage2-poi-pick-dropped`,
   entry `20261225T205548Z-1`; the choice "Something else", the text verbatim):**

   > Your recommendation is correct. We should have 2 separate processes, 1 to identify the IC for the POI, and 1 to determine whether the POI zone is active. Let me know if that's not the case.
   >
   > I think I would like to double check whether once a different candle becomes the IC, is it still possible for the previous IC to be selected again. Also as an extension, if an IC no longer qualifies and there are no ICs, can that IC later qualify again. This impacts how we would determine the end of POIs. If a old POI ends because of a new POI, but then later on the old POI comes back, then did it end and start again? Or would it have just been inactive? I think right now I would still prefer that it end and restarts.
   >
   > If failing IC will no longer give the IC the chance to become POI again, then that essentially ends the IC whereas determining whether it is active only changes its activeness. This would add a way where POI can end in addition to a new POI or the cycle ends. However, I'm currently not sure the case that an IC can go away then come back again and if an IC can be replaced by another one but then come back again. The IC rules are complicated, but I believe there are certain rules that it must meet. I wonder if at least some ICs where once it breaks must meet rules, then it can never can back. If there is some subset of ICs that are like this, then at least those we can consider ended. However, that may be a complicated group to find.
   >
   > If its overall too much trouble, I think we can just go with your exact recommendation instead.

   **What it decides.** (a) The dropped pick goes INACTIVE on that candle and stays on the record — S3 as built, no
   longer provisional. (b) Two separate processes — confirmed, that is how the code is built: the SELECTION
   (`select_ic`: which candle is the IC, asked at every moment the fib record changes) and the ACTIVATION WALK
   (`_compute_poi_activation_history`: per candle, is this IC's zone active — its CTS at or after the IC, an unfilled
   imbalance in the fib, the IC touching the fib band). S3 put the selection's "no pick" on top of the walk as one
   more off reason (`not_picked`). (c) A pick replaced by another candle that is later picked AGAIN ends and
   restarts: the user "would still prefer that it end and restarts" — as built (`_cycle_pick_records`: the first
   record ended `repicked`, the second pick of the same candle is a new record with its own `picked_idx`). (d) The
   user's question — can a replaced IC be picked again; can an IC that stopped qualifying qualify again; is there a
   class that can never come back, which could END on that candle instead of staying inactive — **MEASURED and
   CLOSED 2026-12-25: the user, "agreed, keep what is built".** Five windows, the run's own as-of asks
   (`plan_y_inputs/s3_pick_returns.py` → `.txt`): 75 cycles, 1,516 asks, 119 candles that were an IC candidate at
   some ask. A PICK stopped being the pick 19 times as asked (14 replaced by another candle, 5 with no pick after
   it; 8 of the 19 are on the record, the others were replaced before their cycle went live) — by what the candle
   was on the next ask: 7 still a candidate with another candle preferred, 7 out of the band, 5 the fib record off;
   **picked again: 0 of 19.** An IC CANDIDATE (the pick included) stopped qualifying 28 times: 20 the band
   (condition 4), 7 the record off, 1 the gap (condition 3); **qualified again: 1** (the band) — the M15 frame
   from 2025-11-21 03:00, cycle 0, candle 247 (11-25 16:45): out of the 61.8–80 band at 288 (11-26 03:00, the CTS
   moved), a candidate again at 371 (11-26 23:45) when Step 1A's 80–100 band came into play; not picked (246 was).
   By the rules only the GAP class cannot come back (a fill is permanent and is judged through the fib's CTS
   anchor, which only moves forward); the band moves with the CTS and has the 80–100 fallback, a fib record can
   switch back on, an outranked candidate wins again if its rival drops out. That class is 1 of 28 and 0 of the 19
   picks, so no third way for a POI to end is built: a dropped pick stays inactive on the record, and ends when
   another candle is picked or its cycle ends.
7. **The market structure's own POI read, one candle early — ANSWERED 2026-12-25 (viewer case
   `stage2-ms-read-one-candle-early`, entry `20261225T210042Z-1`): "Yes: the read asks as of its own candle, like
   every other gap question".** Its own landing (**S3b**), one cause, `/compare` against the save before it
   (prediction: no output table moves on the reference window; 0 on the five windows by the variant
   `plan_y_inputs/s3_ms_read_variant.py`). Built AFTER the S1–S3 landing review, on its findings' fixes.
   **BUILT 2026-12-25 (§10.8.3 "S3b as built"): the read is cut at its candle AND asked again on the first candle
   after the CTS anchor that uses it — without the second ask the read would be stale one candle later, where the
   case shows it right. 0 of 6,311 tested candles read another POI edge, 0 output tables change on five windows.**
8. **A structure's FIRST breakout: a pattern that makes no new extreme closes nothing — ANSWERED 2026-12-26 (the
   chat): "agreed, leave it as it is".** The question (S4's open point): the first-breakout routine
   (`structure/true_first_breakout.py`) tests its strict-new-extreme condition per pattern, so from ONE first candle
   a two-candle pattern can be complete without a new extreme and a `continuous` complete one candle later WITH one;
   the routine returns the `continuous`. Under "the first success wins, the others close" read literally, the
   two-candle pattern would have closed it. **The rule: in the first-breakout search a pattern without a new extreme
   is not a breakout at all, so it wins nothing and closes nothing.** No code change (it is what the routine does).
   How the user put it, before the full candle table was shown: "If a pattern succeeds as a breakout and there was
   previously a threshold, that threshold in theory should have been the previous extreme, and if the breakout is a
   successful pattern, then it must be making a new low." That holds for every breakout after the first (the
   threshold IS the previous CTS). A structure's first breakout has a FIXED threshold, the BOS 0 zone's inner edge,
   and price can trade beyond it for hours through candles that are in no valid pattern — which is why the routine
   has the separate new-extreme condition. The example (`plan_y_inputs/s4_first_breakout_case.py` + `.txt`; 10–11
   2025, an M15 down structure from 2025-10-06 19:45, threshold 0.58425): a pinbar's spike to 0.58276 at 21:00 and a
   single normal candle's low 0.58241 at 01:00, neither in a pattern; five valid patterns between 22:30 and 03:30
   close below 0.58425 without a new low; from the first candle 04:30 `one_maru_continuous` is complete on 04:45 (low
   0.58252, not below 0.58241) and `continuous` on 05:00 (low 0.58218, a new low) = the first breakout. The reading
   not taken gives `one_maru_continuous` from 05:00, taking effect 05:15 (low 0.58216). 2 of 86 first breakouts on
   five windows (this market moment on two frames). **Lesson for Claude's examples:** the first table shown held only
   the last four candles, each lower than the one before, so "no new low" read as a contradiction — an example that
   compares against an earlier extreme must SHOW the candle that made it; and "succeeded" must not be used for a
   pattern that is merely complete when the rule in question has a further condition.

**The nine `one_maru_opposite` → `one_maru_continuous` reads** (the user's question; `watch_final_rules.txt`, the
`[final_m -> final_v]` lines). All nine have the same shape: the first candle is in the breakout direction by candle
and volume; the SECOND candle's body is flat (open = close, candle direction 0) and it closes beyond the previous
close in the breakout direction (volume direction = d). Example, M15 2026-01-07, breakout direction up: 08:15 opens
0.57800, closes 0.57836 (up / up); 08:30 opens 0.57837, closes 0.57837 (candle direction 0; previous close 0.57836,
so volume direction up). Without the direction rule the 08:30 candle is "not up", which is `one_maru_opposite`'s
second candle; that pattern needs a confirming candle and is confirmed on 08:45. With the rule and "take the
direction of the other", the 08:30 candle IS up: `one_maru_opposite` no longer fits, and the pair is two candles in
the direction with a maru = `one_maru_continuous`, complete on 08:30 — one candle earlier. Of the nine, 5 succeed 1 to 4
candles earlier and 4 on the same candle. Under the strict reading the same nine stay `one_maru_opposite`.

## 11. The user's viewer / casebook requests (2026-12-27), ranked by them — NOT BUILT; its own session

The user's list, verbatim and unedited: `engine_v2/strategy/inputs/requests_20261227_viewer_and_workflow.md`. All six are VIEW-ONLY (the viewer, the tape export, the casebook
server; BUILD_REMINDERS Addendum 2026-12-23: no `/compare`). Their words: "We don’t have to address all of these right
now, and I leave it to you to decide when each is appropriate to address." Claude's placement: ONE dedicated viewer
session AFTER the S10 build and BEFORE S11 — S11 is about a trigger's probe, which requests 2 and 3 make reviewable
(the default model is enough for it; no engine change). Each request below: their words (the key sentence), Claude's
reading, what exists today, what is open.

### 11.1 Lens filters (their priority 1)
"Additional Filters: conf & counter views (both selected by default)". **Reading (to confirm with the user):** two
boxes, `confluence` and `counter`, both on; a sub's lines, zones, events and watch marks are drawn when at least one
of the lenses it has a record on is ticked (every tape row already carries its lenses — the `lenses` hover field).
**CONFIRMED by the user 2026-12-27 ("Your two readings are both correct"): by LENS.** The question asked was: is it by LENS (the sub has a trigger record on that lens) or by the sub's direction
relative to the parent trend AT THE MOMENT (with / against — one sub can be both over its life)? Lens is what the
engine's tables hold (the tape's zone hovers already name their lenses); the second needs the per-moment relative
direction, which the tape does not carry today.

### 11.2 Proximity triggers on the tape (priority 2)
"We should also add proximity triggers into the visualization as well. Those we would also need to double check in
live viewer where certain behaviors may not be apparent just from the replay charts we’ve been checking. Including
information on the sub probe trigger that results from proximity triggers will also be helpful." **Reading:** the H1
zone-proximity triggers (sd / opp_sd, with their reference zone, price and gap) as marks at their candle, known from
their own moment; and for each the sub trigger it produced (type, `trigger_idx`, `created_idx`, the probe's input /
start / finalize candle and condition, the sub it created or the pool hit, or why it is unresolved). Sources: the
proximity trigger lists (`zones/zone_proximity.py`), `*_M15_{lens}_triggers.csv` (the tape export reads it
already), `*_M15_unresolved_triggers.csv` (not read by the tape yet). Scope rule D6 applies (a trigger changes
when a sub can be acted on): each mark needs its known-from moment, and the no-look-ahead check must compare it.
Do this BEFORE S11.

### 11.3 Candle indices next to every time (priority 3)
"wherever there are places referencing specific times / candles (hovers, sidebar, notes, bottom time hover that’s
connected to the cross attached to the mouse position), it is always helpful to also include the idx (parent and sub)
in addition to the specific times … if we are in parent chart TF, then sub idx may not make as much sense (since it
would be a range), but when we are in sub TF, then both parent & sub idx should be included". **Reading:** on Chart
TF M15 every time reads `time · m15 #k · h1 #j`; on Chart TF H1 `time · h1 #j` (the M15 range only where it is the
point, e.g. the clock line already shows it). Places: the crosshair's time label, event / zone / mark hovers, the
sidebar ("What changed this step", "Zones live now … since"), the script rows and cards, the feedback entries.
Applies to Claude's NOTE TEXT too, from now on: a candle named in a note carries its idx. The Jump box already takes
`m15:2992` / `h1:748`.

### 11.4 Notes and script cards (priority 4)
Their words in full in the source file. Six parts:
1. edit and delete the user's own notes (today: add only). NOTE the standing rule "never edit `feedback.jsonl` or an
   answered question's text" is CLAUDE's rule; the user editing their own note through the viewer is theirs to do —
   write an edit / delete as a NEW line that supersedes the old one (`edits: <id>` / `deleted: <id>`), so the file
   stays append-only and the history is kept; `casebook status` reads the latest state;
2. a note appears in the Script list on the right as a collapsed row labelled "Your note" (a marker to jump back);
3. every script card: close (×) AND collapse (−, header only), notes included;
4. every card resizable;
5. add a note on ANY candle the user selects, past ones included (today: the clock's candle only);
6. clicking a script row: go to its candle but KEEP the viewing window where it was (today the view re-centres with
   that candle as the last one); and "I should also be able to get relevant information from any candle I select
   across the entire viewing window and not just from Scripts" — **reading, CONFIRMED by the user 2026-12-27 ("Your two readings are both correct"):** click any candle to
   select it; the sidebar then shows that candle's state (what changed on it, the zones live as of it) without
   moving the clock or the window. As-of rule: a selected PAST candle shows what was known AT that candle.

### 11.5 The casebook home page (priority 5)
"add a column to denote date / timestamp that the case was created. There should also be an ability to sort by the
case creation time in the view." Today `case.md` holds `created: YYYY-MM-DD` (a date); add the time (new cases write
a timestamp; old ones keep their date + the file's first commit time as the tiebreak) and a sortable column.

### 11.6 An answer that reaches Claude by itself (priority 6, "This isn’t a high priority")
"Is there a way for Submitting my response to automatically be sent to you as if I answered in claude code?"
**Feasible within a running session:** a background watcher that ends when any `casebook/*/feedback.jsonl` gains a
line re-invokes Claude, who then reads and files the answer. Limits to keep: (a) it works only while a session is
open and idle-waiting; (b) an answer read this way is still the user's answer in their own file, but anything that
needs their explicit go-ahead in chat (a save, a push, a landing review) still waits for the chat; (c) as they say,
their chat follow-up often adds detail — so Claude files the answer and starts only what the answer alone settles.
Try it in the viewer session; no engine or viewer code needed (a watcher script).

### 11.7 Cases beyond the reference window, and on made-up candles (their item 9, a reminder)
"We need to eventually graduate from only showing cases based on the current data pull window and currency … something
light weight that can even just take a small set of arbitrarily made up data meant to demonstrate a specific rare
scenario and run it through the viewer". **What exists (2026-12-26):** `plan_y_inputs/make_constructed_tape.py` — a
tape from constructed candles (the cases `stage2-s8-review-*`); and tapes of OTHER windows built from the cached
five-window data (`tapes/both_2025-08-01_2025-09-20`, the case `stage2-both-written`). **Rule from now on:** an
example outside the reference window is SHOWN (its window's tape or a constructed one), not described — the three
S10 cases on other windows were only described in `stage2-s10-later-candle`; the S10 build session shows them.
**Still to build (with the viewer session or when first needed):** one command that takes a short hand-written
candle list (CSV / inline) + a direction and writes a ready case folder (tape + a scenario stub); a tape for any
window / pair straight from a replay of it (today: the five cached windows only; other pairs wait for the register's
"other pairs" item). A constructed case always says its candles are not market candles.
