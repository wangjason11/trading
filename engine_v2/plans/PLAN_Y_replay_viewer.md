# PLAN_Y — The live-style replay viewer (Week 9 Part 2a)

**Status:** stage 1 (the prototype) BUILT and REVIEWED 2026-12-19 (the user: "exactly what I'm looking for"); §6 — the guided replay and the case library — AGREED 2026-12-20 with two additions; stage 1b (guided scenarios + feedback) being designed (§7).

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
  at its base candle — what a live platform does.
- Every engine element type eventually; style values from `charting/style_registry.py` so the colours match.

## 3. Stages (each one something the user looks at)

1. **Prototype on S_X1** (this session): H1 + M15 candles with the forming H1 candle; play / pause / step / speed,
   the TF switch, jump to a time or index; CTS / BOS events and KL / POI zones appearing, updating (bounds as of the
   clock, POI active / inactive) and ending at their recorded moments. The tape is built from a SAVE (the S_X1 CSVs +
   `plans/thesis_oq_inputs/m15_candles_S_X1.csv`), a prototype shortcut. **Acceptance:** the user's review of the look
   and the controls — chart rules need a rendered example before they are locked.
2. **The full as-of tape + the no-look-ahead check** ⇧ (its design: escalation candidate — Claude Fable 5.2 at `high`):
   the tape exported from the run itself (`run_replay` / the orchestrator's attrs + events), every element type's
   knowable-from stamp audited; the check re-runs the pipeline on data cut at sampled moments and compares with the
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
is known at `confirmed_idx` (`None` = never confirmed → not drawn), its `activation_history` gives the active /
inactive stretches; an event is known at its `ev.idx` (= the moment, Plan E). An H1 index `i` maps to the clock at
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
  confirmed). A link opens a moment: `#t=2025-12-31 15:00&tf=M15` (or `#k=` / `#h1=`; `&unit=m15`, `&ended=1`,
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
  list gains 0.5 / s, default 1 / s — rebuilt); commentary live at its moment. And the vision: the replay as the
  shared workspace — §6 (verbatim: `strategy/BUILD_REMINDERS.md` "Addendum 2026-12-19 (2)").
- 2026-12-20 — **§6 AGREED** by the user, with Claude's two additions (a case records how it was chosen; the
  scenario's tape source is a field). Stage 1b's design points settled one at a time with the user → §7.1.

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
- **The no-look-ahead check gates trust:** a case recorded before stage 2 passes is marked provisional.
- **Census before case:** a decision is checked on the finder's full population (later the backtest); the replay shows
  representative cases, including the ones that go against the proposed rule. A library of hand-picked examples is
  evidence that overfits. **(added 2026-12-20)** Every case records HOW it was chosen — "finder hit 3 of 41 (query
  …)" or "hand-picked: <why this one>" — so the selection stays visible in the library.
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

Escalation: stage 2's design — Claude Fable 5.2 at `high`; everything else the default Opus 5.5 / `xhigh`; this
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
