# CLAUDE.md — Project Context for Claude Code

> Project context for the engine. The **repo-root `CLAUDE.md`** is what loads at startup (it points
> here); this nested file comes in with work under `engine_v2/`. Keep the root file a pointer — the
> content lives here.

## Project Overview

This is an **explainable, visualization-first, event-driven** automated trading engine for Forex. The primary development loop is **backtesting + replay**.

**Core philosophy:** Research engine first, trading bot second. Every decision must be inspectable, replayable, and explainable.

---

## Current Status

**Week 8 Done** — DoD signed off by the user 2026-09-30 (branch `week8-volmom-multitf`, merged to `main` after that day's `/commit-save`)

| Part | Focus | Status |
|------|-------|--------|
| Part 1 | Scenario 3 for start candle identification | Done |
| Part 2 | Volume momentum indicator (WVMI + proximity gate) | Done |
| Part 3 | Multi-timeframe analysis (subordinate structures + overlay) | Done |
| Part 4 | Pipeline / strategy / multi-TF refactor | **Done** (closed 2026-09-30) — see `PART4_REFACTOR_SPEC.md`, the canonical multi-TF spec (§17 authoritative for subs). Built: per-entity dfs (through §13.5.c.iii); the **sub-structure pool** (§17 — `TriggerRecord` + unique sub, lifecycle sweep; Plans A/B/C, 2026-09-21) + two chart-review rounds; the **zones pass** (2026-09-22 → 29): POI activation on the CTS-established moment (Plan D), imbalance c3 knowability (Plan F), `ev.idx` = the moment on every CTS / BOS event + the candle-index Naming Standard (Plan E, Post-E·1–5), and the MS latent-bug close-out (MS never rewinds since 2026-09-29); and the **WVMI pass** — Plan G (`plans/PLAN_G_wvmi_unique_sub.md`, landed 2026-09-30): sub WVMI computed inside each unique sub's projection, ungated, lifecycle-bounded, exported per lens like zones, with a `cycle_collapsed` flag and per-lens trigger attribution. Week 8 close-out 2026-09-30: the chart-review items, the user's scope decisions and a hygiene pass are done (`IDEA_PARKING_LOT.md`). Part 4 closure 2026-09-30 (register §C): §13.5.e closed (the `H1.main` attrs block IS the registry's store — kept), §13.7 finalized in place (PART4 not split; §16.10 naming: the spec follows the code), `PRE_REFACTOR_INVARIANTS.md` deleted. Next: Week 9 |

**Next — Week 9: Entries & Decisions** (restructured by the user 2026-09-30; `SYLLABUS.md` Week 9): Part 1 entry
prerequisites (the list and its order: `IDEA_PARKING_LOT.md` §D — the user's order 2026-10-01, heavy items first:
one POI per cycle, single-cycle fib POIs on subs + the sub cross-fib logic, zone size adjustments, the pinbar
body-pip floor; then the backlog — re-ordered 2026-10-06: item 2 became the cross-cycle fib revamp (one logic for
main and sub); items 1 and 2 have had no open work since 2026-10-12 (PLAN_H / K / L, PLAN_I / J / M); the
Naming-Standard audit landed 2026-10-12 (PLAN_N), then its H1 range-hover follow-up (the hover line = the box); the
next sessions, in the user's order (`IDEA_PARKING_LOT.md` §D "SESSION ORDER"): the IC identification + cross-cycle fib
questions and edits (done 2026-10-13: PLAN_O + PLAN_P), the opposite-direction (CTS-zone) proximity-trigger edits
(done 2026-10-20: PLAN_Q landed 2026-10-14 on the sd side — the scan reads a POI like a KL zone; PLAN_R steps
0a–3 landed 2026-10-20 — sub zones join the proximity reference ladders, the proximity reference gate), the
revisit of the IC identification logic (done 2026-10-21: PLAN_S — the 65 % arming threshold, the two fill strokes on
separate candles, IC Step 1B the prior-imbalance preference), chart updates & edits (the user's list, 2026-10-21;
done 2026-10-27 — the hover-label pass closed 2026-10-24: the BOS / CTS dot hover landed 2026-10-22, the KL / POI zone,
Fib zone and wave candle hovers 2026-10-23, the zone proximity trigger marker hover 2026-10-24, conventions in
CHARTING_SPEC "Hover label conventions"; now the charts' other elements — the first, 2026-10-24: a replaced sub's
line breaks at the same point on every lens, the sub's pool-wide replacer; the second, WVMI back on the chart — the
design settled 2026-10-26, five landings, step 1 landed 2026-10-26: `first_counter` reads the H1 cycles' first sd
proximity trigger, not the WVMI records; step 2 landed 2026-10-26: the H1 WVMI without its gate, every H1 cycle with a
CTS_CONFIRMED has a record, attributed to its first sd trigger; step 3 landed 2026-10-26: the WVMI temporary LP =
the furthest qualified close in the pullback direction, its first one by how the CTS confirmed — a pullback
CTS_CONFIRMED carries `pattern_anchor_idx`; step 4 landed 2026-10-26: every LP a record has had is kept as a
per-LP row, exported one row per dot to `*_wvmi_lps.csv` — 30 CSVs per replay; step 5 landed 2026-10-26: the WVMI LP
marks above the volume bars, one per per-LP row (sub dots, H1 circles), CHARTING_SPEC §13 — the second edit COMPLETE;
item 5 paused 2026-10-27 for the cycle-0 carve-out revisit (register §D 5b — DONE 2026-10-27, PLAN_T: T1 the
first_confluence probe's MS reads what its sub reads, zero change; T2 the carve-out kept only on the main sid 0 +
the sub its cycle-0 first_confluence creates — subs 4, 7, 8 confirm cycle 0 by proximity); item 5's final part
DONE 2026-10-27 — the chart control bar (a Parent (1H) button on the M15 charts, time-only − / + and the wheel, Box
zoom | Pan, an idx box; CHARTING_SPEC §14) — item 5 COMPLETE); updated by the user 2026-10-27: zone size
adjustments MOVED to Parts 2 / 3 (applied to the entry price and stop loss, the zones unchanged — SYLLABUS Week 9
"Zone size at entry and stop-loss") and the entry confirmation candle patterns to Part 2 (register §D.3); the
pinbar body-pip floor calibration (the last major Part 1 item) DONE 2026-10-28 — PLAN_U, a rolling floor: U1 the
per-candle plumbing + columns + hover, U2 the rolling floor (natural window), U3 the final window — the user's pick
after seeing both, natural kept as a switch — and U3b, the floor seed guard steps back until final mode converges,
all landed 2026-10-28; the remaining minor
pre-Part-2 items DONE 2026-10-28 (register §D SESSION ORDER item 8, scoped by the user 2026-10-28;
`plans/PLAN_V_part1_minor_items.md`: 8a the §A hygiene trio and 8b the replacement-chain `ended_by` fix, both zero
change; 8c the agreed direction for wave candles + WVMI — a volume-only doji qualifies, a direction-0 wave candle is
drawn in its `vol_dir` colour; the candle-direction confirmation, zone strength scoring and the M5 layer moved to
Parts 2 / 3); item 9, the last Part 1 items (the user 2026-10-28, three of item 8's not-picked backlog entries —
register §D SESSION ORDER item 9; `plans/PLAN_W_part1_last_items.md`): 9a the fill checks require a frame indexed
0..n−1, 9b the POI record gate `active OR locked` (a cycle that ends before its fib locks gets its POI), 9c-2 a sub
probe's reference reads its derived CTS zone as of the read and 9c-1 the sub CTS KL zones exported + drawn hidden
behind the M15 control bar's `Sub CTS zones` button — all DONE 2026-10-28, the first three zero change on the
reference window; + every KL zone hover's `kind=BOS / CTS`, PLAN_W §4); item 10, the LAST Part 1 item (the user
2026-10-28): a sweep of every parked / deferred item across the docs, the user picks what to cover before Part 2 —
"make sure our overall MS is totally solid" (register §D SESSION ORDER item 10) — the sweep DONE 2026-10-28
(`plans/part1_sweep_inputs/part1_sweep.md`) and its picks (`plans/PLAN_X_part1_ms_checks.md`): X1 the
REVERSAL_CANDIDATE pattern-name fix (saved S_X1), X2 the MS risk census on 5 windows (every check 0 in effect), X3
the fib re-ask built as a variant — 0 MS decisions flip on 5 windows, the line closed by the user); **Week 9 Part 1
CLOSED 2026-10-28**. **Week 9 Part 2 OPENED 2026-11-09** (`SYLLABUS.md` Week 9 2a–2d): the user's build reminders
(`strategy/BUILD_REMINDERS.md`) + the living strategy thesis (`strategy/STRATEGY_THESIS.md`; its baseline open
questions OQ-1…4 provisional since 2026-12-19); **Part 2a = the replay viewer** (`plans/PLAN_Y_replay_viewer.md`, the
user's "show, don't tell"): stage 1 built 2026-12-19, stage 1b (guided scenarios + feedback, the casebook) built
2026-12-20 and ACCEPTED 2026-12-23; stage 1c (the user's feedback, PLAN_Y §8 / §9: the MS lines, zone
shading only while active, collapsed zones) BUILT + played by the user 2026-12-24 — stage 2 (the full tape + the no-look-ahead check) OPEN: step 1 measured 2026-12-24 (PLAN_Y §10.1 — 503 of 998 hourly re-runs on cut data differ from the replay, five kinds; the case `stage2-replay-vs-rerun`); its design points answered by the user (§10.3–§10.7, §10.8.10); the plan = §10.8 (landings S0–S13); built 2026-12-25: S0 the check tool (`python -m engine_v2.replay_viewer.check_tape` — 393 of 998 hourly cuts differ), S1 `created_idx` on every trigger record, S2 a duplicate first_confluence probe known at its trigger (393 → 329), saved as S_Y2 `20261225_054500_b3ac5ec`, S3 every pick a cycle's POI selection has had is kept — a replaced pick ends `repicked`, a dropped one stays inactive (the user: "keep what is built"; + 3 POI records on the reference window, nothing else moves; 329 → 323; POI_ZONES_SPEC §4 "Pick history"); the S1–S3 landing review RAN 2026-12-25 and its fixes are in (the POI selection also asked where its IC reference changes, the final selection tied to the last ask, the check tool pinned — zero output change; PLAN_Y §10.8.3 "The S1–S3 landing review"); S3b BUILT 2026-12-25 (MS's own POI read asked as of its own candle, and asked again on the first candle after the CTS anchor that uses it — zero output change; MARKET_STRUCTURE_SPEC "Snapshot vs per-candle"); S4 BUILT 2026-12-25 (the patterns in real time: one evaluator, the first pattern to succeed wins — a two-candle pattern on its second candle before a `continuous` on the third; the first-breakout routine takes the same order; on the reference window 2 tables change, 14 cells — pattern names and the `pat` columns; MARKET_STRUCTURE_SPEC "Patterns in real time"); S5 BUILT 2026-12-26 (`continuous` read on its own shape — the shape fixed by its first two candles, only that shape's three conditions counted; a perfect shape 3 used to only wait for a confirming candle; on the reference window one H1 breakout applies a candle earlier, no zone moves); S6 BUILT 2026-12-26 (`continuous` shape 3 takes a maru — as its second candle, and in its first two conditions; the reference window's 30 tables unchanged, only M15 pattern markers); S7 BUILT 2026-12-26 (the direction rule: a pattern candle is in a direction only when its candle direction and its volume direction agree on it, `one_maru_opposite`'s second candle is any candle not in the breakout direction; on the reference window one M15 pullback confirmation comes a candle earlier, 4 tables); the S4–S7 landing review RAN 2026-12-26 (no rule broken, no look-ahead; its fixes are in — the volume direction written from the closes on any frame, a lost test pin restored, 30 new tests — zero output change; PLAN_Y §10.8.4 "The S4–S7 landing review"); S3 … S7 + the review's fixes SAVED 2026-12-26 as S_Y7 `20261226_123446_252bf8a` (the `/compare` baseline); answered by the user 2026-12-26: `continuous` shape 2 at exactly 1.5 pips stays as it is (decided by float noise; a future optimisation / test item, register §D.3), and a skipped candle's wick counts as a first breakout's new extreme (the code as it is); S8 step 0 MEASURED 2026-12-26 (the reversal watch sets behind a switch, five windows: 26 sets, all 13 reversals unchanged) and S8 BUILT 2026-12-26, accepted by the user in the viewer the same day and SAVED as S_Y8 `20261226_144750_f1ed8c5` (the `/compare` baseline; a reversal is decided candle by candle by the watches open on the BOS edge: each close beyond the edge / the tracker opens a watch with its own lock, the first success reverses on its candle, a failed watch releases its lock on the candle it fails; `REVERSAL_WATCH_END`, the candidate written on the deciding candle, the `pending_reversal_*` columns removed; on the reference window 4 tables differ, no POI / trigger / sub moves; the hourly check 323 → 316; MARKET_STRUCTURE_SPEC "Reversal watch sets", PLAN_Y §10.8.5 "The build AS BUILT"; the cases `stage2-s8-*`); the S8 landing review RAN 2026-12-26 (no rule broken, no look-ahead; its fixes are in — a stricter guard on the reversal's barrier, tests on real candles, a browser check of the watch marks, stale docs — zero output change; a second window's hourly check: 83 of 801 cuts differ, none a watch's; three rule corners with 0 real cases asked of the user as the cases `stage2-s8-review-*`; PLAN_Y §10.8.5 "The S8 landing review"); S9 step 0 MEASURED 2026-12-26 (the trend-side edge while a breakout forms, nothing built: the watch-set rule played on five windows — 308 sets, every outcome the same as today's run, every failed set ends on the same edge, only the moment the edge moves differs on 422 candles; asked of the user as the case `stage2-s9-trend-edge`; PLAN_Y §10.8.6); the user's four answers 2026-12-26: the S8 review's three corners BUILT the same day — a watch that fails on the candle another reverses gives up its lock first, a close beyond the edge from which no pattern can start opens no watch (the set has not started; the edge moves with reason `close_break_no_pattern`), a pullback confirmation and a reversal on one candle are always both written ("2 separate and independent processes") — zero change on the reference window, one real case on five windows shown as the case `stage2-both-written` (MARKET_STRUCTURE_SPEC "Reversal watch sets", PLAN_Y §10.8.5 "The three corners, answered"); and YES to S9, the trend-side watch sets as the mirror, behind a switch first (the design: PLAN_Y §10.8.6 "S9 the build"); S9 BUILT 2026-12-26 behind the switch `market_structure.TREND_WATCH_SETS` (off at first) — switch off = S_Y8 byte for byte; switch on, five windows: 423 breakout watches (`BREAKOUT_WATCH_START` / `_END`), no decision row differs, only when the range's breakout bound and the CTS threshold move (39 CTS zone rows' expansion steps, a few fib hand-overs one or two candles later; no POI / IC / WVMI / trigger / sub row); one order shape between MS and the downstream fib dispatch is guarded, not solved (0 cases; register §D.3); the viewer marks them `bo watch`; shown to the user as the case `stage2-s9-built`, their answer 2026-12-26: "Yes: make it the default" — FLIPPED the same day (ON by default, `ENGINE_V2_TREND_WATCH_SETS=0` = the engine before S9; eight tests re-pinned; `/compare` vs S_Y8 = the measured switch-on run in every table: 7 of 30 tables differ — the watch rows + the edge moves in the 3 event tables, 10 CTS zone rows' expansion steps, 5 H1 range columns; reviewed by the user ("yes save it") and SAVED as S_Y9 `20261227_010253_4094d12`, the `/compare` baseline) (MARKET_STRUCTURE_SPEC "Trend-side watch sets", PLAN_Y §10.8.6 "S9 AS BUILT" / "S9 the default"); S10 step 0 RE-MEASURED 2026-12-26 (nothing built: of 91 patterns the scan still picks ahead on five windows, 3 hide a pattern from a later candle that succeeds earlier — all M15, one in a sub's back-dated history; 8 ties, 27 later; shown as the notes-only case `stage2-s10-later-candle`; PLAN_Y §10.8.6 "S10 step 0"); the user's requests of 2026-12-27 FILED, none built (six viewer / casebook requests = PLAN_Y §11, a dedicated view-only session after S10 and before S11; session focus = the root `CLAUDE.md` "Session focus"; speed vs accuracy + Claude's proposals awaiting their decision = BUILD_REMINDERS "Addendum 2026-12-27"); NEXT the S10 build (a pattern from a later candle that succeeds first; baseline S_Y9), the viewer session, S11 … S13, then OQ-19 and OQ-1…6 asked in the viewer. Still
ahead in Part 2: the entry decisions (+ the entry confirmation candle patterns, zone size at entry / stop, the
candle-direction confirmation, zone strength, M5 — register §D.3); Part 3 other decisions.

**Pre-Week 8 fix:** Exception 2 probe relaxed from CTS_CONFIRMED to CTS_ESTABLISHED (`bbb6d32`).

**Session-level status** (the latest commits, the `/compare` baseline save, test count, next priorities) lives in
memory `MEMORY.md` "Next session priorities"; the per-stage records of the zones pass in
`plans/PLAN_E_naming_event_convention.md` §9 and memory `project_zones_timing_audit_20260922.md`.

**Note:** Original syllabus had multi-TF in Week 8. Parts 1 & 2 revisit prior-week topics to strengthen the single-TF foundation before Part 3 layers on multi-TF.

**Note:** On any given week, we may deviate slightly from the original 10-week plan. We may also return to prior week topics for additional debugging and checking how they interact with new elements we are building.

---

## Quick Commands

```bash
# Run replay pipeline (generates charts + CSVs), from the repo root.
# Capture the log: the M15 fetch gate (WORKFLOWS.md / /compare §2b) reads run.log.
python -m engine_v2.run_replay > run.log 2>&1

# Run tests — from the REPO ROOT (from engine_v2/ the OANDA smoke test cannot find oanda.cfg)
pytest
python engine_v2/tests/run_suite_parallel.py   # the same full suite in parallel, ~30 s

# Output location
artifacts/debug/*.csv    # Raw and final dataframes
artifacts/charts/*.html  # Interactive Plotly charts
```

**Slash Commands:**
- `/commit-save [message]` — Commit, run replay, save outputs to timestamped folder
- `/compare` — Compare current replay against last `/commit-save` to detect regressions

---

## Key Files (Hot Paths)

```
engine_v2/
├── run_replay.py                    # Entry point - run this first
├── config.py                        # Pair/timeframe/date config
├── pipeline/orchestrator.py         # Pipeline ordering (LOCKED)
├── structure/
│   ├── market_structure.py          # CTS/BOS state machine (core; dual CTS confirmation paths)
│   ├── event_fields.py              # Event index ROLES: ef.event_moment / ef.cts_anchor_idx / ef.bos_anchor_idx
│   ├── unified_probe.py             # Start-candle probe (all trigger types + main reversals)
│   ├── structure_engine.py          # Wrapper for orchestrator; wires zone-derivation resolvers
│   └── identify_start.py            # Start candle selection
├── zones/kl_zones_v1.py             # KL Zone derivation from events
├── zones/poi_zones.py               # POI Zone derivation (Fib + IC)
├── zones/fib_tracker.py             # Fibonacci lifecycle management
├── zones/wave_candles.py            # Wave candle identification
├── zones/wvmi.py                    # Wave Volume Momentum Indicator
├── zones/zone_proximity.py          # Zone proximity triggers (alternating sd/opp_sd)
├── patterns/imbalance.py            # Imbalance (FVG) pattern detection
├── patterns/structure_patterns.py   # Breakout pattern detection
├── features/candles_v2.py           # Candle classification
├── multitf/                         # Multi-TF analysis (subordinate M15 structures)
│   ├── sub_structure_pool.py        # Pool: TriggerRecord + unique sub (PART4 §17)
│   └── entity_df_mutation.py        # Sub build + mirror to entity-absolute (the *_META_IDX_KEYS shift lists)
├── charting/
│   ├── export_plotly.py             # Chart generation (H1)
│   ├── export_m15_chart.py          # M15 lens charts
│   └── style_registry.py            # Visual styling
└── debug/                           # CSV export utilities
```

---

## Pipeline Ordering (LOCKED)

```
candle features → structure patterns → imbalance → market structure → KL zones → wave candles → Fib tracking → POI zones → WVMI → charting
```

**Critical:** Base features MUST run BEFORE structure. WVMI MUST run AFTER POI zones (the main's trigger attribution reads the zone-proximity triggers, which depend on POI zone inner bounds — a gate until 2026-10-26). See `LANDMINES.md` for details.

---

## Key Documentation

| File | What's Inside |
|------|---------------|
| `structure/MARKET_STRUCTURE_SPEC.md` | CTS/BOS/Range/Reversal semantics |
| `zones/KL_ZONES_SPEC.md` | Zone construction, thresholds, expansion |
| `zones/POI_ZONES_SPEC.md` | POI zones (Fib + IC) specification |
| `zones/FIB_LIFECYCLE_SPEC.md` / `zones/CROSS_CYCLE_FIB_SPEC.md` | Fib lifecycle; the cross-cycle Fib mode |
| `zones/WAVE_CANDLES_SPEC.md` | Wave candle identification algorithm |
| `zones/WVMI_SPEC.md` | Wave Volume Momentum Indicator lifecycle + formulas |
| `IMBALANCE_FILL_SEMANTICS.md` | Imbalance (FVG) knowability (the c3 rule) + two-stroke fill |
| `charting/CHARTING_SPEC.md` | Chart overlay rules, style registry |
| `ARCHITECTURE.md` | System design, event contracts, the `ev.idx` convention table |
| `PART4_REFACTOR_SPEC.md` | Multi-TF refactor; §17 = the sub-structure pool (authoritative for subs) |
| `../PROJECT_PRINCIPLES.md` (repo root) | Non-negotiable guardrails |
| `WORKFLOWS.md` | Debugging checklist |
| `GOTCHAS.md` | Debugging lessons learned |
| `LANDMINES.md` | Critical constraints, things to avoid (incl. "Event Contract Rules") |
| `GLOSSARY.md` | Domain terminology; the candle-index "Naming Standard" |
| `strategy/BUILD_REMINDERS.md` | The user's standing reminders for the trade build (Week 9 Part 2 →): read at every Part 2+ session start |
| `plans/PLAN_Y_replay_viewer.md` + `replay_viewer/` | The live-style replay viewer (Week 9 Part 2a, the user 2026-12-19: "show, don't tell"): an as-of tape from one run, played candle by candle on TradingView's Lightweight Charts (vendored); `python -m engine_v2.replay_viewer.export_tape`. Stage 1b (2026-12-20, accepted 2026-12-23): guided scenarios — notes / questions pinned on the chart at their moments, the user's answers saved — `python -m engine_v2.replay_viewer.serve` → http://127.0.0.1:8765/ (runs until Ctrl+C / its terminal closes). Stage 1c (the market-structure lines, §9) built 2026-12-24; stage 2 (the no-look-ahead check) open: step 1 measured 2026-12-24, §10.1 |
| `casebook/` (+ `README.md`, `INDEX.md`) | The case library (PLAN_Y §6 / §7): one folder per case — `scenario.json` (Claude's), `feedback.jsonl` (the user's answers, never edited), `case.md` (how chosen, what it fed, `## Filed`); `python -m engine_v2.replay_viewer.casebook status` at every session start |
| `strategy/STRATEGY_THESIS.md` | The living strategy thesis — the user's strategy, corrected in place; its original paste in `strategy/inputs/` |
| `../IDEA_PARKING_LOT.md` (repo root) | The deferred-items register: every deferred / parked / planned-but-unbuilt item, by bucket (Week 8 close-out, decisions, Part 4 closure, before Entries, trigger-based, Week 10, backlog) |
---

## Guardrails (Summary)

Full details in `PROJECT_PRINCIPLES.md` (repo root). Key points:

1. **Research engine first** — every decision traceable to events
2. **Interfaces frozen** — contracts stable, internals can evolve
3. **Event-driven** — state transitions, not bulk transforms
4. **Visibility > performance** — slow but explainable wins
5. **Chart is the debugger** — if it can't be verified visually, it isn't verified
6. **No premature optimization** — no Optuna until logic is trusted

---

## Debug Checklist

When something looks wrong:

1. **Trace the full flow first** — Never debug isolated functions. One change cascades through:
   `candle classification → patterns → state machine → CTS/BOS → zones → charting`
2. **Understand before fixing** — Find *why* it's wrong, not just *what* to change
3. **Pipeline ordering** — base features before structure?
4. **structure_id filtering** — chart shows most recent structure_id only
5. **Timing indices** — check apply_idx, confirmed_at, confirmed_idx
6. **Thresholds** — zone expansion only from threshold-update events
7. **Config** — correct pair/timeframe/dates in config.py?

See `GOTCHAS.md` for detailed debugging lessons (including cascading effect examples).

---

## Documentation cadence (standing rule, 2026-09-22)

Capture learnings **continuously through the session**, not in one sweep at the end:
write the nuance down when it is said (verbatim + why it matters), then **file and
reconcile at every checkpoint** — after each landed change, at each `/compare`
pause, and at `/commit-save`. Reconciling is the new risk that frequent writes
create: edit existing entries **in place** rather than appending contradicting ones,
keep one canonical home per fact, and move code + spec + skill values + memory in the
same commit. Unresolved items go one line into `memory/_INBOX.md` (durable; drained
at the next checkpoint). Full rule + trigger list + routing table:
`memory/feedback_continuous_documentation.md`; procedure: the `/remember` skill's
"Continuous mode".

## Development Workflow

```
1. Run run_replay.py → generate baseline chart
2. Make changes
3. Run pytest (if tests exist)
4. Run run_replay.py → compare to baseline
5. Run /compare → verify no unintended changes to prior logic
6. Commit when behavior matches expectations
```

**IMPORTANT:** Run `/compare` before every commit and merge to catch regressions and unintended side effects.

**Branching:** One branch per week (e.g., `week6-kl-zones`). Merge to `main` when Definition of Done is met.
