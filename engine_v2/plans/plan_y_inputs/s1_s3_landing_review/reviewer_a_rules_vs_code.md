# Landing review A — PLAN_Y stage 2, S1–S3 (engine code vs the agreed rules; look-ahead)

Branch `week9-entries-decisions`, HEAD `ad2b667`. Read-only. Lens: does the landed engine code do what the rules say,
and does it read the future. Scripts and outputs of every measurement are beside this file
(`exp1.py` … `exp4.py`, `exp*_all.txt`, `exp2_a.txt`, `exp2_b.txt`); five cached windows
(`artifacts/replay/check/<window>_s0b/data.pkl`), the pipeline run in-process.

**Bottom line.** S1 and S2: no finding. S3: the as-of asks themselves are cut correctly (candles, imbalances, fib
record); one real hole — the cycle's FINAL selection is not tied to its last ask, and the only tripwire for that
compares the wrong thing, so two of three outcomes are silent and wrong. Its one natural cause (the IC reference moving
on a candle that is no ask moment) does occur on the five windows (6 times), without flipping a pick so far. The other
items are unguarded assumptions with 0 cases on five windows.

---

## Findings (most severe first)

### 1. S3 — a final selection that differs from the cycle's last ask leaves a wrong record; two of the three cases print nothing

`engine_v2/zones/poi_zones.py:1112-1124` (`_cycle_pick_records`), reached from `select_ic_records` (1150 ff.).

**Mechanism.** The current record keeps the FINAL selection (`select_ic` on the whole frame, the IC reference as of
`lifecycle_cap`), while the history comes from the asks. The code reconciles the two with
`open_rec["ic"] == final_ic` — the open RECORD's candle, not the last ASK's answer — and warns only under
`elif final_ic is not None and asks`. So:

| Last ask | Final selection | What is printed | What is recorded |
|---|---|---|---|
| picks X | picks Y | `[poi_picks] WARNING … not the pick as of the cycle's last ask` | X as an "earlier" record with `replaced_idx=None` and no open gap → its POI runs to the cycle's end and `is_current_pick` is True; Y with `picked_idx=None`, its activation unmasked (live from the walk's first activation, i.e. possibly before the change). **Two current picks in one cycle.** |
| picks X | **no pick** | **nothing** | X as an "earlier" record, no end, no open gap → a POI live to the cycle's end, `is_current_pick` True, a proximity rung. Before S3 this cycle had no POI. |
| **no pick** (X before it) | picks X | **nothing** | X current, `not_picked=((t, None),)` → `not_picked_idx` set, the POI inactive from t, `is_current_pick` False → dropped from the proximity ladders. Before S3 X was the cycle's POI and a rung. |

**Failure scenario.** A locked fib (after its cycle's CTS confirmation: no more record changes, so no more asks). The
cycle's IC reference then changes (finding 2). The final selection, read as of the cap, rejects the pick under
condition 2. Row 2 of the table: the run shows X live to the cycle's end and uses it as a proximity reference for the
whole scan; a run cut after the change has no POI for the cycle; per §10.5 / §10.8.10 item 6 the pick should go
inactive on the candle of the change. Nothing is logged — the only trace is the informational line
`[poi_picks] earlier picks=… not picked from None`. On the H1 main the three rows mean two POI rungs / one rung the
pre-S3 run did not have / one rung fewer in `build_cycle_proximity_scans`. On a sub whose POI was ever a proximity
reference, rows 1 and 3 raise in `_assert_proximity_zones_in_projection` (`inners == [rung.inner]`); row 2 passes it.

**Verdict.** CONFIRMED for the code path: (a) `exp2.py` part (a) — the three ask lists above through
`_cycle_pick_records`, outputs as in the table (`exp2_a.txt`); (b) end to end on the reference window with the final
reference of H1 sid 0 cycle 1 injected to reject every candidate when read at the cap only (`exp2_b.txt`): the POI row
(IC 607, picked 652, end 902, `not_picked_idx` None, `is_current_pick` True), the rung handed to `_parent_rungs` and
the WARNING count (0) are identical to the run without the injection, where the pre-S3 engine would have no POI.
PLAUSIBLE for a natural occurrence (finding 2: the cause occurs, 0 of 6 flipped a pick).

**Suggested fix.** Compare `asks[-1][1]` with `final_ic` (catches all three rows), and close the gap at its cause: one
more ask at the cycle's last candle (`end - 1`, or the cap / the frame's last candle) so that the last ask and the
final selection read the same reference; then a mismatch is impossible by construction and the comparison can be an
assertion.

### 2. S3 — "asked at each record change + the candle after" is not complete: the IC reference moves on other candles (6 on five windows)

`engine_v2/zones/poi_zones.py:1011-1014` (the docstring's "takes effect at the next one"), `:1064` (the ask moments);
the reference: `engine_v2/zones/fib_tracker.py:506-516` (`cross_limit_anchor`: `lim.price_at(evaluated_at)` +
`find_cross_limit_break(..., known_at=evaluated_at)`).

**Mechanism.** Of the selection's inputs, the candles and the imbalances cannot change after m + 1 (every gap the
selection counts starts at or before the fib's CTS anchor ≤ m, so it has formed by m + 1; fills are judged through that
anchor), and the fib record changes only in the tracker's four handlers. The IC reference is the exception: for a
structure whose reference is its cross limit, the break of `P` becomes known on the candle its pattern confirms, and a
counter sub's `P` moves with the parent's BOS threshold — neither is a fib event of the cycle. Between two ask
moments the change is attributed to the next ask (the earlier pick's `replaced_idx` / the new pick's `picked_idx` are
late, silently); after the cycle's last ask there is no next one → finding 1.

**Measured** (`exp1.py`, R2 — for every ask, the reference at the ask against the reference on the last candle before
the next ask / the cycle's end, same fib record): 380 stretches on five windows, **6 with a reference change on a
candle that is no ask moment**, all six after the cycle's LAST ask on a LOCKED fib, all a cross-limit break becoming
known: 08–09 2025 one sub cycle 0 (ask 318, break known 356, cycle end 359); 10–11 2025 one sub cycles 0 / 2 / 3 (break
389 → 391, end 406); 02–03 2026 one sub cycles 0 / 1 (break 346 → 347, end 350) — slice-local M15 indices. In all six
the selection on the cut frame at that candle picks the same candle as the ask: each break's first candle lies far
past the fib's CTS anchor (e.g. fib 50..82, break anchor 353), and condition 2 only rejects candidates at or after the
break's first candle. A flip needs a break whose first candle is at or before the fib's CTS anchor and whose
confirmation comes after the cycle's last ask + 1 (a window of a few candles), or a `P` that moves past a counted
break.

**Verdict.** CONFIRMED that the reference changes on non-ask candles (6 / 380); PLAUSIBLE that it flips a pick
(0 / 6). The step-0 census (14 of 14 changes on event candles) stays true; the gap is in the mechanism claim, not in
the five windows' output.

### 3. S3 — `_pick_asks` assumes the tracker's record log is in time order; nothing asserts it

`engine_v2/zones/fib_tracker.py:302` (`_log_records` stamps `event_moment`), `engine_v2/zones/poi_zones.py:1060-1067`
(`nxt` / `t >= nxt`), `engine_v2/structure/event_fields.py:117-144` (the feed order = `stamped_idx`: the ANCHOR for
CTS_ESTABLISHED and CTS_UPDATED, the moment for the rest).

**Mechanism.** The log is in FEED order and each entry carries its event's MOMENT. A pattern-path event (anchor a,
moment a + k) is fed before any event stamped in (a, a + k). If such an event exists, the cycle's change list reads
`[(a + k, A), (a + 1, B)]`: the first entry's two asks are skipped (`t >= nxt`), and the asks at a + 1 and a + 2 run on
B — the record after BOTH events, i.e. with a change known only at a + k. A look-ahead of up to the pattern window, no
message, and no ask at a + k.

**Failure scenario.** A cycle with a pattern-path CTS_UPDATED (anchor 100, applied 103) and a CTS_THRESHOLD_UPDATED of
the same cycle at 101: the pick as of 101 is asked on the fib whose CTS anchor is already 100's pattern extreme.

**Verdict.** PLAUSIBLE. Measured (`exp3.py`): 0 of 1,078 log entries step back in moment on five windows (31
derivations), and no fed event's moment steps back — today's market structure emits nothing inside a forming
pattern's window. The pattern landings S4–S10 change exactly that stretch. A one-line assertion in `_pick_asks`
(a cycle's change moments never decrease) would make it loud.

### 4. S3 — the asks hand `ic_reference` the WHOLE frame; "as of t" rests on `known_at` over a detector with a priority order

`engine_v2/zones/poi_zones.py:1044` (`fib_tracker.ic_reference(fs, df, evaluated_at=t)` — `df`, not `frame`),
`engine_v2/patterns/cross_limit_watch.py:65-73`, `engine_v2/patterns/structure_patterns.py:699-734`.

**Mechanism.** `find_cross_limit_break` asks `detect_best_for_anchor(a)` on the whole frame and then drops a result
whose apply is after `known_at`. `detect_best_for_anchor` returns `continuous` (needs a + 2) ahead of a two-candle
SUCCESS (a + 1). On the whole frame an anchor with both yields `continuous`, which is dropped at `known_at = a + 1`;
on a frame cut at a + 1 the same anchor yields the two-candle pattern, a break known at a + 1. The ask's reference at
a + 1 then lacks a break a cut run has.

**Failure scenario.** An ask at t = a + 1 (a CTS update there), a candidate at or after a: the ask keeps it, the cut
run rejects it (`ic_not_before_break`) — the pick differs for one candle (longer with the confirmation patterns).

**Verdict.** PLAUSIBLE; same family as the market structure's own in-flight read (known). Measured (`exp1.py`, R1):
0 of 1,501 asks' references differ between the whole frame and the frame cut at t (543 of them on a
`cross_limit_anchor` reference). Handing the cut `frame` is the as-of reading by construction; whichever is chosen,
the drawn asks and the market structure's read (S3b) should read the reference the same way.

### 5. S3 — a cycle with several gated final records gets no history and says nothing; the ask takes "the first record with a pick"

`engine_v2/zones/poi_zones.py:1242-1243` (`if len(positions) > 1: continue`), `:1041-1046` (`ask` returns on the first
gated record with a pick, in `_fibs` insertion order).

**Mechanism.** Such a cycle keeps the pre-S3 records (final picks from their first activation — the look-ahead S3
removes elsewhere) with no log line; and at an ask where two records of a cycle are gated, the second record's pick is
never asked.

**Verdict.** PLAUSIBLE / not exercised: 0 cycles with several gated final records and 0 asks with two gated records
on five windows (`exp1.py`, R3 / R4; `_assert_no_active_single` keeps an active single and an active cross apart, so
it needs a locked record beside a live one). A printed line when the branch is taken would do.

### 6. S3 — a pick that returns (A → B → A) prints the "cut from its activation history" WARNING on a correct record

`engine_v2/zones/poi_zones.py:1459-1466`.

**Mechanism.** The current A's walk (the final selection's fields) is active on the candles of the first A record;
`_mask_to_picked` rightly cuts them, and `activation_history is not walked` then prints the WARNING meant for
"active before it was ever the pick". The charts' `_poi_activation_floor_idx` (`export_plotly.py:2143`,
`export_m15_chart.py:2736`) matches a trigger's POI by inner among ALL picks and would take the first A (same inner,
first wins).

**Verdict.** PLAUSIBLE, cosmetic (a false alarm on a WARNING gate; a hover value). 0 returning picks on five windows
(the author's `s3_pick_returns`: 0 of 19).

---

## Checked, found sound

- **`_pick_asks` frames** — cut at t (`bare.iloc[: t + 1]`), `attrs` not carried (scalar stamps + the imbalances with
  `formed_at <= t`); the selection's only non-frame inputs are the record (from the log), the imbalance instances and
  the reference. A merged gap run still growing at t carries its final `end_idx` / bounds, but conditions 3 and 1B
  give the same answer as on its formed prefix (the fill scan is empty either way; a prior gap ends before the IC).
- **The fib record log** — records change only in the four public handlers, each ends in `_log_records`; the
  end-of-run stamps (`_finalize_lifecycle_fields`, `stamp_ic_references`) are not in it; `disappeared` has no producer.
- **`ic_reference` on the tracker's final dicts** — each is written once before the cycle's established moment
  (`_cts_by_cycle`, `_cross_permission`) or filtered by `evaluated_at` (`_bos_moment_by_cycle`, `price_at`,
  `known_at`); asks start at the established moment.
- **Lifecycle values from the finished run** (`cycle_life`, the floor, the cap) — real-time moments; asks only before
  the cycle's end; picks clamped to the lifecycle start; a collapsed cycle and a pick replaced at or before the start
  get no record (read through the loop).
- **"The current pick at a scan's start is the final one"** — `exp1.py` R5: on five windows no ask after a cycle's CTS
  confirmation answers otherwise than the pick as of it; the 2 current picks whose `picked_idx` is after the
  confirmation are the clamp to a sub's lifecycle floor.
- **Exported rows** (`exp4.py`, 76 POI rows on five windows): no POI without `picked_idx` is ever active; at most one
  current pick per cycle; no activation before `picked_idx` or at / after `end_idx`; a dropped pick ends inactive;
  `picked_idx >= cts_established_idx` on sub rows (the mirror shifts both new keys).
- **Readers** — by location: `build_cycle_proximity_scans`, `build_sub_zone_view`, `_assert_proximity_zones_in_projection`
  take `is_current_pick` only. Every pick: `export_poi_zones`, `check_tape`'s export, both charts, `export_tape` (one
  zone per pick). No POI read: `wvmi.py`, the trigger builders in `multitf/`. The market structure's read is its own
  path (known). The proximity views (`poi_pick_history=False`) read a POI's inner / outer only, never its activation,
  so they hold the pre-S3 values exactly; a view and the real projection can disagree only through finding 1.
- **S1** — `_fire_idx` on both push sites (the first list, the proximity tick); a fire is never queued in the past
  (fire idx ≥ trigger idx); the resolver still gets the trigger candle as `hi`; `created_idx` is a property, so it
  holds on every record path (own probe, cache hit, pool hit, S2's pending duplicate, a reversal spawn);
  `_resolve_and_record`'s assertion holds on the spawn path (a record live at R has its floor ≤ R).
- **S2** — without a bound only `_cached_probe_hit` can resolve (asserted `cache_hit` in `_phase0_fire`); the sweep
  runs in time order, so the cache holds only probes of triggers fired at or before the current moment; the finished
  run takes the same hit through `_probe_with_cache` (rule (a)), so cut and finished runs write the same record. A
  pending trigger whose resolver fails for another reason is still logged `pending` (the pre-S2 row).
- **Event / meta contract** — two meta keys added, none renamed or removed; `end_reason="repicked"` and the off reason
  `"not_picked"` are new values; no reader with a closed set of reasons found; `is_current_pick`'s `.get` is on
  keys an older save lacks.

## Could not check

- The cut-run equivalence end to end (`check_tape`, 45 min — not run by instruction); the tests and the mutants (the
  other reviewer).
- Whether the candle-feature columns the selection reads on a cut frame (`direction`, `vol_dir`,
  `pinbar_body_floor`, the candle types) are backward-looking only — computed on the whole frame before S3, read by
  the market structure the same way.
- The charts' rendering of earlier and dropped picks (chart items are parked).
- S2 on a real pending trigger with a cache hit (none in a finished run; relied on the author's 998-cut check), and
  whether failed probes are ever cached.
