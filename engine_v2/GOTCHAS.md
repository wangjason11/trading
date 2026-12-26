# GOTCHAS.md — Debugging Lessons Learned

> Accumulated debugging wisdom from development. These are hard-won insights that help avoid repeat mistakes.

---

## Per-cell `.iloc[]` on a df with heavy `.attrs` → pandas `__finalize__` deepcopy explosion (FIXED 2026-07-06)

**Symptom:** the multi-TF sub-build (`multi_tf_dual`) dominated the replay —
477s of a 535s total. A `cProfile` run showed **822 MILLION `copy.deepcopy`
calls** (~1500s cumtime under the profiler), routed through pandas
`generic.py::__finalize__` (265k calls), all under **one function**:
`patterns/range_label.py::apply_is_range_labels` (19 calls, ~83s each).

**Root cause:** `apply_is_range_labels` read OHLC per cell via
`out.iloc[t]["c"]` / `out.iloc[i]["l"]` inside a double `for` loop. **Every
`.iloc[]` row access builds a row-Series, which calls pandas
`NDFrame.__finalize__`, which does `self.attrs = deepcopy(other.attrs)`.** The
working df's `.attrs` carried the `imbalances` instance list (167
`ImbalanceInstance` dataclasses), so each single cell read deep-copied ~3,100
nested objects. `n × k` cell reads × 16 sub slices ≈ 822M deepcopies. NOT an
algorithmic cost — a pandas-metadata-propagation cost masquerading as one.

**Fix:** numpy-ize the loop — extract `c/l/h/is_range/is_range_confirm_idx/
is_range_lag` to numpy arrays once, run the *identical* iteration on arrays,
write the 3 columns back once. No `.iloc` in the loop → no `__finalize__` → no
attrs deepcopy. **Byte-identical** (21/21 CSVs vs `c61e670`; 394 tests; ref-impl
equivalence on 7 cases incl. edge/attrs). `multi_tf_dual` 477s→59s (**8.1×**);
total replay 535s→111s (**4.8×**), wall 8m58s→1m52s.

**General rule (load-bearing for future perf work):** NEVER do per-cell
`.iloc[]` / `.at[]` reads in a loop on a DataFrame that carries objects in
`.attrs`. pandas deep-copies `attrs` on virtually every operation via
`__finalize__`; when `attrs` holds the imbalance/zone lists (as every per-sub
`trigger_df` does after `compute_imbalance`), any such loop becomes
catastrophic. Extract numpy arrays first — same lesson as "Pandas `.loc` Has
~35× Overhead vs Numpy Positional", **amplified** by the attrs deepcopy. When
hunting the next hotspot (e.g. `ImbalanceInstance.is_filled`, the chart export
path), check first whether it loops with `.iloc`/`.at` on a heavy-attrs df.

**Follow-up 2026-07-06 (same session) — the tax was DISTRIBUTED, so a systemic
fix beat whack-a-mole.** After range_label, a re-profile showed `deepcopy` was
still #1 (203s cumtime under cProfile) but now spread across ~67k
`__finalize__` calls from MANY pandas ops (`_box_col_values` / column boxing,
`_construct_result` / Series arithmetic, `astype`, `isna`, datetime accessor,
`_slice`, `take`, `concat`) throughout the per-sub downstream — not one loop.
Root: every pandas op on a working df deep-copies `df.attrs`, and attrs carry
the `imbalances` list. **Systemic fix: `ImbalanceInstance.__deepcopy__` returns
`self`** (it's frozen + read-only-by-convention; engine code only ever
reads/mutates the ORIGINAL instances — `compute_imbalance` creates them and each
working df pins the same list by reference — so pandas' transient `__finalize__`
copies are never read; sharing identity changes only cost, not values). One
method, no reader changes, kills the distributed tax across ALL downstream ops.
Plus numpy-ized `is_filled` (its `df.loc[idx,col]` per-candle loop = the ~35×
`.loc` scalar overhead). Combined: `multi_tf_dual` 58.6s→35.6s; total
110.8s→77.8s (**6.9× vs the original 535s**). Byte-identical: 21/21 CSVs, 394
tests, 2400-case `is_filled` equivalence. **Lesson: when a deepcopy tax is
spread across many pandas ops rather than one loop, make the heavy `attrs`
payload deepcopy-cheap (`__deepcopy__`→self on frozen/read-only objects) instead
of chasing each call site** — but only when you can prove engine code never
mutates a pandas-transient copy (validate with `/compare`).

---

## Base/inside-bar zone inner could land beyond the outer (inverted zone) — FIXED 2026-06-01

**Symptom:** a `base inside bar` KL zone rendered *above* its own anchor candle
— inner (0.58266) sat *above* the outer = base_high (0.58244), so the zone
detached from and sat outside the base. Surfaced on confluence `(0,0,1)` BOS at
anchor 1797.

**Root cause:** `find_base_threshold` built the inner from ±5 neighbour bodies
testing BOTH `o` and `c` with **no bound against the outer**. A neighbour body
*beyond* the outer (here the peak candle 1794, close 0.58266 > base_high
0.58244) could be selected as the inner → inversion. The candles that qualified
the *inside-bar pattern* (inside the anchor) were not the candles that built the
inner (the peak, above the anchor).

**Fix:** test only the neighbour's **inner-edge body point** (`min(o,c)` when
outer=base_high, `max(o,c)` when outer=base_low), **drop points beyond the
outer**, and take the 2nd such point closest to the outer. Inner is now
guaranteed within the outer, containing the base. Full rule in
`KL_ZONES_SPEC.md` "`find_base_threshold` inner — inner-edge rule".

**Scope of the change (verified by /compare):** surgical — only diverges from
the old logic when a neighbour's inner-edge point is beyond the outer, so a full
replay changed exactly ONE zone (the 1797 one); every well-behaved base/inside-
bar zone was byte-identical, and there was no structure/proximity/POI cascade.
**Follow-up (c) DONE 2026-06-20** — pass over the OTHER zone-forming candle
patterns for the same inversion class. Findings:
- **2-candle + star are inversion-safe BY CONSTRUCTION** — their inner is always
  an `o`/`c`/`mid_price` of a candle *within* the pattern window, and
  `compute_base_window_features` sets `base_low/base_high` = min/max over that
  *whole* window, so `inner ∈ [base_low, base_high]` ⊆ outer always. (No change;
  pinned by `tests/test_kl_zone_thresholds.py`.)
- **pinbar (`find_pinbar_threshold`) WAS inversion-capable** (its inner is a
  neighbour `o`/`c`, sourced from outside the base window, with no bound) → got
  an **inner-side bound** (drop candidates beyond the outer before the
  closest-neighbour pick). Deliberately NOT the base/inside-bar inner-edge rule:
  delegating pinbar to `find_base_threshold` was tried and **reverted** because
  the 2nd-closest-widening + ±5 pooling + body-bottom-only selection *over-widened*
  pinbar zones (H1 sid=1 cyc0 BOS @689: 0.58348→0.58298, 7.6→12.6 pips). Pinbar
  zones must stay tight (key off the pinbar's own body/tail). The bound is inert
  in the normal case → byte-identical. See `KL_ZONES_SPEC.md` "Pinbar-specific
  inner threshold".

---

## "base inside bar" means anchor ENGULFS neighbours, not nested-inside-prior (naming + knife-edge)

`identify_inside_bar_pattern` (kl_zones_v1) flags an anchor `"base inside bar"`
when **≥2 of its ±5 neighbours have their entire low–high range CONTAINED within
the anchor's range** — i.e. the **anchor is the larger, engulfing candle**. This is
the OPPOSITE of the conventional "inside bar" (a small candle nested inside the
prior). It's checked FIRST in `identify_base_pattern` (before 2-candle / pinbar /
star / plain `base`); its inner comes from `find_base_threshold` (same as plain
`base`).

**Knife-edge sensitivity:** the test compares full ranges, so a sub-pip wick on a
single neighbour flips it. Concrete (2026-06-07, NZD_USD M15): swing-high candle
1794 missed `base inside bar` only because neighbour 1793's low sat **0.2 pip**
below 1794's low; had it qualified, 1794's zone inner would route through
`find_base_threshold` instead of the 2-candle `"no base"` path and could shift.
This is current/intended behavior — noted because it's surprising and relevant to
the **(c) other-zone-pattern inversion pass** (pinbar / 2-candle / star) — DONE 2026-06-20 ("Follow-up (c) DONE" above).

---

## `bounded.reversal_idx` is the single source — don't re-derive reversal idx from a `market_state` mask in the bounded path (2026-06-01)

**Symptom:** the sub-reversal unified probe (then in `build_one_sid`; since Plan C
`entity_df_mutation._resolve_reversal_start`) drifted every
reversal-born start *later*, and in one cycle collapsed the start onto the
window edge → the reversal-born sid (and its child) were dropped. The probe's
`end_idx` was logged as ~600 candles *past* the actual reversal.

**Root cause:** I re-derived the probe's `end_idx` inline as
`bounded.df.loc[(market_state=="reversal")].index.max()`. Two defects:
- **Missing `& (structure_id == 0)` filter.** `compute_bounded_structure`
  passes `end_idx`, which triggers terminal stamping that marks rows *past*
  `end_idx` as `market_state="reversal"` with `structure_id=-1` (see its own
  comment). Without the structure_id filter the mask swept those phantom rows.
- **`.max()` on a single bounded structure.** Nothing overwrites rows after the
  reversal (no next structure), so the "reversal" state persists to the window
  end → `.max()` drifts to the edge.

**The real lesson (single source of truth):** `compute_bounded_structure`
already exposes the correct value as `bounded.reversal_idx` (`.min()` + the
structure_id filter) — and `build_one_sid` already used it 84 lines earlier for
the lifecycle cap. I re-computed (incorrectly) a value I already had in hand.
**Fix:** `reversal_end_local = int(bounded.reversal_idx)`. *(Plan C, 2026-09-20:
`_resolve_reversal_start` goes further and ASSERTS `bounded.reversal_idx == R - slice_begin`
against the sweep's `natural_reversal_idx` before probing, and the probe's bound is now
spelled `probe_end_idx`; `build_or_get_geometry` sets `sub.natural_reversal_idx =
bounded.reversal_idx + slice_begin` — the one canonical source, read by the sweep, the
record's `reversal` end candidate and the spawn rule.)*

**Why main's idiom didn't transfer:** `compute_structure` (main) uses
`rev_mask.index.max()` correctly because it (a) filters by `structure_id`, (b)
passes no `end_idx` (no terminal stamping), and (c) runs a *next* structure that
overwrites post-reversal rows. Copying the surface idiom into the bounded
single-structure context without re-checking those invariants is the trap —
the same class-2 "correct intent, untraced data-dependency across a seam" bug
as [[feedback-implement-against-docs]]. See also [[feedback-single-source-of-truth]].

**Generalize:** before deriving a value from raw df state, check whether the
function/result you already hold exposes it canonically. Re-derivation is where
bounded-vs-unbounded (and slice-vs-entity) invariant mismatches hide.

---

## Debugging Philosophy: Trace the Full Flow

**Principle:** When debugging why output differs from expectations or previous iterations, always review the full codebase and trace through the run_replay logic to understand how each step impacts the next. Never look at individual fragments or functions in isolation.

**Why this matters:**
- One small change can have **cascading effects** that completely change structures and events downstream
- A candle classification change → different patterns → different state transitions → different CTS/BOS timing → different zone boundaries
- Looking at just a function's behavior without understanding how it's called and what uses its output will be misleading

**Example (Week 7 debugging):**
- `is_special_maru` fix changed idx=707 from `normal` to `maru`
- This broke the `continuous` Pattern3 (normal + normal + maru) at 707-709
- Without Pattern3, reversal watch at idx=707 failed
- Reversal moved from idx=710 to idx=748 (38 candles later!)
- This shifted all of sid=1's timing, moving BOS from idx=728 to idx=826
- Root cause was only found by tracing: candle classification → pattern detection → state machine → reversal trigger → structure creation

**Approach:**
1. Run replay and capture the full event stream
2. Compare events between "before" and "after" states
3. Find the FIRST divergence point (not the symptom, the root cause)
4. Trace backward: what feeds into that divergence?
5. Trace forward: how does that divergence cascade?

---

## Debugging Philosophy: Understand Before Fixing

**Principle:** It's not about simply making a fix to get the right answers/values. It's more important to understand **why** it was wrong in the first place so we implement the right fix and get the right answers the correct way.

**Why this matters:**
- A "lucky fix" that happens to produce correct output may mask deeper issues
- Without understanding the root cause, similar bugs will reappear elsewhere
- The fix itself might be wrong even if the output looks correct (e.g., fixing sid 1 by accidentally modifying sid 0)
- Future development builds on current understanding — wrong mental models compound

**Approach:**
1. Before changing code, articulate *why* the current behavior is wrong
2. Trace the logic to find the exact point where expected != actual
3. Verify the fix addresses the root cause, not just the symptom
4. Confirm the fix doesn't have unintended side effects on other parts

---

## Multi-Structure Start Detection (Exception 1 & 2)

> **⚠ Step 4 (2026-06-20) — this section + the next ("Bounded Probe + Same
> structure_id") describe a DELETED path (history, kept for the lessons).**
> `compute_structure` (H1 main) no longer uses Scenario 2 / Exception 1 /
> Exception 2 for reversals — it migrated to `unified_probe` + scan-from-start
> (the same path subs use; MARKET_STRUCTURE_SPEC "Per-reversal continuation").
> The Exc1/Exc2 + bounded-probe-keep behavior below lived on only in
> `compute_structure_from_start` and `compute_structure_scenario_3` Phase 2,
> both deleted 2026-09-30 (no production caller). Three Step-4 gotchas for the
> NEW main path:
> - **`reversal_start_idx == reversal_confirmed_idx`** — the per-sid reversal
>   mask `(market_state=="reversal") & (structure_id==sid)` matches **exactly one
>   candle** (the reversal apply candle). MS sets REVERSAL state at one candle then
>   breaks; the terminal forward-stamp floods `market_state` forward but NOT
>   `structure_id`, so later rows are excluded by the sid filter. The old dual
>   names were vestigial — `compute_structure` now uses the single `.min()` apply
>   idx (WARNs, doesn't crash, if the invariant is ever violated).
> - **`unified_probe` must be imported LOCALLY inside `compute_structure`** —
>   `unified_probe.py` imports `_make_market_structure`/`_pip_size_from_pair` from
>   `structure_engine`, so a top-level import is circular. (Same reason
>   `entity_df_mutation` imports it inside functions.)
> - The reversal probe's `end_idx` = that single reversal apply idx (supreme
>   bound); the reversed structure runs UNBOUNDED to its own next reversal.

**Problem:** After sid N reversal, determining the correct start_idx for sid N+1.

**Flow:**
1. **Exception 1** (in `identify_start.py`): Check if any candle after last confirmed CTS but before reversal has higher high (uptrend) or lower low (downtrend). If so, override start_idx to that extreme.
2. **Exception 2** (iterative probe in `structure_engine.py`): Always runs regardless of Exception 1. Starts from Exception 1's override start_idx if it triggered, or from base last CTS idx if it didn't. Runs a bounded "probe" (dry run) of MarketStructure from candidate to reversal_confirmed. If CTS established AND price reached near CTS zone outer bound (within 10 pips of inner), discard the probe and re-probe from the exception candle. Iterate until no exception triggers or max 10 iterations.

**Key insight:** Probes run on a **copy** of df with `end_idx` parameter.
- **No exception ever triggered:** Keep the first probe's data (events + levels + df), continue from `reversal_confirmed_idx + 1`.
- **Any exception triggered:** Discard ALL probes. Use the settled `exc2_candidate` as `start_idx` in the outer loop, which runs a full unbounded MarketStructure from there.

---

## Bounded Probe + Same structure_id in Outer Loop = Fresh Run

**Problem:** Exception 2 probes run with `end_idx=reversal_confirmed_idx`. After the probe, the outer `compute_structure` loop continues with the same `structure_id`. If you "keep" a bounded probe's data and then `continue` the outer loop, the outer loop runs a **new** `MarketStructure` for the same sid from `reversal_confirmed_idx + 1` — this is a fresh run that doesn't know about the probe's CTS/BOS.

**When this is correct:** When no exception triggered, the probe is the authoritative data for the portion up to `reversal_confirmed`, and the outer loop's fresh run from `reversal_confirmed + 1` independently continues the structure.

**When this is wrong:** When an exception triggered and you re-probed, keeping the re-probe (bounded) and continuing the outer loop means sid N+1 effectively starts fresh from `reversal_confirmed + 1`, losing the re-probe's context. The correct behavior is to **discard** all probes and let the outer loop run a full unbounded structure from the settled start.

**Rule:** If any exception triggered during iterative probing, never keep the probe. Always discard and pass the settled candidate to the outer loop.

---

## `_initial_bos_before_first_cts` Must Respect `start_idx`

**Bug:** When MarketStructure starts from non-zero `start_idx`, the window for finding the initial BOS extreme was `self.df.iloc[0:cts_idx]` — looking back to index 0 instead of `start_idx`.

**Symptom:** First BOS for sid 1 appeared at wrong index (e.g., 652 instead of 689).

**Fix:** Change to `self.df.iloc[self.start_idx:cts_idx]` and offset the result: `bos_idx = self.start_idx + rel`.

---

## Isolation Principle for Multi-Structure Debugging

**Rule:** When fixing issues in sid N+1, **never modify data for sid N** (events, df columns, zones) prior to reversal.

**Why:** sid 0 events are already committed to `all_events`. Changing BOS/CTS event structure (e.g., switching from anchor idx to apply_idx) affects ALL structures, not just the one being debugged.

---

## Event Metadata Should Include structure_id and struct_direction

**Why:** Downstream consumers (charting, zone derivation) need to know which structure an event belongs to. Without this metadata, filtering by structure_id requires fragile df lookups.

**Events that need this:** STATE_CHANGED, RANGE_CONFIRMED, RANGE_UPDATED, RANGE_RESET, RANGE_BREAK_CONFIRMED.

---

## DataFrame Columns Get Overwritten by Subsequent Structures

**Problem:** When processing sid N+1, columns like `market_state`, `structure_id`, etc. are overwritten. After sid 1 runs, querying `df[df["market_state"] == "reversal"]` for sid 0 returns **empty** because those rows now have sid 1's values.

**Symptom:** Range rectangles or zones for sid 0 extend past reversal because the code couldn't find the reversal point.

**Solution:** Use **events** instead of df columns for cross-structure queries. Events are appended (not overwritten) and preserve metadata like `structure_id`. Example:
```python
# BAD: df columns overwritten
rev_mask = df["market_state"] == "reversal"  # Empty for sid 0!

# GOOD: events preserved
rev_events = [ev for ev in events if ev.type == "STATE_CHANGED" and ev.meta.get("to") == "reversal"]
rev_by_sid = {ev.meta["structure_id"]: ev.idx for ev in rev_events}
```

---

## Range Event Sort Order for Charting

**Problem:** Range events must be sorted carefully for correct rendering:
1. RANGE_STARTED's `ev.idx` / `meta["confirmed_at"]` is its MOMENT, `meta["range_anchor_idx"]` its logical start (MS's
   range start — `start_idx` / `confirm_idx` until PLAN_N N2)
2. RANGE_UPDATED events may occur between the anchor and the moment (the label path's back-fill, emitted after it)
3. RANGE_RESET at idx N may coincide with a RANGE_STARTED anchored at N — or FOLLOW the anchor: a pullback- /
   proximity-created range is anchored at the CTS anchor, which can precede the breakout that reset the previous range
   (PLAN_N N5)

**Solution:** `export_plotly._range_events_chart_order` (one helper for the box and hover-line builders):
```python
# Priority: RANGE_RESET=0, RANGE_STARTED=1, RANGE_UPDATED=2
# RANGE_RESET must come BEFORE RANGE_STARTED at the same key (close old before open new)
# RANGE_STARTED sorts at its anchor (to process before the RANGE_UPDATEDs in its window), but never before R —
# the latest same-structure RANGE_RESET emitted before it with R <= ev.idx
key = range_anchor_idx if R is None else max(range_anchor_idx, R)     # RANGE_STARTED
key = ev.idx                                                          # RANGE_RESET / RANGE_UPDATED
```

**Why this matters:** Without correct sort order, a new range may be immediately closed by a RANGE_RESET that should have closed the *previous* range.

**And record state at the SAME key you replay at** (the PLAN_N hover follow-up, 2026-10-12): the hover-line builder
replayed in this order but snapshotted at each event's `ev.idx`, so a STARTED (replayed at its anchor) wrote its
snapshot at its moment BEFORE the events between its anchor and its moment had applied — another structure froze as of
the anchor, and the range's own confirm candle showed its anchor-time state (16 stale candles on the reference window).
`_range_events_with_replay_idx` hands each event its replay candle; the hover pass snapshots there.

---

## Fib State Storage: Key by (structure_id, cycle_id) Not Just structure_id

**Problem:** When tracking Fib states per cycle, keying by `structure_id` alone causes old cycle states to be overwritten when a new cycle starts.

**Symptom:** Fib lines for earlier cycles don't extend to their correct final CTS because the state was replaced by the next cycle's state.

**Solution:** Use a tuple key `(structure_id, cycle_id)` for the `_fibs` dictionary:
```python
# BAD: Old cycle state lost when new cycle starts
self._active_fibs: Dict[int, FibState] = {}  # {structure_id: state}

# GOOD: Each cycle's state preserved
self._fibs: Dict[tuple, FibState] = {}  # {(structure_id, cycle_id): state}
```

**Why this matters:** For charting, we need each cycle's final locked state to draw Fib lines correctly. With single-key storage, only the most recent cycle's state is available.

---

## Scenario 1 Revert: Zone Touch Direction

> RETIRED with the H1-main fib logic (PLAN_I S4, 2026-10-08 — `zones/CROSS_CYCLE_FIB_SPEC.md` Appendix A). Kept as a
> lesson.

**Problem:** When checking if BOS_1 "touches" the prev BOS zone, the comparison direction depends on zone type.

**Gotcha:** For a buy zone (bullish prev structure), the outer threshold is the BOTTOM. "Touching" the zone means price is AT OR ABOVE the outer (crossing into the zone from below).

**Correct logic:**
```python
if prev_sd == 1:  # Buy zone - outer is bottom, zone sits ABOVE
    return bos1_price >= prev_bos_outer  # Touch = at or above
else:  # Sell zone - outer is top, zone sits BELOW
    return bos1_price <= prev_bos_outer  # Touch = at or below
```

**Symptom if wrong:** Scenario 1 doesn't revert when it should (or vice versa).

---

## FibState: Check Both `active` AND `locked` for IC Detection

**Problem:** When finding IC candidates for POI zones, a Fib that has been "locked" (CTS confirmed) is still valid for IC detection, but the code only checked `fib_state.active`.

**Gotcha:** A locked Fib means CTS was confirmed — the bounds are finalized but the Fib is still valid for zone creation. Once locked, `active=False` but the Fib should still produce POI zones.

**Wrong:**
```python
if not fib_state.active:
    return []  # Misses locked Fibs!
```

**Correct:**
```python
if not (fib_state.active or fib_state.locked):
    return []  # Valid if active OR locked
```

**Symptom if wrong:** POI zones missing for cycles where CTS was confirmed before the current candle.

---

## POI Zone End Time and Status Must Be Calculated

**Problem:** POI zone `end_time` and `status` must be derived from events, not left as defaults.

**End Time Priority (must implement all):**
1. **Reversal:** All zones for the structure end at `reversal_confirmed_idx`
2. **New CTS:** Cycle N zones end when CTS_N+1 is established
3. **No event:** Zone extends to chart end (`end_time = None`)

**Status Logic:**
- If `end_idx is not None`, status MUST be `"inactive"` (zone has ended)
- Only zones with `end_idx = None` AND current cycle AND active Fib can be `"active"`

**Wrong:**
```python
# Status ignores end_idx
status = "active" if is_current and fib_state.active else "inactive"
```

**Correct:**
```python
if end_idx is not None:
    status = "inactive"  # Zone has ended
else:
    status = "active" if is_current and fib_state.active else "inactive"
```

**Symptom if wrong:** Zones extend to chart end instead of stopping at reversal/next CTS, or zones show as "active" with full opacity when they should be faded.

---

## Legacy vs Pipeline Data Divergence

**Problem:** `structure_v1.py` (fractal swing detector) was a legacy module that computed structure levels independently from the pipeline's CTS/BOS state machine. The debug CSV exports used legacy data while charting used pipeline data, making CSV-to-chart comparisons unreliable.

**Symptom:** Structure levels in the CSV didn't match what the chart showed — different indices, different prices, different zone boundaries.

**Resolution:** Removed `structure_v1.py` entirely. Debug CSVs now export from `res.structure` (pipeline data), ensuring CSV and chart always agree.

**Lesson:** When two code paths compute the same concept (e.g., "structure levels") from different sources, they WILL diverge over time. Consolidate to a single source of truth early.

---

## Star Pattern Window: Centered on Anchor, Not Forward-Looking

**Problem:** The old `compute_base_features` used a **forward-looking** window for star patterns, which was incorrect.

**Old (wrong) logic:**
```python
# Forward-looking: anchor is FIRST candle of 3-candle window
star0 = row[anchor]        # maru/normal
star1 = row[anchor + 1]    # pinbar (middle)
star2 = row[anchor + 2]    # maru/normal
```

**Correct logic:**
```python
# Centered: anchor is MIDDLE candle (must be pinbar)
idx1 = anchor - 1    # maru/normal
idx2 = anchor        # pinbar (the BOS/CTS candle)
idx3 = anchor + 1    # maru/normal
```

**Why forward-looking was wrong:**
- The star pattern should center on the BOS/CTS anchor candle
- In a star pattern, the anchor IS the pinbar — the anchor being the BOS/CTS **anchor** candle the zone is built from (`BOS_CONFIRMED.meta["bos_anchor_idx"]` / `CTS_CONFIRMED.meta["cts_anchor_idx"]`, `kl_zones_v1.derive_kl_zones_v1`), NOT a confirmation candle
- Forward-looking incorrectly made the anchor the first maru/normal

**Symptom:** Zones incorrectly identified as "no base star 2nd big" when the anchor wasn't actually part of a valid star pattern. Example: anchor=710 (normal) was matched with 711 (pinbar) + 712 (normal), but the correct check should be 709 + 710 + 711 which fails because 710 isn't a pinbar.

**Resolution:** Base patterns are now identified on-demand with structure-aware context, using centered windows for star patterns.

---

## df Event Columns Can Miss Events Within a Single Structure

**Problem:** The `cts_event` and `bos_event` df columns are one-shot markers that get cleared by `_write_df_row` on the next step. If another operation (e.g., range detection) runs on the same candle after the event is emitted, the marker can be overwritten before the final df snapshot.

**Example:** idx=903 had a `CTS_UPDATED` event (visible in structure_events and structure_levels CSV) but the df column showed `nan` because range processing cleared it.

**This is distinct from the cross-structure overwrite hazard** — that's about sid N+1 overwriting sid N's rows. This is about events being lost *within* the same structure.

**Rule:** Always use the events list (or `_structure_events.csv`) for event comparisons, never df columns like `cts_event`/`bos_event`. The df columns are useful as quick visual indicators but are not authoritative.

---

## Reading a Saved Chart Back: Plotly Encodes Numeric Arrays as Base64

**Context:** verifying a chart-rendering change by reconstructing what was
actually drawn from `artifacts/charts/*.html` (see WORKFLOWS "Verifying a
chart-rendering change").

Plotly serialises numeric arrays in the embedded `Plotly.newPlot(...)` payload
as `{"dtype": "f8", "bdata": "<base64>"}` — **not** as JSON lists. Which
attributes get encoded varies by trace: on our charts `customdata` and
datetime `x` on line traces stay lists, while candlestick `x` / `high` / `low`
/ `close` and line `y` are encoded. The failure is silent and destructive:

```python
for x, hi in zip(tr["x"], tr["high"]):   # tr["high"] is a dict
    ...                                   # zip iterates its 2-3 KEYS -> loop runs twice
```

`zip` over a dict yields its keys, so the loop silently truncates to 2-3
iterations instead of thousands and the resulting map is nearly empty (the
symptom is a downstream `KeyError` on a timestamp that IS in the chart, or an
analysis that reports "nothing found"). Decode first:

```python
import base64, numpy as np
def arr(v):
    if isinstance(v, dict) and "bdata" in v:
        return list(np.frombuffer(base64.b64decode(v["bdata"]), dtype=np.dtype(v.get("dtype", "f8"))))
    return v
```

Also normalise timestamps before using them as dict keys: candlestick `x`
comes back tz-NAIVE (`'2025-11-16T22:00:00.000000000'`) while line-trace `x`
is tz-AWARE (`'2025-11-21T15:30:00+00:00'`), so `pd.Timestamp(x)` of the two
never compares equal. `engine_v2/debug/chart_census.py` only reads `name` /
`customdata` so it is unaffected — any new chart-reading tool is not.

## A hover-format change breaks the chart-reading debug tools silently (2026-10-23)

**Problem:** `engine_v2/debug/chart_census.py` keyed its per-sub census on hover CONTENT — positional `customdata`
slots (KL / POI / sub dots) and a regex on the wave-candle hover text. The BOS / CTS dot hover (`ab2fcc1`, 2026-10-22)
turned the dot keys into hover strings, the KL / POI zone hover (`56bb20d`, 2026-10-23) made the census CRASH
(`IndexError` on the new 10-slot KL customdata), and the 2026-09-30 `Role:` line had already made every M15
wave-candle key `?`. Nothing ran the census on those figure-only saves, so it went unnoticed until the wave-candle
hover spec touched the same regex.

**Fix:** the census reads every format to one string key `(parent_sid, parent_cycle, sub_id)` — the identity lines
`sub_id=X | cycle_id=Y` + `first record: lens=… | parent_sid=P | parent_cycle_id=C` since 2026-10-22 / 23, the
old positional ints before. Check: `chart_census.py <S_S3 chart> <current chart>` → every delta 0 across all four
hover edits.

**Rule:** a change to a hover's text or customdata layout re-runs `chart_census.py BASE CUR` on both M15 charts as
part of its figure-only check (a crash or a `?` key is the tool, not the engine), and grep
`engine_v2/debug/` + `plans/*/` tools for the old strings it removes. Redirecting its output to a file on Windows
needs `PYTHONIOENCODING=utf-8` (a `→` trace name, e.g. `M15 PB→BOS`, raises `UnicodeEncodeError` in cp1252 —
the tool, not the figure).

## A sub's end is pool-wide — a lens's own records can disagree with it (2026-10-24)

**Problem:** a unique sub ends at the §17.5 winner over ALL its records, on any lens, but each M15 chart only
receives its own lens's TriggerRecords (`attrs["triggers"]`). The replacement break looked up the replacer in THIS
lens's records, the one ending at the sub's end: confluence sub `2639/−1` ended at 3491 through its COUNTER record
(replaced by `3304/−1`), while its confluence record ran on to 3589 — no confluence record ends at 3491, so the
confluence chart drew 3047 → 3490 straight while counter broke at 3304. The mirror case: counter sub `3304/−1` is
replaced by the confluence-only `3760/−1` — no counter record names any replacer. Both appeared only after PLAN_R step
2 created subs whose records end on different lenses.

**Fix:** the sweep keeps the winning record's replacer on the sub (`PooledStructure.ended_by_sub_id`), the projection
carries it and its anchor to `SidRecord.meta`, and the chart reads that (CHARTING_SPEC "Replaced subs run through one
more point").

**Rule:** a fact about the SUB (its window, end reason, replacer) is read from the sub (`SidRecord` / the pool),
never re-derived from one lens's records — those are per-lens instances with their own ends; a lens record's
`end_idx` equals the sub's end only on the lens that ended it.

## Chart JS: Plotly Replaces `_fullLayout.xaxis`, and Pans by Clock Time Across Rangebreaks (2026-10-27)

Two traps met building the control bar (`charting/chart_controls.js`, CHARTING_SPEC §14), both in its prototype:

- **`gd._fullLayout.xaxis` is a NEW object after a full relayout** (e.g. a `shapes` update, which the idx highlight
  does). A script that kept a reference to the axis read the old one's stale range: `+` / `-` / the wheel / the price
  re-fit all worked from the initial view. Rule: look the axis up at each use (the script's `X()`), never cache it.
- **Pan moves the axis by clock time, not by candles.** On a chart with rangebreaks (weekends, holidays) a drag across
  a gap shrank the window (97 → 82 candles) or stuck it at the Christmas break. The fix: on release, re-set the window
  in CANDLE space — the same candle count, shifted by the candles dragged across (measured: H1 idx 300 252..348 →
  228..324 → back to 252..348; Christmas 603..699 → 579..675 → back).

Also: the imbalance candles are separate candlestick traces (`imbalance:bullish` / `imbalance:bearish`), so a script
reading the candles from the `OHLC` trace alone misses them (H1 idx 651 is one) — the bar ships its own candle table
from the frame (`export_plotly._chart_controls_cfg`).

## Plotly Hover on Vertical Lines Requires Multiple Data Points

**Problem:** `go.Scatter` with `mode="lines"` only triggers hover near actual data points, not at intermediate positions along the line segment. A vertical line with only 2 points (top and bottom) only hovers when the cursor is at the very top or bottom.

**Fix:** Spread multiple evenly-spaced y-values (e.g., 12 points) along the vertical line so hover targets exist throughout its height:
```python
_n_pts = 12
_y_pts = [y_min + i * (y_max - y_min) / (_n_pts - 1) for i in range(_n_pts)]
fig.add_trace(go.Scatter(x=[time] * _n_pts, y=_y_pts, mode="lines", ...))
```

**This does NOT affect horizontal lines** — horizontal hover traces work fine with 2 endpoints because the cursor naturally moves along the x-axis.

---

## WVMI Weight Defaults to 0.7, Not 1.0

**Problem:** `_compute_last_wave_weight` returns 1.0 only for specific candle type + size combinations. The default is 0.7 (not 1.0).

**Weight tiers:**
- **1.0** — `is_big_normal_as0 AND (maru OR normal)`, or `is_big_maru_as0 AND pinbar AND pinbar_dir != wave_dir`
- **0.5** — `round(body_pct * 100) <= 10` (doji-like)
- **0.7** — everything else (default)

**Gotcha:** If you see momentum values that seem "too low", check the weight tier. A large-volume candle with weight 0.7 produces lower momentum than expected.

---

## Wave Candle Lookback Window Differs by Cycle

**Problem:** BOS BIB backward fallback uses different lookback windows depending on cycle:
- **cycle 0:** 15 candles (early structure, less price history)
- **cycle 1+:** 50 candles (more history available, pullback can be further back)

**Gotcha:** If a wave candle appears "too far back" from the anchor, it's likely cycle 1+ using the 50-candle window. If it's "missing" in cycle 0, the 15-candle window may be too narrow.

---

## Wave Candle Selection: BOS vs CTS Use Different Metrics

**BOS zones** (both BIB and non-BIB) select last pullback by **closest to outer bound** — the candle whose close is nearest the zone's outer threshold wins, regardless of time order.

**CTS zones** select last breakout by **first qualified candle closing within the zone** — temporal order wins. The (non-BIB) search window is `[max(pattern_anchor_idx, cts_anchor_idx - 5), cts_anchor_idx + 5]` — it starts at `CTS_ESTABLISHED.meta["pattern_anchor_idx"]` (the breakout pattern's FIRST candle — not necessarily the extreme (it is when the first candle holds it; 0 of 34 on the reference window)), or at `cts_anchor_idx - 5` if that is LATER (or the cycle has no `CTS_ESTABLISHED`); `cts_anchor_idx` is the zone's anchor, the CTS anchor at confirmation (`_cts_non_bib_last_breakout`).

**Gotcha:** When debugging wave candle selection, check which zone type it is first. BOS uses distance metric, CTS uses first-match.

---

## Sub charts can show CTS wave candles even though sub KL zones are BOS-only

**Symptom:** an M15 sub chart renders a `CTS.first`/`CTS.last` wave candle (e.g.
the LB at idx=4082 from `M15.counter` sid=0 cyc=1 in 2025-12→2026-01) and you
go looking for the parent CTS KL zone to cross-reference — but the sub's KL
zone list (and KL CSV) only contains `BOS` rows. Confusion: "where did the CTS
wave candle come from if there's no CTS zone?"

**Mechanism:** the orchestrator derives the **full** BOS+CTS zone set
internally (`derive_kl_zones_v1(..., source_kinds=None)`), feeds it to
`compute_wave_candles` so wave candles see both kinds, and **then** narrows
the returned/charted zone list with the caller's `source_kinds` filter. For
sub callers (`pooled_structure_build.project_to_window`, `source_kinds=("BOS",)`;
was `entity_df_mutation.build_one_sid` before Plan C) that filter is `["BOS"]`, so
the chart-visible KL zone list drops CTS — but the wave candles already
computed off those CTS zones survive and render. See
`pipeline/orchestrator.py:86-108` for the in-code comment.

**Practical:** if you need the source CTS zone bounds for a sub wave candle,
either (a) re-derive the unfiltered zone set, or (b) read the CTS
anchor from the structure events — the CTS KL zone is anchored at
`CTS_CONFIRMED.meta["cts_anchor_idx"]` (the CTS anchor at confirmation), the
same source the zones came from. That equals the same cycle's `CTS_ESTABLISHED.meta["cts_anchor_idx"]`
only when no `CTS_UPDATED` moved the anchor (7 of the 30 `CTS_CONFIRMED` rows on the
reference window — 6 of 25 unique cycles; see ARCHITECTURE.md "`ev.idx`
convention"), and `CTS_ESTABLISHED.meta["pattern_anchor_idx"]` is the breakout pattern's
FIRST candle — not necessarily the extreme (it is when the first candle holds
it; 0 of 34 on the reference window) — ARCHITECTURE.md "`ev.idx` convention".

**Related:** the hover now names the kind and role (`CTS zone: sub_id=7 cycle=0` /
`Role: LB (last breakout)`), so a CTS line is recognisable on the chart. Until
2026-09-30 all 3 hover sites hardcoded "BOS zone:" (55 of 110 labels wrong on the
reference window); the one builder is `wave_candles.wave_candle_hover_lines`.

---

## CTS BIB Last Breakout: Pattern Scan-Back for CTS_ESTABLISHED

**Problem:** In `_cts_bib_last_breakout`, when the CTS_ESTABLISHED event candle is a direct match (qualified + wick enters zone + closes within zone), the algorithm returned it immediately. But the event candle — the walk's `ev_idx` = the CTS anchor `ef.cts_anchor_idx(ev)` (a location walk; `ev.idx` itself is the moment since Plan E E4a) — is the pattern-span **extreme**, never before `meta["pattern_anchor_idx"]` — usually the pattern's last (apply) candle (31 of 34 `CTS_ESTABLISHED` rows on the reference window), sometimes an interior one (M15 sub 0 cycle 2: anchor 1223 in span 1221..1224; ARCHITECTURE.md "`ev.idx` convention"). Either way, earlier candles in the pattern may also close within the zone and better represent the initial breakout moment.

**Example:** CTS_ESTABLISHED anchored at 636 with `pattern_anchor_idx=634` (pattern=one_maru_continuous spans 634-636). idx=635 is a qualified maru that also closes within the zone, but the old code returned 636 without checking.

**Fix:** When the CTS_ESTABLISHED event candle matches, scan from `meta["pattern_anchor_idx"]` forward to `ev_idx` (exclusive). The key is on every CTS_ESTABLISHED and is read by direct index (LANDMINES "Event Contract Rules" rule 3) — test the type FIRST, because the walk list also holds `CTS_UPDATED`, which does not carry it. Return the first qualified candle closing within the zone. If none found, fall back to the event candle.

```python
if ev.type == "CTS_ESTABLISHED":
    pattern_anchor_idx = int(ev.meta["pattern_anchor_idx"])
    for j in range(pattern_anchor_idx, ev_idx):
        if j not in df.index:
            continue
        if _is_qualified(df, j, bo_dir) and _closes_within_zone(df, j, zone):
            return j
return ev_idx
```

**Why only CTS_ESTABLISHED:** it is the only CTS event whose meta carries `pattern_anchor_idx` (the pattern's first candle — where the scan-back starts). A raw-path `CTS_UPDATED` (`via="replay_raw"`) is a single-candle wick extension with no pattern at all. A pattern-path `CTS_UPDATED` (a breakout while the cycle is still unconfirmed) DOES carry pattern info — the pattern name in `via` — but records no `pattern_anchor_idx` (only its apply candle `confirmed_at`, since Plan E E3·0) (36 of 425 `CTS_UPDATED` rows on the reference window are pattern-path since 2026-09-27; 37 of 426 before — the removed one was a same-candle tie of a raw update), so there is no pattern start to scan back from.

---

## Zone Proximity Trigger: Scan Starts AT CTS_CONFIRMED Candle

**Rule:** `check_zone_proximity` scans starting at the CTS_CONFIRMED candle
itself (`ev.meta["confirmed_at"]`, NOT `+ 1`). The CTS_CONFIRMED candle is
the candle that confirmed the CTS via pullback pattern — past the pullback
extreme — (or, under dual confirmation, the sd-zone proximity candle — then no
pullback has happened yet; 2 of 30 `CTS_CONFIRMED` rows on the reference
window, `meta["confirmation_method"] == "sd_zone_proximity"`), so it's a valid
first candle to evaluate proximity. The first
sd-direction proximity match captures the post-pullback retracement (or,
in some cases, may fire on the confirmation candle itself).

**Earlier mistake to avoid:** scanning from `CTS_ESTABLISHED + 1` was
incorrect because CTS_ESTABLISHED sits at the CTS anchor (the pattern extreme; its
moment — `ev.idx` since Plan E E4a — is the breakout's apply candle, at most
5 candles later) — between that candle and CTS_CONFIRMED, the entire pullback
unfolds. Any proximity
match during that window is the pullback itself, not a post-pullback
retracement (this was the original `check_proximity_activation` design
intent, kept under the new naming).

**Lesson:** When designing proximity/trigger checks relative to structure
events, carefully consider what phase of the cycle the event occurs in.
CTS_ESTABLISHED ≠ CTS_CONFIRMED in terms of where price is relative to
zones.

---

## Zone Proximity Trigger: Scan Window Must Be Bounded by Zone Activity

**Problem:** The proximity scan must stop when the cycle's zones become inactive. Without a scan end boundary, the scan can continue past the cycle boundary and find proximity matches that belong to a different cycle.

**Example:** sid=0 cycle=1 had CTS_CONFIRMED at idx=640 and BOS_CONFIRMED for cycle=2 also at idx=640. The scan window was empty [641, 639] — correctly skipped. Without the boundary, the scan would have continued to idx=710 and found a match that belonged to structure 1.

**Key boundaries:**
- Next BOS_CONFIRMED for `(sid, cycle_id + 1)` — its moment `meta["confirmed_at"]` (`== .idx` since Plan E E4b), not its anchor `meta["bos_anchor_idx"]` (a location) → current cycle zones become inactive
- the sid's REALISED reversal, the `STATE_CHANGED(to=reversal)` candle (`compute_reversal_idx_by_sid`, since 2026-09-28) → scan window ends (`zone_proximity.py`, `reversal_idx_by_sid`; the scan stops at `reversal_idx - 1`). NOT a `REVERSAL_CANDIDATE`'s `meta["apply_idx"]` (one source for "reversed at"; until PLAN_Y stage 2 S8 it was a SCHEDULED apply — since then the candidate is written on the deciding candle, so the two agree): the old cap took the sid's LAST candidate, so a candidate discarded by its watch expiry capped every later cycle below its own scan start (no triggers, no WVMI gate record) and a step-anchor reversal realising earlier let the scan run past it — `tests/test_zone_proximity_reversal_cap.py`

**Also:** Within the scan window every POI of the cycle counts at each candle, like the BOS KL zone (PLAN_Q, 2026-10-14 — the user: "I would like POI to be treated exactly like a KL zone"; before it only an ACTIVE POI counted, per its activation history, and originally `confirmed_idx <= candle <= end_idx`). The BOS KL zone is throughout-active. The CTS KL zone (used for opp_sd triggers) is also throughout-active within this window — `CTS_(n+1)_ESTABLISHED`, which deactivates CTS_n zone, fires exactly AT `next_BOS.confirmed_at` (its moment `meta["confirmed_at"]` is the same apply candle by construction — and its `.idx` since Plan E E4a; its CTS anchor `meta["cts_anchor_idx"]` can be earlier — ARCHITECTURE.md "`ev.idx` convention"), so within `[CTS_n_conf, next_BOS.confirmed_at - 1]` the CTS_n zone is still alive.

---

## Auto-Extend Index Shift: `fetch_history_with_auto_extend` vs `get_history`

**Problem:** `run_replay.py` uses `fetch_history_with_auto_extend` which extends the start date backward (e.g., Dec 1 → Nov 15) to ensure enough candle history for features. Using plain `get_history(CONFIG.pair, CONFIG.timeframe, CONFIG.start, CONFIG.end)` directly produces different indices for the same candle.

**Symptom:** When debugging wave candle selection in a standalone script, all indices were shifted ~240 candles compared to the replay output.

**Rule:** Always use `fetch_history_with_auto_extend` (or replay output data) when investigating candle indices. Never load data with `get_history` directly unless you account for the index offset.

---

## A Frame Classified Without Its Floor Seed Gets Other Candle Types (PLAN_U U2, 2026-10-28)

**Problem:** the pinbar body floor is rolling — each candle's floor = the p90 of the bodies of the 90 most recent pinbars before it (`features/pinbar_body_floor.py`). A replay fills the first windows with the history fetched BEFORE the frame (`run_replay.fetch_floor_seed`: `[floor_seed] H1: …` / `M15: …` in the log). `apply_candle_classification(df)` / `prepare_lower_tf_data(df)` / `run_pipeline(df)` without `floor_seed(s)=` classify with frame-only windows: no floor until the frame's 90th pinbar.

**Symptom:** a standalone script that re-classifies a replay window gets other candle types on the frame's first candles — on the reference window H1 idx 0–211 and M15 0–220 have no floor (measured, PLAN_U §8 A8), so some of the replay's floor pinbars are marus / normals there, and every pattern / CTS / zone that reads them can move. **Since PLAN_U U3 (the final window, 2026-10-28) the difference also runs PAST that stretch** — the unseeded run's demotions differ, so its windows differ until they converge with the seeded ones: H1 floors differ on idx 220–522 and 3 more candle types up to idx 384; M15 floors on 239–357 (no type). The natural window had none (`plans/qa_pinbar_floor_inputs/u3_frame_only.txt`). So "skip the first ~200 candles" is NOT a safe workaround. (The seed guard's convergence rule, PLAN_U U3b, makes the SEEDED floors independent of where the seed starts; it does nothing for a frame without a seed.)

**Rule (a pandas CSV round-trip, PLAN_U U3b 2026-10-28):** comparing a recomputed float column with a saved CSV's, read it with `pd.read_csv(…, float_precision="round_trip")` or compare the CSV text fields — the default C parser is not round-trip exact: on S_U3's H1 `*_final.csv` it read some `pinbar_body_floor` values 1 ulp off what was written, and an exact compare first said the floors DIFFER (`qa_pinbar_floor_inputs/u3b_guard_check.py`). Same for byte-equality claims between two saves: `cmp` / md5 the files, never parse-and-compare.

**Rule:** reproduce a replay's classification with its seeds — `fetch_floor_seeds(pair, timeframe, first_time, lower_timeframes)` and `run_pipeline(df, floor_seeds=…)` / `prepare_lower_tf_data(m15, floor_seed=…)` (`debug/zone_proximity_diag.py`, `debug/probe_fc_finalize.py` do), or read the replay's own outputs (the H1 `*_final.csv` has `pinbar_body_floor` per candle). The seed is fetched before the frame's FIRST candle, so it also depends on the auto-extend (the entry above).

---

## CTS_CONFIRMED `ev.idx` Is the Confirmation Candle, Not the CTS Anchor

**Problem:** `CTS_CONFIRMED` events have `ev.idx` set to the **confirmation candle** (where the pullback — or, under dual confirmation, the sd-zone proximity — confirmed the CTS level), not the CTS anchor candle (where the high/low was set). The anchor candle index is in `ev.meta["cts_anchor_idx"]`.

**Example:** H1 CTS anchor at idx=652, pullback confirmed at idx=683. `CTS_CONFIRMED` event has `ev.idx=683` and `ev.meta["cts_anchor_idx"]=652`.

**Symptom:** Two known bites. (1) Mapping CTS to lower TFs (UC1 trigger): using `ev.idx` started the M15 structure 31 candles too late. (2) `first_confluence` (var 1) probe `end_idx`: the spec said "parent CTS_CONFIRMED idx", which was read as `ev.idx` (the confirmation candle) — over-extending the probe window past the CTS and shifting the confluence sub's validated start. Fixed 2026-05-26 to use `cts_anchor_idx` (`first_confluence_trigger.py`); spec §4.3.2 disambiguated to "CTS extreme idx".

**Fix:** Use `ev.meta["cts_anchor_idx"]` when you need the CTS anchor candle. Read it through `ef.cts_anchor_idx(ev)` (direct index) — never `ev.meta.get("cts_anchor_idx", ev.idx)`, not even for a display read: a silent fallback re-introduces the exact confirmation-candle bug (Plan E E2d removed the last ones, the chart CTS dots; `tests/test_event_fields.py` bans the pattern). `cts_anchor_idx` is an invariant whenever `CTS_CONFIRMED` fired, so a strict `[...]` access is correct and fails loud if the invariant ever breaks.

**Related fields** (full table: ARCHITECTURE.md "`ev.idx` convention"):
- `ev.idx` = confirmation candle — the pullback pattern's apply candle, or the proximity candle when `meta["confirmation_method"] == "sd_zone_proximity"` (2 of 30 rows on the reference window)
- `ev.meta["confirmed_at"]` = same as `ev.idx` (confirmation candle)
- `ev.meta["cts_anchor_idx"]` = the CTS anchor candle (where the high/low was set) — the CURRENT anchor at confirmation (`st.cts.idx`), so it equals the same cycle's `CTS_ESTABLISHED.meta["cts_anchor_idx"]` only when no `CTS_UPDATED` moved it (7 of the 30 `CTS_CONFIRMED` rows on the reference window — 6 of 25 unique cycles; see ARCHITECTURE.md "`ev.idx` convention"). Not the same field as `CTS_ESTABLISHED.meta["pattern_anchor_idx"]` (the breakout pattern's first candle).

---

## BOS_CONFIRMED `ev.idx` Was the BOS Extreme Until Plan E E4b — Read the Role, Never the Raw `ev.idx`

**Problem (history; the lesson stands):** until Plan E E4b (2026-09-25) `BOS_CONFIRMED` had `ev.idx` set to the **BOS extreme candle** (where the BOS level price was set), not the confirmation candle (`ev.meta["confirmed_at"]`), and `CTS_ESTABLISHED` did the same until E4a — reading it as a TIME cut windows short. Since E4b `ev.idx` IS the moment (`== confirmed_at`, asserted at the emit) and the extreme lives in `meta["bos_anchor_idx"]`, so the trap inverted: a raw `ev.idx` read used as a LOCATION (the BOS level candle) now lands on the confirmation candle — 2 to 411 M15 candles late on the reference window. Pattern-path `CTS_UPDATED` followed in E4c (its anchor → `meta["cts_anchor_idx"]`).

**Convention (short form — the canonical per-event table is ARCHITECTURE.md "`ev.idx` convention"; do not re-grow a copy here):**
- `ev.idx` is a **price location** (NOT knowable at that candle) for no CTS / BOS event since Plan E E4c (2026-09-25): pattern-path `CTS_UPDATED` was the last (the span extreme — now `meta["cts_anchor_idx"]`; its idx is the apply candle `confirmed_at`).
- `ev.idx` is the **moment** for `CTS_ESTABLISHED` (the breakout's apply candle, `== confirmed_at` — since Plan E E4a, 2026-09-25; its CTS anchor, the first argmax `h` / argmin `l` over the breakout span, is `meta["cts_anchor_idx"]`, and `ev.price` stays that anchor's price), `BOS_CONFIRMED` (the same apply candle — since Plan E E4b; its anchor is `meta["bos_anchor_idx"]`, and `ev.price` stays the BOS level), `CTS_CONFIRMED` / `CTS_RECONFIRMED` (the confirmation candle, `== confirmed_at`), raw-path `CTS_UPDATED` (`meta["via"] == CTS_UPDATED_RAW_VIA`, i.e. `"replay_raw"`; the processed candle) and `CTS_THRESHOLD_UPDATED` (the processing candle passed to `_sync_thresholds_from_range`).
- `REVERSAL_CANDIDATE`: `ev.idx` = the reversal pattern's anchor (the winning watch's first candle); `meta["apply_idx"]` = the candle the reversal was decided and applied on — since PLAN_Y stage 2 S8 (2026-12-26) the event is written there, so every candidate is a realised reversal (until then the SCHEDULED apply, a prediction that might not realise).
- The moment of `BOS_CONFIRMED` and `CTS_ESTABLISHED` is `meta["confirmed_at"]` — the same apply candle for the same cycle, by construction.
- In code, `structure/event_fields.py` names each role in one place (Plan E E2a; call it qualified, `ef.<fn>(ev)`): `ef.event_moment(ev)` — `confirmed_at` for `CTS_ESTABLISHED` / `BOS_CONFIRMED`, `ev.idx` for `CTS_CONFIRMED` / `CTS_RECONFIRMED` / `CTS_THRESHOLD_UPDATED` / `BOS_THRESHOLD_UPDATED` / raw-path `CTS_UPDATED`, `confirmed_at` for pattern-path `CTS_UPDATED` (the apply candle, since Plan E E3·0), any other type raises; FibTracker's imbalance reads are asked at it (Plan F). The anchors: `ef.cts_anchor_idx(ev)` / `ef.bos_anchor_idx(ev)` read meta `cts_anchor_idx` / `bos_anchor_idx` (never `== ev.idx` on a lagging `CTS_ESTABLISHED` / `BOS_CONFIRMED` since Plan E E4a / E4b).

(An earlier copy of this table listed `CTS_ESTABLISHED` as "confirmation candle" and BOS as the lone "exception!" — both wrong; corrected 2026-09-22.)

**Symptom:** Before E4b, using `ev.idx` for timing boundaries (scan windows, lifecycle ends) cut the window short — the BOS isn't actually known until `confirmed_at`, which can be many candles later. Since E4b, using `ev.idx` for the BOS LOCATION (a zone base, a chart dot, a probe input, a fib point) moves it to the confirmation candle.

**Bugs caused by this:**
- UC1 lifecycle boundary ended at BOS extreme instead of confirmation → M15 structure too short to finalize
- WVMI scan window ended at BOS extreme → missed valid proximity activations
- POI activation gate read `CTS_ESTABLISHED.idx` (then the CTS anchor) under the moment name `cts_established_idx` → a POI could go live up to 5 candles (the bound) before its cycle existed — observed: 1 candle, M15 confluence sub 0 cycle 2, IC 678: 1223 → 1224. Fixed by Plan D, 2026-09-23 (`plans/PLAN_D_poi_activation_moment.md`).

**Fix:** Name the role: `ef.event_moment(ev)` for the candle where the BOS was actually confirmed, `ef.bos_anchor_idx(ev)` for the BOS level candle (`structure/event_fields.py`) — never the raw `ev.idx`. Every `BOS_CONFIRMED` carries both keys (both emit sites in `_apply_pattern_at_apply_idx` set them; 34/34 rows on the reference window), so read them strictly; Plan E E2d removed the last defensive `int(ev.meta.get("confirmed_at", ev.idx))` reads: that fallback WAS the extreme-as-time bug (same nuance as the CTS_CONFIRMED entry above).

**Related fields:**
- `ev.idx` = the confirmation candle (the moment, `== confirmed_at`) since Plan E E4b — the BOS anchor before
- `ev.meta["bos_anchor_idx"]` = the BOS anchor candle (where the BOS price level was set; Plan E E2a)
- `ev.price` = BOS price level (the anchor's price — NOT a price of the `ev.idx` candle since E4b)
- `ev.meta["confirmed_at"]` = confirmation candle (when the breakout was detected) — the apply candle of the breakout that established the cycle, `==` the same cycle's `CTS_ESTABLISHED.meta["confirmed_at"]`
- `ev.meta["last_pullback_apply_idx"]` (`pb_start` until Post-E·4, 2026-09-29d) = the apply candle of the LAST pullback pattern since the previous cycle was established (`st.last_pullback_pat_apply_idx`, reset at each new cycle; on both `source`s; `None` on cycle 0 and before any pullback) — not a "pullback start" (entity-absolute on sub events since Post-E·2)

---

## Exception Check Must Exclude CTS_ESTABLISHED Candle

**Problem:** The Scenario 3 BOS_0 probe exception and Exception 2 probe both check whether price returns near the zone after the CTS is set (i.e. in the retracement that follows). The check window was `[CTS_EST anchor, next CTS_EST anchor]` (then `[CTS_EST.idx, CTS_EST_next.idx]` — `ev.idx` was the anchor before Plan E E4a), which **includes** the CTS anchor candle itself.

**Why this is wrong:** `CTS_ESTABLISHED` is emitted by a BREAKOUT pattern, and its CTS anchor (`meta["cts_anchor_idx"]`, `ef.cts_anchor_idx`) is the breakout span's **pattern extreme** — the candle that holds the furthest price away from the BOS_0 zone (ARCHITECTURE.md "`ev.idx` convention"); it is NOT a pullback candle. For a bearish structure (sd=-1) the CTS marks a LOW, and that candle's opposite wick — its HIGH — still belongs to the breakout move, so it can sit right under the BOS zone the move started from. Including it in the exception check causes false restarts.

**Example:** M15 probe iteration 0 had CTS_EST anchored at 53 with high=0.58486, only 4.8 pips from BOS_0 outer=0.58534. This trivially triggered the exception because the CTS anchor candle's far wick was inherently close to the zone.

**Fix:** Start the check from the CTS anchor + 1 (a location window: these test-only paths keep the anchor, PLAN_E Q10; the unified probe's Phase 2 opens at the first CTS's MOMENT + 1 since Plan E E3c):
```python
# Before (wrong):
exc_idx = _find_closest_candle_to_outer(df, ef.cts_anchor_idx(cts_est[0]), exc_upper, ...)

# After (correct):
exc_idx = _find_closest_candle_to_outer(df, ef.cts_anchor_idx(cts_est[0]) + 1, exc_upper, ...)
```

**Applied to:** the Scenario 3 Phase 1 probe and the Exception 2 probes (in `compute_structure_from_start` and Scenario 3 Phase 2) — all deleted 2026-09-30; the snippet above is their historical code. **Live form:** `unified_probe`'s retrace window opens at CTS_0's established moment + 1 in both passes (MARKET_STRUCTURE_SPEC "Common probe patterns").

**Lesson:** a check for price *returning* to a zone must start AFTER the candle that set the level — the CTS anchor candle is still part of the breakout leg away from the zone, so its far wick can never evidence a return. Same care as "Zone Proximity Trigger: Scan Starts AT CTS_CONFIRMED Candle" (the old WVMI proximity scan): know which phase of the cycle a candle belongs to before using it to evaluate a condition about a later phase.

---

## MarketStructure Re-Detects Patterns Internally

**Problem:** `MarketStructure` creates its own `BreakoutPatterns(self.df)` instance and calls `detect_best_for_anchor()` at each candle during processing. It does NOT use pre-computed `pat_dir`/`pat_status` columns from the pattern detection pipeline step.

**Why this matters:** When debugging pattern detection issues in structure processing, don't look at `df["pat_dir"]` columns — those were computed by the pipeline's pattern detection step and are NOT used by `MarketStructure`. Instead trace through `BreakoutPatterns.detect_best_for_anchor()`.

**Implication:** Pattern detection in the pipeline (step 2) serves zone base-pattern identification and debugging. Structure detection (step 4) has its own independent pattern detection.

---

## Style Registry `.get()` Defaults: Never Default to an Active Value

**Problem:** When retrieving optional style properties (like `"dash"`) from the style registry, using `line_info.get("dash", "dash")` causes the property to always apply — even when the style intentionally omits it to mean "no dash" (solid line).

**Example:** H1 wave candle lines should be solid after removing `"dash": "dash"` from the style. But the rendering code had:
```python
dash = line_info.get("dash", "dash")  # Default "dash" means always dashed!
```

**Fix:** Default to `None` (or a falsy value) and conditionally apply:
```python
dash = line_info.get("dash")  # None when absent
line_props = dict(color=final_color, width=line_width)
if dash:
    line_props["dash"] = dash
```

**Rule:** When a style property's absence means "don't apply this property", always default to `None`/falsy — never to an active value. This applies to `dash`, `symbol`, `fillpattern`, etc.

---

## CTS_THRESHOLD_UPDATED Event Timing Guarantees

`CTS_THRESHOLD_UPDATED` has specific emission rules that aren't obvious from
event name alone. These guarantees matter whenever you want to hook into the
event (e.g., the M15 reverse cross-fib pre-established phase).

**Emission source:** Only emitted by `_sync_thresholds_from_range` in
`market_structure.py`. Nowhere else.

**`ev.idx` is the moment:** the `i` passed to `_sync_thresholds_from_range(i)`
— the candle being processed (the loop candle, a pattern's apply candle, or the
proximity-confirmation candle). Unlike `BOS_CONFIRMED` (and `CTS_ESTABLISHED`
before Plan E E4a), nothing is retro-stamped, so `event_moment(ev)` returns `ev.idx` (ARCHITECTURE.md "`ev.idx`
convention").

**Preconditions for emission:**
1. `range_active == True`
2. `range_hi` (sd=+1) or `range_lo` (sd=-1) CHANGED from its previous value
   (monotonic in the structure direction)
3. `prev is not None` (initial range creation doesn't emit; first threshold
   update after range_start does)

**Cycle_id on the event:** Event carries `meta["cycle_id"] = cts_cycle_id`
AT EMISSION TIME. `cts_cycle_id` only increments at the NEXT CTS_ESTABLISHED
(via the "establishing_new_cycle" branch). So:
- Between CTS_n CONFIRMED and CTS_n+1 ESTABLISHED: events carry `cycle_id = n`
- After CTS_n+1 ESTABLISHED: events would carry `cycle_id = n+1` — but
  range deactivates at the breakout that establishes CTS_n+1, so in
  practice no more threshold-updated events fire for cycle n at that point

**Lifetime window:** CTS_n CONFIRMED (creates range) → next BOS_n+1
CONFIRMED (deactivates range) OR reversal OR end-of-data. Within that
window, events fire whenever price makes a new running extreme past
range_hi/range_lo.

**Unification of "price touches CTS_n" with "threshold updates":**
After CTS_n CONFIRMED, `range_hi = cts_n_price` (sd=+1) or
`range_lo = cts_n_price` (sd=-1). The first wick past CTS_n expands the
range bound and emits the first `CTS_THRESHOLD_UPDATED` event. This is
why Mode C's "first cross-fib check when price touches CTS_n" reduces to
listening for the first CTS_THRESHOLD_UPDATED for cycle n — no separate
touch detector needed.

---

## Avoid Unicode Glyphs in Print Statements (Windows cp1252)

**Problem:** Windows' default stdout encoding is cp1252. Characters outside
that range — even common ones like `→` (U+2192), `←`, `≥`, `≤` — crash the
program with `UnicodeEncodeError: 'charmap' codec can't encode character
'→'`. The crash is path-dependent: it only happens when execution
reaches the print statement, so a code path that's rarely exercised may
hide the issue for a long time.

**Symptom:** Replay or test crashes mid-run with a charmap error;
traceback points at a `print(f"... {arrow} ...")` line.

**Fix:** Use ASCII alternatives in `print()` statements:
- `→` / `->` (or `=>`)
- `≥` / `>=`
- `≤` / `<=`
- `±` / `+/-`

Comments and docstrings can keep the unicode (they're not printed via
stdout). Same for log/CSV output if encoded as UTF-8.

**Recently caught:**
- `fib_tracker.py` cross-fib activation print used `→`. Crashed when
  proximity-confirmed CTS triggered the cross-fib path that hadn't fired
  in earlier replays.
- Pattern: defensive `print()` formatting should use ASCII unless the
  caller has explicitly configured a UTF-8 stdout.

---

## Windows MAX_PATH: Python Reports Long Scratchpad Paths as Missing (2026-09-24)

**Problem:** Windows' legacy path limit is 260 characters (`MAX_PATH`), and this
machine has `LongPathsEnabled = 0`
(`HKLM\SYSTEM\CurrentControlSet\Control\FileSystem`). The Claude scratchpad
directory alone is 164 characters
(`C:\Users\wangj\AppData\Local\Temp\claude\<project slug>\<session uuid>\scratchpad`)
and the replay CSV names run up to 89
(`NZD_USD_H1_2025-11-15_2026-01-20_sd-1_eps0p0001_rk2-5_M15_confluence_structure_events.csv`),
so ONE subfolder crosses the limit — e.g. a save copied to
`…\scratchpad\20260923_172626_0a4eadc\<csv>` is 278 characters. (The repo paths
stay under it: `artifacts/commits/<branch>/<save>/<csv>` is about 230.)

**Symptom:** Python says the file is not there although it is:
`os.path.exists` → `False` (a false "missing": a script that checks before it
reads concludes the CSV is absent), `open` / `pd.read_csv` →
`FileNotFoundError: [Errno 2] No such file or directory`. Bash `cp` / `ls`
(MSYS) handle the same path fine, so it looks like a Python bug or a race
rather than a path limit.

**Fix:** either (a) give Python the extended-length form — prefix the ABSOLUTE,
backslash-separated path with `\\?\`, in Python
`"\\\\?\\" + os.path.abspath(p)` (`abspath` also turns `/` into `\`, which the
prefix requires), or (b) copy / write to a short path (a short folder directly
under the scratchpad, short file names). Verified 2026-09-24 (Python 3.14) on a
286-character copy of the confluence `structure_events` CSV: the plain path →
`exists False` / `FileNotFoundError`; the `\\?\` form → `exists True`,
`read_csv` 1322 rows. (Machine-wide alternative: set
`LongPathsEnabled = 1` — needs admin, not done. git has its own switch,
`git -c core.longpaths=true`, for the long worktree paths.)

**Rule:** when a scratchpad script reads or writes replay CSVs, keep the path
short or use `\\?\`. A "missing file" from Python while bash lists it → check the
path length first.

---

## Merged Imbalance Instances Carry Hindsight Bias in Backtest

**Problem:** `ImbalanceInstance.gap_top` / `gap_bottom` depend on `df[end_idx+1]`
(the last c3 of the run). Detection is one-pass over the full df, so a merged
run like idx 118-125 is known in full from the start of a backtest. A Fib
activation query at `check_to=CTS_idx=120` sees the complete instance with
bounds computed from `df[126].low` (bullish) — data that wouldn't exist yet
in a true live-timing simulation.

The hindsight has two halves:

- **Existence — CLOSED by Plan F (2026-09-24).** `compute_imbalance` flags the
  c2, but the gap exists only once a c3 has closed (the flag at idx 120 requires
  `df[121]`). This entry used to accept that because "the scan
  `(end_idx, check_to_idx]` is empty when `end_idx >= check_to_idx`, resulting in
  'unfilled' — which matches the expected behavior at that point in time". It
  does not: at a moment before its first c3 the instance is not an imbalance at
  all, and counting it re-activated POIs one candle early (H1 IC 865 / 860:
  997 → 998) and let FibTracker decide on a gap that did not exist yet. Now an
  instance exists from `ImbalanceInstance.formed_at = start_idx + 1`, and a
  question asked at a moment passes `evaluated_at` so only instances formed by
  then — and only their **formed prefix** — count. The cut is keyed on the
  moment, never on `check_to_idx` (the fill horizon, which can be a CTS anchor
  that precedes the moment). Where it is applied and where it is deliberately
  not (IC identification — in the drawn POI and in MS's in-flight pick; until PLAN_I S5 also the MS in-flight
  resolver and the cycle-0 caches):
  IMBALANCE_FILL_SEMANTICS.md "Knowability — the c3 rule".
- **Merged bounds — harmless except degenerate gaps.** While the run is still
  growing (`formed_at` … `end_idx`), testing the formed prefix against the
  final merged bounds gives exactly a live engine's answer: the prefix's only
  scanned candle is its own c3, which cannot arm its own gap. The one exception
  is degeneracy (`gap_size <= 0`, which `is_filled` treats as filled) — a prefix
  and its merged run can differ there; 0 cases on the reference data (H1 0/218
  prefixes, M15 0/842).

**When to revisit:** When moving to a live pipeline, detection must run
incrementally per candle: create each instance at `formed_at` and grow it via
explicit `IMBALANCE_EXTENDED` events (or equivalent in-place updates) so queries
only see what was known at query time.

---

## Imbalance Instances Must Be Re-Computed After Slicing

**Problem:** `df.attrs["imbalances"]` stores `ImbalanceInstance` objects with
`start_idx`/`end_idx` referring to the original df's index space. After
`df.iloc[...].copy().reset_index(drop=True)` (used in the M15 lower-TF
pipeline), the df has new 0..N indices, but the attrs list still holds the
old indices — silently wrong.

**Symptom:** Fib activation and POI IC validation would silently use
instances with indices pointing at the wrong candles (or out of bounds).

**Fix:** In `multitf/entity_df_mutation._build_geometry` (was
`multitf/lower_tf_pipeline.py`, then `build_one_sid`), re-run `compute_imbalance` on the
sliced `trigger_df` after `reset_index`. The `is_imbalance` column itself
copies correctly; only the attrs list is stale.

**Rule:** Any time you slice + reset_index a df that had `compute_imbalance`
run on it, call `compute_imbalance` again. The detection is a local pass so
it produces correct instances relative to the new index space.

---

## `_cts_from_breakout_event`: Include Confirmation Candle in Extreme Search

**Problem:** `_cts_from_breakout_event` determines the CTS price by finding the extreme (max high for bullish, min low for bearish) across the pattern's candle span. Originally it only searched `[start_idx..end_idx]` (the pattern candles), but CONFIRMED patterns have an additional confirmation candle beyond `end_idx`.

**Symptom:** CTS price didn't reflect the full price range of the confirmed pattern. For a 3-candle continuous pattern confirmed at `end_idx + 2`, the confirming candle's extreme was ignored.

**Fix:** Extend the search span to include `confirmation_idx` when present:
```python
if ev.confirmation_idx is not None:
    e = max(e, int(ev.confirmation_idx))
```

**Rule:** For SUCCESS patterns (no confirmation needed), the span is `[start_idx..end_idx]`. For CONFIRMED patterns, the span is `[start_idx..confirmation_idx]`.

**Where (Plan E E5, 2026-09-25):** the span logic lives in ONE function, `patterns/structure_patterns.pattern_extreme`
→ `(pattern_extreme_idx, pattern_extreme_price)`; `_cts_from_breakout_event` (the only place a pattern extreme
becomes a CTS anchor) and `find_true_first_breakout` (its strict new-extreme test) both call it, so they cannot diverge.

---

## Narrow-Cycle Gap: Event-Based, Start-of-Candle, Cycle-Scoped

Rules 2/3 in `zones/zone_proximity.py::check_zone_proximity` classify
each candidate trigger candle as narrow-mode or wide-mode based on
`|cts_threshold − bos_threshold|`. Two distinct hazards apply here, and
the current implementation addresses both.

**Hazard 1 — Self-rescue:** an opp_sd candle (wicks toward CTS zone in
struct direction) can extend `cts_threshold` via a same-idx
`CTS_THRESHOLD_UPDATED`. If the gap is evaluated using post-extension
state, the candle's own wick could lift the cycle from narrow → wide
and make itself eligible by its own action.

**Hazard 2 — DataFrame column overwrite:** when a cycle's scan window
extends past a reversal into the next structure's rows (e.g.,
sid=0 cycle=2's scan extends up to `reversal_idx - 1`, while sid=1
processes from its probe start `probe.starting_idx`, at or before the reversal
candle — on the reference window sid 1's CTS_0 is established at 703, the
reversal is at 902), `df["cts_threshold"]`
and `df["bos_threshold"]` get nulled out / overwritten by sid=1. df
columns are NOT safe for cross-structure reads (see LANDMINES
"DataFrame Column Overwrite Hazard").

**Fix:** Compute gap from events, not df columns, applying events with
`idx < current_candle` (start-of-candle):

- `_build_cycle_threshold_timeline(sorted_events, sid, cycle_id)`
  returns the `BOS_CONFIRMED + CTS_CONFIRMED + *_THRESHOLD_UPDATED`
  events for this `(sid, cycle_id)`, sorted by `(moment, type)`
  (`event_fields.event_moment` — a BOS_CONFIRMED at its `confirmed_at`;
  Plan E E3g-2, before it `processing_order_key`, the stamped anchor).
- A pointer walks the timeline as the per-candle scan advances. At each
  candle `i`, events with moment `< i` are applied to running cts/bos
  thresholds; events at moment `== i` are NOT (start-of-candle).
- For `i == scan_start` (the `CTS_CONFIRMED` candle), an initial pass
  applies all events with moment `≤ scan_start` — including
  `CTS_CONFIRMED` itself and any same-idx `BOS_THRESHOLD_UPDATED`
  events — so the cycle starts with a defined gap.

**The proximity reference gate (PLAN_R, 2026-10-20) is start-of-candle too:** `CycleProximityScan.step(i)` updates
the two proximity references through the gate — so the signed gap and every gate decision — from the passes up to
`close(i − 1)`; candle `i`'s own close passes a zone only from `i + 1` (`close(i)` runs after the trigger test).
So a candle can neither widen its own gap by passing a zone nor fire on the reference its close just exposed (its
low/high is tested against the reference in force at its start — `test_proximity_reference_ladders.py::test_1b_…`).

**The in-MarketStructure Rule 1 check does NOT need either fix:**
sd-proximity-confirmation candles wick AWAY from CTS (sd=+1: wick
DOWN, while `cts_threshold = range_hi` extends only on UP wicks).
And the check reads `st.cts.price` / `st.bos_threshold` from the
in-memory state object, which is per-MarketStructure-run and isn't
overwritten by the next sid.

**Worked example (narrow cycle with mid-cycle crossing, sd=+1, H1):**
- Events: `BOS_CONFIRMED price=1.1970` at idx 80; `CTS_CONFIRMED
  price=1.2000` at idx 100 (= scan_start); `CTS_THRESHOLD_UPDATED
  price=1.2050 prev=1.2000` at idx 115.
- At idx 100: initial pass applies BOS_CONFIRMED + CTS_CONFIRMED. Gap
  = 30p (< 50p H1 → narrow).
- idx 105 opp_sd attempt: gap = 30p (narrow). Trigger fires, consumes
  Rule 3 opp_sd cap.
- idx 110: narrow, opp_sd cap consumed → skip.
- idx 115 sd attempt: gap still 30p (CTS_THRESHOLD_UPDATED at 115 NOT
  yet applied — start-of-candle). But Rule 3 sd cap not yet consumed
  → sd fires.
- idx 116 onward: gap = 50p (CTS_THRESHOLD_UPDATED at 115 now applied)
  → wide → caps lifted. Alternation continues unrestricted.

**Rule:** Whenever a candle's own action can mutate the state used for
gating, evaluate the gate using state from BEFORE the candle's action.
And whenever a cycle-scoped query can cross into a later structure's
rows, query events (which carry `(sid, cycle_id)` in meta), not df
columns.

**Verification workflow lesson:** the column-overwrite bug above survived
a `/compare` pass that compared aggregate event counts and row-level
diffs. The /compare diff DID flag the relevant cycle (30-row
`market_state` shift, `CTS_RECONFIRMED -1`) but the surface read of
"yep, that's the expected Rule 1 effect" missed that the affected
cycle was ALSO producing 13 proximity triggers when Rule 3 should have
capped it at 2. After implementing per-cycle proximity rules, ALWAYS
also drill into per-cycle outcomes — run `engine_v2.debug.zone_proximity_diag`
and check the per-cycle `alt_list` counts against expectations. Aggregate
event counts can hide cycle-specific bypass bugs (Rule 3 capping correctly
in one narrow cycle but bypassed in another wouldn't change global
BOS/CTS counts at all).

---

## Proximity Check Was Pattern-Gated, Now Per-Candle

**Problem:** Stage 1 + Stage 2 spec said "per-candle proximity check after
CTS_ESTABLISHED" — but the implementation lived inside `_step_anchor`'s
no-winner branch (historical lines ~824-836), meaning it only ran on anchor
candles where no breakout/pullback/reversal pattern fired.

**Why this miss matters:** A multi-candle pattern with `anchor=A,
apply_idx=A+2` causes the main loop in `run()` to jump from anchor `A`
directly to `A+3` (via `_step_anchor` returning `next_i = apply_idx + 1`).
Candles `A+1` (back-fill via `_replay_step_no_patterns(freeze_range=True)`)
and `A+2` (apply via `_apply_pattern_at_apply_idx` then
`_replay_step_no_patterns`) are never visited as anchors — so the
per-anchor proximity check was structurally blind to them.

**Concrete miss (2026-05-13, sid=1 cycle=1, NZD_USD H1):** candle 809
surged 173 pips up to wick into the in-flight POI proximity band, but it
was a back-fill candle of a `one_maru_continuous` pullback pattern
(`apply_idx=810`). Under per-anchor-without-winner, the proximity check
never saw it; CTS confirmed at 810 via pullback. Under per-candle (Fix B),
it fires at 809 (modulo the Scenario 2 mismatch — see related notes).

**Fix shape (Fix B, landed 2026-05-13):**
1. Extracted proximity check into `_maybe_confirm_cts_via_proximity(i)` method
   on `MarketStructure`.
2. Called at top of `_replay_step_no_patterns(i)` after
   `_maybe_update_cts_pre_confirm` (so any CTS update at the current candle
   is reflected first; the `i > st.cts.idx` guard naturally excludes the
   candle that just updated CTS).
3. Inline block in `_step_anchor`'s no-winner branch deleted.
4. Now runs on every candle (anchor, back-fill, apply, fallthrough).

**Order matters within `_replay_step_no_patterns`:** place the proximity
hook AFTER `_maybe_update_cts_pre_confirm` but BEFORE `_bos_barrier_step` /
`_write_df_row`. If proximity confirms CTS, the range gets created via
`_fire_cts_confirmation_via_proximity` (Option B: range seeded by
proximity candle's wick), and subsequent steps see the correct state.

**Related issue surfaced by per-candle:** Fix B exposed a pre-existing
divergence between MarketStructure's in-flight POI snapshot and the
downstream FibTracker-derived POI zones (Scenario 2 cross-cycle). See
`memory/project_proximity_scenario2_fix.md` for the resolution plan.

---

## POI Inner Snapshot Was Stale on Raw-Extreme CTS_UPDATED

**Problem:** `_refresh_poi_inners_for_cycle()` was called only from
`_apply_pattern_at_apply_idx` (around line 1354 in `market_structure.py`),
which handles CTS_UPDATED events emitted via the breakout-pattern path.
But CTS can also UPDATE via the raw-extreme path in
`_maybe_update_cts_pre_confirm` (called per candle from
`_replay_step_no_patterns` with `via="replay_raw"` — the constant
`CTS_UPDATED_RAW_VIA` since Plan F). That path did NOT
refresh the snapshot.

**Symptom (2026-05-13, sid=1 cycle=2, NZD_USD H1):** CTS_ESTABLISHED at
idx 902 (price=0.57228) snapshotted POI inners as `[0.57813]` (POI #2
only). Then raw-extreme CTS_UPDATEDs at idx 903 (price 0.57159) and 905
(price 0.57112) extended CTS but did NOT refresh — snapshot stayed
`[0.57813]`. The proximity check thereafter saw only POI #2; it should
have included POI #1 (inner=0.57720) which
`compute_poi_inners_for_cycle(cts=905/0.57112)` correctly returns. Result:
proximity didn't fire at candle 926 (the visually obvious trigger, wicked
into POI #1's band) — fired later at 935 against POI #2 instead, with a
much shallower retracement.

**Fix shape (Fix A, landed 2026-05-13):** add
`self._refresh_poi_inners_for_cycle()` after each `st.cts = Point(...)`
assignment in both branches of `_maybe_update_cts_pre_confirm`.

**Diagnostic technique used:** monkey-patch `_refresh_poi_inners_for_cycle`
to log invocations and the returned `st.poi_inners_for_cycle`. Also
monkey-patch `_check_proximity_at_candle` to trace per-candle invocations
and what `poi_inners` it received. Both invaluable when the divergence is
between "what got computed by the resolver" vs "what the proximity gate
saw at this candle".

**Lesson:** Whenever multiple code paths can emit the same conceptual event
(here, CTS_UPDATED), audit ALL paths for required side effects (here, POI
snapshot refresh). Memory's claim "POI snapshot refreshed at CTS_ESTABLISHED
+ each CTS_UPDATED" was accurate AS SPEC but the implementation missed the
raw-extreme path — exactly the kind of spec/code drift covered by
`memory/feedback_spec_writing_precision.md`.

**Closure (2026-05-13):** Fix A is no longer the full story. The 935 → 926
shift also required the Scenario-2 anchor agreement fix (in-flight POI in
MarketStructure now picks anchors via the shared
`zones/fib_tracker.py::select_fib_anchor_for_cycle` utility used by
FibTracker downstream). Without that, MS's in-flight resolver could
silently disagree with FibTracker on which POI inners exist for a cycle
— a separate hazard from the stale-snapshot one this entry describes.
See LANDMINES "Scenario 2 anchor agreement" for the closing rule.
(Plan F, 2026-09-24, added one accepted, documented exception — the **M1
divergence**: FibTracker asks its imbalance questions at the event's moment,
the in-flight resolver does not cut, so when a lag-0 CTS_ESTABLISHED / raw
CTS_UPDATED's only sd gap forms one candle later, MS keeps a POI inner for a fib
FibTracker never creates; 0 cases on the reference window. The two layers still
agree on cond2 / cond3. IMBALANCE_FILL_SEMANTICS.md "Knowability — the c3
rule".) (PLAN_I S5, 2026-10-08: the resolver, the shared selector and the M1 divergence are RETIRED — MS reads its
embedded FibTracker's decision, fed at every CTS emit; the lesson above now reads "every emit path of a CTS event must
feed the tracker", LANDMINES "MS's POI inner IS the drawn fib's decision".)

---

## Fib Retracement Zone Math Is Direction-Aware

**Problem:** Computing a Fibonacci retracement level requires the
direction-aware formula. The bullish formula and the bearish formula
give DIFFERENT prices for the same `pct`, and using the bullish formula
for both directions silently places the zone on the wrong side of the
swing.

**The math** (matches `features/fibonacci.py::calculate_fib_price`):

```python
range_size = anchor_high - anchor_low
retracement = range_size * (pct / 100.0)
if direction == 1:   # bullish (price moved up, retracement DOWN from high)
    fib_level = anchor_high - retracement
else:                # bearish (price moved down, retracement UP from low)
    fib_level = anchor_low + retracement
```

**Anchor convention** (matches `FibTracker._create_fib_retracement`):
- For `sd == +1` (bullish): `anchor_high = cts_price`, `anchor_low = bos_price`
- For `sd == -1` (bearish): `anchor_high = bos_price`, `anchor_low = cts_price`

**Concrete bug (2026-05-18, `_compute_poi_activation_history`):**
the helper computed the 61.8/80% zone bounds using only the bullish
formula `anchor_high - range * pct` for both directions. For sd=-1, this
placed the zone BELOW the swing low instead of inside the swing — every
bearish-cycle POI failed condition 5 (variant overlap) at every candle,
never activated, came out with `status=ended, current=[]`. Fixed by
threading direction into the level math. 7 POIs went from "never
activated" to fully-populated activation histories.

**Rule:** any caller that computes a Fib level outside `FibRetracement`
(e.g., bare math without constructing the dataclass) MUST handle direction.
Prefer constructing a `FibRetracement` and calling `price_at_pct` if the
overhead is acceptable.

---

## Pitfall: Positional resolver args drift when the protocol grows

(The `PoiInnersResolver` protocol is retired since PLAN_I S5 — MS takes an embedded FibTracker + a 3-argument
`poi_inner_for_fib`, and no graceful scope is left to hide an error; the lesson stands for any callable protocol.)

**Problem:** The `PoiInnersResolver` protocol in `market_structure.py`
grew from 8 → 10 positional args when c0_data + fill_threshold were
threaded in. The first wiring pass passed 9 positional args, with
`st.cycle0_data` (a dict) landing in the 9th slot — which
`compute_poi_inners_for_cycle` still treats as `fill_threshold`. The
inner `float(fill_threshold)` call raised `TypeError: float() argument
must be a string or a real number, not 'dict'`; the function's
try/except swallowed it and returned `[]`. The proximity check then saw
empty POI inners and fired against BOS inner only — a silent regression
that *looked* like the resolver had simply failed to find ICs.

**Diagnostic:** `_refresh_poi_inners_for_cycle` debug print logged
`inners=[]` while a direct test call to `compute_poi_inners_for_cycle`
with the same arguments returned the expected POI inner list. The split
between "works direct, returns [] in-replay" is the tell that an
exception is being swallowed inside the resolver. Temporarily replacing
`except Exception: return []` with `except Exception as _exc:
traceback.print_exc(); return []` surfaced the underlying TypeError on
the first replay.

**Rule:** When you grow a `Callable[..., ...]` protocol with more
positional args, audit every CALL SITE — type hints don't enforce arity
at runtime, and a positional/keyword mix-up will silently truncate to the
wrong parameter binding inside try/except. If the protocol has a
swallowing try/except for safety, plan to temporarily widen it during
the rollout so latent type errors surface.

---

## Pandas `.loc` Has ~35× Overhead vs Numpy Positional in Tight Inner Loops

**Problem:** Inner loops that read OHLC values per candle (e.g.,
precomputing each imbalance instance's `fill_idx`, scanning for a level
crossing, walking a multi-candle range to find an extreme) commonly reach
for `df.loc[idx, "l"]` or `series.loc[idx]`. Each `.loc` lookup pays ~5–30µs
of Python overhead (label resolution + slow path). Scaled up to ~200K
iterations per call across many instances, this can silently turn a
millisecond-class operation into a second-class one.

**Microbench (3000-candle df, 60 inner scans, 10 reps):**

| Approach | Time/call |
|---|---|
| `df["l"].loc[idx]` per element | 0.70 ms |
| `np.where(arr <= level)` vectorized | 0.16 ms |
| `arr[idx]` positional per element | 0.02 ms |

Numpy positional is ~35× faster than pandas `.loc`. Vectorized `np.where`
is ~4× faster than `.loc` but has setup overhead that loses to positional
loops when scan lengths are short.

**Pattern that triggers it:** `for inst in N_instances: for idx in
range(start, end): if df.loc[idx, "l"] <= level: ...`. Worst when both
loops are wide.

**Fix pattern:**

```python
# Once, outside both loops:
l_arr = df["l"].to_numpy(dtype=float, copy=False)
df_idx_arr = df.index.to_numpy()
if df_idx_arr.dtype.kind in "iu" and len(df) > 0 \
        and df_idx_arr[0] == 0 and df_idx_arr[-1] == len(df) - 1:
    # Contiguous RangeIndex (the post-`reset_index` case) — pos == idx
    idx_to_pos = None
else:
    idx_to_pos = {int(v): i for i, v in enumerate(df_idx_arr)}

def pos(idx):
    if idx_to_pos is None:
        return idx if 0 <= idx < len(df) else -1
    return idx_to_pos.get(idx, -1)

# Hot loop: vectorized + positional
start_pos = pos(scan_start)
if start_pos >= 0:
    slice_l = l_arr[start_pos:]
    hits = np.where(slice_l <= fill_level)[0]
    if hits.size:
        hit_idx = int(df_idx_arr[start_pos + int(hits[0])]) \
                  if idx_to_pos is not None else start_pos + int(hits[0])
```

**When to bother:** only when the inner loop is genuinely hot. `.loc` is
fine for one-shot reads in setup/diagnostic code. Profile before
optimizing — the per-POI activation history sweep in `zones/poi_zones.py`
landed numpy-based even though measured overhead was ~70ms total across
14 calls; the rewrite was defensive against larger datasets, not a fix
for an observed bottleneck.

**Subtleties:**
- `to_numpy(copy=False)` returns a view when possible; cheap.
- A positional scan reads a hit's position as its idx — true only on a frame
  indexed 0..n−1. State that instead of supporting other frames: call
  `common/types.require_positional_index(df, caller)` (ValueError otherwise).
  A label-based fallback for "any other index" is code no frame runs — the
  fill checks' two disagreed on a missing label, unseen until PLAN_S's landing
  review (removed by PLAN_W 9a, 2026-10-28).

**Concrete example:** `engine_v2/zones/poi_zones.py::_compute_fill_idx_cache`
(landed 2026-05-18; the label → position dict it had removed by PLAN_W 9a).

---

## Sub Lifecycle Cap Is Needed Even When the Parent Cycle Has Ended

**Why it exists:** when a subordinate is built, its MarketStructure runs on
a slice bounded by the parent cycle's lifecycle end (or end-of-data if the
parent cycle is still open). The sub's *most-recent* zone is almost always
**open** at the slice end — not because the parent cycle is still active,
but because the slice **truncates the sub's ongoing structure** and nothing
within the slice fired to close that last zone. The lifecycle cap
(`multitf/entity_df_mutation.py`, `deactivated_by="lifecycle_end"`) closes
these dangling open zones/POIs/fibs at the slice's last candle.

**The trap:** assuming the cap only matters when the parent cycle hasn't
ended (so "the sub zone can stay open like a main zone"). Wrong — the cap is
load-bearing precisely in the **common, closed-parent** case. KL zones only
close via sub-internal events (CTS_ESTABLISHED early-end, same-side
replacement, sub reversal) — all of which are the **sub's own** MarketStructure
events. The parent cycle ending is an H1-level event that bounds the slice
but emits no M15 structure event, so it never closes the dangling zone via
those mechanisms. Without the cap, that zone keeps `end_time=None` and the
chart renders it to the far-right edge (`x1 = t_last_m15`), across regions
the sub never analyzed — zones are NOT clipped by the `owner_by_idx`/§16.5
filter (that only governs dots/lines; `owner_by_idx_dir[(candle, direction)]` since Plan C).

**Contrast with main:** a main open zone at end-of-data genuinely *is*
active at the chart's right edge (`end_time=None` is correct there) — main
runs over all data, has no parent boundary. So the cap is **sub-only**.

**Note (2026-05-25 redesign):** under the sub-structure lifecycle redesign,
this cap survives as the "structure ends when parent next cycle/sid starts"
end condition in the unified lifecycle model. See
`memory/project_sub_structure_lifecycle_redesign.md`.

**Note (Plan C, 2026-09-20):** the premise above — "the slice truncates the sub's
ongoing structure" — is gone: sub geometry runs to the DATA EDGE
(`build_or_get_geometry`), so the last zone of an ended sub is not truncated, it is
simply OPEN in a geometry that outlives the sub. The cap is therefore MORE
load-bearing, not less: `render_sub_projection` passes the unique sub's `end_idx` as
`lifecycle_cap` (+ `end_reason` as `cap_reason`) into the derivations, and every zone /
POI / fib inherits that end through `compute_cycle_lifecycle`. `deactivated_by` /
`"lifecycle_end"` no longer exist on any artifact — the end reads `end_idx` /
`end_reason ∈ {reversal, same_dir_replacement, parent_end}`. LANDMINES "Lower-TF Zones,
POIs, and Fibs Must Be Capped at Lifecycle End".

---

## Diagnosing Backward / Degenerate Sub Zones (`end_time <= start_time`)

**Signature:** a sub KL zone (or POI) whose `end_time` is *before* (backward)
or *equal to* (degenerate, zero-width) its `start_time`. On the chart it
renders as a rectangle running the "wrong way" (e.g. left edge after the
right edge) or as nothing, and "never activates" (the fill is empty because
the active stretch is empty).

**Historical root cause (RESOLVED — cascade removed in redesign Phase 4,
2026-05-25):** the old cascade (`_tag_old_sid_on_overwrite`) capped a
superseded sid's `end_time` to the *overwriter sid's structure-start idx*
(`m15_start_idx`), without checking that the zone's own start was already
at/after that boundary. When a later sub's slice began before a prior sub's
late-formed zone, the cap landed before the zone's start. The sub-structure
lifecycle redesign (merge-and-bound, Phase 2) removed this whole class of bug
by bounding each sid's run so the phantom late zone is never produced; Phase 4
then deleted the cascade helper outright. See
`memory/project_sub_structure_lifecycle_redesign.md`.

**If a backward/degenerate sub zone resurfaces:** the cascade is gone, so a
new instance would point to a different mechanism (e.g. a zone-end cap landing
before its start, or a bad slice→entity translation). The per-sub
`*_kl_zones.csv` + `*_subs.csv` / `*_triggers.csv` (Plan C; `*_sids.csv` is
removed) debug exports in `run_replay.py` are still
emitted — inspect them directly for `end_time <= start_time` (check both the
`<` backward and `==` degenerate cases). The purpose-built
`analyze_cascade_backward.py` tool was deleted with the cascade.

---

## Sub WVMI is Trigger-Centric, Not Sid-Centric

> **SUPERSEDED by Plan G (2026-09-30, `plans/PLAN_G_wvmi_unique_sub.md`; WVMI_SPEC "Sub entities", LANDMINES "Sub
> WVMI Is Computed Inside the Projection").** Sub WVMI is no longer gated by any parent trigger: every rendered unique
> sub gets a record per CTS_CONFIRMED, computed in its projection like its zones, and the parent triggers are per-lens
> ATTRIBUTION (`triggered_by_*`, None when none lands in the window). The user reversed the "trigger-centric" model
> (2026-09-28: "unique subs are where trading decisions will be made and governed by life cycle, it would make sense
> WVMI lives here as well"). So "Why this is the correct model" and "Do NOT restore" below are FALSE now — a
> reversal-born sub gets WVMI without a later trigger (the reference window's subs 1 and 2). The body is kept as the
> dated record of the Plan C / pre-pool design and of the 2026-05-26 per-sid bug.

**Rule (dated, pre-Plan-G):** A sub sid (M15.confluence / M15.counter) earns a WVMI record **iff a
parent trigger of its entity's class lands inside its active window**
`[start_trigger_idx, m15_end_idx]` — NOT based on how the sid was born. There is
no `use_case` branch; `_assign_trigger_centric_sub_wvmi` (orchestrator) iterates
the parent trigger stream (confluence = main-first-sd-prox + each var 4; counter
= each var 3) and sweeps whichever sid is active at each trigger.

**Plan C (2026-09-20) — same principle, one sweep per UNIQUE SUB (PART4 §17.10,
the user's stated lean, NOT a settled WVMI design).** `orchestrator._assign_sub_wvmi_per_sub`
runs once over the per-sub projections: window = `[sub.start_idx, sub.end_idx or edge]`
(`result.meta["start_idx"]` / `["m15_end_idx"]` — the sub's REAL-TIME lifecycle; the
old `start_trigger_idx` is split into `trigger_idx` / `probe_finalize_idx` / `start_idx`
and the WVMI window reads the lifecycle value); stream = the union of the confluence
stream and the counter stream over ALL parent cycles (a sub spans cycles), each entry
tagged with its lens and LOH-mapped, RESTRICTED to the sub's `lenses`; the FIRST such
trigger (by M15 idx, then parent idx) inside the window sweeps the sub once
(`compute_parent_driven_sub_wvmi`, `sub_path_id` = the sweeping trigger's lens path);
dedup key `sub_id`; the records are persisted with `persist_facade_wvmi_to_entity_df`
into EVERY lens df the sub is on. Measured on the first Plan C replay: sub `2639/−1`'s
WVMI rows now also appear on the counter lens df and sub `4027/+1`'s also on the
confluence lens df (rows the baseline's per-(sub, lens) sweeps did not produce on those
lenses — the sub's one sweep is persisted to every lens it is on); WVMI record meta carries
`sub_id` (`sub_sid` gone). The deferred WVMI pass may return to per-(sub, lens) sweeps —
do not build on the per-sub choice.

**Why this is the correct model:** sub WVMI exists to read the sub's momentum at
the moment the *parent* signals confluence/counter (§8.3–8.5). A reversal-born
sid is therefore covered only when a *later* parent trigger falls in its window —
exactly mirroring how the **main** entity behaves (a main reversal doesn't
self-create a WVMI record; the new sid waits for its next proximity gate). A sub
reversal is neither an sd-prox nor an opp_sd-prox parent event, so it is **not** a
trigger.

**The latent bug this replaced (pre-2026-05-26):** the old per-sid dispatch
(`_confluence_wvmi_for_facade` / `_counter_wvmi_for_facade`) switched on
`trigger.use_case` and **hard-skipped `use_case="reversal"`** (`return []`). On
data where no parent trigger ever lands inside a reversal sid's window this gives
the right answer *by accident*; the day a var 4 (confluence) or a later var 3
(counter) fires while a reversal sid is active, the per-sid code wrongly produces
nothing. The trigger-centric pass gates by window, so it is correct in that case
with **no change to current output** (NZD_USD 2025-12→2026-01 has no var 4 and no
trigger landing on a reversal sid, so WVMI counts are unchanged).

**Do NOT** "restore" the old pre-Phase-2 behavior where a reversal continuation
inherited the chain-root's trigger. That coverage was an *over-sweep artifact* of
the old model merging pre/post-reversal structure into one swept sid; the
redesign made the reversal a sid boundary, which correctly makes the reversal sid
independently gated.

---

## Cross-referencing a sub record to its zone: join on `sub_id`, NOT the internal `structure_id`

**Rule (Plan C, 2026-09-20 — was `sub_sid` before the pool):** to match a
subordinate WVMI record to its KL / POI / fib record (e.g. in a `/compare`
validation), join on **`sub_id` + `cycle_id`** — and read `sub_id` from **both**
artifacts. `sub_id` is the unique sub's id, numbered by lifecycle start (PART4 §17.9; PLAN_I S1) and
is stamped by the mirror (`entity_df_mutation._sub_attribution`) into every
structural artifact on a lens df: event meta, KL / POI / fib / wave-candle /
WVMI record meta, `prev_bos_lines[*]["meta"]`, `SidRecord.sub_id`, and the
`sub_id` column of the WVMI CSV (the events / zones / POI / fib CSVs carry it
inside the serialised `meta` dict). `parent_sid` / `parent_cycle_id` /
`use_case` in that meta are INFORMATIONAL (the sub's first live record) and
must never be part of the join — a sub spans parent cycles, and both of its
records stamp the same first-record values. Do **NOT** join on the record's
internal `structure_id` (`WVMIRecord.bos_structure_id`,
`KLZone.meta["structure_id"]`): inside a single-structure sub run the internal
`structure_id` is **always 0** (the run stops at the sub's first reversal — a
reversal-born successor is a NEW unique sub with its own `sub_id`), so every
sub collapses to `structure_id == 0` and the join silently mismatches.

**Why two different fields exist:** `sub_id` is the pool's structure identity
(one per unique `(parent_path, sub_tf, direction, starting_idx)`); the
internal `structure_id` is the MarketStructure counter *within one bounded
run* (always 0 for a sub). Both are stamped into zone / WVMI meta; they
coincide only for `sub_id == 0`. `sub_sid` is GONE from every structural
artifact — only a MAIN `SidRecord` keeps `sub_sid = structure_id`; the
per-parent-cycle counter survives as `TriggerRecord.trigger_sub_sid`, which
lives on the record table (`attrs["triggers"]`, `_triggers.csv`) and is not
stamped on zones. A record's `sub_id` is the FK to its sub, so joining a
`_triggers.csv` row to its zones also goes through `sub_id`.

**History (pre-pool, 2026-05-27):** the rule then read "join on
`(parent_sid, parent_cycle_id, sub_sid, cycle_id)`", where `sub_sid` was the
entity-local per-parent-cycle chain counter (0, 1, 2, … resetting each parent
cycle — the merge-and-bound redesign's identity) stamped on every artifact.

**How it bit (2026-05-27, WVMI lifecycle validation):** cross-checking each sub
WVMI `(end_idx, end_reason)` against its KL BOS-zone end, joining on
`structure_id` reported spurious mismatches (a `sub_sid=0` WVMI record matched the
wrong sub's zone). Re-joining on `sub_sid` made all 8 sub records match exactly.
The values were correct all along — WVMI inherits the **same**
`compute_cycle_lifecycle` end as KL/POI/fib (identical events + slice-local floor/
cap), so a real mismatch there would mean a wiring bug, not a data bug.

---

## POI `confirmed_idx` Is a Lossy Scalar — Use Per-Candle `activation_history`

**Problem:** A POI's `meta["confirmed_idx"]` collapses its whole
`activation_history` to a single int — and `poi_zones.py` (the loop at
~line 545) sets it to the idx of the **LAST** `active=True` event,
overwriting on each activation and **never clearing it on deactivation**.
A POI can flap active→inactive→active multiple times within one cycle, so
this scalar does NOT represent the POI's live state. Any consumer that
treats `[confirmed_idx, end_idx]` as a single active interval is blind to
every earlier active stretch.

**Concrete bug (2026-05-26, sid=1 cycle=2, NZD_USD H1):** POI(inner=0.5772)
had `activation_history = [905:A, 952:D, 953:A, 992:D, 997:A]` →
`confirmed_idx` collapsed to **997**. The `sd:POI` proximity gate
(`zone_proximity.py`) checked `idx < confirmed_idx` and so treated the POI
as inactive until 997 — even though it was genuinely active at idx 926
(inside the `[905,951]` stretch). Result: the cycle's first `sd` trigger
slipped 926→1017, and the `954` `opp_sd` was locked out behind it (opp_sd
can only fire after an sd). Two proximity candles vanished. Fixed by making
the gate ask per-candle activation instead of comparing against the scalar.
(That history is as of 2026-05-26 and held through save `0a4eadc`. Since Plan F,
2026-09-24, a re-entering gap counts from its first c3, so both re-activations
land one candle later: this POI (IC 865) now reads
`[905:A, 952:D, 954:A, 992:D, 998:A]` and the scalar collapses to 998. The
lesson is unchanged.)

**Fix shape:** new pure leaf module `zones/poi_lifecycle.py`:
- `active_stretches_from_history(history, open_end_idx)` — pairs
  `active=True` with the next `active=False` into `(start,end)` stretches
  (the shared primitive; `charting/_zone_render.compute_poi_active_stretches`
  delegates to it so chart fills and any other per-candle reader can't drift
  apart).
- `poi_active_as_of(zone, idx)` — True iff `idx` falls in an active stretch
  (respects `end_idx` as a hard cap). The proximity gate called this until
  PLAN_Q (2026-10-14): since then it reads a POI like a KL zone — at every
  candle of its scan, never the history (so no stretch can hide it).
- `poi_confirmed_idx_as_of(zone, idx)` — start of the active stretch
  containing `idx` (the per-candle replacement for the scalar; the chart
  hover `z_conf` showed this until PLAN_Q, e.g. 905 at candle 926, not the
  collapsed 997 (998 since Plan F) — since PLAN_Q it shows
  `zone_proximity.poi_unclamped_activation_floor_idx`).

**Rule:** to answer "is this POI active at candle X?" (or "what is its
confirmed idx as of X?"), ALWAYS walk `activation_history` via
`zones/poi_lifecycle.py` — never read the scalar `confirmed_idx`. The scalar
survives only as a legacy chart fallback (zones with no history) and the
debug print. See LANDMINES "POI Activation Is Per-Candle, Not a Scalar Span"
and POI_ZONES_SPEC "Zone Data Fields".

---

## A POI's existence is gated on its fib being open-or-locked — cap a fib *before* POI derivation and the POI vanishes

**Principle:** POI derivation reads each fib through the gate `(fib.active AND
fib.end_idx is None) OR fib.locked` (`poi_zones.py:446`). `locked` == "the fib's
CTS was confirmed." So a **never-confirmed** fib's ONLY ticket into POI is the
left branch — "still open" (`end_idx is None`). The moment something stamps an
`end_idx` on it, that ticket is void and (being unlocked) it has no `locked`
fallback → **no POI is derived from it**.

**Why this matters (cap ordering):** `_finalize_lifecycle_fields` runs *before*
`derive_poi_zones` in `_run_downstream_pipeline`. If the cycle end (cap) is fed
into the fib's terminal *there* (pre-POI), a still-forming sub fib looks "ended"
at POI time and its POI is suppressed. The baseline applied the sub cap *after*
POI (post-hoc loop), so those fibs were still open at POI time → POI built. Moving
the cap pre-POI is therefore a **behavior change**, not a refactor: it suppresses
POIs from fibs that ended without ever CTS-confirming. (This is intentional for
**real** structural ends — reversal / genuine next-cycle — but the **data/window
edge must NOT cap** them; see LANDMINES + PART4 §5 "data boundary is not a
terminator". `locked` fibs are immune either way — they always feed POI.)

**Rule:** when changing *when* a fib's `end_idx` is set relative to
`derive_poi_zones`, expect sub-POI count changes. KL/POI can inherit a cap freely
(nothing is derived *from* them); fib cannot, because POI is derived from it.

---

## Sub structure events out-of-idx-order? Suspect entity-absolute pollution of `is_range_confirm_idx`

**Symptom on a sub chart:** BOS and CTS dot markers don't alternate the
way they should — by chart-marker idx, you see `BOS → BOS → CTS → CTS`
where you expect `BOS → CTS → BOS → CTS`. Equivalent in the
`_M15_<entity>_structure_events.csv` dump: the `cycle_id` of confirmed
events goes forward then backward (e.g., `0, 1, 0, 1`) when sorted by
the chart's marker idx (`bos_anchor_idx` for BOS — `BOS_CONFIRMED.idx` before
Plan E E4b —, `cts_anchor_idx` for CTS).

**Root cause:** `is_range_confirm_idx` is computed entity-absolute on
the wide M15 df, then sub slices retain those values after
`reset_index(drop=True)`. The MS engine reads them as slice-local,
polluting back-fill bounds and leaking the CTS extreme past the eventual
pullback apply candle. See LANDMINES "Sub Slices Must Re-Derive
`is_range_*` Labels After `reset_index`" for the full mechanism.

**Quick diagnostic:** dump the sub's structure events CSV and filter
`RANGE_STARTED` events for the `sub_id` (was `sub_sid`). If you see any `idx` value
≥ `len(M15) * 2` (e.g., 8026 when the M15 data has ~4228 rows), the
pollution is present:

```python
import pandas as pd, ast
df = pd.read_csv("artifacts/debug/..._M15_counter_structure_events.csv")
df['meta_d'] = df['meta'].apply(lambda s: ast.literal_eval(s) if isinstance(s,str) else {})
rs = df[df['type'] == 'RANGE_STARTED']
# any idx > ~4500 on a ~4228-candle M15 window is post-double-shift garbage
print(rs[['idx', 'meta']].head())
```

**Fix:** `_build_geometry` (was `build_one_sid`) re-derives the range columns after the slice.
If you add a NEW pre-computed positional-index column to the M15 prep
pipeline, you must also re-derive it on the sub slice for the same reason.

---

## `artifacts/debug/` accumulates files from prior runs with DIFFERENT config windows — glob the current window or you'll compare stale data

**Symptom:** a `/compare`-style row-level diff showed sub KL zones "vanishing"
(10 rows → 4) and a non-open zone's end mysteriously shifting — a phantom
regression that didn't exist.

**Root cause:** `artifacts/debug/` is never cleared between runs. A prior session
used a shorter window (`...2026-01-07...`); the current window is
`...2026-01-20...`. A loose glob like `glob('artifacts/debug/*_M15_counter_kl_zones.csv')`
returned the **stale 2026-01-07 file** (fewer rows, shorter window), not the
current one — so the diff compared the 2026-01-20 baseline against a 2026-01-07
output and reported bogus losses.

**Rule:** when loading a debug CSV for comparison, **match the current config
window in the basename** (`NZD_USD_H1_<start>_<end>_...`), don't bare-glob the
suffix. The `/compare` skill is safe because it iterates the *baseline* folder's
filenames (correct window) and looks each up by basename in `artifacts/debug` —
so trust `/compare`'s md5 verdict over an ad-hoc glob. (Periodically delete
stale-window files from `artifacts/debug/`.)

---

## Filtering MS's CTS_EST list to enforce a "true first breakout" is wrong

When implementing a "the first CTS_EST only counts if its anchor's extreme is a
new running max/min" rule, the obvious first attempt is to run MS, collect the
CTS_EST events, and walk the list to find the first one passing the rule —
discarding earlier ones. **This is incorrect.**

**Why:** MS's state machine establishes cycle N+1 only after cycle N is
CONFIRMED, and the new BOS / CTS detection uses the *prior CTS's price* as
threshold (`establishing_new_cycle` requires `st.cts_phase == "CONFIRMED"`,
then BOS_n+1 is selected against that). If MS's first CTS_EST is rejected
externally, MS's subsequent CTS_EST events were computed against the
*rejected* first CTS's threshold — they're not the "true" 2nd / 3rd CTSes
for the alternate timeline that should have skipped the rejected one.
Filtering the precomputed list yields a chain that doesn't structurally hold
together.

**Correct approach (true-first-breakout cycle-0 redesign, 2026-06-07). The lesson above still holds; the mechanics below superseded the earlier `df.pat`-walk / partial-gate approaches:**
- **ONE shared routine** `engine_v2/structure/true_first_breakout.py::find_true_first_breakout` encodes the 4 conditions: anchor closes past the BOS_0 inner (mechanism B — re-detect via the detectors with `break_threshold=bos0_inner`, NOT the threshold-free `df.pat`), valid pattern (confirmation allowed), **strict** full-pattern new extreme over `[current_start, pattern_extreme_idx)`, earliest apply/confirm idx (a tie → the earliest first candle, then `PATTERN_ORDER` `continuous>omo>omc>dm` — PLAN_Y stage 2 S4, 2026-12-25; before it `continuous>dm>omc>omo`, read before the first candle).
- The unified probe's **deterministic method** calls this routine (no MS) to decide the start; MS's **pre-CTS_0 scan-from-start mode** (`enforce_cts0_new_extreme=True`, now REQUIRING `bos0_inner`) calls the SAME routine to re-find and establish cycle-0 via its normal path, so probe and MS agree by construction. The old partial anchor-extreme gate (`_cts0_new_extreme_passes`) and the old df.pat Phase-1 walk were REMOVED. Seed-and-resume was rejected in favor of scan-from-start.
- Detail: [[project-true-first-breakout-cycle0]] (memory).

**The main sid=0|cycle=0 fix (Commit 2) uses the same scan-from-start mechanism** — `compute_structure` passes `enforce_cts0_new_extreme` + `bos0_inner` at the main pipeline's structure call. WIRED (Commit 2 `d1bd7bb`, 2026-06-16; every main reversal since Step 4, 2026-06-20).

---

## Cycle-0 Fib activation was one-shot at CTS_ESTABLISHED in cross_cycle (subs) — FIXED 2026-06-08

**Symptom:** a sub's cycle-0 Fib (and its POIs) never appears even though cycle 0
has an unfilled sd-imbalance — but only when that imbalance becomes unfilled-in-window
*after* the cycle-0 CTS-established candle.

**Root cause:** in `fib_mode="cross_cycle"` (all M15 subs) the cycle-0 single Fib
was evaluated **once, at `CTS_0_ESTABLISHED`** (`_handle_cross_cycle_cts_established`,
`cycle_id==0`): activate iff `has_unfilled` at that instant, else `NO FIB`. The
cycle-0 `CTS_UPDATED` handler then did `if key not in self._fibs: return None` — it
only *extended* an already-active Fib and **never first-activated** one. So if the
establishment candle had no unfilled imbalance, the cycle-0 Fib could never form,
even as the CTS extended and unfilled imbalances appeared.

**The asymmetry that revealed it:** the H1-main `sid≥1` cycle-0 path
(`_handle_cycle0_cts_updated`, Scenario 1) ALREADY re-checks and first-activates on
`CTS_UPDATED` (lines ~1213-1231). Only the cross_cycle (subs) path was one-shot.

**Fix:** `_handle_cross_cycle_cts_updated` `cycle_id==0` now first-activates when the
Fib isn't yet active — recompute `has_unfilled` over `[BOS_0, cts_idx]` as-of
`cts_idx` (BOS from `_bos_by_cycle[(sid,0)]`) and activate if present
(`meta["activated_on"]="update"`), mirroring the Scenario-1 path. Idempotent (once
active it routes to the update path). H1 main unaffected (its path already did this).
/compare vs `f2f5e35`: H1 main + confluence byte-identical; counter gains exactly
1 cycle-0 Fib + 2 POIs (sub (0,2,0)); kl_zones/sids/structure_events/wvmi unchanged
(a fib-tracker activation is downstream of MS).

**Since Plan F (2026-09-24) both re-checks are asked AT the update's moment:**
`_handle_cross_cycle_cts_updated` calls `_has_unfilled` (raw `CTS_UPDATED` →
`evaluated_at` = its `ev.idx`; a pattern-path update → its apply candle `confirmed_at`, since Plan E E3·0),
and `_handle_cycle0_cts_updated` re-asks via `_c0_has_unfilled_now` instead of
reading the cycle-0 cache (the cache stays uncut: it is Scenario-2 cond2, judged
at its later use). A gap whose c3 closes after the update first-activates the
fib at a later update, not this one — measured: M15 sub 3 cycle 0
`activated_at` 61 → 62 (slice-local, both lenses); M15 confluence sub 2 cycle 0,
no longer activated at its lag-0 CTS_ESTABLISHED (53, slice-local), now activates
through this path at 54 (slice-local; = 2369 entity-absolute, the frame the fib
CSV exports since Post-E·2) (`activated_on: "update"`). IMBALANCE_FILL_SEMANTICS.md
"Knowability — the c3 rule".

**Surfaced by** the true-first-breakout cycle-0 work: moving CTS_0 changed which
imbalances fell in cycle-0's window at the establishment instant, exposing that the
one-shot was silently dropping cycle-0 Fibs whose imbalance arrived later.

---

## `bos_threshold` is reset to the ORIGINAL BOS at CTS confirmation, discarding expansion (FIXED 2026-06-01)

**Symptom:** a structure reverses *earlier* than it should. Two MS runs with
byte-identical event streams for hundreds of bars suddenly diverge at the
reversal: the buggy one reverses against a *stale, un-expanded* BOS threshold.

**Root cause:** `bos_threshold` follows a different lifecycle from
`cts_threshold`, but the code treats them the same at CTS confirmation:

- **BOS locks at BOS_CONFIRMED** (`_emit_bos_confirmed`, ~line 1813 sets
  `st.bos_threshold = price`). From then on it legitimately *expands* via the
  barrier wick-cross probes (`_bos_barrier_step`, ~lines 624/640/658/674,
  emitting `BOS_THRESHOLD_UPDATED`). The reversal/breakout check reads this
  stored `st.bos_threshold`.
- **CTS only locks at CTS_CONFIRMED** — so re-initializing `cts_threshold` at
  confirmation is correct.
- **The bug:** both CTS-confirmation paths *also* re-init `bos_threshold` to
  `st.bos.price` (the ORIGINAL BOS level; `st.bos_confirmed` before Plan E E2a) — pullback path ~line 1500,
  proximity path ~line 2013. This **discards any expansion that happened in
  the window `[BOS_CONFIRMED, CTS_CONFIRMED]`**. It's a copy of the (correct)
  `cts_threshold` init wrongly applied to a threshold with a different
  lifecycle.

**Contrast — CTS breakout (establishing a new cycle) does this correctly:** it
uses `_range_breakout_threshold()` = live `range_hi`/`range_lo`, which always
tracks the expanding zone. Only the BOS-reversal path reads a stored value
that CTS-confirmation clobbers. (Verify with main zone base 430: its CTS
breakout fires at the *expanded* threshold 636, not 635.)

**Why it surfaces on pullback far more than proximity:** the bug is symmetric
(both confirmation paths reset), but pullback confirmation usually lands much
LATER than proximity (proximity fires as soon as price nears the zone;
pullback waits for a full pattern), so the `[BOS_CONFIRMED, CTS_CONFIRMED]`
window is longer → more chance a BOS expansion falls inside it → more chance
of clobber. A BOS confirmed directly at its expanded extreme (no pre-confirm
expansion) makes the reset a no-op, which is why it stayed latent so long.

**Diagnosis tip:** the frozen value is in the `REVERSAL_CANDIDATE` event meta
as `bos_frozen`. Compare it against the `BOS_THRESHOLD_UPDATED` price the zone
expanded to — if `bos_frozen` < the expanded value (sd=+1) it's the stale
original. Concrete instance (Session 3, 2026-06-01): confluence (1,2) sub
BOS confirmed 0.57806 → expanded 0.57827 @3806 → CTS_CONFIRMED@4157 reset to
0.57806 → reversed at 4179 (against 0.57806) instead of 4200 (against 0.57827).

**Two sibling inconsistencies found in the same review** (pullback vs proximity
CTS-confirmation paths should behave identically post-confirm):
- `cts_threshold` is synced inline at confirmation on the pullback path
  (`_sync_thresholds_from_range`, ~line 1504) but NOT the proximity path
  (relies on the next candle's `_expand_range` → 1-candle lag).
- Proximity confirmation *creates a range* but never calls `_set_state`, so it
  leaves `range_active=True` with state still BREAKOUT — the only
  range-creating path that doesn't set a coherent state
  (`_finalize_range_candidate_offline` sets RANGE ~line 1116; the pullback
  path sets PULLBACK ~line 1503). NOTE: `st.state` gates pattern dispatch
  (~line 992 — pullback patterns suppressed in NONE/PULLBACK/PULLBACK_RANGE,
  allowed in BREAKOUT/RANGE), so changing this can shift downstream pattern
  eligibility — the highest-risk of the three fixes.

**Fix (DONE 2026-06-01, all 3 in one commit):** deleted the `bos_threshold`
reset at both CTS-confirmation paths (kept `cts_threshold`); added the inline
`_sync_thresholds_from_range(candle_idx)` to the proximity path; added
`_set_state(MarketState.RANGE, candle_idx, ...)` inside the proximity path's
`if not st.range_active:` range-creation block (gated so it only fires when
proximity CREATES the range; prior state is provably BREAKOUT there). Verified
blast radius: the only behavioral state-gate (pattern dispatch ~line 992)
buckets BREAKOUT and RANGE identically, so fix #3 shifts no pattern
eligibility.

**/compare vs `8865c10`:** H1.main 8/8 + M15.counter 5/5 byte-identical;
deltas confined to M15.confluence. The documented (1,2,1) `subsequent_confluence`
reversal corrected **4179→4200** — `bos_frozen` went from the stale `0.57806`
to the fully-expanded `0.57898` (barrier probes had pushed it even past the
`0.57827` first spotted). Same 13 sids, no drops. Fixes #2/#3 produced zero
independent byte-changes on this window (proven by H1.main + counter
byte-identical — proximity never hit the pre-expanded-range or
create-range-from-BREAKOUT case there); their correctness rests on the static
blast-radius analysis. 309 tests green. See
`project_unified_identify_start_probe.md` (MS fix = Step 3 lead item).

---

## A Lifecycle Floor That Lives in a Build Function Is Lost by Any Path That Bypasses It (3.2b, 2026-09-10)

**Symptom:** Stage 3.2b (`9fd3143`) added `render_unique_sub` to render each
pooled sub once per lens. Chart review showed five sub structures that were
inert outlines in the baseline (`confirmed_idx 3611, status inactive`) suddenly
fully live, zones filled hundreds of candles early, and a counter sub cut off
at 2844 "by a structure not on that chart". 418 tests green throughout.

**Cause:** the parent-cycle lifecycle floor (plan B1) was computed as a
**local variable inside `build_one_sid`**
(`_floor_abs = max(start_trigger_idx, parent_floor_m15)`), never stored on
the `TriggerRecord` or the `PooledStructure`. `render_unique_sub` bypassed
`build_one_sid`, read the record's raw `trigger_dt`, and the floor was
silently gone. The cross-chain cut was a *consequence*: same-direction
replacement compared other subs' equally-unfloored starts. Root cause was the
SPEC — §17.6 defined `start = min(trigger_dt)` and stopped; the code
implemented it faithfully ("incorrect docs, faithfully implemented" — the
mirror image of the usual failure).

**Lesson:** a lifecycle value that clamps *when an object is active* is a
property of that object. Put it ON the record/sub (`start_idx` = already
floored) at creation; never re-derive it per consumer. And when a spec rule
is a *refinement* of an existing rule (§17.6 refining §5), the spec must
restate the parent rule, not assume it. Diagnosed by a keyed diff of the KL
zone CSVs (`(anchor_idx, base_idx, cycle_id, struct_direction)` — immune to
the `sub_id` renumber): every parent-sid-1 zone flipped `inactive→ended`.
Canonical fix = the TriggerRecord model, `memory/project_sub_structure_pool_architecture.md`.

**Fixed by Plan C (2026-09-20).** The floor is a FIELD of `TriggerRecord`:
`start_idx = max(probe_finalize_idx, trigger_idx, parent_floor_idx)`, set ONCE
at record creation by `lifecycle_sweep._Sweep._resolve_and_record` (step 5),
with `parent_floor_idx = ParentTables.floor(S, C)` from
`multitf/parent_tables.py` kept alongside as the diagnostic copy. Every
consumer — the sub-end aggregation (phase 4), the sibling read
(`start_idx <= hi`), the projection's `lifecycle_floor`
(`render_sub_projection`: `sub.start_idx - slice_begin`, where `sub.start_idx`
is the first live record's `start_idx`), the chart's `owner_by_idx_dir`
window, the WVMI window, `SidRecord.start_idx`, `_triggers.csv` — reads the
stored value; nothing re-derives it. `build_one_sid`, `_floor_abs`,
`render_unique_sub` and `TriggerRecord.trigger_dt` are gone. Measured on the
first Plan C replay: the four (1,0)/(1,1) triggers — the source of every
"suddenly live" zone in that diff — are unresolved (`degenerate_parent_cycle`,
LANDMINES "Collapsed Parent Cycles" — the reason is `collapsed_parent_cycle` since PLAN_N N4), and every record's `start_idx` equals
the predicted table. The spec side of the lesson was applied too: PART4 §17.4
states the floor on the record and restates the §5 clamp it refines.

---

## `ProbeResult.finalize_idx` Is Native-M15 OR a Mapped H1 Value Depending on `finalize_condition` — Don't Assume Either (2026-09-10)

`finalize_idx` is a single int but its provenance differs by exit:

| `finalize_condition` | value | frame |
|---|---|---|
| `second_cts_reached` | 2nd `CTS_ESTABLISHED` moment (`meta["confirmed_at"]`) from the probe's own MS run — the candle the early stop keys on (Plan B, 2026-09-20; was `.idx`, then the anchor — equal on this window: 1020/1020, 2608/2608) | native sub-TF |
| `reversal_in_probe` | reversal apply idx | native sub-TF |
| `no_retrace` (cycle 0 confirmed in-window) | `CTS_0_CONFIRMED.idx` | native sub-TF |
| `no_retrace` (else) / `end_idx_reached` / Phase-1 | `probe_end_idx` (the probe's search bound — was spelled `end_idx` before Plan C renamed it, 2026-09-20; the `end_idx_reached` condition NAME is unchanged) | **mapped** from the parent (price-mapped `cts_anchor_idx` for `first_confluence`; last-of-hour for the sibling-referencing variations; the reversal candle for the reversal handoff — native) |

**Its role under §17 (Plan C):** `ProbeResult.finalize_idx` becomes the
record's **`probe_finalize_idx`** — a HISTORICAL field, ONE input to
`TriggerRecord.start_idx = max(probe_finalize_idx, trigger_idx,
parent_floor_idx)`, never a lifecycle value by itself (it may precede the
trigger: FC(0,1) 2608 < 2611; it may exceed it: FC(0,0) 1020 > 463). On a
probe-cache hit it is INHERITED raw from the first probe of that key — the
record's own probe never ran, so its `probe_finalize_condition` is the cached
one too (LANDMINES "Probe Cache Keys Are Shared by Reversal Handoffs": three
such records on the reference window; e.g. FC(0,1) now carries 2470
`no_retrace` from the sub-1 reversal handoff instead of its own 2608
`second_cts_reached`, and `start_idx` is 2611 either way). Read
`_triggers.csv` with that in mind: a `probe_finalize_idx` far below
`trigger_idx` with a Phase-1-looking condition on an FC record is a hit, not a
mapper bug. The probe's OUTPUT anchor is `ProbeResult.starting_idx` (was
`start_idx`) — the pool key.

Live run on the 2025-11→2026-01 window (`debug/probe_fc_finalize.py`):
FC(0,0) 1020 and FC(0,1) 2608 are native 2nd-CTS values (2608 lands 3 candles
*before* its own trigger at 2611 — the parent floor repairs it); FC(1,1) 3047
and FC(1,2) 3621 are the price-mapped parent anchor; FC(1,0) 2844 was a native
`CTS_0_CONFIRMED` that only existed because of the MS bounds leak (LANDMINES
"Bounded MS Runs Must Not Read Past `end_idx`") — **fixed by Plan A
(2026-09-19): FC(1,0) is now 2843, the else-branch `end_idx`, so all three
`no_retrace` FCs are the price-mapped bound.** So: (a) the `else end_idx`
branch is the COMMON case, not an edge; (b) do not "fix the mapping of
finalize_idx" — only the `end_idx`-derived branch is mapped, and changing that
mapping also moves the probe's search bound and therefore `starting_idx` (the
pool key); (c) historically, when a value looked one candle past a mapped
bound the cause was the bounds leak, not the mapper — since Plan A the MS
post-run assert makes that impossible, so a value past a mapped bound now
points at the mapper (or at L5b, the probe's ad-hoc BOS_0 read).

**Two different "anchor"s** (GLOSSARY): the parent's `cts_anchor_idx` (H1,
`CTS_CONFIRMED.meta`, the probe bound) vs the probe's own M15 `cts0_anchor`
(Phase-2 MS `CTS_0_CONFIRMED`). Conflating them cost a full discussion round.
The parent's `cts_anchor_idx` is a market-structure-realm anchor (the CTS endpoint).
A pattern-realm anchor is a different thing — e.g.
`CTS_ESTABLISHED.meta["pattern_anchor_idx"]` is the breakout pattern's FIRST candle — so never
compare anchor fields across realms (GLOSSARY "Naming Standard";
ARCHITECTURE.md "`ev.idx` convention", "Anchor has two realms").

---

## `REVERSAL_CANDIDATE.meta["pattern"]` Is Always `"?"` (found 2026-09-19; FIXED 2026-10-28, PLAN_X X1)

> **FIXED 2026-10-28 (PLAN_X X1, the user's pick at the Week 9 Part 1 item-10 sweep):** both sites read the
> `PatternEvent`'s `name` directly (no fallback). On the reference window the 6 candidates now name their pattern
> (H1 897 `continuous`; confluence `one_maru_continuous` ×2, `continuous`, `one_maru_opposite` ×2) — each equal to the
> `pat` of the STATE_CHANGED → reversal that realised it — and the H1 reversal-candidate hover at 897 shows it. Pins:
> `tests/test_plan_x_reversal_candidate_pattern.py`. The lesson stands: a `getattr(…, "x", None) or …` chain on a
> frozen dataclass hides a wrong field name forever — read the field directly. The history below is as found (both
> functions it names were removed by PLAN_Y stage 2 S8, 2026-12-26: the candidate is written in `_bos_barrier_step`
> on the candle the reversal is decided, with `ev.name`; the `[RV_SCHEDULE]` debug line is gone).

`_schedule_reversal_from_anchor` (and `_maybe_apply_pending_reversal`'s debug line) reads the
pattern name as `getattr(ev_r, "pat", None) or getattr(ev_r, "pattern", None) or "?"`, but
`PatternEvent` carries it as `.name` — so every `REVERSAL_CANDIDATE` event (and the `[RV_SCHEDULE]` /
`[RV_APPLY]` debug lines) report `pattern='?'`. The `STATE_CHANGED → reversal` event's `meta["pat"]`
is correct (it uses `ev.name`), so use that when you need the reversing pattern. Found by the Plan A
L4 fixture verifier; a one-line fix (`ev_r.name`) for a later commit — it changes event meta, so it
gets its own `/compare`.

---

## `ref=cts_confirmed` in a Replay Log Does NOT Mean the Derived CTS Zone Was Used (2026-09-19)

> **Update 2026-10-28 (PLAN_W 9c-2, the user: "Derived, as of the read"):** the sub readers now pass the winner's
> OWN sub's CTS KL zones as of the read (`entity_df_mutation._cts_kl_zones_as_of`), so a CTS_CONFIRMED winner
> reads its derived zone — the branch below is no longer dead for subs. The token lesson stands: `ref=…` is still
> the winning event's TYPE on both branches. Measured before the switch: the ad-hoc zone = the derived zone's INIT
> step in 11 / 11 reads; as of the read 10 / 11 (one expansion, no start moved). The rest is the 2026-09-19 history.

`build_reference_zone_from_cts_event` has two branches: the CONFIRMED branch (find the existing CTS
KL zone for `(structure_id, cycle_id)`) and the ad-hoc fallback (`_derive_cts_zone_ad_hoc`). **Both**
label the returned `ReferenceZone.source` by the winning EVENT's type — the derived branch hard-codes
`"cts_confirmed"` (`reference_zone.py:373`) and the ad-hoc branch maps `CTS_CONFIRMED → "cts_confirmed"`,
`CTS_UPDATED → "cts_updated"`, else `"cts_established"` (`:383-388`). So the `ref=…` token in the probe
log lines cannot tell you which branch ran. A review this session inferred "8 probes use the derived
zone" from that token; the truth is the opposite:

**For subs the CONFIRMED branch is dead.** `_find_existing_cts_kl_zone` requires `source_kind == "CTS"`,
but `_run_downstream_pipeline` derives the full KL set internally and returns `source_kinds=["BOS"]` for
subs — and that BOS-only list is what both readers get (the reversal probe reads `downstream["kl_zones"]`,
the sibling-CTS read reads the mirrored `attrs["kl_zones"]`; the sub KL CSVs contain zero CTS rows). Every
sub reference zone is ad-hoc-derived today. Consequence for Plan C: passing `kl_zones=[]` to the
primitive from the pool path is exactly behaviour-preserving. If you want to know which branch ran, log
inside the primitive, not the `source` field. Follow-up (unscheduled): whether subs *should* get the
derived CTS zone.

**Landed that way (Plan C, 2026-09-20).** Both pool-path readers pass `kl_zones=[]` to
`build_reference_zone_from_cts_event` for exactly this reason: the sibling read
`_build_sibling_cts_ref_zone_from_pool` (`kl_zones=[]`, `df=` the shared entity-absolute M15 frame,
`sid=0`, `idx_window=(lo, hi)`) and the reversal handoff `_resolve_reversal_start` (`bounded.events, [],
bounded.df, sid=0, idx_window=None`). Neither reader has a KL zone list to hand over any more — pool
geometry is cap-free MS output with no KL derivation (`build_or_get_geometry`), and the per-trigger
mirror-then-read of `attrs["kl_zones"]` is gone — so `[]` is not only behaviour-preserving, it is the
only honest input. The `ref=cts_confirmed` / `ref=cts_updated` / `ref=cts_established` token in the
`[entity_compute] unified_probe (...)` lines is still the winning EVENT's type. Reopening the derived-zone
question meant deriving CTS KL zones from the pool geometry on demand — done by PLAN_W 9c-2 (2026-10-28):
`_cts_kl_zones_as_of(sub, read moment)`, the winner's sub only (several siblings' events compete, all sid 0).

---

## A Cycle Cannot Be Established Inside an Open Reversal Watch — MS Invariant 4 (2026-09-20) — RESOLVED (2026-09-29: a new cycle ENDS the watch)

Found while crafting Plan B's §4.1 "quiescence" fixture (a reversal watch open at the moment the
2nd `CTS_ESTABLISHED` fires). Establishing a cycle writes the new BOS (`_emit_bos_confirmed`,
`BOS_1` = the pullback extreme, `_select_bos_on_breakout`) and therefore moves `bos_threshold`; the
close-break candle that opened the watch lies inside that pullback window with `l <` the frozen
BOS, so **any breakout that establishes a cycle while a watch is active moves `bos_threshold`
during the watch** and `_check_invariants_df` raises `[INV] bos_threshold changed during reversal
watch` post-run (default `debug_invariants=True`; every real caller). Two search-built fixtures
reached the state and both raised; they only "worked" with `debug_invariants=False`. The reachable
shape is the reverse order **inside one `_step_anchor` call**: the breakout applies (BOS written),
then `_post_apply_range_check(apply_idx)` back-fills the apply candle's range window and a
close-break in that back-fill opens the watch — `tests/test_ms_stop_after_cts.py::_make_watch_over_second_cts_data`
(2nd CTS idx 9 / moment 10, watch at 11 inside the same step, reversal at 14). Whether invariant 4
*should* forbid the first order is an open MS question, not a Plan B one — record, don't change.
**Update 2026-09-29:** the check now compares only rows of ONE watch (same `reversal_bos_th_frozen`). Back-to-back
watches — an expiry rewinds to anchor + 1, whose candle opens a new watch on the moved barrier — tripped it as a
false positive (the author's samples: 410 / 600 perturbations of the F3 landing review's fixture, 3 / 24k random
tails, all of this kind); the case above (a BOS moving inside one watch) still raises and is reachable on REAL rows —
the invariant-4 landing review built one (`_make_double_rewind_data()[:6]` + 5 candles: watch 4, cycle 1
established at 7 inside it, reversal at 8) and found 2 in 24k random tails (vs 82 false positives): a live,
pre-existing crash path while the question above stays open (MARKET_STRUCTURE_SPEC "Invariants";
`tests/test_ms_invariant_watch_identity.py`).
**Resolved 2026-09-29 (user decision): a new cycle ENDS the open watch** (MARKET_STRUCTURE_SPEC "A new cycle ends an
open watch"; pins `tests/test_ms_new_cycle_ends_watch.py`) — its pending reversal is dropped, a later close beyond the
new BOS opens a new watch, and the `BOS_CONFIRMED` records `ended_watch_pattern_anchor_idx`. So a cycle IS established
inside an open watch, and that ends it; invariant 4 can no longer fire through it (a pure tripwire). The title's
premise was the symptom: the case was common, not impossible — ~38% of random tails establish a cycle inside a watch,
almost always one whose pattern confirms ON its expiry, so the expiry rewound the new cycle away (the double-rewind
fixture's first-pass cycle 1 @8 was exactly this; under the new rule it stands, and that fixture's J1 rewind is gone —
the tests built on J1 were re-derived). The reverse order above (the watch opened in the new cycle's post-apply
back-fill) is unaffected: that watch freezes the NEW BOS.

Also reproduced there: the Plan B §2 "rebuilt-prefix" exception (`_make_double_rewind_data`) — two
expiry-rewinds, one before the 2nd CTS and one after the early stop; `_rewind_to` replays from 0
ignoring the earlier jump (LANDMINES "MarketStructure Deep-Couples…" 1), so the exit classifier
reads `cts_est=[2, 8, 12]` while the early stop read the post-J1 `[2, 12]`. No instance on the
reference window (zero rewinds in any FC Phase-2 run); pinned by a strict `xfail` until 2026-09-29 — J1 existed
only because of the in-watch cycle @8, which now ENDS the watch: the fixture rewinds once, the early stop and
classify-at-exit agree (finalize 8), the xfail was dropped and `TestRebuiltPrefixException::test_mechanism` pins
the agreement. No instance known under the new rule (0 in 36k random tails; the fixture with candle 8 kept
below the CTS rewinds twice with agreeing prefixes). **Unreachable since F3b (2026-09-29):** no watch expires (a
pending confirming ON its expiry candle applies) and the expiry rewind was removed — MS never rewinds.

---

## Phase-1 Incumbents Must Be STARTED Records, Not Interval-Active Ones (Plan C, 2026-09-20)

**Found by:** the same-idx collision case in `tests/test_lifecycle_sweep_unit.py` while
implementing the sweep (`multitf/lifecycle_sweep.py`). Plan C §4.3′ wrote phase 1 as `inc =
pool.active_record(lens, S, C, direction, at_idx=t)` (the interval rule on `trigger_end_idx`:
`not is_zero_length and start_idx <= t and (trigger_end_idx is None or trigger_end_idx > t)`) and
"queue a `same_dir_replacement` end for the incumbent at `t`".

**The trap:** the interval rule is a property of the RECORD, not of the sweep's progress. When two
records of the same `(lens, parent_sid, parent_cycle_id, direction)` for DIFFERENT subs both start at
`t` (the acausal collision §17.6 warns about), the earlier-`seq` record's `RECORD_START` runs first; at
that moment `pool.active_record` also returns the later-`seq` record — its `start_idx <= t` and it has
no end yet — because its own `RECORD_START` is merely still queued. The earlier record would then
freeze the LATER one as its "incumbent", inverting the collision rule ("the later `seq` replaces the
earlier"), and the sub-level `start_idx` / `end_idx` of both subs would come out swapped.

**Fix (as landed, `_phase1_record_start`):** the incumbent candidates are filtered to records whose
start moment has RUN — `r.seq in self._active and r.is_active_at(t)` — so only a started record can be
replaced. And when the collision is real (`inc.start_idx == rec.start_idx`), the incumbent is frozen
IMMEDIATELY in phase 1 (`trigger_end_idx = t`, `end_reason = "same_dir_replacement"`, `ended_by_sub_id`,
`end_idx`, removed from `_active`; `WARNING [sweep] same-idx start collision` logged) rather than queued
to phase 3 — it is zero-length by construction (`end == start`), and a zero-length record must
participate in nothing, so deferring to phase 3 would let phase 2 (`SUB_START`) read it as live for one
moment. The ordinary replacement (`inc.start_idx < t`) is still queued to phase 3 as a candidate.
`pool.active_record` keeps the pure interval rule (it is the right test everywhere else — the sibling
read, the spawn rule's `is_live_at_reversal`, the post-sweep asserts).

**General form:** in a moment-ordered sweep, "active" has two readings — the record's interval says
where it WILL be active; the sweep's `_active` set says which starts have been APPLIED. Any phase that
mutates another record based on "who is active now" must use the applied set, or it will act on a
record that does not exist yet at that phase (LANDMINES "The Sweep Phase Order Is Load-Bearing",
rules 4 and 6). Not observable on the reference window (no same-idx collision there); the unit test is
the only guard.

---

## A Predicted +1 Shift Can Be Masked by an Equal Floor (Plan C, 2026-09-20)

**Prediction:** the moment-not-extreme rule (`compute_cycle_lifecycle` start =
`max(CTS_ESTABLISHED.meta["confirmed_at"], struct_start, floor)` instead of `.idx`) was expected to
move three M15 sub-cycle lifecycle-start ROWS by +1 candle (2 unique cycles; sub `2639/−1` is on both
lenses) — the three saved M15 `CTS_ESTABLISHED` rows whose extreme precedes the apply candle:
1223→1224 and 2828→2829 ×2.

**Measured on the first Plan C replay:** ONE visible shift — sub `454/+1`'s cycle-1 END
1223→1224 (the pass-through end follows the next cycle's clamped start; that next cycle's
`CTS_ESTABLISHED` has extreme 1223 and moment 1224). The 2828→2829 cycle start (one cycle, two lens
rows) belongs to sub
`2639/−1`, whose lifecycle floor is 2829 on BOTH lenses under Plan C — the unique sub's `start_idx`,
which is its reversal-born confluence record's `start_idx = R = 2829` (its counter record starts
later, at 2843, but the floor the projection passes is the SUB's start, and there is one projection
for both lenses). The zone layer clamps every cycle start at that `lifecycle_floor`, so
`max(extreme 2828, floor 2829) = 2829` and `max(moment 2829, floor 2829) = 2829` — identical. A
clamp EQUAL to the new value hides the shift; nothing was wrong on either side.

**Rule for the next prediction of this kind:** count a lifecycle shift as observable only where the
floor that will be applied is STRICTLY below the new value. For a sub cycle that floor is the unique
sub's `start_idx` (`render_sub_projection` → `lifecycle_floor`); for a main cycle it is the reversal
handoff `struct_start`. Write the prediction as "N candidates, M observable" and list the masked ones
with the floor that masks them, so a `/compare` showing fewer shifts than candidates is not mistaken
for a lost change — and one showing MORE is still a regression.

## An IC / POI Rule Change Can Move MS Outcomes in a Fixture — Through the sd-Proximity Read (PLAN_K landing B, 2026-10-09)

MS confirms a CTS by sd-proximity against the cycle's POI inner, and that inner comes from the SAME IC pick as
the drawn POI (`poi_inner_for_fib` → `select_ic`, PLAN_H D2 — a pattern's IC or, since PLAN_L L2, a ranked one). So a change to which candles are IC
candidates is also an MS change. Landing B (the IC reference condition applied) moved NOTHING in MS on the reference
window, yet broke 4 MS tests in `test_plan_j_j2_new_cycle_break.py`: their 302 / 167 fixture (H1 buy) confirmed cycle
1 by proximity at 30 on a POI whose IC (high 0.6166) lies past CTS_0's confirmed price 0.6122 — cut now, so cycle 1
confirms at 40 and the J2 void breakout those tests pin never forms. The failure looked like an MS regression (MS's
log came back EMPTY); the cause was one POI read.

**Rule:** when an IC / POI selection rule changes and an MS-level test fails, compare MS's POI reads first (spy
`structure_engine.poi_inner_for_fib`: moment, fib, the reference, the inner — on the old and the new tree) before
touching MS. If the fixture pins MS logic, neutralize the POI rule in THAT harness (here `neutral_ic_reference=True`)
and pin the cascade itself as the rule's own MS test (`test_plan_k_landing_b.py`). A window `/compare` with no MS
delta does not prove the rule leaves MS alone — the variant replay only sees the window's data. Second case, PLAN_L L2
(2026-10-10, the ranking rules): `test_ms_reversal_terminal`'s P3 fixture — cycle 1's only IC candidate (the BOS anchor
7, no pattern) became a ranked IC, its inner 0.6107 moved the sd-proximity range start 12 → 11 (one MS read, at 10);
the fixture pins the terminal, not the IC rule, so its MS read is stubbed to "no POI" (`monkeypatch.setattr(
structure_engine, "poi_inner_for_fib", lambda df, fib, ft, **kw: None)` — `compute_bounded_structure` takes no
resolver argument; `structure_engine` reads the module global at call time).

## A new IC step in front of Steps 2–3 reshapes the fixtures' picks — make them neutral, test the step on its own (PLAN_S step 3, 2026-10-21)

Step 1B (the prior-imbalance preference) failed 34 existing tests at once (6 files) though no Step 2 / 3 rule
changed: the IC fixtures inject never-filled sd gaps (`_far_gap`) as each candidate's IMMEDIATE gap (IC condition
3), and every such gap is also the NEXT candidate's closest PRIOR gap, while the oldest candidate has none — so 1B
narrowed the candidates and moved picks the tests pin for Steps 2–3 (`two_immediate`: 7 → 13). Fix: the shared
selection fixture `test_institutional_pattern._select` adds a never-filled gap AT the BOS anchor (`_bos_gap`) and
asserts the selection 1B-NEUTRAL (passers == candidates) — every candidate passes, Steps 2–3 run over all, as
designed; direct-`attrs` fixtures got the same gap; the 1B tests opt out (`neutral_1b=False`). The gap touches no
other IC read (they all read gaps AFTER a candidate ≥ the anchor). Also: a mutant that names a merged gap by its
LAST c2 survived until a test used a merged gap — every fixture gap was one candle.

## "Why didn't the new tiebreaker move this POI?" — the tiebreakers run ONLY inside a (rank, shape) tie (IP tiebreaker update, 2026-10-09)

The institutional pattern picks the best (rank, shape) first; the tiebreakers (IC candle type → most recent before
the imbalance since PLAN_P — the immediate unfilled imbalance ran first until then, POI_ZONES_SPEC §3.4) only choose
among ICs TIED on it. A pick that
fails a tiebreaker's criterion is still the IC when it is the record's only best pattern. The user's chart review:
H1 sid 1 cyc 2 kept 832 (3C.ii) although its immediate gap 833 filled at 858 — 832 is the record's ONLY patterned
candidate; the expected 860 has an unfilled immediate gap but no pattern (continuation big ratio 0.63 < 0.65).
**Since PLAN_P (2026-10-13)** that record's IC is **859**, not 860: 832 fails IC condition 3 (the immediate gap),
the IC candidates are 859 (normal, gap 861), 860 (a PINBAR sharing that gap) and 865 (pinbar), none patterned →
ranking rule 1 excludes the pinbars → 859.

**Check, in the `*_ic_candidates.csv` rows of the record (`*_ip_candidates.csv` before PLAN_L L1):** FIRST, since
PLAN_S step 3, the record's `prior_imbalance_outcome` — `preferred` with `prior_imbalance_passer_count` <
`ic_candidate_count` means Steps 2–3 ran over the PASSERS only (`prior_imbalance_unfilled` True): count among them;
then how many IC candidates (`is_ic_candidate` True — before L1: `touches_zone` True, empty
`ic_ref_reason`) carry the best `ip_rank` — rank + shape, e.g. "3C.ii" (one → no tie, no
tiebreaker ran — `ip_tiebreak` empty on the picked row); a non-picked candidate with an empty `ip_rank` has no pattern
(`reason` = the first failing rule). When reporting a tiebreak change, also list the records where its criterion
disagrees with the pick but no tie exists — the user reviews the charts by the rule's intent (PLAN_H §6 TBU-6).

## A log line from a sub's downstream prints once per TRACKER RUN — the proximity view re-projects every pool sub ("WVMI back on the chart" step 3, 2026-10-26)

Predicting how often a line printed inside a sub's downstream (`project_to_window` → `_run_downstream_pipeline`)
appears in `run.log`: count the RUNS, not the distinct records. Besides the sub's lens projections, the proximity
overlay (PLAN_R §5.2, `multitf/proximity_overlay.project_sub_as_of`) projects each pool sub AS OF every cap it reads
(sub 1: `cap=None / 1894 / 1902 / 1940 / 1948 / 2231 / 2236 / 2343 / 2367` on the reference window). Those runs are
silenced (`_quiet_project` captures stdout) EXCEPT the lines matching the skip-grep pattern (`_VIEW_LOG_KEEP` = the
`/compare` grep), re-printed as `[prox_view] pool#N cap=…: <line>` — so an ordinary `[wvmi] CREATED / LOCKED` line
appears once per sub (its one real projection, mirrored into every lens it is on: 24 CREATED lines = H1 5 + 19
unique-sub records), but a WARNING-class line once more per proximity-view cap. Step 3's lock warning
(one collapsed record, confluence sub 1 cycle 0) prints 10 times, predicted 2: the prediction script deduplicated its
per-run captures by content, which merged the identical proximity-view runs. Slice-local indices in every such line.

**The same holds for a census that wraps `_run_downstream_pipeline`** (PLAN_W 9b, 2026-10-28): the proximity-view
runs (`log_prefix` `PROX_VIEW<pool idx>`, `cap_reason="proximity_view"`) are snapshots, not final records — the
cap ENDS the cycle live at that moment, so its unlocked fib looks "ended, never locked" (9–22 per window on five
windows, vs 0–2 in the final records). The overlay reads only the BOS zone from a view capped at a BOS_CONFIRMED
moment and the POI only from one capped at the cycle's CTS_CONFIRMED (when the fib is locked), so those records
never reach a trigger. Filter the views out (or key on `structure_path_id` + the lens) before counting
(`plans/plan_w_inputs/w9b_gate_census.py`).

---

## A Zone's `start_time` Is Its Base / IC Candle, NOT When It Became Known (thesis worked example, 2026-12-06)

**Signature:** an "as of candle t" query (a TP candidate set, a "which zones exist now" table, any backtest read)
that filters zones by `start_time <= t` sees zones the engine had not derived yet — a look-ahead.

**Why:** `KLZone.start_time` = the base candle's time (`kl_zones_v1.py`, `start_time=_time(base_idx)`); `POIZone.start_time`
= the IC candle's time (`poi_zones.py`). Both are pattern-definition (historical) fields that happen to be named like
lifecycle fields. The moment a zone is KNOWN is `meta["confirmed_idx"]` (KL: the event's moment, floored by a sub's
lifecycle start; a POI: its FIRST activation in `meta["activation_history"]`, NOT `confirmed_idx`, which is its LAST one
— none = never known); it ends at `meta["end_idx"]`. On a sub, both
are M15 entity-absolute indices and the lens CSVs carry no M15 times — put them on the clock with the M15 frame
(`plans/thesis_oq_inputs/fetch_m15_frame.py` → `m15_candles_S_X1.csv`, checked against every base / IC index in the save).

**Measured:** the first version of the thesis's order-moment example (commit `63fd258`) filtered the M15 zones by
`start_time`: counter sub 3 cycle 2's POI (IC 12-30 10:30) looked known at the H1 cycle's first sd trigger (12-31 02:00),
but it was confirmed at M15 3027 = 12-31 10:45 — and sub 2 cycle 1's CTS zone looked known at 652 (12-24 02:00) but was
confirmed at 12-24 03:00. Two of the three options' outcomes changed (`oq1_order_moment_example.py`, CORRECTED note).

**Slipped again on a POI (2026-12-24, found by the user in the replay viewer):** this entry's own rule said
`confirmed_idx` for both kinds, and the viewer's tape followed it: 4 of 20 S_X1 POIs appeared 52 H1 / 119–290 M15 candles
late (H1 s1 c2: active from 902, shown from 954). `plans/plan_y_inputs/poi_known_from.txt`; PLAN_Y §8.3.

**Rule:** any as-of read uses `confirmed_idx` .. `end_idx` for a KL zone and the first activation .. `end_idx` for a POI
(its active state inside from `activation_history`), never `start_time` .. `end_time` (the same rule as
"Lifecycle fields are real-time; pattern-definition fields are historical — never mix").

## A Test in a File That Needs the Saved Outputs Cannot Kill a Mutant; a Hook on a Module's Function Misses a Caller That Imported the Name (PLAN_Y stage 2, the S1–S3 landing review, 2026-12-25)

**Measured, two slips of one session:**

1. `mutant_runner.py` runs the suite in a COPY of `engine_v2/` — no `artifacts/`, no casebook tapes. The tests of
   `test_replay_viewer_tape.py` and `test_replay_viewer_casebook.py` fail or error in EVERY copy (the control lists
   them, "not counted"), so a pin placed there never kills anything: two `export_tape.trigger_records` mutants
   (`created_k`) survived a test that passes in the working tree. Moved to `test_replay_viewer_check_tape.py` (a
   temp-folder CSV, no saved output) → both killed.
2. A five-window measurement hooked `poi_zones.select_ic_records` and saw 0 calls: `pipeline/orchestrator.py` does
   `from engine_v2.zones.poi_zones import … select_ic_records`, so its call never looks the name up on `poi_zones`.
   The totals read "0 everything" — which looks like a clean result.

**Rule:** (1) a pin for code under `replay_viewer/` that a mutant must kill goes in a test that needs nothing outside
the copy (a `tmp_path` fixture, never the default tape / a save) — read the control line of a mutant run: any file
named there cannot kill. (2) A measurement or test hook patches the name on EVERY module that imported it
(`pz.f = orch.f = spy`), and a measurement that reports all zeros prints how many times its hook ran (`frames: 0` is
the tell) before any other figure is believed.

---

## A Hand-Built Candle Needs a Volume Direction — a Body One Way and a Close the Other Is in NO Direction (PLAN_Y stage 2 S7, 2026-12-26)

**Symptom:** a fixture's pattern disappears, or turns into another pattern, with no rule of that pattern touched
(`test_ms_bounded_equals_truncated._make_l3_priority_preemption`: `one_maru_continuous` became `one_maru_opposite`;
`test_ms_reversal_on_expiry._p3_review_rows`: the `one_maru_continuous` that established cycle 1 was gone, so the
whole structure differed).

**Cause:** since S7 the breakout patterns read a candle's direction from its body AND its close against the previous
close (`vol_dir`). A fixture written by hand with only the body in mind easily holds a **split candle**: an up body
(close above its open) that closes UNDER the previous candle's close — after a gap, or a small candle opening below
the previous close. It is in no direction: no pattern candle that must be in the direction, no confirming candle; as
the second candle after a maru it makes the pair a `one_maru_opposite`. Both fixtures had exactly one such candle
(the first: candle 6, an up pinbar closing 1.0095 under candle 5's close 1.0100; the second: candle 8, a down maru
closing 0.59411 above candle 7's close 0.59399).

**Rule:** (1) a frame handed to `BreakoutPatterns` needs `vol_dir` whenever it has `direction` (it raises otherwise);
frames built through `_prepare_df` / `compute_candle_features` get it from the prices. (2) When writing OHLC rows by
hand, check each pattern candle's close against the PREVIOUS close, not only against its own open — print
`direction` and `vol_dir` side by side. (3) The pattern tests' helper (`test_plan_y_s4_first_success._k` / `_frame`)
leaves `vol_dir` open and DERIVES it from the closes of the rows it is given, as the feature step does (since the
S4–S7 landing review: stated as "the candle's own direction", ten tests held a candle no market could make — an "up"
confirming candle that closed under the filler before it); a case about the rule states both
(`test_plan_y_s7_direction_rule._dirs`). Two older helpers STATE it and say so: `test_plan_k_landing_a._k` (the
candle's own direction) and `test_imbalance_c3_knowability._ip_ready` (flat: single candles on a flat base).

---

## A Test Rewritten for a Behaviour Change Can Lose a Pin That Was Not About the Change; a "Zero-Change" Fix Is Zero Only Once Measured (the S4–S7 landing review, 2026-12-26)

**Symptom:** (1) the cross-limit watch's tie rule (two first candles taking effect on one candle → the earlier one)
could be flipped with the whole suite passing. Before S4 a PLAN_K test killed that mutant. (2) A fix that "only makes
a boundary exact" (shape 2's 1.5 pips against float noise) was about to land with the review's zero-change fixes; the
five-window tool showed one real M15 read changing, and a sub's first CTS confirmation with it.

**Cause:** (1) S4 changed the answers of two PLAN_K fixtures, and their assertions were re-written to the new answers
(`(a, a + 3)` "the tie … goes to the earlier anchor" → `(a + 1, a + 2)`). The new answers hold no tie, so the comment's
rule was no longer exercised; the random test beside it compares the code with itself. (2) "Exact" and "as today" are
two behaviours on every real price that sits on the boundary.

**Rule:** (1) when a behaviour change forces a new expected value into an older test, read the old assertion's
COMMENT: every rule it names still needs a case that exercises it — add one if the changed fixture no longer does.
Cheap check: run the older tests' mutants (or the reviewer's `extra2_mutants.py` style one-liners) against the
pre-change and post-change test files and compare the kills. (2) A fix is called zero-change after
`pattern_reads_between.py BASE …` on the five windows prints 0, never before; a non-zero count makes it its own
landing (one cause per `/compare`).
