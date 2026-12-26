# FibState Lifecycle Spec — Design & Implementation Plan

> **PLAN_I S4 (2026-10-08) — ONE FibTracker logic for every structure.** The H1-main subsystem this spec calls
> "B" (Scenario 1 / 2 / 3, `_cross_cycle_data`, the revert, `fib_mode == "h1"`) is RETIRED: main now runs the
> subordinate path ("A" below) — `zones/CROSS_CYCLE_FIB_SPEC.md` (its Appendix A keeps the retired logic). Read
> every "B / H1-main" passage below as history; the lifecycle model (§3, §7 Option A, §15) applies to every structure
> unchanged. Renames in S4: `_m15_phase` → `_phase`, `_m15_cross_check` → `_cross_check`, `_m15_create_cross` →
> `_create_cross`, `_m15_extend_cross_anchor` → `_extend_cross_anchor`, `_m15_reactivate_cross_in_place` →
> `_reactivate_cross_in_place`, `_activate_or_update_single_m15` → `_activate_or_update_single` (line numbers below
> are pre-S4 hints). `scenario1_revert` has no producer any more (§10: `disappeared` stays as a hook).

> **Status:** Design complete (2026-05-27). **Sessions 1 & 2 IMPLEMENTED
> (2026-05-27) — Session 3 OPTIONAL/deferred.** This document is
> the cold-readable, canonical design produced from a full design session. It is
> the FIRST spec doc for `zones/fib_tracker.py` (previously the only description
> was the `cross_cycle` mode memory entry). Per-session status lives in §12.
>
> **⚠ READ §15 FIRST (2026-05-27 simplification).** After Sessions 1 & 2, we
> decided to **drop `activation_history`** (it has no consumer except one cap
> discriminator) and log the lifecycle as **scalar current values** —
> `active` + sticky `start_idx` + `end_idx`/`end_reason` + `locked` + derived
> `status`. §15 is the **current authoritative model**; it **supersedes** the
> "keep `activation_history`" decision (§8.5, decision-log #6) and the history's
> role in §8.2/§9/§11. The orthogonal-axes design (§3) and Option A (§7) are
> unchanged. §15 also folds in the start-clamp + end-pass-through wiring that
> brings fib onto the same `compute_cycle_lifecycle` machinery KL/POI use.
>
> **Scope:** Bring `FibState` onto the active/inactive/ended **lifecycle
> convention** (ARCHITECTURE.md "Lifecycle state convention"), which `POIZone`
> and `KLZone` already follow. FibState is the **last** lifecycle-like object
> off the convention.
>
> **Line numbers** below are as of 2026-05-27 and are hints — anchor on the
> method/field names, which are stable.
>
> **Plan C note (2026-09-20 — sub-structure pool landed; vocabulary + wiring
> updates, the design itself is unchanged).** (1) The sub `lifecycle_floor` /
> `lifecycle_cap` / `cap_reason` that reach `FibTracker._finalize_lifecycle_fields`
> (§15.6) are now the **unique sub's** real-time `start_idx` / `end_idx` /
> `end_reason` (slice-local), passed by
> `multitf/entity_df_mutation.render_sub_projection` →
> `pooled_structure_build.project_to_window` → `_run_downstream_pipeline`; the
> `build_one_sid` named in §15.6 is deleted. (2) The subordinate terminal that
> this document calls `lifecycle_end` is now tagged with the sub's `end_reason`
> — `"reversal"` \| `"same_dir_replacement"` \| `"parent_end"` — the value of
> `cap_reason`; the string `"lifecycle_end"` survives only as the unused default
> of the `cap_reason` parameters and is emitted by no production path. `"new_cycle"`
> / `"reversal"` / `"scenario1_revert"` / the version-internal reasons are
> unchanged. (3) The cycle lifecycle-START that `compute_cycle_lifecycle` clamps
> a fib's `start_idx` to (§15.3) and uses as the next-cycle END boundary (§15.4)
> is the CTS-established **moment** (`CTS_ESTABLISHED.meta["confirmed_at"]`),
> never the CTS anchor (`meta["cts_anchor_idx"]`, the pattern's extreme candle, a historical location —
> `CTS_ESTABLISHED.idx` until Plan E E4a made that idx the moment). (4) Sub
> fib states are attributed by `sub_id` (mirror attribution; `sub_sid` is gone),
> and `end_idx` / `start_idx` are shifted by `slice_begin` by the mirror as §15
> describes. Read every "`entity_df_mutation.py:669-678` cap" mention below as
> history (that post-hoc loop was removed by §15.6 (b)).

---

## 0. Why this exists / the one-sentence summary

Today `FibState.active` is a single stored boolean that does **double duty** —
it mixes a *reversible condition* (are there unfilled imbalances?) with
*irreversible terminal* reasons (`new_cycle`, `scenario1_revert`, `cross_failed`,
`lifecycle_end`). That overload loses information (a consumer can't tell
"imbalances temporarily filled, could revive" from "this cycle is permanently
done"). The migration **separates the axes**: `active` becomes condition-only,
terminal moves to `end_idx`/`end_reason`, `locked` stays its own axis, and a
3-state `status` is **derived**. The hard part is NOT the separation — it's the
**cross-fib versioning**, which this design resolves by making the **cycle the
lifecycle identity** and treating **versions as an internal sub-axis**.

---

## 1. Background — the convention, and why FibState is hard

The convention (ARCHITECTURE.md) gives a long-lived object **two orthogonal
axes**, stored separately:

| Axis | Nature | Reversible? | Stored as |
|---|---|---|---|
| **active / inactive** | condition-state ("are my conditions true at candle t?") | **yes** | `activation_history` |
| **ended (terminal)** | time-based irrelevance | **no** | `end_idx` / `end_reason` |

`status ∈ {active, inactive, ended}` is a **derived** label (`ended` wins).
POIZone and KLZone already do this. The reason FibState was deferred is the
**cross-fib versioning**: a single logical fib for a cycle is realized as
multiple `FibState` records with *different geometry* (different start anchors),
and the convention assumes one fixed object flipping over time. The resolution
(Section 3) is to define the **lifecycle identity = the cycle**, with versions
as an internal axis below the active/inactive flip.

---

## 2. Current FibState shape (what exists today)

`FibState` (frozen dataclass, `fib_tracker.py:29-58`) fields: identity
(`structure_id`, `cycle_id`, `struct_direction`), anchors (`bos_idx`,
`bos_price`, `cts_idx`, `cts_price`), state (`active: bool`, `locked: bool`),
the `fib` retracement, `meta: dict`, and `cts_history: tuple`.

**`active` is overloaded.** It is set `False` by, today:

| Reason (stored in meta) | Set where | True nature |
|---|---|---|
| `all_imbalances_filled` (`reason`) + `deactivated_at` | `_update_fib_cts` (deactivate branch) | **condition** (reversible — the same method reactivates, `reactivated_at`). Since Plan F (2026-09-24) it means "no FORMED unfilled imbalance at the event's moment" (§3.3) |
| `own_imb_filled` (cross) | `_deactivate_active_cross` ← `_m15_cross_check:1683-1687` | **condition** (reversible) |
| `new_cycle` (`obsolete_reason`) | `_activate_fib:786`, `_obsolete_prev_cycle_all_fibs:1572` | **terminal** |
| `scenario1_revert` (`deactivated_by`) | `_deactivate_cycle0_fib:1480` | **terminal + invalidation** (hidden entirely) |
| `cross_failed` (`deactivated_by`) | `_deactivate_cross` ← `_m15_cross_check:1725` | **version-internal** (cross→single handoff) |
| `cross_shortened` (`deactivated_by`) | `_deactivate_cross` ← `_m15_cross_check:1755` | **version-internal** (re-anchor, NOT an end) |
| `lifecycle_end` / `reversal` (`deactivated_by`) | external cap, `entity_df_mutation.py:669-678` | **terminal** |

`locked` is already a **clean separate axis**: `False` at creation, `True` at
CTS_CONFIRMED (`_handle_*_cts_confirmed`, `meta["locked_at"]`). Once locked,
`_update_fib_cts:1029` early-returns — anchors and condition are **frozen**.

**There is no history stored today.** Each event overwrites the current
`active`/`locked` via `replace`; transitions are only `print`ed, never persisted.

---

## 3. Target model — cycle identity, internal versions, orthogonal axes

### 3.1 The lifecycle identity is the CYCLE `(sid, cycle_id)`

A fib is tied to a cycle exactly like the cycle's BOS zone and CTS zone. **Each
cycle has exactly one active fib (one active version).** So:

- `start_idx` / `end_idx` of a fib are tied to the **cycle's** start/end
  (with one subordinate-only exception, Section 6/7).
- This applies to cross fibs too: a cross fib is **assigned to the most-recent
  cycle** (`target_cycle`) even though its start anchor reaches back to a prior
  cycle. When a new cycle begins, the cross is recomputed for the new cycle.

### 3.2 Versions are an INTERNAL axis below the active/inactive flip

Within a cycle there can be multiple **versions**, but **only one is active at a
time**. A version is a **distinct start-anchor identity** (Section 4). When a
version changes (a handoff), the cycle's fib does **not** end and does **not**
flip active/inactive — that version simply becomes inactive/superseded while the
cycle fib continues as the new version.

### 3.3 The three axes (stored ORTHOGONALLY — this is the whole point)

| Axis | Field(s) | Meaning |
|---|---|---|
| **condition** | `active` (repurposed: condition-ONLY) + `activation_history` | a **formed** unfilled sd-direction imbalance in the **live version's** `[bos, cts]` range as of t, where t is the handled CTS event's moment — a gap counts only once its first c3 has closed (Plan F, 2026-09-24; `IMBALANCE_FILL_SEMANTICS.md` "Knowability — the c3 rule"). Reversible. |
| **terminal** | `end_idx`, `end_reason` | cycle end. Irreversible. |
| **computation** | `locked` (UNCHANGED) | CTS_CONFIRMED → bounds frozen. A genuinely separate axis (analogous to WVMI's `created/updated/locked`). |
| **derived** | `status ∈ {active, inactive, ended, disappeared}` | computed from `end_idx` + condition. **`locked` is NOT folded into `status`.** Lossy convenience label (like POI's). |

`status` derivation (cycle-identity level): `ended`/`disappeared` if `end_idx`
reached (the latter for invalidation-class `end_reason`); else `active`/`inactive`
from the condition. **`status` lives at the cycle-identity level**, NOT per
record (Section 9.1 explains why the chart gate must use raw per-record flags
instead).

### 3.4 Mapping of today's deactivation reasons onto the new model

| Today's reason | New bucket | Representation |
|---|---|---|
| `all_imbalances_filled`, `own_imb_filled` | **condition flip** | `active=False`, an `activation_history` entry; reversible |
| `new_cycle`, `reversal`, the subordinate window cap (historically `lifecycle_end`; since Plan C 2026-09-20 the sub's `end_reason`: `reversal` / `same_dir_replacement` / `parent_end`) | **terminal** | `end_idx` + `end_reason`; `status="ended"` |
| `scenario1_revert` | **terminal + invalidation** | `end_idx` + `end_reason="scenario1_revert"`; `status="disappeared"` (Section 10) |
| `cross_shortened`, `cross_failed`→single, re-create-after-inactive | **version-internal** | NOT a cycle-level event; handled inside the version axis (Sections 4, 8.3) |

---

## 4. Versioning (detailed)

A cross fib spans `[BOS_{earliest_x} … CTS_{target_cycle}]`. The earliest
eligible start cycle `earliest_x` is found by the dead-cycle backward walk
(`_m15_cross_check:1693-1717`). Keys: single = `(sid, cycle)`; cross =
`(sid, cycle, "cross", version)`. `_cross_version[(sid,cycle)]` = highest
version; `_get_latest_cross` returns the current one.

**A version is defined by its START anchor.** Transitions:

| Situation | Today's action | Version effect |
|---|---|---|
| CTS (right/target) anchor extends to new extreme | `_m15_extend_cross_anchor:1750` | **same version, in-place** (no bump) |
| start anchor moves forward (prior cycle died → shrink), `earliest_x > active_x` | `cross_shortened` + `_m15_create_cross:1755-1759` | **new version (v+1)** |
| no prior cycle eligible, `earliest_x == target` | `cross_failed:1722-1732` | cross ends; established-phase → single fallback |
| no active cross yet | `_m15_create_cross:1740` | create **v0** |

**DECISION — same-anchor reactivation is IN-PLACE (a change from today).**
Today (`_m15_cross_check:1739-1743`) a revival after `own_imb_filled` creates a
*new* version even when the start anchor is unchanged. **We change this:** a
revival of an *existing* start anchor reactivates the **same** version in place;
a new version is created **only** when the start anchor actually moves. Rationale:
keep versions purely anchor-defined, don't proliferate. (See Section 12 — this is
a **behavior change**, not byte-identical under the old chart.)

**Version count:** Scenario 2 (subsystem B) = at most **2** anchor-versions
(`BOS_0` cross vs `BOS_1` normal). Subordinate cross (subsystem A) = up to **N**
(one per start cycle it shrinks through). Single/normal fibs = **1**.

---

## 5. The two subsystems (A, B) + the "project, don't unify" decision

> **RESOLVED by PLAN_I S4 (2026-10-08): ONE subsystem.** Main runs A; B (and its `_cross_cycle_data`) is deleted, so
> the storage IS unified — every structure stores its versions in `_fibs` with A's meta. The section below is the
> pre-S4 record.

The "one cycle, multiple representations, one active" abstraction is realized
**two different ways** in the code. **B's column below is today's state** — the
storage part of this section was superseded by CROSS_CYCLE_FIB_SPEC (Appendix A) old §8 / §11a-ii
(2026-06-17: H1's cross relocated into versioned `_fibs`; before it B kept named
slots `normal_cycle1` / `cross_cycle` in `_cross_cycle_data[sid]`, mirrored only the
winner to `_fibs[(sid,1)]`, and toggled cross ↔ normal):

| | **A — subordinate `cross_cycle` mode** | **B — H1 main Scenario 2** |
|---|---|---|
| Where reps stored | **all** versions in `_fibs` (`(sid,cyc,"cross",v)` + `(sid,cyc)` single fallback) | the Scenario-2 cross at the versioned key `_fibs[(sid,1,"cross",0)]`, or a single at `_fibs[(sid,1)]` (Scenario 1 / 3); `_cross_cycle_data[sid]` keeps only the `cycle0` decision-input dict |
| Transition dynamics | monotonic supersede (old anchor permanently dead) | one cross, extended in place on CTS_1 updates and re-checked (`_update_cycle1_main`); a failed cross deactivates and NOTHING replaces it (a failed H1 cross always has its own `[BOS_1, CTS_1]` window filled — asserted; the create-on-fail single was deleted 2026-09-28) |
| Versioning mechanism | integer `_cross_version` | `_cross_version[(sid,1)] = 0` (one version); main keeps its bespoke meta (no `version` / `fib_mode` keys — relocate-only, §11a-ii; meta unification deferred to §11b) |
| Reaches charting | all versions (dead drawn faded today) | only the active one |
| On which structure | subordinate (M15) | **main (byte-identical zone)** |

`_cross_cycle_data[sid]` contents (H1-main only): `["cycle0"]` = a plain **dict**
`{bos_idx, bos_price, cts_idx, cts_price, struct_direction, has_unfilled, locked}`
(Scenario-2 condition inputs; `has_unfilled` is stored **uncut** — it is cond2,
judged at its later use; a decision taken at a write event asks at that event's
moment instead — the cut check at CTS_0 EST, `_c0_has_unfilled_now` on CTS_0
updates — Plan F, `IMBALANCE_FILL_SEMANTICS.md` "Cached values are judged at the
moment they are USED"). (The `["normal_cycle1"]` / `["cross_cycle"]` FibState
slots were retired by CROSS_CYCLE_FIB_SPEC §11a-ii, 2026-06-17.)

**DECISION — DO NOT unify the storage (for the lifecycle migration).** Collapsing
`_cross_cycle_data` into versioned `_fibs` entries would refactor main-structure
fib selection — the byte-identical-risk zone. Instead, maintain the lifecycle layer
(`activation_history` + derived `status`) at the **cycle-identity level** in a
**tracker-level dict** that *both* subsystems feed (Section 8.4). That makes the
lifecycle **uniform above the storage** while leaving A's versioned `_fibs` and
B's `_cross_cycle_data` untouched. **This is "project, don't unify."** The two
subsystems are conceptually the same model (versions per cycle, one active); only
their storage differs, and the projection bridges them.

> **Not closed — may be revisited (user 2026-05-27).** The "don't unify" call was
> scoped to the lifecycle migration (avoid touching the byte-identical-risk main
> selection). The user may come back to a standalone storage-unification cleanup
> in the future if the two-subsystem split becomes a maintenance burden. See
> Section 13's parked-items note.

> The cross→single (`cross_failed`) handoff in A is a **handoff / `reanchor`**,
> NOT a cycle-level active/inactive flip (the cycle fib stays active, just changes
> representation). B has no such handoff any more: the cross ↔ normal toggle went
> with the named slots (§11a-ii, 2026-06-17) and the H1 create-on-fail single was
> deleted 2026-09-28 (CROSS_CYCLE_FIB_SPEC §11a-ii).

---

## 6. Start anchor

**`start_idx` = the cycle-fib IDENTITY's FIRST version's birth idx.** Normally
that is the cycle's lifecycle-start (the CTS-established floor, as zones use).
(The tracker stamps that birth at its `activated_at` = the MOMENT of the
activating event — `CTS_ESTABLISHED.meta["confirmed_at"]`, as zones use, since
Plan E E3a 2026-09-24 (before it the anchor `CTS_ESTABLISHED.idx`); a fib first
activated on a later `CTS_UPDATED` (`meta["activated_on"] == "update"`,
`fib_tracker.py` `_handle_cross_cycle_cts_updated`; until PLAN_I S4 also main's `_handle_cycle0_cts_updated`)
stamps that update's moment. See §15.3.)

**The one exception — pre-established cross (every structure since PLAN_I S4 — subordinate-only before; within
the structure's cross-fib limit since S3 / S4 — past it the cycle is a single and no pre-established cross forms,
`CROSS_CYCLE_FIB_SPEC.md` §2 / §4).** A cross fib for cycle `n+1` is created during cycle `n`'s **tail**
(pre-established phase: after `CTS_n` CONFIRMED, before `CTS_{n+1}` ESTABLISHED,
on `CTS_THRESHOLD_UPDATED`). At that point the cycle-`n+1` fib is **valid and
active**, so its `start_idx` legitimately **precedes its own cycle's CTS-
established**. This is the **only** exception to "cycle elements follow cycle
start." Rationale: the fib really is live and drawn then, so the start must
reflect it.

Corollaries:
- The `cross_failed` → single handoff **keeps the early start** — a single that
  descends from a cross lineage inherits the identity's early start (start
  belongs to the identity, not to a version).
- **Main has the pre-established phase since PLAN_I S4** (I2; until then main had none and its fibs started at
  their `activated_at`). A main structure established retroactively (sid N's cycles before sid N−1's reversal
  applies) has its pre-established cross's start CLAMPED to the structure floor at finalize (R2-5, unchanged): on the
  reference window main's (1,1) cross is created at 741 and collapses with (1,0) before the floor 902 (PLAN_I §9.5 c;
  pinned `tests/test_plan_i_s4_main_one_path.py`).
- Implementation: the value already exists as `meta["activated_at"]` on the
  first version (`_m15_create_cross:1818`); take it from the **earliest** version
  and never overwrite it on later version creation.

---

## 7. End anchor — Option A (chosen)

**`end_idx` = the cycle's end.** The subtle case is the mirror of Section 6.

A next-cycle (`n+1`) pre-established cross is created *during cycle n's tail*, and
that creation is **exactly** when `_obsolete_prev_cycle_all_fibs:1827` retires
cycle `n`. So:

> **Option A (CHOSEN):** when an `n+1` pre-established cross forms, it
> simultaneously **starts** the new fib AND **ends** the previous cycle's fib
> (whether the previous was single OR cross), at the **pre-established cross
> creation idx**.

**A fib that starts AFTER its cycle's establishment (PLAN_I S3b, F15 / F18, R6-1b (ii) / R8-3, 2026-10-08).** The
mirror case: cycle `n+1`'s own window holds no unfilled imbalance at its CTS_ESTABLISHED `e`, and its fib (a single,
or a cross the walk creates) first starts at a later CTS_UPDATED `u`. The previous fib ends at `e`, not at `u` (as
before S3b). "The previous fib" is the structure's LAST cycle with a fib (`_current_cycle`): when a cycle in between
got none, the stream ends that earlier fib at this later establishment — and since PLAN_I S5b (R9-3, F19) finalize's
cycle-table end CAPS it back to its own cycle's end (`next_cycle`; §15.4). The
late fib's own `start_idx` stays `u` (it is drawn from its activation). One helper decides the end for both kinds:
`FibTracker._prev_cycle_end_at` = min(activation / creation, the cycle's establishment moment); a pre-established
cross (created before `e`, no establishment yet) keeps Option A's creation idx. 0 on the reference window.

Consequences (accepted):
- Cycle `n`'s fib end is **earlier** than the zone end for cycle `n` (zones end
  at the next cycle's clamped lifecycle-start — since Plan C 2026-09-20 the
  `CTS_{n+1}` ESTABLISHED **moment** `meta["confirmed_at"]`, not the CTS anchor
  (`meta["cts_anchor_idx"]`; `.idx` until Plan E E4a); `compute_cycle_lifecycle`, inherited by `poi_zones.py`). So
  **fib cycle-end diverges from zone cycle-end at this one boundary.** This is
  the price of the honest early *start*; start and end shift earlier *together*.
- It preserves the **"exactly one active fib per structure"** invariant (cycle
  `n` dies the instant `n+1` is born — no overlap). The rejected Option B
  (pin `n`'s end to the zone end) would have created a brief two-active-fib
  overlap in the gap. We chose A.

**Confirmed cases when NO `n+1` cross forms before `CTS_{n+1}` ESTABLISHED:**
1. **No single fib can exist yet** — verified: the only single-creation path in
   `cross_cycle` mode (`_activate_or_update_single_m15`) is reachable only from
   the `cross_failed` branch *after* the pre-established early-return
   (`_m15_cross_check:1726-1727`); and `_handle_cross_cycle_cts_established:338`
   flips phase to `established` before any single can be created. So singles
   only ever appear at/after `CTS` established.
2. **Cycle `n`'s fib (single OR cross) end = passed-through cycle-`n`-end value**
   (= next-cycle `CTS_{n+1}` ESTABLISHED moment when non-terminal). Zone-consistent:
   when cycle `n+1`'s fib is created at `CTS_{n+1}` ESTABLISHED (`_activate_fib`'s
   `new_cycle` stamp, or a cross created there, whose `_obsolete_prev_cycle_all_fibs`
   stamps it), the tracker sets cycle `n`'s terminal at the `CTS_{n+1}` ESTABLISHED
   **moment** (`activated_at`, since Plan E E3a 2026-09-24 — before it the anchor
   `CTS_{n+1}.idx`, which earliest-wins kept over the pass-through). Reference window:
   sub 3 cycle 0's fib ends `new_cycle` at 2829 (was 2828) == the cycle end (its KL
   zone's `end_idx`), on both lenses (the fib is collapsed, so nothing renders).
3. **Cycle `n+1`'s fib start = its first-active = cycle start.** Zone-consistent.

**Scope of Option A's early-end:** same-sid next-cycle progression only — which,
because pre-established was subordinate-only until PLAN_I S4, was a **subordinate phenomenon** (every structure
has it since S4). For
**every other terminal** — reversal (`sid → sid+1`), the subordinate window
cap (historically "parent-cycle change / parent reversal = `lifecycle_end`";
since Plan C 2026-09-20 the unique sub's `end_idx` with `end_reason` ∈
{`reversal`, `same_dir_replacement`, `parent_end`}) — `end_idx` = the
**passed-through cycle-end value**, exactly as KL/POI. **Precedence:** passed-through terminal
(reversal/parent) wins; absent that, the same-sid next-cycle boundary sets it
(early if a pre-established cross forms, else next-cycle CTS-established).

---

## 8. `activation_history` + derived `status` (the condition axis)

> **⚠ SUPERSEDED by §15 (2026-05-27).** `activation_history` is being **removed** —
> it had no consumer beyond the one cap discriminator (§15.1). The condition axis
> is now logged as scalars (`active` current value + sticky `start_idx`). The
> derived-`status` rules and the axis-separation principle below still hold; only
> the *history list* is gone. Read §15 for the current model. The text below is
> retained for the design rationale that produced the axes.

### 8.1 Two independent axes inside the cross logic

- **Condition axis** (active/inactive): "unfilled sd-direction imbalance in the
  **live version's** `[bos, cts]` range as of t." Driven by the fib's own
  imbalances (`all_imbalances_filled` / `own_imb_filled` / reactivate). Since
  Plan F (2026-09-24) only imbalances **formed** by the handled event's moment
  count, so both reasons mean "no formed unfilled imbalance" (§3.3).
- **Version/anchor axis**: driven by prior-cycle deaths (the dead-cycle walk
  shrinking the span). **Independent** of the condition. **Version handoffs are
  NOT cycle-level active/inactive flips** — the cycle stays active across them.

### 8.2 KEY: `activation_history` is NOT load-bearing for fib

Unlike POI (whose `activation_history` is *walked per-candle* by the chart
fill-stretches — and by the proximity gate until PLAN_Q, 2026-10-14), **no fib
consumer walks a fib history:**

- **Chart** is a static end-of-data snapshot; it needs only the **final**
  condition value + `locked` (no stretch fills — Section 9.3). It does NOT need
  a per-candle history.
- **POI** consumes fib **geometry** + the **final** `active`/`locked` flags as a
  gate (`poi_zones.py:434`), and computes its **own** activation history
  independently (it never reads the fib's history). POI also derives its **own**
  `end_idx` from structure events (`poi_zones.py:471-482`), NOT from the fib — so
  POI is insulated from the fib's terminal axis except for that gate.

Therefore fib's `activation_history` is an **informational / debug** artifact, not
load-bearing. The **essential** migration work is the axis separation (Section 3.3);
the history is a cheap byproduct (Section 8.5 — kept, not dropped).

### 8.3 Granularity — COARSE (event-granularity), DECIDED

Today the fib re-checks `has_unfilled` only at **CTS events** (`_update_fib_cts`
on `CTS_UPDATED`), NOT every candle — so its condition is coarse (an imbalance
filling *between* CTS events isn't reflected until the next event). The same
holds for an imbalance **forming**: each check counts only gaps formed by the
handled event's moment (Plan F, 2026-09-24 — `FibTracker._evaluating` takes it from
`event_fields.event_moment`; per-event values in ARCHITECTURE "`ev.idx`
convention" — a pattern-path `CTS_UPDATED`'s is its apply candle, since Plan E E3·0). So
`reason="all_imbalances_filled"` now means "no
**formed** unfilled imbalance": a raw update whose only unfilled gap has its c2 on
the update candle deactivates there and can reactivate at the next event. A decision
with no later re-check (e.g. an H1 cycle-≥1 fib, activated only at its EST) is
**dropped**, not delayed, when its only gap forms one candle after the event —
accepted; `IMBALANCE_FILL_SEMANTICS.md` "Decided at the event — and the accepted
divergence" (the re-ask follow-up, `plans/PLAN_F_imbalance_c3_knowability.md` §7: built as a
variant and CLOSED 2026-10-28 — 0 MS decisions flip on 5 windows, `plans/PLAN_X_part1_ms_checks.md` §X3).
**Decision: keep this coarse, event-granularity logging** — record flips where the tracker
*already* detects them, add **no** per-candle walk. Rationale: no consumer needs
per-candle fib accuracy; it matches current behavior (clean `/compare`); and it's
consistent-in-principle with POI (both store *sparse* flip lists — only the
*computation* resolution differs, matched to each consumer's needs). The
per-candle / live-mode concern is a **separately-deferred** item (the `is_filled`
incremental state machine) and explicitly out of scope here. **User confirmed
coarse is fine for both backtest and live.**

### 8.4 Where the history lives — tracker-level `(sid, cycle)` dict

`activation_history` is a **cycle-identity** artifact, but FibStates are
**version** instances. So it must NOT live on a single version object. Maintain a
**tracker-level dict** `_activation_history[(sid, cycle)]`, appended as events
fire — **both subsystems (A and B) feed the same dict** keyed by `(sid, cycle)`.
This mirrors the existing `cts_history` accumulation pattern (FibState already
grows a `cts_history: tuple` via `replace`, just at the wrong granularity). At the
end, attach the cycle history to the representative FibState or expose it via a
tracker method. **This is what resolves the A/B unify question (Section 5): the
history projection unifies the subsystems above their split storage.**

### 8.5 Flip entries + handoff recording

Each flip entry: `{idx, active, reason}` (+ optional `version` debug breadcrumb).
`reason ∈ {"activated", "imbalance_filled", "imbalance_reformed", "reanchor", …}`.
**Terminal reasons go to `end_reason`, NOT here** (that's the axis separation).

**DECISION — LOG the handoff active with `reason="reanchor"`** (do not suppress).
When a version handoff occurs with no inactive gap (cycle stays active), record an
`active=True` entry tagged `reanchor`. Rationale:
- Makes `activation_history` **self-sufficient** for a (hypothetical) fib
  `confirmed_idx` = "the current version's activation" = the handoff idx (the
  *shape* was confirmed at the handoff, even though the cycle never deactivated).
- Documents anchor changes for debugging.
- **Cost (cosmetic only):** breaks strict A/D alternation (`A…A` is now possible),
  unlike POI/KL. **Harmless** because the same list serves two correct reads:
  - **Active stretches** (`active_stretches_from_history`, `poi_lifecycle.py`):
    the helper *ignores* a consecutive `active` (the `active_start is None`
    guard), so stretches stay correct.
  - **`confirmed_idx`** (most-recent-active scan): *honors* it → reports the
    handoff idx.

**DECISION — KEEP `activation_history`** (rather than store only the final
condition flag). It's a cheap event byproduct, gives debug parity with POI/KL,
makes the `confirmed_idx` derivation self-contained, and future-proofs a live
consumer. It is **not** load-bearing, so this is a low-cost nicety.

### 8.6 Terminal is NOT in the history

The terminal lives in `end_idx`/`end_reason`; `status` lets `ended`/`disappeared`
win. So `activation_history` ends on a *condition* event (often a trailing
`active`), and any open active stretch is **capped at `end_idx`** by the consumer
(mirrors POI's `active_stretches_from_history` capping at `render_end_idx`). No
"ended" marker is pushed into the history.

---

## 9. Charting

### 9.1 The draw gate is PER-RECORD (not status-based)

The chart draws **records** (version FibStates). The gate must distinguish the
live/locked version from dead ones *within* a cycle — and the cycle-identity
`status` cannot do that (all versions of a live cycle share `status="active"`, so
a status-keyed gate would draw every version, dead ones included). So the gate is
**primarily per-record**:

> **Refined 2026-10-06 (PLAN_H §8.9 F1, the user) — ONE gate for the H1 chart and the M15 lens charts,
> `_zone_render.fib_record_drawn`:** `status != "disappeared" AND the cycle is not COLLAPSED AND (record.locked OR
> record.active)`. Two changes to the Session-2 gate below: (1) the `status not in {ended}` term is gone — an ended
> never-locked record (§9.2 category 3, e.g. a sub's last cycle ended by `parent_end`) is DRAWN, faded: it was live
> until its end; (2) a collapsed cycle's fib (the cycle ended before its structure was live —
> `_zone_render.collapsed_cycles`, the predicate that hides its KL / POI) is HIDDEN even when locked. `active=False`
> records (§9.2 categories 1–2) still vanish (§9.3). The rest of §9.1 is the Session-2 history.

> **Draw a record iff (as IMPLEMENTED, Session 2 — `export_plotly.py`):**
> `status != "disappeared" AND ( record.locked OR (record.active AND status not in {"ended","disappeared"}) )`

The **raw per-record flags** `active`/`locked` do the *version distinction*
(picking the live-or-locked representative, dropping superseded dead versions
— which carry `active=False`). The **cycle-level `status`** is consulted ONLY
for the *terminal* (`ended` / `disappeared`) check, which is genuinely
cycle-level (all version records share it). This split is the whole point:
status for the cycle terminal, per-record flags for which version.

> **Reconciliation note (Session 2).** The original design wrote this gate as
> the bare `not scenario1_revert AND (active OR locked)`, on the implicit
> assumption that an ended fib also has `active=False`. But Session 2 makes
> `active` **condition-only** — terminals (new_cycle / reversal / lifecycle_end)
> set `end_idx`/`end_reason` and leave `active` alone (Section 3.3 / §11). So an
> ended cycle's open unlocked record keeps `active=True`; the bare
> `(active OR locked)` would wrongly **draw** it instead of vanishing it (§9.2
> cat 3). The implemented gate adds the `status not in {ended,disappeared}`
> terminal check to fix this, while still using per-record `active`/`locked`
> for version distinction. (Superseded **version-internal** records —
> `cross_failed` / `cross_shortened` — still carry per-record `active=False`,
> so they vanish via the `active` term even while their cycle is alive.)

> NB on `status` vs the gate: this is subtle — `status` is a single cycle-level
> label; the per-record flags are finer-grained. The gate uses BOTH, at the
> levels each is meaningful. Do not conflate them.

### 9.2 What this gate CHANGES (intentional, not byte-identical)

Today the chart draws **every** fib in `get_fibs_for_charting()` (all of `_fibs`
except `scenario1_revert`), styling `is_active = active and not locked` → active
bright, **everything else faded** (`export_plotly.py:2515-2522`). Under the new
gate, **unlocked-and-not-active records VANISH** (were faded). Three categories:

1. **Dead cross versions** (`cross_shortened`, unlocked) — the bulk of the
   **M15/sub** cleanup (the "dead-version trail").
2. **Inactive-unlocked fibs** — activated then imbalance-filled, never confirmed
   (never locked).
3. **Ended-unlocked fibs** — capped by `lifecycle_end`/`reversal` while
   `active and not locked` (then the `entity_df_mutation.py:669-678` cap; since §15.6 (b) the
   `_finalize` pass-through, and for open sub crosses that never established a CTS §15.4
   candidate 3) — **common on M15/sub.** DRAWN again since 2026-10-06 (the §9.1 refinement).

**Impact distribution:** H1 **main** barely changes (main fibs almost always
lock; only a trailing still-forming cycle whose imbalance filled could vanish).
**M15/sub** changes substantially. `scenario1_revert` is **not** a change — it
was already hidden, just via a different mechanism now (Section 10).

What still shows (the §9.1 refined gate, 2026-10-06): **active** fibs (bright only as the live version — active,
unlocked, cycle not ended: `_zone_render.fib_is_bright`), **locked**
fibs (shown, faded-by-tier — the confirmed historical records, incl. locked-then-`ended`) and **ended never-locked**
records (category 3, faded) — except a **collapsed** cycle's, hidden even when locked.

### 9.3 NO stretch fills for fib

Decision: a fib is shown when **active**, **vanishes** when inactive, and is
**always** shown once **locked**. No active-stretch fills (unlike POI). Rationale:
**fibs differ from POI** — an *inactive* fib has no levels worth showing (there is
no fib to draw), whereas an inactive POI zone is still a meaningful price region
(so POI renders it faded). In live/replay this reads as the fib **appearing and
disappearing** as it flips active/inactive.

### 9.4 Tiers — 2-tier now, 3-tier parked

Because inactive fibs vanish, the only things ever drawn are **active** (bright)
and **locked** (faded) → naturally **2-tier**. The zones' third tier exists only
to distinguish *inactive* members by sid-recency, and fib has no visible inactive
members. A 3-tier split (recent-locked vs prior-locked) is a pure aesthetic and is
**parked with the uniform-opacity refactor** (Section 13).

> **Reference — how zones tier today (the template if/when fib adopts 3-tier):**
> POI uses a status-driven 3-tier opacity (`export_plotly.py:2306-2312`):
> `status=="active"` → brightest; else most-recent sid → mid; else faded; plus
> active-stretch fills + `end_time`-bounded extent. **Planned refinement** (a
> separate session, see Section 13) re-keys those tiers onto pure lifecycle:
> brightest = cycle **not ended**; mid = cycle ended but **sid not ended**;
> faded = **sid ended**.

---

## 10. `scenario1_revert` → `disappeared` (the one "hide entirely" case)

> **No producer since PLAN_I S4 (2026-10-08):** the Scenario-1 revert is retired with the H1-main logic, and
> `_INVALIDATION_END_REASONS` is empty. The `disappeared` status, the chart / POI filters on it and this section stay
> as a generic hook for a future invalidation-class terminal (PLAN_I R6-3 (v)); the text below is the pre-S4 record.

### 10.1 What `scenario1_revert` is

It **reverts the Scenario 1 determination, TRUE → FALSE** (H1-main only; the
`cross_cycle` sub path has no Scenario-1 logic).

- **Scenario 1** (h1 main, sid ≥ 1): the CTS_0 event's moment `>= reversal_confirmed_idx`
  (Plan E E3a; before it the CTS_0 anchor idx; `reversal_confirmed_idx` = the REALISED
  reversal that ended the previous sid — `STATE_CHANGED(to=reversal).idx` via
  `structure_lifecycle.compute_reversal_idx_by_sid`, since 2026-09-27; before, the last
  `REVERSAL_CANDIDATE`'s scheduled apply) →
  cycle 0 is treated as a legit post-reversal structure → the **cycle-0 single
  fib** activates. If it *stays* TRUE, cycle 1 also gets a normal single fib →
  this is the **"2 single fibs, no cross"** outcome.
- **The revert:** at `CTS_1` ESTABLISHED, if `BOS_1` reaches into the **previous
  structure's last BOS zone** (price crosses its outer edge —
  `_should_revert_scenario1:1450-1469`), the clean-reversal premise is broken →
  Scenario 1 flips to FALSE → the cycle-0 fib is killed
  (`_deactivate_cycle0_fib`, `deactivated_by="scenario1_revert"`) → cycle 1 is
  re-routed to Scenario 2 (cross) / Scenario 3 (single).

So `scenario1_revert` **originates from** the Scenario-1-TRUE (2-single-fib)
setup, and it is the branch that **aborts** it. It's an **invalidation /
retraction** — "the premise that created this fib was retracted," distinct from a
normal `ended` (historical) and from condition-`inactive`.

### 10.2 Why it needs special handling (the gate would wrongly show it)

The reverted cycle-0 fib is **`locked`** (CTS_0 was confirmed before CTS_1 could
establish). So under the per-record gate `(active OR locked)`, `locked=True` would
make it **render** — the opposite of what we want. Today it doesn't show only
because of the explicit filter in `get_fibs_for_charting:1971`
(`deactivated_by != "scenario1_revert"`); remove that filter and the gate would
draw it (faded, since `is_active=False`).

### 10.3 The mapping — reuse the existing (vestigial) `disappeared` filter

The chart **already** has a `status != "disappeared"` filter
(`export_plotly.py:2294`, `export_m15_chart.py:1107, 1944`), and
`POI_ZONES_SPEC.md:393` documents `disappeared` = "NOT rendered." **But nothing
sets it anymore** — the Phase-3 convention migration replaced POI's old
"disappeared" (hide-entirely) with "render faded as inactive," so the POI status
derivation (`poi_zones.py:554-560`) only produces `ended`/`active`/`inactive`. The
filter is currently **dead code**.

**Mapping:** `scenario1_revert` → `end_idx = revert_idx`,
`end_reason = "scenario1_revert"`, derived **`status = "disappeared"`** (the
derived label for **invalidation-class** `end_reason`s — terminal **and**
suppressed; NOT a new storage axis). The existing `status != "disappeared"` filter
then hides it, for fibs and zones alike, **overriding** the `(active OR locked)`
gate (the filter runs first). This **preserves today's behavior exactly**
(reverted fibs stay hidden → clean `/compare`), revives a dormant-but-correct
mechanism, and handles invalidation uniformly.

### 10.4 `disappeared` ≠ normal inactive-vanish

Two distinct "vanish" behaviors that must NOT be collapsed:

| | trigger | reversible? | live/replay |
|---|---|---|---|
| **inactive vanish** | condition (imbalance fill), via the gate `(active OR locked)` | **yes** | reappears when it reactivates |
| **`disappeared`** | terminal invalidation (`scenario1_revert`) | **no** | gone for good |

Identical on a static end-of-data chart; different in live/replay. `disappeared`
is reserved for **terminal invalidation** (today: only `scenario1_revert`); the
ordinary active/inactive flicker is just the condition axis driving the gate.

---

## 11. Consumers (current reads → post-migration)

| Consumer | Reads today | Post-migration |
|---|---|---|
| **POI** (`poi_zones.derive_poi_zones`, its fib gate) | geometry + final `active`/`locked` as gate (`if not active and not locked: skip`); derives its OWN `end_idx` + activation history | **per-record** gate `active OR locked` since PLAN_W 9b (2026-10-28; Session 2 to then: `(active AND end_idx is None) OR locked`) — see the reconciliation note + its 9b update |
| **Chart H1** (`export_plotly.py`, the "Fib Lines from FibTracker" block) | geometry + `is_active = active and not locked`; hover label "active/locked/inactive" | per-record gate (Section 9.1); `is_active` (bright) = `active AND not locked AND status=="active"`; hover label from `status`+`locked` |
| **Chart M15** (`export_m15_chart.py`) | fib lines OFF by default (`"fib": {"lines": False}`); `sid_fibs` fetched but unused | unchanged — no fib rendering to gate |
| **Cap** (`entity_df_mutation.py` open-sub-fib cap) | sets `active=False` + `deactivated_by` on `active and not locked` fibs | set `end_idx` + `end_reason` + `status` instead (leave `active`); recompute cycle `status` across all version records of capped cycles |
| `get_fibs_for_charting` | returns all `_fibs.values()` except `scenario1_revert` | drop the special filter; rely on the uniform `status != "disappeared"` filter |

**Reconciliation note — the POI gate is PER-RECORD, not `status=="active" OR
locked` (Session 2).** The original design proposed `status=="active" OR locked`
and claimed byte-identical. That holds for **H1-main** (fib_mode `"h1"` has one
record per cycle — no cross versions in `_fibs`), but NOT for **subordinate**
structures: a superseded (dead) cross version of a *still-live* cycle carries
per-record `active=False` yet inherits the cycle-level `status="active"`, so the
cycle-status gate would wrongly **process** it (extra/incorrect POIs on subs).
This is the exact reason §9.1 uses per-record flags for version distinction. The
implemented byte-identical-preserving form is therefore per-record:

> `(fib.active AND fib.end_idx is None) OR fib.locked`

— equivalent to today's `(active OR locked)` because (a) the only records whose
`active` value changed are terminal-ended ones (terminals stopped resetting
`active`), and the added `end_idx is None` check restores today's skip for them;
(b) dead cross versions still carry `active=False` and skip; (c) ended-**locked**
fibs still pass via `locked` (feed IC detection). **`ended` must not leak into
the gate as an active-pass** — `locked` stays the pass-through.

**Update 2026-10-28 (PLAN_W 9b, SESSION ORDER item 9b) — the gate is `active OR locked`.** The user, shown that a
cycle which ENDS before its fib locks (its CTS never confirms — on subs a `parent_end` / replacement / reversal
cap) got no IC rows and no POI at all, not even for the candles it was live ("I'm not sure that is what I want"),
picked "Full POI record": such a record passes like a live one, its POI ending at its cycle's end (inherited,
`compute_cycle_lifecycle`). So `ended` now DOES pass with `active` — the Session-2 rule above preserved bytes,
not a decision. Still per-record: (b) holds (a dead cross version carries `active=False`), and a condition-
inactive record stays out. The CTS_ESTABLISHED requirement is unchanged (the user: "Keep it"). Measured: 0 on
the reference window; 0–2 sub cycles per other window, never the H1 main (`plans/PLAN_W_part1_last_items.md`
§2.2).

**Update 2026-12-25 (PLAN_Y stage 2 S3) — the tracker keeps every record's past states.** `FibTracker.record_history()`
= `[(moment, {key: FibState})]`: the records as they stood after each handled event that changed one
(`_log_records`, called at the end of `on_cts_established` / `on_cts_updated` / `on_cts_confirmed` /
`on_cts_threshold_updated`; the moment = `event_fields.event_moment`; `FibState` is immutable, so an entry is a dict
of references — no copy). Its one reader: the POI pick history (`poi_zones._pick_asks`, POI_ZONES_SPEC §4 "Pick
history") — the IC selection asked on the record AS IT WAS at each of those moments, with the gate above asked on
that state (a record `active` then and inactive at the end did have a POI then). The logged records carry no
end-of-run stamp (`_finalize_lifecycle_fields`, `stamp_ic_references`): a final record differs from its last log
entry in `meta`, `start_idx`, `end_idx`, `end_reason` and `status`.

---

## 12. Implementation sequencing — session-by-session plan

This is a **staged, multi-session build.** Project norms apply throughout:
**one step per session**, self-contained kickoff, `/compare` **before**
`/commit-save`, show the `=== Replay Timing ===` block after every replay,
preserve prior config windows as commented blocks. **Validate between sessions;
do NOT batch.** And the standing constraint: **H1-main structure events +
`end_time` must stay byte-identical** the whole way (this is sub/chart/lifecycle-
meta work only).

Three sessions = the three steps, each independently `/compare`-validated.

> **Why `active`-repurpose lands in Session 2, not Session 1:** today `active` is
> overloaded (condition + terminal) AND consumed by POI/chart. Repurposing it to
> condition-only *changes what consumers read* → not byte-identical. So Session 1
> only **adds** the new axes *alongside* the untouched overloaded `active`;
> Session 2 repurposes `active` and switches consumers together (they're coupled).

### Session 1 — Step 1: additive lifecycle fields (BYTE-IDENTICAL) — DONE (2026-05-27)

> **IMPLEMENTED 2026-05-27, `/compare` byte-identical** (13/13 CSVs + 3/3 chart
> PNGs identical; HTML identical after Plotly div-UUID normalization; 245/245
> tests pass). What landed:
> - `FibState` gained `end_idx`, `end_reason`, `status`, `activation_history`
>   (defaults; unconsumed). `active`/`locked`/`meta`/`fib`/anchors untouched.
> - `FibTracker` gained `_activation_history[(sid,cycle)]` + `_terminal[(sid,
>   cycle)]` dicts (fed by both subsystems) + helpers `_log_flip`,
>   `_set_terminal` (set-if-absent), `_cycle_currently_active`, and
>   `_finalize_lifecycle_fields` (projects axes onto every version record;
>   cycle-level `status`). Orchestrator calls finalize before
>   `get_fibs_for_charting` in `_run_downstream_pipeline` (covers H1 + subs).
> - Flip/terminal sites instrumented additively: `_activate_fib` (+`flip_reason`),
>   `_m15_create_cross` (activated/reanchor + Option-A early-end via obsolete),
>   `_update_fib_cts`, `_update_cycle1_fibs` (cross representative only; since §11a-ii `_update_cycle1_main`),
>   `_deactivate_cross` (own_imb_filled only), `_activate_or_update_single_m15`
>   (reanchor-vs-activated), `_obsolete_prev_cycle_all_fibs` (+end_idx),
>   `_deactivate_cycle0_fib` (+revert_idx → scenario1_revert/disappeared).
> - `entity_df_mutation.py`: the mirror now shifts `end_idx` + translates
>   `activation_history[*]["idx"]` by `slice_begin`; the open-sub-fib cap
>   additively sets `end_idx`/`end_reason`/`status` (the §7 passed-through
>   `lifecycle_end` terminal), mirroring the sibling KL cap.
>
> **Two deferrals carried into Session 2 (both confirmed acceptable, unconsumed):**
> 1. **H1-main reversal terminal NOT wired** — reversal_confirmed_idx isn't
>    threaded into FibTracker, so a reversal-ended H1 fib keeps `end_idx=None`
>    and derives `status` from its condition (often "active"). The §7
>    passed-through reversal terminal is Session 2 work.
> 2. **Cosmetic:** a dead cross version (`cross_shortened`) of an end-capped
>    cycle keeps the pre-cap cycle `status` (the cap only re-touches the open
>    record). Session 2's per-record gate + cycle-level status recompute fixes it.

**Goal:** persist the separated axes as NEW data, changing **nothing** any
consumer sees.

**Do:**
- Add fields `end_idx`, `end_reason` (terminal), `activation_history` (condition
  flips), and derived `status`. Populate per §3, §7, §8, §10 (`disappeared` for
  `scenario1_revert`).
- Maintain `activation_history` in a tracker-level `_activation_history[(sid,cycle)]`
  dict fed by BOTH subsystems (§8.4); log handoffs as `reanchor` (§8.5).
- **Do NOT repurpose `active`; do NOT touch any consumer; do NOT change
  versioning.** The overloaded `active`/`locked` stay exactly as today and remain
  what POI/chart read; the new fields are populated *in parallel, unconsumed*.
  (`status` derives from the new `end_idx` + `activation_history`, so it is correct
  even while `active` stays overloaded.)

**Read first:** this spec (§3, §7, §8, §10); `fib_tracker.py`; `poi_lifecycle.py`
(convention reference); `poi_zones.py:554-560` (POI's status derivation — the
pattern to mirror).

**`/compare`:** **byte-identical** (all charts + CSVs). Any diff = a leaked
behavior change (you probably touched `active` or versioning) — back it out.

**Done when:** new fields present + correct in debug exports, `/compare` clean,
`/commit-save`.

### Session 2 — Step 2: repurpose `active` + switch consumers + per-record gate + in-place reactivation — DONE (2026-05-27)

> **IMPLEMENTED 2026-05-27.** `/compare` vs the Session-1 baseline: **all 13
> CSVs + 3 chart PNGs byte-identical**; the ONLY diff is the H1 chart fib hover
> label text (now status-based, e.g. "ended (locked)" — §11). 245/245 tests pass.
> What landed:
> - `active` repurposed to condition-only: the cycle TERMINALS stopped setting
>   `active=False` and now set `end_idx`/`end_reason` — `_obsolete_prev_cycle_all_fibs`
>   + `_activate_fib`'s new_cycle obsolete, `_deactivate_cycle0_fib`
>   (scenario1_revert), and the `entity_df_mutation.py` open-sub-fib cap.
> - **Two reasoned deviations from the original plan** (both validated
>   byte-identical, spec §9.1/§11 reconciliation notes + LANDMINES "FibState
>   Lifecycle Gate Is Per-Record"): (1) `_deactivate_cross`
>   (`cross_failed`/`cross_shortened`) KEEPS per-record `active=False` — they are
>   version-internal supersedes, not cycle terminals; (2) the POI gate is the
>   per-record `(active AND end_idx is None) OR locked`, NOT the cycle-level
>   `status=="active" OR locked` (which would process dead cross versions on subs).
> - Consumers switched: chart per-record gate + status-based hover/styling;
>   `get_fibs_for_charting` → `status != "disappeared"`.
> - In-place cross reactivation (`_m15_reactivate_cross_in_place`) — latent no-op
>   in the validated window (no cross shrink/revival fired).
> - Reversal terminal wired (`FibTracker.set_reversal_terminals`, called before
>   `_finalize_lifecycle_fields` in `_run_downstream_pipeline`) — Session-1
>   deferral 1 closed. Cap recomputes cycle `status` across version records —
>   Session-1 deferral 2 closed.
>
> **The §9.2 visible vanish is LATENT in the default config:** H1-main fibs all
> lock (no unlocked-inactive/ended H1 fib), M15 sub charts have fib lines OFF, and
> fibs are in no CSV — so the sub dead-version/ended-unlocked vanish exists in the
> data but isn't rendered. Enable M15 fib lines to see it.

**Goal:** flip to the new model; accept the deliberate chart change.

**Do:**
- Repurpose `active` to **condition-only** — terminal reasons stop setting
  `active=False` and set `end_idx`/`end_reason` instead (the
  `entity_df_mutation.py:669-678` cap + the `_obsolete_*`/`_deactivate_*` paths).
- Switch consumers: POI gate → `status=="active" OR locked` (§11, the byte-
  identical-preserving form); chart → the **per-record draw gate**
  `not scenario1_revert AND (active OR locked)` (§9.1); drop
  `get_fibs_for_charting`'s special filter for the uniform `status != "disappeared"`
  filter (§10.3).
- Make the **in-place-reactivation** change (§4): same-anchor revival reactivates
  the existing version; a new version only on a start-anchor move. (This is the
  change that is NOT byte-identical under the old chart but **masked** under the
  new gate — which is exactly why it belongs here, with the gate.)

**Read first:** this spec (§4, §9, §10, §11); the chart fib block
`export_plotly.py:2504-2654` + `export_m15_chart.py`; `poi_zones.py:434` (the gate
to preserve).

**`/compare`:** **intentional visual diff** — inactive/ended-unlocked fibs and
dead cross versions **vanish** (§9.2), concentrated on **M15/sub** charts; H1-main
minimally changed; **H1-main structure events + `end_time` still byte-identical**.
**Eyeball sign-off** that the vanished fibs are exactly the three §9.2 categories
(not a real regression).

**Done when:** the §9.2 vanish-categories confirmed as the only fib chart change,
H1 data byte-identical, tests green, user signs off, `/commit-save`.

### Session 3 — Step 3 (OPTIONAL): uniform 3-tier opacity refactor

**Goal:** re-key chart opacity onto pure lifecycle, chart-wide. **Independent of
fib lifecycle** — do only if/when wanted (§13).

**Do:** build `cycle_ended_by_(sid,cycle)` + `sid_ended_by_sid` lookups + a shared
`opacity_for(sid, cycle)` helper (brightest = cycle not ended; mid = sid not
ended; faded = sid ended); thread into every element renderer (fib, KL, POI, wave
candles, WVMI, dots, connectors).

**`/compare`:** opacity-only diffs across many elements; eyeball sign-off.

**Done when:** opacity diffs validated as intended, `/commit-save`.

### Tests (every session)

`test_cross_cycle_fib.py` and the `test_sub_chain.py` guard must stay green or be
updated deliberately.

### Self-contained kickoff (drop-in for any session)

> "Implementing FibState lifecycle **Session N / Step N** per
> `engine_v2/zones/FIB_LIFECYCLE_SPEC.md §12`. Read the spec (esp. the §-refs
> listed for this step) + `memory/project_fib_lifecycle_design.md` first. Do only
> this step, follow the `/compare` expectation stated for it, then `/commit-save`.
> Prior steps' status: <Session 1 done? Session 2 done?>."

---

## 13. Out of scope / deferred / cleanups

**Explicitly parked (do not re-litigate):**
- **Uniform 3-tier opacity refactor** — re-key chart opacity onto pure lifecycle
  (brightest = cycle not ended; mid = sid not ended; faded = sid ended), shared
  `opacity_for(sid, cycle)` helper threaded into every element renderer (fib,
  zones, wave candles, WVMI, dots, connectors). Its own session; only opacity
  `/compare` diffs expected. Nice synergy: if it lands first, the fib renderer
  reuses the helper for free. **NOT** bundled with the fib data changes (would
  make `/compare` illegible).
- **Collapsing `_cross_cycle_data` into `_fibs` versions** — NOT needed for the
  lifecycle migration; the tracker-level history unifies above storage (Section 5),
  so it was left as-is. **DEFERRED, not closed (user 2026-05-27): may revisit and
  reconsider in the future** as a standalone storage-unification cleanup (e.g. if
  the two-subsystem split becomes a maintenance burden). Out of scope for the
  lifecycle track, which is complete without it; if revisited, treat it as
  byte-identical-main-risk work (see Section 5's tradeoff).
- **Live per-candle fib evaluation** — separately deferred (the `is_filled`
  incremental state-machine item). The coarse CTS-event granularity stands. The
  narrower Plan F follow-up — re-ask a failed decision when a relevant gap's c3
  closes, so a gap forming just after an event delays rather than drops the fib
  (§8.3) — was built as a variant and CLOSED 2026-10-28 (`plans/PLAN_X_part1_ms_checks.md`
  §X3: 0 MS decisions flip on 5 windows; the rule as code kept there; PLAN_F §7).
- **WVMI lifecycle** — DECIDED: WVMI has no lifecycle of its own (a record
  lifecycle was added and removed 2026-05-27); its CYCLE's `compute_cycle_lifecycle`
  window bounds the temp LP and sets `WVMIRecord.cycle_collapsed` (Plan G,
  2026-09-30; `zones/WVMI_SPEC.md`). This FibState design stays the precedent
  template if a WVMI lifecycle is ever revisited (cycle identity, orthogonal axes,
  derived status, sparse history, gate).

**Cleanups:**
- ~~Generalize `POI_ZONES_SPEC.md`'s `disappeared` definition from "IC no longer
  qualifies" to the lifecycle-wide "terminal + suppressed (invalidation)."~~
  **DONE 2026-05-27** — POI_ZONES_SPEC "Zone States" updated to the convention
  (`{active, inactive, ended}` + `disappeared` reserved for the fib
  `scenario1_revert` case the chart already filters).

---

## 14. Decision log (quick reference)

1. **Lifecycle identity = the cycle `(sid, cycle)`**; versions are an internal
   sub-axis; one active version per cycle.
2. **Orthogonal axes:** `active` (condition-only) + `end_idx`/`end_reason`
   (terminal) + `locked` (computation, separate, NOT in `status`); `status`
   derived (`{active, inactive, ended, disappeared}`).
3. **Version = start-anchor identity.** CTS extension = same version; start-anchor
   shrink = new version; **same-anchor revival = in-place reactivation** (a
   behavior change from today's new-version-on-revival).
4. **Start = first version's birth.** Subordinate-only exception: a pre-established
   cross can start before its cycle's CTS-established. Cross→single handoff keeps
   the early start.
5. **End = cycle end; Option A:** an `n+1` pre-established cross ends the previous
   fib early (at the cross-creation idx) — diverges from the zone end at this one
   boundary, preserves "one active fib." Other terminals (reversal, parent) =
   passed-through cycle-end.
6. **`activation_history`:** ~~sparse, coarse CTS-event granularity, kept (not
   dropped), tracker-level `(sid,cycle)` dict fed by BOTH subsystems; handoffs
   logged as `reanchor` actives; terminal not in the history.~~ **SUPERSEDED by
   §15 (2026-05-27): `activation_history` is REMOVED** (no consumer); the
   condition axis is logged as scalars — `active` (current) + sticky `start_idx`
   (= first-active idx, which subsumes the cap's "ever active" discriminator).
7. **"Project, don't unify":** keep A's and B's storage; unify the lifecycle at
   the cycle-identity projection.
8. **Chart gate (per record):** `not scenario1_revert AND (active OR locked)`. No
   stretch fills; 2-tier; inactive/ended-unlocked fibs vanish (intentional diff,
   M15/sub-heavy).
9. **`scenario1_revert` → `status="disappeared"`**, reusing the existing
   (vestigial) chart filter; distinct from reversible inactive-vanish.
10. **Sequencing:** additive byte-identical build → consumer-switch + gate
    (intentional diff, sign-off) + in-place-reactivation → optional opacity
    refactor (separate session).

---

## 15. Simplification (2026-05-27) — scalar lifecycle logging; drop `activation_history`

> **This section is the current authoritative model for the condition/lifecycle
> axes.** It is a deliberate post-Session-2 simplification. It supersedes §8.5
> ("KEEP `activation_history`") and decision-log #6, and narrows §8.2/§9.1/§11
> wherever they lean on the *history list*. The **orthogonal-axes** design (§3.3),
> **Option A** end (§7), `disappeared` (§10), and the per-record draw gate (§9.1)
> are all **unchanged in spirit** — only the storage of the condition axis changes
> (a list → scalars), plus we wire the start-clamp and end-pass-through onto the
> shared `compute_cycle_lifecycle` machinery (the deferred Fib floor/cap work).

### 15.1 Why — `activation_history` has no consumer

After Sessions 1 & 2, an audit found `FibState.activation_history` has **exactly
one functional consumer**: the open-sub-fib cap's ended-vs-inactive discriminator
in `entity_df_mutation.py` (`"ended" if fib.activation_history else "inactive"`).
Everything else is non-functional:

- **No chart reads it.** Every `activation_history` read in `export_plotly.py` /
  `export_m15_chart.py` is on **KL/POI zone meta** (`zone.meta[...]` /
  `poi.meta[...]`), never on a `FibState`. (POI/KL keep their histories — they
  render per-candle active-stretch fills; **fib does not**, §9.3.)
- **No CSV exports it** (fibs are in no CSV; debug exports cover imbalances/WVMI).
- **`_finalize`'s `status` derivation never reads it** — it uses `end_idx` +
  `_cycle_currently_active` (the `active` bool).
- The `entity_df_mutation` index-shift mirror for fib history exists *only* to
  keep the (informational) field coordinate-correct.

So the "kept for cheap debug/parity + self-contained `confirmed_idx`" rationale
(§8.5) doesn't justify the maintenance surface (`_activation_history` dict,
`_log_flip`, cross-subsystem feeding, the mirror shift). **Decision (user
2026-05-27): remove it; log the lifecycle as scalar current values.**

### 15.2 The field set

`FibState` lifecycle/state fields after this change:

| Field | Axis | Nature | Set-once? |
|---|---|---|---|
| `active: bool` | condition | reversible; **current value** (last flip) | no — flips with imbalance fill/reform |
| `start_idx: Optional[int]` | lifecycle start | **sticky** first-active idx; `None` ⟺ never active | **yes** — set at first activation, never re-stamped |
| `end_idx: Optional[int]` | terminal | **earliest** end among candidates | **yes** — set-if-absent during the stream (earliest wins); the cycle-table end caps it at finalize (min, PLAN_I S5b) |
| `end_reason: Optional[str]` | terminal | which candidate won | with `end_idx` |
| `locked: bool` | computation | CTS_CONFIRMED froze geometry (§ "how locked is computed") | yes (guarded) |
| `status: str` | derived | `{active, inactive, ended, disappeared}` | derived in `_finalize` |

`activation_history` is **removed**. `cts_history` (geometry anchor-change tuple)
is **unrelated and stays** — it predates the lifecycle work and tracks geometry,
not lifecycle.

### 15.3 `start_idx` — sticky, clamped, "ever active"

- **Definition:** the first idx the cycle's fib became active. Today every created
  fib activates at creation (`active=True`), so `start_idx` = the creation idx
  (`activated_at`) — and **"`start_idx` is not None" is exactly "was ever active"**,
  which is what the cap discriminator needs. A later `imbalance_reformed`
  reactivation does **not** move it (set-once / sticky), keeping it consistent with
  the cycle/structure lifecycle-start (which doesn't move when a zone flickers
  inactive→active).
- **Clamp (part b, §15.6):** `start_idx = max(own first-active, struct_floor)`
  where `struct_floor = compute_struct_start_by_sid(events, rev, lifecycle_floor)[sid]`
  — the **structure** lifecycle-start (reversal handoff + parent floors), **NOT**
  the full cycle-start `max(CTS_ESTABLISHED.meta["confirmed_at"], struct_start,
  floor)` (`compute_cycle_lifecycle` — the established **moment**, not
  the CTS anchor, since Plan C 2026-09-20). KL's zone clamp is
  equivalent to that full cycle-start: it clamps `confirmed_idx` to `struct_start`
  (`kl_zones_v1.derive_kl_zones_v1`), and the moment term holds by construction (a
  BOS zone's raw `confirmed_idx` IS the moment; a CTS zone's is at or after it). POI's
  activation floor is its own rule — see `POI_ZONES_SPEC.md` §4 "Activation floor".
  **This is the one place fib's clamp differs from zones**, and the
  reason is §6: a subordinate pre-established cross legitimately starts *before* its
  own cycle's CTS-established, so clamping up to CTS-established would wrongly erase
  that early start. Clamping only to the structure/parent floor raises a start *only*
  when it precedes the parent floor (the B1 gap — a sub active before its parent
  cycle) while leaving the §6 early start intact (it sits after the floor). Until
  PLAN_I S4 H1-main had no pre-established phase, so first-active = the tracker's
  `activated_at` — the `CTS_ESTABLISHED` **moment** `meta["confirmed_at"]` since Plan E
  E3a (2026-09-24; before it the anchor `CTS_ESTABLISHED.idx`); on main and subs alike a
  fib first activated on a later `CTS_UPDATED` (`meta["activated_on"] == "update"`)
  stamps that update's moment instead (e.g. on the reference window sub 3 cycle 0, on
  both lenses: first-active 2651 — `activated_at` 2651 in the fib CSV meta
  (entity-absolute since Post-E·2, 2026-09-26; slice-local 62 before) — vs its
  `CTS_ESTABLISHED` 2649 (anchor = moment); it was 2650 (slice-local 61) before Plan F
  2026-09-24: the cycle's only sd gap, instance c2s 2650-2651, forms at 2651 (its
  first c3), so it does not count at the raw update 2650 and activates the fib at
  the next raw update 2651 — `IMBALANCE_FILL_SEMANTICS.md` "Knowability — the c3
  rule"). The two clamps therefore coincide wherever the fib's first-active equals
  the established moment — i.e. no update-activation — the common case,
  incl. every H1 fib record on the reference window (5 since PLAN_I S4: the 4 singles activate at their
  establishment; the (1,1) cross is pre-established at 741, before its establishment 748, and collapses with (1,0) at
  the floor 902). **Collapsed** (clamped start ≥
  resolved end) → `start_idx = None`, `status = "inactive"` — the same collapse rule KL/POI use.

### 15.4 `end_idx` — pass-through is a *candidate*, earliest wins

`end_idx` is **set-once via `_set_terminal` (set-if-absent = earliest wins)**. The
candidates are:

1. **Fib's own terminals** — `new_cycle`, the **Option A** `n+1` pre-established
   early-end (§7), `scenario1_revert` (§10; no producer since PLAN_I S4), and the existing `reversal` wiring.
2. **The cycle pass-through end** from `compute_cycle_lifecycle[(sid,cycle)].end`
   (part b) — **a CEILING since PLAN_I S5b** (R9-3, F19, 2026-10-08): at finalize the end is
   min(the stream terminal, the table end) — it fills an empty slot, and replaces a stream
   terminal only when STRICTLY earlier, taking the table's reason; a tie keeps the stream's
   reason. Before S5b it only filled an empty slot (set-if-absent), so a fib whose next
   cycle got no fib kept the stream's later end — the next fib's start, or the reversal
   (`set_reversal_terminals` stamps every cycle of the ended sid) — and outlived its cycle
   and its POI. Never an override of an EARLIER terminal.
3. **The subordinate cap for a never-established cycle** (2026-09-28, user: "cap like the
   reversal") — a fib whose `(sid, cycle)` has no `CTS_ESTABLISHED` (the §6 pre-established
   cross pre-created for a next cycle that never establishes) has no `compute_cycle_lifecycle`
   row, so candidate 2 never reached it: a sub ended by its cap left it open (`end_idx` None)
   while a reversal ended it (candidate 1). `_finalize_lifecycle_fields` now feeds
   `lifecycle_cap` (+ `cap_reason`) for such fibs; `None` cap (main, an open-ended sub) = no
   candidate, the fib stays live. This RESTORES a cap that §15.6 (b) dropped: the removed
   post-hoc sub loop capped every `active and not locked` fib, these included, while the
   pass-through only reached cycles with a table row (a regression since `559db50`,
   2026-05-27, found by the zones audit). It builds no POIs, ended or live: a cycle without
   `CTS_ESTABLISHED` builds none since 2026-09-29 (POI_ZONES_SPEC `cts_established_idx`; kept by the user at PLAN_W
   9b, 2026-10-28). Until 9b an ended one was also skipped by the POI record gate's "ended + unlocked fib → no
   POIs" (gone: a cycle that ends before its fib locks now gets its POI, §11).
   0 such fibs on the reference window; pins `tests/test_fib_never_established_cap.py`.

Because earliest-wins, fib's own terminals still win when they fire **before** the
cycle end — so **Option A's early-end and `scenario1_revert` are preserved**. The
cycle end takes effect when no fib terminal exists (the common reversal /
parent-cap case, where it matches KL/POI) or when the fib terminal is LATER than
it (F19, since S5b). This is the precise meaning of "end passed through from cycle"
(user-confirmed): a candidate in the earliest-wins set, never a blind replacement.
Reference window (the S5b shadow on the S5 code, `plans/plan_i_inputs/s5b_shadow.py`):
of 27 fib cycles, 17 tie (12 a stream `new_cycle` == the table's `next_cycle` — the
reason stays `new_cycle`; 5 `reversal` on both sides), 4 end earlier on the stream (3
Option A; 1 a next cycle established before the sub's floor, its table start clamped
up), 6 have no stream terminal, **0 are later** — S5b is byte-identical there.

### 15.5 `status` derivation (folds `start_idx`)

In `_finalize_lifecycle_fields`, per cycle identity `(sid, cycle)`:

```
if end_reason in _INVALIDATION_END_REASONS:   status = "disappeared"
elif start_idx is None:                        status = "inactive"   # never active / collapsed
elif end_idx is not None:                      status = "ended"
elif _cycle_currently_active(sid, cycle):      status = "active"
else:                                          status = "inactive"
```

The `start_idx is None` clause (placed **before** the `ended` check) is what makes
a **collapsed** cycle read `inactive` even though it has an `end_idx` — replacing
the old `"ended" if activation_history else "inactive"` cap discriminator with the
scalar `start_idx`. Part (a) is byte-identical because on the main path every
created fib has `start_idx` set, so this clause never fires there; the change is
purely the cap discriminator swap (history-emptiness → `start_idx is None`), which
is equivalent since every created fib logged an `"activated"` flip ⟺ has a
`start_idx`.

### 15.6 Implementation — the `_finalize` hook (mirrors KL/POI)

Fib is an event-driven tracker, but it already has **one finalize step**
(`_finalize_lifecycle_fields`, called once at end-of-stream before
`get_fibs_for_charting` in `_run_downstream_pipeline`). That is the hook for the
clamp + pass-through, reusing the **same** machinery KL/POI use:

- **Thread `lifecycle_floor` / `lifecycle_cap` into finalize** — the identical
  values KL/POI already receive in `_run_downstream_pipeline` (`None`/`None` for
  main; slice-local for subs — since Plan C 2026-09-20 the unique sub's
  `start_idx` / `end_idx` (+ `cap_reason` = the sub's `end_reason`) from
  `render_sub_projection` → `project_to_window`; originally from the
  now-deleted `build_one_sid`). NB the sub `lifecycle_cap` is
  `None` when the sub runs to the **open data edge** (`cap_open`, PART4 §5 — "the
  data/window boundary is not a lifecycle terminator"): the fib then stays open
  (`end_idx None`) → its POI is derived → live edge zones show. The cap is only a
  real structural end (reversal / genuine parent-cycle boundary).
- **Call `compute_cycle_lifecycle(events, reversal_idx_by_sid, floor, cap,
  cap_reason)`** (`zones/structure_lifecycle.py`) to get the
  `(sid,cycle) → (start, end, end_reason)` table. (Cleanest end-state: the
  orchestrator computes the table once and hands KL, POI, and Fib the same one.)
- **Clamp `start_idx`** per §15.3 (to `compute_struct_start_by_sid`, the floor);
  **feed `compute_cycle_lifecycle[...].end` into `_set_terminal`** as a candidate
  per §15.4. The reversal terminal (`set_reversal_terminals`, fed the realised reversal
  from `compute_reversal_idx_by_sid` — the same helper the table uses — since 2026-09-27;
  before, the last `REVERSAL_CANDIDATE`'s scheduled apply, which a watch expiry could
  discard then) and the in-tracker
  terminals (new_cycle / Option A / scenario1_revert) are already set when finalize
  runs; the table end fills cycles with no terminal (the open last cycle / the sub
  cap) and, since PLAN_I S5b, caps a LATER one (min — F19: the stream ends only the
  last cycle that has a fib, so its end can lie past the cycle's own end).
- **Remove the redundant `entity_df_mutation` post-hoc fib cap loop.** Before (b),
  open sub fibs were capped there (its comment: "the fib lifecycle track is not yet
  on the helper"). With the sub already passing `lifecycle_cap` into
  `_run_downstream_pipeline`, the in-`_finalize` pass-through now caps them (slice-
  local; the mirror shifts to entity-absolute) — exactly as KL/POI's post-hoc cap
  loops were removed in B2. NB this also caps a **locked** last-cycle sub fib that
  the old `active and not locked` guard skipped — more correct, and latent in output
  (locked fibs always chart; status feeds no sub output). NB the removal also DROPPED the
  cap for a never-established pre-created cross (no table row) — restored 2026-09-28 as
  §15.4 candidate 3. The `capped_cycles`
  cross-version status recompute is subsumed (finalize stamps status across all
  version records of a cycle).

### 15.7 Implementation split — (a) refactor, then (b) wiring

Two sequential steps **this session** (do (a), `/compare`, sign-off, commit; then
(b)):

- **(a) Scalar refactor — BYTE-IDENTICAL.** Remove `activation_history`,
  `_activation_history`, `_log_flip`; add sticky `start_idx` (recorded set-once at
  first activation via `_first_active[(sid,cycle)]`); `_finalize` stamps
  `start_idx` + derives `status` per §15.5; `entity_df_mutation` drops the fib
  history index-shift, shifts `start_idx` by `slice_begin`, and swaps the cap
  discriminator to `start_idx is None`. **No floor/cap wiring.** `/compare` must be
  byte-identical (confirmed possible: no output reads fib history; status
  unaffected on main; cap discriminator equivalent).
- **(b) Floor/cap + pass-through wiring** (§15.6). This is the previously-deferred
  "Fib floor" work (the `lifecycle_floor` was never threaded into `FibTracker`).

### 15.8 Validation caveat — fib state is mostly latent

Fib lifecycle is **not directly observable** in outputs: no fib CSV, M15 sub fib
lines OFF (`"fib": {"lines": False}`), and H1-main fibs all lock so the §9.2 vanish
is latent. The **only** surfacing path is **POI** (derived from
`get_fibs_for_charting`, gated on `status != "disappeared"`), which *is* charted /
in CSV.

- **(a)** won't move POI (status unaffected) → expect fully byte-identical
  `/compare`.
- **(b)** *could* move POI (clamped start / pass-through end can change which fibs
  are active/ended/disappeared) — but POI already floors independently, so the net
  effect is uncertain. **Validate (b) with BOTH `/compare` on POI CSVs/charts AND
  a temporary fib-record dump**, enumerating per-`(sid,cycle)` diffs (a zero-output-
  diff is possible even when fib internals changed — manufacture visibility).
