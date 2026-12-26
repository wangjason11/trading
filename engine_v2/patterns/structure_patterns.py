from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from typing import Optional, Tuple, List

import numpy as np

from engine_v2.common.types import PatternEvent, PatternStatus

# Path 2c: every candle field the pattern rules read (incl. is_big_normal_as2,
# reached ONLY via getattr — a naive attribute-grep misses it). The row view
# below exposes all of them so the existing `c0.<attr>` access stays verbatim.
# `default` is the value the old code saw for an absent column: 0 for the
# getattr-defaulted big-flags; the always-present price/feature columns never
# hit it (their absence would have AttributeError'd the old Series too).
_ROW_FIELDS = (
    ("o", float("nan")), ("h", float("nan")), ("l", float("nan")),
    ("c", float("nan")), ("candle_type", ""), ("direction", 0),
    ("candle_len", float("nan")), ("body_len", float("nan")),
    ("mid_price", float("nan")), ("is_big_normal_as0", 0),
    ("is_big_normal_as1", 0), ("is_big_normal_as2", 0),
    ("is_big_maru_as0", 0), ("is_big_maru_as1", 0),
)

# ---- the patterns in real time (PLAN_Y stage 2 S4; MARKET_STRUCTURE_SPEC "Patterns in real time") ----
# The order of two patterns that succeed on the SAME candle from the SAME first candle (the user, PLAN_Y §10.6d).
PATTERN_ORDER = ("continuous", "one_maru_opposite", "one_maru_continuous", "double_maru")
# How many candles each pattern is made of (its last candle = its first + this - 1).
PATTERN_CANDLES = {"continuous": 3, "one_maru_opposite": 2, "one_maru_continuous": 2, "double_maru": 2}
# A pattern is watched on its first candle and the WATCH_REACH candles after it: a pattern that waits for a confirming
# candle is confirmed by first + WATCH_REACH at the latest (a two-candle pattern has 4 candles to be confirmed in,
# `continuous` 3). MarketStructure's decision horizon `range_max_k` is the same number (pinned).
WATCH_REACH = 5
# `BreakoutPatterns.status_at`'s four answers.
PENDING, WAIT, SUCCESS, FAIL = "pending", "wait", "success", "fail"


def pattern_extreme(
    highs: np.ndarray,
    lows: np.ndarray,
    pat: PatternEvent,
    direction: int,
) -> Optional[Tuple[int, float]]:
    """A breakout pattern's extreme over its FULL span `[start_idx ..
    max(end_idx, confirmation_idx)]` (the confirming candle included):
    max-high for +1, min-low for -1 (first occurrence on a tie).

    Returns `(pattern_extreme_idx, pattern_extreme_price)` as POSITIONAL idx
    into `highs` / `lows`, or None if the span is undefined or out of bounds.
    Pattern realm; the one computation behind `find_true_first_breakout`'s
    strict new-extreme test and `MarketStructure._cts_from_breakout_event` (the
    only place a pattern extreme becomes a CTS anchor).
    """
    if pat.start_idx is None or pat.end_idx is None:
        return None
    s = int(pat.start_idx)
    e = int(pat.end_idx)
    if pat.confirmation_idx is not None:
        e = max(e, int(pat.confirmation_idx))
    if e < s:
        s, e = e, s
    if s < 0 or e >= len(highs):
        return None
    if direction == 1:
        span = highs[s : e + 1]
        k = int(span.argmax())
    else:
        span = lows[s : e + 1]
        k = int(span.argmin())
    return s + k, float(span[k])


class BreakoutPatterns:
    """
    Structure-only candle patterns used for breakout/pullback logic.
    All methods return PatternEvent (or None if not applicable).

    Direction is always +1 / -1.
    Confirmation is represented as the SAME pattern name with status=CONFIRMED.

    NOTE: This class expects candles_v2 feature columns:
      - body_len, candle_len
      - is_big_normal_as0 (big_normal)
      - is_big_normal_as2 (big_normal2)
      - is_big_maru_as0 (big_maru)
      - direction, candle_type, o/h/l/c
    """

    def __init__(self, df, end_idx: Optional[int] = None):
        self.df = df
        # Visible length: a bounded caller (MarketStructure / unified_probe with
        # end_idx) hands the inclusive last candle it may read; the detector
        # treats it exactly like the end of the frame (Plan A, L3). The `_cols`
        # arrays below stay full-length — safety rests solely on the length
        # guards in the detectors + confirmation helpers, which all test
        # against `n_visible`, never `len(df)`.
        self.n_visible = len(df) if end_idx is None else min(len(df), int(end_idx) + 1)
        # Path 2c: pre-extract the candle columns the pattern rules read into
        # positional numpy arrays once, so `_row(idx)` can build a cheap row
        # view instead of `df.iloc[idx]` (which constructs a full-row pandas
        # Series per access — the dominant pattern_detect cost). The numpy
        # scalars returned (np.float64 / np.int64 / str / np.bool_) are the
        # SAME types `df.iloc[idx].<attr>` yields on a mixed-dtype row, so the
        # downstream comparisons + PatternEvent fields are byte-identical.
        self._cols = {}
        for name, default in _ROW_FIELDS:
            if name in df.columns:
                self._cols[name] = df[name].to_numpy()
            else:
                self._cols[name] = np.full(len(df), default)

    def _row(self, idx: int) -> SimpleNamespace:
        """Lightweight per-candle row view (Path 2c) — replaces df.iloc[idx]."""
        cols = self._cols
        return SimpleNamespace(**{name: cols[name][idx] for name, _ in _ROW_FIELDS})

    # ---------- helpers ----------
    # def body_check(self, candle, threshold: Optional[float], percent: float = 0.3, direction: int = 1) -> bool:
    #     if threshold is None:
    #         return True
    #     multiplier = 1 + percent if direction == 1 else 1 - percent
    #     return candle.body_len >= threshold * multiplier
    
    def body_check(self, candle, threshold: float, break_percent: float, direction: int) -> bool:
        """
        True iff at least `break_percent` of the candle's REAL BODY lies beyond `threshold`.
        - direction=+1: fraction of body above threshold
        - direction=-1: fraction of body below threshold
        """
        if threshold is None:
            return True

        o = float(candle.o)
        c = float(candle.c)

        body_low = min(o, c)
        body_high = max(o, c)
        body_len = body_high - body_low

        # Avoid division by zero (doji)
        if body_len <= 0:
            return False

        if direction == 1:
            # Body segment above threshold
            above = max(0.0, body_high - max(threshold, body_low))
            frac = above / body_len
            return frac >= break_percent
        else:
            # Body segment below threshold
            below = max(0.0, min(threshold, body_high) - body_low)
            frac = below / body_len
            return frac >= break_percent

    def check_break(self, candle, threshold: Optional[float], direction: int) -> bool:
        if threshold is None:
            return True
        return candle.c > threshold if direction == 1 else candle.c < threshold

    def confirmation_threshold(self, i: int, direction: int) -> float:
        c0 = self._row(i)
        c1 = self._row(i + 1)
        return max(c0.h, c1.h) if direction == 1 else min(c0.l, c1.l)

    def _confirming_idx(self, pattern_end_idx: int, direction: int, threshold: float, last: int) -> Optional[int]:
        """The FIRST confirming candle after a pattern's last candle, no later than `last` (nor than the last visible
        candle): a normal / maru candle in `direction` whose close reaches `threshold` (at it counts). ONE test for
        every pattern (PLAN_Y stage 2 S4 — it was written twice, for the two-candle patterns and for `continuous`)."""
        for k in range(int(pattern_end_idx) + 1, min(int(last), self.n_visible - 1) + 1):
            fwd = self._row(k)
            if int(fwd.direction) != int(direction):
                continue
            if str(fwd.candle_type) not in ("normal", "maru"):
                continue
            c = float(fwd.c)
            if (c >= float(threshold)) if int(direction) == 1 else (c <= float(threshold)):
                return k
        return None

    def _success_idx(self, event: Optional[PatternEvent], last: int) -> Optional[int]:
        """The candle on which a pattern SUCCEEDS, reading no candle after `last` — or None. `event` = the pattern
        read on its own candles (`do_confirm=False`): a SUCCESS succeeds on its last candle; one that waits
        (FAIL_NEEDS_CONFIRM) on its first confirming candle, which must come by its first candle + WATCH_REACH."""
        if event is None:
            return None
        if event.status == PatternStatus.SUCCESS:
            return int(event.end_idx) if int(event.end_idx) <= int(last) else None
        if event.status != PatternStatus.FAIL_NEEDS_CONFIRM or event.confirmation_threshold is None:
            return None
        return self._confirming_idx(event.end_idx, event.direction, event.confirmation_threshold,
                                    min(int(last), int(event.start_idx) + WATCH_REACH))

    def _confirm_if_needed(self, event: PatternEvent) -> PatternEvent:
        """A waiting pattern with its confirming candle, if one comes in its watch: CONFIRMED + `confirmation_idx`."""
        if event.status != PatternStatus.FAIL_NEEDS_CONFIRM:
            return event
        conf_idx = self._success_idx(event, int(event.start_idx) + WATCH_REACH)
        if conf_idx is None:
            return event
        return replace(event, status=PatternStatus.CONFIRMED, confirmation_idx=int(conf_idx))

    def _first_candles_hold(self, pattern: str, idx: int, direction: int, break_threshold: Optional[float], k: int) -> bool:
        """A pattern whose candles do not all exist at `k`: do the ones that do break none of its must-haves? All of
        them are re-read from the first (the user, PLAN_Y §10.6d: "when we are on c1, we should recheck c0 along
        with c1"). False here = the pattern function returns None whatever the missing candles turn out to be."""
        c0 = self._row(idx)
        if int(c0.direction) != int(direction) or not self.check_break(c0, break_threshold, direction):
            return False
        if pattern != "continuous":
            return str(c0.candle_type) == "maru"
        if k == idx:
            return True
        c1 = self._row(idx + 1)
        if int(c1.direction) != int(direction):
            return False
        # a shape is still possible: a pinbar first candle (shape 2), or a normal / maru first candle followed by a
        # pinbar (shape 1) or a normal candle (shape 3)
        return str(c0.candle_type) == "pinbar" or str(c1.candle_type) in ("pinbar", "normal")

    def status_at(self, pattern: str, idx: int, direction: int, break_threshold: Optional[float], k: int) -> str:
        """`pattern` with its first candle at `idx`, against `break_threshold`, read with the candles up to `k` ONLY
        (PLAN_Y §10.6b / §10.6d — a pattern read as it would be live):

        - PENDING: its candles do not all exist yet, and the ones that do break none of its must-haves;
        - WAIT: its candles exist, it is short of a success and may still get a confirming candle (by idx +
          WATCH_REACH);
        - SUCCESS: it has succeeded by `k` — on its last candle, or on a confirming candle;
        - FAIL: it cannot succeed any more.

        Once FAIL or SUCCESS, it stays so at every later `k`. `k` is a candle this reader can see, at or after
        `idx`."""
        idx, k = int(idx), int(k)
        if not idx <= k < self.n_visible:
            raise ValueError(f"status_at: k={k} must be a visible candle at or after the first candle {idx} "
                             f"(visible: {self.n_visible})")
        if k < idx + PATTERN_CANDLES[pattern] - 1:
            return PENDING if self._first_candles_hold(pattern, idx, direction, break_threshold, k) else FAIL
        event = getattr(self, pattern)(idx, direction, break_threshold, do_confirm=False)
        if event is None:
            return FAIL
        if self._success_idx(event, k) is not None:
            return SUCCESS
        if event.status == PatternStatus.FAIL_NEEDS_CONFIRM and k < idx + WATCH_REACH:
            return WAIT
        return FAIL


    # ---------- patterns ----------
    def continuous(
        self,
        idx: int,
        direction: int,
        break_threshold: Optional[float] = None,
        do_confirm: bool = True,
    ) -> Optional[PatternEvent]:
        if idx + 2 >= self.n_visible:
            return None

        df = self.df
        c0, c1, c2 = self._row(idx), self._row(idx + 1), self._row(idx + 2)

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

        # --- compute the 3-candle extreme reached by the pattern ---
        extreme = max(float(c0.h), float(c1.h), float(c2.h)) if direction == 1 else min(float(c0.l), float(c1.l), float(c2.l))

        # ------------------------------------------------------------
        # Variant 1 subconditions (3 conditions)
        # ------------------------------------------------------------
        v1_c0 = (c0.candle_type in ["normal", "maru"]) and (int(getattr(c0, "is_big_normal_as0", 0)) == 1)
        v1_c1 = (c1.candle_type == "pinbar")
        v1_c2 = (
            (c2.candle_type == "maru")
            and (int(getattr(c2, "is_big_normal_as2", 0)) == 1)
            and (float(c2.c) > max(float(c0.h), float(c1.h)) if direction == 1 else float(c2.c) < min(float(c0.l), float(c1.l)))
        )

        v1_sum = int(bool(v1_c0)) + int(bool(v1_c1)) + int(bool(v1_c2))
        v1_success = (v1_sum == 3)
        v1_need_confirm = (v1_sum == 2)

        # ------------------------------------------------------------
        # Variant 2 subconditions (3 conditions)
        # ------------------------------------------------------------
        c1_close_near_c0_extreme = (
            abs(float(c1.c) - float(c0.h)) <= 0.00015
            if direction == 1
            else abs(float(c1.c) - float(c0.l)) <= 0.00015
        )
        v2_c0 = (c0.candle_type == "pinbar") and (int(getattr(c0, "is_big_normal_as0", 0)) == 1)
        v2_c1 = bool(c1_close_near_c0_extreme)
        v2_c2 = (
            (c2.candle_type == "maru")
            and (int(getattr(c2, "is_big_normal_as2", 0)) == 1)
            and (float(c2.c) > max(float(c0.h), float(c1.h)) if direction == 1 else float(c2.c) < min(float(c0.l), float(c1.l)))
        )

        v2_sum = int(bool(v2_c0)) + int(bool(v2_c1)) + int(bool(v2_c2))
        v2_success = (v2_sum == 3)
        v2_need_confirm = (v2_sum == 2)

        # ------------------------------------------------------------
        # Variant 3 subconditions (3 conditions)
        # NOTE: you reference is_big_normal_as1 in your file; keep it.
        # ------------------------------------------------------------
        v3_c0 = (c0.candle_type == "normal") and (int(getattr(c0, "is_big_normal_as0", 0)) == 1)
        v3_c1 = (c1.candle_type == "normal") and (int(getattr(c1, "is_big_normal_as1", 0)) == 1)
        v3_c2 = (
            (c2.candle_type == "maru")
            and (int(getattr(c2, "is_big_normal_as2", 0)) == 1)
            and (float(c2.c) > max(float(c0.h), float(c1.h)) if direction == 1 else float(c2.c) < min(float(c0.l), float(c1.l)))
        )

        v3_sum = int(bool(v3_c0)) + int(bool(v3_c1)) + int(bool(v3_c2))
        v3_success = (v3_sum == 3)
        v3_need_confirm = (v3_sum == 2)

        # --- Choose which variant we are firing (stable priority) ---
        # If multiple could match (rare), we keep your existing implied ordering.
        variant = None
        if v1_success or v1_need_confirm:
            variant = "pattern1"
            success = v1_success
            need_confirm = v1_need_confirm
            conds = {"c0": v1_c0, "c1": v1_c1, "c2": v1_c2}
        elif v2_success or v2_need_confirm:
            variant = "pattern2"
            success = v2_success
            need_confirm = v2_need_confirm
            conds = {"c0": v2_c0, "c1": v2_c1, "c2": v2_c2}
        elif v3_success or v3_need_confirm:
            variant = "pattern3"
            success = v3_success
            need_confirm = v3_need_confirm
            conds = {"c0": v3_c0, "c1": v3_c1, "c2": v3_c2}
        else:
            return None

        # --- SUCCESS (no confirm needed) ---
        if success:
            return PatternEvent(
                name="continuous",
                direction=direction,
                start_idx=idx,
                end_idx=idx + 2,
                status=PatternStatus.SUCCESS,
                confirmation_threshold=None,
                confirmation_idx=None,
                break_threshold_used=break_threshold,
                debug={
                    "variant": variant,
                    "conds": {k: bool(v) for k, v in conds.items()},
                    "extreme": float(extreme),
                },
            )

        # --- FAIL_NEEDS_CONFIRM (exactly 2/3 conditions true) ---
        if need_confirm:
            ev = PatternEvent(
                name="continuous",
                direction=direction,
                start_idx=idx,
                end_idx=idx + 2,
                status=PatternStatus.FAIL_NEEDS_CONFIRM,
                confirmation_threshold=float(extreme),
                confirmation_idx=None,
                break_threshold_used=break_threshold,
                debug={
                    "variant": variant,
                    "conds": {k: bool(v) for k, v in conds.items()},
                    "extreme": float(extreme),
                },
            )

            return self._confirm_if_needed(ev) if do_confirm else ev

        return None


    def double_maru(
        self,
        idx: int,
        direction: int,
        break_threshold: Optional[float] = None,
        do_confirm: bool = True,
    ) -> Optional[PatternEvent]:
        if idx + 1 >= self.n_visible:
            return None

        df = self.df
        c0 = self._row(idx)
        c1 = self._row(idx + 1)

        if not (c0.candle_type == "maru" and (c1.candle_type == "maru" or c1.candle_type == "normal")):
            return None

        if not (c0.direction == direction and c1.direction == direction):
            return None

        if not self.check_break(c0, break_threshold, direction):
            return None

        cand1_valid = int(c0.is_big_normal_as0) == 1
        cand2_valid = (
            (c1.c > c0.c if direction == 1 else c1.c < c0.c)
            and c1.candle_len >= 0.7 * c0.candle_len
        )

        cand1_valid_alt = int(c0.is_big_maru_as0) == 1
        cand2_valid_alt = (
            (c1.c > c0.c if direction == 1 else c1.c < c0.c)
            and c1.candle_len >= c0.candle_len
            and int(c1.is_big_maru_as1) == 1
        )

        if c1.candle_type == "maru":
            if cand1_valid and cand2_valid:
                return PatternEvent(
                    name="double_maru",
                    direction=direction,
                    start_idx=idx,
                    end_idx=idx + 1,
                    status=PatternStatus.SUCCESS,
                    confirmation_threshold=self.confirmation_threshold(idx, direction),
                    break_threshold_used=break_threshold,
                )

            if cand1_valid ^ cand2_valid:
                ev = PatternEvent(
                    name="double_maru",
                    direction=direction,
                    start_idx=idx,
                    end_idx=idx + 1,
                    status=PatternStatus.FAIL_NEEDS_CONFIRM,
                    confirmation_threshold=self.confirmation_threshold(idx, direction),
                    break_threshold_used=break_threshold,
                    debug={"cand1_valid": cand1_valid, "cand2_valid": cand2_valid},
                )
                return self._confirm_if_needed(ev) if do_confirm else ev
        
        if c1.candle_type == "normal":
            if cand1_valid_alt and cand2_valid_alt:
                return PatternEvent(
                    name="double_maru",
                    direction=direction,
                    start_idx=idx,
                    end_idx=idx + 1,
                    status=PatternStatus.SUCCESS,
                    confirmation_threshold=self.confirmation_threshold(idx, direction),
                    break_threshold_used=break_threshold,
                )

            if (not cand1_valid_alt) and cand2_valid_alt:
                ev = PatternEvent(
                    name="double_maru",
                    direction=direction,
                    start_idx=idx,
                    end_idx=idx + 1,
                    status=PatternStatus.FAIL_NEEDS_CONFIRM,
                    confirmation_threshold=self.confirmation_threshold(idx, direction),
                    break_threshold_used=break_threshold,
                    debug={"cand1_valid_alt": cand1_valid_alt, "cand2_valid_alt": cand2_valid_alt},
                )
                return self._confirm_if_needed(ev) if do_confirm else ev

        return None

    def one_maru_continuous(
        self,
        idx: int,
        direction: int,
        break_threshold: Optional[float] = None,
        break_percent: float = 0.3,
        small_body_tail: float = 0.5,
        do_confirm: bool = True,
    ) -> Optional[PatternEvent]:
        if idx + 1 >= self.n_visible:
            return None

        df = self.df
        c0 = self._row(idx)
        c1 = self._row(idx + 1)

        # if idx == 100 and direction == 1:
        #     print(
        #         "[DEBUG PRECHECK idx=100 one_maru_continuous +1]",
        #         "time0=", getattr(c0, "time", None),
        #         "c0_type=", c0.candle_type,
        #         "c0_dir=", c0.direction,
        #         "c0_body_pct=", getattr(c0, "body_pct", None),
        #         "c0_is_big_maru_as0=", int(getattr(c0, "is_big_maru_as0", 0)),
        #         "c0_mid=", getattr(c0, "mid_price", None),
        #         "c1_dir=", c1.direction,
        #         "c1_low=", c1.l,
        #         "check_break=", self.check_break(c0, break_threshold, direction),
        #         "body_check=", self.body_check(c0, break_threshold, break_percent, direction),
        #         "cond2=", (c1.l > getattr(c0, "mid_price", float("nan"))),
        #         "confirm_thr=", self.confirmation_threshold(idx, direction),
        #     )

        if not c0.candle_type == "maru":
            return None

        if not (c0.direction == direction and c1.direction == direction):
            return None

        if not self.check_break(c0, break_threshold, direction):
            return None

        cand1_valid = (
            int(c0.is_big_maru_as0) == 1
            and self.body_check(c0, break_threshold, break_percent, direction)
        )

        cand1_valid_alt = int(c0.is_big_maru_as0) == 1

        if direction == 1:
            # c1_pos_check = c1.l > (c0.l + small_body_tail * c0.candle_len)
            c1_pos_check = c1.l > c0.mid_price
            c1_tail_check = False if break_threshold is None else c1.l > break_threshold
            c1_close_check = c1.c > c0.h # extra close check for long side
        else:
            # c1_pos_check = c1.h < (c0.l + small_body_tail * c0.candle_len)
            c1_pos_check = c1.h < c0.mid_price
            c1_tail_check = False if break_threshold is None else c1.h < break_threshold
            c1_close_check = c1.c < c0.l # extra close check for short side

        cand2_valid = c1_pos_check
        cand2_valid_alt = c1_tail_check and c1_close_check and c1.candle_type in ["normal", "maru"] and int(c1.is_big_normal_as1) == 1

        if (cand1_valid and cand2_valid) or (cand1_valid_alt and cand2_valid_alt):
            return PatternEvent(
                name="one_maru_continuous",
                direction=direction,
                start_idx=idx,
                end_idx=idx + 1,
                status=PatternStatus.SUCCESS,
                confirmation_threshold=self.confirmation_threshold(idx, direction),
                break_threshold_used=break_threshold,
            )

        if cand1_valid ^ cand2_valid:
            ev = PatternEvent(
                name="one_maru_continuous",
                direction=direction,
                start_idx=idx,
                end_idx=idx + 1,
                status=PatternStatus.FAIL_NEEDS_CONFIRM,
                confirmation_threshold=self.confirmation_threshold(idx, direction),
                break_threshold_used=break_threshold,
                debug={"cand1_valid": cand1_valid, "cand2_valid": cand2_valid},
            )
            return self._confirm_if_needed(ev) if do_confirm else ev

        return None

    def one_maru_opposite(
        self,
        idx: int,
        direction: int,
        break_threshold: Optional[float] = None,
        break_percent: float = 0.3,
        small_body_tail: float = 0.5,
        small_body_size: float = 0.35,
        do_confirm: bool = True,
    ) -> Optional[PatternEvent]:
        if idx + 1 >= self.n_visible:
            return None

        df = self.df
        c0 = self._row(idx)
        c1 = self._row(idx + 1)

        if not c0.candle_type == "maru":
            return None

        if not (c0.direction == direction and c1.direction != direction):
            return None

        if not self.check_break(c0, break_threshold, direction):
            return None

        # Disqualify when the OPPOSING pullback c1 is itself a strong maru: a
        # big_maru (at shift-1) OR a maru whose range >= c0's. one_maru_opposite
        # wants a WEAK opposing pullback after the c0 breakout; a strong opposing
        # maru is a counter-move, not a pullback. This only bites the
        # FAIL_NEEDS_CONFIRM -> CONFIRMED branch (the SUCCESS paths already
        # require c1 small via c1_len_check, or a pinbar via cand2_valid_alt);
        # it stops a strong opposing maru sneaking a confirmed pattern through
        # later-candle confirmation (the premature-pullback / BOS-BOS-CTS-CTS
        # anomaly class).
        if c1.candle_type == "maru" and (int(c1.is_big_maru_as1) == 1 or c1.candle_len >= c0.candle_len):
            return None

        # 2 ways for valid pattern:
        # 1) main: c0 big maru & break & c1 small body + c1 low higher than c0 mid price
        # 2) alt: c0 big maru & break & c1 is pinbar & beyond break threshold (only used when there is break threshold)
        # only the main method will be eligible for confirmation
        cand1_valid = (
            int(c0.is_big_maru_as0) == 1
            and self.body_check(c0, break_threshold, break_percent, direction)
        )

        if direction == 1:
            c1_pos_check = c1.l > (c0.l + small_body_tail * c0.candle_len)
            c1_tail_check = False if break_threshold is None else c1.l > break_threshold
        else:
            c1_pos_check = c1.h < (c0.l + small_body_tail * c0.candle_len)
            c1_tail_check = False if break_threshold is None else c1.h < break_threshold

        c1_len_check = c1.candle_len < small_body_size * c0.candle_len
        cand2_valid = c1_pos_check and c1_len_check
        cand2_valid_alt = c1_tail_check and c1.candle_type == "pinbar"

        if (cand1_valid and cand2_valid) or (cand1_valid and cand2_valid_alt):
            return PatternEvent(
                name="one_maru_opposite",
                direction=direction,
                start_idx=idx,
                end_idx=idx + 1,
                status=PatternStatus.SUCCESS,
                confirmation_threshold=self.confirmation_threshold(idx, direction),
                break_threshold_used=break_threshold,
            )

        if cand1_valid ^ cand2_valid:
            ev = PatternEvent(
                name="one_maru_opposite",
                direction=direction,
                start_idx=idx,
                end_idx=idx + 1,
                status=PatternStatus.FAIL_NEEDS_CONFIRM,
                confirmation_threshold=self.confirmation_threshold(idx, direction),
                break_threshold_used=break_threshold,
                debug={"cand1_valid": cand1_valid, "cand2_valid": cand2_valid},
            )
            return self._confirm_if_needed(ev) if do_confirm else ev

        return None


    def detect_best_for_anchor(
        self,
        idx: int,
        direction: int,
        break_threshold: Optional[float] = None,
    ) -> Optional[PatternEvent]:
        """The pattern that wins the watch opened at `idx`: the FIRST to succeed in real time (PLAN_Y stage 2 S4 —
        the user, §10.6c / §10.6d: "The first pattern to succeed in realtime will always be the winning pattern").

        The four patterns are read side by side, candle by candle (`status_at`); the first candle on which one of
        them has succeeded decides, and every other pattern of this watch is closed there. Two that succeed on the
        same candle: `PATTERN_ORDER`. So a two-candle pattern that succeeds on idx + 1 wins over a `continuous` that
        would succeed on idx + 2 (until S4 `continuous` won that case: a later candle decided an earlier one).

        Returned: the winner's event — SUCCESS when it won on its own last candle, else CONFIRMED with
        `confirmation_idx` (callers read the candle through `_apply_idx`). The latest win is idx + WATCH_REACH.
        With `end_idx`, candles past it do not exist for this detector: a pattern that would need them has not
        succeeded (`None`), never a candidate to be dropped later. Because the winner is the first success, the
        answer on a frame cut at any candle t = this answer when it wins by t, else `None`."""
        best: Optional[PatternEvent] = None
        best_key: Optional[Tuple[int, int]] = None
        for rank, name in enumerate(PATTERN_ORDER):
            event = getattr(self, name)(idx, direction, break_threshold, do_confirm=False)
            won_idx = self._success_idx(event, int(idx) + WATCH_REACH)
            if won_idx is None:
                continue
            if best_key is None or (won_idx, rank) < best_key:
                best_key = (won_idx, rank)
                best = self._confirm_if_needed(event)
        return best
