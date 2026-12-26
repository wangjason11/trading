"""The EQUIVALENT mutant of PLAN_Y stage 2 S4 (2026-12-25) - expected to SURVIVE the full suite; run anyway (run 1 of
`mutants_s4.py`: survived, only the control's failures).

`_confirm_if_needed` hands `_success_idx` the watch's last candle, first + WATCH_REACH; `_success_idx` bounds a waiting
pattern's confirming candle by `min(last, first + WATCH_REACH)` itself, so a LATER `last` changes nothing.

    python engine_v2/plans/plan_e_inputs/review_scripts/mutant_runner.py \
        engine_v2/plans/plan_y_inputs/mutants_s4_equivalent.py
"""
SP = "engine_v2/patterns/structure_patterns.py"

MUT = [
    ("confirm_reach_from_the_last_candle", SP,
     "        conf_idx = self._success_idx(event, int(event.start_idx) + WATCH_REACH)\n",
     "        conf_idx = self._success_idx(event, int(event.end_idx) + WATCH_REACH)\n"),
]
