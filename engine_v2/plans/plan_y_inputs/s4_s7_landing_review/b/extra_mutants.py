"""Reviewer B, a second batch: the two-candle patterns' confirmation threshold; the tie key of the first-breakout routine."""
SP = "engine_v2/patterns/structure_patterns.py"
CT = "        return max(c0.h, c1.h) if direction == 1 else min(c0.l, c1.l)\n"
MUT = [
    ("B100_two_candle_threshold_without_second_candle", SP, CT, "        return c0.h if direction == 1 else c0.l\n"),
    ("B101_two_candle_threshold_without_first_candle", SP, CT, "        return c1.h if direction == 1 else c1.l\n"),
    ("B102_two_candle_threshold_down_is_the_higher_low", SP, CT, "        return max(c0.h, c1.h) if direction == 1 else max(c0.l, c1.l)\n"),
    ("B103_two_candle_threshold_up_is_the_lower_high", SP, CT, "        return min(c0.h, c1.h) if direction == 1 else min(c0.l, c1.l)\n"),
]
