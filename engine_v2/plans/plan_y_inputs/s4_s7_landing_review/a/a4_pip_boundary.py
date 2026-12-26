"""Reviewer A, check 1 (continuous shape 2, condition 2: "the second candle closes within 1.5 pips (0.00015) of the
first candle's extreme"): at EXACTLY 1.5 pips (15 ticks of a 5-decimal price) the test `abs(c1.c - c0.h) <= 0.00015`
is decided by float rounding, not by the rule."""
import sys
sys.stdout.reconfigure(encoding="utf-8")
yes = no = 0
ex_yes = ex_no = None
for ticks in range(55000, 62000):                 # every 5-decimal price 0.55000 .. 0.61999 as c0's high
    h = round(ticks * 1e-5, 5)
    for sign in (1, -1):
        c = round((ticks + sign * 15) * 1e-5, 5)  # a close exactly 15 ticks = 1.5 pips away
        if abs(float(c) - float(h)) <= 0.00015:
            yes += 1; ex_yes = ex_yes or (h, c)
        else:
            no += 1; ex_no = ex_no or (h, c, abs(c - h))
print(f"closes exactly 1.5 pips from the first candle's extreme, 0.55000..0.61999: within = {yes}, NOT within = {no}")
print(f"  example within: high {ex_yes[0]} close {ex_yes[1]};  example not within: high {ex_no[0]} close {ex_no[1]} "
      f"(abs diff {ex_no[2]!r})")
