"""PLAN_Y stage 2, S9 step 0: the five windows' totals of `s9_step0.txt` (every count line summed per timeframe).

    PYTHONIOENCODING=utf-8 python engine_v2/plans/plan_y_inputs/s9_step0_totals.py > engine_v2/plans/plan_y_inputs/s9_step0_totals.txt
"""
import re
import sys
from collections import Counter
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
t, order, windows, side = Counter(), [], [], "trend"
for line in (Path(__file__).parent / "s9_step0.txt").read_text(encoding="utf-8").splitlines():
    if line.startswith("window "):
        windows.append(line[7:])
    m = re.match(r"  (H1|M15)  (.+): (\d+)$", line)
    if m:
        name = m.group(2)
        if name.startswith("trend-side watch sets"):
            side = "trend"
        elif name.startswith("pullback side:"):
            side = "pullback"
        if side == "pullback" and name.strip().startswith("decided ") and "candle(s)" in name:
            name = name.replace("decided ", "pullback side, decided ")          # the same words as the trend side's lines
        key = (m.group(1), name)
        if key not in t:
            order.append(key)
        t[key] += int(m.group(3))
print(f"five windows: {'; '.join(windows)}")
for tf in ("H1", "M15"):
    first_pull = next(n for n, o in enumerate(order) if o[0] == tf and o[1].startswith("pullback side:"))
    is_n = lambda k: "candle(s) after the first" in k[1]
    pull = lambda k: order.index(k) >= first_pull and not (is_n(k) and "pullback side," not in k[1])
    for key in sorted((k for k in order if k[0] == tf), key=lambda k: (pull(k), is_n(k), k[1].strip() if is_n(k) else order.index(k))):
        print(f"  {tf}  {key[1]}: {t[key]}")
tot = lambda s: sum(v for (tf, k), v in t.items() if k.strip() == s)
print()
print(f"both timeframes: {tot('trend-side watch sets (a close beyond the edge, a pattern still possible)')} sets; "
      f"success {tot('decided by the rule: success')}, fail {tot('decided by the rule: fail')}, "
      f"open at a run's last candle {tot(chr(100) + 'ecided by the rule: open at the run' + chr(39) + 's last candle')}; "
      f"today's run DIFFERS on the outcome: {sum(v for (tf, k), v in t.items() if 'DIFFERS' in k)}; "
      f"failed sets ending on another edge: {tot('failed sets that end on another edge than today' + chr(39) + 's')}; "
      f"candles on which the edge differs: {tot('candles on which today' + chr(39) + 's edge differs from the rule' + chr(39) + 's (all sets)')}, "
      f"on a drawn CTS zone edge {tot('of them: candles on which it differs')}; "
      f"sets with 2 or more watches {tot('with 2 or more watches')}")
