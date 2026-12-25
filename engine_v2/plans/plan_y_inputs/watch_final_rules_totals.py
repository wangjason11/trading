"""Sums the tallies of `watch_final_rules.py` over several windows' outputs (PLAN_Y sec. 10.6d / 10.6e).

    python engine_v2/plans/plan_y_inputs/watch_final_rules_totals.py OUT_1.txt OUT_2.txt ...
Counts are added; the lines that are a maximum ("most ...", "longest ...") keep the largest value.
"""
import re
import sys
from collections import OrderedDict

sys.stdout.reconfigure(encoding="utf-8")
tot, order = {}, []
for path in sys.argv[1:]:
    part, block, sub = None, None, None
    for line in open(path, encoding="utf-8"):
        line = line.rstrip("\n")
        if re.match(r"^[ABC]  ", line):
            part, block = line[0], None
            continue
        m = re.match(r"^  == (.*)$", line)
        if m:
            block, sub = m.group(1), None
            continue
        if block is None or not line.startswith("    ") or line.lstrip().startswith("["):
            continue
        m = re.match(r"^(\s+)(.*): (\d+)( detections differ)?$", line)
        if not m:
            continue
        deep = len(m.group(1)) > 4
        name = m.group(2) + (m.group(4) or "")
        if not deep:
            sub = name
        key = (part, block, sub if deep else name, name if deep else "")
        if key not in tot:
            tot[key] = 0
            order.append(key)
        v = int(m.group(3))
        tot[key] = max(tot[key], v) if name.startswith(("most ", "longest ")) else tot[key] + v
print(f"TOTALS over {len(sys.argv) - 1} windows")
blocks = list(OrderedDict.fromkeys((k[0], k[1]) for k in order))
tops = list(OrderedDict.fromkeys((k[0], k[1], k[2]) for k in order))
seen = None
for part, block, top, deep in sorted(order, key=lambda k: (blocks.index(k[:2]), tops.index(k[:3]), k[3] != "", order.index(k))):
    if (part, block) != seen:
        seen = (part, block)
        print(f"\n{part}  == {block}")
    print(f"    {top}: {tot[(part, block, top, deep)]}" if not deep else f"        {deep}: {tot[(part, block, top, deep)]}")
