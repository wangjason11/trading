"""PLAN_Y §9.5 — the MS lines' predicted vertices at the moments stage 1c is checked on, read from the draft page
(ms_lines_draft.py -> artifacts/replay/ms_lines_draft.html) BEFORE the build; the built viewer must give the same.

Run (repo root), after ms_lines_draft.py:
  python engine_v2/plans/plan_y_inputs/ms_lines_predictions.py > engine_v2/plans/plan_y_inputs/ms_lines_predictions.txt
"""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
page = Path("artifacts/replay/ms_lines_draft.html").read_text(encoding="utf-8")
T = json.JSONDecoder().raw_decode(page[page.index("const T = ") + 10:])[0]
t = lambda s: datetime.fromtimestamp(s, timezone.utc).strftime("%m-%d %H:%M")
print(f"{len(T['ms'])} structures, {sum(len(s['cycles']) for s in T['ms'])} cycles\n")


def path(s, k):
    """The vertices at clock step k: (kind, cycle, M15 candle, price, locked); None before the structure is known."""
    if s["known_k"] > k:
        return None
    K = k if s["end_k"] is None or s["end_k"] > k else s["end_k"]
    out = []
    for c, nxt in zip(s["cycles"], s["cycles"][1:] + [None]):
        if c["bos"][0] > K:
            break
        out.append(("BOS", c["c"], t(c["bos"][2]), c["bos"][3], True))
        lock = c["conf"] is not None and c["conf"][0] <= K
        u = c["conf"] if lock else [a for a in c["cts"] if a[0] <= K][-1]
        out.append(("CTS", c["c"], t(u[2]), u[3], lock))
        if lock and not (nxt and nxt["bos"][0] <= K):
            a = [a for a in c["cand"] if a[0] <= K][-1]
            out.append(("pb", c["c"], t(a[2]), a[3], False))
    return out, s["end_k"] is not None and s["end_k"] <= k     # ended: frozen at its end, the never-locked piece kept


def shade(a, b):
    return "full" if a[0] == "BOS" or (a[4] and b[4]) else "light"


print("A live structure adds one more vertex: the close of the current candle (light), unless its newest vertex is on the\n"
      "view's current candle. An ended one adds none. '->' = the shade of the segment to the next vertex.\n")
for owner, ks in (("M15 sub 2", (2828, 2829)), ("M15 sub 3", (2828, 2829, 2843, 2844, 2932, 2991, 2992)),
                  ("H1 s0", (2607, 2611, 3610, 3611)), ("H1 s1", (3610, 3611))):
    s = next(x for x in T["ms"] if x["owner"] == owner)
    for k in ks:
        r = path(s, k)
        clock = datetime.fromtimestamp(T["m15"][k][0] + 900, timezone.utc).strftime("%Y-%m-%d %H:%M")
        print(f"{owner} at k {k} (clock {clock})" + (": not known yet" if r is None else " - ended" if r[1] else ""))
        vs = r[0] if r else []
        for i, v in enumerate(vs):
            to = f"  -> {shade(v, vs[i + 1])}" if i + 1 < len(vs) else ""
            print(f"    {v[0]:<3} c{v[1]}  {v[2]}  {v[3]:.5f}  {'locked' if v[4] else 'unlocked':<8}{to}".rstrip())
