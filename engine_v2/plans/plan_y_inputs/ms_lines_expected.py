"""PLAN_Y §9.7 — the market-structure lines computed a second way, to check the viewer page against (used by
`e2e_ms_lines_check.mjs`). Brute force and AS OF each clock step: for a step k only the events whose moment is known by k
and the candles closed by k are read, straight from the save's CSVs — nothing of `export_tape.ms_line` is used, so a
shared mistake or a look-ahead in it shows as a difference.

Run (repo root): PYTHONPATH=. python engine_v2/plans/plan_y_inputs/ms_lines_expected.py <out.json>
-> [{owner, k, view, ended, v: [[kind, cycle, bar time, price, locked]], full: [segment is full]}] for every structure at
every step where anything of it changes, the step before, and a sweep of steps between; both views.
"""
import ast
import json
import sys
from pathlib import Path

import pandas as pd

from engine_v2.structure import event_fields as ef

S = Path("artifacts/commits/week9-entries-decisions/20261028_195331_ebbf223")
P = S / "NZD_USD_H1_2025-11-15_2026-01-20_sd-1_eps0p0001_rk2-5"
h1 = pd.read_csv(S / "NZD_USD_H1_2025-11-15_2026-01-20_raw.csv")
m15 = pd.read_csv("engine_v2/plans/thesis_oq_inputs/m15_candles_S_X1.csv")
sec = lambda f: [int(pd.Timestamp(t).timestamp()) for t in f["time"]]
TH, TM = sec(h1), sec(m15)
HI = {t: i for i, t in enumerate(TH)}
hour = [HI[t - t % 3600] for t in TM]                    # each M15 candle's H1 candle
members = {}
for i, j in enumerate(hour):
    members.setdefault(j, []).append(i)
frames = {"H1": h1, "M15": m15}
px = {tf: {c: f[c].tolist() for c in "hlc"} for tf, f in frames.items()}


class Ev:
    def __init__(self, r):
        self.idx, self.type, self.price, self.meta = int(r.idx), r.type, r.price, ast.literal_eval(r.meta)


def load(csv):
    return [Ev(r) for r in pd.read_csv(csv).itertuples()]


structures = []                                          # (owner, layer, events, known step, end step)
H = load(f"{P}_structure_events.csv")
close_k = lambda j: members[j][-1]                       # an H1 candle is known when its last M15 candle closes
zones = [ast.literal_eval(m) for m in pd.read_csv(f"{P}_kl_zones.csv")["meta"]]
for sid in sorted({z["structure_id"] for z in zones}):
    evs = [e for e in H if e.meta.get("structure_id") == sid]
    rev = [e.idx for e in evs if e.type == "STATE_CHANGED" and e.meta["to"] == "reversal"]
    structures.append((f"H1 s{sid}", "H1", evs, close_k(min(z["confirmed_idx"] for z in zones if z["structure_id"] == sid)),
                       close_k(rev[0]) if rev else None))
done = set()
for lens in ("confluence", "counter"):
    E = load(f"{P}_M15_{lens}_structure_events.csv")
    for r in pd.read_csv(f"{P}_M15_{lens}_subs.csv").itertuples():
        if r.sub_id not in done:
            done.add(r.sub_id)
            structures.append((f"M15 sub {r.sub_id}", "M15", [e for e in E if e.meta["sub_id"] == r.sub_id], int(r.start_idx),
                               None if pd.isna(r.end_idx) else int(r.end_idx)))


def bar_time(layer, i, high, view):
    if layer == view:
        return (TH if view == "H1" else TM)[i]
    if view == "H1":
        return TH[hour[i]]
    side = px["M15"]["h" if high else "l"]                # the hour's M15 candle at the hour's extreme, the last on a tie
    want = max(side[j] for j in members[i]) if high else min(side[j] for j in members[i])
    return TM[[j for j in members[i] if side[j] == want][-1]]


def line(owner, layer, evs, known, end, k, view):
    if k < known:
        return None
    ended = end is not None and end <= k
    K = end if ended else k
    kk = (lambda i: close_k(i)) if layer == "H1" else (lambda i: i)
    up = evs[0].meta["struct_direction"] == 1
    past = [e for e in evs if e.type in ("BOS_CONFIRMED", "CTS_ESTABLISHED", "CTS_UPDATED", "CTS_CONFIRMED")
            and kk(ef.event_moment(e)) <= K]
    v = []
    for c in sorted({e.meta["cycle_id"] for e in past if e.type == "BOS_CONFIRMED"}):
        of = lambda *types: [e for e in past if e.meta["cycle_id"] == c and e.type in types]
        bos, conf = of("BOS_CONFIRMED")[0], of("CTS_CONFIRMED")
        v.append(["BOS", c, bar_time(layer, ef.bos_anchor_idx(bos), not up, view), bos.price, True])
        cts = conf[0] if conf else max(of("CTS_ESTABLISHED", "CTS_UPDATED"), key=ef.event_moment)
        v.append(["CTS", c, bar_time(layer, ef.cts_anchor_idx(cts), up, view), cts.price, bool(conf)])
        if conf and not any(e.type == "BOS_CONFIRMED" and e.meta["cycle_id"] == c + 1 for e in past):
            side, i = px[layer]["l" if up else "h"], conf[0].idx
            closed = [j for j in range(i, len(side)) if (layer == "M15" and j <= K) or (layer == "H1" and j in members and close_k(j) <= K)]
            ext = (min if up else max)(side[j] for j in closed)
            at = next(j for j in closed if side[j] == ext)
            v.append(["pb", c, bar_time(layer, at, not up, view), ext, False])
    now = TH[hour[k]] if view == "H1" else TM[k]
    if v and not ended and v[-1][2] != now:
        v.append(["now", None, now, px["M15"]["c"][k], False])
    full = [a[0] == "BOS" or (a[4] and b[4]) for a, b in zip(v, v[1:])]
    return dict(owner=owner, k=k, view=view, ended=ended, v=v, full=full)


if __name__ == "__main__":
    out, N = [], len(TM)
    for owner, layer, evs, known, end in structures:
        kk = close_k if layer == "H1" else (lambda i: i)
        steps = {known - 1, known, N - 1} | set(range(known, N, 97))
        for e in evs:
            if e.type in ("BOS_CONFIRMED", "CTS_ESTABLISHED", "CTS_UPDATED", "CTS_CONFIRMED"):
                steps |= {kk(ef.event_moment(e)) + d for d in (-1, 0, 1)}
        if end is not None:
            steps |= {end - 1, end, end + 1}
        for k in sorted(s for s in steps if 0 <= s < N):
            for view in ("M15", "H1"):
                out.append(line(owner, layer, evs, known, end, k, view) or dict(owner=owner, k=k, view=view, v=None))
    Path(sys.argv[1]).write_text(json.dumps(out), encoding="utf-8")
    print(f"{len(out)} lines of {len(structures)} structures, {sum(o['v'] is not None for o in out)} known at their step")
