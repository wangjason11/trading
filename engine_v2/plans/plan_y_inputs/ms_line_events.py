"""PLAN_Y §8.2 — the facts behind the user's MS-line spec (2026-12-23): where the viewer's event dots sit (the MOMENT vs
the anchor), and what the engine logs between a CTS confirmation and the next BOS (the user's "pb" candidates).

Reads the S_X1 save's H1 structure events + the H1 frame. Run (repo root):
  PYTHONPATH=. python engine_v2/plans/plan_y_inputs/ms_line_events.py > engine_v2/plans/plan_y_inputs/ms_line_events.txt
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path

import pandas as pd

S = Path("artifacts/commits/week9-entries-decisions/20261028_195331_ebbf223")
PRE = "NZD_USD_H1_2025-11-15_2026-01-20"
EV = S / f"{PRE}_sd-1_eps0p0001_rk2-5_structure_events.csv"
H1 = S / f"{PRE}_final.csv"
SHOW = ("CTS_ESTABLISHED", "CTS_UPDATED", "CTS_CONFIRMED", "BOS_CONFIRMED", "STATE_CHANGED", "REVERSAL_CANDIDATE")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    h1 = pd.read_csv(H1)
    tcol = next(c for c in h1.columns if c.lower() in ("time", "timestamp", "datetime"))
    hi, lo = "h", "l"
    ev = pd.read_csv(EV)
    ev["m"] = ev["meta"].map(ast.literal_eval)
    t = lambda i: str(h1[tcol].iloc[int(i)])[:16] if i is not None and i == i else "-"
    print(f"H1 frame: {len(h1)} candles ({t(0)} .. {t(len(h1) - 1)}); events {EV.name}\n")
    print("A. Where the viewer's dots sit: an event dot is drawn at ev.idx (= the MOMENT, PLAN_E) at ev.price; the anchor "
          "is meta cts_anchor_idx / bos_anchor_idx")
    print(f"   {'event':<16} {'sid.c':<5} {'moment (dot)':<17} {'anchor':<17} {'price':>8}  {'anchor H / L':<17} same candle?")
    for r in ev[ev["type"].isin(["CTS_ESTABLISHED", "CTS_CONFIRMED", "BOS_CONFIRMED"])].itertuples():
        m = r.m
        a = m.get("cts_anchor_idx", m.get("bos_anchor_idx"))
        print(f"   {r.type:<16} {m['structure_id']}.{m.get('cycle_id')!s:<3} {t(r.idx):<17} {t(a):<17} {r.price:>8.5f}  "
              f"{h1[hi].iloc[int(a)]:.5f} / {h1[lo].iloc[int(a)]:.5f}  {'yes' if int(a) == int(r.idx) else 'no'}")
    print("\nB. Structure 0's events in order (what is logged between a CTS confirmation and the next BOS — the user's "
          "'pb' candidates)")
    sub = ev[(ev["type"].isin(SHOW)) & (ev["m"].map(lambda m: m.get("structure_id")) == 0)].sort_values("idx", kind="stable")
    for r in sub.itertuples():
        m = r.m
        extra = (f"to={m.get('to')} from={m.get('from')}" if r.type == "STATE_CHANGED"
                 else f"anchor {t(m.get('cts_anchor_idx', m.get('bos_anchor_idx')))}"
                 if r.type in ("CTS_ESTABLISHED", "CTS_CONFIRMED", "BOS_CONFIRMED") else "")
        print(f"   {t(r.idx):<17} c{m.get('cycle_id')!s:<3} {r.type:<20} {r.price:>8.5f}  {extra}")


if __name__ == "__main__":
    main()
