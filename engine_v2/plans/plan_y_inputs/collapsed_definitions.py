"""PLAN_Y §8.1 item 1c-2 — where "collapsed" differs between the charts' rule and the user's (2026-12-23).

The charts (`charting/_zone_render.is_collapsed_cycle_zone`): a KL zone confirmed and ended on one candle (status
"inactive", clamped confirmed_idx >= end_idx) + the POIs of that cycle (`collapsed_cycles`); any other never-active
zone is drawn as an outline. The user (PLAN_Y §8.1): "a zone where the entirety of the zone is not shaded (or in other
words zone was never active)" -> a zone that ENDED without ever being active (classified at its end: no look-ahead).

Since stage 1c (2026-12-24) collapsed zones are ON the tape, flagged: this script read the stage-1b tape, its .txt is the
record of that decision and no longer reproduces.

Run (repo root):  PYTHONPATH=. python engine_v2/plans/plan_y_inputs/collapsed_definitions.py > engine_v2/plans/plan_y_inputs/collapsed_definitions.txt
"""
from __future__ import annotations

import sys

from engine_v2.replay_viewer import scenario as sc
from engine_v2.replay_viewer.casebook import ROOT
from engine_v2.replay_viewer.export_tape import build_tape
from engine_v2.replay_viewer.serve import DEFAULT_REPLAY_TAPE


def was_active(z: dict) -> bool:
    return any(b is None or b > a for a, b in z["active"])


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    save, m15 = sc.tape_paths(dict(tape=DEFAULT_REPLAY_TAPE), ROOT)
    tape = build_tape(save, m15, None)
    ix = sc.TapeIndex(tape)
    zones = [e for e in tape["elements"] if e["type"] == "zone"]
    skipped = tape["meta"]["skipped"]
    collapsed_kl = [s for s in skipped if "confirmed and ended on one candle" in s]
    never_conf = [s for s in skipped if "never confirmed" in s]
    collapsed_cycles = {s.split(" (")[0].rsplit(" ", 1)[0] for s in collapsed_kl if " BOS (" in s}

    print(f"S_X1 tape: {len(zones)} zones drawn by the viewer; {len(skipped)} left out\n")
    print(f"A. The charts' collapsed KL zones (confirmed and ended on one candle) — left out by the viewer too: {len(collapsed_kl)}")
    for s in collapsed_kl:
        print("   ", s)
    print(f"\nB. POIs never confirmed — left out by both (never known): {len(never_conf)}")
    for s in never_conf:
        print("   ", s)

    poi_of_collapsed = [z for z in zones if z["kind"] == "POI" and z["owner"] in collapsed_cycles]
    print(f"\nC. POIs of a collapsed cycle that the viewer DRAWS (the charts hide them): {len(poi_of_collapsed)}")
    for z in poi_of_collapsed:
        print(f"    {z['label']}: known {ix.clock(z['known_k'])}, ended {ix.clock(z['end_k']) if z['end_k'] is not None else '-'}"
              f", active {'yes' if was_active(z) else 'never'}")

    ended_never = [z for z in zones if z["end_k"] is not None and not was_active(z)]
    print(f"\nD. Zones that ENDED without ever being active — the user's definition adds these "
          f"(the charts draw them as an outline): {len(ended_never)}")
    print(f"    {'zone':<24} {'kind':<4} {'known':<17} {'ended':<17} {'live for':>9}  end reason")
    for z in sorted(ended_never, key=lambda z: z["known_k"]):
        live = z["end_k"] - z["known_k"]
        print(f"    {z['label']:<24} {z['kind']:<4} {ix.clock(z['known_k']):<17} {ix.clock(z['end_k']):<17} "
              f"{live * 15 / 60:>7.2f} h  {z.get('end_reason')}")

    live_never = [z for z in zones if z["end_k"] is None and not was_active(z)]
    print(f"\nE. Zones still live at the window's end, never active yet — not collapsed under either rule "
          f"(not ended), drawn as an outline: {len(live_never)}")
    for z in live_never:
        print(f"    {z['label']}: known {ix.clock(z['known_k'])}")

    by_kind = {}
    for z in ended_never:
        by_kind[z["kind"]] = by_kind.get(z["kind"], 0) + 1
    print(f"\nD by kind: {by_kind}; of {sum(1 for z in zones if z['end_k'] is not None)} zones that ended on the tape")


if __name__ == "__main__":
    main()
