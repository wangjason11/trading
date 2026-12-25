"""PLAN_Y stage 2, the user's question on a POI pick that stops being the pick (sec. 10.8.10 item 6): can a candle
that was replaced, or dropped with nothing replacing it, be picked AGAIN - and can an IC candidate that stops
qualifying qualify again? Is there a class that never comes back?

On cached windows (no fetch), the run's own as-of asks (`poi_zones._pick_asks`: the selection at every moment a fib
record changed and the candle after it, on the candles up to it). For every cycle, every candle the selection
checked is followed through the asks:

  pick        the selection's IC
  candidate   passes every IC condition, not the pick
  fails       a row with a failing condition: gap (condition 3, the immediate unfilled imbalance), ref (condition 2,
              the IC reference), band (condition 4, the touch of the band in play)
  no row      not in the fib's BOS -> CTS window any more
  record off  the cycle's fib record does not pass the record gate (no selection at all)

    PYTHONIOENCODING=utf-8 PYTHONPATH=. python -W ignore engine_v2/plans/plan_y_inputs/s3_pick_returns.py WORK...
"""
import contextlib
import io
import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path

import engine_v2.multitf.data_bridge as db
import engine_v2.pipeline.orchestrator as orch
import engine_v2.replay_viewer.check_tape as ct
import engine_v2.zones.poi_zones as pz

sys.stdout.reconfigure(encoding="utf-8")
TOTAL = dict(pick_loss=Counter(), pick_back=Counter(), cand_loss=Counter(), cand_back=Counter(), cand_picked=Counter(),
             cycles=0, asks=0, tracked=0, replaced=0, dropped=0)


def _state(sel, c):
    """(state, why) of candle c in one ask's selection."""
    if sel is None:
        return "record off", "record off"
    row = next((x for x in sel.checks if int(x.ic_idx) == c), None)
    if row is None:
        return "no row", "out of the fib's window"
    if sel.pick is not None and int(sel.pick.ic_idx) == c:
        return "pick", ""
    if row.is_ic_candidate:
        return "candidate", "another candle is preferred" if sel.pick is not None else "a candidate, no IC (all pinbars)"
    why = []
    if row.immediate_imbalance_first_c2_idx is None:
        why.append("gap")
    if row.ic_ref_reason is not None:
        why.append("ref")
    if not row.touches_zone:
        why.append(f"band {sel.ic_zone_band}")
    return "fails", " + ".join(why)


def _kind(why):
    """The reason without the band's name, for the totals."""
    return " + ".join("band" if w.startswith("band") else w for w in why.split(" + "))


def census(df, asks_by_cycle, name):
    times = [str(t)[:16] for t in df["time"]]
    for key, asks in sorted(asks_by_cycle.items()):
        TOTAL["cycles"] += 1
        TOTAL["asks"] += len(asks)
        candles = sorted({int(x.ic_idx) for _t, _ic, _fs, sel in asks if sel is not None for x in sel.checks})
        for c in candles:
            seq = [(int(t), *_state(sel, c)) for t, _ic, _fs, sel in asks]
            if not any(s in ("pick", "candidate") for _t, s, _w in seq):
                continue
            TOTAL["tracked"] += 1
            for j in range(1, len(seq)):
                (t0, s0, _w0), (t1, s1, w1) = seq[j - 1], seq[j]
                later = [s for _t, s, _w in seq[j + 1:]]
                if s0 == "pick" and s1 != "pick":
                    kind = _kind(w1)
                    TOTAL["pick_loss"][kind] += 1
                    back = next((t for t, s, _w in seq[j + 1:] if s == "pick"), None)
                    if back is not None:
                        TOTAL["pick_back"][kind] += 1
                    now = asks[j][1]
                    TOTAL["replaced" if now is not None else "dropped"] += 1
                    print(f"   PICK LOST  {name} cycle {key[1]}: candle {c} ({times[c]}) the pick until {t1} "
                          f"({times[t1]}): {w1}; the pick now: "
                          f"{'none' if now is None else f'{now} ({times[now]})'}; picked again: "
                          f"{'never' if back is None else f'at {back} ({times[back]})'}; a candidate again later: "
                          f"{'yes' if 'candidate' in later or 'pick' in later else 'no'}")
                if s0 in ("pick", "candidate") and s1 not in ("pick", "candidate"):
                    kind = _kind(w1)
                    TOTAL["cand_loss"][kind] += 1
                    back = next(((t, s) for t, s, _w in seq[j + 1:] if s in ("pick", "candidate")), None)
                    if back is not None:
                        TOTAL["cand_back"][kind] += 1
                        TOTAL["cand_picked"][kind] += "pick" in later
                        band = {int(t): (sel.ic_zone_band, fs.bos_idx, fs.cts_idx) for t, _ic, fs, sel in asks if sel is not None}
                        print(f"   BACK       {name} cycle {key[1]}: candle {c} ({times[c]}) stopped qualifying at {t1} "
                              f"({times[t1]}): {w1}, fib {band[t1][1]}..{band[t1][2]}; qualifies again at {back[0]} "
                              f"({times[back[0]]}) as {back[1]}, band in play {band[back[0]][0]}, fib "
                              f"{band[back[0]][1]}..{band[back[0]][2]}; the pick then: {asks[[int(a[0]) for a in asks].index(back[0])][1]}")


def run(work: Path):
    d = pickle.load(open(work / "data.pkl", "rb"))
    h1, m15 = d["h1"], d["m15"]
    h1.attrs["pair"] = d["pair"]

    def cached(pair, tf, s, e, chunk_days=14):
        out = m15.copy()
        out.attrs["pair"] = pair
        return out

    db.fetch_lower_tf_data = cached
    assert ct.hand_over_pick(work, "base", h1)
    real = pz._pick_asks
    seen = set()
    print(f"== {work.name}")

    def spy(df, tracker, config, est, life):
        out = real(df, tracker, config, est, life)
        tf = df.attrs.get("timeframe", "?")
        ident = (tf, str(df["time"].iloc[0]), len(df))
        if ident not in seen:
            seen.add(ident)
            census(df, out, f"{tf} frame from {str(df['time'].iloc[0])[:16]}")
        return out

    pz._pick_asks = spy
    buf = io.StringIO()
    out_stream = sys.stdout
    try:
        with contextlib.redirect_stdout(buf):
            sys.stdout = buf
            orch.run_pipeline(h1, lower_timeframes=d["lower"], floor_seeds=d["seeds"])
    finally:
        sys.stdout = out_stream
        pz._pick_asks = real
    for line in buf.getvalue().splitlines():
        if line.startswith("   PICK LOST") or line.startswith("   BACK"):
            print(line)


if __name__ == "__main__":
    for w in sys.argv[1:]:
        run(Path(w))
    print(f"\n== TOTAL, {len(sys.argv) - 1} windows: {TOTAL['cycles']} cycles with asks, {TOTAL['asks']} asks, "
          f"{TOTAL['tracked']} candles that were an IC candidate at some ask")
    print(f"a PICK that stopped being the pick ({TOTAL['replaced']} replaced by another candle, {TOTAL['dropped']} with "
          f"no pick after it; as asked - a pick replaced before its cycle went live has no record), by what the candle "
          f"was on the next ask -> picked again later")
    for k, n in TOTAL["pick_loss"].most_common():
        print(f"   {n:>4}  {k:<40} picked again: {TOTAL['pick_back'][k]}")
    print("an IC CANDIDATE (the pick included) that stopped qualifying, by the reason -> qualifies again later "
          "(-> of those, picked later)")
    for k, n in TOTAL["cand_loss"].most_common():
        print(f"   {n:>4}  {k:<40} qualifies again: {TOTAL['cand_back'][k]}  (picked later: {TOTAL['cand_picked'][k]})")
