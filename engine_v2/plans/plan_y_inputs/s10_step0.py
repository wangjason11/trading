"""PLAN_Y stage 2, S10 step 0 (sec. 10.8.6): a pattern from a LATER candle that succeeds first. Nothing in the engine
changes; this only measures.

Today the scan reads patterns one first candle at a time. At candle i it asks whether a breakout or a pullback that
STARTS on i will complete (looking ahead, up to 5 candles); if one will, at candle a, the candles i+1 .. a-1 are
stepped without any pattern read, the pattern is applied on a, and the scan goes on at a+1. So the candles
i+1 .. a are never first candles: a pattern that starts on one of them is not read - even one that would have
SUCCEEDED before a. The user's rule (sec. 10.6c / 10.6d / 10.8.10): the first pattern to succeed in real time wins,
in every use of the patterns; a tie goes to the earliest first candle; a success closes the others still forming.

What the watch sets already cover (S8 / S9): a reversal is read on every candle; with the trend-side switch ON a
breakout from an ACTIVE range is read on every candle too, frozen steps included. What is left for this count:
  - a PULLBACK picked ahead (with or without a range), and the pullbacks from the candles it skips;
  - a breakout picked ahead with NO range active (the scan's own), and the breakouts / pullbacks from the candles it
    skips; a breakout from a skipped candle while no range is active;
  - with the switch OFF also the breakouts from an active range (today's saved engine) - shown for comparison.

For every pattern the scan picked ahead (first candle i, applied on a > i; the first breakout of a structure has its
own routine and is not read here) and every skipped candle j in i+1 .. a, this reads the pattern from j AS THE WATCH
SETS WOULD: in the state as of j (the state the engine itself had when it stepped j), a breakout in the structure's
direction and - where a pullback may be read - a pullback against it; with a range active the candle must CLOSE beyond
the side's tracker (the range's bound, moved by the wicks of the candles i .. j-1) and is read against that value;
with no range there is no threshold. `status_at`, candles up to k only. Each hidden pattern is then one of:
  EARLIER   it succeeds before a          -> under the rule IT wins: another first candle, an earlier candle
  SAME      it succeeds on a              -> a tie: the earliest first candle wins = today's result
  LATER     it succeeds after a           -> closed by the winner's success = today's result
  FAILS     it never succeeds
Identical findings from repeated runs on the same candles (the probes) are counted once.

    PYTHONIOENCODING=utf-8 PYTHONPATH=. python engine_v2/plans/plan_y_inputs/s10_step0.py all > engine_v2/plans/plan_y_inputs/s10_step0.txt
    PYTHONIOENCODING=utf-8 PYTHONPATH=. python engine_v2/plans/plan_y_inputs/s10_step0.py one WINDOW_DIR SWITCH OUT.json
"""
import contextlib
import io
import json
import os
import pickle
import subprocess
import sys
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
WINDOWS = ("2025-06-01_2025-07-20_s0b", "2025-08-01_2025-09-20_s0b", "2025-10-01_2025-11-15_s0b",
           "2025-11-15_2026-01-20_s8", "2026-02-01_2026-03-20_s0b")      # artifacts/replay/check/<window>/data.pkl
SWITCH = "ENGINE_V2_TREND_WATCH_SETS"


def one(work: Path, out: Path):
    import pandas as pd

    import engine_v2.multitf.data_bridge as db
    import engine_v2.pipeline.orchestrator as orch
    import engine_v2.structure.market_structure as msmod
    from engine_v2.patterns.structure_patterns import FAIL, PATTERN_ORDER, SUCCESS
    from engine_v2.structure.market_structure import MarketState, MarketStructure

    on = bool(msmod.TREND_WATCH_SETS)
    LOG = {}                       # id(ms) -> {"steps": [...], "wins": [...]}
    FOUND, WINNERS, NOTES = {}, {}, Counter()
    orig_best, orig_step = MarketStructure._best_bopb_pattern_at_anchor, MarketStructure._replay_step_no_patterns
    orig_apply, orig_run = MarketStructure._apply_pattern_at_apply_idx, MarketStructure.run

    def snap(ms):
        st = ms.state
        return dict(state=st.state, ra=bool(st.range_active), hi=st.range_hi, lo=st.range_lo)

    def best_spy(self, *, i, breakout_th, pullback_th, D):
        won = orig_best(self, i=i, breakout_th=breakout_th, pullback_th=pullback_th, D=D)
        if won is not None:
            log = LOG.setdefault(id(self), dict(steps=[], wins=[]))
            st = self.state
            log["wins"].append(dict(i=int(i), a=int(won[1]), kind=won[2], ev=won[0], name=won[0].name, pos=len(log["steps"]),
                                    cyc0=bool(self.enforce_cts0_new_extreme and st.cts is None),
                                    bth=breakout_th, pth=pullback_th, at_i=snap(self), pre_apply=None, void=None))
        return won

    def step_spy(self, i, *, freeze_range=False):
        LOG.setdefault(id(self), dict(steps=[], wins=[]))["steps"].append((int(i), bool(freeze_range), snap(self)))
        return orig_step(self, i, freeze_range=freeze_range)

    def apply_spy(self, ev, apply_idx, kind):
        w = next((w for w in reversed(LOG.get(id(self), dict(wins=[]))["wins"]) if w["ev"] is ev), None)
        if w is not None and w["pre_apply"] is None:
            w["pre_apply"] = snap(self)
        out_ = orig_apply(self, ev, apply_idx, kind)
        if w is not None and w["void"] is None:
            w["void"] = bool(out_)
        return out_

    def statuses(ms, first, direction, lock, k):
        return {p: ms._bp.status_at(p, int(first), int(direction), lock, int(k)) for p in PATTERN_ORDER}

    def read(ms, j, direction, lock):
        """The pattern from first candle j against `lock`, candle by candle: ('success', k, name) | ('fail', k, None) |
        ('open', last, None); None when no pattern can start from j."""
        last = min(int(ms._effective_end), int(ms._bp.n_visible) - 1)
        if all(v == FAIL for v in statuses(ms, j, direction, lock, j).values()):
            return None
        for k in range(j, last + 1):
            sk = statuses(ms, j, direction, lock, k)
            won = next((p for p, v in sk.items() if v == SUCCESS), None)
            if won is not None:
                return ("success", k, won)
            if all(v == FAIL for v in sk.values()):
                return ("fail", k, None)
        return ("open", last, None)

    def run_spy(self, *a, **kw):
        res = orig_run(self, *a, **kw)
        log = LOG.pop(id(self), None)
        if not log:
            return res
        d = int(self.struct_direction)
        t = self.df["time"]
        tf = "H1" if (pd.Timestamp(t.iloc[1]) - pd.Timestamp(t.iloc[0])) >= pd.Timedelta(minutes=60) else "M15"
        ts = lambda k: str(pd.Timestamp(t.iloc[int(k)]))[:16]
        beyond = lambda x, y, direction: x > y if direction == 1 else x < y
        wick = lambda k, direction: float(self._h[k]) if direction == 1 else float(self._l[k])
        for w in log["wins"]:
            i, a, kind = w["i"], w["a"], w["kind"]
            wk = (tf, d, ts(i), ts(a), kind, w["name"])
            if w["cyc0"]:
                WINNERS.setdefault(wk, "the first breakout of a structure (its own routine)")
                continue
            if w["pre_apply"] is None:
                WINNERS.setdefault(wk, "picked, not applied: a reversal or a watch's breakout came first inside its skipped candles")
                continue
            if w["void"]:
                WINNERS.setdefault(wk, "picked, void at its apply candle (undone, its candles scanned again)")
                continue
            WINNERS.setdefault(wk, "applied on its first candle" if a == i else
                               f"applied {'1 candle' if a - i == 1 else '2 or more candles'} after its first candle")
            if a == i:
                continue
            # the state as of each skipped candle: the engine's own, when it stepped j frozen (j < a) / applied (j == a)
            steps = {}
            for k, frozen, s in log["steps"][w["pos"]:]:
                if not (frozen and i <= k < a) or k in steps:
                    break
                steps[k] = s
            for j in range(i + 1, a + 1):
                s = w["pre_apply"] if j == a else steps.get(j)
                if s is None:
                    NOTES["a skipped candle with no frozen step logged (not read)"] += 1
                    continue
                pull_ok = s["state"] not in (MarketState.NONE, MarketState.PULLBACK, MarketState.PULLBACK_RANGE)
                for kj, dj, ok in (("breakout", d, True), ("pullback", -d, pull_ok)):
                    if not ok:
                        continue
                    if kj == "breakout" and s["ra"] and on:
                        NOTES["skipped candles whose breakout the trend-side watch set reads (switch on)"] += 1
                        continue
                    lock = None
                    if s["ra"]:
                        bound = float(s["hi"] if dj == 1 else s["lo"])
                        for m in range(i, j):                      # the side's tracker: the bound moved by the wicks so far
                            if beyond(wick(m, dj), bound, dj):
                                bound = wick(m, dj)
                        lock = bound
                        if not beyond(float(self._c[j]), lock, dj):
                            continue                               # no close beyond the tracker: no watch from j
                    r = read(self, j, dj, lock)
                    if r is None:
                        continue
                    when = ("FAILS" if r[0] != "success" else
                            "EARLIER" if r[1] < a else "SAME" if r[1] == a else "LATER")
                    key = wk + (ts(j), kj)
                    FOUND.setdefault(key, dict(
                        tf=tf, when=when, winner_kind=kind, hidden_kind=kj, range=bool(s["ra"]),
                        line=(f"{tf} {d:+d} | picked ahead: {kind} {w['name']} from {ts(i)}, applied {ts(a)} | hidden: {kj} from {ts(j)} "
                              + (f"{r[2]} succeeds {ts(r[1])}" if r[0] == "success" else f"{'fails' if r[0] == 'fail' else 'still open at the data edge'} {ts(r[1])}")
                              + f" [{when}] | state as of it: {s['state'].value}, "
                              + (f"range active, read against {lock:.5f}" if s["ra"] else "no range, no threshold"))))
        return res

    d = pickle.load(open(work / "data.pkl", "rb"))
    h1, m15 = d["h1"], d["m15"]
    h1.attrs["pair"] = d["pair"]

    def cached_m15(pair, lower_tf, start, end, chunk_days=14):
        got = m15.copy()
        got.attrs["pair"] = pair
        return got

    db.fetch_lower_tf_data = cached_m15
    MarketStructure._best_bopb_pattern_at_anchor, MarketStructure._replay_step_no_patterns = best_spy, step_spy
    MarketStructure._apply_pattern_at_apply_idx, MarketStructure.run = apply_spy, run_spy
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            orch.run_pipeline(h1, lower_timeframes=d["lower"], floor_seeds=d["seeds"])
    finally:
        MarketStructure._best_bopb_pattern_at_anchor, MarketStructure._replay_step_no_patterns = orig_best, orig_step
        MarketStructure._apply_pattern_at_apply_idx, MarketStructure.run = orig_apply, orig_run
    json.dump(dict(on=on, winners=[[list(k), v] for k, v in sorted(WINNERS.items())],
                   found=[[list(k), v] for k, v in sorted(FOUND.items())], notes=dict(NOTES)),
              open(out, "w", encoding="utf-8"))
    return 0


def run_all():
    sys.stdout.reconfigure(encoding="utf-8")
    tmp = Path(tempfile.mkdtemp(prefix="s10_step0_"))

    def job(args):
        w, sw = args
        out = tmp / f"{w}_{sw}.json"
        env = dict(os.environ, PYTHONPATH=str(REPO), PYTHONIOENCODING="utf-8", **{SWITCH: sw})
        r = subprocess.run([sys.executable, str(Path(__file__).resolve()), "one", str(REPO / "artifacts" / "replay" / "check" / w), sw, str(out)],
                           env=env, cwd=str(REPO), capture_output=True, text=True, encoding="utf-8", errors="replace")
        if r.returncode != 0:
            raise RuntimeError(f"{w} switch {sw}: {r.stderr[-1500:]}")
        return w, sw, json.load(open(out, encoding="utf-8"))

    with ThreadPoolExecutor(max_workers=5) as ex:
        results = list(ex.map(job, [(w, sw) for sw in "10" for w in WINDOWS]))
    for sw, title in (("1", "THE TREND-SIDE SWITCH ON (the engine after S9)"), ("0", "THE SWITCH OFF (the saved engine) - for comparison")):
        print("=" * 110)
        print(title)
        print("=" * 110)
        total, lines = Counter(), []
        for w, s, r in results:
            if s != sw:
                continue
            t = Counter()
            for (tf, *_), what in r["winners"]:
                t[(tf, "1 patterns the scan picked ahead: " + what)] += 1
            for k, f in r["found"]:
                t[(f["tf"], f"2 hidden {f['hidden_kind']} behind a {f['winner_kind']} picked ahead ({'range active' if f['range'] else 'no range'}): {f['when']}")] += 1
                if f["when"] in ("EARLIER", "SAME"):
                    lines.append((w[:21], f["line"]))
            print(f"window {w[:10]} -> {w[11:21]}")
            for k, v in sorted(t.items()):
                print(f"  {k[0]:3}  {k[1][2:]}: {v}")
            for k, v in sorted(r["notes"].items()):
                print(f"       ({k}: {v})")
            for k, v in t.items():
                total[k[1][2:]] += v
        print("ALL FIVE WINDOWS, H1 + M15")
        for k, v in sorted(total.items()):
            print(f"  {k}: {v}")
        print(f"\nevery hidden pattern that would succeed EARLIER than, or on the SAME candle as, the pattern picked ahead: {len(lines)}")
        for w, line in lines:
            print(f"  [{w}] {line}")
        print()


if __name__ == "__main__":
    if sys.argv[1] == "one":
        assert os.environ.get(SWITCH, "0") == sys.argv[3]
        sys.exit(one(Path(sys.argv[2]), Path(sys.argv[4])))
    run_all()
