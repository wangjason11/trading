"""PLAN_Y stage 2 S4, the open point the user closed 2026-12-26: a structure's first breakout where the winner is not
its own first candle's watch result (`s4_first_success.txt`: 2 of 86 on five windows).

For every such first-breakout answer of a window it prints the whole stretch from the structure's start, every valid
pattern on the way with whether its extreme is a strict new extreme, the routine's answer (as built: the
new-extreme condition is tested per pattern) and the answer under the reading NOT taken ("one winner per first
candle": each first candle gives only its watch's winner, which then needs the new extreme).

    PYTHONPATH=. PYTHONIOENCODING=utf-8 python engine_v2/plans/plan_y_inputs/s4_first_breakout_case.py WORK_DIR

WORK_DIR = a `replay_viewer.check_tape` work dir (it holds `data.pkl`), e.g.
`artifacts/replay/check/2025-10-01_2025-11-15_s0b`. Output of that window: `s4_first_breakout_case.txt`.
"""
import contextlib
import io
import pickle
import sys
from pathlib import Path

import engine_v2.multitf.data_bridge as db
import engine_v2.pipeline.orchestrator as orch
import engine_v2.replay_viewer.check_tape as ct
import engine_v2.structure.true_first_breakout as tfb
import engine_v2.structure.unified_probe as up
from engine_v2.common.types import PatternStatus as PS
from engine_v2.patterns.structure_patterns import PATTERN_ORDER, pattern_extreme

sys.stdout.reconfigure(encoding="utf-8")
ROUTINE = tfb.find_true_first_breakout
COLS = ["time", "o", "h", "l", "c", "candle_type", "direction", "vol_dir"]


def short(ev):
    return None if ev is None else (ev.name, int(ev.start_idx), int(tfb._apply_idx(ev)))


def one_winner_per_first_candle(bp, current_start, upper_idx, direction, bos0_inner, highs, lows):
    """The reading NOT taken: a first candle gives only its watch's winner; that winner needs the new extreme."""
    hi = min(int(upper_idx), len(bp.df) - 1)
    best = None
    for idx in range(int(current_start), hi + 1):
        win = bp.detect_best_for_anchor(idx, direction, bos0_inner)
        if win is None or win.status not in (PS.SUCCESS, PS.CONFIRMED):
            continue
        est = tfb._apply_idx(win)
        if est is None or int(est) > hi:
            continue
        ext = pattern_extreme(highs, lows, win, direction)
        if ext is None or not tfb._is_strict_new_extreme(bp.df, int(current_start), ext[0], ext[1], direction):
            continue
        key = (int(est), idx)
        if best is None or key < best[0]:
            best = (key, win, ext)
    return best


def main(work: Path):
    d = pickle.load(open(work / "data.pkl", "rb"))
    h1, m15 = d["h1"], d["m15"]
    h1.attrs["pair"] = d["pair"]

    def cached(pair, tf, s, e, chunk_days=14):
        o = m15.copy()
        o.attrs["pair"] = pair
        return o

    db.fetch_lower_tf_data = cached
    assert ct.hand_over_pick(work, "base", h1)
    seen, blocks = set(), []

    def hook(bp, current_start, upper_idx, direction, bos0_inner):
        res = ROUTINE(bp, current_start, upper_idx, direction, bos0_inner)
        if res is None:
            return res
        df = bp.df
        key = (df.attrs.get("timeframe"), str(df["time"].iloc[0])[:16], len(df), int(current_start), int(upper_idx), int(direction))
        watch = bp.detect_best_for_anchor(res.pattern_anchor_idx, direction, bos0_inner)
        if key in seen or short(watch) == short(res.pattern):
            return res
        seen.add(key)
        highs, lows = df["h"].to_numpy(dtype=float), df["l"].to_numpy(dtype=float)
        t = lambda i: str(df["time"].iloc[int(i)])[:16]   # noqa: E731
        a, side = res.pattern_anchor_idx, ("low" if direction == -1 else "high")
        out = [f"== frame {key[0]} from {key[1]} ({key[2]} candles); structure start {current_start} ({t(current_start)}), "
               f"direction {direction:+d}, the first breakout's threshold (BOS 0 inner) {bos0_inner}"]
        prior = lows[current_start:a] if direction == -1 else highs[current_start:a]
        at = current_start + int(prior.argmin() if direction == -1 else prior.argmax())
        out.append(f"   the {side} to beat when the winner's first candle {a} ({t(a)}) opens: {prior[at - current_start]} "
                   f"on candle {at} ({t(at)})")
        out.append("   every valid pattern from the start to the winner's first candle (threshold = the BOS 0 inner):")
        for idx in range(int(current_start), a + 1):
            for name in PATTERN_ORDER:
                pat = getattr(bp, name)(idx, direction, bos0_inner, do_confirm=True)
                if pat is None or pat.status not in (PS.SUCCESS, PS.CONFIRMED):
                    continue
                ext = pattern_extreme(highs, lows, pat, direction)
                new = ext is not None and tfb._is_strict_new_extreme(df, int(current_start), ext[0], ext[1], direction)
                est = int(tfb._apply_idx(pat))
                out.append(f"      first candle {idx} ({t(idx)}) {name}: takes effect on {est} ({t(est)}), its {side} "
                           f"{ext[1]} on {ext[0]} -> {'a NEW ' + side if new else 'not a new ' + side}")
        out.append(f"   AS BUILT (the new-extreme condition per pattern): {res.pattern.name}, first candle {a} ({t(a)}), "
                   f"takes effect on {res.est_idx} ({t(res.est_idx)}), {side} {res.pattern_extreme_price}")
        out.append(f"   that first candle's watch result: {watch.name} on {int(tfb._apply_idx(watch))} "
                   f"({t(tfb._apply_idx(watch))}) - not a new {side}")
        alt = one_winner_per_first_candle(bp, current_start, upper_idx, direction, bos0_inner, highs, lows)
        if alt is None:
            out.append("   NOT TAKEN (one winner per first candle): no first breakout in the window")
        else:
            (est, idx), win, ext = alt
            out.append(f"   NOT TAKEN (one winner per first candle): {win.name}, first candle {idx} ({t(idx)}), takes "
                       f"effect on {est} ({t(est)}), {side} {ext[1]}")
        cols = [c for c in COLS if c in df.columns]
        out.append(df.iloc[int(current_start):max(res.est_idx, alt[0][0] if alt else 0) + 2][cols].to_string())
        blocks.append("\n".join(out))
        return res

    tfb.find_true_first_breakout = up.find_true_first_breakout = hook
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            orch.run_pipeline(h1, lower_timeframes=d["lower"], floor_seeds=d["seeds"])
    finally:
        tfb.find_true_first_breakout = up.find_true_first_breakout = ROUTINE
    print(f"window {work.name}: {len(blocks)} first-breakout answers whose winner is not its first candle's watch result")
    print("\n\n".join(blocks))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
