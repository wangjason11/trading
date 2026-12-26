"""Reviewer C, script 1 - the evaluator on frames whose FEATURES are computed by the real candles_v2 code.
Claims 1-4 (status_at reads nothing after k; fail/success final; the winner = the first success, cut frames;
the event's candles). Features are RECOMPUTED on every cut frame (not sliced)."""
import sys, time, itertools
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, pandas as pd
from engine_v2.features.candle_params import CandleParams
from engine_v2.features.candles_v2 import compute_candle_features
from engine_v2.common.types import PatternStatus
from engine_v2.patterns.structure_patterns import (BreakoutPatterns, PATTERN_ORDER, PATTERN_CANDLES, WATCH_REACH,
                                                   PENDING, WAIT, SUCCESS, FAIL, _ROW_NAMES)

READ = [n for n in _ROW_NAMES if n != "agreed"]

def raw_frame(rng, n, style):
    """Random OHLCV on a 5-dp grid. style 'adv': many equal closes (vol_dir 0), dojis, gap opens (split candles)."""
    rows, price, trend = [], 0.60000, 1
    t0 = pd.Timestamp("2024-01-01", tz="UTC")
    for j in range(n):
        if rng.random() < 0.15: trend = -trend
        d = trend if rng.random() < 0.75 else -trend
        body = float(rng.choice([0.0, 0.00001, 0.00005, 0.0002, 0.0006, 0.0012, 0.0025]))
        gap = 0.0
        if style == "adv" and rng.random() < 0.35:
            gap = float(rng.choice([-0.0004, -0.0001, -0.00001, 0.00001, 0.0001, 0.0004]))
        o = round(price + gap, 5); c = round(o + d * body, 5)
        if style == "adv" and rows and rng.random() < 0.12: c = rows[-1]["c"]          # closes ON the previous close
        uw = float(rng.choice([0.0, 0.00002, 0.0002, 0.0009])); lw = float(rng.choice([0.0, 0.00002, 0.0002, 0.0009]))
        h = round(max(o, c) + uw, 5); l = round(min(o, c) - lw, 5)
        rows.append(dict(time=t0 + pd.Timedelta(hours=j), o=o, h=h, l=l, c=c, volume=int(rng.integers(50, 500))))
        price = c
    df = pd.DataFrame(rows); df.attrs["pair"] = "NZD_USD"
    return df

def feats(raw, params):
    return compute_candle_features(raw, params, anchor_shifts=(0, 1, 2))

def thresholds(df, i, d):
    c = float(df.at[i, "c"]); o = float(df.at[i, "o"])
    return (None, c - d * 0.00005, c, c + d * 0.00005, (o + c) / 2.0, o - d * 0.0003)

def same_cols(a, b, k):
    bad = []
    for col in READ:
        x, y = a[col].to_numpy()[: k + 1], b[col].to_numpy()[: k + 1]
        if x.dtype.kind == "f":
            ok = np.array_equal(x, y, equal_nan=True)
        else:
            ok = np.array_equal(x, y)
        if not ok: bad.append(col)
    return bad

def main():
    t_start = time.time()
    seeds = list(range(1000, 1024))
    print("seeds", seeds[0], "..", seeds[-1])
    param_sets = {"default(no floor in 70 rows)": CandleParams(),
                  "floor window 8 / final": CandleParams(pinbar_floor_window=8),
                  "floor window 8 / natural": CandleParams(pinbar_floor_window=8, pinbar_floor_window_source="natural")}
    tot = dict(frames=0, feat_cut_checks=0, feat_cut_mismatch=0, status_checks=0, status_mismatch=0,
               finality_rows=0, finality_broken=0, winner_checks=0, winner_mismatch=0, cut_winner_checks=0,
               cut_winner_mismatch=0, event_checks=0, event_bad=0, past_reach_checks=0, past_reach_bad=0)
    seen = {s: 0 for s in (PENDING, WAIT, SUCCESS, FAIL)}
    wins = {p: 0 for p in PATTERN_ORDER}; confirmed = 0
    split = flat = doji_vol = 0
    examples = []
    for pname, params in param_sets.items():
        for seed in seeds:
            for style in ("plain", "adv"):
                rng = np.random.default_rng(seed)
                n = 64
                raw = raw_frame(rng, n, style)
                full = feats(raw, params)
                tot["frames"] += 1
                d_, v_ = full["direction"].to_numpy(), full["vol_dir"].to_numpy()
                split += int(((d_ != 0) & (v_ == -d_)).sum()); flat += int(((d_ != 0) & (v_ == 0)).sum())
                doji_vol += int(((d_ == 0) & (v_ != 0)).sum())
                cuts = [feats(raw.iloc[: k + 1].copy(), params) for k in range(n)]
                for k in range(n):
                    tot["feat_cut_checks"] += 1
                    bad = same_cols(full, cuts[k], k)
                    if bad:
                        tot["feat_cut_mismatch"] += 1
                        if len(examples) < 5: examples.append(("feature", pname, seed, style, k, bad))
                bp_full = BreakoutPatterns(full)
                bp_cut = [BreakoutPatterns(c) for c in cuts]
                bp_bnd = [BreakoutPatterns(full, end_idx=k) for k in range(n)]
                for i in range(n):
                    for d in (1, -1):
                        for T in thresholds(full, i, d):
                            first = None
                            rows = {}
                            last = min(i + WATCH_REACH, n - 1)
                            for p in PATTERN_ORDER:
                                row = []
                                for k in range(i, last + 1):
                                    s = bp_full.status_at(p, i, d, T, k)
                                    tot["status_checks"] += 1; seen[s] += 1
                                    if bp_cut[k].status_at(p, i, d, T, k) != s or bp_bnd[k].status_at(p, i, d, T, k) != s:
                                        tot["status_mismatch"] += 1
                                        if len(examples) < 10: examples.append(("status", pname, seed, style, p, i, d, T, k))
                                    row.append(s)
                                rows[p] = row
                                tot["finality_rows"] += 1
                                for a, b in zip(row, row[1:]):
                                    if a in (FAIL, SUCCESS) and b != a:
                                        tot["finality_broken"] += 1
                                        if len(examples) < 10: examples.append(("final", pname, seed, style, p, i, d, T, row))
                                # a status asked PAST the reach stays what it was at the reach
                                for k in range(last + 1, min(i + WATCH_REACH + 4, n)):
                                    tot["past_reach_checks"] += 1
                                    s = bp_full.status_at(p, i, d, T, k)
                                    want = row[-1] if row[-1] in (FAIL, SUCCESS) else FAIL
                                    if s != want or bp_cut[k].status_at(p, i, d, T, k) != s:
                                        tot["past_reach_bad"] += 1
                                        if len(examples) < 10: examples.append(("past", pname, seed, style, p, i, d, T, k, row, s))
                            expect = None
                            for j, k in enumerate(range(i, last + 1)):
                                won = [p for p in PATTERN_ORDER if rows[p][j] == SUCCESS]
                                if won: expect = (won[0], k); break
                            ev = bp_full.detect_best_for_anchor(i, d, T)
                            tot["winner_checks"] += 1
                            got = None if ev is None else (ev.name, ev.confirmation_idx if ev.status == PatternStatus.CONFIRMED else ev.end_idx)
                            if got != expect:
                                tot["winner_mismatch"] += 1
                                if len(examples) < 10: examples.append(("winner", pname, seed, style, i, d, T, got, expect))
                            if ev is not None:
                                wins[ev.name] += 1; confirmed += ev.status == PatternStatus.CONFIRMED
                                # claim 4: everything the event reports is on candles <= its apply candle; the confirming
                                # candle is the first candle on which the pattern's own status is SUCCESS
                                tot["event_checks"] += 1
                                a = got[1]
                                ok = ev.start_idx == i and ev.end_idx == i + PATTERN_CANDLES[ev.name] - 1 and ev.end_idx <= a \
                                    and ev.status in (PatternStatus.SUCCESS, PatternStatus.CONFIRMED) \
                                    and (ev.status == PatternStatus.SUCCESS) == (a == ev.end_idx and ev.confirmation_idx is None) \
                                    and a <= i + WATCH_REACH
                                # the same event object from the reader cut AT the apply candle (recomputed features)
                                ev_at = bp_cut[a].detect_best_for_anchor(i, d, T)
                                ok = ok and ev_at == ev
                                if not ok:
                                    tot["event_bad"] += 1
                                    if len(examples) < 10: examples.append(("event", pname, seed, style, i, d, T, ev, ev_at))
                            # claim 3: on the frame cut at every t (recomputed features AND end_idx): the answer when it
                            # has won by t, else None - never another pattern. t runs to the end of the watch + 2.
                            for t in range(i, min(i + WATCH_REACH + 2, n - 1) + 1):
                                want = ev if (ev is not None and got[1] <= t) else None
                                for reader in (bp_cut[t], bp_bnd[t]):
                                    tot["cut_winner_checks"] += 1
                                    if reader.detect_best_for_anchor(i, d, T) != want:
                                        tot["cut_winner_mismatch"] += 1
                                        if len(examples) < 10: examples.append(("cutwin", pname, seed, style, i, d, T, t, want))
    print("candles: split", split, " candle-dir with vol 0", flat, " doji with a vol dir", doji_vol)
    print("statuses seen", seen)
    print("wins", wins, "confirmed", int(confirmed))
    for k_, v in tot.items(): print(f"  {k_:22s} {v}")
    print("examples of failures:", examples if examples else "none")
    print(f"elapsed {time.time() - t_start:.1f}s")

if __name__ == "__main__":
    main()
