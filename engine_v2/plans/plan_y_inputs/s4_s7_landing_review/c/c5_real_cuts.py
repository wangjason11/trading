"""Reviewer C, script 5 - real candles (H1 reference window raw CSV; the M15 frame of plans/thesis_oq_inputs):
features RECOMPUTED on prefix cuts vs sliced from the full frame, and the evaluator's answers on both.
Also: features recomputed on a frame that STARTS later (a suffix) - what a 'features after slicing' build would read."""
import sys, time
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, pandas as pd
from engine_v2.features.candle_classifier import apply_candle_classification
from engine_v2.common.types import PatternStatus
from engine_v2.patterns.structure_patterns import BreakoutPatterns, PATTERN_ORDER, WATCH_REACH, _ROW_NAMES
READ = [n for n in _ROW_NAMES if n != "agreed"]

def load():
    h1 = pd.read_csv("artifacts/debug/NZD_USD_H1_2025-11-15_2026-01-20_raw.csv"); h1["time"] = pd.to_datetime(h1["time"], utc=True)
    m15 = pd.read_csv("engine_v2/plans/thesis_oq_inputs/m15_candles_S_X1.csv").drop(columns=["idx"]); m15["time"] = pd.to_datetime(m15["time"], utc=True)
    for d in (h1, m15): d.attrs["pair"] = "NZD_USD"
    return h1, m15

def feats(raw): return apply_candle_classification(raw.reset_index(drop=True)).df

def diff_cols(a, b):
    out = []
    for col in READ:
        x, y = a[col].to_numpy(), b[col].to_numpy()
        same = np.array_equal(x, y, equal_nan=True) if x.dtype.kind == "f" else np.array_equal(x, y)
        if not same: out.append((col, int((x != y).sum()) if x.dtype.kind != "f" else int((~np.isclose(x, y, equal_nan=True)).sum())))
    return out

def answers(bp, i, k_last):
    out = []
    for d in (1, -1):
        for T in (None,):
            for p in PATTERN_ORDER:
                out.append(tuple(bp.status_at(p, i, d, T, k) for k in range(i, k_last + 1)))
            ev = bp.detect_best_for_anchor(i, d, T)
            out.append(None if ev is None else (ev.name, ev.status.value, ev.end_idx, ev.confirmation_idx))
    return out

def main():
    t0 = time.time(); rng = np.random.default_rng(77); print("seed 77")
    h1, m15 = load()
    for lab, raw, ncuts in (("H1", h1, 30), ("M15", m15.iloc[:1500], 14)):
        full = feats(raw); n = len(full); bpf = BreakoutPatterns(full)
        cuts = sorted(set(int(x) for x in rng.integers(6, n - 1, ncuts)) | {5, n - 1})
        feat_bad = ans_checks = ans_bad = 0
        for k in cuts:
            cut = feats(raw.iloc[: k + 1])
            bad = diff_cols(full.iloc[: k + 1], cut)
            feat_bad += bool(bad)
            bpc = BreakoutPatterns(cut); bpb = BreakoutPatterns(full, end_idx=k)
            for i in range(max(0, k - WATCH_REACH - 1), k + 1):
                a = answers(bpc, i, k); b = answers(bpb, i, k)
                ans_checks += 1
                if a != b: ans_bad += 1
                # and against the full reader, statuses up to k only
                for d_i, d in enumerate((1, -1)):
                    for p_i, p in enumerate(PATTERN_ORDER):
                        row_full = tuple(bpf.status_at(p, i, d, None, kk) for kk in range(i, k + 1))
                        if row_full != a[d_i * 5 + p_i]: ans_bad += 1
        print(f"[{lab}] {len(cuts)} prefix cuts (features recomputed): frames whose read columns differ from the full frame's: {feat_bad};"
              f" first candles compared {ans_checks}, answers that differ: {ans_bad}   ({time.time()-t0:.0f}s)")
        # suffix frames: features computed AFTER slicing
        for s in (200, 400):
            suf = feats(raw.iloc[s:]); ref = full.iloc[s:].reset_index(drop=True)
            dc = diff_cols(ref, suf)
            first_same = None
            m = np.ones(len(ref), bool)
            for col in READ:
                x, y = ref[col].to_numpy(), suf[col].to_numpy()
                m &= (np.isclose(x, y, equal_nan=True) if x.dtype.kind == "f" else (x == y))
            last_diff = int(np.flatnonzero(~m).max()) if (~m).any() else -1
            bps, bpr = BreakoutPatterns(suf), BreakoutPatterns(ref)
            nd = tot = 0
            for i in range(len(ref) - 1):
                for d in (1, -1):
                    e1, e2 = bps.detect_best_for_anchor(i, d, None), bpr.detect_best_for_anchor(i, d, None)
                    tot += 1; nd += (e1 != e2)
            print(f"   suffix from row {s} (features computed AFTER slicing): columns that differ {dc}; last row with a difference: {last_diff} of {len(ref)};"
                  f" row 0 vol_dir sliced {int(ref.at[0,'vol_dir'])} / recomputed {int(suf.at[0,'vol_dir'])}; watch answers that differ {nd} of {tot}")
    print(f"elapsed {time.time()-t0:.0f}s")
main()
