"""PLAN_Y stage 2 S8 - the landing replay against the baseline save, keyed (a positional diff breaks on the H1
`_final.csv` columns and on the inserted event rows).

    PYTHONIOENCODING=utf-8 python engine_v2/plans/plan_y_inputs/s8_compare.py BASE_SAVE CUR_DEBUG

Prints: the file lists (NEW / MISSING), every CSV byte-equal or not; for the H1 `_final.csv` the columns removed /
added and every other column's changed rows; for the three structure-events CSVs the rows removed / added by type
(with the candle and owner) and the rows whose meta changed, key by key; for the other differing CSVs the changed rows.
"""
import ast
import hashlib
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
PRE = "NZD_USD_H1_2025-11-15_2026-01-20"


def md5(p):
    return hashlib.md5(p.read_bytes()).hexdigest()


def owner(m):
    return f"sub {m['sub_id']}" if "sub_id" in m else f"sid {m.get('structure_id')}"


def events(p):
    rows = []
    for r in pd.read_csv(p).itertuples():
        m = ast.literal_eval(r.meta) if isinstance(r.meta, str) else {}
        rows.append((r.type, int(r.idx), owner(m), m.get("cycle_id"), None if pd.isna(r.price) else round(float(r.price), 6), m))
    return rows


def ev_diff(a, b):
    key = lambda r: (r[0], r[1], r[2], r[3])                    # type, candle, owner, cycle
    ka, kb = defaultdict(list), defaultdict(list)
    for r in a:
        ka[key(r)].append(r)
    for r in b:
        kb[key(r)].append(r)
    gone, new, changed = [], [], []
    for k in sorted(set(ka) | set(kb), key=lambda k: (k[1], k[0], str(k[2]), str(k[3]))):
        x, y = ka.get(k, []), kb.get(k, [])
        for i in range(max(len(x), len(y))):
            if i >= len(y):
                gone.append(x[i])
            elif i >= len(x):
                new.append(y[i])
            elif x[i][4:] != y[i][4:]:
                changed.append((x[i], y[i]))
    return gone, new, changed


def show(r):
    m = r[5]
    extra = {k: m[k] for k in ("reason", "to", "from", "pat", "pattern", "via", "outcome", "pattern_anchor_idx", "apply_idx", "prev", "bos_frozen", "expires_idx", "set_start_idx") if k in m}
    return f"{r[0]} @{r[1]} {r[2]} c{r[3]} price={r[4]} {extra}"


def main(base: Path, cur: Path):
    fa = {p.name for p in base.glob(f"{PRE}*.csv")}
    fb = {p.name for p in cur.glob(f"{PRE}*.csv") if p.name in fa or "ip_candidates" not in p.name and "_sids" not in p.name}
    fb = {n for n in fb if (cur / n).stat().st_mtime >= max((cur / m).stat().st_mtime for m in fb if m.endswith("_raw.csv")) - 1}
    print(f"baseline {base.name}: {len(fa)} CSVs; current run: {len(fb)} CSVs")
    print("MISSING (in the baseline, not produced):", sorted(fa - fb) or "none")
    print("NEW (no baseline):", sorted(fb - fa) or "none")
    differ = [n for n in sorted(fa & fb) if md5(base / n) != md5(cur / n)]
    print(f"byte-equal: {len(fa & fb) - len(differ)} of {len(fa & fb)}; differing: {[n.replace(PRE, '') for n in differ]}\n")
    for n in differ:
        short = n.replace(PRE, "")
        print(f"=== {short}")
        if n.endswith("_final.csv"):
            a, b = pd.read_csv(base / n), pd.read_csv(cur / n)
            print(f"  rows {len(a)} -> {len(b)}; columns removed {[c for c in a.columns if c not in b.columns]}, added {[c for c in b.columns if c not in a.columns]}")
            for c in [c for c in a.columns if c in b.columns]:
                x, y = a[c], b[c]
                bad = ~((x == y) | (x.isna() & y.isna()))
                if bad.any():
                    idx = list(a.index[bad])
                    print(f"  {c}: {len(idx)} rows {idx[:14]}{' ...' if len(idx) > 14 else ''}")
                    for i in idx[:8]:
                        print(f"      {i}: {x[i]!r} -> {y[i]!r}")
            for c in [c for c in b.columns if c not in a.columns]:
                on = b[c][b[c].notna() & (b[c] != -1)]
                print(f"  new column {c}: set on {len(on)} rows {list(on.index)[:12]}")
        elif n.endswith("structure_events.csv"):
            a, b = events(base / n), events(cur / n)
            gone, new, changed = ev_diff(a, b)
            print(f"  rows {len(a)} -> {len(b)}; removed {dict(Counter(r[0] for r in gone))}; added {dict(Counter(r[0] for r in new))}; meta / price changed on {len(changed)}")
            for r in gone:
                print("    - " + show(r))
            for r in new:
                print("    + " + show(r))
            keys = Counter()
            for x, y in changed:
                ks = sorted(k for k in set(x[5]) | set(y[5]) if x[5].get(k, "<none>") != y[5].get(k, "<none>"))
                keys[(x[0], tuple(ks))] += 1
                print(f"    ~ {x[0]} @{x[1]} {x[2]} c{x[3]}: " + "; ".join(f"{k} {x[5].get(k, '<none>')!r} -> {y[5].get(k, '<none>')!r}" for k in ks)
                      + ("" if x[4] == y[4] else f"; price {x[4]} -> {y[4]}"))
            print("  changed keys by type:", dict(keys))
        else:
            a, b = pd.read_csv(base / n, dtype=str), pd.read_csv(cur / n, dtype=str)
            print(f"  rows {len(a)} -> {len(b)}; columns equal: {list(a.columns) == list(b.columns)}")
            if len(a) == len(b) and list(a.columns) == list(b.columns):
                for i in range(len(a)):
                    cols = [c for c in a.columns if not (a[c][i] == b[c][i] or (pd.isna(a[c][i]) and pd.isna(b[c][i])))]
                    for c in cols:
                        print(f"    row {i} {c}:\n      - {str(a[c][i])[:900]}\n      + {str(b[c][i])[:900]}")
        print()


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
