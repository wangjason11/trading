"""PLAN_Y stage 2 S3: the keyed compare of a replay's outputs against a save from BEFORE S3 (S_Y2).

    PYTHONIOENCODING=utf-8 python engine_v2/plans/plan_y_inputs/s3_compare.py BASE_SAVE CUR_DEBUG

Expected (PLAN_Y sec. 10.8.3): every CSV but the three *_poi_zones.csv byte-equal; in those, every BASE row is
there with every column equal and its meta equal once the two new keys (picked_idx, not_picked_idx) are removed;
the ADDED rows are exactly `EXPECTED_ADDED` (the reference window against S_Y2: the three earlier picks). Exit 1 on
anything else - a row added beyond those, or one of them missing, included (the landing review, 2026-12-25: the
added rows were only listed, so any number of extra rows printed AS PREDICTED).

Only ACROSS the boundary: BASE must be a save from before S3. Against a save that already holds the two keys the
ordinary positional compare reads the POI tables again; this script says so and exits 2.
"""
import ast
import glob
import hashlib
import os
import sys

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
NEW_KEYS = ("picked_idx", "not_picked_idx")
# (ic_idx, structure_id, cycle_id, bottom, top, picked_idx, not_picked_idx, end_idx, end_reason) per table
_SUB3 = [("2808", "0", "1", "0.58279", "0.58318", 2829, None, 2841, "repicked"),
         ("2808", "0", "2", "0.58279", "0.58318", 2992, None, 3027, "repicked")]
EXPECTED_ADDED = {
    "poi_zones.csv": [("112", "0", "0", "0.55914", "0.56064", 115, 117, 652, "next_cycle")],
    "M15_confluence_poi_zones.csv": _SUB3,
    "M15_counter_poi_zones.csv": _SUB3,
}


def md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()


def meta_of(cell):
    return eval(cell, {"nan": float("nan"), "None": None, "True": True, "False": False}) if isinstance(cell, str) \
        else ast.literal_eval(str(cell))


def main(base, cur):
    bad = 0
    names = sorted(os.path.basename(p) for p in glob.glob(os.path.join(base, "*.csv")))
    equal, differ = [], []
    for n in names:
        c = os.path.join(cur, n)
        if not os.path.exists(c):
            print("MISSING", n)
            bad += 1
        elif md5(os.path.join(base, n)) == md5(c):
            equal.append(n)
        else:
            differ.append(n)
    print(f"{len(equal)} of {len(names)} CSVs byte-equal; differ: {len(differ)}")
    for n in equal:                                   # a POI table that did not change at all
        if n.endswith("_poi_zones.csv"):
            b = pd.read_csv(os.path.join(base, n), dtype=str, keep_default_na=False)
            if len(b) and all(NEW_KEYS[0] in meta_of(x) for x in b["meta"]):
                print(f"  {n}: BASE already holds `picked_idx` - a save from S3 on: compare it positionally "
                      f"(`cmp_save.py`), this script is for a save from before S3")
                return 2
            print(f"  {n}: byte-equal to a save from before S3 - the two new keys and the earlier picks are MISSING")
            bad += 1
    for n in differ:
        tag = n.split("rk2-5_")[-1]
        if not n.endswith("_poi_zones.csv"):
            print("  UNEXPECTED DIFF", n)
            bad += 1
            continue
        b = pd.read_csv(os.path.join(base, n), dtype=str, keep_default_na=False)
        c = pd.read_csv(os.path.join(cur, n), dtype=str, keep_default_na=False)
        assert list(b.columns) == list(c.columns), (list(b.columns), list(c.columns))
        if len(b) and all(NEW_KEYS[0] in meta_of(x) for x in b["meta"]):
            print(f"  {tag}: BASE already holds `picked_idx` - a save from S3 on: compare it positionally "
                  f"(`cmp_save.py`), this script is for a save from before S3")
            return 2
        cols = [x for x in b.columns if x != "meta"]
        used = set()
        changed = 0
        for _, br in b.iterrows():
            bm = meta_of(br["meta"])
            hit = None
            for j, cr in c.iterrows():
                if j in used or any(br[x] != cr[x] for x in cols):
                    continue
                cm = meta_of(cr["meta"])
                keys = list(cm)
                at = keys.index("cts_established_idx") + 1          # the two new keys sit right after it
                if keys[at:at + 2] == list(NEW_KEYS) \
                        and repr({k: v for k, v in cm.items() if k not in NEW_KEYS}) == repr(bm):
                    hit = j
                    break
            if hit is None:
                print(f"  {tag}: BASE ROW NOT FOUND UNCHANGED ic={br['ic_idx']} sid={br['structure_id']} "
                      f"cycle={br['cycle_id']} parent=({br['parent_sid']},{br['parent_cycle_id']})")
                changed += 1
            else:
                used.add(hit)
        bad += changed
        added = [j for j in range(len(c)) if j not in used]
        print(f"  {tag}: {len(b)} -> {len(c)} rows; base rows unchanged (meta + the 2 new keys): "
              f"{len(b) - changed} of {len(b)}; added {len(added)}")
        for j in added:
            cr = c.iloc[j]
            m = meta_of(cr["meta"])
            hist = [(e["idx"], "on" if e["active"] else "off", e["reason"]) for e in m["activation_history"]]
            print(f"    + ic={cr['ic_idx']} sid={cr['structure_id']} cycle={cr['cycle_id']} "
                  f"parent=({cr['parent_sid']},{cr['parent_cycle_id']}) {cr['bottom']}-{cr['top']} status={cr['status']} "
                  f"picked={m['picked_idx']} not_picked_from={m['not_picked_idx']} end={m['end_idx']} "
                  f"({m['end_reason']}) history={hist}")
        got = sorted(((c.iloc[j]["ic_idx"], c.iloc[j]["structure_id"], c.iloc[j]["cycle_id"], c.iloc[j]["bottom"],
                       c.iloc[j]["top"]) + tuple(meta_of(c.iloc[j]["meta"])[k] for k in
                                                 ("picked_idx", "not_picked_idx", "end_idx", "end_reason")))
                     for j in added)
        want = sorted(EXPECTED_ADDED.get(tag, []))
        if got != want:
            print(f"    ADDED ROWS NOT AS EXPECTED: not expected {[r for r in got if r not in want]}; "
                  f"expected and missing {[r for r in want if r not in got]}")
            bad += 1
        picked = [meta_of(x)["picked_idx"] for x in c["meta"]]
        print(f"    picked_idx set on {sum(p is not None for p in picked)} of {len(c)} rows")
    print("AS PREDICTED" if not bad else f"NOT AS PREDICTED: {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
