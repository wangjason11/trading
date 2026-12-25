"""PLAN_Y stage 2 S3: the three charts vs a save from before S3, as MULTISETS of full trace / shape JSON (an
inserted trace shifts every later same-name trace, so a positional or name-keyed diff over-reports).

    PYTHONIOENCODING=utf-8 PYTHONPATH=. python engine_v2/plans/plan_y_inputs/s3_fig_multiset.py BASE_DIR CUR_DIR
"""
import glob
import json
import os
import sys
from collections import Counter

_argv = sys.argv[:]
sys.argv = [sys.argv[0]]
from engine_v2.debug.chart_census import load_fig  # noqa: E402
sys.argv = _argv
sys.stdout.reconfigure(encoding="utf-8")

BASE, CUR = sys.argv[1], sys.argv[2]
STEM = "NZD_USD_H1_2025-11-15_2026-01-20_sd-1_eps0p0001_"


def canon(v):
    return json.dumps(v, sort_keys=True, default=str)


for bp in sorted(glob.glob(os.path.join(BASE, STEM + "*.html"))):
    name = os.path.basename(bp)
    bd, bl = load_fig(bp)
    cd, cl = load_fig(os.path.join(CUR, name))
    bt, ct = Counter(canon(t) for t in bd), Counter(canon(t) for t in cd)
    bs, cs = Counter(canon(s) for s in bl.get("shapes", [])), Counter(canon(s) for s in cl.get("shapes", []))
    rest_b = {k: v for k, v in bl.items() if k != "shapes"}
    rest_c = {k: v for k, v in cl.items() if k != "shapes"}
    print(f"== {name.replace(STEM, '')}: traces {len(bd)} -> {len(cd)}, shapes {sum(bs.values())} -> {sum(cs.values())}; "
          f"layout without shapes equal: {canon(rest_b) == canon(rest_c)}")
    gone_t, new_t = bt - ct, ct - bt
    gone_s, new_s = bs - cs, cs - bs
    print(f"   traces only in BASE: {sum(gone_t.values())}; only in CUR: {sum(new_t.values())}")
    for k in new_t:
        t = json.loads(k)
        cdta = t.get("customdata") or [[]]
        head = " | ".join(str(x) for x in cdta[0][:4])
        print(f"     + {t.get('name')!r} x={t.get('x', [None])[0]}..{t.get('x', [None])[-1]} :: {head[:150]}")
    for k in gone_t:
        print(f"     - {json.loads(k).get('name')!r}")
    print(f"   shapes only in BASE: {sum(gone_s.values())}; only in CUR: {sum(new_s.values())}")
    for k in new_s:
        s = json.loads(k)
        print(f"     + {s.get('type')} x {s.get('x0')}..{s.get('x1')} y {s.get('y0')}..{s.get('y1')} "
              f"dash={s.get('line', {}).get('dash')} fill={s.get('fillcolor')}")
    for k in gone_s:
        s = json.loads(k)
        print(f"     - {s.get('type')} x {s.get('x0')}..{s.get('x1')} y {s.get('y0')}..{s.get('y1')}")
