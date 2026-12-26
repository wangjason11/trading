"""wide_tables.py for chosen tables, with the differing rows printed (S5: base f225011, run in tree_03213a1)."""
import difflib, re, sys
from collections import Counter
from pathlib import Path
sys.dont_write_bytecode = True
sys.stdout.reconfigure(encoding="utf-8")
import engine_v2.plans.plan_y_inputs.pattern_reads_between as tool
HEX = re.compile(r" at 0x[0-9A-Fa-f]+")
base, want, works = sys.argv[1], sys.argv[2].split(","), sys.argv[3:]

def table(v):
    if isinstance(v, dict):
        return [HEX.sub("", repr(i)) for i in sorted(v.items(), key=repr)]
    return [HEX.sub("", repr(i)) for i in v] if isinstance(v, (list, tuple)) else None

def wide(res):
    out = {}
    for name, attrs in [("H1", res.df.attrs)] + [(l, d.attrs) for l, d in (res.meta.get("sub_lens_dfs") or {}).items()]:
        for k, v in attrs.items():
            if k in want and table(v) is not None:
                out[f"{name} {k}"] = table(v)
    return out

tool.outputs = wide
old = tool.base_rules(base)
for w in works:
    a, _ = tool.run(Path(w), old, True)
    b, _ = tool.run(Path(w), old, False)
    print("==", Path(w).name)
    for k in sorted(a):
        if a[k] == b.get(k):
            continue
        ca, cb = Counter(a[k]), Counter(b[k])
        gone, new = list((ca - cb).elements()), list((cb - ca).elements())
        print(f"   {k}: {len(a[k])} -> {len(b[k])} rows; {len(gone)} only before, {len(new)} only after")
        if len(gone) == len(new) == 1:
            x, y = gone[0], new[0]
            sm = difflib.SequenceMatcher(None, x, y, autojunk=False)
            for op, i1, i2, j1, j2 in sm.get_opcodes():
                if op != "equal":
                    print(f"      {op}: ...{x[max(0, i1 - 90):i1]}[[{x[i1:i2]}]] -> [[{y[j1:j2]}]]{y[j2:j2 + 60]}...")
        else:
            for mark, rows in (("-", gone), ("+", new)):
                for r in rows[:6]:
                    print(f"      {mark} {r[:420]}")
