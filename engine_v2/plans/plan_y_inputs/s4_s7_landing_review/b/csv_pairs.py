"""Independent check of the four /compare claims: consecutive saved replays, CSV by CSV (read-only)."""
import csv, glob, hashlib, os, sys
sys.stdout.reconfigure(encoding="utf-8")
csv.field_size_limit(10 ** 9)
R = "artifacts/replay"
def rows(p):
    with open(p, encoding="utf-8", newline="") as f:
        return list(csv.reader(f))
for a, b in (("s3b_ref", "s4_ref"), ("s4_ref", "s5_ref"), ("s5_ref", "s6_ref"), ("s6_ref", "s7_ref")):
    na = sorted(os.path.basename(p) for p in glob.glob(f"{R}/{a}/debug/*.csv"))
    nb = sorted(os.path.basename(p) for p in glob.glob(f"{R}/{b}/debug/*.csv"))
    md = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest()
    differ = [n for n in na if n in nb and md(f"{R}/{a}/debug/{n}") != md(f"{R}/{b}/debug/{n}")]
    print(f"== {a} -> {b}: {len(na)} / {len(nb)} CSVs, same names {na == nb}, byte-equal {len(na) - len(differ)}")
    for n in differ:
        x, y = rows(f"{R}/{a}/debug/{n}"), rows(f"{R}/{b}/debug/{n}")
        short = n.split("rk2-5")[-1] if "rk2-5" in n else n[-12:]
        if len(x) != len(y) or x[0] != y[0]:
            sx, sy = set(map(tuple, x[1:])), set(map(tuple, y[1:]))
            print(f"   {short}: rows {len(x)-1} -> {len(y)-1}; {len(sx - sy)} only before, {len(sy - sx)} only after")
            continue
        cells = [(i, h) for i, (ra, rb) in enumerate(zip(x[1:], y[1:])) for h, u, v in zip(x[0], ra, rb) if u != v]
        cols = {}
        for i, h in cells:
            cols.setdefault(h, []).append(i)
        print(f"   {short}: {len(cells)} cells on {len({c[0] for c in cells})} rows; " + "; ".join(f"{h}: rows {v if len(v) <= 8 else str(v[:3]) + '..' + str(v[-1]) + ' (' + str(len(v)) + ')'}" for h, v in cols.items()))
