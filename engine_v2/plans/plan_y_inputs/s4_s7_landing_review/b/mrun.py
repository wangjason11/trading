"""Mutation runner that never writes into the repo: each mutant = the module's source with one text replacement, written
to the scratch folder and installed by an import hook in a child process (child.py) that runs pytest in-process.

    PYTHONPATH=. python mrun.py MUTANTS.py OUT.json [--jobs N] [--only id,id] [--tests f1 f2 ...] [--deselect nodeid ...]
MUTANTS.py: MUT = [(id, relpath, old, new)], `old` must occur exactly once.
"""
import concurrent.futures as cf
import importlib.util
import json
import os
import subprocess
import sys

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.getcwd()
T = "engine_v2/tests/"
DEFAULT_TESTS = [T + "test_plan_y_s4_first_success.py", T + "test_plan_y_s5_own_shape.py", T + "test_plan_y_s6_shape3_maru.py",
                 T + "test_plan_y_s7_direction_rule.py", T + "test_true_first_breakout.py"]


def load(path):
    spec = importlib.util.spec_from_file_location("mutants", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return list(mod.MUT)


def one(k, mut, tests, deselect, tag):
    mid, rel, old, new = mut
    src = open(os.path.join(REPO, rel), encoding="utf-8").read()
    if src.count(old) != 1:
        return dict(id=mid, verdict="BAD", detail=f"old occurs {src.count(old)}x")
    msrc = src.replace(old, new)
    try:
        compile(msrc, rel, "exec")
    except SyntaxError as e:
        return dict(id=mid, verdict="BAD", detail=f"syntax: {e}")
    os.makedirs(os.path.join(HERE, "mut_src"), exist_ok=True)
    mpath = os.path.join(HERE, "mut_src", f"{tag}_{k:03d}.py")
    open(mpath, "w", encoding="utf-8", newline="").write(msrc)
    name = rel[:-3].replace("/", ".")
    cmd = [sys.executable, os.path.join(HERE, "child.py"), name, os.path.join(REPO, rel), mpath, "--",
           "-q", "-p", "no:cacheprovider", "-x" if "--nox" not in sys.argv else "-q", *tests]
    for d in deselect:
        cmd += ["--deselect", d]
    env = {**os.environ, "PYTHONPATH": REPO, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONIOENCODING": "utf-8"}
    r = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, env=env, encoding="utf-8", errors="replace")
    lines = r.stdout.splitlines()
    installed = any(l.strip() == "MUTANT_INSTALLED=True" for l in lines)
    fails = [l.split(" - ")[0].split(" ", 1)[1] for l in lines if l.startswith(("FAILED ", "ERROR "))]
    tail = next((l for l in reversed(lines) if " passed" in l or " failed" in l or " error" in l), "")
    if not installed:
        return dict(id=mid, verdict="NOT_INSTALLED", tail=tail, rc=r.returncode, err=r.stderr[-400:])
    if r.returncode == 0:
        return dict(id=mid, verdict="SURVIVED", tail=tail)
    return dict(id=mid, verdict="KILLED", fails=fails[:6], tail=tail, rc=r.returncode)


if __name__ == "__main__":
    a = sys.argv[1:]
    muts = load(a[0])
    out = a[1]
    jobs = int(a[a.index("--jobs") + 1]) if "--jobs" in a else 10
    only = set(a[a.index("--only") + 1].split(",")) if "--only" in a else None

    def multi(flag):
        if flag not in a:
            return []
        i, vals = a.index(flag) + 1, []
        while i < len(a) and not a[i].startswith("--"):
            vals.append(a[i]); i += 1
        return vals

    tests = multi("--tests") or DEFAULT_TESTS
    deselect = multi("--deselect")
    tag = os.path.splitext(os.path.basename(out))[0]
    muts = [m for m in muts if only is None or m[0] in only]
    with cf.ThreadPoolExecutor(jobs) as ex:
        res = list(ex.map(lambda km: one(km[0], km[1], tests, deselect, tag), enumerate(muts)))
    json.dump(res, open(out, "w"), indent=1)
    for r in res:
        extra = r.get("detail") or (", ".join(x.split("::", 1)[-1][:70] for x in r.get("fails", [])[:2]) + "  | " + r.get("tail", "") if r["verdict"] == "KILLED" else r.get("tail", "") + r.get("err", ""))
        print(f"{r['verdict']:9s} {r['id']:55s} {extra}")
    print({v: sum(r["verdict"] == v for r in res) for v in sorted({r["verdict"] for r in res})})
