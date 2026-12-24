"""PLAN_Y §8.2 1c-3 (a) — can the unlocked BOS candidate (the pullback's running extreme after a CTS confirmation) be
DERIVED from the save, or must the engine log it? Every cycle >= 1 BOS_CONFIRMED on S_X1 (the H1 structures + each unique
M15 sub) against three derivations of "the extreme so far", each evaluated at the lock over a window ending at the new
CTS anchor (`MarketStructure._select_bos_on_breakout`, PLAN_J J3):

  from_conf  the extreme since the previous cycle's CTS_CONFIRMED moment (the user's wording: "after CTS confirmed,
             each time the pullback goes further")
  from_cts   the extreme since the candle after the previous cycle's CTS anchor
  from_pb    the extreme since the LAST pullback pattern's apply candle known from the events (the engine's rule:
             `last_pullback_pat_apply_idx`, else the proximity confirmation)

`from_pb` needs the pullback applies: BOS_CONFIRMED carries the final one (`last_pullback_apply_idx`), known only at the
lock; the as-of value has to come from events logged before it — a pullback CTS_CONFIRMED, a CTS_RECONFIRMED, or a
STATE_CHANGED to=pullback with reason=pullback_pattern. A pullback applied while the state already is `pullback` logs no
STATE_CHANGED (`_set_state` emits on a change only) — counted below as "apply not logged".

Section 2 compares the derivations on every candle a cycle's BOS is unlocked (what the line would DRAW), not only at the
lock, and counts how many of those candles fall once the structure is KNOWN (the replay draws nothing before: a sub from
its `start_idx`, an H1 structure from its first KL zone's confirmation — `export_tape.build_tape`'s `exists`); section 3
prints the candles of the one long difference.

Run (repo root):
  PYTHONPATH=. python engine_v2/plans/plan_y_inputs/bos_candidate_derivation.py > engine_v2/plans/plan_y_inputs/bos_candidate_derivation.txt
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path

import pandas as pd

S = Path("artifacts/commits/week9-entries-decisions/20261028_195331_ebbf223")
RAW = "NZD_USD_H1_2025-11-15_2026-01-20"
PRE = f"{RAW}_sd-1_eps0p0001_rk2-5"
M15 = Path("engine_v2/plans/thesis_oq_inputs/m15_candles_S_X1.csv")


def load(path):
    d = pd.read_csv(path)
    d["m"] = d["meta"].map(lambda s: ast.literal_eval(s) if isinstance(s, str) else {})
    return d


def extreme(f, a, b, sd):
    """(idx, price) of the first extreme against the structure direction over candles a..b (the engine's argmin / argmax)."""
    w = f["l"].iloc[a:b + 1] if sd == 1 else f["h"].iloc[a:b + 1]
    if w.empty:
        return None, None
    i = int(w.to_numpy().argmin() if sd == 1 else w.to_numpy().argmax()) + a
    return i, float(w.iloc[i - a])


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    h1 = pd.read_csv(S / f"{RAW}_raw.csv")
    m15 = pd.read_csv(M15)
    groups = []                                         # (owner, frame, events) — one per structure
    ev = load(S / f"{PRE}_structure_events.csv")
    for sid in sorted({m["structure_id"] for m in ev["m"] if "structure_id" in m}):
        groups.append((f"H1 s{sid}", h1, ev[ev["m"].map(lambda m: m.get("structure_id") == sid)]))
    seen = set()
    for lens in ("confluence", "counter"):
        e = load(S / f"{PRE}_M15_{lens}_structure_events.csv")
        for sub in sorted({m["sub_id"] for m in e["m"]}):
            if sub in seen:
                continue                                # the other lens's copy is the same unique sub
            seen.add(sub)
            g = e[e["m"].map(lambda m: m["sub_id"] == sub)]
            for sid in sorted({m["structure_id"] for m in g["m"]}):
                groups.append((f"sub {sub}" + (f" s{sid}" if sid else ""), m15,
                               g[g["m"].map(lambda m: m["structure_id"] == sid)]))

    print("1. Every cycle >= 1 BOS lock on S_X1. t = the anchor candle's open (UTC); '=' the derivation gives the locked anchor")
    print(f"{'structure':<10} {'lock':<7} {'sd':>2} {'previous CTS conf':<17} {'last pb apply':<17} {'BOS moment (lock)':<17} "
          f"{'LOCKED BOS anchor':<26} {'from_conf':<27} {'from_cts':<27} {'from_pb':<9} {'applies logged'}")
    tot = dict(n=0, from_conf=0, from_cts=0, from_pb=0, logged=0)
    miss = []
    for owner, f, g in groups:
        t = lambda i: str(f["time"].iloc[int(i)])[:16]
        g = g.reset_index(drop=True)
        conf = {r.m["cycle_id"]: r for r in g[g["type"] == "CTS_CONFIRMED"].itertuples()}
        est = {r.m["cycle_id"]: r for r in g[g["type"] == "CTS_ESTABLISHED"].itertuples()}
        for r in g[g["type"] == "BOS_CONFIRMED"].itertuples():
            c, m = r.m["cycle_id"], r.m
            if c == 0:
                continue
            sd, prev, new_cts = m["struct_direction"], conf[c - 1], est[c].m["cts_anchor_idx"]
            lock, moment = m["bos_anchor_idx"], int(r.idx)
            logged = [int(x.idx) for x in g.itertuples() if int(prev.idx) <= int(x.idx) < moment and (
                (x.type == "CTS_CONFIRMED" and x.m["confirmation_method"] == "pullback")
                or x.type == "CTS_RECONFIRMED"
                or (x.type == "STATE_CHANGED" and x.m.get("to") == "pullback" and x.m.get("reason") == "pullback_pattern"))]
            apply_ = m.get("last_pullback_apply_idx")
            start = int(apply_) if apply_ is not None else int(prev.idx)
            a = extreme(f, int(prev.idx), new_cts, sd)
            b = extreme(f, prev.m["cts_anchor_idx"] + 1, new_cts, sd)
            p = extreme(f, start, new_cts, sd)
            ok = lambda x: x[0] == lock
            cell = lambda x: "=" if ok(x) else f"{t(x[0])} {x[1]:.5f}"
            is_logged = apply_ is None or (bool(logged) and max(logged) == int(apply_))
            tot["n"] += 1
            for k, x in (("from_conf", a), ("from_cts", b), ("from_pb", p)):
                tot[k] += ok(x)
            tot["logged"] += is_logged
            print(f"{owner:<10} c{c - 1}->c{c:<2} {sd:>2} {t(prev.idx):<17} {t(start) if apply_ is not None else '- (prox)':<17} "
                  f"{t(moment):<17} {t(lock)} {r.price:<9.5f} {cell(a):<27} {cell(b):<27} {cell(p):<9} "
                  f"{'yes' if is_logged else 'NO (last logged ' + (t(max(logged)) if logged else 'none') + ')'}")
            if not ok(a):
                miss.append((owner, f, c, sd, prev, start, new_cts, moment, lock, float(r.price), a))
    print(f"\nEqual to the locked anchor, of {tot['n']}: from_conf {tot['from_conf']}, from_cts {tot['from_cts']}, "
          f"from_pb {tot['from_pb']}; the last pullback apply is on a logged event before the lock: {tot['logged']}")

    if miss:
        print("\nWhere from_conf differs — how far the locked BOS sits from the pullback's true extreme:")
    for owner, f, c, sd, prev, start, new_cts, moment, lock, price, a in miss:
        t = lambda i: str(f["time"].iloc[int(i)])[:16]
        print(f"   {owner} c{c - 1}->c{c}: true extreme since the CTS confirmation {t(a[0])} {a[1]:.5f}; locked {t(lock)} "
              f"{price:.5f} ({abs(price - a[1]) * 1e4:.1f} pips {'above' if price > a[1] else 'below'} it); the last pullback "
              f"applied {t(start)}, {start - a[0]} candles after the extreme")

    as_of(groups, m15)


def as_of(groups, m15):
    """Section 2: at every candle from a CTS confirmation to the candle before the next CTS_ESTABLISHED (else the
    structure's end), the engine-rule candidate vs the other two; section 3: the longest difference, candle by candle."""
    print("\n2. Candle by candle while the BOS is unlocked: candles where the engine-rule candidate (from_pb as of that "
          "candle) is not from_conf / not from_cts, and of those the ones a replay can show (the structure is known by "
          "then); 'steps back' = it moved to a shallower candle")
    print(f"{'cycle':<11} {'CTS conf':<17} {'method':<17} {'pullback applied':<17} {'last unlocked':<17} {'candles':>7} "
          f"{'!=from_conf':>11} {'shown':>5} {'!=from_cts':>10} {'shown':>5} {'steps back':>10}  {'structure known':<17}")
    ends, known = {}, {}
    for r in load(S / f"{PRE}_kl_zones.csv").itertuples():
        o = f"H1 s{r.m['structure_id']}"
        known[o] = min(known.get(o, r.m["confirmed_idx"]), r.m["confirmed_idx"])
    for lens in ("confluence", "counter"):
        for r in pd.read_csv(S / f"{PRE}_M15_{lens}_subs.csv").itertuples():
            ends[f"sub {r.sub_id}"] = None if r.end_idx != r.end_idx else int(r.end_idx)
            known[f"sub {r.sub_id}"] = int(r.start_idx)
    tot, worst = [0] * 6, None
    for owner, f, g in groups:
        t = lambda i: str(f["time"].iloc[int(i)])[:16]
        by = lambda typ: [r for r in g.itertuples() if r.type == typ]
        est = {r.m["cycle_id"]: int(r.idx) for r in by("CTS_ESTABLISHED")}
        rev = [int(r.idx) for r in by("STATE_CHANGED") if r.m["to"] == "reversal"]
        for r in by("CTS_CONFIRMED"):
            c, sd, conf = r.m["cycle_id"], r.m["struct_direction"], int(r.idx)
            rec = [int(x.idx) for x in by("CTS_RECONFIRMED") if x.m["cycle_id"] == c]
            last = est[c + 1] - 1 if c + 1 in est else rev[0] if rev else ends.get(owner) or len(f) - 1
            n = [0] * 5
            prev = None
            for k in range(conf, last + 1):
                eng = extreme(f, max([x for x in rec if x <= k], default=conf), k, sd)
                a, b = extreme(f, conf, k, sd), extreme(f, r.m["cts_anchor_idx"] + 1, k, sd)
                n[0] += eng[0] != a[0]
                n[1] += eng[0] != a[0] and k >= known[owner]
                n[2] += eng[0] != b[0]
                n[3] += eng[0] != b[0] and k >= known[owner]
                n[4] += prev is not None and (eng[1] - prev) * sd > 0
                prev = eng[1]
            tot = [tot[0] + last - conf + 1] + [x + y for x, y in zip(tot[1:], n)]
            if worst is None or n[0] > worst[0]:
                worst = (n[0], owner, f, c, sd, conf, rec, last)
            print(f"{owner + ' c' + str(c):<11} {t(conf):<17} {r.m['confirmation_method']:<17} "
                  f"{t(rec[0]) if rec else ('same candle' if r.m['confirmation_method'] == 'pullback' else '-'):<17} "
                  f"{t(last):<17} {last - conf + 1:>7} {n[0]:>11} {n[1]:>5} {n[2]:>10} {n[3]:>5} {n[4]:>10}  {t(known[owner]):<17}")
    print(f"{'total':<11} {'':<71} {tot[0]:>7} {tot[1]:>11} {tot[2]:>5} {tot[3]:>10} {tot[4]:>5} {tot[5]:>10}")

    _, owner, f, c, sd, conf, rec, last = worst
    t = lambda i: str(f["time"].iloc[int(i)])[:16]
    print(f"\n3. {owner} c{c} (direction {sd:+d}), the longest difference: CTS confirmed by proximity {t(conf)}, a pullback "
          f"pattern applied {t(rec[0])}; the structure is known from {t(known[owner])}")
    print(f"   {'candle':<17} {'high':>8} {'low':>8} {'close':>8}  {'engine rule':<26} {'since the CTS confirmation'}")
    shown = None
    for k in range(conf, last + 1):
        eng, a = extreme(f, max([x for x in rec if x <= k], default=conf), k, sd), extreme(f, conf, k, sd)
        if (eng, a) != shown or k == last:
            print(f"   {t(k):<17} {f['h'].iloc[k]:>8.5f} {f['l'].iloc[k]:>8.5f} {f['c'].iloc[k]:>8.5f}  {t(eng[0])} "
                  f"{eng[1]:.5f}   {t(a[0])} {a[1]:.5f}{'' if eng == a else '   <- differ'}")
        shown = (eng, a)


if __name__ == "__main__":
    main()
