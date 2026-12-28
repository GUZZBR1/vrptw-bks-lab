"""Referência clássica: temperatura e reinícios do SISR nos 36 casos históricos (30 s no total, 2 sementes)."""
import json, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
R = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R / "harness"))
import verify as v
W = R / "research/cases"
cases = {r["id"]: r for r in json.load(open(R / "research/recovery.json")) if r["kind"] == "histórico"}
CONF = {"t0=10": (10, 1), "t0=30 (base)": (30, 1), "t0=100": (100, 1), "t0=300": (300, 1), "t0=100, 3 reinícios": (100, 3)}

def run(job):
    cid, name, seed = job
    t0, rs = CONF[name]
    best = tuple(cases[cid]["antigo"])
    for i in range(rs):
        out = subprocess.run([str(R / "bin/solver"), str(W / f"{cid}.vrp"), str(30 / rs), str(seed + 100 * i), "--init",
                              str(W / f"{cid}.old.sol"), "--t0", str(t0)], capture_output=True, text=True).stdout
        ok, k, d, _ = v.check(v.read_instance(W / f"{cid}.vrp"), v.parse_solutions(out))
        if ok:
            best = min(best, (k, d))
    return dict(id=cid, conf=name, seed=seed, k=best[0], d=best[1])

with ThreadPoolExecutor(8) as ex:
    res = list(ex.map(run, [(c, n, s) for n in CONF for c in cases for s in (1, 2)]))
json.dump(res, open(R / "research/classic_sweep.json", "w"))
for n in CONF:
    rs = [r for r in res if r["conf"] == n]
    old, tgt = lambda r: cases[r["id"]]["antigo"][1], lambda r: cases[r["id"]]["alvo"][1]
    print(f"{n:22s} recuperou {100 * sum(old(r) - r['d'] for r in rs) / sum(old(r) - tgt(r) for r in rs):.0f}% | "
          f"casos melhorados {len({r['id'] for r in rs if r['d'] < old(r)})}/36")
