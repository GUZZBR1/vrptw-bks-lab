"""Mesmos casos históricos, SISR com 4x mais tempo: a falha é só falta de tempo?"""
import json, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
R = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R / "harness"))
import verify as v
W = R / "research/cases"
base = json.load(open(R / "research/recovery.json"))
cases = {r["id"]: r for r in base if r["kind"] == "histórico" and r["method"] == "sisr"}
def run(job):
    cid, seed = job
    J = v.read_instance(W / f"{cid}.vrp")
    out = subprocess.run([str(R / "bin/solver"), str(W / f"{cid}.vrp"), "120", str(seed), "--init", str(W / f"{cid}.old.sol"), "--t0", "30"],
                         capture_output=True, text=True).stdout
    ok, k, d, _ = v.check(J, v.parse_solutions(out))
    return dict(cases[cid], seed=seed, ok=ok, k=k, d=d)
with ThreadPoolExecutor(8) as ex:
    res = list(ex.map(run, [(c, s) for c in cases for s in (1, 2)]))
json.dump(res, open(R / "research/recovery_long.json", "w"))
for name, rs in (("30 s", [r for r in base if r["kind"] == "histórico" and r["method"] == "sisr"]), ("120 s", res)):
    val = [r for r in rs if r["ok"]]
    gain = sum(r["antigo"][1] - min(r["d"], r["antigo"][1]) for r in val if r["k"] == r["antigo"][0])
    known = sum(r["antigo"][1] - r["alvo"][1] for r in val)
    print(f"{name:6s} melhorou {sum((r['k'], r['d']) < tuple(r['antigo']) for r in val)}/{len(rs)} | gabarito {sum((r['k'], r['d']) <= tuple(r['alvo']) for r in val)} | "
          f"ganho recuperado {100 * gain / known:.0f}% | casos melhorados em alguma semente {len({r['id'] for r in val if (r['k'], r['d']) < tuple(r['antigo'])})}/{len(cases)}")
    for lo, hi in ((2, 4), (5, 8), (9, 16)):
        s = [r for r in val if lo <= r["rotas"] <= hi]
        print(f"         {lo}-{hi} rotas: melhorou {100 * sum((r['k'], r['d']) < tuple(r['antigo']) for r in s) / len(s):.0f}%")
