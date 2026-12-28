#!/usr/bin/env python3
"""Comparação pareada de binários do zero (mesmo orçamento, um processo por núcleo físico).
Uso: bench.py instancias(dev|teste:N) tempo sementes SAIDA.jsonl nome="bin args" ..."""
import json, subprocess, sys, queue
from concurrent.futures import ThreadPoolExecutor
from math import comb
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import verify as v
ROOT = Path(__file__).parent.parent

def main():
    which, limit, seeds, out, *arms = sys.argv[1:]
    split = json.load(open(ROOT / "harness/split.json"))
    names = split["dev"]
    if which.startswith("teste:"):
        t = sorted(split["teste"], key=lambda n: int(n.split("-n")[1]))
        k = int(which[6:])
        names = [t[int((i + 0.5) * len(t) / k)] for i in range(k)]   # espalhadas por tamanho
    pub = json.load(open(ROOT / "data/xtw_bks_table.json"))
    arms = dict(a.split("=", 1) for a in arms)
    cores = queue.Queue()
    for i in range(8):
        cores.put(2 * i)
    def job(t):
        name, n, seed = t
        core = cores.get()
        try:
            a = arms[name].split()
            r = subprocess.run(["taskset", "-c", str(core), a[0], str(ROOT / f"data/xtw/{n}.vrp"), limit, str(seed), *a[1:]],
                               capture_output=True, text=True)
        finally:
            cores.put(core)
        ok, k, d, why = v.check(v.read_instance(ROOT / f"data/xtw/{n}.vrp"), v.parse_solutions(r.stdout))
        assert ok, (name, n, why)
        rec = dict(arm=name, inst=n, seed=seed, limit=float(limit), routes=k, dist=d, droutes=k - pub[n]["routes"],
                   gap=100 * (d / pub[n]["distance"] - 1), sol=r.stdout)
        with open(out, "a") as f:
            f.write(json.dumps(rec) + "\n")
        return rec
    jobs = [(a, n, s) for s in range(101, 101 + int(seeds)) for n in names for a in arms]
    with ThreadPoolExecutor(8) as ex:
        res = {(r["arm"], r["inst"], r["seed"]): r for r in ex.map(job, jobs)}
    keys = sorted({k[1:] for k in res})
    first = next(iter(arms))
    for a in arms:
        rs = [res[(a, *k)] for k in keys]
        w = sum((res[(a, *k)]["routes"], res[(a, *k)]["dist"]) < (res[(first, *k)]["routes"], res[(first, *k)]["dist"]) for k in keys)
        l = sum((res[(a, *k)]["routes"], res[(a, *k)]["dist"]) > (res[(first, *k)]["routes"], res[(first, *k)]["dist"]) for k in keys)
        p = min(1, 2 * sum(comb(w + l, i) for i in range(min(w, l) + 1)) / 2 ** (w + l)) if w + l else 1
        print(f"{a:14s} rotas+ {sum(r['droutes'] for r in rs) / len(rs):.2f}  gap {sum(r['gap'] for r in rs) / len(rs):+.3f}%  "
              f"vs {first}: {w}x{l} p={p:.2g}")

if __name__ == "__main__":
    main()
