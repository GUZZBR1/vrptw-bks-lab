#!/usr/bin/env python3
"""Tabela configuração x instância em duas fidelidades, para ajuste e simulação de ASHA/racing.
Uso: tune.py BIN SAIDA.jsonl DIR_INICIOS tempo [tempo...]  (um processo por núcleo físico)"""
import json, random, subprocess, sys, queue
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import verify as v

ROOT = Path(__file__).parent.parent
SPACE = dict(kmin=[2, 4, 6, 8, 10], kspan=[2, 4, 8, 12], ipc=[100, 250, 600, 1500, 4000],
             t0=[5, 10, 30, 80, 200], tf=[0.3, 1, 3], pfleet=[0, 0.02, 0.05, 0.15],
             cbar=[6, 10, 16], lmax=[6, 10, 16], blink=[0.003, 0.01, 0.03])
DEFAULT = dict(kmin=8, kspan=8, ipc=600, t0=30, tf=1, pfleet=0.05, cbar=10, lmax=10, blink=0.01)

def configs(n=24, seed=1):
    rng = random.Random(seed)
    return [DEFAULT] + [{k: rng.choice(x) for k, x in SPACE.items()} for _ in range(n)]

def args(c):
    c = dict(c)
    c["kmax"] = c["kmin"] + c.pop("kspan")
    return [a for k, x in c.items() for a in (f"--{k}", str(x))]

def main():
    binp, out, start, *limits = sys.argv[1:]
    dev = json.load(open(ROOT / "harness/split.json"))["dev"]
    cores = queue.Queue()
    for i in range(8):
        cores.put(2 * i)
    inst = {n: v.read_instance(ROOT / f"data/xtw/{n}.vrp") for n in dev}
    def job(t):
        lim, ci, c, n = t
        core = cores.get()
        try:
            r = subprocess.run(["taskset", "-c", str(core), binp, str(ROOT / f"data/xtw/{n}.vrp"), lim, "5",
                                "--init", f"{start}/{n}.sol", *args(c)], capture_output=True, text=True)
        finally:
            cores.put(core)
        ok, k, d, _ = v.check(inst[n], v.parse_solutions(r.stdout))
        return dict(lim=float(lim), cfg=ci, params=c, inst=n, ok=ok, routes=k, dist=d)
    jobs = [(l, i, c, n) for l in limits for i, c in enumerate(configs()) for n in dev]
    with ThreadPoolExecutor(8) as ex, open(out, "a") as f:
        for r in ex.map(job, jobs):
            f.write(json.dumps(r) + "\n")
            f.flush()

if __name__ == "__main__":
    main()
