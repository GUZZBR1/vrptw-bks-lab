"""Fase 2: curva de tempo do SISR (core/sisr.cpp) em instâncias abertas de XLTW-Test."""
import json
import math
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "harness"))
import procs  # noqa: E402
import verify  # noqa: E402

INSTANCES = [
    "XLTW-Test-n1048.vrp",
    "XLTW-Test-n2028.vrp",
    "XLTW-Test-n5061.vrp",
    "XLTW-Test-n10001.vrp",
]
LIMITS = [30, 300]
SEEDS = [1, 2]
SOLVER = ROOT / "bin/solver"
PHYSICAL, _ = procs.physical_cpus()


def run_one(job):
    inst_name, limit, seed, core = job
    inst_path = ROOT / "data/xltw_test" / inst_name
    I = verify.read_instance(inst_path)
    lb_k = math.ceil(sum(I["q"][1:]) / I["Q"])
    t0 = time.monotonic()
    cmd = ["taskset", "-c", str(core), str(SOLVER), str(inst_path), str(limit), str(seed)]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=limit + 60)
        wall = time.monotonic() - t0
        ok, k, d, why = verify.check(I, verify.parse_solutions(p.stdout))
        return dict(instance=inst_name, n=I["n"], lb_k=lb_k, limit=limit, seed=seed,
                    wall=round(wall, 2), ok=ok, k=k, d=d, why=why)
    except subprocess.TimeoutExpired:
        return dict(instance=inst_name, n=I["n"], lb_k=lb_k, limit=limit, seed=seed,
                    wall=limit + 60, ok=False, k=None, d=None, why="timeout")


def main():
    all_rows = []
    for limit in LIMITS:
        jobs = []
        for idx, (inst, seed) in enumerate((i, s) for i in INSTANCES for s in SEEDS):
            jobs.append((inst, limit, seed, PHYSICAL[idx % len(PHYSICAL)]))
        print(f"=== Rodando {len(jobs)} jobs com limit={limit}s em {len(PHYSICAL)} núcleos físicos ===", flush=True)
        with ThreadPoolExecutor(max_workers=len(PHYSICAL)) as ex:
            rows = list(ex.map(run_one, jobs))
        for r in rows:
            print(f"  {r['instance']} (n={r['n']}, lb={r['lb_k']}) t={r['limit']}s s={r['seed']}: "
                  f"ok={r['ok']} k={r['k']} d={r['d']} wall={r['wall']}s ({r['why']})", flush=True)
        all_rows.extend(rows)
    out = ROOT / "research/xltw_curve.json"
    out.write_text(json.dumps(all_rows, indent=2))
    print(f"Salvo em {out}")


if __name__ == "__main__":
    main()
