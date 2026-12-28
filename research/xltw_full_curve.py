"""Fase 2/3: curva completa do SISR (research/sisr_trace) até o orçamento oficial (1.8 * n s) em XLTW-Test."""
import json
import math
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "harness"))
import procs  # noqa: E402
import verify  # noqa: E402

INSTANCES = [
    ("XLTW-Test-n1048.vrp", 1885),   # 1.8 * 1047 ≈ 1885s (~31 min)
    ("XLTW-Test-n2028.vrp", 3649),   # 1.8 * 2027 ≈ 3649s (~61 min)
    ("XLTW-Test-n5061.vrp", 9108),   # 1.8 * 5060 ≈ 9108s (~152 min)
    ("XLTW-Test-n10001.vrp", 18000), # 1.8 * 10000 = 18000s (300 min)
]
SEEDS = [1, 2]
SOLVER = ROOT / "research/sisr_trace"
OUT_DIR = ROOT / "research/xltw_full_curve"
PHYSICAL, _ = procs.physical_cpus()


def run_one(job):
    inst_name, limit, seed, core = job
    inst_path = ROOT / "data/xltw_test" / inst_name
    I = verify.read_instance(inst_path)
    lb_k = math.ceil(sum(I["q"][1:]) / I["Q"])
    tag = f"{inst_name.replace('.vrp', '')}_s{seed}"
    err_path = OUT_DIR / f"{tag}.trace.log"
    sol_path = OUT_DIR / f"{tag}.sol"
    t0 = time.monotonic()
    cmd = ["taskset", "-c", str(core), str(SOLVER), str(inst_path), str(limit), str(seed)]
    with open(sol_path, "w") as fsol, open(err_path, "w") as ferr:
        p = subprocess.run(cmd, stdout=fsol, stderr=ferr, text=True, timeout=limit + 300)
    wall = time.monotonic() - t0
    ok, k, d, why = verify.check(I, verify.parse_solutions(sol_path.read_text()))
    row = dict(instance=inst_name, n=I["n"], lb_k=lb_k, limit=limit, seed=seed,
               wall=round(wall, 2), ok=ok, k=k, d=d, why=why, trace=str(err_path.name))
    (OUT_DIR / f"{tag}.json").write_text(json.dumps(row, indent=2))
    print(f"DONE {tag} (limit={limit}s): ok={ok} k={k} d={d} wall={wall:.1f}s ({why})", flush=True)
    return row


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    jobs = []
    for idx, ((inst, limit), seed) in enumerate((x, s) for x in INSTANCES for s in SEEDS):
        jobs.append((inst, limit, seed, PHYSICAL[idx % len(PHYSICAL)]))
    print(f"Iniciando {len(jobs)} trajetórias completas em {len(PHYSICAL)} núcleos físicos...", flush=True)
    with ThreadPoolExecutor(max_workers=len(PHYSICAL)) as ex:
        rows = list(ex.map(run_one, jobs))
    summary = OUT_DIR / "summary.json"
    summary.write_text(json.dumps(rows, indent=2))
    print(f"Concluído! Resumo salvo em {summary}", flush=True)


if __name__ == "__main__":
    main()
