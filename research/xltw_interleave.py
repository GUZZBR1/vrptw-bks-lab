"""Experimento pareado (300 s): baseline (--interleave 0) vs alternância fleet<->SA (--interleave 1)
usando o mesmo binário instrumentado research/sisr_trace em 4 instâncias XLTW-Test x 2 sementes."""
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
    "XLTW-Test-n1048.vrp",
    "XLTW-Test-n2028.vrp",
    "XLTW-Test-n5061.vrp",
    "XLTW-Test-n10001.vrp",
]
LIMIT = 300
SEEDS = [1, 2]
SOLVER = ROOT / "research/sisr_trace"
OUT_DIR = ROOT / "research/xltw_interleave_300s"
PHYSICAL, _ = procs.physical_cpus()


def run_one(job):
    mode, inst_name, seed, core = job
    inst_path = ROOT / "data/xltw_test" / inst_name
    I = verify.read_instance(inst_path)
    tag = f"{mode}_{inst_name.replace('.vrp', '')}_s{seed}"
    err_path = OUT_DIR / f"{tag}.trace.log"
    sol_path = OUT_DIR / f"{tag}.sol"
    cmd = ["taskset", "-c", str(core), str(SOLVER), str(inst_path), str(LIMIT), str(seed),
           "--interleave", "1" if mode == "interleave" else "0"]
    t0 = time.monotonic()
    with open(sol_path, "w") as fsol, open(err_path, "w") as ferr:
        subprocess.run(cmd, stdout=fsol, stderr=ferr, text=True, timeout=LIMIT + 60)
    wall = time.monotonic() - t0
    ok, k, d, why = verify.check(I, verify.parse_solutions(sol_path.read_text()))
    row = dict(mode=mode, instance=inst_name, n=I["n"], seed=seed, limit=LIMIT,
               wall=round(wall, 2), ok=ok, k=k, d=d, why=why, trace=err_path.name)
    print(f"  {tag}: ok={ok} k={k} d={d} wall={wall:.1f}s ({why})", flush=True)
    return row


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_rows = []
    for mode in ("baseline", "interleave"):
        jobs = [(mode, inst, seed, PHYSICAL[idx % len(PHYSICAL)])
                for idx, (inst, seed) in enumerate((i, s) for i in INSTANCES for s in SEEDS)]
        print(f"=== Rodando {mode} (8 jobs x {LIMIT}s em {len(PHYSICAL)} núcleos físicos) ===", flush=True)
        with ThreadPoolExecutor(max_workers=len(PHYSICAL)) as ex:
            rows = list(ex.map(run_one, jobs))
        all_rows.extend(rows)
    (OUT_DIR / "summary.json").write_text(json.dumps(all_rows, indent=2))
    print(f"Salvo em {OUT_DIR / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
