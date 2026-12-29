"""Roda o diagnóstico de frota (docs/PREREGISTRO_DIAG_FROTA.md) e resume os ramos.

  python research/fleet_diag/run.py --data ../../../data --out /tmp/diag [--budget 30 --seeds 8]
"""
import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from harness import verify  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--instances", default="xtw/XTW-n701,xtw/XTW-n1001,xltw_test/XLTW-Test-n2028,xltw_test/XLTW-Test-n2727")
    ap.add_argument("--cores", default="0,2;4,6;8,10;12,14", help="um grupo por instância")
    ap.add_argument("--budget", default="30")
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--seed", default="31")
    a = ap.parse_args()
    a.out.mkdir(parents=True)  # recusa sobrescrever
    exe = a.out / "solver"
    subprocess.run(["g++", "-O3", "-march=x86-64-v3", "-std=c++17", "-DFLEET_DIAG",
                    ROOT / "workspace/exp/champion_seq.cpp", "-o", exe], check=True, timeout=300)
    jobs = []
    for name, cores in zip(a.instances.split(","), a.cores.split(";")):
        path = a.data / f"{name}.vrp"
        inst = verify.read_instance(path)
        n = sum(1 for l in path.read_text().split("DEMAND_SECTION")[1].split("DEPOT")[0].splitlines()
                if len(l.split()) == 2) - 1
        d = a.out / path.stem
        d.mkdir()
        env = {**os.environ, "TEL_OUT": str(d / "tel.jsonl"), "DIAG_DIR": str(d), "DIAG_CORES": cores,
               "DIAG_BUDGET": a.budget, "DIAG_SEEDS": str(a.seeds)}
        jobs.append((path.stem, inst, d, subprocess.Popen(
            ["taskset", "-c", cores.split(",")[0], exe, path, f"{1.8 * n:g}", a.seed], env=env,
            stdout=open(d / "out.sol", "w"), stderr=open(d / "err.log", "w"))))
    summary = {}
    for name, inst, d, p in jobs:
        p.wait(timeout=3600)
        rows = [json.loads(l) for l in open(d / "tel.jsonl")]
        stall = next((r for r in rows if r["tipo"] == "travou"), None)
        att = [r for r in rows if r["tipo"] == "tentativa"]
        s = {"travou": stall, "tentativa_travada": att[-1], "trocas": sum(r["fim"] == "troca" for r in att), "ramos": {}}
        for b in "ABCD":
            r = [json.loads(q.read_text()) for q in sorted(d.glob(f"{b}*.json"))]
            assert stall is None or len(r) == a.seeds, f"{name} {b}: {len(r)} ramos"
            for x in r:
                if x["cortou"]:
                    ok, k, dist, why = verify.check(inst, verify.parse_solutions(
                        (d / f"{b}{x['semente']}.sol").read_text()))
                    assert ok and k == x["k"] and dist == x["dist"] and k < stall["k"], (name, b, x, why)
            s["ramos"][b] = r
        summary[name] = s
        if stall:
            print(f"\n{name}: travou em k={stall['k']} com {stall['sobra']} sem lugar, v={stall['v']:.1f} s; "
                  f"<=12 em {att[-1]['frac12']:.0%} da tentativa; trocas {s['trocas']}")
            for b, r in s["ramos"].items():
                cut = sorted(x["v"] for x in r if x["cortou"])
                print(f"  {b}: cortes {len(cut)}/{len(r)}  tempos {[round(v, 1) for v in cut]}  "
                      f"min sem lugar {sorted(x['min'] for x in r)}")
        else:
            print(f"\n{name}: nao travou")
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
