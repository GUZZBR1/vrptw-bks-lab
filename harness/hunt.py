#!/usr/bin/env python3
"""Caça a melhorias pelo juiz: braços com o MESMO orçamento nas maiores instâncias abertas.
Uso: hunt.py ROTULO n_instancias tempo init braco[,braco] [sementes]"""
import json, random, socket, sys
from pathlib import Path
ROOT = Path(__file__).parent.parent

def call(**req):
    with socket.socket(socket.AF_UNIX) as s:
        s.connect(str(ROOT / "ipc/judge.sock"))
        s.sendall((json.dumps(req) + "\n").encode())
        r = json.loads(s.makefile().readline())
    if "erro" in r:
        raise SystemExit(r["erro"])
    return r["ok"]

ARMS = {"classico": ("core/sisr.cpp", ["--warmfleet", "1", "--fleet", "0.3", "--t0", "30"]),
        "decomposto": ("workspace/solver_dec.cpp", [])}

def main():
    label, k, limit, init, arms, *rest = sys.argv[1:]
    pub = json.load(open(ROOT / "data/xtw_bks_table.json"))
    names = sorted((n for n, v in pub.items() if not v["optimal"]), key=lambda n: -int(n.split("-n")[1]))[:int(k)]
    for a in arms.split(","):
        source, args = ARMS[a]
        jobs = [dict(instance=n, time=float(limit), seed=random.SystemRandom().randrange(1, 2**31), args=args,
                     init=init, label=f"{label}-{a}") for n in names for _ in range(int(rest[0]) if rest else 1)]
        res = call(op="evaluate", jobs=jobs, source=source)
        bad = [r for r in res if not r.get("feasible")]
        won = [r for r in res if r.get("beats_public")]
        print(a, "execuções", len(res), "inviáveis", len(bad), "superam a pública", len(won), flush=True)
        for r in won:
            p = pub[r["instance"]]
            print(f"  {r['instance']}: {r['routes']}/{r['distance']}  (pública {p['routes']}/{p['distance']})  id {r['id']}", flush=True)

if __name__ == "__main__":
    main()
