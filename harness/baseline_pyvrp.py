"""Referência externa: PyVRP (HGS/ILS de código aberto) nas mesmas instâncias, tempo e núcleos.

    python harness/baseline_pyvrp.py tempo sementes inst [inst ...]
Cada solução passa pelo mesmo verify.check. Frota hierárquica via custo fixo alto por veículo.
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from pathlib import Path

import pyvrp
from pyvrp import Model
from pyvrp.stop import MaxRuntime

import verify

ROOT = Path(__file__).resolve().parent.parent


def solve(job):
    name, seed, limit, core = job
    os.sched_setaffinity(0, {core})
    inst = verify.read_instance(ROOT / "data" / "xtw" / f"{name}.vrp")
    m = Model()
    locs = [m.add_location(x, y) for x, y in inst["xy"]]
    horizon = inst["tw"][0][1]
    depot = m.add_depot(locs[0], tw_early=0, tw_late=horizon)
    for i in range(1, inst["n"] + 1):
        m.add_client(locs[i], delivery=inst["q"][i], service_duration=inst["s"][i],
                     tw_early=inst["tw"][i][0], tw_late=inst["tw"][i][1])
    m.add_vehicle_type(num_available=inst["n"], capacity=inst["Q"], start_depot=depot, end_depot=depot,
                       fixed_cost=10**6, tw_early=0, tw_late=horizon)
    for i, a in enumerate(inst["xy"]):
        for j, b in enumerate(inst["xy"]):
            if i != j:
                d = verify.dist(a, b)
                m.add_edge(locs[i], locs[j], distance=d, duration=d)
    res = m.solve(stop=MaxRuntime(limit), seed=seed, display=False, collect_stats=False)
    routes = []
    for r in res.best.routes():
        visits = [a.idx + 1 for a in r if a.is_client()]
        if visits:
            routes.append(visits)
    ok, k, d, why = verify.check(inst, routes)
    return dict(instance=name, seed=seed, time=limit, feasible=ok, routes=k, distance=d, reason=why)


if __name__ == "__main__":
    limit, seeds, names = float(sys.argv[1]), int(sys.argv[2]), sys.argv[3:]
    jobs = [(n, s, limit) for n in names for s in range(1, seeds + 1)]
    with ProcessPoolExecutor(8, max_tasks_per_child=1) as ex:
        rows = list(ex.map(solve, [(*j, i % 8) for i, j in enumerate(jobs)], chunksize=1))
    out = ROOT / "results" / "baseline_pyvrp.json"
    out.write_text(json.dumps(dict(pyvrp=version("pyvrp"), rows=rows), indent=0))
    for r in rows:
        print(r["instance"], r["seed"], r["feasible"], r["routes"], r["distance"])
