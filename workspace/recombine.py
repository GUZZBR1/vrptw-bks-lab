"""Recombinação exata: escolhe, entre as rotas já vistas, a melhor partição dos clientes (HiGHS).

Ferramenta do agente (roda no REPL). O resultado só vale depois de passar por `submit`.
  recombine("XTW-n502", time_limit=60) -> (caminho do arquivo, nº de rotas, distância)
"""
from pathlib import Path

import highspy
import numpy as np

import verify

ROOT = Path(__file__).resolve().parent.parent
BIG = 10**6  # cada rota custa BIG: primeiro menos veículos, depois menor distância


def load_columns(name, extra_files=()):
    cols = {}

    def add(dist, route):
        key = frozenset(route)
        if key not in cols or dist < cols[key][0]:
            cols[key] = (dist, route)

    for f in (ROOT / "results" / "pools" / name).glob("*.txt"):
        for line in f.read_text().splitlines():
            d, *route = map(int, line.split())
            add(d, route)
    inst = verify.read_instance(next((ROOT / "data").glob(f"*/{name}.vrp")))
    best_file = ROOT / "results" / "best" / f"{name}.sol"
    start = []
    for i, f in enumerate([best_file, *extra_files]):
        if Path(f).exists():
            for route in verify.parse_solutions(Path(f).read_text()) or []:
                pts = [inst["xy"][c] for c in [0, *route, 0]]
                add(sum(verify.dist(a, b) for a, b in zip(pts, pts[1:])), route)
                if i == 0:
                    start.append(frozenset(route))
    return inst, cols, start


def solver(n, cost, routes, integer, time_limit):
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", 1)
    h.setOptionValue("time_limit", float(time_limit))
    inf = highspy.kHighsInf
    for _ in range(n):
        h.addRow(1.0, 1.0, 0, [], [])
    starts = np.cumsum([0] + [len(r) for r in routes[:-1]]).astype(np.int32)
    index = np.fromiter((c - 1 for r in routes for c in r), np.int32)
    m = len(routes)
    h.addCols(m, np.array(cost, float), np.zeros(m), np.ones(m) if integer else np.full(m, inf),
              len(index), starts, index, np.ones(len(index)))
    if integer:
        h.changeColsIntegrality(m, np.arange(m, dtype=np.int32), np.array([highspy.HighsVarType.kInteger] * m))
    return h


def recombine(name, time_limit=60, max_cols=30000, extra_files=()):
    inst, cols, start = load_columns(name, extra_files)
    keys = list(cols)
    cost = [BIG + cols[k][0] for k in keys]
    routes = [cols[k][1] for k in keys]
    if len(keys) > max_cols:
        # filtra pelas colunas de menor custo reduzido na relaxação linear
        lp = solver(inst["n"], cost, routes, False, time_limit)
        lp.run()
        dual = np.array(lp.getSolution().row_dual)
        if len(dual) == inst["n"]:
            reduced = [c - dual[np.array(r) - 1].sum() for c, r in zip(cost, routes)]
            must = set(start)
            order = sorted(range(len(keys)), key=lambda i: (keys[i] not in must, reduced[i]))[:max_cols]
            keys, cost, routes = [keys[i] for i in order], [cost[i] for i in order], [routes[i] for i in order]
    h = solver(inst["n"], cost, routes, True, time_limit)
    h.setOptionValue("mip_rel_gap", 0.0)
    if start:
        chosen = set(start)
        value = highspy.HighsSolution()
        value.col_value = [1.0 if k in chosen else 0.0 for k in keys]
        value.value_valid = True
        h.setSolution(value)
    h.run()
    x = h.getSolution().col_value
    picked = [routes[i] for i, v in enumerate(x) if v > 0.5]
    ok, k, d, why = verify.check(inst, picked)
    if not ok:
        return None, 0, 0
    out = ROOT / "workspace" / "recombined" / f"{name}.sol"
    out.parent.mkdir(exist_ok=True)
    out.write_text(verify.format_solution(picked, d))
    return str(out.relative_to(ROOT)), k, d
