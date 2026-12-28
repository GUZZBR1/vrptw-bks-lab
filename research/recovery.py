"""Os métodos recuperam melhorias que SABEMOS existir? Cada caso: as rotas do bloco de um passo histórico,
isoladas como subproblema, partindo das rotas antigas; o gabarito são as rotas novas.
Controles: rotas públicas estragadas por poucos movimentos (recuperação fácil)."""
import json, random, subprocess, sys, tempfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
R = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R / "harness"))
import verify as v
H = Path(sys.argv[1]) if len(sys.argv) > 1 else None
LIMIT, SEEDS, W = 30, (1, 2), R / "research/cases"

def blocks(A, B):
    As, Bs = {tuple(r) for r in A}, {tuple(r) for r in B}
    old, new = [list(r) for r in As - Bs], [list(r) for r in Bs - As]
    par = list(range(len(old) + len(new)))
    def f(a):
        while par[a] != a:
            par[a] = par[par[a]]; a = par[a]
        return a
    owner = {c: i for i, r in enumerate(old) for c in r}
    for j, r in enumerate(new):
        for c in r:
            par[f(len(old) + j)] = f(owner[c])
    g = defaultdict(lambda: ([], []))
    for i, r in enumerate(old): g[f(i)][0].append(r)
    for j, r in enumerate(new): g[f(len(old) + j)][1].append(r)
    return list(g.values())

def write_case(cid, I, old, new, kind):
    ids = [0] + [c for r in old for c in r]
    pos = {c: i for i, c in enumerate(ids)}
    text = [f"NAME : {cid}", "TYPE : VRPTW", f"DIMENSION : {len(ids)}", f"VEHICLES : {len(old)}", f"CAPACITY : {I['Q']}",
            "EDGE_WEIGHT_TYPE : EUC_2D"]
    for sec, row in (("NODE_COORD_SECTION", lambda c: "%d %d" % tuple(I["xy"][c])), ("DEMAND_SECTION", lambda c: str(I["q"][c])),
                     ("SERVICE_TIME_SECTION", lambda c: str(I["s"][c])), ("TIME_WINDOW_SECTION", lambda c: "%d %d" % tuple(I["tw"][c]))):
        text += [sec] + [f"{k + 1} {row(c)}" for k, c in enumerate(ids)]
    (W / f"{cid}.vrp").write_text("\n".join(text + ["DEPOT_SECTION", "1", "-1", "EOF"]) + "\n")
    sub = lambda rs: [[pos[c] for c in r] for r in rs]
    J = v.read_instance(W / f"{cid}.vrp")
    a, b = v.check(J, sub(old)), v.check(J, sub(new))
    assert a[0] and b[0], (cid, a, b)
    (W / f"{cid}.old.sol").write_text(v.format_solution(sub(old), a[2]))
    return dict(id=cid, kind=kind, rotas=len(old), clientes=len(ids) - 1, antigo=a[1:3], alvo=b[1:3], init=sub(old))

def make_cases():
    W.mkdir(exist_ok=True)
    rng, found = random.Random(7), defaultdict(list)
    for name in sorted({p.name.rsplit("_", 1)[0] for p in H.glob("*.sol")}):
        I = v.read_instance(R / f"data/xtw/{name}.vrp")
        sols, k = [], 0
        while (p := H / f"{name}_{k}.sol").exists():
            sols.append(v.parse_solutions(p.read_text())); k += 1
        for step, (new, old) in enumerate(zip(sols, sols[1:])):
            for o, n in blocks(old, new):
                d = lambda rs: sum(v.dist(I["xy"][a], I["xy"][b]) for r in rs for a, b in zip([0] + r, r + [0]))
                if len(o) == len(n) and 2 <= len(o) <= 16 and d(n) < d(o):
                    found[name].append((I, o, n, f"{name}-s{step}-{len(found[name])}"))
    pick = [rng.choice(found[n]) for n in rng.sample(sorted(found), min(36, len(found)))]
    cases = [write_case(cid, I, o, n, "histórico") for I, o, n, cid in pick]
    # controles: as mesmas rotas-alvo com três trocas viáveis que pioram
    for I, o, n, cid in pick[:8]:
        worse, done = [list(r) for r in n], 0
        for i, r in enumerate(worse):
            for j in range(len(r) - 1):
                c = r[:j] + [r[j + 1], r[j]] + r[j + 2:]
                if v.check(I, [c])[2:] and all(x <= I["Q"] for x in [sum(I["q"][y] for y in c)]):
                    J = I; t, p_, ok = J["tw"][0][0], 0, True
                    for y in c:
                        t = max(t + J["s"][p_] + v.dist(J["xy"][p_], J["xy"][y]), J["tw"][y][0]); ok &= t <= J["tw"][y][1]; p_ = y
                    ok &= t + J["s"][p_] + v.dist(J["xy"][p_], J["xy"][0]) <= J["tw"][0][1]
                    if ok:
                        worse[i] = c; done += 1; break
            if done == 3: break
        cases.append(write_case("ctrl-" + cid, I, worse, n, "controle"))
    return cases

def run(job):
    case, method, seed = job
    cid = case["id"]
    J = v.read_instance(W / f"{cid}.vrp")
    if method == "sisr":
        out = subprocess.run([str(R / "bin/solver"), str(W / f"{cid}.vrp"), str(LIMIT), str(seed), "--init", str(W / f"{cid}.old.sol"),
                              "--t0", "30"], capture_output=True, text=True).stdout
        sol = v.parse_solutions(out)
    else:
        import pyvrp
        from pyvrp.stop import MaxRuntime
        data = pyvrp.read(W / f"{cid}.vrp", round_func="round")
        res = pyvrp.solve(data, MaxRuntime(LIMIT), seed=seed, display=False,  # clientes do PyVRP começam em 0
                          initial_solution=pyvrp.Solution(data, [[c - 1 for c in r] for r in case["init"]]))
        sol = [[a.idx + 1 for a in r if a.is_client()] for r in res.best.routes()]
    ok, k, d, why = v.check(J, sol)
    return dict(id=cid, kind=case["kind"], method=method, seed=seed, ok=ok, k=k, d=d, why=why, rotas=case["rotas"],
                antigo=case["antigo"], alvo=case["alvo"])

if __name__ == "__main__":
    cases = make_cases()
    jobs = [(c, m, s) for c in cases for m in ("sisr", "pyvrp") for s in SEEDS]
    with ProcessPoolExecutor(8) as ex:
        res = list(ex.map(run, jobs))
    json.dump(res, open(R / "research/recovery.json", "w"))
    for kind in ("controle", "histórico"):
        for m in ("sisr", "pyvrp"):
            rs = [r for r in res if r["method"] == m and r["kind"] == kind]
            val = [r for r in rs if r["ok"]]
            better = sum((r["k"], r["d"]) < tuple(r["antigo"]) for r in val)
            full = sum((r["k"], r["d"]) <= tuple(r["alvo"]) for r in val)
            gain = sum(r["antigo"][1] - min(r["d"], r["antigo"][1]) for r in val if r["k"] == r["antigo"][0])
            known = sum(r["antigo"][1] - r["alvo"][1] for r in val)
            print(f"{kind:9s} {m:5s}: {len(rs)} execuções ({len(rs) - len(val)} inválidas) | melhorou {better} | alcançou o gabarito {full} | ganho recuperado {100 * gain / max(1, known):.0f}%")
