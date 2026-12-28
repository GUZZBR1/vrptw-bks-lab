"""Os blocos entre recordes são indivisíveis? Decompõe cada um em ciclos/caminhos alternados de arcos
(como os AB-ciclos do EAX) e aplica um de cada vez: quais são viáveis e melhoram sozinhos?"""
import json, sys
from collections import defaultdict
from pathlib import Path
R = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R / "harness")); sys.path.insert(0, str(R / "research"))
import verify as v
H = Path(sys.argv[1])

arcs = lambda sol: {(a, b) for r in sol for a, b in zip([0] + r, r + [0])}

def components(rem, add):
    par = {}
    def f(x):
        par.setdefault(x, x)
        while par[x] != x:
            par[x] = par[par[x]]; x = par[x]
        return x
    key = lambda kind, c, arc: (kind, c) if c else (kind, "dep", arc)  # o depósito não une componentes
    for sign, S in ((0, rem), (1, add)):
        for a, b in S:
            o, i = key("o", a, (sign, a, b)), key("i", b, (sign, a, b))
            par[f(o)] = f(i)
    g = defaultdict(lambda: (set(), set()))
    for sign, S in ((0, rem), (1, add)):
        for a, b in S:
            g[f(key("o", a, (sign, a, b)))][sign].add((a, b))
    return list(g.values())

def build(A, n):
    """rotas a partir do conjunto de arcos; None se não for um conjunto de caminhos completos"""
    succ, starts, pred = {}, [], set()
    for a, b in A:
        if b:
            if b in pred: return None
            pred.add(b)
        if a == 0: starts.append(b)
        elif a in succ: return None
        else: succ[a] = b
    sol, seen = [], 0
    for c in starts:
        r = []
        while c:
            r.append(c); seen += 1
            if seen > n or c not in succ: return None
            c = succ[c]
        sol.append(r)
    return sol if seen == n else None

def evaluate(I, A):
    sol = build(A, I["n"])
    if sol is None: return None
    ok, k, d, _ = v.check(I, sol)
    return (k, d) if ok else None

res = []
for name in sorted({p.name.rsplit("_", 1)[0] for p in H.glob("*.sol")}):
    I = v.read_instance(R / f"data/xtw/{name}.vrp")
    sols = []
    k = 0
    while (p := H / f"{name}_{k}.sol").exists():
        sols.append(v.parse_solutions(p.read_text())); k += 1
    for new, old in zip(sols, sols[1:]):
        o, nw = v.check(I, old)[1:3], v.check(I, new)[1:3]
        if not (o[0] == nw[0] and nw[1] < o[1]): continue
        cur, target = arcs(old), arcs(new)
        value = o
        comps = components(cur - target, target - cur)
        used, sizes, progress = [False] * len(comps), [], True
        while progress:                      # aplica, um a um, todo pedaço que sozinho é viável e melhora
            progress = False
            for i, (rem, add) in enumerate(comps):
                if used[i]: continue
                cand = (cur - rem) | add
                e = evaluate(I, cand)
                if e and e < value:
                    cur, value, used[i], progress = cand, e, True, True
                    sizes.append(len(add))
        res.append(dict(inst=name, total=o[1] - nw[1], peças=len(comps), aplicadas=len(sizes), tam=sizes,
                        obtido=o[1] - value[1], resto_arcos=len(target - cur), arcos=len(target - arcs(old))))
json.dump(res, open(R / "research/atoms.json", "w"))
q = lambda x, p: sorted(x)[min(len(x) - 1, int(p * len(x)))] if x else 0
print("passos analisados:", len(res))
print("ganho total obtido por peças aplicáveis sozinhas: %.0f%% (pode passar de 100%% se o resto piora)" % (100 * sum(r["obtido"] for r in res) / sum(r["total"] for r in res)))
sz = [s for r in res for s in r["tam"]]
print("peças aplicáveis e que melhoram: %d | arcos por peça: mediana %d, p75 %d, p90 %d, máx %d" % (len(sz), q(sz, .5), q(sz, .75), q(sz, .9), max(sz)))
for lim in (3, 6, 12):
    print("  parcela das peças com ≤%d arcos: %.0f%%" % (lim, 100 * sum(s <= lim for s in sz) / len(sz)))
full = sum(r["obtido"] >= 0.9 * r["total"] for r in res)
none = sum(r["obtido"] == 0 for r in res)
print(f"passos explicados ≥90% por peças independentes: {full}/{len(res)} | nenhum pedaço aplicável sozinho: {none}/{len(res)}")
h = [max(r["tam"]) for r in res if r["obtido"] >= 0.9 * r["total"] and r["tam"]]
print("nesses, maior peça necessária (arcos): mediana %d, p90 %d" % (q(h, .5), q(h, .9)))
