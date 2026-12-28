import json, sys, random, itertools
from collections import Counter
from pathlib import Path
R = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R / "harness")); sys.path.insert(0, str(R / "research"))
import verify as v
H = Path(sys.argv[1])
src = (R / "research/atoms.py").read_text().split("res = []")[0]
exec(src)

def why(I, A):
    sol = build(A, I["n"])
    if sol is None: return "subciclo", None
    ok, k, d, reason = v.check(I, sol)
    if ok: return "viável", (k, d)
    load = any(sum(I["q"][c] for c in r) > I["Q"] for r in sol)
    return ("capacidade" if load else "janela de tempo"), None

# controle positivo: duas perturbações independentes e viáveis têm de ser separadas
rng = random.Random(1); ctrl = []
for name in ("XTW-n979", "XTW-n502", "XTW-n716"):
    I = v.read_instance(R / f"data/xtw/{name}.vrp")
    best = v.parse_solutions((R / f"data/xtw_bks/{name}.sol").read_text())
    worse = [list(r) for r in best]; done = 0
    for i in rng.sample(range(len(worse)), len(worse)):
        r = worse[i]
        for j in range(len(r) - 1):
            c = r[:j] + [r[j + 1], r[j]] + r[j + 2:]
            if v.check(I, [c if k == i else worse[k] for k in range(len(worse))])[0]:
                worse[i] = c; done += 1; break
        if done == 2: break
    cur, tgt, val = arcs(worse), arcs(best), v.check(I, worse)[1:3]
    comps = components(cur - tgt, tgt - cur)
    alone = sum((e := evaluate(I, (cur - a) | b)) is not None and e < val for a, b in comps)
    ctrl.append((name, len(comps), alone))
print("controle (peças, peças que melhoram sozinhas), esperado (2, 2):", ctrl)

single, pairs_found, ncomp, tested = Counter(), 0, [], 0
for name in sorted({p.name.rsplit("_", 1)[0] for p in H.glob("*.sol")}):
    I = v.read_instance(R / f"data/xtw/{name}.vrp")
    sols = []; k = 0
    while (p := H / f"{name}_{k}.sol").exists():
        sols.append(v.parse_solutions(p.read_text())); k += 1
    for new, old in zip(sols, sols[1:]):
        o, nw = v.check(I, old)[1:3], v.check(I, new)[1:3]
        if not (o[0] == nw[0] and nw[1] < o[1]): continue
        cur, tgt = arcs(old), arcs(new)
        comps = components(cur - tgt, tgt - cur); ncomp.append(len(comps))
        good = False
        for rem, add in comps:
            kind, val = why(I, (cur - rem) | add)
            if kind == "viável": kind = "viável e melhora" if val < o else "viável mas não melhora"
            single[kind] += 1; good |= kind == "viável e melhora"
        if not good and 2 <= len(comps) <= 80:
            tested += 1
            for (r1, a1), (r2, a2) in itertools.combinations(comps, 2):
                e = evaluate(I, (cur - r1 - r2) | a1 | a2)
                if e and e < o and e != nw:
                    pairs_found += 1; break
ncomp.sort()
print("peças por passo: mediana %d, p25 %d, p75 %d | passos com 1 peça só: %d de %d" % (ncomp[len(ncomp)//2], ncomp[len(ncomp)//4], ncomp[3*len(ncomp)//4], ncomp.count(1), len(ncomp)))
tot = sum(single.values())
print("cada peça aplicada sozinha:", {k: f"{100*n/tot:.0f}%" for k, n in single.most_common()})
print(f"passos sem peça boa: em {pairs_found} de {tested} testados, algum PAR (menor que o passo) é viável e melhora")
