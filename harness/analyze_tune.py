#!/usr/bin/env python3
"""Analisa results/tune_dec.jsonl: correlação entre fidelidades e simulação de ASHA e racing."""
import json, random, sys
from collections import defaultdict
from pathlib import Path
ROOT = Path(__file__).parent.parent
pub = json.load(open(ROOT / "data/xtw_bks_table.json"))
T = defaultdict(dict)          # T[lim][(cfg,inst)] = custo (%)
P = {}
for l in open(sys.argv[1]):
    r = json.loads(l)
    b = pub[r["inst"]]
    assert r["ok"]
    # uma rota a mais pesa 1%: ordem lexicográfica na prática
    T[r["lim"]][r["cfg"], r["inst"]] = 100 * (r["dist"] / b["distance"] - 1) + (r["routes"] - b["routes"])
    P[r["cfg"]] = r["params"]
lo, hi = sorted(T)
C = sorted(P); I = sorted({i for _, i in T[hi]})
# posto médio por instância (imune à escala de cada instância)
def meanrank(lim, cfgs, inst):
    s = dict.fromkeys(cfgs, 0.0)
    for i in inst:
        o = sorted(cfgs, key=lambda c: T[lim][c, i])
        for k, c in enumerate(o):
            s[c] += k / len(inst)
    return s
def spearman(a, b):
    ra = {c: k for k, c in enumerate(sorted(C, key=a.get))}
    rb = {c: k for k, c in enumerate(sorted(C, key=b.get))}
    n = len(C)
    return 1 - 6 * sum((ra[c] - rb[c]) ** 2 for c in C) / (n * (n * n - 1))
full_lo, full_hi = meanrank(lo, C, I), meanrank(hi, C, I)
best = min(C, key=full_hi.get)
print(f"Spearman {lo:.0f}s x {hi:.0f}s: {spearman(full_lo, full_hi):.2f}")
print("melhor em", hi, "s:", best, P[best])
print(f"padrão (cfg 0): posto {sorted(C, key=full_hi.get).index(0) + 1} de {len(C)}")
mean = lambda lim, c: sum(T[lim][c, i] for i in I) / len(I)
print("custo médio %%  padrão %.3f  melhor %.3f" % (mean(hi, 0), mean(hi, best)))

def racing(rng, lim, minb=4):
    alive = list(C); used = 0; seen = []
    order = I[:]; rng.shuffle(order)
    for i in order:
        seen.append(i); used += len(alive) * lim
        if len(seen) >= minb and len(alive) > 1:
            top = min(alive, key=meanrank(lim, alive, seen).get)
            keep = []
            for c in alive:
                w = sum(T[lim][c, j] < T[lim][top, j] for j in seen)
                l = sum(T[lim][c, j] > T[lim][top, j] for j in seen)
                n = w + l
                from math import comb
                p = sum(comb(n, k) for k in range(w + 1)) / 2 ** n if n else 1
                if c == top or p > 0.1:
                    keep.append(c)
            alive = keep
    return min(alive, key=meanrank(lim, alive, seen).get), used

def halving(rng, eta=3):
    order = I[:]; rng.shuffle(order)
    alive = list(C); used = 0
    for lim, k in ((lo, 4), (lo, len(I)), (hi, len(I))):
        inst = order[:k]; used += len(alive) * k * lim
        s = meanrank(lim, alive, inst)
        if (lim, k) != (hi, len(I)):
            alive = sorted(alive, key=s.get)[: max(2, len(alive) // eta)]
    return min(alive, key=s.get), used

total = len(C) * len(I) * hi
for name, f in (("completa na fidelidade baixa", lambda r: (min(C, key=full_lo.get), len(C) * len(I) * lo)),
                ("racing na baixa", lambda r: racing(r, lo)), ("racing na alta", lambda r: racing(r, hi)),
                ("halving sucessivo multi-fidelidade", halving)):
    res = [f(random.Random(s)) for s in range(200)]
    cost = sum(mean(hi, c) for c, _ in res) / len(res)
    print(f"{name:38s} orçamento {sum(u for _, u in res) / len(res) / total:5.1%}  custo da escolhida {cost:.3f}%  acerta a melhor {sum(c == best for c, _ in res) / 2:.0f}%")
