"""Estrutura das soluções: alcance das listas de vizinhos, diferença para a pública, consenso e frota.
Usa só dados públicos e soluções já gravadas (results/bench_unseen.jsonl). Nenhuma otimização."""
import json, math, sys
from collections import defaultdict
from pathlib import Path
R = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R / "harness"))
import verify as v
T = json.load(open(R / "data/xtw_bks_table.json"))
sealed = set(json.load(open(R / "sealed/sealed.json"))["instances"])
OPEN = [n for n, x in T.items() if not x["optimal"] and n not in sealed]

def load(n):
    I = v.read_instance(R / f"data/xtw/{n}.vrp")
    I["D"] = [[v.dist(a, b) for b in I["xy"]] for a in I["xy"]]
    return I

def ranks(I):
    """posto de j na lista de vizinhos de i, com a mesma proximidade do solver (distância + janelas)"""
    D, s, tw, N = I["D"], I["s"], I["tw"], len(I["q"])
    def prox(i, j):
        d = D[i][j]
        return d + 0.2 * max(0, tw[j][0] - s[i] - d - tw[i][1]) + max(0, tw[i][0] + s[i] + d - tw[j][1])
    out = {}
    for i in range(1, N):
        order = sorted(range(1, N), key=lambda j: -1 if i == j else min(prox(i, j), prox(j, i)))
        out[i] = {j: k for k, j in enumerate(order)}   # k=0 é o próprio i
    return out

def edges(sol):
    return {frozenset(p) if 0 not in p else p for r in sol for p in zip([0] + r, r + [0])}

def sol_of(text):
    return v.parse_solutions(text)

# ---- 1. granularidade: o solver consegue enxergar as arestas da pública? ----
tot = defaultdict(int); info = {}
for n in OPEN:
    I = load(n); rk = ranks(I); pub = sol_of((R / f"data/xtw_bks/{n}.sol").read_text())
    for r in pub:
        for i, c in enumerate(r):
            adj = [x for x in (r[i - 1] if i else 0, r[i + 1] if i + 1 < len(r) else 0) if x]
            tot["clientes"] += 1
            for g in (10, 39, 99):
                tot[f"cego{g}"] += bool(adj) and all(rk[c][x] > g for x in adj)
            for x in adj:
                tot["arcos"] += 1; tot["a10"] += rk[c][x] <= 10; tot["a39"] += rk[c][x] <= 39
    info[n] = dict(I=I, rk=rk, pub=pub)
print("== 1. vizinhança (66 abertas, soluções públicas)")
print("adjacências dentro dos 10 / 39 vizinhos mais próximos: %.1f%% / %.1f%%" % (100 * tot["a10"] / tot["arcos"], 100 * tot["a39"] / tot["arcos"]))
for g in (10, 39, 99):
    print(f"clientes sem NENHUM vizinho de rota entre os {g} mais próximos: {100 * tot[f'cego{g}'] / tot['clientes']:.2f}%")

# ---- 2 e 3. diferença das nossas e consenso entre execuções independentes ----
runs = defaultdict(list)
for l in open(R / "results/bench_unseen.jsonl"):
    x = json.loads(l); runs[x["inst"]].append(sol_of(x["sol"]))
agg = defaultdict(list)
for n, sols in runs.items():
    if n in sealed: continue
    I = info[n]["I"] if n in info else load(n)
    rk = info[n]["rk"] if n in info else ranks(I)
    pub = info[n]["pub"] if n in info else sol_of((R / f"data/xtw_bks/{n}.sol").read_text())
    P = edges(pub); E = [edges(s) for s in sols]
    inner = lambda S: {e for e in S if isinstance(e, frozenset)}
    for s, e in zip(sols, E):
        agg["overlap"].append(len(e & P) / len(P))
        miss = [tuple(x) for x in inner(P - e)]
        hit = [tuple(x) for x in inner(P & e)]
        far = lambda L: sum(min(rk[a][b], rk[b][a]) > 10 for a, b in L) / max(1, len(L))
        agg["far_miss"].append(far(miss)); agg["far_hit"].append(far(hit))
        # componentes da diferença simétrica (ligando clientes por arestas que só uma das duas usa)
        par = {}
        def find(a):
            par.setdefault(a, a)
            while par[a] != a: par[a] = par[par[a]]; a = par[a]
            return a
        for x in inner(e ^ P):
            a, b = tuple(x); par[find(a)] = find(b)
        comp = defaultdict(list)
        for c in list(par): comp[find(c)].append(c)
        route_of = {c: k for k, r in enumerate(pub) for c in r}
        sizes = sorted(((len({route_of[c] for c in m}), len(m)) for m in comp.values()), reverse=True)
        total_diff = sum(m for _, m in sizes)
        agg["big_share"].append(sizes[0][1] / total_diff if sizes else 0)
        agg["big_routes"].append(sizes[0][0] / len(pub) if sizes else 0)
    cons = set.intersection(*E)
    agg["cons_cover"].append(len(cons & P) / len(P)); agg["cons_prec"].append(len(cons & P) / max(1, len(cons)))
m = lambda k: 100 * sum(agg[k]) / len(agg[k])
print(f"\n== 2. nossas soluções do zero (60 s) x pública: {len(agg['overlap'])} execuções, {len(agg['cons_prec'])} instâncias")
print("arestas da pública presentes: %.1f%%" % m("overlap"))
print("arestas internas além dos 10 vizinhos: entre as que ERRAMOS %.1f%%, entre as que acertamos %.1f%%" % (m("far_miss"), m("far_hit")))
print("maior componente conexa da diferença: %.1f%% dos clientes divergentes, tocando %.1f%% das rotas" % (m("big_share"), m("big_routes")))
print("\n== 3. consenso (arestas comuns às 6 execuções da instância)")
print("presentes na pública (precisão): %.1f%% | cobrem %.1f%% das arestas da pública" % (m("cons_prec"), m("cons_cover")))

# ---- 4. o que trava a frota ----
def l2(q, Q):
    best = -(-sum(q) // Q)
    for K in sorted({x for x in q if x <= Q // 2} | {0}):
        J1 = [x for x in q if x > Q - K]; J2 = [x for x in q if Q / 2 < x <= Q - K]; J3 = [x for x in q if K <= x <= Q / 2]
        best = max(best, len(J1) + len(J2) + max(0, -(-(sum(J3) - (len(J2) * Q - sum(J2))) // Q)))
    return best
def interval_lb(I):
    D, s, tw = I["D"], I["s"], I["tw"]; N = len(s)
    pts = sorted({tw[i][0] for i in range(1, N)} | {tw[i][1] + s[i] for i in range(1, N)})
    pts = pts[:: max(1, len(pts) // 120)]
    best = 0
    for x, a in enumerate(pts):
        for b in pts[x + 1:]:
            w = 0
            for i in range(1, N):   # serviço que obrigatoriamente cai dentro de [a,b]
                e, l = tw[i]
                w += max(0, min(s[i], b - a, e + s[i] - a, b - l))
            best = max(best, -(-w // (b - a)))
    return best
gain = defaultdict(int); slack = []
for n in OPEN:
    I = info[n]["I"]; q = I["q"][1:]; Q = I["Q"]; K = T[n]["routes"]
    cap = -(-sum(q) // Q); b2 = l2(q, Q); iv = interval_lb(I)
    assert max(b2, iv) <= K, (n, b2, iv, K)
    gain["cap"] += cap == K; gain["l2"] += max(cap, b2) == K; gain["todos"] += max(cap, b2, iv) == K
    gain["iv_maior"] += iv > max(cap, b2)
    if cap == K: slack.append((100 * (1 - sum(q) / (K * Q)), n))
slack.sort()
print(f"\n== 4. frota ({len(OPEN)} abertas): pública = limite por capacidade {gain['cap']}; com L2 {gain['l2']}; com energético {gain['todos']} (supera os outros em {gain['iv_maior']})")
print("folga de capacidade onde a frota está no limite: mediana %.2f%%, mín %.2f%%" % (slack[len(slack) // 2][0], slack[0][0]))
ex = defaultdict(list)
for n, sols in runs.items():
    cap = -(-sum(load(n)["q"]) // load(n)["Q"])
    ex["no limite" if cap == T[n]["routes"] else "acima do limite"].append(sum(len(s) - T[n]["routes"] for s in sols) / len(sols))
for k, x in ex.items():
    print(f"rotas excedentes das nossas, instâncias {k}: {sum(x) / len(x):.2f} (em {len(x)} instâncias)")
