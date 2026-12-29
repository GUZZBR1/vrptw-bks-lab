"""Resumo descritivo da telemetria entre o último corte e o travamento: python analyze.py PASTA_DO_RUN"""
import json
import sys
from pathlib import Path

for d in sorted(p for p in Path(sys.argv[1]).glob("X*") if p.is_dir()):
    rows = [json.loads(l) for l in open(d / "tel.jsonl")]
    att = [r for r in rows if r["tipo"] == "tentativa"]
    k = att[-1]["k"]
    t = [r for r in att if r["k"] == k]  # tentativas de cortar a rota que resistiu
    w = [r for r in rows if r["tipo"] == "janela" and r["k"] == k]
    tot = sum(r["it"] for r in t) or 1
    h = [sum(r["hist"][b] for r in t) / tot for b in range(7)]
    m = lambda f: sum(x[f] for x in w) / len(w)
    print(f"\n{d.name} k={k}: {len(t)} tentativas, {len({r['hash'] for r in t})} conjuntos desmontados distintos")
    print(f"  sem lugar <=12: {sum(h[:5]):.0%}  13-30: {h[5]:.0%}  >30: {h[6]:.0%};  menor já visto {min(r['min'] for r in t)}")
    print(f"  por janela: jaccard {m('jac_ant'):.2f}, entropia ausências {m('ent_aus'):.2f}, rotas tocadas "
          f"{m('frac_rotas'):.2f}, aceitação {m('aceita'):.2f}, arestas do último corte {w[len(w)//4]['ig_corte']:.2f} "
          f"-> {w[-1]['ig_corte']:.2f}, folga de tempo {m('folga_t50'):.0f}, estados repetidos {sum(x['repetida'] for x in w)}")
    print(f"  expulsos que voltam a sair em até n it: {sum(x['volta'] for x in w) / max(1, sum(x['entra'] for x in w)):.0%}; "
          f"rejeição { {q: sum(x['rej'][q] for x in w) for q in w[0]['rej']} }")
    print("  operadores (sucesso/tentativa):", {o: f"{sum(x['op'][o][1] for x in w)}/{sum(x['op'][o][0] for x in w)}" for o in w[0]["op"]})
    med = lambda v: sorted(v)[len(v) // 2]
    worse = [r for r in t if r["min"] >= r["sobra0"]]
    print(f"  sem lugar (medianas): após encaixe guloso {med([r['sobra0'] for r in t])}, mínimo {med([r['min'] for r in t])}, "
          f"fim {med([r['final'] for r in t])}; nunca melhoraram o início: {len(worse)}/{len(t)}; terminaram pior: "
          f"{sum(r['final'] > r['sobra0'] for r in t)}/{len(t)}; it. mediana até o mínimo {med([r['it_min'] for r in t])} de {med([r['it'] for r in t])}")
    lo, hi = [x for x in w if x["preco"] < 0.05], [x for x in w if x["preco"] > 0.95]
    f = lambda v, q: sum(x[q] for x in v) / len(v) if v else float("nan")
    print(f"  regra de aceitação por contagem: {len(lo)} janelas, sobra média {f(lo, 'sobra_media'):.0f}; "
          f"por preço da distância: {len(hi)} janelas, sobra média {f(hi, 'sobra_media'):.0f}")
