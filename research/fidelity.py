"""Uma avaliação curta prevê a de 30 s? Referência nos casos de desenvolvimento, 2 sementes, 8 núcleos físicos."""
import json, sys, time
from pathlib import Path
R = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R / "lab2"))
import env
env.CPUS = env._physical  # nada mais roda durante a medição
text = (env.SECRET / "reference.cpp").read_bytes()
out = {}
for limit in (3, 10, 30):
    t = time.monotonic()
    pct, rows = env.score(env.evaluate(text, "dev", limit, (1, 2)))
    by = {}
    for r in rows:
        by.setdefault(r["case"], []).append(r["parcela"])
    out[limit] = dict(pct=pct, wall=time.monotonic() - t, case={c: sum(v) / len(v) for c, v in by.items()}, invalid=sum(not r["ok"] for r in rows))
    print(f"{limit:2d} s: recuperação {pct:.1f}% | casos melhorados {sum(v > 0 for v in out[limit]['case'].values())} | relógio {out[limit]['wall']:.0f}s | inválidas {out[limit]['invalid']}", flush=True)
json.dump(out, open(R / "research/fidelity.json", "w"))
for a in (3, 10):
    same = sum((out[a]["case"][c] > 0) == (out[30]["case"][c] > 0) for c in out[30]["case"])
    print(f"{a} s concorda com 30 s sobre 'o caso melhora?' em {same}/24")
