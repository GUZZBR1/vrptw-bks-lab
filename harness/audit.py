"""Auditoria do zero: cadeia do ledger, manifesto dos dados e cada solução gravada.

Escreve results/RELATORIO.md com o placar do laboratório contra as soluções públicas.
"""
import json
import os
import sys
from pathlib import Path

import verify
from ledger import Ledger

ROOT = Path(__file__).resolve().parent.parent
RESULTS, DATA = Path(os.environ.get("LAB_STATE", ROOT)) / "results", ROOT / "data"


def main():
    problems = []
    ok, lines, head = Ledger(RESULTS / "ledger.jsonl").check()
    if not ok:
        problems.append(f"cadeia do ledger quebrada na linha {lines + 1}")
    for rel, digest in json.loads((RESULTS / "manifest.json").read_text()).items():
        if verify.sha256(ROOT / rel) != digest:
            problems.append(f"dado alterado: {rel}")

    insts = {p.stem: p for folder in ("xtw", "xltw_test") for p in (DATA / folder).glob("*.vrp")}
    cache, best = {}, {}
    for e in Ledger(RESULTS / "ledger.jsonl").entries():
        if not e["feasible"]:
            continue
        name = e["instance"]
        sol = RESULTS / "runs" / f"{e['id']:06d}-{name}.sol"
        inst = cache.get(name) or cache.setdefault(name, verify.read_instance(insts[name]))
        good, k, d, why = verify.check(inst, verify.parse_solutions(sol.read_text()))
        if not good or (k, d) != (e["routes"], e["distance"]) or verify.sha256(sol) != e["solution_sha"]:
            problems.append(f"entrada {e['id']}: {why} {k}/{d} != {e['routes']}/{e['distance']}")
            continue
        cold = e["kind"] == "run" and not e.get("init")
        for track in ("qualquer", "do_zero") if cold else ("qualquer",):
            cur = best.get((name, track))
            if cur is None or (k, d) < cur[:2]:
                best[name, track] = (k, d, e["id"])

    public = json.loads((DATA / "xtw_bks_table.json").read_text())
    names = sorted((n for n, t in best if t == "qualquer" and n in public), key=lambda n: int(n.split("-n")[1]))
    fmt = lambda v: f"{v[0]}/{v[1]:,}".replace(",", ".") if v else "—"
    rows, better, equal = [], 0, 0
    for n in names:
        pub = (public[n]["routes"], public[n]["distance"])
        any_, cold = best[n, "qualquer"], best.get((n, "do_zero"))
        status = "**melhor**" if any_[:2] < pub else "igual" if any_[:2] == pub else "pior"
        better += any_[:2] < pub
        equal += any_[:2] == pub
        gap = f"{100 * (any_[1] / pub[1] - 1):+.2f}%" if any_[0] == pub[0] else f"{any_[0] - pub[0]:+d} rotas"
        rows.append(f"| {n} | {fmt(pub)}{' (ótimo)' if public[n]['optimal'] else ''} | {fmt(cold)} "
                    f"| {fmt(any_)} | {gap} | {status} | {any_[2]} |")
    out = [
        "# Placar auditado",
        "",
        "Formato rotas/distância. Toda linha foi reverificada a partir do arquivo de solução.",
        "`do zero`: sem solução inicial. `melhor do lab`: pode partir da solução pública (ver o ledger).",
        "",
        f"Cadeia do ledger: {'íntegra' if ok else 'QUEBRADA'}, {lines} execuções, hash final `{head[:16]}`.",
        f"Instâncias XTW avaliadas: {len(names)} · melhores que a pública: **{better}** · iguais: {equal}.",
        "",
        "| instância | pública | do zero | melhor do lab | diferença | situação | ledger |",
        "|---|---|---|---|---|---|---|",
    ] + rows
    (RESULTS / "RELATORIO.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out[5:7]))
    print("problemas:", problems or "nenhum")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
