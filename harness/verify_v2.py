"""Verificador independente, versão V2 (docs/PROTOCOLO_V2.md, M3 e M4).

Igual à V1 (harness/verify.py) exceto: nó repetido em seção é erro; linha que começa com "Route" ou "Cost"
e não casa com a gramática é erro (a V1 a ignorava); `check_text` converte erro de formato em inviável.

Não compartilha código com o solver e nunca usa o custo que ele declara.

Toda a aritmética é inteira: a distância EUC_2D é calculada com isqrt, sem ponto flutuante.
Uso: python verify.py instancia.vrp solucao.sol
"""
import hashlib
import math
import re
import sys


def read_instance(path):
    head, sections, current = {}, {}, None
    with open(path, encoding="utf-8") as f:
        lines = f.readlines()  # M5-leitura: arquivo fechado ao sair
    for line in lines:
        line = line.strip()
        if not line or line == "EOF":
            continue
        if line.endswith("_SECTION"):
            current = line
            sections[current] = []
        elif current is None:
            key, _, value = line.partition(":")
            head[key.strip()] = value.strip()
        else:
            sections[current].append([int(t) for t in line.split()])
    # M3: nó repetido em uma seção é erro (a V1 aceitava e o último vencia)
    for name, rows in sections.items():
        ids = [r[0] for r in rows if r]
        if len(ids) != len(set(ids)):
            raise ValueError(f"nó repetido em {name}")
    size = int(head["DIMENSION"])
    if head["EDGE_WEIGHT_TYPE"] != "EUC_2D":
        raise ValueError("convenção de distância inesperada")

    def column(name, width):
        rows = {r[0]: r[1 : 1 + width] for r in sections[name]}
        if sorted(rows) != list(range(1, size + 1)):
            raise ValueError(f"seção incompleta: {name}")
        return [rows[i] for i in range(1, size + 1)]

    if sections["DEPOT_SECTION"][0] != [1]:
        raise ValueError("depósito inesperado")
    return {
        "n": size - 1,
        "Q": int(head["CAPACITY"]),
        "xy": column("NODE_COORD_SECTION", 2),
        "q": [r[0] for r in column("DEMAND_SECTION", 1)],
        "s": [r[0] for r in column("SERVICE_TIME_SECTION", 1)],
        "tw": column("TIME_WINDOW_SECTION", 2),
    }


def dist(a, b):
    """floor(sqrt(sq) + 0.5) exato: r=isqrt(sq) sobe um se sqrt(sq) >= r + 0.5, isto é, sq > r*r + r."""
    sq = (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2
    r = math.isqrt(sq)
    return r + 1 if sq > r * r + r else r


def parse_solutions(text):
    """Devolve a última solução completa (terminada por 'Cost') no formato CVRPLIB.

    V2 (M4): linha 'Route ...' malformada ou 'Cost' fora de lugar levanta ValueError.
    """
    last, routes = None, []
    for line in text.splitlines():
        line = line.strip()
        m = re.fullmatch(r"Route\s*#(\d+)\s*:\s*([\d\s]*)", line)
        if m:
            if m.group(1) == "1":
                routes = []
            routes.append([int(t) for t in m.group(2).split()])
        elif re.match(r"Route\b", line):
            raise ValueError(f"linha de rota inválida: {line[:60]!r}")
        elif re.match(r"Cost\b", line) and routes:
            last, routes = routes, []
    return last


def check_text(inst, text):
    """Como check(parse_solutions(text)), mas erro de formato vira solução inviável com motivo."""
    try:
        routes = parse_solutions(text)
    except ValueError as exc:
        return False, 0, 0, str(exc)
    return check(inst, routes)


def check(inst, routes):
    """(viável, nº de rotas, distância, motivo)."""
    if not routes:
        return False, 0, 0, "nenhuma solução"
    n, seen, total = inst["n"], [0] * (inst["n"] + 1), 0
    xy, q, s, tw = inst["xy"], inst["q"], inst["s"], inst["tw"]
    horizon = tw[0][1]
    for k, route in enumerate(routes, 1):
        if not route:
            return False, 0, 0, f"rota {k} vazia"
        time, load, prev = tw[0][0], 0, 0
        for c in route:
            if not 1 <= c <= n:
                return False, 0, 0, f"cliente inválido {c}"
            seen[c] += 1
            d = dist(xy[prev], xy[c])
            total += d
            time = max(time + s[prev] + d, tw[c][0])
            if time > tw[c][1]:
                return False, 0, 0, f"janela violada no cliente {c} (rota {k})"
            load += q[c]
            prev = c
        d = dist(xy[prev], xy[0])
        total += d
        if time + s[prev] + d > horizon:
            return False, 0, 0, f"rota {k} volta depois do horizonte"
        if load > inst["Q"]:
            return False, 0, 0, f"rota {k} excede a capacidade"
    bad = [c for c in range(1, n + 1) if seen[c] != 1]
    if bad:
        return False, 0, 0, f"{len(bad)} clientes não visitados exatamente uma vez"
    return True, len(routes), total, "ok"


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def format_solution(routes, distance):
    body = "".join(f"Route #{i}: {' '.join(map(str, r))}\n" for i, r in enumerate(routes, 1))
    return body + f"Cost {distance}\n"


def main():
    inst = read_instance(sys.argv[1])
    ok, k, d, why = check(inst, parse_solutions(open(sys.argv[2]).read()))
    print(f"viavel={ok} rotas={k} distancia={d} motivo={why}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
