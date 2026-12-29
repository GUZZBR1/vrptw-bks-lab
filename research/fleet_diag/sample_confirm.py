"""Sorteia as 24 instâncias de confirmação de docs/PREREGISTRO_SEQ_FROTA.md (semente fixa).

Universo: XLTW-Test sem execução registrada em 2026-12-29 e fora de sealed/. Estratos: 3 faixas de tamanho x
demanda total que cabe em um veículo (folgada: a frota é limitada pelo tempo) ou não (apertada).
"""
import random
import re
import sys
from pathlib import Path

FREE = [1141, 1188, 1234, 1328, 1794, 1888, 1934, 2121, 2168, 2214, 2261, 2307, 2354, 2494, 2587, 2634, 2681, 2774,
        2821, 2867, 2961, 3007, 3054, 3101, 3147, 3241, 3287, 3334, 3484, 3561, 3640, 3804, 3888, 4153, 4245, 4340,
        4436, 4535, 4635, 4951, 5174, 5288, 5526, 5649, 5774, 5902, 6168, 6305, 6588, 6734, 6884, 7193, 7353, 7516,
        7683, 7854, 8207, 8389, 8960, 9363, 9571, 9784]


def lb(path):
    t = path.read_text()
    q = int(re.search(r"CAPACITY\s*:?\s*(\d+)", t)[1])
    dem = sum(int(l.split()[1]) for l in re.search(r"DEMAND_SECTION\s*\n(.*?)\n[A-Z_]+SECTION", t, re.S)[1].splitlines())
    return -(-dem // q)


def main():
    data = Path(sys.argv[1])
    rng = random.Random(20261229)
    strata = {}
    for i, n in enumerate(FREE):
        tight = lb(data / f"XLTW-Test-n{n}.vrp") > 1
        strata.setdefault((i * 3 // len(FREE), tight), []).append(n)
    pick = []
    for size in range(3):  # 8 por faixa, divididas na proporção folgada/apertada da faixa
        a, b = strata.get((size, False), []), strata.get((size, True), [])
        k = round(8 * len(a) / (len(a) + len(b)))
        for tight, pool, m in ((False, a, k), (True, b, 8 - k)):
            got = sorted(rng.sample(pool, m))
            pick += got
            print("faixa", size + 1, "apertada" if tight else "folgada ", f"{m} de {len(pool)}:", got)
    h = sum(1.8 * (n - 1) for n in pick) / 3600
    print(f"custo no tempo oficial: {h * 4:.0f} h-nucleo (2 sementes x 2 bracos), {h * 4 / 8:.1f} h em 8 nucleos")


if __name__ == "__main__":
    main()
