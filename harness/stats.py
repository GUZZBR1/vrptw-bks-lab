"""Teste de sinais com olhadas intermediárias: controla o erro tipo I total, não o de cada olhada."""
from functools import lru_cache
from math import comb

INTERIM = 0.01


def sign_p(w, l):
    n, m = w + l, min(w, l)
    return min(1.0, 2 * sum(comb(n, i) for i in range(m + 1)) / 2**n) if n else 1.0


def type_one(pairs, block, final, interim=INTERIM):
    """P(rejeitar | A e B equivalentes) do procedimento: olha a cada `block` pares; rejeita se p<interim
    antes do fim ou p<final no fim. Exato, sem empates."""
    alive, rejected = {0: 1.0}, 0.0
    for k in range(1, pairs + 1):
        nxt = {}
        for w, pr in alive.items():
            for d in (0, 1):
                nxt[w + d] = nxt.get(w + d, 0.0) + pr / 2
        alive = nxt
        if k == pairs or k % block == 0:
            limit = final if k == pairs else interim
            for w in list(alive):
                if sign_p(w, k - w) < limit:
                    rejected += alive.pop(w)
    return rejected


@lru_cache(maxsize=None)
def final_threshold(pairs, block, alpha=0.05):
    """Maior limiar final (entre os p possíveis) que mantém o erro total <= alpha."""
    best = 0.0
    for w in range(pairs // 2, -1, -1):
        t = sign_p(w, pairs - w) + 1e-12
        if t <= alpha + 1e-12 and type_one(pairs, block, t) <= alpha:
            best = max(best, t)
    return best
