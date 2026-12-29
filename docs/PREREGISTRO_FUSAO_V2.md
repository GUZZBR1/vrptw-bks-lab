# Pré-registro: champion_fusion_v2 contra champion_fusion (2026-12-28, antes da execução)

**Comparação:** `workspace/exp/champion_fusion.cpp` (v1) contra `champion_fusion_v2.cpp` (sha256 a5cc2cbe76bb8338...), 60 s,
sementes 1 e 2, XLTW-Test n1048, n2028, n5061 e n10001: 8 pares. Um processo por núcleo físico (8), v1 e v2 no mesmo
lote. Toda solução passa por `harness/verify.py`. Uma única execução.

**Métrica:** por par, lexicográfica (menos rotas, depois menor distância).
**Sucesso:** as 16 soluções viáveis, v2 vence pelo menos 6 dos 8 pares, e a mediana da razão de iterações/s da Fase 2
(v2/v1) é pelo menos 1. **Empate:** 4 ou 5 vitórias. **Fracasso:** menos de 4.

**Ajuste:** feito só em outras instâncias (n1094 a n8028), nenhuma lacrada. As 4 deste teste já tinham sido usadas em
torneios anteriores para escolher a v1; a solução da v1 nelas era conhecida, a da v2 final não.

## Resultado (2026-12-28, execução única): empate, 5 vitórias da v2 em 8
As 16 soluções são viáveis. Rotas/distância e razão de iterações/s da Fase 2 (v2/v1):

| Instância | Semente | v1 | v2 | Vence | it/s |
|---|---|---|---|---|---|
| n1048 | 1 | 7/56741 | 7/59694 | v1 | 1,05 |
| n1048 | 2 | 8/50840 | 7/59119 | v2 | 1,06 |
| n2028 | 1 | 100/108813 | 100/108845 | v1 | 1,04 |
| n2028 | 2 | 100/109048 | 100/108709 | v2 | 1,04 |
| n5061 | 1 | 217/202193 | 217/201705 | v2 | 1,09 |
| n5061 | 2 | 218/201994 | 216/201216 | v2 | 1,08 |
| n10001 | 1 | 261/541699 | 261/480194 | v2 | 0,97 |
| n10001 | 2 | 260/593604 | 261/503096 | v1 | 0,82 |

Mediana de it/s: 1,05 (critério de velocidade cumprido na mediana, não em n10001). O critério de 6 vitórias não foi
cumprido: a v2 não está demonstrada como superior.
