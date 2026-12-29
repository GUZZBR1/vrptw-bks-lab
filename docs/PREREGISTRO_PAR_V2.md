# Pré-registro: champion_par_v2 contra champion_par (2026-12-29, antes da execução)

**Comparação:** `workspace/exp/champion_par.cpp` (sha256 8d5b408e8e1b...) contra `champion_par_v2.cpp` (sha256 ed06fb249235...),
30 s de relógio, 4 threads em 4 núcleos físicos exclusivos, sementes 1 e 2, XLTW-Test n1701, n2541, n4063, n7037 e
n9160: 10 pares. Toda solução passa por `harness/verify.py`. Uma única execução.

**Métrica:** por par, lexicográfica (menos rotas, depois menor distância).
**Sucesso:** as 20 soluções viáveis e a v2 vence pelo menos 8 dos 10 pares. **Empate:** 5 a 7. **Fracasso:** menos de 5.

**Ajuste:** feito em outras instâncias. Estas 5 foram reservadas antes do trabalho e nenhuma é lacrada.

## Resultado (2026-12-29, execução única): sucesso, 9 vitórias da v2 em 10
As 20 soluções são viáveis. Rotas/distância:

| Instância | Semente | champion_par | champion_par_v2 | Vence |
|---|---|---|---|---|
| n1701 | 1 | 39/80126 | 39/78425 | v2 |
| n1701 | 2 | 39/79420 | 39/77850 | v2 |
| n2541 | 1 | 110/189262 | 108/190951 | v2 |
| n2541 | 2 | 110/189793 | 108/190051 | v2 |
| n4063 | 1 | 137/277495 | 137/270789 | v2 |
| n4063 | 2 | 137/277754 | 137/271447 | v2 |
| n7037 | 1 | 606/534507 | 606/534761 | anterior |
| n7037 | 2 | 607/535013 | 606/534617 | v2 |
| n9160 | 1 | 271/324330 | 269/322986 | v2 |
| n9160 | 2 | 274/321604 | 268/320926 | v2 |

Ressalva: com 1 thread em máquina lenta (Kaggle, 60 s, n5406, n8028 e n10001) a v2 perdeu 5 de 6 pares.
