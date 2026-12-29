# Pré-registro: champion_par_v3 contra champion_par_v2 (2026-12-29, antes da execução)

**Instâncias:** XLTW-Test n1981, n2914, n3721, n4738, n6445 e n8575, reservadas antes do trabalho; nenhuma é lacrada.
n1981, n2914, n3721 e n6445 apareceram num levantamento de 12 s com a versão antiga (v2 de um núcleo), sem ajuste.
**Versões:** `champion_par_v2.cpp` (sha256 ed06fb249235...) e `champion_par_v3.cpp` (sha256 0a3a15de7ca6...).
**Métrica:** por par, lexicográfica (menos rotas, depois menor distância). Soluções passam por `harness/verify.py`.

**Teste A (principal, decide):** PC local, 30 s, 4 threads em núcleos exclusivos, sementes 1 e 2: 12 pares.
Sucesso: tudo viável e v3 vence pelo menos 9. Empate: 5 a 8. Fracasso: menos de 5.
**Teste B (pouca potência):** Kaggle/Colab, 60 s, 1 thread, sementes 1 e 2: 12 pares. Sucesso: v3 vence pelo menos 9.
As máquinas remotas são ruidosas; B é apoio, não decide.
Uma única execução de cada teste.

## Resultado (2026-12-29, execução única)

**Teste A (PC, 4 threads, 30 s): empate, v3 venceu 8 de 12; pares inválidos: 0.**

| Instância | Semente | v2 | v3 | Vence |
|---|---|---|---|---|
| n1981 | 1 | 88/107720 | 87/110508 | v3 |
| n1981 | 2 | 88/107710 | 88/107140 | v3 |
| n2914 | 1 | 220/194478 | 220/194121 | v3 |
| n2914 | 2 | 221/194599 | 220/195014 | v3 |
| n3721 | 1 | 218/481197 | 218/477248 | v3 |
| n3721 | 2 | 218/478893 | 218/481145 | v2 |
| n4738 | 1 | 101/200074 | 101/200737 | v2 |
| n4738 | 2 | 101/200287 | 101/200145 | v3 |
| n6445 | 1 | 452/807601 | 452/816965 | v2 |
| n6445 | 2 | 452/804369 | 452/807375 | v2 |
| n8575 | 1 | 52/170220 | 51/179990 | v3 |
| n8575 | 2 | 52/175031 | 51/176786 | v3 |

**Teste B (remoto, 1 thread, 60 s): sucesso, v3 venceu 10 de 12; pares inválidos: 0.**

| Instância | Semente | v2 | v3 | Vence |
|---|---|---|---|---|
| n1981 | 1 | 88/108678 | 88/109557 | v2 |
| n1981 | 2 | 89/108256 | 89/108151 | v3 |
| n2914 | 1 | 222/196399 | 222/195928 | v3 |
| n2914 | 2 | 222/196576 | 223/195949 | v2 |
| n3721 | 1 | 218/496734 | 218/496710 | v3 |
| n3721 | 2 | 218/505161 | 218/500608 | v3 |
| n4738 | 1 | 101/210971 | 101/208217 | v3 |
| n4738 | 2 | 101/217626 | 101/211267 | v3 |
| n6445 | 1 | 452/977333 | 452/949070 | v3 |
| n6445 | 2 | 452/1013844 | 452/977719 | v3 |
| n8575 | 1 | 53/173370 | 52/177068 | v3 |
| n8575 | 2 | 54/171585 | 53/171975 | v3 |
