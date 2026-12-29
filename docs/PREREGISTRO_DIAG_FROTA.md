# Pré-registro: diagnóstico da frota travada (2026-12-29, antes da execução)

**Pergunta:** quando a fase de frota trava, falta trocar a rota-alvo (a) ou a estrutura da solução estagnou (b)?
**Código:** `champion_seq.cpp` com `-DFLEET_DIAG`; sem a macro, o binário é idêntico ao do commit edd21e0.
**Instâncias (só calibração, fora de todo teste seguinte):** XTW-n701, XTW-n1001, XLTW-Test-n2028, XLTW-Test-n2727;
limite oficial (1,8·clientes s), semente 31.

**Travou:** sem corte por max(3000·n iterações, 2 × maior espera que terminou em corte). O 3000 é arbitrário e não
foi ajustado. Com `DIAG_DIR`, a paciência não encerra a fase antes do travamento; o prazo da fase continua valendo.
**Ramos:** no primeiro travamento, `fork()` do estado exato; 4 ramos × 8 sementes, 30 s virtuais cada, mesma semente
entre ramos. Param no primeiro corte. A troca automática de rota do código fica desligada nos quatro.

| Ramo | Rota-alvo | Estrutura | Implementação |
|---|---|---|---|
| A | mantém | mantém | continua do estado travado |
| B | troca | mantém | volta à melhor solução completa e desmonta outra rota |
| C | mantém | perturba | guarda os clientes sem lugar, 400·n iterações de RR a temperatura constante no resto |
| D | troca | perturba | melhor solução completa, mesma perturbação, desmonta outra rota |

A perturbação sai do orçamento do ramo. "Corta mais" = pelo menos 4 cortes a mais em 8.

**Ensaio já visto (fora da calibração):** XTW-n895 e n957, semente 1, 2 s por ramo, 2 sementes, só para testar o código:
nenhum corte em 16 ramos. Nelas o código já trocava de rota dezenas de vezes e o travamento vinha com 34 a 48 sem lugar.
A regra abaixo foi escrita antes do ensaio e não mudou.

**Leitura por instância:** B > A e ≥50% das iterações da tentativa travada com ≤12 clientes: (a). B não > A, e C ou D > A:
(b). B > A e C > A: os dois. B > A com <50%: troca ajuda, mas não por causa do limiar. Nenhum > A: inconclusivo.

**Limites:** um travamento por instância; as 8 sementes medem o acaso do ramo, não o do travamento. B e D também
descartam a deriva acumulada desde o último corte, então "troca" inclui "volta à melhor solução". 30 s pode ser pouco.
Isto escolhe hipóteses; não prova ganho do solver.
