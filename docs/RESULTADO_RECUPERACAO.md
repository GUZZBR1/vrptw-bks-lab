# Resultado: a LLM no banco de recuperação (2026-12-28)

**Veredito pelo critério registrado antes: fracasso.** O melhor método do agente não superou a referência.

| 12 casos que o agente não viu (30 s, 4 sementes) | Referência | `melhor.cpp` |
|---|---|---|
| Recuperação média por caso | 20,3% | 16,7% |
| Casos melhorados | 3 | 2 |

Razão 0,82. Caso a caso: 1 vitória, 1 derrota, 10 empates (p = 0,75). Nenhuma execução inválida.
Nos casos de desenvolvimento, `melhor.cpp` marcou 26,4% (30 s, 2 sementes), dentro do ruído da referência (23% a 26%).

## O que o agente fez
- Escreveu uma busca genética híbrida própria (penalidades de carga e janela, cruzamento SREX, SWAP*) e variantes.
- Usou 0,75 de 4 núcleo-h locais e 12,7 de 30 remotas (7 lotes). O limite que encerrou a rodada foi o relógio (75 min).
- Registrou uma única nota: em 16 de 24 casos, o método dele e o SISR devolvem exatamente a solução antiga.

## O que o resultado não permite concluir
- Que a LLM não consegue: foi uma rodada, um modelo (Sonnet 5.6), 75 minutos.
- Que o método genético é pior: com 10 empates em 12, o teste tem pouquíssimo poder.

## Defeitos do experimento
- O cabeçalho `NAME` dos casos mostrava a instância de origem. Sem rede, o agente não podia buscar as soluções.
- A rodada foi cortada pelo relógio: não há relatório final do agente nem custo registrado (o teto de US$ 3 é imposto
  pela linha de comando).
- Só 3 dos 12 casos confirmatórios foram melhorados por alguém: a métrica quase não discrimina.

Artefatos em `results/recuperacao/`.
