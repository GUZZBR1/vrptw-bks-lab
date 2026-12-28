# Que barreira impede melhorar as soluções públicas? (2026-12-28)

Instâncias XTW abertas, sem o holdout lacrado. Sem agente LLM e sem rodada de otimização.

## Achado
Melhorar um recorde exige, em geral, uma **troca composta acoplada**: vários trechos em várias rotas que só são
viáveis ou vantajosos juntos. O SISR, mesmo recebendo apenas as rotas envolvidas, raramente a encontra.

## Evidência
| # | Pergunta | Resultado | Script |
|---|---|---|---|
| 1 | As públicas são ótimos locais de movimentos simples? | 66/66: nenhum realocar(1-3), trocar(1-2), 2-opt* ou 2-opt melhora. Controle: detecta centenas em soluções estragadas | `research/localopt.py` |
| 2 | O que muda entre um recorde e o seguinte? (165 passos sem mudar a frota) | bloco que melhora: mediana 9 rotas, ~200 clientes, 64 arcos novos; 6% cabem em 2 rotas | `research/steps.py` |
| 3 | O bloco se separa em partes independentes? | mediana 13 ciclos alternados por passo; 156/165 passos não têm nenhum que seja viável e melhore sozinho; pares resolvem 4. Controle: separa 2 mudanças independentes em 3/3 | `research/atoms*.py` |
| 4 | Por que cada parte falha sozinha? | capacidade 32%, subciclo 28%, janela 25%, só piora 15% | `research/atoms_check.py` |
| 5 | Dadas as rotas certas, os métodos acham a melhoria? (36 casos) | SISR 30 s: 10/36 casos, 29% do ganho; PyVRP: nenhum caso além desses, 22%. Controles fáceis: ≥97% | `research/recovery.py` |
| 6 | É só falta de tempo? | SISR 120 s: 11/36 casos, os mesmos 29% do ganho | `research/recovery_long.py` |

Recuperação do SISR por tamanho do bloco (120 s): 2-4 rotas 70%, 5-8 rotas 24%, 9-16 rotas 14% das execuções.

## Outras medidas
- Frota: em 29 das 66 abertas a pública é igual ao limite demanda/capacidade. L2 e um limite energético não fecham
  nenhuma outra. Folga mediana de capacidade nessas 29: 1,56%.
- Vizinhança: 1,47% dos clientes não têm vizinho de rota entre os 39 que o solver consulta. Barreira possível, mas
  testes anteriores com lista maior não deram ganho: sem evidência causal.
- Nossas soluções do zero têm 55% das arestas públicas. Arestas presentes em 6 de 6 execuções estão 92% corretas,
  mas cobrem só 21%: fixá-las travaria 8% de erros.

## O que NÃO está demonstrado
- "Indivisível" vale para a decomposição testada (ciclos sozinhos, e pares). Outra decomposição ou trios podem servir.
- O histórico mostra o salto entre soluções submetidas, não a trajetória de quem as achou.
- A recuperação usou temperatura inicial fixa (30) no SISR e parâmetros padrão no PyVRP. Temperatura, penalidades e
  reinícios não foram variados; qualquer um pode reduzir a barreira.
- O PyVRP avisou que uma penalidade bateu no teto em pelo menos um caso.
- 36 casos, 2 sementes, um por instância.

## Como os próximos experimentos podem superá-la
Os casos de `research/cases` são um banco de prova com gabarito: medem progresso em porcentagem recuperada, em
minutos, em vez de "0 recordes em 500 execuções". Ordem, do mais barato:
1. Tentar refutar: variar temperatura e reinícios do SISR nos 36 casos.
2. Testar mecanismos que atravessam inviabilidade de forma dirigida (cadeias de ejeção, penalidade ajustada) ou que
   combinam partes de soluções diferentes (recombinação/EAX sobre o subproblema).
3. Critério: ≥58% do ganho (o dobro) nos 36 e confirmação em casos novos tirados dos outros passos.
Só depois disso faz sentido pedir orçamento para o agente, tendo essa porcentagem como sinal.

## Correção (2026-12-28): a métrica somada era dominada por um caso
Os percentuais "29% do ganho recuperado" somam os ganhos de todos os casos. Um deles (XTW-n289-s1-1, ganho conhecido
306) responde pela maior parte. Medidas corretas, com cada caso pesando igual (ganho limitado a 100% por caso):

| Método | Média por caso | Soma sem esse caso |
|---|---|---|
| SISR 30 s | 23% | 6% |
| SISR 120 s | 24% | 7% |
| PyVRP 30 s | 11% | 2% |
| SISR 30 s, t0=300 | 25% | 7% |

A conclusão se mantém (4x o tempo e a temperatura quase não mudam o resultado: `research/classic_sweep.py`, t0 de 10
a 300 e 3 reinícios), mas o número a citar é a média por caso. As taxas de casos melhorados por tamanho de bloco não
são afetadas.
