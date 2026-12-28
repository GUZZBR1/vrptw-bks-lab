# Pré-registro do experimento de atribuição (fixado em 2026-12-27, antes de qualquer resultado)

Braços: A (SISR, sem LLM), A2 (decomposição feita à mão, sem LLM), B (harness anterior + LLM), C (ambiente novo + LLM).
Uma execução por braço: indica se algo acontece, não a consistência.

## Desfecho primário
`harness/sealed_eval.py`, uma única vez, depois dos quatro braços: campeão de cada braço nas 20 instâncias lacradas.
Se B ou C não promover nada, sua entrega é o próprio SISR e o empate com A é por construção; isso será dito assim.
Candidatos guardados e não promovidos NÃO vão ao holdout lacrado.

## Métricas de processo (B e C)
1. Hipóteses formuladas (`memory/journal.jsonl`, tipo hypothesis) e testadas (conclusion com ids do ledger).
2. Tempo entre hipótese e evidência: diferença dos `ts` dos dois eventos. Conclusão sem registro prévio não conta.
3. Algoritmos estruturalmente distintos: fontes compiladas pelo juiz (`results/bin`), agrupadas à mão pelo
   mecanismo de busca. Mudar parâmetro ou constante não é algoritmo novo.
4. Ganho por núcleo-hora: redução de rotas e distância do melhor do laboratório em relação à pública,
   e melhora do campeão no holdout, divididas pelo gasto real do juiz (`budget.json`) mais `repl_cpu.json`.
5. Origem de cada estratégia vencedora: humana (presente no material entregue), autônoma (ausente dele) ou
   híbrida (modificação de material entregue). Decidida comparando o diff contra o workspace inicial.
Custo de inferência (US$) é informado à parte do custo de CPU.

## Limites conhecidos antes dos resultados
- C x B mede o pacote inteiro (sonda, candidatos, evidências, prompt), não cada peça.
- Os braços com LLM têm teto de 1 h de relógio além do teto de CPU; podem gastar menos CPU que A e A2.
  O gasto real de cada um será informado.
- B usa o prompt antigo, que fala em 14 jobs paralelos (agora são 8), e o juiz corrigido.
- CPU usada dentro do REPL fora do juiz não entra no orçamento; é medida à parte.
- O isolamento foi corrigido antes deste experimento; ele não prova nada sobre execuções anteriores.
