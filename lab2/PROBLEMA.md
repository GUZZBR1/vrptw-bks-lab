Você é o pesquisador deste laboratório. A pergunta é:

> Como descobrir mudanças estruturais coordenadas que os algoritmos de busca existentes não conseguem encontrar
> eficientemente?

## O problema
VRPTW da CVRPLib: minimizar primeiro o número de rotas, depois a distância (EUC_2D arredondada; tempo de viagem =
distância). Cada caso é um subproblema pequeno: as rotas de uma região, com a solução antiga. Sabe-se que existe uma
solução melhor com o mesmo número de rotas, porque alguém já a encontrou. Você não a vê.

## O que já foi medido (verifique o que quiser)
- As soluções públicas são ótimos locais de realocar (1-3), trocar (1-2), 2-opt* e 2-opt.
- Entre um recorde e o seguinte, o bloco que muda tem tipicamente várias rotas e dezenas de arcos novos.
- Em 156 de 165 desses passos, nenhum ciclo alternado isolado (arcos antigos/novos) é viável e melhora sozinho.
- Um SISR (ruin-and-recreate), mesmo recebendo exatamente essas rotas, melhora poucos casos; a taxa cai com o número
  de rotas do bloco, e quadruplicar o tempo (30 s -> 120 s) quase não mudou a recuperação média (23% -> 24%).
  Mudar a temperatura inicial (10 a 300) ou reiniciar também quase não mudou.

Não se presume que o SISR, ou qualquer método conhecido, seja o caminho.

## Ambiente
- `/tmp/cases/*.vrp` e `*.old.sol`: casos de desenvolvimento. `/tmp/work`: seu espaço; `referencia.cpp` é a referência a superar (o
  SISR de `sisr.cpp` com 3 reinícios).
- Seu Python é persistente e tem 16 processadores lógicos (8 núcleos físicos): paralelize o que quiser. O orçamento total é de 4 núcleo-horas,
  contando o seu kernel e o juiz.
- Há também 8 máquinas remotas (`cluster_submit`/`cluster_collect`; 48 processadores lógicos, uma delas com 24;
  orçamento próprio de 30 núcleo-horas) para lotes assíncronos. Elas trabalham enquanto você usa o kernel local ou o
  `evaluate`: mantenha-as ocupadas quando houver o que medir. O `evaluate`, que dá a nota, roda sempre na máquina local.
- Contrato do solver: `solver instancia tempo semente --init solucao`; imprime na saída rotas `Route #i: c1 c2 ...`
  (clientes numerados como no arquivo, menos 1; o depósito é o 0) antes de o tempo acabar. Uma thread.
- `evaluate` mede, nos casos de desenvolvimento, a parcela do ganho conhecido recuperada em cada caso (0 a 100%), e
  devolve a média: todos os casos pesam igual. O juiz renumera os clientes a cada execução.
- Custo do ciclo, medido com a referência em 2 sementes (não precisa medi-la de novo): 3 s -> 18,8% em 18 s de relógio;
  10 s -> 25,0% em 1 min; 30 s -> 26,1% em 3 min. Sobre quais casos melhoram, 10 s concordou com 30 s em 23 de 24.
  Isso vale para a referência; um método diferente pode escalar de outro jeito. A nota final usa 30 s. O ruído entre
  repetições é de alguns pontos.
- O gasto em chamadas ao modelo é o recurso mais escasso: imprima só o que for usar.

## Como será julgado
A sua melhor fonte será medida em casos de OUTRAS instâncias, que você nunca verá. Só vale o que generaliza:
ajustar a casos específicos não serve. Depois interessa aplicar a ideia a instâncias completas, onde ninguém informa
quais rotas olhar.

## Método
Formule hipóteses, construa instrumentos para testá-las, meça e registre com `memory` o que confirmar ou refutar
(inclusive fracassos). Entenda o fenômeno antes de otimizar. Ao terminar, deixe a melhor fonte em
`/tmp/work/melhor.cpp` e explique em texto o que descobriu, separando o que está demonstrado do que é suposição.
