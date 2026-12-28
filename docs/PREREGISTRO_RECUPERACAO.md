# Pré-registro: a LLM no banco de recuperação (2026-12-28, antes da execução)

**Ambiente:** `lab2/` (harness/ continua congelado). 36 casos, um por instância: 24 de desenvolvimento e 12 de
confirmação, sorteados com semente 20261228. O agente vê as soluções antigas, nunca as alvo nem os 12 confirmatórios.
Clientes renumerados a cada execução. 30 s por caso, 2 sementes, mesmo juiz para agente e referência.

**Orçamento:** um único braço, teto de US$ 3, 75 min de relógio e 1,5 núcleo-h.

**Referência:** o melhor SISR entre as configurações da varredura clássica, escolhido só pelos casos de desenvolvimento.

**Sucesso (confirmação):** a fonte `melhor.cpp` (na falta dela, a de maior nota no log) recupera pelo menos o dobro da
parcela da referência nos 12 casos confirmatórios e melhora mais casos do que piora.
**Sinal fraco:** acima de 1,25x. **Fracasso:** abaixo disso. Não haverá segunda execução para trocar o resultado.

**O que este teste não mostra:** que o mecanismo funcione sem saber quais rotas olhar, nem em instâncias completas.
Isso é uma segunda fase, só se esta tiver sucesso. Os 12 casos são instâncias distintas das de desenvolvimento, mas
saem do mesmo histórico público, e eu já os tinha analisado (o agente não). O holdout lacrado fica intocado.

## Emenda (2026-12-28, aprovada pelo usuário, antes de qualquer execução do agente)
Substitui o que estiver em conflito acima.
- **Métrica:** média por caso da parcela recuperada (0 a 100%), comparada caso a caso com a referência (vitórias,
  derrotas, teste de sinais). Os limiares de 2x (sucesso) e 1,25x (sinal fraco) valem sobre essa média.
- **Divisão:** 24/12 estratificada por dificuldade (medida na varredura clássica, nos 36) e número de rotas.
- **Referência:** SISR com t0=100 e 3 reinícios, a melhor configuração nos casos de desenvolvimento (27,5%).
  O agente a recebe como `referencia.cpp`.
- **Confirmação:** referência e candidato rodam juntos, no fim, na máquina local, 4 sementes, 30 s.
- **Ambiente do agente:** Python persistente, 8 núcleos, 4 núcleo-h locais; até 5 kernels Kaggle sem internet
  (10 núcleos físicos, 8 núcleo-h), só com casos de desenvolvimento. A nota vem sempre do juiz local.
- **Teto:** US$ 3 e 75 min. Sem alteração de arquitetura durante a rodada.

## Emenda 2 (2026-12-28): primeira execução abortada e otimização
A primeira execução foi interrompida por pedido do usuário após 3 chamadas de ferramenta, sem nota de candidato e sem
tocar nos casos de confirmação; registros em `lab2/state/judge/abortada/`. A nova execução começa sem memória dela.
Mudanças: o juiz usa 8 núcleos; `evaluate` tem padrão 10 s (a confirmação continua em 30 s); saídas mais curtas; o
agente recebe os tempos e resultados da referência. Ruído: a referência mediu 22,9% e 26,1% em duas repetições a
30 s; diferenças dessa ordem não são sinal.

## Emenda 3 (2026-12-28, pedida pelo usuário, antes da execução): todas as máquinas
- Local: kernel do agente com 16 processadores lógicos. O juiz continua com 1 execução por núcleo físico (8): com
  duas por núcleo, cada solver fica mais lento sob limite de relógio e a nota deixa de ser comparável.
- Remoto: 5 kernels Kaggle (4 vCPUs), 2 sessões Colab CPU (2 vCPUs) e 1 TPU Colab (24 vCPUs); 30 núcleo-h.
- Colab tem internet: o script do agente roda como usuário sem privilégios, sob seccomp que só permite sockets
  locais; o lote não executa se o teste de rede não falhar. Testado: socket, io_uring, ptrace, root, curl.
- Segue valendo: só casos de desenvolvimento saem daqui; a nota vem do juiz local; US$ 3 e 75 min.
