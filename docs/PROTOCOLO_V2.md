# Protocolo V2 (proposta — aguarda aprovação)

**Status:** proposta. Nada aqui está em vigor. Nenhum arquivo congelado foi alterado.
**V1 preservada integralmente:** `docs/METODOLOGIA.md`, `docs/PREREGISTRO.md`,
`docs/PREREGISTRO_RECUPERACAO.md`, `docs/RESULTADO_RECUPERACAO.md`, `docs/INFRA_CONGELADA.sha256`,
`harness/`, `core/`, `lab2/`, `results/` e os ledgers históricos. A V2 não os reescreve; ela se aplica a
execuções novas e as rotula com outro identificador de protocolo.

Base de evidência: `docs/ANALISE_V1.md` e `research/repro_review_2026_12_29.json`.

## 1. O que a V2 não muda

- **Critérios de sucesso e de falha** são os de `docs/PREREGISTRO_RECUPERACAO.md` (incluindo a emenda),
  copiados sem alteração: média por caso da parcela recuperada, comparação caso a caso com a referência,
  limiares de sucesso e sinal fraco, teste de sinais.
- **Holdout lacrado** (`sealed/`): não é usado para desenvolvimento nem para validar a V2. A avaliação final
  continua única e fica sob `harness/sealed_eval.py`, como na V1.
- **Limites de gasto**: U$ 3, 75 min e os orçamentos de núcleo-hora da V1 continuam valendo para qualquer
  experimento com custo. Esta proposta não autoriza nenhum gasto.
- **Conjunto de instâncias de desenvolvimento e de confirmação**: o mesmo sorteio da V1 (semente 20261228).

## 2. Mudanças propostas (cada uma ligada a um achado)

| # | Mudança | Achado | Onde (requer aprovação, ver §4) |
|---|---|---|---|
| M1 | Solver com inteiros de 32 bits ou mais na matriz de distâncias, e verificação explícita de que cada distância cabe no tipo | D1 | `core/sisr.cpp`, `core/dec.cpp` |
| M2 | Modo de orçamento por **iterações** além do relógio. Execuções da V2 reportam iterações, e a parada por relógio fica como medida secundária | R1 | `core/sisr.cpp` |
| M3 | Verificador rejeita nó duplicado em `NODE_COORD_SECTION` e `DEMAND_SECTION` com motivo explícito | D2 | `harness/verify.py` |
| M4 | Verificador rejeita linha `Route #` ou `Cost` que não casa com a gramática, em vez de descartá-la | D3 | `harness/verify.py` |
| M5 | Manifesto de `data/` com hashes **versionados no Git**, em vez de fixados na primeira execução | D4 | `harness/judge.py`, `docs/` |
| M6 | Socket do juiz criado com permissão `0600` e umask restritivo; operações que gastam (`remote_submit`, `campaign`, `submit_batch`, `test_solver`) só pelo canal do operador, não pelo socket do agente | I1 | `harness/judge.py`, `harness/lab.py` |
| M7 | Trava única (`flock`) em arquivo de núcleos, adquirida por juiz e por `lab2/env.py:evaluate` durante toda medição | I2 | `harness/judge.py`, `lab2/env.py` |
| M8 | Um só contador de orçamento, compartilhado por juiz e lab2 | I3 | `harness/judge.py`, `lab2/env.py` |
| M9 | Metadados obrigatórios em cada registro: SHA do binário, versão do compilador, modelo da CPU, carga média antes da execução, semente, limite de tempo e de iterações, SHA da instância | R1, D1 | `harness/judge.py:record` |
| M10 | Testes unitários com os casos calculados à mão de `docs/ANALISE_V1.md` §1 (fora do congelado: adicionáveis já) | V-ok | `tests/` |

M10 pode ser feito sem aprovação, porque só acrescenta testes. M1 a M9 alteram arquivos congelados ou
produzem uma versão nova de solver.

## 3. Regras de reprodutibilidade da V2

1. Toda afirmação comparativa usa **iterações fixas** (M2) e semente registrada. Relógio é reportado, mas não
   decide o resultado.
2. Uma execução é reproduzível se, com os mesmos metadados de M9, o solver gera a mesma saída byte a byte.
   Um teste de reprodução roda antes de cada rodada.
3. Medições de tempo de parede só são comparadas dentro de uma mesma trava de núcleos (M7).
4. Resultados da V1 não são reinterpretados pela V2. Comparações entre V1 e V2 exigem experimento-ponte
   pré-registrado, com custo, e não estão autorizadas.

## 4. Gate de aprovação

Nenhuma destas ações acontece sem aprovação explícita do usuário:

- alterar qualquer arquivo de `harness/` ou `core/`;
- atualizar `docs/INFRA_CONGELADA.sha256`;
- qualquer execução que gaste dinheiro ou núcleo-hora de orçamento;
- qualquer leitura de `sealed/` para desenvolvimento.

Ordem sugerida, se aprovada: M10 (sem gate) → M3, M4 (verificador, com testes de regressão) → M1 (distância) →
M2 e M9 (modo determinístico e metadados) → M5, M6, M7, M8 (judge e isolamento). Cada item fecha com
`make check`, mais o teste de reprodução de M9.

## 5. Pré-registro da V2

Antes da primeira execução da V2, um documento `docs/PREREGISTRO_V2.md` deve fixar: a lista de mudanças
aprovadas, o SHA do novo manifesto, o identificador de protocolo nos registros, e a declaração de que os
critérios de sucesso são os da V1. Sem esse documento, nenhum resultado é rotulado como V2.
