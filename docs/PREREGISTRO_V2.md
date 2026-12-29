# Pré-registro da V2 (2026-12-29, antes de qualquer execução V2)

Implementa parte de `docs/PROTOCOLO_V2.md`. **V1 intacta**: nenhum arquivo de `harness/` ou `core/` foi
alterado; os originais e seus hashes (`docs/INFRA_CONGELADA.sha256`) continuam válidos. A V2 vive em arquivos
novos (`*_v2`), com manifesto próprio (`docs/INFRA_V2.sha256`). Nenhum experimento com custo foi executado;
`sealed/` não foi acessado.

## Critérios de sucesso e falha: inalterados

Copiados de `docs/PREREGISTRO_RECUPERACAO.md` e da emenda que o modifica:
- Sucesso: a fonte candidata recupera pelo menos o dobro da parcela da referência nos 12 casos confirmatórios,
  e melhora mais casos do que piora.
- Sinal fraco: acima de 1,25x. Fracasso: abaixo disso.
- Métrica: média por caso da parcela recuperada, comparada caso a caso com a referência (vitórias, derrotas, teste
  de sinais). Os limiares de 2x e 1,25x valem sobre essa média.

Holdout lacrado (`sealed/`): não usado. Orçamento (U$ 3, 75 min, núcleo-horas): inalterado, e nada aqui o gasta.

## O que está implementado na V2

| Item | Arquivo | Estado | Evidência |
|---|---|---|---|
| M1 distância (D1) | `core/sisr_v2.cpp`, `core/dec_v2.cpp` | Implementado | Matriz de 16 bits só se toda distância cabe. Instância de overflow: V1 imprime 68929, V2 imprime 200001 (= verificador). Hash das distâncias idêntico à V1 em 44/44 casos rastreados. Vazão de busca igual dentro do ruído (V1 236k vs V2 232–237k iterações em 3 s). |
| M1 segundo sítio (`dec.cpp:170`) | `core/dec_v2.cpp` | Implementado | Sub-matriz de 16 bits só se a matriz da instância existe. |
| M2 modo determinístico | `core/sisr_v2.cpp` (`--iters N`) | Implementado, **só teste e depuração** | Mesma semente e mesmo N: saída idêntica byte a byte. Sem `--iters`, o caminho por relógio é o da V1. Resultados oficiais continuam por tempo (CVRPLib). |
| M3 nó repetido | `harness/verify_v2.py` | Implementado | V1 aceitava (último vence); V2 levanta erro. |
| M4 linha de rota malformada | `harness/verify_v2.py` | Implementado | V1 descartava em silêncio; V2 levanta erro. `check_text` converte em inviável. |
| Python 3.11 | `harness/agent_v2.py` | Implementado | V1 falha em `agent.py:96`; V2 compila em 3.11.2. Única mudança de código: expressão extraída para variável, mesma ordem de avaliação. |

Equivalência verificada por `tests/test_v2.py` (10 testes, offline):
- solver: hash de distâncias V1 = V2 em todos os casos rastreados; overflow exato; `--iters` reprodutível; time mode viável;
- verificador: V2 = V1 em todas as soluções rastreadas (`*.old.sol`); diferença só nos dois defeitos;
- casos calculados à mão, e `dec_v2` exato em overflow.

## Não implementado nesta V2 (com motivo)

- **M6 isolamento do juiz:** validado antes de qualquer mudança, conforme pedido. Resultado: um ro-bind de
  `ipc/` **não** impede `connect()` ao socket do juiz (o kernel não aplica somente-leitura a conexões de socket;
  escrita é bloqueada com EROFS). Logo o REPL alcança todas as operações do juiz, inclusive as que gastam ou
  promovem campeão. O orçamento continua sendo aplicado pelo juiz. Mudar esse modelo é decisão de arquitetura:
  pendente de aprovação. Testado com `unshare` + bind somente-leitura, que é o mecanismo do `bwrap --ro-bind`;
  o próprio `bwrap` não pôde ser compilado aqui (falta `libcap`), então não foi testado diretamente.
- **M5** (manifesto de dados versionado), **M7** (trava de núcleos), **M8** (orçamento único), **M9** (metadados
  de reprodutibilidade): exigem alterar `harness/judge.py` e `lab2/`. Adiados até a decisão sobre M6, para
  evitar duas mudanças de arquitetura no mesmo juiz.

## Limites

- Não há comparação V1 x V2 de *resultados de busca* com tempo: a V1 não tem modo determinístico. A equivalência
  é provada por código (distâncias, verificação) e por reprodutibilidade da V2, não por igualdade de trajetórias.
- Exposição histórica de D1 para as instâncias fora de `research/cases` continua não verificada (`data/` ausente).
- Nenhum resultado V2 existe ainda. Uma execução V2 só pode ser rotulada como tal após este pré-registro ser aprovado.
