# Análise da V1: reprodução, classificação e efeito nos resultados (2026-12-29)

Reproduzível com `python3 research/repro_review_2026_12_29.py` (offline, sem gasto, sem `sealed/`, sem
arquivos congelados alterados). Saída: `research/repro_review_2026_12_29.json`.

Cada achado foi reproduzido isoladamente antes de ser classificado. Legenda:

- **Defeito confirmado**: reproduzido, com efeito demonstrado.
- **Risco potencial**: o mecanismo existe, mas o efeito não foi observado (ou não é testável aqui).
- **Melhoria preventiva**: sem defeito observável; reduz risco futuro.
- **Não é defeito**: a hipótese inicial foi refutada pela medição.

## 1. Classificação

| ID | Achado | Onde | Classe | Evidência |
|---|---|---|---|---|
| D1 | Distância truncada em `uint16_t` (n ≤ 5000) | `core/sisr.cpp:45,89-91`; herdado por `core/dec.cpp` | **Defeito confirmado** (no solver; não no juiz) | Instância de 3 nós, distância 100000: solver imprime `Cost 68929`; distância exata do verificador é `200001`. `100000 mod 65536 = 34464`. |
| R1 | Mesma semente e mesmo limite de tempo dão soluções diferentes | `core/sisr.cpp` (critério de parada por relógio) | **Defeito confirmado** (reprodutibilidade) | Duas execuções de `XTW-n190-s0-0`, semente 7, 2 s: saídas diferentes (custos 18340 e 18355). |
| D2 | Verificador aceita nó duplicado sem erro (último vence) | `harness/verify.py:read_instance` | **Risco potencial** (integridade do verificador) | Nó 2 declarado duas vezes com coordenadas (100000,0) e (5,5): usado (5,5), sem erro. Só importa se um arquivo malformado entrar em `data/`. |
| D3 | Linha de rota malformada é descartada em silêncio | `harness/verify.py:parse_solutions` | **Risco potencial** (direção segura) | `Route #2: 2 -1` some; a solução fica sem clientes e é rejeitada com "clientes não visitados". Nenhum falso aceite observado. |
| D4 | Manifesto de `data/` é fixado na primeira execução (confiança no primeiro uso) | `harness/judge.py:manifest` | **Risco potencial** | Código lido; um `data/` já alterado antes da primeira execução seria aceito como referência. |
| I1 | Socket do juiz com modo `0755` (umask padrão) e operações que gastam dinheiro no mesmo socket | `harness/judge.py` (`OPS`, `Server`), `harness/lab.py` | **Risco potencial; não testável aqui** | Modo medido: `0o755`. O isolamento real depende do `bwrap` (ro-bind de `ipc/`), que não está instalado neste ambiente. |
| I2 | Sem exclusão mútua entre `lab2/env.py:evaluate` (todos os núcleos físicos) e o juiz (núcleos sem o reservado) | `lab2/env.py:166`, `harness/judge.py:CPUS` | **Risco potencial** | Nenhum `flock`/arquivo de trava no código (`grep`). Não há evidência de execução simultânea. |
| I3 | Dois contadores de orçamento independentes (`lab2/state/.../spent.json` e `results/budget.json`) | `lab2/env.py`, `harness/judge.py` | **Risco potencial** | Leitura de código; não reproduzido. |
| L1 | Lista compartilhada entre threads em `lab2/env.py:evaluate` causa núcleo duplicado | `lab2/env.py:166-190` | **Não é defeito** (corrige a afirmação anterior) | 200 tentativas com 64 jobs em 8 threads: 0 atribuições duplicadas. Sob CPython, `list.pop()`/`append()` são atômicos e o pool tem tamanho igual ao número de núcleos. |
| L2 | Extração de zip sem validação (Zip Slip) no worker remoto | `lab2/cluster.py` | **Preventiva** | Reproduzido o bloqueio após a correção (`../evil.txt` recusado). O caminho do zip é `PurePosixPath` de arquivos validados por `safefs.read_bytes`, que recusa `..` (leitura de código). Não há caminho alcançável por agente hoje. |
| V0 | Erro de sintaxe em `harness/agent.py:96` no Python 3.11 | `harness/agent.py:96` | **Defeito confirmado** (sintaxe) | Compilação em memória falha com `f-string` (aspas reutilizadas; a sintaxe é aceita a partir do 3.12 pela PEP 701, não testado aqui). Arquivo congelado: correção pendente de aprovação. |
| V-ok | Verificador: cliente faltante, espera até a janela, atraso, horizonte | `harness/verify.py:check` | **Correto** | Quatro casos calculados à mão: todos batem com o verificador. Solver e verificador concordam exatamente nos custos de 2 casos reais (18340 = 18340; 17085 = 17085). |

Observação sobre o primeiro teste de horizonte: a primeira versão do probe esperava rejeição com chegada em 40
e horizonte 44. Estava errado (40 ≤ 44 é viável). O verificador estava certo; o probe foi corrigido para horizonte 39.

## 2. Efeito nos resultados históricos

Fontes: os seis ledgers versionados (`results/ledger.jsonl`, `results/snapshots/ledger.harness-v1.jsonl`,
`arms/A`, `arms/A2`, `arms/B`, `arms/C`).

**Integridade da cadeia de hash.** Todas as seis cadeias estão íntegras (`Ledger.check()`).

**Versão do verificador.** Todas as execuções registradas foram conferidas pelo `verify.py` de SHA
`baa8b5b6…`, que é a versão atual. Nenhum ledger mostra mudança de verificador. Um verificador anterior não
está documentado, então não há como comparar a versão corrente com outra.

| Ledger | Entradas | Execuções | Verificadas pela versão atual |
|---|---|---|---|
| `results/ledger.jsonl` | 413 | 412 | 412 |
| `results/snapshots/ledger.harness-v1.jsonl` | 365 | 364 | 364 |
| `arms/A` | 88 | 88 | 88 |
| `arms/A2` | 88 | 88 | 88 |
| `arms/B` | 126 | 126 | 126 |
| `arms/C` | 198 | 198 | 198 |

**D1 (truncamento).** O efeito é sobre a busca, não sobre o registro. O juiz recalcula o custo com o verificador,
então os valores registrados estão corretos. Mas uma busca que otimiza distâncias erradas pode ter encontrado
soluções piores. O risco só existe para instâncias com distâncias acima de 65535 e n ≤ 5000.
- Nas 44 instâncias rastreadas (`research/cases`), a maior distância ao depósito é 1404: nenhuma é afetada.
- As 70 instâncias históricas distintas estão no intervalo 101 a 1421 clientes; todas caem no caminho `uint16`.
- Os arquivos dessas instâncias não estão nesta cópia (`data/` ausente). **A exposição das demais instâncias
  permanece não verificada.** Para fechar: com `data/` restaurado, calcular a distância máxima de cada
  `instance_sha` registrado no ledger.

**R1 (reprodutibilidade).** As trajetórias de busca de todas as execuções do histórico não são reproduzíveis
bit a bit. As soluções gravadas (`results/runs/*.sol`) continuam válidas: o verificador pode reconferi-las
sempre que `data/` estiver disponível. O que se perde é a capacidade de regenerar a mesma solução. Qualquer
comparação entre braços que dependa de uma execução única deve considerar essa variância.

**D2, D3, D4.** Nenhum efeito observado. Os casos rastreados não têm nós duplicados. Para as instâncias fora desta
cópia, a verificação depende do conteúdo de `data/` no momento da primeira execução (D4).

**Não afetados.** Não há evidência de que a corrida de lab2 (L1) tenha afetado qualquer medição, já que a
hipótese não se reproduziu.

## 3. O que não foi possível reproduzir aqui

- Isolamento do sandbox e da socket do juiz (I1): exige `bwrap`, ausente neste ambiente (`make doctor`).
- Sobreposição de núcleos entre lab2 e juiz (I2) em execução real: exige máquina com mais núcleos e ambas as
  ferramentas ativas.
- Qualquer experimento com LLM ou remoto: não executado, por determinação.

## 4. Próximos passos

1. Aprovar ou recusar a alteração de arquivos congelados (D1, V0, D2, D3, D4, I1). Cada uma exige novo
   `docs/INFRA_CONGELADA.sha256` e, por protocolo, registro de mudança.
2. Restaurar `data/` para fechar a análise de exposição de D1 nas 70 instâncias.
3. A proposta V2 está em `docs/PROTOCOLO_V2.md`. A V1 não foi alterada.

## 5. Reconciliação das contagens de execuções (atualização)

A cifra de "1.095 execuções" citada anteriormente **não tem fonte**: foi um erro meu. Contagem reproduzível:

| Fonte | Execuções `run` |
|---|---|
| `results/ledger.jsonl` (vivo) | 412 |
| `results/snapshots/ledger.harness-v1.jsonl` | 364 |
| `arms/A`, `arms/A2`, `arms/B`, `arms/C` | 88 + 88 + 126 + 198 = 500 |
| Soma por arquivo | 1.276 |

Causa da diferença: o snapshot é um **prefixo exato** do ledger vivo. Todas as 364 entradas têm o mesmo hash de
cadeia no ledger vivo (`snapshot é prefixo de live: True`). Somar os dois conta cada uma duas vezes.

**Total único: 912 execuções** (412 + 500), sem sobreposição entre braços e o ledger vivo.
