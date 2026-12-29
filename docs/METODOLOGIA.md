# Metodologia do VRPTW BKS Lab

Este documento descreve a metodologia, a arquitetura de avaliação e os protocolos experimentais do **VRPTW BKS Lab**, que investiga melhorias nas melhores soluções conhecidas (BKS) do problema de roteamento de veículos com janelas de tempo (VRPTW) no [CVRPLib BKS Challenge](https://galgos.inf.puc-rio.br/cvrplib/en/challenges/3/overview).

O princípio do projeto é trocar tentativa e erro sem controle por um laboratório em que hipóteses são pré-registradas, medidas em instâncias com gabarito ou sob orçamentos justos, auditadas por um verificador independente e validadas fora do alcance do agente que otimiza.

---

## 1. Problema e critério de comparação

O objetivo é **lexicográfico**:

1. **Primeiro**, minimizar o número de rotas (veículos) `k`.
2. **Em empate em `k`**, minimizar a distância total `d`.

Cada cliente tem demanda, janela de tempo `[e, l]` e tempo de serviço `s`. Cada veículo tem capacidade `Q` e sai e volta ao depósito. Uma solução é viável se atende todos os clientes exatamente uma vez, respeita a capacidade e chega a cada cliente dentro da janela (esperar antes de `e` é permitido; chegar depois de `l` não é).

Toda solução candidata é revalidada pelo verificador independente (`harness/verify.py`), que recalcula viabilidade e distância arredondada. O custo declarado pelo solver nunca é aceito sem essa verificação.

### 1.1 Métrica do laboratório de recuperação (`lab2/`)

Um único caso com ganho absoluto grande domina a soma das distâncias (em `XTW-n289-s1-1`, o ganho conhecido é 306, e ele respondia pela maior parte do total; ver `docs/INVESTIGACAO.md`). Por isso a métrica principal é a **média por caso**:

- Para cada par `(caso, semente)`:
  - execução inválida ou fora do tempo vale `0`;
  - redução de frota (`k < k0`) vale `100%`;
  - caso contrário, a parcela recuperada é `min(1, max(0, (d0 - d) / (d0 - d1)))`, em que `(k0, d0)` é a solução anterior e `(k1, d1)` é o alvo conhecido.
- A média entre sementes é feita dentro de cada caso, e depois a média aritmética simples entre casos.

---

## 2. Arquitetura em camadas e isolamento

| Camada | Diretório | Papel | Política |
|---|---|---|---|
| Referências clássicas | `core/sisr.cpp`, `core/dec.cpp` | Solvers de linha de base: ruin-and-recreate (SISR) e decomposição por rotas. | **Congelados** por SHA-256 (`docs/INFRA_CONGELADA.sha256`). |
| Laboratório completo | `harness/` | REPL em sandbox (`bwrap` + `prlimit`), juiz independente, estatística e ledger em instâncias completas. | **Congelado**; mudança de protocolo exige nova versão. |
| Laboratório de recuperação | `lab2/` | 36 subproblemas com melhoria histórica conhecida: 24 de desenvolvimento e 12 de confirmação. Juiz, servidor MCP e execução remota (Kaggle/Colab). | Não alterar enquanto `lab2/run.py` estiver em execução. |
| Holdout lacrado | `sealed/` | Avaliação final, uma única vez, em instâncias nunca usadas no desenvolvimento. | Proibido para desenvolvimento e ajuste. |

Diretórios de apoio: `research/` (medições e scripts), `docs/` (investigação e pré-registros), `workspace/exp/`, `arms/` e `results/` (variantes e histórico; não substituem as referências).

```mermaid
flowchart LR
    subgraph Congelado
      core[core/ SISR e DEC]
      harness[harness/ juiz e sandbox]
    end
    subgraph Laboratorio
      lab2[lab2/ 36 casos dev/confirm]
      research[research/ e docs/]
      exp[workspace/exp, arms, results]
    end
    sealed[(sealed/ holdout)]
    lab2 -->|nota do juiz local| harness
    lab2 -->|subproblemas| core
    exp -.->|nunca| sealed
    research -.->|pré-registro antes de rodar| lab2
```

### 2.1 Segurança e prevenção de vazamento

- **Sem rede no código não confiável.** Os alvos são públicos na CVRPLib, então o código do agente roda sem rede (`bwrap` localmente; kernels com internet desligada). A exceção documentada é o Colab, que roda sob seccomp que permite apenas sockets locais; o lote não executa se o teste de rede não falhar.
- **Leitura segura de arquivos.** Arquivos escritos por código do agente são lidos via `harness/safefs.py`, para evitar vazamento por symlink.
- **Dev e confirm separados.** O agente nunca vê as soluções-alvo nem os 12 casos de confirmação. Eles são usados só depois da rodada, em `lab2/env.py confirm`.
- **Entradas anonimizadas.** Ao preparar `lab2/`, o cabeçalho `NAME` é substituído, `COMMENT` é removido, e a numeração dos clientes é embaralhada a cada avaliação.

---

## 3. Diagnóstico empírico que guia as hipóteses

Resumo de `docs/INVESTIGACAO.md`:

- As soluções públicas das 66 instâncias XTW abertas já são ótimos locais para movimentos simples (realocar 1–3, trocar 1–2, 2-opt\*, 2-opt).
- Entre um recorde e o seguinte, em 165 passos sem mudança de frota, o bloco que melhora tem mediana de **9 rotas**, **~200 clientes** e **64 arcos novos**. Só 6% cabem em 2 rotas.
- Decomposto em ciclos alternados, **156/165** passos não têm nenhum ciclo que seja viável e melhore sozinho. As falhas: capacidade 32%, subciclo 28%, janela 25%, só piora 15%.
- Com as rotas certas (36 subproblemas), o SISR recupera cerca de **23%** da melhoria (média por caso) em 30 s e **24%** em 120 s. O PyVRP recupera **11%** em 30 s. Quadruplicar o tempo e variar a temperatura (`t0` de 10 a 300) quase não muda o resultado (`research/classic_sweep.py`).

Conclusão: ganhos sobre recordes parecem exigir mecanismos que atravessam inviabilidade e mexem em várias rotas ao mesmo tempo (cadeias de ejeção, penalidades ajustadas, recombinação/EAX sobre o subproblema). Dar mais tempo ao mesmo operador local não basta. Essa conclusão vale para as decomposições testadas, não para todas.

### 3.1 Resultado do primeiro teste com LLM no banco de recuperação

O pré-registro (`docs/PREREGISTRO_RECUPERACAO.md`, com emendas) fixou o critério antes da execução: sucesso se o candidato recuperar pelo menos o dobro da referência nos 12 casos de confirmação. O resultado (`docs/RESULTADO_RECUPERACAO.md`) foi **fracasso**: 16,7% contra 20,3% da referência, com razão 0,82 e 10 empates em 12 casos. O teste tem pouco poder e uma única rodada; não mostra que a LLM não consiga, nem que o método genético seja pior.

---

## 4. Protocolo experimental

Todo experimento relevante segue cinco etapas:

1. **Pré-registro (`docs/PREREGISTRO*.md`).** Antes de rodar, registram-se hipótese, instâncias, sementes, orçamentos, baselines pareados e critério objetivo de sucesso, de parada ou de descarte. Emendas são datadas e registradas antes de qualquer execução que elas afetem.
2. **Triagem barata.** Experimentos no `lab2/` (`dev`, 24 casos) ou lotes curtos pareados, para descartar ideias que não superam o baseline.
3. **Execução pareada.**
   - Comparações usam o mesmo conjunto de instâncias, sementes e limite de tempo.
   - Em instâncias grandes (XLTW-Test), execuções de 60 s a 300 s podem inverter o ranking enquanto a frota `k` ainda cai. Triagens curtas são **filtro exploratório**, nunca prova contra o orçamento oficial de `1,8·n` s.
   - Com N pequeno (ex.: 4 variantes e 1 semente), correlações de ranking têm baixo poder. Relate o N e o poder junto com o número.
4. **Contabilidade de tempo e hardware.**
   - Relógios com `time.monotonic()`.
   - A reserva de orçamento é feita antes do despacho do lote. Execuções interrompidas mantêm a reserva cobrada.
   - Em nuvem (Kaggle), 4 vCPUs lógicas correspondem a 2 núcleos físicos. Medições de contenção diferente não são misturadas sem informar esse fator.
5. **Confirmação e avaliação final.**
   - Candidatos que passam no critério de `dev` são avaliados nos 12 casos de `confirm`.
   - O holdout `sealed/` só é usado no fim de todo o ciclo, em uma única execução (`harness/sealed_eval.py`).

---

## 5. Governança, custos e colaboração

- **Integridade:** antes de aceitar mudanças, rodar `sha256sum -c docs/INFRA_CONGELADA.sha256` e os testes offline (`make check`).
- **Gasto sob aprovação:** testes de infraestrutura não dependem de créditos de LLM nem de serviços externos. Testes remotos reais (`lab2/test_cluster.py`) e rodadas de agente (`lab2/run.py`, `harness/agent.py`) exigem autorização explícita. Custo de inferência é informado separadamente do custo de CPU.
- **Artefatos:** resultados de lotes remotos ficam em subdiretórios com nome próprio, para evitar colisão em nomes genéricos como `lote001`.
- **Sem submissões automáticas:** o repositório é privado. Nenhuma melhoria é reivindicada sem arquivo `.sol` verificado pelo juiz independente.
