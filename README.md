# VRPTW BKS Lab

Experimentos para melhorar soluções conhecidas de roteamento com janelas de tempo.
O objetivo é lexicográfico: primeiro menos veículos, depois menor distância.
O [verificador independente](harness/verify.py) recalcula viabilidade e distância, sem confiar no custo declarado.

## Começar sem gastar recursos externos

Linux, Python 3.11+, GNU Make, coreutils e g++ com C++17. Os testes offline usam apenas a biblioteca padrão e arquivos versionados.

```sh
make check         # hashes da infraestrutura, testes offline e sintaxe dos dois solvers
make test          # somente tests/; serviços remotos simulados
make doctor        # lista executáveis encontrados e pré-requisitos ausentes
```

Não execute descoberta de testes na raiz: scripts históricos de integração têm efeitos colaterais.
`lab2/test_cluster.py` usa Kaggle e Colab reais; `lab2/run.py` e `harness/agent.py` gastam créditos. Não execute sem autorização. Não rode a avaliação lacrada para desenvolvimento.

## Onde trabalhar

| Caminho | Finalidade |
|---|---|
| `core/sisr.cpp`, `core/dec.cpp` | referências congeladas: remoção/reinserção e decomposição por rotas |
| `harness/` | juiz de instâncias completas, congelado; mudanças de protocolo exigem nova versão |
| `lab2/` | recuperação de melhorias históricas em 24 casos de desenvolvimento e 12 de confirmação |
| `research/`, `docs/` | medições, [investigação](docs/INVESTIGACAO.md) e [pré-registro](docs/PREREGISTRO_RECUPERACAO.md) |
| `arms/`, `results/`, `workspace/exp/` | histórico experimental e variantes, não substitutos das referências |

## Preparação local

Para o laboratório de recuperação, instale também `bwrap`, `prlimit` e `taskset` com suporte a namespaces Linux. `python3 lab2/env.py prepare` cria um estado novo em `lab2/state/` usando `research/cases`, `recovery.json` e `classic_sweep.json`. Para outro estado, exporte `LAB2_STATE` com caminho absoluto ainda inexistente. Não compartilhe o mesmo estado entre juízes. Não publique o diretório `judge/`. A preparação atual substitui NAME e remove COMMENT; estados antigos não são migrados.

Para instâncias completas, obtenha XTW e XLTW-Test da CVRPLib fora do Git: `data/xtw/*.vrp`, `data/xtw_bks/*.sol`, `data/xltw_test/*.vrp` e a tabela de referência `data/xtw_bks_table.json` do experimento. Esses dados não são necessários para `make check`. A referência PyVRP requer `pyvrp` em ambiente virtual. Veja [AGENTS.md](AGENTS.md) para compilação e restrições.

## Interpretação, orçamento e repetição

Cada caso pesa igualmente: calcula-se a fração da redução conhecida (limitada a 100%), depois a média entre sementes e por fim entre casos. Menos rotas vale 100%; execução inválida vale zero. A soma das distâncias favoreceria casos com ganhos grandes.

- `lab2/env.py`: reserva por execução o limite solicitado mais 5 s antes de lançar o lote. Após validação, cobra o tempo de parede medido em um núcleo por execução. Uma interrupção sem resultados completos mantém a reserva inteira. Compilação fica fora dessa cobrança. A CPU do kernel é contabilizada separadamente no mesmo saldo.
- `lab2/cluster.py`: reserva por shard o timeout vezes dois núcleos. Na coleta, cobra segundos × metade das CPUs lógicas (mínimo um núcleo); resultados ausentes, inválidos ou de outro lote custam a reserva. Após interrupção, consulte `judge/cluster.json` e colete o ticket existente antes de reenviar. Reservas não são garantia de limite rígido se a máquina tiver mais núcleos ou houver atraso.
- Novas linhas privadas de `judge/log.jsonl` contêm `rows` com `permutation`. Para reproduzir os **dados de entrada** no processo confiável, passe `replay={(r['case'], r['seed']): r['permutation'] for r in rows}` a `env.evaluate` com o mesmo fonte, partição, limite e sementes. Não exponha esse mapa ao agente. O relógio e o hardware ainda podem alterar os resultados. Registros anteriores sem esse campo não permitem repetição exata.
