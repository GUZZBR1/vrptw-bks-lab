# Issue #4: correlação de ranking entre orçamentos curtos e o orçamento oficial

Pergunta: a ordem das variantes do SISR em 60 s ou 300 s prevê a ordem com o orçamento oficial (1,8·n s)?
Critério de ranking: lexicográfico (rotas, distância). Instâncias: XLTW-Test-n1048 e XLTW-Test-n2028.

## Arquivos
- `summary.json`: resultados por instância, variante, semente e orçamento (`[rotas, distância]`), e correlações de Spearman/Kendall.
- `jobs_60s.json`, `jobs_300s.json`: lotes enviados.
- `full/*.sol`: soluções completas (orçamento oficial) das variantes em s1.
- `kaggle_lote001_summary.json`, `kaggle_lote002_summary.json`: resumos dos lotes remotos (Kaggle). Renomeados a partir de `research/remote_runs/lote00{1,2}/` para não colidir com os lotes locais `lote0NN`.

## Resultados principais
| Instância | Correlação 60 s vs. completo | 300 s vs. completo |
|---|---|---|
| n1048 | Spearman +0,60 / Kendall +0,33 | +1,00 / +1,00 |
| n2028 | Spearman −0,80 / Kendall −0,67 | 0,00 / 0,00 |

Sementes s1 vs. s2 em n2028 (Kaggle): +1,00 / +1,00 nos dois orçamentos.

## Ressalvas estatísticas (revisão do PR #6)
- As correlações contra o orçamento completo usam **N = 4 variantes e 1 semente (s1)**. Com N = 4, mesmo ρ = 1,0 tem p ≈ 0,083: o poder é baixo e os números são descritivos, não uma prova.
- Em n1048, semente s2, 300 s: `stall_005` ficou em #3 (8 rotas, 52078), atrás de `interleave` (#1, 8, 51576) e `baseline` (#2, 8, 51782). Em s1 essa inversão não aparece. A ordem não é estável entre sementes.
- Em n2028 a 60 s a ordem se inverte em relação ao orçamento completo enquanto a frota ainda cai (k 103→99). Isso sugere que 60 s não é um proxy seguro para essa instância.

## Conclusão atual
60 s não é um proxy confiável. 300 s reproduz a ordem quando a frota já estabilizou (n1048), mas não quando k ainda cai (n2028). Para decidir um proxy, são necessárias mais sementes e mais variantes; isso não foi feito.
