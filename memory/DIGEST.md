# Memória do laboratório

## Hipóteses
- **H1** [inconclusiva] Ejeção de trecho (Nagata & Bräysy) dentro do SISR reduz a frota
  - 30 s: -0,08 rota, +0,45% distância, p=0,84. Ver H5 para o regime longo. (ledger 4…51)
- **H2** [inconclusiva] Aceitar platôs (mesma ausência ponderada) na fase de frota ajuda
  - 30 s, validação: p=0,84. Mantido ligado (em n502 acelera a fase de frota, exploratório). (ledger 52…99)
- **H3** [confirmada] Temperatura 300->1 é melhor que 60->0.6
  - -0,84% de distância, 19x5, p=0,0066. Vira padrão. (ledger 100…147)
- **H4** [inconclusiva] Penalizar o push-forward na inserção (wtime=0.3) reduz a frota
  - wtime=0.3 sem ganho (+0,08 rota, p=0,84). Não usar. (ledger 148…195)
- **H5** [inconclusiva] Ejeção reduz a frota em instâncias grandes com mais tempo (90 s)
  - rotas -0.125, distância +0.049%, {'A': 14, 'B': 10, 'empate': 0}, p=0.5413 (ledger 208…243)

## Notas
- Exploratório, fora do juiz (semente 1, n502/n1001): semear a ruína em cliente ausente ajuda pouco; gran=100 piora; cbar=5 arruína a distância. n502 e n1001 foram usados para ajuste e ficam fora da validação.
