# Pré-registro: reação ao travamento da frota no champion_seq (2026-12-29)

**Estado: RASCUNHO.** Nenhuma variante foi escrita ou executada. Os itens marcados [ABERTO] dependem do diagnóstico
(`docs/PREREGISTRO_DIAG_FROTA.md`) e serão fechados em commit antes da primeira execução.

**Motivação (descritiva, 1 semente).** No tempo oficial, em 7 XTW, o v3 com 1 thread terminou uma rota acima do recorde
em n701 e n1001. A 300 s, em 8 XLTW-Test, `champion_seq` perdeu 6 pares para o v3 com 1 thread, 4 deles por uma rota.
O `PACE` explica mal essas derrotas: em n2028, n2727 e n3408 o v3 cortou a última rota antes de o sequencial desistir.

**Base:** `workspace/exp/champion_seq.cpp`, commit edd21e0 (sem `-DFLEET_DIAG` o binário atual é idêntico).

## Braços
Mesmo orçamento de frota e mesmo piso; muda só o que se faz ao travar.
- **CONTROLE:** insiste. **F3 pura:** perturba a temperatura constante. **CICLO:** a mesma quantidade de iterações, mas
  resfriando. F3 e CICLO iguais entre si indicam que o ganho vem da perturbação, não da distância.

```
P <- PACE*L;  R <- 0,35*L;  Dint <- 1600*n iterações;  Tq <- 0,25*T0       # tempos virtuais
best <- construção();  atual <- best;  a <- a0;  maiorEspera <- 0

enquanto V() < P - R e K(best) > LB e não parar:
    (s, evento, espera) <- FROTA(atual, prazo = P - R, travar = max(a*n, 2*maiorEspera))
    se evento = CORTE:                              # K(s) < K(atual) = K(best)
        best <- s;  atual <- s;  maiorEspera <- max(maiorEspera, espera);  a <- a0;  continuar
    se evento = PRAZO: sair
    a <- 2*a                                        # TRAVOU
    se V() + custoEstimado(Dint) > P - R: sair
    CONTROLE:  FROTA continua do estado travado por mais Dint;  continuar
    F3 PURA:   atual <- RR(atual, K fixo, Tq constante, Dint)
    CICLO:     atual <- RR(atual, K fixo, Tq -> TF, Dint)
    se atual é melhor que best (K, depois D): best <- atual

best <- RECOZIMENTO(best, T0 -> TF, duração = P - V())                     # sempre >= R
enquanto não parar: best <- melhor(best, REAQUECIMENTO(best))
```
- `atual` é a solução completa entregue à próxima FROTA e à próxima RR, mesmo quando sua distância é pior; `best` é o
  incumbente global e só muda para melhor. K(atual) = K(best) sempre, então um corte em `atual` melhora `best`.
- Se RR cortar uma rota por acaso, conta como CORTE.
- Nenhuma decisão lê `wall()`. Toda chamada interna recebe P - R como prazo absoluto.
- [ABERTO] `a0`; se a troca automática de rota do código (mais de 12 sem lugar) fica ligada; se F3 e CICLO seguem ambos.

## Partição
| Conjunto | Instâncias | Uso |
|---|---|---|
| Calibração | XTW-n701, XTW-n1001, XLTW-Test-n2028, n2727 | diagnóstico e escolha de `a0` (no máximo 3 valores, deixando uma de fora) |
| Triagem | XLTW-Test-n1048, n1701, n2541, n3408, n4063, n5061, n5406, n8028, n9160, n10001; XTW-n895, n957 | escolher entre F3 e CICLO; 300 s, sementes 11 e 12 |
| Confirmação | as 24 abaixo | uma única execução; sementes 21 e 22 |
| `sealed/` | — | intocado |

**Confirmação** (sorteio de `research/fleet_diag/sample_confirm.py`, 62 sem execução registrada, 8 por faixa de tamanho):
n1328, n1794, n1934, n2121, n2261, n2494, n2867, n2961; n3007, n3054, n3147, n3241, n3888, n4245, n4340, n4436; n5902,
n6168, n6305, n7353, n7516, n7683, n8207, n9571. Em 8 delas a demanda toda cabe em um veículo: a frota é limitada só
pelo tempo, onde se espera mais efeito do CICLO.

## Análise da confirmação
- **Dois braços:** o vencedor da triagem contra o CONTROLE. Tempo oficial, um processo por núcleo físico.
- **Unidade:** a instância. dK = média, nas 2 sementes, de K(variante) - K(controle).
- **Teste primário:** permutação por troca de sinal sobre a média de dK, unilateral, 5%, 99.999 sorteios, semente 1.
  Preferido ao Wilcoxon porque são esperados muitos zeros e empates.
- **Sucesso:** tudo viável, dK médio < 0 e p <= 0,05. **Sem evidência:** p > 0,05. **Fracasso:** dK médio > 0 ou qualquer
  solução inviável.
- **Secundários, sem decidir:** distância nos pares com K igual (recorte enviesado); dK por folgada/apertada e por faixa.
- **Poder simulado (24 x 2):** 88% para -0,25 rota por instância e 44% para -0,15, supondo 33% de discordância de K
  entre sementes, medida em testes de 30 e 60 s. No tempo oficial a discordância pode ser outra.

**Custo:** confirmação 212 h-núcleo, ~26,5 h nos 8 núcleos dedicados. Triagem com 3 braços: 72 execuções, 45 min.
Sem gasto com modelo.
