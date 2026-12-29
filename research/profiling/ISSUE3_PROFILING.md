# Issue #3 — Profiling de hotspots do `core/sisr.cpp` em `n >= 5.000`

## Metodologia
- Ambiente: Linux WSL2 (`6.6.87.2-microsoft`), 6 núcleos físicos (`[0, 2, 4, 6, 8, 10]`), `g++ -O3 -march=native -std=c++17`.
- `perf` não está disponível neste kernel WSL2 (`linux-tools-6.6.87.2-microsoft` ausente).
- Usamos duas medições complementares:
  1. `gprof` (`-O3 -march=native -pg -g -fno-inline`) por 60 s em `XLTW-Test-n5061.vrp` e `XLTW-Test-n10001.vrp` para contagens exatas de chamadas e atribuição de funções.
  2. Binário de produção (`-O3 -march=native`, sem `-pg`) por 15 s para vazão real de iterações/s.

## Vazão real (`-O3 -march=native`, 15 s, 1 núcleo físico)

| Instância | `n` | Iterações (15 s) | Iterações/s | Rotas | Distância |
|---|---:|---:|---:|---:|---:|
| `XLTW-Test-n5061.vrp` | 5.060 | 343.168 | **22.878** | 226 | 210.721 |
| `XLTW-Test-n10001.vrp` | 10.000 | 503.936 | **33.596** | 264 | 496.075 |

*(Observação: `n10001` faz mais iterações/s que `n5061` porque tem rotas mais curtas em média — `10000/264 ≈ 38` clientes/rota — tornando `refresh(r)` e varreduras locais mais baratos.)*

## Hotspots e contagens (`gprof`, 60 s)

| Função / linha em `core/sisr.cpp` | `n5061` (chamadas) | `n10001` (chamadas) | Achado |
|---|---:|---:|---|
| `Instance::raw(int, int)` (L46) | 143.311.485 | 101.303.595 | **Desativação da matriz em `n > 5000` (L88):** `if (n <= 5000)` impede `mat`, forçando `hypot()` em ponto flutuante em todo acesso a distância. |
| `Instance::d(int, int)` (L50) | 100.250.841 | 100.680.525 | ~100M chamadas só na inicialização de `n10001`. |
| `Solver::buildNeighbors()` (L139) | 1 (`2,74 s` total) | 1 (`7,96 s` total)* | Loop `O(n²)` calculando `prox()` para cada par + `partial_sort` de `n` pares `pair<double,int>` por cliente. *(Nota: `tmp` é declarado **fora** do loop e só recebe `tmp.clear()`, que preserva a capacidade — portanto ele só realoca `~log2(n) ≈ 14` vezes na primeira iteração. As `25,6M` / `100M` chamadas atribuídas a `_M_realloc_insert` são artefato de instrumentação do `gprof` com `-fno-inline`.)* |
| `Solver::findInsertion(int)` (L248) | 437.471 | — | Varre vizinhos granulares + `consider()` (48,8M chamadas em `n5061`). |
| `Solver::tryEject(...)` (L377) | 40.741 | — | Segundo maior custo de busca durante a fase de frota em `n5061`. |
| `Solver::refresh(int)` (L183) | 474.603 | — | Recálculo linear `O(|r|)` dos vetores `E`/`L` após cada mudança na rota. |

*\*Em `n10001` com `-pg -fno-inline`, o overhead de instrumentação fez `buildNeighbors()` + fase inicial levar `70,9 s` (0 iterações de busca em 60 s). Em `-O3` puro, a fase de busca rodou normalmente a `33.596 iter/s`.*

## Gargalos e oportunidades concretas de aceleração (CPU / SIMD / GPU)
1. **Matriz de distâncias para `n = 10.000`:** `10001² × 2 bytes (uint16_t)` ocupa apenas **~200 MB** de RAM — cabe folgado tanto no PC quanto no Kaggle/Colab. Remover o limite `n <= 5000` (ou torná-lo `n <= 15000`) elimina `hypot()` no loop interno.
2. **`buildNeighbors()` (L139):**
   - Adicionar `tmp.reserve(in.n)` (evita apenas as `~log2(n) ≈ 14` realocações iniciais; `tmp` já é reaproveitado entre iterações via `tmp.clear()`). O custo real é o `O(n²)` de `prox()` e do `partial_sort`.
   - Usar `std::nth_element` antes de ordenar apenas os `K=100` melhores (ou manter um max-heap fixo de tamanho `K`), evitando `partial_sort` sobre `10.000` elementos.
   - Calcular a proximidade `prox()` com `float`/`int` e vetorização SIMD (`-mavx2` / `#pragma omp simd`) em vez de `double` + lambda.
3. **Cache locality em `refresh(r)` e `consider()`:**
   - Usar `posOf` e coordenadas `x, y` compactadas em SoA (`float x[], y[]`) melhora localidade de L1/L2 em `n >= 5.000`.
   - Em `refresh(r)`, recálculo incremental (a partir da posição editada `p`) reduz trabalho linear em rotas longas.
4. **GPU:** pouco indicada para o loop sequencial de ruína/recriação atual (`O(38)` clientes/rota com muitos desvios de janela de tempo e rollback). **Maior retorno imediato está em CPU:** (a) ativar matriz `uint16_t` para `n <= 15.000`, (b) corrigir `buildNeighbors()`, (c) incrementalizar `refresh(r)`.

## Ressalva sobre o ranking (issue #4)
As correlações de ranking citadas em `research/issue4/` usam apenas 4 variantes e 1 semente (s1) contra o orçamento completo.
Com N=4, mesmo ρ=1,0 dá p≈0,083: o teste tem pouco poder. A semente s2 mostra inversões (n1048 a 300 s: `stall_005` ficou em #3, atrás de `interleave` #1 e `baseline` #2; em s1 não houve inversão). Ver `research/issue4/README.md`.
