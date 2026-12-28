# Evidências de experimentos anteriores (material, não instrução)

Medidas numa máquina de 8 núcleos físicos, sobre um conjunto de desenvolvimento pequeno. Podem não generalizar.

- Partindo da melhor solução pública, o SISR global não melhorou nenhuma das 11 instâncias em 30 s, com
  cinco temperaturas. Em n979 a solução corrente ficava ~140 unidades acima da melhor mesmo a baixa temperatura.
- `solver_dec.cpp` (re-otimização de grupos de rotas vizinhas com aceitação local): partindo de soluções ruins,
  gap médio 0,98% contra 1,37% do SISR em 30 s. Do zero, em 16 instâncias não usadas no ajuste, 26x22 contra o
  SISR (p=0,67): menos rotas excedentes (0,40 x 0,58), distância pior nas maiores (+3,9% com a mesma frota).
- Partindo das soluções públicas, 240 s nas 24 maiores abertas: nenhuma melhoria, com SISR nem com a decomposição.
- Construção dedicada só a reduzir frota deixa menos rotas. Uma fase intermediária de SA global não mudou nada.
- Controle online dos parâmetros dos subproblemas: eliminou mais rotas e piorou a distância.
- Ajuste de parâmetros: ranking em 8 s teve correlação de posto 0,69 com 40 s.
- Dois processos no mesmo núcleo físico rodam ~33% mais devagar cada.

- Fase 5: sisr_cap.cpp (excesso de carga penalizado na fase de frota) não reduziu frota em n655/n733 (35 s, 1 semente, ids 195-198). Sem contadores de quanto o excesso foi usado; não testado com tempo perto de 1,8·n s.
