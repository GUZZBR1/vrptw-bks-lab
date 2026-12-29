// Teste de equivalência: carrega uma instância com o solver indicado em SOLVER_FILE e imprime
// o hash de todas as distâncias que a busca usa (d(a,b)) e o tamanho da matriz de 16 bits.
#define main solver_main
#include SOLVER_FILE
#undef main
#include <cstdio>

int main(int argc, char** argv) {
  if (argc < 2) return 2;
  Instance in;
  in.load(argv[1]);
  uint64_t h = 1469598103934665603ULL;
  for (int a = 0; a <= in.n; a++)
    for (int b = 0; b <= in.n; b++) h = (h ^ (uint64_t)(uint32_t)in.d(a, b)) * 1099511628211ULL;
  printf("%016llx %zu\n", (unsigned long long)h, in.mat.size());
  return 0;
}
