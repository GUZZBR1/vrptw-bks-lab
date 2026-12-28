// Enumeração EXAUSTIVA de movimentos simples sobre uma solução: ela é um ótimo local?
//   localopt instancia.vrp solucao.sol  -> contagem de movimentos viáveis e que melhoram, por vizinhança
#define main sisr_main
#include "../core/sisr.cpp"
#undef main

struct R2 { vector<int> v; int load = 0, dist = 0; };
int main(int argc, char** argv) {
  Instance in;
  in.load(argv[1]);
  auto sol = readSolution(argv[2], in.n);
  auto dist = [&](const vector<int>& v) { int p = 0, d = 0; for (int c : v) d += in.d(p, c), p = c; return d + in.d(p, 0); };
  auto ok = [&](const vector<int>& v) {
    int t = in.e[0], p = 0, q = 0;
    for (int c : v) { q += in.q[c]; t = std::max(t + in.s[p] + in.d(p, c), in.e[c]); if (t > in.l[c]) return false; p = c; }
    return q <= in.Q && t + in.s[p] + in.d(p, 0) <= in.H;
  };
  int m = sol.size();
  vector<int> D(m), Q(m, 0);
  for (int r = 0; r < m; r++) { D[r] = dist(sol[r]); for (int c : sol[r]) Q[r] += in.q[c]; }
  const char* names[] = {"realocar(1-3)", "trocar(1-2)", "2-opt*", "intra(2-opt)"};
  long long feas[4] = {0}, imp[4] = {0};
  long long best = 0;
  vector<int> a, b;
  auto take = [&](int k, int delta, bool feasible) {
    if (!feasible) return;
    feas[k]++;
    if (delta < 0) imp[k]++, best = std::min(best, (long long)delta);
  };
  // só monta e simula a rota quando a variação de distância pode interessar: conta viáveis que melhoram
  auto eval = [&](int k, int r, int s, const vector<int>& x, const vector<int>& y) {
    int delta = dist(x) - D[r] + (s >= 0 ? dist(y) - D[s] : 0);
    if (delta >= 0) return;
    take(k, delta, ok(x) && (s < 0 || ok(y)));
  };
  for (int r = 0; r < m; r++) {
    int L = sol[r].size();
    for (int i = 0; i < L; i++)
      for (int len = 1; len <= 3 && i + len <= L; len++) {
        vector<int> seg(sol[r].begin() + i, sol[r].begin() + i + len), rest = sol[r];
        rest.erase(rest.begin() + i, rest.begin() + i + len);
        int gain = D[r] - dist(rest);
        for (int s = 0; s < m; s++) {
          const vector<int>& base = s == r ? rest : sol[s];
          for (int p = 0; p <= (int)base.size(); p++) {
            int u = p ? base[p - 1] : 0, v = p < (int)base.size() ? base[p] : 0;
            int add = in.d(u, seg.front()) + in.d(seg.back(), v) - in.d(u, v);
            for (int j = 1; j < len; j++) add += in.d(seg[j - 1], seg[j]);
            if (add >= gain) continue;
            a = base;
            a.insert(a.begin() + p, seg.begin(), seg.end());
            if (s == r) take(0, add - gain, ok(a));
            else take(0, add - gain, ok(a) && ok(rest));
          }
        }
      }
  }
  for (int r = 0; r < m; r++)
    for (int s = r + 1; s < m; s++) {
      int L = sol[r].size(), M = sol[s].size();
      for (int i = 0; i < L; i++)
        for (int li = 1; li <= 2 && i + li <= L; li++)
          for (int j = 0; j < M; j++)
            for (int lj = 1; lj <= 2 && j + lj <= M; lj++) {
              // filtro barato: ganho de distância só com as arestas trocadas
              int p = i ? sol[r][i - 1] : 0, n = i + li < L ? sol[r][i + li] : 0;
              int pp = j ? sol[s][j - 1] : 0, nn = j + lj < M ? sol[s][j + lj] : 0;
              int delta = in.d(p, sol[s][j]) + in.d(sol[s][j + lj - 1], n) + in.d(pp, sol[r][i]) + in.d(sol[r][i + li - 1], nn)
                        - in.d(p, sol[r][i]) - in.d(sol[r][i + li - 1], n) - in.d(pp, sol[s][j]) - in.d(sol[s][j + lj - 1], nn);
              if (delta >= 0) continue;
              a.assign(sol[r].begin(), sol[r].begin() + i);
              a.insert(a.end(), sol[s].begin() + j, sol[s].begin() + j + lj);
              a.insert(a.end(), sol[r].begin() + i + li, sol[r].end());
              b.assign(sol[s].begin(), sol[s].begin() + j);
              b.insert(b.end(), sol[r].begin() + i, sol[r].begin() + i + li);
              b.insert(b.end(), sol[s].begin() + j + lj, sol[s].end());
              take(1, delta, ok(a) && ok(b));
            }
      for (int i = 0; i <= L; i++)
        for (int j = 0; j <= M; j++) {
          int u = i ? sol[r][i - 1] : 0, v = i < L ? sol[r][i] : 0, x = j ? sol[s][j - 1] : 0, y = j < M ? sol[s][j] : 0;
          if (in.d(u, y) + in.d(x, v) - in.d(u, v) - in.d(x, y) >= 0) continue;
          a.assign(sol[r].begin(), sol[r].begin() + i);
          a.insert(a.end(), sol[s].begin() + j, sol[s].end());
          b.assign(sol[s].begin(), sol[s].begin() + j);
          b.insert(b.end(), sol[r].begin() + i, sol[r].end());
          eval(2, r, s, a, b);
        }
    }
  for (int r = 0; r < m; r++)
    for (int i = 0; i < (int)sol[r].size(); i++)
      for (int j = i + 1; j < (int)sol[r].size(); j++) {
        a = sol[r];
        std::reverse(a.begin() + i, a.begin() + j + 1);
        eval(3, r, -1, a, a);
      }
  for (int k = 0; k < 4; k++) printf("%s %lld ", names[k], imp[k]);
  printf("melhor_delta %lld\n", best);
}
