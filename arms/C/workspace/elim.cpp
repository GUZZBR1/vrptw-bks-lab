// VRPTW: ruin-and-recreate por remoção de cadeias (SISR, Christiaens & Vanden Berghe 2020)
// com fase de redução de frota e recozimento. Sequencial (uma thread).
//
//   solver instancia.vrp tempo_s semente [--init sol] [--pool arq] [--focus arq] [--chave valor]
//
// Imprime somente a melhor solução, no formato CVRPLIB, ao fim do tempo ou em SIGTERM.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>
using std::vector;

static volatile std::sig_atomic_t g_stop = 0;
static void on_term(int) { g_stop = 1; }

struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ULL + 0x2545F4914F6CDD1DULL) {
    for (int i = 0; i < 8; i++) next();
  }
  uint64_t next() {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return s;
  }
  int below(int n) { return (int)(next() % (uint64_t)n); }
  double real() { return (next() >> 11) * (1.0 / 9007199254740992.0); }
};

struct Instance {
  int n = 0, Q = 0, H = 0;
  vector<int> x, y, q, s, e, l;
  vector<uint16_t> mat;  // usado quando n é pequeno o bastante
  int raw(int a, int b) const {
    double dx = x[a] - x[b], dy = y[a] - y[b];
    return (int)(std::sqrt(dx * dx + dy * dy) + 0.5);
  }
  int d(int a, int b) const { return mat.empty() ? raw(a, b) : mat[(size_t)a * (n + 1) + b]; }
  void load(const char* path) {
    std::ifstream in(path);
    if (!in) {
      fprintf(stderr, "não abriu %s\n", path);
      exit(2);
    }
    std::string line, sec;
    int dim = 0;
    while (std::getline(in, line)) {
      std::istringstream is(line);
      std::string tok;
      if (!(is >> tok)) continue;
      if (tok == "DIMENSION" || tok == "CAPACITY") {
        std::string c;
        int v;
        is >> c >> v;
        if (tok == "DIMENSION") {
          dim = v;
          n = v - 1;
          x.assign(v, 0), y = q = s = e = l = x;
        } else
          Q = v;
        continue;
      }
      if (tok.find("_SECTION") != std::string::npos) {
        sec = tok;
        continue;
      }
      if (!std::isdigit((unsigned char)tok[0]) || sec.empty()) continue;
      int i = std::stoi(tok) - 1;
      if (i < 0 || i >= dim) continue;
      if (sec == "NODE_COORD_SECTION") is >> x[i] >> y[i];
      else if (sec == "DEMAND_SECTION") is >> q[i];
      else if (sec == "SERVICE_TIME_SECTION") is >> s[i];
      else if (sec == "TIME_WINDOW_SECTION") is >> e[i] >> l[i];
    }
    H = l[0];
    if (n <= 5000) {
      mat.resize((size_t)(n + 1) * (n + 1));
      for (int a = 0; a <= n; a++)
        for (int b = 0; b <= n; b++) mat[(size_t)a * (n + 1) + b] = (uint16_t)raw(a, b);
    }
  }
};

static vector<vector<int>> readSolution(const char* path, int n) {
  std::ifstream in(path);
  std::string line;
  vector<vector<int>> sol;
  vector<char> seen(n + 1, 0);
  while (std::getline(in, line)) {
    if (line.rfind("Route", 0) != 0) continue;
    std::istringstream is(line.substr(line.find(':') + 1));
    vector<int> r;
    int c;
    while (is >> c)
      if (c >= 1 && c <= n && !seen[c]) seen[c] = 1, r.push_back(c);
    if (!r.empty()) sol.push_back(r);
  }
  return sol;
}


// ---- eliminação de rotas: pool de ejeção, squeeze e ejeções múltiplas ----
struct Elim {
  const Instance& in; Rng& rng;
  vector<vector<int>> R, E, L; vector<int> load, rof, pos, pool;
  vector<vector<int>> nbr; vector<long long> pc; double alpha = 1; long long iters = 0, nIns=0, nSq=0, nEj=0, nFail=0, sizeSum=0;
  int kmax = 5, npert = 100, useSq = 1, ncand = 12, small = 1;
  Elim(const Instance& i, Rng& r) : in(i), rng(r), rof(i.n + 1, -1), pos(i.n + 1, -1), pc(i.n + 1, 1) {
    int K = std::min(40, in.n);
    nbr.resize(in.n + 1);
    vector<std::pair<double, int>> tmp;
    for (int a = 1; a <= in.n; a++) {
      tmp.clear();
      for (int b = 1; b <= in.n; b++) if (a != b) {
        int d = in.d(a, b);
        auto prox = [&](int i, int j) {
          return d + 0.2 * std::max(0, in.e[j] - in.s[i] - d - in.l[i]) + 1.0 * std::max(0, in.e[i] + in.s[i] + d - in.l[j]);
        };
        tmp.push_back({std::min(prox(a, b), prox(b, a)), b});
      }
      int k = std::min(K, (int)tmp.size());
      std::partial_sort(tmp.begin(), tmp.begin() + k, tmp.end());
      for (int j = 0; j < k; j++) nbr[a].push_back(tmp[j].second);
    }
  }
  void refresh(int r) {
    auto& v = R[r]; int m = v.size();
    E[r].resize(m); L[r].resize(m);
    int t = in.e[0], prev = 0, ld = 0;
    for (int i = 0; i < m; i++) {
      int c = v[i];
      t = std::max(t + in.s[prev] + in.d(prev, c), in.e[c]);
      E[r][i] = t; ld += in.q[c]; rof[c] = r; pos[c] = i; prev = c;
    }
    int late = in.H, nx = 0;
    for (int i = m - 1; i >= 0; i--) {
      int c = v[i];
      late = std::min(in.l[c], late - in.d(c, nx) - in.s[c]);
      L[r][i] = late; nx = c;
    }
    load[r] = ld;
  }
  void set(const vector<vector<int>>& sol) {
    R = sol; E.assign(R.size(), {}); L = E; load.assign(R.size(), 0);
    std::fill(rof.begin(), rof.end(), -1);
    for (int r = 0; r < (int)R.size(); r++) refresh(r);
  }
  // penalidade (excesso de carga e time warp) de uma sequência
  double penalty(const vector<int>& v) const {
    int t = in.e[0], prev = 0, ld = 0; long long tw = 0;
    for (int c : v) {
      t = std::max(t + in.s[prev] + in.d(prev, c), in.e[c]);
      if (t > in.l[c]) tw += t - in.l[c], t = in.l[c];
      ld += in.q[c]; prev = c;
    }
    t += in.s[prev] + in.d(prev, 0);
    if (t > in.H) tw += t - in.H;
    return tw + alpha * std::max(0, ld - in.Q);
  }
  bool insertFeasible(int v) {
    int found = 0, br = -1, bp = -1;
    for (int r = 0; r < (int)R.size(); r++) {
      if (load[r] + in.q[v] > in.Q) continue;
      const auto& x = R[r]; int m = x.size();
      for (int p = 0; p <= m; p++) {
        int a = p ? x[p - 1] : 0, ta = p ? E[r][p - 1] : in.e[0];
        if (ta + in.s[a] > in.l[v]) break;
        int tc = std::max(ta + in.s[a] + in.d(a, v), in.e[v]);
        if (tc > in.l[v]) continue;
        if (p < m) { if (std::max(tc + in.s[v] + in.d(v, x[p]), in.e[x[p]]) > L[r][p]) continue; }
        else if (tc + in.s[v] + in.d(v, 0) > in.H) continue;
        if (rng.below(++found) == 0) br = r, bp = p;
      }
    }
    if (br < 0) return false;
    R[br].insert(R[br].begin() + bp, v); refresh(br);
    return true;
  }
  // ---- squeeze ----
  bool squeeze(int v) {
    std::vector<std::pair<int,vector<int>>> bk;
    auto save=[&](int r){ for(auto&x:bk) if(x.first==r) return; bk.push_back({r,R[r]}); };
    double best = 1e300; int br = -1, bp = -1;
    vector<int> tmp;
    auto tryPos = [&](int r, int p) {
      tmp = R[r]; tmp.insert(tmp.begin() + p, v);
      double f = penalty(tmp);
      if (f < best) best = f, br = r, bp = p;
    };
    for (int k = 0; k < std::min(20, (int)nbr[v].size()); k++) {
      int u = nbr[v][k], r = rof[u];
      if (r < 0) continue;
      tryPos(r, pos[u]); tryPos(r, pos[u] + 1);
    }
    if (br < 0 || best > 0.15 * in.H + alpha * in.Q * 0.3) return false;
    save(br); R[br].insert(R[br].begin() + bp, v); refresh(br);
    vector<int> bad{br};
    vector<int> na, nb, ba, bb;
    int steps = 0;
    while (!bad.empty() && steps++ < 60) {
      int k = rng.below(bad.size()), ra = bad[k];
      double pa = penalty(R[ra]);
      if (pa == 0) { bad.erase(bad.begin() + k); continue; }
      double bestD = -1e-9; int brb = -1;
      auto eval = [&](int rb, double pb) {
        double f = penalty(na) - pa;
        if (f >= bestD) return;
        f += penalty(nb) - pb;
        if (f < bestD) bestD = f, brb = rb, ba = na, bb = nb;
      };
      for (int i = 0; i < (int)R[ra].size(); i++) {
        int u = R[ra][i];
        for (int h = 0; h < 10 && h < (int)nbr[u].size(); h++) {
          int w = nbr[u][h], rb = rof[w];
          if (rb < 0 || rb == ra) continue;
          int j = pos[w];
          double pb = penalty(R[rb]);
          // realoca u ao lado de w
          for (int d = 0; d < 2; d++) {
            na = R[ra]; na.erase(na.begin() + i);
            nb = R[rb]; nb.insert(nb.begin() + j + d, u);
            eval(rb, pb);
          }
          // troca u com w
          na = R[ra]; nb = R[rb]; std::swap(na[i], nb[j]); eval(rb, pb);
          // 2-opt*
          for (int d = 0; d < 2; d++) {
            int ci = i + 1 - d, cj = j + d;
            na.assign(R[ra].begin(), R[ra].begin() + ci); na.insert(na.end(), R[rb].begin() + cj, R[rb].end());
            nb.assign(R[rb].begin(), R[rb].begin() + cj); nb.insert(nb.end(), R[ra].begin() + ci, R[ra].end());
            if (!na.empty() && !nb.empty()) eval(rb, pb);
          }
        }
      }
      if (brb < 0) break;
      save(ra); save(brb); R[ra] = ba; R[brb] = bb; refresh(ra); refresh(brb);
      if (penalty(R[brb]) > 0 && std::find(bad.begin(), bad.end(), brb) == bad.end()) bad.push_back(brb);
    }
    bool ok = true;
    for (int r : bad) if (penalty(R[r]) > 0) { ok = false; alpha = penalty(R[r]) > 0 ? alpha : alpha; }
    if (ok) return true;
    double cap = 0, tw = 0;
    for (int r : bad) { if (load[r] > in.Q) cap += 1; else tw += 1; }
    alpha = std::min(1e4, std::max(1e-3, cap > tw ? alpha / 0.99 : alpha * 0.99));
    rof[v] = -1;
    for (auto& x : bk) R[x.first] = x.second;
    for (auto& x : bk) refresh(x.first);
    return false;
  }
  // ---- ejeção ----
  long long bestSum; int bR, bP, ties; vector<int> bOut, cur, w, lw; int cr, cp, excess;
  long long budgetN;
  void dfs(int i, int t, int prev, long long sum, int freed, int cnt) {
    // w: rota com v inserido; decide w[i]
    int m = w.size();
    if (--budgetN < 0) return;
    if (i == m) {
      if (cnt && freed >= excess && t + in.s[prev] + in.d(prev, 0) <= in.H) record(sum);
      return;
    }
    int c = w[i];
    int a = std::max(t + in.s[prev] + in.d(prev, c), in.e[c]);
    if (cnt && freed >= excess && a <= lw[i]) { record(sum); }  // manter o resto
    if (cnt >= kmax || (cnt && sum >= bestSum)) return;
    if (c != cur[0] && cnt < kmax && sum + pc[c] <= bestSum) {
      cur.push_back(c);
      dfs(i + 1, t, prev, sum + pc[c], freed + in.q[c], cnt + 1);
      cur.pop_back();
    }
    if (a <= in.l[c]) dfs(i + 1, a, c, sum, freed, cnt);
  }
  void record(long long sum) {
    if (sum < bestSum) bestSum = sum, ties = 0;
    if (sum == bestSum && rng.below(++ties) == 0) bR = cr, bP = cp, bOut.assign(cur.begin() + 1, cur.end());
  }
  bool eject(int v) {
    bestSum = (long long)4e18; bR = -1; ties = 0;
    // posições candidatas: junto aos vizinhos
    static vector<std::pair<int, int>> cand;
    cand.clear();
    for (int h = 0; h < ncand && h < (int)nbr[v].size(); h++) {
      int u = nbr[v][h];
      int r = rof[u];
      if (r < 0) continue;
      cand.push_back({r, pos[u]}); cand.push_back({r, pos[u] + 1});
    }
    for (int i = (int)cand.size() - 1; i > 0; i--) std::swap(cand[i], cand[rng.below(i + 1)]);
    std::sort(cand.begin(), cand.end()); cand.erase(std::unique(cand.begin(), cand.end()), cand.end());
    for (int i = (int)cand.size() - 1; i > 0; i--) std::swap(cand[i], cand[rng.below(i + 1)]);
    for (auto [r, p] : cand) {
      cr = r; cp = p;
      w = R[r]; w.insert(w.begin() + p, v);
      int m = w.size();
      lw.resize(m);
      int late = in.H, nx = 0;
      for (int i = m - 1; i >= 0; i--) { int c = w[i]; late = std::min(in.l[c], late - in.d(c, nx) - in.s[c]); lw[i] = late; nx = c; }
      excess = load[r] + in.q[v] - in.Q;
      cur.assign(1, v);
      budgetN = 20000;
      dfs(0, in.e[0], 0, 0, 0, 0);
    }
    if (bR < 0) return false;
    auto& x = R[bR];
    x.insert(x.begin() + bP, v);
    for (int c : bOut) {
      x.erase(std::find(x.begin(), x.end(), c));
      rof[c] = -1; pool.push_back(c);
    }
    refresh(bR);
    return true;
  }
  bool feasibleSeq(const vector<int>& v) const { return penaltyF(v); }
  bool penaltyF(const vector<int>& v) const {
    int t = in.e[0], prev = 0, ld = 0;
    for (int c : v) {
      t = std::max(t + in.s[prev] + in.d(prev, c), in.e[c]);
      if (t > in.l[c]) return false;
      ld += in.q[c]; prev = c;
    }
    return t + in.s[prev] + in.d(prev, 0) <= in.H && ld <= in.Q;
  }
  // movimentos aleatórios viáveis para diversificar
  void perturb() {
    vector<int> na, nb;
    for (int k = 0; k < npert; k++) {
      int u = 1 + rng.below(in.n), ra = rof[u];
      if (ra < 0) continue;
      int w2 = nbr[u][rng.below(std::min(20, (int)nbr[u].size()))], rb = rof[w2];
      if (rb < 0 || rb == ra) continue;
      int i = pos[u], j = pos[w2], kind = rng.below(3);
      if (kind == 0) {
        if (load[rb] + in.q[u] > in.Q || R[ra].size() < 2) continue;
        na = R[ra]; na.erase(na.begin() + i);
        nb = R[rb]; nb.insert(nb.begin() + j + rng.below(2), u);
      } else if (kind == 1) {
        na = R[ra]; nb = R[rb]; std::swap(na[i], nb[j]);
      } else {
        int ci = i + 1, cj = j;
        na.assign(R[ra].begin(), R[ra].begin() + ci); na.insert(na.end(), R[rb].begin() + cj, R[rb].end());
        nb.assign(R[rb].begin(), R[rb].begin() + cj); nb.insert(nb.end(), R[ra].begin() + ci, R[ra].end());
        if (nb.empty()) continue;
      }
      if (!penaltyF(na) || !penaltyF(nb)) continue;
      R[ra] = na; R[rb] = nb; refresh(ra); refresh(rb);
    }
  }
  // tenta remover uma rota de sol; true e atualiza sol se conseguir
  template <class Stop> bool removeRoute(vector<vector<int>>& sol, Stop stop) {
    set(sol);
    std::fill(pc.begin(), pc.end(), 1);
    int k = rng.below(R.size());
    for (int a = 0; a < 3 && small; a++) { int k2 = rng.below(R.size()); if (R[k2].size() < R[k].size()) k = k2; }
    pool = R[k];
    for (int c : pool) rof[c] = -1;
    R.erase(R.begin() + k);
    set(vector<vector<int>>(R));
    size_t minPool = pool.size();
    while (!pool.empty()) {
      if ((iters & 15) == 0 && stop()) { fprintf(stderr, "falhou: pool min=%zu\n", minPool); return false; }
      iters++;
      int v = pool.back(); pool.pop_back();
      sizeSum+=pool.size();
      if((iters%5000)==0) fprintf(stderr,"it=%lld ins=%lld sq=%lld ej=%lld fail=%lld pool=%zu\n",iters,nIns,nSq,nEj,nFail,pool.size());
      if (insertFeasible(v)) { nIns++; minPool = std::min(minPool, pool.size()); continue; }
      if (useSq && squeeze(v)) { nSq++; continue; }
      pc[v]++;
      if (eject(v)) nEj++; else nFail++, pool.insert(pool.begin() + rng.below(pool.size() + 1), v);
      perturb();
    }
    sol.clear();
    for (auto& r : R) if (!r.empty()) sol.push_back(r);
    return true;
  }
};

int main(int argc, char** argv) {
  auto t0 = std::chrono::steady_clock::now();
  auto el = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
  double limit = atof(argv[2]);
  Rng rng(atoll(argv[3]));
  const char* init = nullptr;
  int kmax = 5, npert = 100, sq = 1, ncand = 12;
  for (int i = 4; i + 1 < argc; i += 2) {
    if (!strcmp(argv[i], "--init")) init = argv[i + 1];
    if (!strcmp(argv[i], "--kmax")) kmax = atoi(argv[i + 1]);
    if (!strcmp(argv[i], "--npert")) npert = atoi(argv[i + 1]);
    if (!strcmp(argv[i], "--sq")) sq = atoi(argv[i + 1]);
    if (!strcmp(argv[i], "--ncand")) ncand = atoi(argv[i + 1]);
  }
  Instance in; in.load(argv[1]);
  Elim el_(in, rng); el_.kmax = kmax; el_.npert = npert; el_.useSq = sq; el_.ncand = ncand;
  auto sol = readSolution(init, in.n);
  long long dem = 0; for (int c = 1; c <= in.n; c++) dem += in.q[c];
  int lb = (dem + in.Q - 1) / in.Q;
  while ((int)sol.size() > lb && el() < limit) {
    if (el_.removeRoute(sol, [&] { return el() > limit; })) fprintf(stderr, "rotas=%zu t=%.1f it=%lld\n", sol.size(), el(), el_.iters);
  }
  fprintf(stderr, "it=%lld final=%zu\n", el_.iters, sol.size());
  long long cost = 0; int k = 1;
  for (auto& r : sol) {
    printf("Route #%d:", k++);
    int p = 0; for (int c : r) printf(" %d", c), cost += in.d(p, c), p = c;
    cost += in.d(p, 0); printf("\n");
  }
  printf("Cost %lld\n", cost);
}
