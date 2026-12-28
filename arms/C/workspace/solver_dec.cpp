// Busca decomposta por rotas: re-otimiza o subproblema formado por K rotas vizinhas e guarda
// o ganho de cada região em separado (aceitação local, não global).
//   dec instancia tempo semente --init sol [--k K] [--iters_per_customer m] [--t0 T] [--tf T] [--trace 1]
#define main sisr_main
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

struct Params {
  double cbar = 10, lmax = 10, blink = 0.01, t0 = 300, tf = 1, split = 0.5, beta = 0.01;
  double fleet = 0.6;   // fração máxima do tempo dedicada a reduzir a frota
  double stall = 0.4;   // fração do tempo sem progresso na frota que encerra a fase
  int knn = 100, gran = 40, scanFleet = 20;
  double wtime = 0;     // peso do adiantamento perdido (push-forward) no custo de inserção
  double eject = 1;     // prob. de tentar inserir um cliente preso expulsando um trecho (ejeção)
  int elen = 3;         // tamanho máximo do trecho expulso
  double warmfleet = 0;  // 1: tenta reduzir a frota também quando parte de uma solução
  int plateau = 1;     // fase de frota: 1 aceita empates; 2 aceita empates se a distância não piora muito
  double aseed = 0.5;  // prob. de semear a ruína num cliente ausente
  double wr = 4, wq = 4, wfar = 2, wclose = 1, we = 2, wl = 2, ww = 2;  // ordens de reinserção
};

struct Route {
  vector<int> v, E, L;  // clientes, início mais cedo e mais tarde do serviço
  int load = 0, dist = 0;
};

struct Solver {
  const Instance& in;
  Params P;
  Rng rng;
  vector<Route> R;
  vector<int> routeOf, posOf, freeR, absent;
  vector<vector<int>> nbr;
  long long total = 0;
  int used = 0, maxRoutes;
  // desfazer
  vector<std::pair<int, Route>> saved;  // buffers reaproveitados; válidos: os primeiros nsaved
  int nsaved = 0;
  vector<uint32_t> savedAt, ruinedAt;
  uint32_t epoch = 0;
  vector<double> focus;  // peso de cada cliente como semente da ruína (opcional)
  vector<double> focusCum;

  Solver(const Instance& i, Params p, uint64_t seed) : in(i), P(p), rng(seed) {
    routeOf.assign(in.n + 1, -1);
    posOf.assign(in.n + 1, -1);
    maxRoutes = in.n;
    buildNeighbors();
  }

  void buildNeighbors() {
    nbr.assign(in.n + 1, {});
    int K = std::min(P.knn, in.n);
    vector<std::pair<double, int>> tmp;
    for (int a = 1; a <= in.n; a++) {
      tmp.clear();
      for (int b = 1; b <= in.n; b++) {
        int d = in.d(a, b);
        // proximidade com janelas: espera mínima e atraso inevitável (Vidal et al. 2013)
        auto prox = [&](int i, int j) {
          double wait = std::max(0, in.e[j] - in.s[i] - d - in.l[i]);
          double late = std::max(0, in.e[i] + in.s[i] + d - in.l[j]);
          return d + 0.2 * wait + 1.0 * late;
        };
        tmp.push_back({a == b ? -1.0 : std::min(prox(a, b), prox(b, a)), b});
      }
      std::partial_sort(tmp.begin(), tmp.begin() + K, tmp.end());
      nbr[a].resize(K);
      for (int k = 0; k < K; k++) nbr[a][k] = tmp[k].second;
    }
  }

  void touch(int r) {
    if (savedAt[r] == epoch) return;
    savedAt[r] = epoch;
    if (nsaved == (int)saved.size()) saved.emplace_back();
    saved[nsaved].first = r;
    saved[nsaved].second = R[r];
    nsaved++;
  }
  int newRoute() {
    int r;
    if (!freeR.empty()) {
      r = freeR.back();
      freeR.pop_back();
    } else {
      r = (int)R.size();
      R.emplace_back();
      savedAt.push_back(0);
      ruinedAt.push_back(0);
    }
    return r;
  }

  void refresh(int r) {
    Route& rt = R[r];
    int m = (int)rt.v.size();
    rt.E.resize(m);
    rt.L.resize(m);
    int t = in.e[0], prev = 0, load = 0, dist = 0;
    for (int i = 0; i < m; i++) {
      int c = rt.v[i], d = in.d(prev, c);
      t = std::max(t + in.s[prev] + d, in.e[c]);
      rt.E[i] = t;
      load += in.q[c];
      dist += d;
      routeOf[c] = r;
      posOf[c] = i;
      prev = c;
    }
    if (m) dist += in.d(prev, 0);
    int late = in.H, nxt = 0;
    for (int i = m - 1; i >= 0; i--) {
      int c = rt.v[i];
      late = std::min(in.l[c], late - in.d(c, nxt) - in.s[c]);
      rt.L[i] = late;
      nxt = c;
    }
    rt.load = load;
    rt.dist = dist;
  }

  // custo de inserir c antes da posição p da rota r; INT32_MAX se inviável
  inline int evalAt(const Route& rt, int p, int c) const {
    int m = (int)rt.v.size();
    int a = p ? rt.v[p - 1] : 0, b = p < m ? rt.v[p] : 0;
    int ta = p ? rt.E[p - 1] : in.e[0];
    int dac = in.d(a, c);
    int tc = std::max(ta + in.s[a] + dac, in.e[c]);
    if (tc > in.l[c]) return INT32_MAX;
    int dcb = in.d(c, b);
    int tb = tc + in.s[c] + dcb;
    int push = 0;
    if (p < m) {
      int nb = std::max(tb, in.e[b]);
      if (nb > rt.L[p]) return INT32_MAX;
      push = nb - rt.E[p];
    } else if (tb > in.H)
      return INT32_MAX;
    int delta = dac + dcb - in.d(a, b);
    return P.wtime > 0 ? delta + (int)(P.wtime * push) : delta;
  }

  struct Ins {
    int cost = INT32_MAX, r = -1, p = -1;
  };
  inline void consider(Ins& best, int r, int p, int c) {
    int cost = evalAt(R[r], p, c);
    if (cost < best.cost && rng.real() >= P.blink) best = {cost, r, p};
  }
  Ins fullScan(int c) {
    Ins best;
    for (int r = 0; r < (int)R.size(); r++) {
      const Route& rt = R[r];
      if (rt.v.empty() || rt.load + in.q[c] > in.Q) continue;
      for (int p = 0; p <= (int)rt.v.size(); p++) consider(best, r, p, c);
    }
    return best;
  }
  Ins findInsertion(int c) {
    if (in.n <= 250) return fullScan(c);
    Ins best;
    int lim = std::min(P.gran, (int)nbr[c].size());
    for (int k = 1; k < lim; k++) {
      int u = nbr[c][k], r = routeOf[u];
      if (r < 0 || R[r].load + in.q[c] > in.Q) continue;
      consider(best, r, posOf[u], c);
      consider(best, r, posOf[u] + 1, c);
    }
    if (best.r < 0 && rng.below(used >= maxRoutes ? P.scanFleet : 10) == 0) best = fullScan(c);
    return best;
  }

  void insert(int c, int r, int p) {
    touch(r);
    total -= R[r].dist;
    if (R[r].v.empty()) used++;
    R[r].v.insert(R[r].v.begin() + p, c);
    refresh(r);
    total += R[r].dist;
  }

  void removeSegment(int r, int from, int len, int keepFrom, int keepLen) {
    touch(r);
    total -= R[r].dist;
    Route& rt = R[r];
    vector<int> out;
    out.reserve(rt.v.size());
    for (int i = 0; i < (int)rt.v.size(); i++) {
      bool inSeg = i >= from && i < from + len;
      bool kept = i >= keepFrom && i < keepFrom + keepLen;
      if (inSeg && !kept) {
        int c = rt.v[i];
        routeOf[c] = -1;
        absent.push_back(c);
      } else
        out.push_back(rt.v[i]);
    }
    rt.v.swap(out);
    refresh(r);
    total += R[r].dist;
    if (R[r].v.empty()) used--;
  }

  int pickSeed() {
    if (!focusCum.empty() && rng.real() < 0.5) {
      double u = rng.real() * focusCum.back();
      int c = (int)(std::upper_bound(focusCum.begin(), focusCum.end(), u) - focusCum.begin());
      return std::min(std::max(c, 1), in.n);
    }
    return 1 + rng.below(in.n);
  }

  void ruin() {
    double avg = used ? (double)(in.n - absent.size()) / used : 1;
    double lsmax = std::min(P.lmax, avg);
    double ksmax = 4.0 * P.cbar / (1.0 + lsmax) - 1.0;
    int ks = (int)(1 + rng.real() * ksmax);
    int seed = (!absent.empty() && rng.real() < P.aseed) ? absent[rng.below((int)absent.size())] : pickSeed();
    int done = 0;
    for (int c : nbr[seed]) {
      if (done >= ks) break;
      int r = routeOf[c];
      if (r < 0 || ruinedAt[r] == epoch) continue;
      ruinedAt[r] = epoch;
      done++;
      int m = (int)R[r].v.size();
      int lt = (int)(1 + rng.real() * std::min((double)m, lsmax));
      lt = std::min(lt, m);
      int pos = posOf[c];
      if (rng.real() < P.split && lt < m) {
        int keep = 1;
        while (lt + keep < m && rng.real() > P.beta) keep++;
        int len = lt + keep;
        int lo = std::max(0, pos - len + 1), hi = std::min(pos, m - len);
        int from = lo + rng.below(hi - lo + 1);
        int kf = from + rng.below(len - keep + 1);
        removeSegment(r, from, len, kf, keep);
      } else {
        int lo = std::max(0, pos - lt + 1), hi = std::min(pos, m - lt);
        int from = lo + rng.below(hi - lo + 1);
        removeSegment(r, from, lt, 0, 0);
      }
    }
  }

  void sortAbsent() {
    double w[7] = {P.wr, P.wq, P.wfar, P.wclose, P.we, P.wl, P.ww};
    double sum = 0;
    for (double v : w) sum += v;
    double u = rng.real() * sum;
    int k = 0;
    while (k < 6 && u >= w[k]) u -= w[k++];
    for (int i = (int)absent.size() - 1; i > 0; i--) std::swap(absent[i], absent[rng.below(i + 1)]);
    auto by = [&](auto key) {
      std::stable_sort(absent.begin(), absent.end(), [&](int a, int b) { return key(a) < key(b); });
    };
    switch (k) {
      case 1: by([&](int c) { return -in.q[c]; }); break;
      case 2: by([&](int c) { return -in.d(0, c); }); break;
      case 3: by([&](int c) { return in.d(0, c); }); break;
      case 4: by([&](int c) { return in.e[c]; }); break;
      case 5: by([&](int c) { return -in.l[c]; }); break;
      case 6: by([&](int c) { return in.l[c] - in.e[c]; }); break;
      default: break;
    }
  }

  void recreate() {
    sortAbsent();
    vector<int> left;
    for (int c : absent) {
      Ins b = findInsertion(c);
      if (b.r < 0) {
        if (used >= maxRoutes) {
          left.push_back(c);
          continue;
        }
        b.r = newRoute();
        b.p = 0;
      }
      insert(c, b.r, b.p);
    }
    absent.swap(left);
  }

  // Insere c numa rota vizinha expulsando um trecho contíguo cujos clientes "falharam menos"
  // que c (contadores de ausência). Os expulsos voltam para a lista de ausentes.
  bool tryEject(int c, const vector<long long>& cnt, vector<int>& out) {
    long long bestW = cnt[c];
    int br = -1, bp = -1, bk = 0, ties = 0;
    int lim = std::min(P.gran, (int)nbr[c].size());
    for (int n = 1; n < lim; n++) {
      int u = nbr[c][n], r = routeOf[u];
      if (r < 0) continue;
      const Route& rt = R[r];
      int m = (int)rt.v.size();
      for (int p = std::max(0, posOf[u] - 1); p <= std::min(m, posOf[u] + 1); p++) {
        int a = p ? rt.v[p - 1] : 0, ta = p ? rt.E[p - 1] : in.e[0];
        int tc = std::max(ta + in.s[a] + in.d(a, c), in.e[c]);
        if (tc > in.l[c]) continue;
        long long w = 0;
        int load = rt.load + in.q[c];
        for (int k = 1; k <= P.elen && p + k <= m; k++) {
          int out_ = rt.v[p + k - 1];
          w += cnt[out_];
          load -= in.q[out_];
          if (w > bestW) break;
          if (load > in.Q) continue;
          int b = p + k < m ? rt.v[p + k] : 0;
          int tb = tc + in.s[c] + in.d(c, b);
          bool ok = p + k < m ? std::max(tb, in.e[b]) <= rt.L[p + k] : tb <= in.H;
          if (!ok) continue;
          if (w < bestW) bestW = w, ties = 0;
          if (w == bestW && w < cnt[c] && rng.below(++ties) == 0) br = r, bp = p, bk = k;
          break;
        }
      }
    }
    if (br < 0) return false;
    touch(br);
    total -= R[br].dist;
    auto& v = R[br].v;
    for (int i = bp; i < bp + bk; i++) routeOf[v[i]] = -1, out.push_back(v[i]);
    v.erase(v.begin() + bp, v.begin() + bp + bk);
    v.insert(v.begin() + bp, c);
    refresh(br);
    total += R[br].dist;
    return true;
  }

  void begin() {
    ++epoch;
    nsaved = 0;
  }
  // libera rotas que ficaram vazias depois de um passo aceito
  void commit() {
    for (int k = 0; k < nsaved; k++)
      if (R[saved[k].first].v.empty()) freeR.push_back(saved[k].first);
  }
  void rollback(long long oldTotal, int oldUsed, const vector<int>& oldAbsent) {
    for (int k = 0; k < nsaved; k++)
      for (int c : R[saved[k].first].v) routeOf[c] = -1;
    for (int k = 0; k < nsaved; k++) {
      auto& [r, old] = saved[k];
      R[r] = old;
      if (old.v.empty()) freeR.push_back(r);
      for (int i = 0; i < (int)old.v.size(); i++) routeOf[old.v[i]] = r, posOf[old.v[i]] = i;
    }
    total = oldTotal;
    used = oldUsed;
    absent = oldAbsent;
  }
  // newRoute() retira de freeR: rotas criadas no passo voltam em commit/rollback acima
  vector<vector<int>> snapshot() const {
    vector<vector<int>> out;
    for (auto& rt : R)
      if (!rt.v.empty()) out.push_back(rt.v);
    return out;
  }
  void restore(const vector<vector<int>>& sol) {
    R.clear();
    savedAt.clear();
    ruinedAt.clear();
    freeR.clear();
    absent.clear();
    std::fill(routeOf.begin(), routeOf.end(), -1);
    total = 0;
    used = 0;
    for (auto& v : sol) {
      int r = newRoute();
      R[r].v = v;
      refresh(r);
      total += R[r].dist;
      used++;
    }
    for (int c = 1; c <= in.n; c++)
      if (routeOf[c] < 0) absent.push_back(c);
  }
};

// conjunto de rotas boas para a recombinação por particionamento
struct Pool {
  std::unordered_map<uint64_t, std::pair<int, vector<int>>> m;
  size_t cap = 400000;
  void add(const vector<int>& v, int dist) {
    uint64_t a = 0, b = v.size();
    for (int c : v) {
      uint64_t z = (uint64_t)c * 0x9E3779B97F4A7C15ULL;
      z ^= z >> 29;
      z *= 0xBF58476D1CE4E5B9ULL;
      z ^= z >> 32;
      a += z;
      b ^= z * 31;
    }
    uint64_t key = a ^ (b << 1);
    auto it = m.find(key);
    if (it == m.end()) {
      if (m.size() < cap) m.emplace(key, std::make_pair(dist, v));
    } else if (dist < it->second.first)
      it->second = {dist, v};
  }
  void write(const char* path) const {
    FILE* f = fopen(path, "w");
    if (!f) return;
    for (auto& [k, pr] : m) {
      fprintf(f, "%d", pr.first);
      for (int c : pr.second) fprintf(f, " %d", c);
      fputc('\n', f);
    }
    fclose(f);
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

int main(int argc, char** argv) {
  auto t0 = std::chrono::steady_clock::now();
  auto elapsed = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
  if (argc < 4) {
    fprintf(stderr, "uso: %s instancia tempo semente [--init sol] [--pool arq] [--focus arq] [--chave v]\n", argv[0]);
    return 2;
  }
  std::signal(SIGTERM, on_term);
  std::signal(SIGINT, on_term);
  double limit = atof(argv[2]);
  uint64_t seed = strtoull(argv[3], nullptr, 10);
  std::map<std::string, std::string> opt;
  for (int i = 4; i + 1 < argc; i += 2) opt[argv[i] + 2] = argv[i + 1];
  Params P;
  std::map<std::string, double*> keys = {
      {"cbar", &P.cbar},   {"lmax", &P.lmax},     {"blink", &P.blink}, {"t0", &P.t0},       {"tf", &P.tf},
      {"split", &P.split}, {"beta", &P.beta},     {"fleet", &P.fleet}, {"stall", &P.stall}, {"wr", &P.wr},
      {"wq", &P.wq},       {"wfar", &P.wfar},     {"wclose", &P.wclose},
      {"we", &P.we},       {"wl", &P.wl},         {"ww", &P.ww},       {"aseed", &P.aseed}, {"wtime", &P.wtime}, {"eject", &P.eject}, {"warmfleet", &P.warmfleet}};
  for (auto& [k, v] : opt) {
    if (keys.count(k)) *keys[k] = atof(v.c_str());
    else if (k == "knn") P.knn = atoi(v.c_str());
    else if (k == "gran") P.gran = atoi(v.c_str());
    else if (k == "plateau") P.plateau = atoi(v.c_str());
    else if (k == "elen") P.elen = atoi(v.c_str());
    else if (k == "scanfleet") P.scanFleet = std::max(1, atoi(v.c_str()));
    else if (k != "init" && k != "pool" && k != "focus") {
      fprintf(stderr, "opção desconhecida: %s\n", k.c_str());
      return 2;
    }
  }
  Instance in;
  in.load(argv[1]);
  Solver S(in, P, seed);
  if (opt.count("focus")) {
    std::ifstream f(opt["focus"]);
    S.focusCum.assign(in.n + 1, 0);
    double w, acc = 0;
    for (int c = 1; c <= in.n && (f >> w); c++) acc += w, S.focusCum[c] = acc;
    if (acc <= 0) S.focusCum.clear();
  }
  Pool pool;
  bool usePool = opt.count("pool");

  // construção inicial
  bool warm = opt.count("init");
  S.restore(warm ? readSolution(opt["init"].c_str(), in.n) : vector<vector<int>>{});
  S.begin();
  S.recreate();
  S.commit();
  auto best = S.snapshot();
  int bestK = S.used;
  long long bestD = S.total;

  long long demand = 0;
  for (int c = 1; c <= in.n; c++) demand += in.q[c];
  int lb = (int)((demand + in.Q - 1) / in.Q);

  // ---- fase 1: redução de frota ----
  long long it = 0;
  if ((!warm || P.warmfleet > 0) && P.fleet > 0) {
    vector<long long> absCnt(in.n + 1, 0);
    auto dropRoute = [&] {
      // remove a rota cujos clientes menos ficaram de fora até agora
      int pick = -1;
      double val = 1e300;
      for (int r = 0; r < (int)S.R.size(); r++) {
        if (S.R[r].v.empty()) continue;
        double s = 0;
        for (int c : S.R[r].v) s += absCnt[c];
        s += 1e-3 * S.R[r].v.size() + 1e-6 * S.rng.real();
        if (s < val) val = s, pick = r;
      }
      S.begin();
      S.removeSegment(pick, 0, (int)S.R[pick].v.size(), 0, 0);
      S.commit();
      S.maxRoutes = S.used;
    };
    double lastGain = elapsed();
    if (S.used > lb) dropRoute();
    vector<int> oldAbs;
    while (!S.absent.empty()) {
      if ((it & 63) == 0) {
        double t = elapsed();
        if (g_stop || t > limit * P.fleet || t - lastGain > limit * P.stall) break;
      }
      it++;
      long long od = S.total;
      int ou = S.used;
      oldAbs = S.absent;
      S.begin();
      S.ruin();
      S.recreate();
      if (P.eject > 0 && !S.absent.empty() && S.rng.real() < P.eject) {
        vector<int> still, out;
        for (int c : S.absent)
          if (!S.tryEject(c, absCnt, out)) still.push_back(c);
        still.insert(still.end(), out.begin(), out.end());
        S.absent.swap(still);
      }
      long long sn = 0, so = 0;
      for (int c : S.absent) sn += absCnt[c];
      for (int c : oldAbs) so += absCnt[c];
      bool accept = S.absent.size() < oldAbs.size() || sn < so;
      if (!accept && P.plateau && sn == so && S.absent.size() == oldAbs.size())
        accept = P.plateau == 1 || S.total < od - P.t0 * std::log(S.rng.real() + 1e-300);
      for (int c : S.absent) absCnt[c]++;
      if (accept)
        S.commit();
      else
        S.rollback(od, ou, oldAbs);
      if (S.absent.empty()) {
        best = S.snapshot();
        bestK = S.used;
        bestD = S.total;
        lastGain = elapsed();
        if (S.used <= lb) break;
        dropRoute();
      }
    }
    S.restore(best);
    fprintf(stderr, "frota: rotas=%d t=%.1f\n", bestK, elapsed());
  }

  // ---- fase 2: distância ----
  S.maxRoutes = bestK;
  double start = elapsed(), span = std::max(1e-9, limit - start);
  double T = P.t0, ratio = P.tf / P.t0;
  vector<int> none;
  long long nextPool = 1000;
  while (!g_stop) {
    if ((it & 127) == 0) {
      double frac = (elapsed() - start) / span;
      if (frac >= 1) break;
      T = P.t0 * std::pow(ratio, frac);
    }
    it++;
    long long od = S.total;
    int ou = S.used;
    S.begin();
    S.ruin();
    S.recreate();
    double thr = -T * std::log(S.rng.real() + 1e-300);
    bool ok = S.absent.empty() && (S.used < ou || S.total < od + thr);
    if (!ok) {
      S.rollback(od, ou, none);
      continue;
    }
    S.commit();
    if (usePool && S.total < bestD * 1.01)
      for (int k = 0; k < S.nsaved; k++) {
        int r = S.saved[k].first;
        if (!S.R[r].v.empty()) pool.add(S.R[r].v, S.R[r].dist);
      }
    if (S.used < bestK || (S.used == bestK && S.total < bestD)) {
      bestK = S.used;
      bestD = S.total;
      S.maxRoutes = bestK;
      best = S.snapshot();
      if (usePool)
        for (auto& rt : S.R)
          if (!rt.v.empty()) pool.add(rt.v, rt.dist);
    }
    if (--nextPool == 0) {
      nextPool = 1000;
      // volta periódica ao melhor quando a corrente se afasta demais
      if (S.total > bestD * 1.05 || S.used > bestK) S.restore(best);
    }
  }

  if (usePool) pool.write(opt["pool"].c_str());
  long long cost = 0;
  S.restore(best);
  cost = S.total;
  int k = 1;
  for (auto& r : best) {
    printf("Route #%d:", k++);
    for (int c : r) printf(" %d", c);
    printf("\n");
  }
  printf("Cost %lld\n", cost);
  fprintf(stderr, "iter=%lld rotas=%d dist=%lld t=%.1f\n", it, bestK, bestD, elapsed());
  return 0;
}
#undef main
#include <unistd.h>

static long long routeDist(const Instance& in, const vector<int>& v) {
  long long d = 0;
  int p = 0;
  for (int c : v) d += in.d(p, c), p = c;
  return d + in.d(p, 0);
}

// tenta eliminar uma rota do subproblema (lista de ejeção por contadores de ausência)
static bool dropOne(Solver& S, long long maxIt, long long& iterations) {
  const Instance& in = S.in;
  auto before = S.snapshot();
  int k0 = S.used;
  std::vector<long long> absCnt(in.n + 1, 0);
  int pick = -1;
  double val = 1e300;
  for (int r = 0; r < (int)S.R.size(); r++) {
    if (S.R[r].v.empty()) continue;
    double s = S.R[r].v.size() + S.rng.real() * 8;
    if (s < val) val = s, pick = r;
  }
  S.begin();
  S.removeSegment(pick, 0, (int)S.R[pick].v.size(), 0, 0);
  S.commit();
  S.maxRoutes = k0 - 1;
  std::vector<int> oldAbs;
  for (long long it = 0; it < maxIt && !g_stop && !S.absent.empty(); it++, iterations++) {
    long long od = S.total;
    int ou = S.used;
    oldAbs = S.absent;
    S.begin();
    S.ruin();
    S.recreate();
    if (!S.absent.empty()) {
      std::vector<int> still, out;
      for (int c : S.absent)
        if (!S.tryEject(c, absCnt, out)) still.push_back(c);
      still.insert(still.end(), out.begin(), out.end());
      S.absent.swap(still);
    }
    long long sn = 0, so = 0;
    for (int c : S.absent) sn += absCnt[c];
    for (int c : oldAbs) so += absCnt[c];
    bool accept = S.absent.size() < oldAbs.size() || sn < so || (sn == so && S.absent.size() == oldAbs.size());
    for (int c : S.absent) absCnt[c]++;
    if (accept)
      S.commit();
    else
      S.rollback(od, ou, oldAbs);
  }
  if (S.absent.empty() && S.used < k0) return true;
  S.restore(before);
  S.maxRoutes = k0;
  return false;
}

int main(int argc, char** argv) {
  auto start = std::chrono::steady_clock::now();
  auto elapsed = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(); };
  if (argc < 4) return 2;
  std::signal(SIGTERM, on_term);
  std::signal(SIGINT, on_term);
  double limit = atof(argv[2]);
  uint64_t seed = strtoull(argv[3], nullptr, 10);
  std::map<std::string, std::string> opt;
  for (int i = 4; i + 1 < argc; i += 2) opt[argv[i] + 2] = argv[i + 1];
  auto num = [&](const char* k, double def) { return opt.count(k) ? atof(opt[k].c_str()) : def; };
  int kmin = (int)num("kmin", 8), kmax = (int)num("kmax", 16);
  double ipc = num("ipc", 250), t0 = num("t0", 200), tf = num("tf", 0.3);
  bool trace = num("trace", 0) > 0;
  double fleetIt = num("fleet_it", 100), pfleet = num("pfleet", 0.05);
  long long drops = 0;
  Instance in;
  in.load(argv[1]);
  vector<vector<int>> sol;
  if (opt.count("init"))
    sol = readSolution(opt["init"].c_str(), in.n);
  else {
    // sem solução inicial: o SISR global constrói uma na fração warm_frac do tempo
    FILE* tmp = tmpfile();
    fflush(stdout);
    int keep = dup(1);
    dup2(fileno(tmp), 1);
    std::string t = std::to_string(limit * num("warm_frac", 0.45));
    // a construção só reduz a frota (fleet = 1: todo o tempo); a distância fica para a decomposição
    // fleet_frac: fração do tempo total para a frota; o resto de warm_frac é SA global (distância)
    std::string fk = "--fleet", sk = "--stall",
                one = std::to_string(std::min(1.0, num("fleet_frac", 1) / num("warm_frac", 0.45)));
    char* a[] = {argv[0], argv[1], const_cast<char*>(t.c_str()), argv[3], const_cast<char*>(fk.c_str()),
                 const_cast<char*>(one.c_str()), const_cast<char*>(sk.c_str()), const_cast<char*>(one.c_str()), nullptr};
    sisr_main(num("pure", 1) > 0 ? 8 : 4, a);
    fflush(stdout);
    dup2(keep, 1);
    std::string path = "/proc/self/fd/" + std::to_string(fileno(tmp));
    sol = readSolution(path.c_str(), in.n);
    fclose(tmp);
  }
  Rng rng(seed);
  vector<uint32_t> tried(sol.size(), 0);
  long long total = 0;
  for (auto& r : sol) total += routeDist(in, r);
  long long initial = total, iterations = 0, subs = 0, wins = 0;
  bool usePool = opt.count("pool");  // rotas boas para a recombinação por particionamento
  Pool pool;
  if (usePool)
    for (auto& r : sol) pool.add(r, (int)routeDist(in, r));
  // controle online: braços que variam o tamanho e o esforço do subproblema em torno dos valores dados;
  // recompensa = ganho por iteração, com esquecimento (o que rende muda ao longo da corrida)
  struct Arm { int dk; double fipc, ft; double gain = 0, cost = 1; };
  bool bandit = num("bandit", 0) > 0;
  std::vector<Arm> arms{{0, 1, 1}};
  if (bandit) arms = {{0, 1, 1}, {-4, 1, 1}, {4, 1, 1}, {8, 1, 1}, {0, 0.25, 1}, {0, 4, 1}, {0, 1, 0.3}, {0, 1, 3}};
  while (!g_stop && elapsed() < limit) {
    int arm = 0;
    if (bandit) {
      double top = -1;
      for (int i = 0; i < (int)arms.size(); i++) {
        double v = arms[i].gain / arms[i].cost;
        if (v > top) top = v, arm = i;
      }
      if (rng.real() < 0.25 || top <= 0) arm = rng.below((int)arms.size());
    }
    long long itBefore = iterations, totalBefore = total;
    size_t routesBefore = sol.size();
    int m = (int)sol.size();
    // região: rota semente (a menos tentada entre 3 sorteios) e as rotas mais próximas
    int a = rng.below(m);
    for (int t = 0; t < 2; t++) {
      int b = rng.below(m);
      if (tried[b] < tried[a]) a = b;
    }
    tried[a]++;
    // proximidade entre rotas: menor distância de um cliente da rota a um cliente sorteado da semente
    int pivot = sol[a][rng.below((int)sol[a].size())];
    vector<std::pair<double, int>> order;
    for (int r = 0; r < m; r++) {
      double best = 1e18;
      for (int c : sol[r]) {
        int d = in.d(pivot, c);
        double gap = std::max(0, std::max(in.e[c] - in.l[pivot], in.e[pivot] - in.l[c]) - d);
        best = std::min(best, d + 0.2 * gap);
      }
      order.push_back({r == a ? -1.0 : best, r});
    }
    std::sort(order.begin(), order.end());
    int K = std::min(m, std::max(2, kmin + arms[arm].dk + rng.below(kmax - kmin + 1)));
    vector<int> pick, global{0};
    for (int i = 0; i < K; i++) {
      pick.push_back(order[i].second);
      for (int c : sol[order[i].second]) global.push_back(c);
    }
    Instance sub;
    sub.n = (int)global.size() - 1;
    sub.Q = in.Q;
    sub.H = in.H;
    for (int g : global) {
      sub.x.push_back(in.x[g]), sub.y.push_back(in.y[g]), sub.q.push_back(in.q[g]);
      sub.s.push_back(in.s[g]), sub.e.push_back(in.e[g]), sub.l.push_back(in.l[g]);
    }
    int N = sub.n + 1;
    sub.mat.resize((size_t)N * N);
    for (int i = 0; i < N; i++)
      for (int j = 0; j < N; j++) sub.mat[(size_t)i * N + j] = (uint16_t)in.d(global[i], global[j]);
    vector<vector<int>> init;
    int id = 1;
    long long before = 0;
    for (int r : pick) {
      vector<int> v;
      for (size_t i = 0; i < sol[r].size(); i++) v.push_back(id++);
      init.push_back(v);
      before += routeDist(in, sol[r]);
    }
    Params P;
    P.cbar = num("cbar", 6), P.lmax = num("lmax", 6), P.blink = num("blink", 0.003);
    Solver S(sub, P, rng.next());
    S.restore(init);
    S.maxRoutes = K;
    vector<vector<int>> best;
    long long bestD = before;
    int bestK = K;
    long long demand = 0;
    for (int c = 1; c <= sub.n; c++) demand += sub.q[c];
    if (fleetIt > 0 && (demand + sub.Q - 1) / sub.Q < K && rng.real() < pfleet && dropOne(S, (long long)(fleetIt * sub.n), iterations)) {
      bestK = S.used, bestD = S.total, best = S.snapshot(), drops++;
    }
    long long M = (long long)(ipc * arms[arm].fipc * sub.n);
    double T = t0 * arms[arm].ft, decay = std::pow(tf / (t0 * arms[arm].ft), 1.0 / std::max(1.0, M / 128.0));
    vector<int> none;
    for (long long it = 0; it < M && !g_stop; it++, iterations++) {
      if ((it & 127) == 127) {
        T *= decay;
        if (elapsed() >= limit) break;
      }
      long long od = S.total;
      int ou = S.used;
      S.begin();
      S.ruin();
      S.recreate();
      double thr = -T * std::log(S.rng.real() + 1e-300);
      if (!(S.absent.empty() && (S.used < ou || S.total < od + thr))) {
        S.rollback(od, ou, none);
        continue;
      }
      S.commit();
      if (S.used < bestK || (S.used == bestK && S.total < bestD)) {
        bestK = S.used, bestD = S.total, best = S.snapshot();
        S.maxRoutes = bestK;
      }
    }
    subs++;
    if (bandit && subs % 50 == 0)
      for (auto& a : arms) a.gain *= 0.7, a.cost = 1 + (a.cost - 1) * 0.7;
    arms[arm].cost += (double)(iterations - itBefore);
    if (!best.empty()) {
      wins++;
      for (auto& v : best)
        for (int& c : v) c = global[c];
      total += bestD - before;
      std::sort(pick.rbegin(), pick.rend());
      for (int r : pick) sol.erase(sol.begin() + r), tried.erase(tried.begin() + r);
      for (auto& v : best) sol.push_back(v), tried.push_back(0);
      if (usePool)
        for (auto& v : best) pool.add(v, (int)routeDist(in, v));
      arms[arm].gain += (double)(totalBefore - total) + 1000.0 * (double)(routesBefore - sol.size());
      if (trace) fprintf(stderr, "ganho t=%.1f K=%d n=%d delta=%lld rotas=%d total=%lld\n", elapsed(), K, sub.n, bestD - before, (int)sol.size(), total);
    }
  }
  if (usePool) pool.write(opt["pool"].c_str());
  long long cost = 0;
  int k = 1;
  if (trace)
    for (auto& a : arms) fprintf(stderr, "braco dk=%d ipc*%.2f t*%.1f ganho/iter=%.5f iters=%.0f\n", a.dk, a.fipc, a.ft, a.gain / a.cost, a.cost);
  for (auto& r : sol) {
    printf("Route #%d:", k++);
    for (int c : r) printf(" %d", c);
    printf("\n");
    cost += routeDist(in, r);
  }
  printf("Cost %lld\n", cost);
  fprintf(stderr, "iter=%lld subproblemas=%lld melhorados=%lld rotas_eliminadas=%lld rotas=%zu dist=%lld ganho=%lld t=%.1f\n", iterations, subs, wins, drops, sol.size(), cost, initial - cost, elapsed());
  return 0;
}
