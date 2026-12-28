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
  double lsm = 1;      // margem (em arestas médias) para aplicar a busca local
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

  // ---- busca local granular (troca de segmentos, 2-opt*, realocação interna) ----
  int lsG = 20;
  // caminha pelos clientes de um trecho; devolve false se violar janela
  inline bool walk(const vector<int>& v, int from, int to, int& t, int& prev) const {
    for (int i = from; i < to; i++) {
      int c = v[i];
      t = std::max(t + in.s[prev] + in.d(prev, c), in.e[c]);
      if (t > in.l[c]) return false;
      prev = c;
    }
    return true;
  }
  inline bool closes(const Route& rt, int p, int t, int prev) const {
    if (p < (int)rt.v.size()) {
      int b = rt.v[p];
      return std::max(t + in.s[prev] + in.d(prev, b), in.e[b]) <= rt.L[p];
    }
    return t + in.s[prev] + in.d(prev, 0) <= in.H;
  }
  inline int at(const Route& rt, int i) const { return i >= 0 && i < (int)rt.v.size() ? rt.v[i] : 0; }

  void finishRoute(int r) {
    total -= R[r].dist;
    refresh(r);
    total += R[r].dist;
    if (R[r].v.empty()) used--;
  }
  // troca A[i..i+la) com B[j..j+lb), com opção de inverter cada trecho
  bool tryCross(int ra, int i, int la, int rb, int j, int lb) {
    const Route &A = R[ra], &B = R[rb];
    if (i < 0 || j < 0 || i + la > (int)A.v.size() || j + lb > (int)B.v.size()) return false;
    int pa = at(A, i - 1), na = at(A, i + la), pb = at(B, j - 1), nb = at(B, j + lb);
    int sa[4], sb[4], qa = 0, qb = 0;
    for (int k = 0; k < la; k++) sa[k] = A.v[i + k], qa += in.q[sa[k]];
    for (int k = 0; k < lb; k++) sb[k] = B.v[j + k], qb += in.q[sb[k]];
    if (A.load - qa + qb > in.Q || B.load - qb + qa > in.Q) return false;
    int oldA = in.d(pa, la ? sa[0] : na), oldB = in.d(pb, lb ? sb[0] : nb);
    for (int k = 0; k < la; k++) oldA += in.d(sa[k], k + 1 < la ? sa[k + 1] : na);
    for (int k = 0; k < lb; k++) oldB += in.d(sb[k], k + 1 < lb ? sb[k + 1] : nb);
    auto cost = [&](int p, const int* s, int n, bool rev, int nx) {
      int prev = p, c = 0;
      for (int k = 0; k < n; k++) {
        int u = s[rev ? n - 1 - k : k];
        c += in.d(prev, u);
        prev = u;
      }
      return c + in.d(prev, nx);
    };
    int bestA = INT32_MAX, bestB = INT32_MAX;
    bool revA = false, revB = false;  // revA: trecho que entra em A
    auto feas = [&](const Route& X, int p, int len, const int* s, int n, bool rev) {
      int t = p ? X.E[p - 1] : in.e[0], prev = at(X, p - 1);
      for (int k = 0; k < n; k++) {
        int u = s[rev ? n - 1 - k : k];
        t = std::max(t + in.s[prev] + in.d(prev, u), in.e[u]);
        if (t > in.l[u]) return false;
        prev = u;
      }
      return closes(X, p + len, t, prev);
    };
    int cA0 = cost(pa, sb, lb, false, na), cB0 = cost(pb, sa, la, false, nb);
    int cA1 = lb > 1 ? cost(pa, sb, lb, true, na) : INT32_MAX;
    int cB1 = la > 1 ? cost(pb, sa, la, true, nb) : INT32_MAX;
    if (std::min(cA0, cA1) + std::min(cB0, cB1) >= oldA + oldB) return false;
    if (feas(A, i, la, sb, lb, false)) bestA = cA0;
    if (cA1 < bestA && feas(A, i, la, sb, lb, true)) bestA = cA1, revA = true;
    if (bestA == INT32_MAX) return false;
    if (feas(B, j, lb, sa, la, false)) bestB = cB0;
    if (cB1 < bestB && feas(B, j, lb, sa, la, true)) bestB = cB1, revB = true;
    if (bestB == INT32_MAX || bestA + bestB >= oldA + oldB) return false;
    touch(ra);
    touch(rb);
    if (revA) std::reverse(sb, sb + lb);
    if (revB) std::reverse(sa, sa + la);
    auto& va = R[ra].v;
    auto& vb = R[rb].v;
    va.erase(va.begin() + i, va.begin() + i + la);
    va.insert(va.begin() + i, sb, sb + lb);
    vb.erase(vb.begin() + j, vb.begin() + j + lb);
    vb.insert(vb.begin() + j, sa, sa + la);
    finishRoute(ra);
    finishRoute(rb);
    return true;
  }
  // A[0..i) + B[j..]  e  B[0..j) + A[i..]
  bool tryTail(int ra, int i, int rb, int j) {
    const Route &A = R[ra], &B = R[rb];
    int a = at(A, i - 1), an = at(A, i), b = at(B, j - 1), bn = at(B, j);
    int delta = in.d(a, bn) + in.d(b, an) - in.d(a, an) - in.d(b, bn);
    if (delta >= 0) return false;
    int la = 0, lb = 0;
    for (int k = 0; k < i; k++) la += in.q[A.v[k]];
    for (int k = 0; k < j; k++) lb += in.q[B.v[k]];
    if (la + B.load - lb > in.Q || lb + A.load - la > in.Q) return false;
    int ta = i ? A.E[i - 1] : in.e[0], tb = j ? B.E[j - 1] : in.e[0];
    if (!closes(B, j, ta, a) || !closes(A, i, tb, b)) return false;
    touch(ra);
    touch(rb);
    vector<int> na(A.v.begin(), A.v.begin() + i), nb(B.v.begin(), B.v.begin() + j);
    na.insert(na.end(), B.v.begin() + j, B.v.end());
    nb.insert(nb.end(), A.v.begin() + i, A.v.end());
    R[ra].v.swap(na);
    R[rb].v.swap(nb);
    finishRoute(ra);
    finishRoute(rb);
    return true;
  }
  // move o trecho [i, i+len) para antes da posição p da mesma rota
  bool tryIntra(int r, int i, int len, int p) {
    const Route& A = R[r];
    int m = (int)A.v.size();
    if (i < 0 || i + len > m || p < 0 || p > m || (p >= i && p <= i + len)) return false;
    int f = A.v[i], g = A.v[i + len - 1];
    int pr = at(A, i - 1), nx = at(A, i + len), x = at(A, p - 1), y = at(A, p);
    int rem = in.d(pr, nx) - in.d(pr, f) - in.d(g, nx);
    int fw = in.d(x, f) + in.d(g, y), bw = in.d(x, g) + in.d(f, y);
    if (rem - in.d(x, y) + std::min(fw, bw) >= 0) return false;
    for (int rev = 0; rev < (len > 1 ? 2 : 1); rev++) {
      int delta = rem - in.d(x, y) + (rev ? bw : fw);
      if (rev)
        for (int k = 0; k + 1 < len; k++) delta += in.d(A.v[i + k + 1], A.v[i + k]) - in.d(A.v[i + k], A.v[i + k + 1]);
      if (delta >= 0) continue;
      int lo = std::min(i, p);
      int t = lo ? A.E[lo - 1] : in.e[0], prev = at(A, lo - 1);
      auto seg = [&] {
        for (int k = 0; k < len; k++) {
          int c = A.v[rev ? i + len - 1 - k : i + k];
          t = std::max(t + in.s[prev] + in.d(prev, c), in.e[c]);
          if (t > in.l[c]) return false;
          prev = c;
        }
        return true;
      };
      bool ok;
      int end;
      if (p < i) {
        ok = seg() && walk(A.v, p, i, t, prev);
        end = i + len;
      } else {
        ok = walk(A.v, i + len, p, t, prev) && seg();
        end = p;
      }
      if (!ok || !closes(A, end, t, prev)) continue;
      touch(r);
      auto& v = R[r].v;
      int s[4];
      for (int k = 0; k < len; k++) s[k] = v[i + k];
      if (rev) std::reverse(s, s + len);
      v.erase(v.begin() + i, v.begin() + i + len);
      int q = p > i ? p - len : p;
      v.insert(v.begin() + q, s, s + len);
      finishRoute(r);
      return true;
    }
    return false;
  }
  bool improveClient(int u) {
    int G = std::min(lsG, (int)nbr[u].size());
    for (int k = 1; k < G; k++) {
      int v = nbr[u][k];
      int ra = routeOf[u], rb = routeOf[v];
      if (ra < 0 || rb < 0) continue;
      int i = posOf[u], j = posOf[v];
      if (ra != rb) {
        // arco u->v
        if (tryTail(ra, i + 1, rb, j)) return true;
        for (int la = 0; la <= 3; la++)
          for (int lb = 1; lb <= 3; lb++)
            if (tryCross(ra, i + 1, la, rb, j, lb)) return true;
        // arco v->u
        for (int la = 0; la <= 3; la++)
          for (int lb = 1; lb <= 3; lb++)
            if (tryCross(ra, i - la, la, rb, j - lb + 1, lb)) return true;
      } else {
        for (int len = 1; len <= 3; len++) {
          if (tryIntra(ra, j, len, i + 1)) return true;          // v.. depois de u
          if (tryIntra(ra, j - len + 1, len, i)) return true;    // ..v antes de u
        }
      }
    }
    return false;
  }
  void localSearch() {
    static vector<int> list;
    list.clear();
    for (int k = 0; k < nsaved; k++)
      for (int c : R[saved[k].first].v) list.push_back(c);
    for (int i = (int)list.size() - 1; i > 0; i--) std::swap(list[i], list[rng.below(i + 1)]);
    for (int u : list) {
      int guard = 0;
      while (guard++ < 4 && improveClient(u)) {}
    }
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
      {"we", &P.we},       {"wl", &P.wl},         {"ww", &P.ww},       {"aseed", &P.aseed}, {"wtime", &P.wtime}, {"lsm", &P.lsm}, {"eject", &P.eject}, {"warmfleet", &P.warmfleet}};
  for (auto& [k, v] : opt) {
    if (keys.count(k)) *keys[k] = atof(v.c_str());
    else if (k == "knn") P.knn = atoi(v.c_str());
    else if (k == "gran") P.gran = atoi(v.c_str());
    else if (k == "plateau") P.plateau = atoi(v.c_str());
    else if (k == "lsg") continue;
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
  if (opt.count("lsg")) S.lsG = atoi(opt["lsg"].c_str());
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
    if (P.lsm >= 0 && S.absent.empty() && S.total < od + thr + P.lsm * (od / std::max(1, in.n))) S.localSearch();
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
