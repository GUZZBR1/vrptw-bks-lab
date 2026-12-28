
// VRPTW em grande escala: SISR sobre listas encadeadas, propagação incremental de janelas e desfazer por diário.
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
#include <sstream>
#include <string>
#include <vector>
using std::vector;
static volatile std::sig_atomic_t g_stop = 0;
static void on_term(int) { g_stop = 1; }
static std::chrono::steady_clock::time_point T0;
static double elapsed() { return std::chrono::duration<double>(std::chrono::steady_clock::now() - T0).count(); }

struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ULL + 0x2545F4914F6CDD1DULL) { for (int i = 0; i < 8; i++) next(); }
  uint64_t next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
  int below(int n) { return (int)(((next() >> 32) * (uint64_t)n) >> 32); }
  double real() { return (next() >> 11) * (1.0 / 9007199254740992.0); }
};

struct Node { float x, y; int e, l, s, q; };
struct Dyn { int nx, pv, rt, E, L, dn; };
struct Rt { int load, cnt; };

struct Params {
  double cbar = 10, lmax = 10, blink = 0.01, t0 = 300, tf = 1, split = 0.75, beta = 0.1;
  double fleet = 0.5, stall = 0.3, eject = 1, aseed = 0.5, scan = 0.2, facc = 0, fdecay = 0;
  int lsk = 10, seg = 3, fls = 0, cross = 1, intra = 0, ext = 0;
  double pcnt = 0;
  double gate = 5;
  int knn = 80, gran = 50, elen = 6, fgran = 30;
  double fcbar = 12, fblink = 0.005, flmax = 30;
  double wr = 4, wq = 4, wfar = 2, wclose = 1, we = 2, wl = 2, ww = 2;
};

struct Solver {
  int n, Q, H, K;
  Params P;
  Rng rng;
  vector<Node> N;       // 0 = depósito; 1..n clientes; depois pares de sentinelas por rota
  vector<Dyn> D;
  vector<Rt> R;
  vector<int> orig;     // id interno -> id da instância
  vector<int> nbr;
  vector<int> freeR, fpos, absent;
  long long total = 0;
  int used = 0, maxRoutes;
  // diário
  vector<uint32_t> stamp, rstamp, ruined;
  uint32_t epoch = 1;
  vector<std::pair<int, Dyn>> jn;
  vector<std::pair<int, Rt>> jr;
  vector<std::pair<int, int>> jf;  // (1 empilhou, rota) | (0 desempilhou, rota)
  long long oTotal; int oUsed;
  vector<char> dirtyFlag; vector<int> dirty;  // nós alterados desde a última melhor solução
  vector<Dyn> bD; vector<Rt> bR; vector<int> bFree; long long bTotal = 0; int bUsed = 0;
  int blinkLeft = 0; double blinkDen = 1;

  explicit Solver(Params p, uint64_t seed) : P(p), rng(seed) {}

  int S(int r) const { return n + 1 + 2 * r; }
  int T(int r) const { return n + 2 + 2 * r; }
  bool isCust(int i) const { return i >= 1 && i <= n; }
  inline int dist(int a, int b) const {
    float dx = N[a].x - N[b].x, dy = N[a].y - N[b].y;
    return (int)(std::sqrt(dx * dx + dy * dy) + 0.5f);
  }

  static uint64_t hilbert(uint32_t x, uint32_t y) {
    uint64_t d = 0;
    for (uint32_t s = 1u << 15; s; s >>= 1) {
      uint32_t rx = (x & s) > 0, ry = (y & s) > 0;
      d += (uint64_t)s * s * ((3 * rx) ^ ry);
      if (!ry) { if (rx) x = s - 1 - x, y = s - 1 - y; std::swap(x, y); }
    }
    return d;
  }

  void load(const char* path) {
    std::ifstream in(path);
    if (!in) { fprintf(stderr, "não abriu %s\n", path); exit(2); }
    std::string line, sec;
    int dim = 0;
    vector<Node> raw;
    while (std::getline(in, line)) {
      std::istringstream is(line);
      std::string tok;
      if (!(is >> tok)) continue;
      if (tok == "DIMENSION" || tok == "CAPACITY") {
        std::string c; int v; is >> c >> v;
        if (tok == "DIMENSION") dim = v, raw.assign(v, Node{0, 0, 0, 0, 0, 0});
        else Q = v;
        continue;
      }
      if (tok.find("_SECTION") != std::string::npos) { sec = tok; continue; }
      if (!std::isdigit((unsigned char)tok[0]) || sec.empty()) continue;
      int i = std::stoi(tok) - 1;
      if (i < 0 || i >= dim) continue;
      if (sec == "NODE_COORD_SECTION") is >> raw[i].x >> raw[i].y;
      else if (sec == "DEMAND_SECTION") is >> raw[i].q;
      else if (sec == "SERVICE_TIME_SECTION") is >> raw[i].s;
      else if (sec == "TIME_WINDOW_SECTION") is >> raw[i].e >> raw[i].l;
    }
    n = dim - 1;
    H = raw[0].l;
    vector<std::pair<uint64_t, int>> ord;
    for (int i = 1; i <= n; i++) ord.push_back({hilbert((uint32_t)raw[i].x * 32, (uint32_t)raw[i].y * 32), i});
    std::sort(ord.begin(), ord.end());
    orig.assign(n + 1, 0);
    N.assign(3 * n + 1, raw[0]);
    N[0] = raw[0];
    for (int k = 0; k < n; k++) orig[k + 1] = ord[k].second, N[k + 1] = raw[ord[k].second];
    for (int i = n + 1; i <= 3 * n; i++) N[i] = Node{raw[0].x, raw[0].y, raw[0].e, H, 0, 0};
    N[0].s = 0;
  }

  void buildNeighbors() {
    K = std::min(P.knn, n);
    nbr.assign((size_t)(n + 1) * K, 0);
    vector<std::pair<float, int>> tmp(n);
    for (int a = 1; a <= n; a++) {
      const Node& A = N[a];
      for (int b = 1; b <= n; b++) {
        const Node& B = N[b];
        int d = dist(a, b);
        float w1 = std::max(0, B.e - A.s - d - A.l), l1 = std::max(0, A.e + A.s + d - B.l);
        float w2 = std::max(0, A.e - B.s - d - B.l), l2 = std::max(0, B.e + B.s + d - A.l);
        float p = d + std::min(0.2f * w1 + l1, 0.2f * w2 + l2);
        tmp[b - 1] = {a == b ? -1.f : p, b};
      }
      std::nth_element(tmp.begin(), tmp.begin() + K - 1, tmp.end());
      std::sort(tmp.begin(), tmp.begin() + K);
      for (int k = 0; k < K; k++) nbr[(size_t)a * K + k] = tmp[k].second;
    }
  }

  void init() {
    D.assign(3 * n + 1, Dyn{0, 0, -1, 0, H, 0});
    R.assign(n, Rt{0, 0});
    stamp.assign(3 * n + 1, 0);
    rstamp.assign(n, 0);
    ruined.assign(n, 0);
    dirtyFlag.assign(3 * n + 1, 0);
    freeR.clear();
    for (int r = n - 1; r >= 0; r--) {
      D[S(r)] = Dyn{T(r), -1, r, N[0].e, H, 0};
      D[T(r)] = Dyn{-1, S(r), r, N[0].e, H, 0};
      freeR.push_back(r);
    }
    fpos.assign(n, 0);
    for (int i = 0; i < n; i++) fpos[freeR[i]] = i;
    maxRoutes = n;
    absent.clear();
    for (int c = 1; c <= n; c++) absent.push_back(c);
    bD = D; bR = R; bFree = freeR;
    blinkDen = P.blink > 0 ? 1.0 / std::log(1 - P.blink) : 0;
    newBlink();
  }
  void setPhase(double blink, double cbar, double lmax) { P.blink = blink; P.cbar = cbar; P.lmax = lmax; blinkDen = blink > 0 ? 1.0 / std::log(1 - blink) : 0; newBlink(); }
  void newBlink() { blinkLeft = P.blink > 0 ? (int)(std::log(rng.real() + 1e-300) * blinkDen) : 1 << 30; }

  inline void touch(int i) {
    if (stamp[i] == epoch) return;
    stamp[i] = epoch;
    jn.push_back({i, D[i]});
  }
  inline void touchR(int r) {
    if (rstamp[r] == epoch) return;
    rstamp[r] = epoch;
    jr.push_back({r, R[r]});
  }
  void fwd(int cur) {  // recalcula E depois de cur
    while (true) {
      int nx = D[cur].nx;
      if (nx < 0) return;
      int v = std::max(D[cur].E + N[cur].s + D[cur].dn, N[nx].e);
      if (v == D[nx].E) return;
      touch(nx);
      D[nx].E = v;
      cur = nx;
    }
  }
  void bwd(int cur) {  // recalcula L antes de cur
    while (true) {
      int pv = D[cur].pv;
      if (pv < 0) return;
      int v = std::min(N[pv].l, D[cur].L - D[pv].dn - N[pv].s);
      if (v == D[pv].L) return;
      touch(pv);
      D[pv].L = v;
      cur = pv;
    }
  }
  void freeAdd(int r) { fpos[r] = (int)freeR.size(); freeR.push_back(r); jf.push_back({1, r}); }
  void freeDel(int r) {
    int p = fpos[r], top = freeR.back();
    freeR[p] = top; fpos[top] = p; freeR.pop_back();
    jf.push_back({-p - 1, r});
  }
  void insertAfter(int c, int a) {
    int b = D[a].nx, r = D[a].rt;
    touch(a); touch(b); touch(c); touchR(r);
    if (R[r].cnt == 0) { freeDel(r); used++; }
    int ac = dist(a, c), cb = dist(c, b);
    total += ac + cb - D[a].dn;
    D[a].nx = c; D[b].pv = c;
    D[c].pv = a; D[c].nx = b; D[c].rt = r; D[c].dn = cb;
    D[a].dn = ac;
    D[c].E = std::max(D[a].E + N[a].s + ac, N[c].e);
    D[c].L = std::min(N[c].l, D[b].L - cb - N[c].s);
    R[r].cnt++; R[r].load += N[c].q;
    fwd(c);
    bwd(c);
  }
  void remove(int c) {
    int a = D[c].pv, b = D[c].nx, r = D[c].rt;
    touch(a); touch(b); touch(c); touchR(r);
    int ab = dist(a, b);
    total += ab - D[a].dn - D[c].dn;
    D[a].nx = b; D[b].pv = a; D[a].dn = ab;
    D[c].rt = -1;
    R[r].cnt--; R[r].load -= N[c].q;
    if (R[r].cnt == 0) {
      // rota vazia: custo do trecho depósito-depósito é zero
      used--;
      freeAdd(r);
    }
    fwd(a);
    bwd(b);
  }

  void begin() { ++epoch; jn.clear(); jr.clear(); jf.clear(); oTotal = total; oUsed = used; }
  void commit() {
    for (auto& [i, d] : jn)
      if (!dirtyFlag[i]) dirtyFlag[i] = 1, dirty.push_back(i);
    for (auto& [r, v] : jr) {  // rotas alteradas
      int i = S(r);
      if (!dirtyFlag[i]) dirtyFlag[i] = 1, dirty.push_back(i);
    }
  }
  void rollback() {
    for (auto& [i, d] : jn) D[i] = d;
    for (auto& [r, v] : jr) R[r] = v;
    for (int k = (int)jf.size() - 1; k >= 0; k--) {
      auto [op, r] = jf[k];
      if (op == 1) freeR.pop_back();
      else {
        int p = -op - 1;
        if (p == (int)freeR.size()) freeR.push_back(r);
        else { int moved = freeR[p]; fpos[moved] = (int)freeR.size(); freeR.push_back(moved); freeR[p] = r; }
        fpos[r] = p;
      }
    }
    total = oTotal; used = oUsed;
  }
  void saveBest() {
    for (int i : dirty) {
      bD[i] = D[i];
      if (i > n && ((i - n - 1) & 1) == 0) bR[(i - n - 1) / 2] = R[(i - n - 1) / 2];
      dirtyFlag[i] = 0;
    }
    dirty.clear();
    bFree = freeR; bTotal = total; bUsed = used;
  }
  void restoreBest() {
    for (int i : dirty) {
      D[i] = bD[i];
      if (i > n && ((i - n - 1) & 1) == 0) R[(i - n - 1) / 2] = bR[(i - n - 1) / 2];
      dirtyFlag[i] = 0;
    }
    dirty.clear();
    freeR = bFree; for (int i = 0; i < (int)freeR.size(); i++) fpos[freeR[i]] = i; total = bTotal; used = bUsed;
  }

  int bestAfter; int bestCost;
  inline void consider(int a, int c) {
    const Dyn& A = D[a];
    int b = A.nx;
    const Node& C = N[c];
    if (A.E + N[a].s > C.l || D[b].L < C.e + C.s) return;
    int ac = dist(a, c);
    int tc = std::max(A.E + N[a].s + ac, C.e);
    if (tc > C.l) return;
    int cb = dist(c, b);
    int cost = ac + cb - A.dn;
    if (cost >= bestCost) return;
    if (std::max(tc + C.s + cb, N[b].e) > D[b].L) return;
    if (blinkLeft-- == 0) { newBlink(); return; }
    bestCost = cost; bestAfter = a;
  }
  bool findInsertion(int c) {
    bestCost = INT32_MAX; bestAfter = -1;
    const int* nb = &nbr[(size_t)c * K];
    int lim = std::min(P.gran, K), q = N[c].q;
    for (int k = 1; k < lim; k++) {
      int u = nb[k], r = D[u].rt;
      if (r < 0 || R[r].load + q > Q) continue;
      consider(D[u].pv, c);
      consider(u, c);
    }
    if (bestAfter >= 0) return true;
    if (used < maxRoutes) { bestAfter = S(freeR.back()); return true; }
    if (rng.real() < P.scan) {
      for (int k = lim; k < K; k++) {
        int u = nb[k], r = D[u].rt;
        if (r < 0 || R[r].load + q > Q) continue;
        consider(D[u].pv, c);
        consider(u, c);
      }
      if (bestAfter < 0 && rng.real() < P.scan)
        for (int r = 0; r < n; r++)
          if (R[r].cnt && R[r].load + q <= Q)
            for (int a = S(r); a != T(r); a = D[a].nx) consider(a, c);
    }
    return bestAfter >= 0;
  }


  // ---- busca local granular sobre os clientes reinseridos ----
  int prefLoad(int a) const { int w = 0; while (isCust(a)) { w += N[a].q; a = D[a].pv; } return w; }
  void refreshE(int from) {  // recalcula E de todo o sufixo (sem parada antecipada)
    for (int cur = from; D[cur].nx >= 0; cur = D[cur].nx) {
      int nx = D[cur].nx;
      int v = std::max(D[cur].E + N[cur].s + D[cur].dn, N[nx].e);
      if (v != D[nx].E) touch(nx), D[nx].E = v;
    }
  }
  // cria o arco (a, d): a troca de cauda entre as rotas de a e d
  bool try2opt(int a, int d) {
    int r1 = D[a].rt, r2 = D[d].rt;
    if (r1 == r2 || r1 < 0 || r2 < 0) return false;
    int b = D[a].nx, c = D[d].pv;
    int ad = dist(a, d), cb = dist(c, b);
    int delta = ad + cb - D[a].dn - D[c].dn;
    if (delta >= 0) return false;
    if (std::max(D[a].E + N[a].s + ad, N[d].e) > D[d].L) return false;
    if (std::max(D[c].E + N[c].s + cb, N[b].e) > D[b].L) return false;
    int p1 = prefLoad(a), p2 = prefLoad(c), s1 = R[r1].load - p1, s2 = R[r2].load - p2;
    if (p1 + s2 > Q || p2 + s1 > Q) return false;
    int t1 = T(r1), t2 = T(r2), l1 = D[t1].pv, l2 = D[t2].pv;
    bool e1 = b == t1;
    touch(a); touch(c); touch(t1); touch(t2); touchR(r1); touchR(r2);
    int m1 = 0, m2 = 0;
    for (int v = d; v != t2; v = D[v].nx) touch(v), D[v].rt = r1, m2++;
    if (!e1) for (int v = b; v != t1; v = D[v].nx) touch(v), D[v].rt = r2, m1++;
    D[a].nx = d; D[d].pv = a; D[a].dn = ad;
    D[l2].nx = t1; D[t1].pv = l2;
    if (!e1) { D[c].nx = b; D[b].pv = c; D[c].dn = cb; D[l1].nx = t2; D[t2].pv = l1; }
    else { D[c].nx = t2; D[t2].pv = c; D[c].dn = cb; }
    total += delta;
    R[r1].cnt += m2 - m1; R[r1].load = p1 + s2;
    R[r2].cnt += m1 - m2; R[r2].load = p2 + s1;
    refreshE(a); refreshE(c);
    bwd(d); bwd(e1 ? t2 : b);
    if (R[r2].cnt == 0) { used--; freeAdd(r2); }
    return true;
  }
  // move o trecho que começa em u (1..3 clientes) para depois de w, em outra rota
  bool tryMove(int u, int w) {
    int r = D[w].rt, ru = D[u].rt;
    if (r < 0 || ru < 0 || r == ru) return false;
    int x = D[w].nx, p = D[u].pv;
    int wu = dist(w, u);
    int t = std::max(D[w].E + N[w].s + wu, N[u].e);
    if (t > N[u].l) return false;
    int v = u, load = R[r].load, bestLen = 0, best = 0;
    for (int len = 1; len <= P.seg && isCust(v); len++) {
      load += N[v].q;
      if (load > Q) break;
      int nv = D[v].nx;
      int vx = dist(v, x);
      int delta = dist(p, nv) - D[p].dn - D[v].dn + wu + vx - D[w].dn;
      if (delta < best && std::max(t + N[v].s + vx, N[x].e) <= D[x].L) best = delta, bestLen = len;
      if (!isCust(nv)) break;
      t = std::max(t + N[v].s + D[v].dn, N[nv].e);
      if (t > N[nv].l) break;
      v = nv;
    }
    if (!bestLen) return false;
    int seg[8];
    for (int i = 0, z = u; i < bestLen; i++, z = D[z].nx) seg[i] = z;
    for (int i = 0; i < bestLen; i++) remove(seg[i]);
    int after = w;
    // a rota de destino não esvaziou, pois r != ru
    for (int i = 0; i < bestLen; i++) insertAfter(seg[i], after), after = seg[i];
    return true;
  }

  // troca o trecho após u (i clientes) pelo trecho iniciado em v (j clientes), criando o arco (u,v)
  bool tryCross(int u, int v) {
    int r1 = D[u].rt, r2 = D[v].rt;
    if (r1 < 0 || r2 < 0 || r1 == r2) return false;
    int x = D[u].nx;
    if (!isCust(x)) return false;
    int pv = D[v].pv;
    int uv = dist(u, v), pvx = dist(pv, x);
    if (uv + pvx - D[u].dn - D[pv].dn >= std::max(D[u].dn, D[pv].dn)) return false;
    int A[3], B[3], na = 0, nb = 0;
    for (int z = x; na < 3 && isCust(z); z = D[z].nx) A[na++] = z;
    for (int z = v; nb < 3 && isCust(z); z = D[z].nx) B[nb++] = z;
    int best = 0, bi = 0, bj = 0, qa = 0, inA = 0;
    for (int i = 1; i <= na; i++) {
      int al = A[i - 1], an = D[al].nx;
      qa += N[al].q;
      if (i > 1) inA += D[A[i - 2]].dn;
      int qb = 0, inB = 0;
      for (int j = 1; j <= nb; j++) {
        int bl = B[j - 1], bn = D[bl].nx;
        qb += N[bl].q;
        if (j > 1) inB += D[B[j - 2]].dn;
        int delta = uv + dist(bl, an) + pvx + dist(al, bn) - D[u].dn - D[al].dn - D[pv].dn - D[bl].dn;
        if (delta >= best) continue;
        if (R[r1].load - qa + qb > Q || R[r2].load - qb + qa > Q) continue;
        if (!chain(u, B, j, an) || !chain(pv, A, i, bn)) continue;
        best = delta, bi = i, bj = j;
      }
    }
    if (!bi) return false;
    for (int k = 0; k < bj; k++) remove(B[k]);
    for (int k = 0, a = u; k < bj; k++) insertAfter(B[k], a), a = B[k];
    for (int k = 0; k < bi; k++) remove(A[k]);
    for (int k = 0, a = pv; k < bi; k++) insertAfter(A[k], a), a = A[k];
    return true;
  }
  bool chain(int from, const int* seg, int len, int to) const {
    int t = D[from].E, p = from;
    for (int k = 0; k < len; k++) {
      int c = seg[k];
      t = std::max(t + N[p].s + dist(p, c), N[c].e);
      if (t > N[c].l) return false;
      p = c;
    }
    return std::max(t + N[p].s + dist(p, to), N[to].e) <= D[to].L;
  }
  // move u para depois de w na mesma rota
  bool tryIntra(int u, int w) {
    int r = D[u].rt;
    if (r < 0 || D[w].rt != r || w == u || D[u].pv == w) return false;
    int p = D[u].pv, x = D[u].nx, y = D[w].nx;
    int delta = dist(p, x) + dist(w, u) + dist(u, y) - D[p].dn - D[u].dn - D[w].dn;
    if (delta >= 0) return false;
    bool wFirst = D[w].E < D[u].E;
    if (wFirst) {  // w ... p u x  ->  w u y ... p x
      int t = std::max(D[w].E + N[w].s + dist(w, u), N[u].e);
      if (t > N[u].l) return false;
      int prev = u;
      for (int z = y; z != u; z = D[z].nx) {
        t = std::max(t + N[prev].s + dist(prev, z), N[z].e);
        if (t > N[z].l) return false;
        prev = z;
      }
      if (std::max(t + N[prev].s + dist(prev, x), N[x].e) > D[x].L) return false;
    } else {  // p u x ... w y  ->  p x ... w u y
      int t = D[p].E, prev = p;
      for (int z = x; ; z = D[z].nx) {
        t = std::max(t + N[prev].s + dist(prev, z), N[z].e);
        if (t > N[z].l) return false;
        prev = z;
        if (z == w) break;
        if (D[z].nx < 0) return false;
      }
      t = std::max(t + N[w].s + dist(w, u), N[u].e);
      if (t > N[u].l) return false;
      if (std::max(t + N[u].s + dist(u, y), N[y].e) > D[y].L) return false;
    }
    remove(u);
    insertAfter(u, w);
    return true;
  }
  void localSearch(const vector<int>& who) {
    int lim = std::min(P.lsk + 1, K);
    for (int u : who) {
      if (D[u].rt < 0) continue;
      const int* nb = &nbr[(size_t)u * K];
      for (int k = 1; k < lim; k++) {
        int v = nb[k];
        if (D[v].rt < 0) continue;
        if (D[v].rt == D[u].rt) { if (P.intra && !tryIntra(u, v)) tryIntra(u, D[v].pv); continue; }
        if (try2opt(u, v) || try2opt(v, u)) continue;
        if (tryMove(u, v) || tryMove(u, D[v].pv)) continue;
        if (tryMove(v, u) || tryMove(v, D[u].pv)) continue;
        if (P.cross && (tryCross(u, v) || tryCross(v, u))) continue;
      }
    }
  }

  vector<int> order, cand, still, scar;
  const vector<long long>* absW = nullptr;
  vector<std::pair<double, int>> keys;
  void recreate() {
    order.swap(absent);
    absent.clear();
    double tot = P.wr + P.wq + P.wfar + P.wclose + P.we + P.wl + P.ww;
    double u = rng.real() * tot;
    int mode = 0;
    double acc = P.wr;
    const double w[] = {P.wq, P.wfar, P.wclose, P.we, P.wl, P.ww};
    while (u >= acc && mode < 6) acc += w[mode++];
    int m = (int)order.size();
    for (int i = m - 1; i > 0; i--) std::swap(order[i], order[rng.below(i + 1)]);
    if (absW && m > 1 && rng.real() < P.pcnt) {
      std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return (*absW)[a] > (*absW)[b]; });
    } else if (mode && m > 1) {
      keys.clear();
      for (int c : order) {
        const Node& C = N[c];
        double k = mode == 1 ? -C.q : mode == 2 ? -dist(0, c) : mode == 3 ? dist(0, c) : mode == 4 ? C.e : mode == 5 ? -C.l : C.l - C.e;
        keys.push_back({k, c});
      }
      std::stable_sort(keys.begin(), keys.end(), [](auto& a, auto& b) { return a.first < b.first; });
      for (int i = 0; i < m; i++) order[i] = keys[i].second;
    }
    for (int c : order) {
      if (findInsertion(c)) insertAfter(c, bestAfter);
      else absent.push_back(c);
    }
  }

  void ruin() {
    scar.clear();
    double avg = used ? (double)(n - absent.size()) / used : 1;
    double lsmax = std::min(P.lmax, avg);
    double ksmax = 4.0 * P.cbar / (1.0 + lsmax) - 1.0;
    int ks = (int)(1 + rng.real() * ksmax);
    int seed = (!absent.empty() && rng.real() < P.aseed) ? absent[rng.below((int)absent.size())] : 1 + rng.below(n);
    int done = 0;
    for (int k = 0; k < K && done < ks; k++) {
      int c = nbr[(size_t)seed * K + k], r = D[c].rt;
      if (r < 0 || ruined[r] == epoch) continue;
      ruined[r] = epoch;
      done++;
      int m = R[r].cnt;
      int lt = (int)(1 + rng.real() * std::min((double)m, lsmax));
      int keep = 0;
      if (lt < m && rng.real() < P.split) {
        keep = 1;
        while (lt + keep < m && rng.real() > P.beta) keep++;
      }
      int len = lt + keep;
      int back = rng.below(len), st = c;
      for (int i = 0; i < back && isCust(D[st].pv); i++) st = D[st].pv;
      cand.clear();
      for (int i = 0, v = st; i < len && isCust(v); i++, v = D[v].nx) cand.push_back(v);
      for (int v = D[st].pv; (int)cand.size() < len && isCust(v); v = D[v].pv) cand.insert(cand.begin(), v);
      int kf = keep ? rng.below(len - keep + 1) : 0;
      for (int i = 0; i < (int)cand.size(); i++)
        if (!keep || i < kf || i >= kf + keep) { int a = D[cand[i]].pv; if (P.ext && isCust(a)) scar.push_back(a); remove(cand[i]); absent.push_back(cand[i]); }
    }
  }

  // ejeção de um trecho curto para acomodar um cliente preso
  bool tryEject(int c, const vector<long long>& cnt, vector<int>& out) {
    long long bestW = cnt[c];
    int ba = -1, bk = 0, ties = 0;
    int lim = std::min(P.gran, K), qc = N[c].q;
    for (int z = 1; z < lim; z++) {
      int u = nbr[(size_t)c * K + z], r = D[u].rt;
      if (r < 0) continue;
      int a0 = D[u].pv;
      if (isCust(a0)) a0 = D[a0].pv;
      for (int j = 0, a = a0; j < 3 && D[a].nx >= 0; j++, a = D[a].nx) {
        int tc = std::max(D[a].E + N[a].s + dist(a, c), N[c].e);
        if (tc > N[c].l) continue;
        long long w = 0;
        int load = R[r].load + qc, v = D[a].nx;
        for (int k = 1; k <= P.elen && isCust(v); k++, v = D[v].nx) {
          w += cnt[v]; load -= N[v].q;
          if (w > bestW) break;
          if (load > Q) continue;
          int b = D[v].nx;
          if (std::max(tc + N[c].s + dist(c, b), N[b].e) > D[b].L) continue;
          if (w < bestW) bestW = w, ties = 0;
          if (w == bestW && w < cnt[c] && rng.below(++ties) == 0) ba = a, bk = k;
          break;
        }
      }
    }
    if (ba < 0) return false;
    // insere antes de retirar para a rota nunca ficar vazia
    for (int k = 0; k < bk; k++) { int v = D[ba].nx; remove(v); out.push_back(v); }
    insertAfter(c, ba);
    return true;
  }

  void readInit(const char* path) {
    std::ifstream in(path);
    std::string line;
    vector<int> inv(n + 1);
    for (int i = 1; i <= n; i++) inv[orig[i]] = i;
    begin();
    while (std::getline(in, line)) {
      if (line.rfind("Route", 0) != 0) continue;
      std::istringstream is(line.substr(line.find(':') + 1));
      int c, last = -1;
      while (is >> c) {
        if (c < 1 || c > n || D[inv[c]].rt >= 0) continue;
        if (last < 0) last = S(freeR.back());
        insertAfter(inv[c], last);
        last = inv[c];
      }
    }
    commit();
    absent.clear();
    for (int c = 1; c <= n; c++)
      if (D[c].rt < 0) absent.push_back(c);
  }

  void print() {
    int k = 1;
    for (int r = 0; r < n; r++) {
      if (!R[r].cnt) continue;
      printf("Route #%d:", k++);
      for (int v = D[S(r)].nx; v != T(r); v = D[v].nx) printf(" %d", orig[v]);
      printf("\n");
    }
    printf("Cost %lld\n", total);
  }
};

int main(int argc, char** argv) {
  T0 = std::chrono::steady_clock::now();
  if (argc < 4) return 2;
  std::signal(SIGTERM, on_term);
  std::signal(SIGINT, on_term);
  double limit = atof(argv[2]);
  uint64_t seed = strtoull(argv[3], nullptr, 10);
  std::map<std::string, std::string> opt;
  for (int i = 4; i + 1 < argc; i += 2) opt[argv[i] + 2] = argv[i + 1];
  Params P;
  std::map<std::string, double*> keys = {{"cbar", &P.cbar}, {"lmax", &P.lmax}, {"blink", &P.blink}, {"t0", &P.t0}, {"tf", &P.tf},
      {"split", &P.split}, {"beta", &P.beta}, {"fleet", &P.fleet}, {"stall", &P.stall}, {"eject", &P.eject}, {"scan", &P.scan}, {"facc", &P.facc}, {"fdecay", &P.fdecay}, {"fcbar", &P.fcbar}, {"fblink", &P.fblink}, {"flmax", &P.flmax}, {"aseed", &P.aseed},
      {"gate", &P.gate}, {"pcnt", &P.pcnt}, {"wr", &P.wr}, {"wq", &P.wq}, {"wfar", &P.wfar}, {"wclose", &P.wclose}, {"we", &P.we}, {"wl", &P.wl}, {"ww", &P.ww}};
  for (auto& [k, v] : opt) {
    if (keys.count(k)) *keys[k] = atof(v.c_str());
    else if (k == "knn") P.knn = atoi(v.c_str());
    else if (k == "gran") P.gran = atoi(v.c_str());
    else if (k == "fgran") P.fgran = atoi(v.c_str());
    else if (k == "lsk") P.lsk = atoi(v.c_str());
    else if (k == "seg") P.seg = std::min(8, atoi(v.c_str()));
    else if (k == "cross") P.cross = atoi(v.c_str());
    else if (k == "intra") P.intra = atoi(v.c_str());
    else if (k == "ext") P.ext = atoi(v.c_str());
    else if (k == "fls") P.fls = atoi(v.c_str());
    else if (k == "elen") P.elen = atoi(v.c_str());
  }
  Solver s(P, seed);
  s.load(argv[1]);
  s.buildNeighbors();
  s.init();
  int n = s.n;
  if (opt.count("init")) s.readInit(opt["init"].c_str());
  if (!s.absent.empty()) {  // construção gulosa (ordem de Hilbert)
    s.begin();
    for (int pass = 0; pass < 1; pass++) s.recreate();
    s.commit();
  }
  s.saveBest();
  long long sumq = 0;
  for (int c = 1; c <= n; c++) sumq += s.N[c].q;
  int lb = (int)((sumq + s.Q - 1) / s.Q);
  long long it = 0;
  fprintf(stderr, "inicio: rotas=%d dist=%lld lb=%d t=%.1f\n", s.used, s.total, lb, elapsed());
  double nextLog = 0;
  // ---- fase 1: frota ----
  if (!opt.count("init") && P.fleet > 0 && s.used > lb) {
    vector<long long> absCnt(n + 1, 0);
    s.absW = &absCnt;
    auto dropRoute = [&] {
      int pick = -1;
      double val = 1e300;
      for (int r = 0; r < n; r++) {
        if (!s.R[r].cnt) continue;
        double v = 0;
        for (int c = s.D[s.S(r)].nx; c != s.T(r); c = s.D[c].nx) v += absCnt[c];
        v += 1e-3 * s.R[r].cnt + 1e-6 * s.rng.real();
        if (v < val) val = v, pick = r;
      }
      s.begin();
      while (s.R[pick].cnt) { int c = s.D[s.S(pick)].nx; s.remove(c); s.absent.push_back(c); }
      s.commit();
      s.maxRoutes = s.used;
    };
    double lastGain = elapsed();
    double db = s.P.blink, dc = s.P.cbar, dl = s.P.lmax;
    s.setPhase(P.fblink, P.fcbar, P.flmax);
    int dg = s.P.gran; s.P.gran = P.fgran;
    s.maxRoutes = s.used;
    dropRoute();
    vector<int> oldAbs, still, out;
    int bestAbs = 1 << 30;
    while (!s.absent.empty()) {
      if ((it & 127) == 0) {
        double t = elapsed();
        if (g_stop || t > limit * P.fleet || t - lastGain > limit * P.stall) break;
        if (t > nextLog) { nextLog = t + limit / 20; fprintf(stderr, "frota: rotas=%d ausentes=%zu it=%lld t=%.1f\n", s.used, s.absent.size(), it, t); }
      }
      it++;
      oldAbs = s.absent;
      s.begin();
      s.ruin();
      s.recreate();
      if (P.eject > 0 && !s.absent.empty()) {
        still.clear(); out.clear();
        for (int c : s.absent)
          if (!s.tryEject(c, absCnt, out)) still.push_back(c);
        still.insert(still.end(), out.begin(), out.end());
        s.absent.swap(still);
      }
      if (P.fls) s.localSearch(s.order);
      long long sn = 0, so = 0;
      for (int c : s.absent) sn += absCnt[c];
      for (int c : oldAbs) so += absCnt[c];
      bool accept = s.absent.size() < oldAbs.size() || sn < so || (sn == so && (P.facc > 0 || s.absent.size() == oldAbs.size()));
      for (int c : s.absent) absCnt[c]++;
      if (P.fdecay > 0 && it % (long long)(P.fdecay * n) == 0)
        for (auto& v : absCnt) v >>= 1;
      if (accept) s.commit();
      else { s.rollback(); s.absent = oldAbs; }
      if ((int)s.absent.size() < bestAbs) { bestAbs = s.absent.size(); if (bestAbs < 20) lastGain = elapsed(); }
      if (s.absent.empty()) {
        s.saveBest();
        lastGain = elapsed();
        bestAbs = 1 << 30;
        if (s.used <= lb) break;
        dropRoute();
      }
    }
    s.setPhase(db, dc, dl);
    s.P.gran = dg;
    s.absW = nullptr;
    s.restoreBest();
    s.absent.clear();
    fprintf(stderr, "frota: fim rotas=%d dist=%lld it=%lld t=%.1f\n", s.used, s.total, it, elapsed());
  }
  // ---- fase 2: distância ----
  s.saveBest();
  s.maxRoutes = s.used;
  double start = elapsed(), span = std::max(1e-9, limit - start);
  double T = P.t0, ratio = P.tf / P.t0;
  long long it2 = 0, chk = 0;
  nextLog = 0;
  while (!g_stop) {
    if ((it2 & 127) == 0) {
      double t = elapsed();
      double frac = (t - start) / span;
      if (frac >= 1) break;
      T = P.t0 * std::pow(ratio, frac);
      if (t > nextLog) { nextLog = t + limit / 20; fprintf(stderr, "dist: rotas=%d melhor=%lld atual=%lld it=%lld t=%.1f\n", s.bUsed, s.bTotal, s.total, it2, t); }
    }
    it2++;
    s.begin();
    s.ruin();
    s.recreate();
    double thr = -T * std::log(s.rng.real() + 1e-300);
    if (s.P.lsk > 0 && s.absent.empty() && s.total < s.oTotal + thr + s.P.gate * T) s.localSearch(s.order), s.localSearch(s.scar);
    bool ok = s.absent.empty() && (s.used < s.oUsed || s.total < s.oTotal + thr);
    if (!ok) { s.rollback(); s.absent.clear(); continue; }
    s.commit();
    if (s.used < s.bUsed || (s.used == s.bUsed && s.total < s.bTotal)) {
      s.saveBest();
      s.maxRoutes = s.used;
    }
    if (++chk >= 20LL * n) {  // volta ao melhor quando a corrente se afasta demais
      chk = 0;
      if (s.total > s.bTotal * 1.05 || s.used > s.bUsed) s.restoreBest();
    }
  }
  s.restoreBest();
  s.print();
  fprintf(stderr, "iter=%lld rotas=%d dist=%lld t=%.1f\n", it + it2, s.bUsed, s.bTotal, elapsed());
  return 0;
}
