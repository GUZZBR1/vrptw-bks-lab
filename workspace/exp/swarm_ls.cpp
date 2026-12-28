// VRPTW em grande escala: SISR + Busca Local Granular em 2 níveis sobre listas encadeadas.
// Operadores: 2-opt*, Or-opt inter/intra (1..3 + rev2), 2-opt intra, Swap intra, Cross-exchange (1..3 x 1..3),
// SWAP* granular por par de rotas (capacidade + folga temporal), Cadeia 3-rotas (r1->r2->r3),
// concatenação e eliminação de rota por cadeia de ejeção.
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

struct Node { int x, y; int e, l, s, q; };
struct Dyn { int nx, pv, rt, E, L, dn; };
struct Rt { int load, cnt; };

struct Params {
  double cbar = 10, lmax = 10, blink = 0.01, t0 = 300, tf = 1, split = 0.75, beta = 0.1;
  double fleet = 0.5, stall = 0.3, eject = 1, aseed = 0.5, scan = 0.2, facc = 0, fdecay = 0;
  int lsk = 10, intrask = 6, vndk = 20, seg = 3, maxrev = 24;
  int intra = 1, intra2 = 1, intraswap = 1, cross = 1, crossdir = 1, swapstar = 1, chain3 = 1, concat = 1, elim = 1, ext = 0;
  double gate = 1.5, gmin = 1.0, gmax = 1.8, gstart = 0.10, vnd_int = 0.20, elim_int = 0.75;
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
  vector<int> nbrD;     // distância pré-calculada para cada vizinho em nbr
  vector<int> freeR, fpos, absent;
  long long total = 0;
  int used = 0, maxRoutes;
  // diário
  vector<uint32_t> stamp, rstamp, ruined;
  uint32_t epoch = 1;
  vector<std::pair<int, Dyn>> jn;
  vector<std::pair<int, Rt>> jr;
  vector<std::pair<int, int>> jf;  // (1 empilhou, rota) | (-p-1 desempilhou, rota)
  long long oTotal; int oUsed;
  vector<char> dirtyFlag; vector<int> dirty;
  vector<Dyn> bD; vector<Rt> bR; vector<int> bFree; long long bTotal = 0; int bUsed = 0;
  int blinkLeft = 0; double blinkDen = 1;

  // buffers auxiliares de busca local (zero alocações no loop quente)
  vector<char> inQ, vndDirtyN, vndDirtyR;
  vector<int> qBuf, vndNodes, vndRoutes;
  vector<uint32_t> posMark, rtMark;
  uint32_t markEpoch = 1;
  struct SwCand {
    int u, rem;
    int cnt;
    int ins[3], pos[3];
    int bestGain;
  };
  vector<SwCand> swU, swV;
  vector<int> actRoutes, nbrRoutes;
  struct OutIns { int cost[2], after[2], rt[2]; };
  vector<OutIns> outBest;

  // estatísticas de operadores
  long long stat2opt = 0, statMove = 0, statCross = 0, statIntra2 = 0, statIntraOr = 0;
  long long statIntraSw = 0, statSwStar = 0, statChain3 = 0, statConcat = 0, statElim = 0;

  explicit Solver(Params p, uint64_t seed) : P(p), rng(seed) {}

  int S(int r) const { return n + 1 + 2 * r; }
  int T(int r) const { return n + 2 + 2 * r; }
  bool isCust(int i) const { return i >= 1 && i <= n; }
  inline int dist(int a, int b) const {
    int dx = N[a].x - N[b].x, dy = N[a].y - N[b].y;
    return (int)(std::sqrt((double)(dx * dx + dy * dy)) + 0.5);
  }
  // Cota inferior inteira exata (sempre <= dist(a, b)): 119^2 + 47^2 = 16370 < 128^2
  inline int distLB(int a, int b) const {
    int dx = std::abs(N[a].x - N[b].x), dy = std::abs(N[a].y - N[b].y);
    int m = dx > dy ? dx : dy, mn = dx > dy ? dy : dx;
    int ap = (119 * m + 47 * mn) >> 7;
    return ap > m ? ap : m;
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
    ord.reserve(n);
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
    nbrD.assign((size_t)(n + 1) * K, 0);
    struct Cand { float p; int b; int d; };
    vector<Cand> tmp(n);
    for (int a = 1; a <= n; a++) {
      const Node& A = N[a];
      for (int b = 1; b <= n; b++) {
        const Node& B = N[b];
        int d = dist(a, b);
        float w1 = std::max(0, B.e - A.s - d - A.l), l1 = std::max(0, A.e + A.s + d - B.l);
        float w2 = std::max(0, A.e - B.s - d - B.l), l2 = std::max(0, B.e + B.s + d - A.l);
        float p = d + std::min(0.2f * w1 + l1, 0.2f * w2 + l2);
        tmp[b - 1] = {a == b ? -1.f : p, b, d};
      }
      auto cmp = [](const Cand& x, const Cand& y) { return x.p < y.p; };
      std::nth_element(tmp.begin(), tmp.begin() + K - 1, tmp.end(), cmp);
      std::sort(tmp.begin(), tmp.begin() + K, cmp);
      for (int k = 0; k < K; k++) {
        nbr[(size_t)a * K + k] = tmp[k].b;
        nbrD[(size_t)a * K + k] = tmp[k].d;
      }
    }
  }

  void init() {
    D.assign(3 * n + 1, Dyn{0, 0, -1, 0, H, 0});
    R.assign(n, Rt{0, 0});
    stamp.assign(3 * n + 1, 0);
    rstamp.assign(n, 0);
    ruined.assign(n, 0);
    dirtyFlag.assign(3 * n + 1, 0);
    inQ.assign(n + 1, 0);
    vndDirtyN.assign(n + 1, 0);
    vndDirtyR.assign(n, 0);
    posMark.assign(3 * n + 1, 0);
    rtMark.assign(n, 0);
    outBest.assign(n + 1, OutIns{{INT32_MAX, INT32_MAX}, {-1, -1}, {-1, -1}});
    qBuf.reserve(n + 16);
    vndNodes.reserve(n + 16);
    vndRoutes.reserve(n);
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
  void fwd(int cur) {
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
  void bwd(int cur) {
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
      used--;
      freeAdd(r);
    }
    fwd(a);
    bwd(b);
  }

  void begin() { ++epoch; jn.clear(); jr.clear(); jf.clear(); oTotal = total; oUsed = used; }
  void commit(bool trackVnd = false) {
    for (auto& [i, d] : jn) {
      if (!dirtyFlag[i]) dirtyFlag[i] = 1, dirty.push_back(i);
      if (trackVnd && isCust(i) && !vndDirtyN[i]) vndDirtyN[i] = 1, vndNodes.push_back(i);
    }
    for (auto& [r, v] : jr) {
      int i = S(r);
      if (!dirtyFlag[i]) dirtyFlag[i] = 1, dirty.push_back(i);
      if (trackVnd && !vndDirtyR[r]) vndDirtyR[r] = 1, vndRoutes.push_back(r);
    }
  }
  void clearVndDirty() {
    for (int u : vndNodes) vndDirtyN[u] = 0;
    vndNodes.clear();
    for (int r : vndRoutes) vndDirtyR[r] = 0;
    vndRoutes.clear();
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
  inline void consider(int a, int c, bool useBlink = true) {
    const Dyn& A = D[a];
    int b = A.nx;
    const Node& C = N[c];
    if (A.E + N[a].s > C.l || D[b].L < C.e + C.s) return;
    int ac_lb = distLB(a, c), cb_lb = distLB(c, b);
    if (ac_lb + cb_lb - A.dn >= bestCost) return;
    if (A.E + N[a].s + ac_lb > C.l || C.e + C.s + cb_lb > D[b].L) return;
    int ac = dist(a, c);
    int tc = std::max(A.E + N[a].s + ac, C.e);
    if (tc > C.l || tc + C.s + cb_lb > D[b].L) return;
    if (ac + cb_lb - A.dn >= bestCost) return;
    int cb = dist(c, b);
    int cost = ac + cb - A.dn;
    if (cost >= bestCost) return;
    if (std::max(tc + C.s + cb, N[b].e) > D[b].L) return;
    if (useBlink && blinkLeft-- == 0) { newBlink(); return; }
    bestCost = cost; bestAfter = a;
  }
  inline void considerPre(int a, int c, int ac, bool useBlink = true) {
    const Dyn& A = D[a];
    int b = A.nx;
    const Node& C = N[c];
    int tc = std::max(A.E + N[a].s + ac, C.e);
    if (tc > C.l || tc + C.s > D[b].L) return;
    int cb_lb = distLB(c, b);
    if (ac + cb_lb - A.dn >= bestCost || tc + C.s + cb_lb > D[b].L) return;
    int cb = dist(c, b);
    int cost = ac + cb - A.dn;
    if (cost >= bestCost) return;
    if (std::max(tc + C.s + cb, N[b].e) > D[b].L) return;
    if (useBlink && blinkLeft-- == 0) { newBlink(); return; }
    bestCost = cost; bestAfter = a;
  }
  inline void considerPost(int a, int c, int cb, bool useBlink = true) {
    const Dyn& A = D[a];
    int b = A.nx;
    const Node& C = N[c];
    if (A.E + N[a].s > C.l || C.e + C.s + cb > D[b].L) return;
    int ac_lb = distLB(a, c);
    if (ac_lb + cb - A.dn >= bestCost || A.E + N[a].s + ac_lb > C.l) return;
    int ac = dist(a, c);
    int tc = std::max(A.E + N[a].s + ac, C.e);
    if (tc > C.l) return;
    int cost = ac + cb - A.dn;
    if (cost >= bestCost) return;
    if (std::max(tc + C.s + cb, N[b].e) > D[b].L) return;
    if (useBlink && blinkLeft-- == 0) { newBlink(); return; }
    bestCost = cost; bestAfter = a;
  }
  bool findInsertion(int c) {
    bestCost = INT32_MAX; bestAfter = -1;
    const int* nb = &nbr[(size_t)c * K];
    const int* nd = &nbrD[(size_t)c * K];
    int lim = std::min(P.gran, K), q = N[c].q;
    for (int k = 1; k < lim; k++) {
      int u = nb[k], r = D[u].rt;
      if (r < 0 || R[r].load + q > Q) continue;
      int dcu = nd[k];
      considerPost(D[u].pv, c, dcu);
      considerPre(u, c, dcu);
    }
    if (bestAfter >= 0) return true;
    if (used < maxRoutes) { bestAfter = S(freeR.back()); return true; }
    if (rng.real() < P.scan) {
      for (int k = lim; k < K; k++) {
        int u = nb[k], r = D[u].rt;
        if (r < 0 || R[r].load + q > Q) continue;
        int dcu = nd[k];
        considerPost(D[u].pv, c, dcu);
        considerPre(u, c, dcu);
      }
      if (bestAfter < 0 && rng.real() < P.scan)
        for (int r = 0; r < n; r++)
          if (R[r].cnt && R[r].load + q <= Q)
            for (int a = S(r); a != T(r); a = D[a].nx) consider(a, c);
    }
    return bestAfter >= 0;
  }

  // ==================== BUSCA LOCAL GRANULAR ====================
  inline void pushQ(int x) {
    if (isCust(x) && !inQ[x]) { inQ[x] = 1; qBuf.push_back(x); }
  }

  // O1: 2-opt* (troca de caudas criando arco (a, d); permite a = S(r1) e esvaziar r2!)
  bool try2opt(int a, int d, int ad = -1, bool trackQ = false) {
    int r1 = D[a].rt, r2 = D[d].rt;
    if (r1 == r2 || r1 < 0 || r2 < 0) return false;
    int b = D[a].nx, c = D[d].pv;
    if (D[a].E + N[a].s > D[d].L || D[c].E + N[c].s > D[b].L) return false;
    if (ad < 0) {
      if (D[a].E + N[a].s + distLB(a, d) > D[d].L) return false;
      ad = dist(a, d);
    }
    if (std::max(D[a].E + N[a].s + ad, N[d].e) > D[d].L) return false;
    bool emptiesR2 = (b == T(r1) && c == S(r2));
    int cb_lb = distLB(c, b);
    if (!emptiesR2 && ad + cb_lb >= D[a].dn + D[c].dn) return false;
    if (D[c].E + N[c].s + cb_lb > D[b].L) return false;
    int cb = dist(c, b);
    int delta = ad + cb - D[a].dn - D[c].dn;
    if (!emptiesR2 && delta >= 0) return false;
    if (std::max(D[c].E + N[c].s + cb, N[b].e) > D[b].L) return false;

    int t1 = T(r1), t2 = T(r2);
    bool e1 = (b == t1);
    int s1 = 0, s2 = 0, m1 = 0, m2 = 0;
    if (R[r1].load + R[r2].load > Q) {
      for (int v = d; v != t2; v = D[v].nx) s2 += N[v].q;
      if (!e1) for (int v = b; v != t1; v = D[v].nx) s1 += N[v].q;
      int p1 = R[r1].load - s1, p2 = R[r2].load - s2;
      if (p1 + s2 > Q || p2 + s1 > Q) return false;
      touch(a); touch(c); touch(t1); touch(t2); touchR(r1); touchR(r2);
      for (int v = d; v != t2; v = D[v].nx) touch(v), D[v].rt = r1, m2++;
      if (!e1) for (int v = b; v != t1; v = D[v].nx) touch(v), D[v].rt = r2, m1++;
    } else {
      touch(a); touch(c); touch(t1); touch(t2); touchR(r1); touchR(r2);
      for (int v = d; v != t2; v = D[v].nx) touch(v), D[v].rt = r1, s2 += N[v].q, m2++;
      if (!e1) for (int v = b; v != t1; v = D[v].nx) touch(v), D[v].rt = r2, s1 += N[v].q, m1++;
    }
    int p1 = R[r1].load - s1, p2 = R[r2].load - s2;
    int l1 = D[t1].pv, l2 = D[t2].pv;
    D[a].nx = d; D[d].pv = a; D[a].dn = ad;
    D[l2].nx = t1; D[t1].pv = l2;
    if (!e1) { D[c].nx = b; D[b].pv = c; D[c].dn = cb; D[l1].nx = t2; D[t2].pv = l1; }
    else { D[c].nx = t2; D[t2].pv = c; D[c].dn = cb; }
    total += delta;
    R[r1].cnt += m2 - m1; R[r1].load = p1 + s2;
    R[r2].cnt += m1 - m2; R[r2].load = p2 + s1;
    fwd(a); fwd(c);
    bwd(d); bwd(e1 ? t2 : b);
    if (R[r2].cnt == 0) { used--; freeAdd(r2); }
    stat2opt++;
    if (trackQ) { pushQ(a); pushQ(d); pushQ(c); pushQ(b); }
    return true;
  }

  // O2: Or-opt inter-rotas (1..seg; reutiliza wu, vx1 e d_punu; rev2 opcional em VND)
  bool tryMove(int u, int w, int wu, int vx1, int d_punu, bool allowRev2, bool trackQ) {
    int r = D[w].rt, ru = D[u].rt;
    if (r < 0 || ru < 0 || r == ru) return false;
    int load0 = R[r].load + N[u].q;
    if (load0 > Q) return false;
    int x = D[w].nx, p = D[u].pv;
    int bestLen = 0, bestRev = 0, best = 0;
    bool bestEmpty = false;

    if (D[w].E + N[w].s <= N[u].l && N[u].e + N[u].s <= D[x].L) {
      if (wu < 0) wu = dist(w, u);
      int t = std::max(D[w].E + N[w].s + wu, N[u].e);
      if (t <= N[u].l) {
        int v = u, load = R[r].load;
        for (int len = 1; len <= P.seg && isCust(v); len++) {
          load += N[v].q;
          if (load > Q) break;
          int nv = D[v].nx;
          if (t + N[v].s <= D[x].L) {
            bool emp = (len == R[ru].cnt);
            int vx_lb = (len == 1 && vx1 >= 0) ? vx1 : distLB(v, x);
            if (t + N[v].s + vx_lb <= D[x].L) {
              int pnv_lb = (len == 1 && d_punu >= 0) ? d_punu : distLB(p, nv);
              if (emp || (!bestEmpty && pnv_lb - D[p].dn - D[v].dn + wu + vx_lb - D[w].dn < best)) {
                int vx = (len == 1 && vx1 >= 0) ? vx1 : dist(v, x);
                if (std::max(t + N[v].s + vx, N[x].e) <= D[x].L) {
                  int pnv = (len == 1 && d_punu >= 0) ? d_punu : dist(p, nv);
                  int delta = pnv - D[p].dn - D[v].dn + wu + vx - D[w].dn;
                  if (emp ? (!bestEmpty || delta < best) : (!bestEmpty && delta < best)) {
                    best = delta; bestLen = len; bestRev = 0; bestEmpty = emp;
                  }
                }
              }
            }
          }
          if (!isCust(nv)) break;
          t = std::max(t + N[v].s + D[v].dn, N[nv].e);
          if (t > N[nv].l) break;
          v = nv;
        }
      }
    }
    if (allowRev2 && P.seg >= 2) {
      int u2 = D[u].nx;
      if (isCust(u2) && load0 + N[u2].q <= Q && D[w].E + N[w].s <= N[u2].l && N[u].e + N[u].s <= D[x].L) {
        int wu2 = dist(w, u2);
        int t = std::max(D[w].E + N[w].s + wu2, N[u2].e);
        if (t <= N[u2].l) {
          t = std::max(t + N[u2].s + D[u].dn, N[u].e);
          if (t <= N[u].l && t + N[u].s <= D[x].L) {
            int ux = (vx1 >= 0) ? vx1 : dist(u, x);
            if (std::max(t + N[u].s + ux, N[x].e) <= D[x].L) {
              int nv = D[u2].nx;
              bool emp = (R[ru].cnt == 2);
              int delta = dist(p, nv) - D[p].dn - D[u2].dn + wu2 + ux - D[w].dn;
              if (emp ? (!bestEmpty || delta < best) : (!bestEmpty && delta < best)) {
                best = delta; bestLen = 2; bestRev = 1; bestEmpty = emp;
              }
            }
          }
        }
      }
    }
    if (!bestLen) return false;
    int seg[8];
    for (int i = 0, z = u; i < bestLen; i++, z = D[z].nx) seg[i] = z;
    if (bestRev) std::swap(seg[0], seg[1]);
    for (int i = 0; i < bestLen; i++) remove(seg[i]);
    int after = w;
    for (int i = 0; i < bestLen; i++) insertAfter(seg[i], after), after = seg[i];
    statMove++;
    if (trackQ) {
      pushQ(p); pushQ(w); pushQ(x);
      for (int i = 0; i < bestLen; i++) pushQ(seg[i]);
    }
    return true;
  }

  // O3: Cross-exchange (1..3 x 1..3) trocando segmento após `a` pelo segmento iniciado em `v`
  bool tryCross(int a, int v, int av = -1, bool trackQ = false) {
    int r1 = D[a].rt, r2 = D[v].rt;
    if (r1 < 0 || r2 < 0 || r1 == r2) return false;
    int x = D[a].nx;
    if (!isCust(x)) return false;
    int pv = D[v].pv;
    if (D[a].E + N[a].s > N[v].l || D[pv].E + N[pv].s > N[x].l) return false;
    if (av < 0) av = dist(a, v);
    int tv0 = std::max(D[a].E + N[a].s + av, N[v].e);
    if (tv0 > N[v].l) return false;
    int pvx = dist(pv, x);
    int tx0 = std::max(D[pv].E + N[pv].s + pvx, N[x].e);
    if (tx0 > N[x].l) return false;

    int A[4], tA[4], qA[4], na = 0;
    for (int z = x, t = tx0, q = 0; na < 3 && isCust(z); ) {
      q += N[z].q; A[na] = z; tA[na] = t; qA[na] = q; na++;
      int nz = D[z].nx;
      if (!isCust(nz)) break;
      t = std::max(t + N[z].s + D[z].dn, N[nz].e);
      if (t > N[nz].l) break;
      z = nz;
    }
    int B[4], tB[4], qB[4], nb = 0;
    for (int z = v, t = tv0, q = 0; nb < 3 && isCust(z); ) {
      q += N[z].q; B[nb] = z; tB[nb] = t; qB[nb] = q; nb++;
      int nz = D[z].nx;
      if (!isCust(nz)) break;
      t = std::max(t + N[z].s + D[z].dn, N[nz].e);
      if (t > N[nz].l) break;
      z = nz;
    }
    int best = 0, bi = 0, bj = 0;
    int base = av + pvx - D[a].dn - D[pv].dn;
    int l1 = R[r1].load, l2 = R[r2].load;
    for (int i = 1; i <= na; i++) {
      int al = A[i - 1], an = D[al].nx, qa = qA[i - 1], ta = tA[i - 1] + N[al].s;
      int baseI = base - D[al].dn;
      for (int j = 1; j <= nb; j++) {
        int qb = qB[j - 1];
        if (l1 - qa + qb > Q || l2 - qb + qa > Q) continue;
        int bl = B[j - 1], bn = D[bl].nx, tb = tB[j - 1] + N[bl].s;
        if (tb > D[an].L || ta > D[bn].L) continue;
        int lb1 = distLB(bl, an), lb2 = distLB(al, bn);
        if (baseI + lb1 + lb2 - D[bl].dn >= best) continue;
        if (tb + lb1 > D[an].L || ta + lb2 > D[bn].L) continue;
        int d1 = dist(bl, an);
        if (std::max(tb + d1, N[an].e) > D[an].L) continue;
        if (baseI + d1 + lb2 - D[bl].dn >= best) continue;
        int d2 = dist(al, bn);
        int delta = baseI + d1 + d2 - D[bl].dn;
        if (delta >= best) continue;
        if (std::max(ta + d2, N[bn].e) > D[bn].L) continue;
        best = delta; bi = i; bj = j;
      }
    }
    if (!bi) return false;
    for (int k = 0; k < bj; k++) remove(B[k]);
    for (int k = 0, cur = a; k < bj; k++) insertAfter(B[k], cur), cur = B[k];
    for (int k = 0; k < bi; k++) remove(A[k]);
    for (int k = 0, cur = pv; k < bi; k++) insertAfter(A[k], cur), cur = A[k];
    statCross++;
    if (trackQ) {
      pushQ(a); pushQ(pv);
      for (int k = 0; k < bi; k++) pushQ(A[k]);
      for (int k = 0; k < bj; k++) pushQ(B[k]);
    }
    return true;
  }

  // O4: 2-opt intra-rota (inversão de trecho u1..v com até P.maxrev clientes, zero dist() no loop!)
  bool tryIntra2opt(int u, int v, int uv = -1, bool trackQ = false) {
    int r = D[u].rt;
    if (r < 0 || D[v].rt != r || u == v) return false;
    int u1 = D[u].nx, v1 = D[v].nx;
    if (u1 == v || v1 == u || !isCust(u1)) return false;
    if (uv < 0) uv = dist(u, v);
    if (uv + distLB(u1, v1) >= D[u].dn + D[v].dn) return false;
    int d1 = dist(u1, v1);
    int delta = uv + d1 - D[u].dn - D[v].dn;
    if (delta >= 0) return false;

    auto tryDir = [&](int a, int a1, int b, int b1, int ab, int a1b1) -> bool {
      if (!isCust(a1) || !isCust(b)) return false;
      if (D[a].E + N[a].s + ab > N[b].l || N[a1].e + N[a1].s + a1b1 > D[b1].L) return false;
      int seg[32], odn[32], m = 0;
      int t = std::max(D[a].E + N[a].s + ab, N[b].e);
      if (t > N[b].l) return false;
      int cur = b;
      seg[m++] = cur;
      while (cur != a1) {
        if (m >= P.maxrev) return false;
        int nxt = D[cur].pv;
        if (!isCust(nxt)) return false;
        int edge = D[nxt].dn;
        t = std::max(t + N[cur].s + edge, N[nxt].e);
        if (t > N[nxt].l) return false;
        odn[m - 1] = edge;
        cur = nxt;
        seg[m++] = cur;
      }
      if (std::max(t + N[a1].s + a1b1, N[b1].e) > D[b1].L) return false;
      touch(a); touch(b1);
      for (int k = 0; k < m; k++) touch(seg[k]);
      D[a].nx = seg[0]; D[a].dn = ab;
      for (int k = 0; k < m; k++) {
        D[seg[k]].pv = (k == 0) ? a : seg[k - 1];
        D[seg[k]].nx = (k == m - 1) ? b1 : seg[k + 1];
        D[seg[k]].dn = (k == m - 1) ? a1b1 : odn[k];
      }
      D[b1].pv = seg[m - 1];
      total += delta;
      int prev = a;
      for (int k = 0; k < m; k++) {
        int c = seg[k];
        D[c].E = std::max(D[prev].E + N[prev].s + D[prev].dn, N[c].e);
        prev = c;
      }
      fwd(seg[m - 1]);
      int succ = b1;
      for (int k = m - 1; k >= 0; k--) {
        int c = seg[k];
        D[c].L = std::min(N[c].l, D[succ].L - D[c].dn - N[c].s);
        succ = c;
      }
      bwd(seg[0]);
      statIntra2++;
      if (trackQ) { pushQ(a); pushQ(b); pushQ(a1); pushQ(b1); }
      return true;
    };
    if (D[u].E <= D[v].E && tryDir(u, u1, v, v1, uv, d1)) return true;
    if (D[v].E <= D[u].E && tryDir(v, v1, u, u1, uv, d1)) return true;
    return false;
  }

  // O5a: Relocate 1-nó intra-rota ultra-rápido (usado em microLS Tier 1)
  bool tryIntra1(int u, int w, int wu, int uy, int d_punu) {
    int r = D[u].rt;
    if (r < 0 || D[w].rt != r || w == u || D[u].pv == w) return false;
    int y = D[w].nx;
    if (N[u].e + N[u].s > D[y].L) return false;
    int p = D[u].pv, x = D[u].nx;
    int lb_wu = (wu >= 0) ? wu : distLB(w, u);
    int lb_uy = (uy >= 0) ? uy : distLB(u, y);
    if (N[u].e + N[u].s + lb_uy > D[y].L) return false;
    int lb_px = (d_punu >= 0) ? d_punu : distLB(p, x);
    int oldSum = D[p].dn + D[u].dn + D[w].dn;
    if (lb_px + lb_wu + lb_uy >= oldSum) return false;
    if (wu < 0) wu = dist(w, u);
    if (uy < 0) uy = dist(u, y);
    if (d_punu < 0) d_punu = dist(p, x);
    int delta = d_punu + wu + uy - oldSum;
    if (delta >= 0) return false;

    bool wFirst;
    if (w == S(r) || D[w].E < D[u].E) wFirst = true;
    else if (D[w].E > D[u].E) wFirst = false;
    else {
      wFirst = false;
      for (int z = y; isCust(z) && D[z].E <= D[u].E; z = D[z].nx)
        if (z == u) { wFirst = true; break; }
    }
    if (wFirst) {
      int t = std::max(D[w].E + N[w].s + wu, N[u].e);
      if (t > N[u].l) return false;
      t = std::max(t + N[u].s + uy, N[y].e);
      if (t > N[y].l) return false;
      int z = y;
      while (z != p) {
        if (t == D[z].E) { if (std::max(D[p].E + N[p].s + d_punu, N[x].e) > D[x].L) return false; goto ok; }
        if (t < D[z].E && std::max(D[p].E + N[p].s + d_punu, N[x].e) <= D[x].L) goto ok;
        int nz = D[z].nx;
        t = std::max(t + N[z].s + D[z].dn, N[nz].e);
        if (t > N[nz].l) return false;
        z = nz;
      }
      if (std::max(t + N[p].s + d_punu, N[x].e) > D[x].L) return false;
    } else {
      int t = std::max(D[p].E + N[p].s + d_punu, N[x].e);
      if (t > N[x].l) return false;
      int z = x;
      while (z != w) {
        if (t == D[z].E) { t = D[w].E; break; }
        int nz = D[z].nx;
        t = std::max(t + N[z].s + D[z].dn, N[nz].e);
        if (t > N[nz].l) return false;
        z = nz;
      }
      t = std::max(t + N[w].s + wu, N[u].e);
      if (t > N[u].l) return false;
      if (std::max(t + N[u].s + uy, N[y].e) > D[y].L) return false;
    }
  ok:
    remove(u);
    insertAfter(u, w);
    statIntraOr++;
    return true;
  }

  // O5b: Or-opt intra-rota completo (1..seg direto + len 2 reverso, usado em VND Tier 2)
  bool tryIntraOr(int u, int w, int wu, int uy1, int d_punu, bool trackQ) {
    int r = D[u].rt;
    if (r < 0 || D[w].rt != r || w == u || D[u].pv == w) return false;
    int p = D[u].pv, y = D[w].nx;
    int seg[4], maxL = 0;
    for (int z = u; maxL < P.seg && isCust(z) && z != w; z = D[z].nx) seg[maxL++] = z;
    if (!maxL) return false;

    bool wFirst;
    if (w == S(r) || D[w].E < D[u].E) wFirst = true;
    else if (D[w].E > D[u].E) wFirst = false;
    else {
      wFirst = false;
      for (int z = y; isCust(z) && D[z].E <= D[u].E; z = D[z].nx)
        if (z == u) { wFirst = true; break; }
    }
    if (wFirst && D[w].E + N[w].s > N[u].l && (maxL < 2 || D[w].E + N[w].s > N[seg[1]].l)) return false;

    auto checkFeas = [&](const int* s, int len, int x, int px, int d_ws0, int d_sl_y) -> bool {
      if (wFirst) {
        int t = std::max(D[w].E + N[w].s + d_ws0, N[s[0]].e);
        if (t > N[s[0]].l) return false;
        for (int k = 1; k < len; k++) {
          int edge = (s[k - 1] == D[s[k]].pv) ? D[s[k - 1]].dn : D[s[k]].dn;
          t = std::max(t + N[s[k - 1]].s + edge, N[s[k]].e);
          if (t > N[s[k]].l) return false;
        }
        t = std::max(t + N[s[len - 1]].s + d_sl_y, N[y].e);
        if (t > N[y].l) return false;
        int z = y;
        while (z != p) {
          if (t == D[z].E) return std::max(D[p].E + N[p].s + px, N[x].e) <= D[x].L;
          if (t < D[z].E && std::max(D[p].E + N[p].s + px, N[x].e) <= D[x].L) return true;
          int nz = D[z].nx;
          t = std::max(t + N[z].s + D[z].dn, N[nz].e);
          if (t > N[nz].l) return false;
          z = nz;
        }
        return std::max(t + N[p].s + px, N[x].e) <= D[x].L;
      } else {
        int t = std::max(D[p].E + N[p].s + px, N[x].e);
        if (t > N[x].l) return false;
        int z = x;
        while (z != w) {
          if (t == D[z].E) { t = D[w].E; break; }
          int nz = D[z].nx;
          t = std::max(t + N[z].s + D[z].dn, N[nz].e);
          if (t > N[nz].l) return false;
          z = nz;
        }
        t = std::max(t + N[w].s + d_ws0, N[s[0]].e);
        if (t > N[s[0]].l) return false;
        for (int k = 1; k < len; k++) {
          int edge = (s[k - 1] == D[s[k]].pv) ? D[s[k - 1]].dn : D[s[k]].dn;
          t = std::max(t + N[s[k - 1]].s + edge, N[s[k]].e);
          if (t > N[s[k]].l) return false;
        }
        return std::max(t + N[s[len - 1]].s + d_sl_y, N[y].e) <= D[y].L;
      }
    };

    int best = 0, bestLen = 0, bestRev = 0;
    if (wu < 0) wu = dist(w, u);
    for (int len = 1; len <= maxL; len++) {
      int last = seg[len - 1], x = D[last].nx;
      if (N[last].e + N[last].s > D[y].L) continue;
      int px = (len == 1 && d_punu >= 0) ? d_punu : dist(p, x);
      int ly = (len == 1 && uy1 >= 0) ? uy1 : dist(last, y);
      int delta = px + wu + ly - D[p].dn - D[last].dn - D[w].dn;
      if (delta < best && checkFeas(seg, len, x, px, wu, ly)) {
        best = delta; bestLen = len; bestRev = 0;
      }
    }
    if (maxL >= 2 && N[seg[0]].e + N[seg[0]].s <= D[y].L) {
      int rev[2] = {seg[1], seg[0]};
      int last = seg[1], x = D[last].nx;
      int px = dist(p, x), w1 = dist(w, rev[0]), uy = (uy1 >= 0) ? uy1 : dist(rev[1], y);
      int delta = px + w1 + uy - D[p].dn - D[last].dn - D[w].dn;
      if (delta < best && checkFeas(rev, 2, x, px, w1, uy)) {
        best = delta; bestLen = 2; bestRev = 1;
      }
    }
    if (!bestLen) return false;
    int mv[4];
    for (int i = 0; i < bestLen; i++) mv[i] = seg[i];
    if (bestRev) std::swap(mv[0], mv[1]);
    for (int i = 0; i < bestLen; i++) remove(mv[i]);
    int after = w;
    for (int i = 0; i < bestLen; i++) insertAfter(mv[i], after), after = mv[i];
    statIntraOr++;
    if (trackQ) {
      pushQ(p); pushQ(w); pushQ(y);
      for (int i = 0; i < bestLen; i++) pushQ(mv[i]);
    }
    return true;
  }

  // O5c: Swap 1-1 intra-rota (não-adjacente, preserva a ordem do miolo)
  bool tryIntraSwap(int u, int v, bool trackQ = false) {
    int r = D[u].rt;
    if (r < 0 || D[v].rt != r || u == v || D[u].nx == v || D[v].nx == u) return false;
    bool uFirst;
    if (D[u].E < D[v].E) uFirst = true;
    else if (D[v].E < D[u].E) uFirst = false;
    else {
      uFirst = false;
      for (int z = D[u].nx; isCust(z) && D[z].E <= D[v].E; z = D[z].nx)
        if (z == v) { uFirst = true; break; }
    }
    if (!uFirst) std::swap(u, v);
    int pu = D[u].pv, nu = D[u].nx, pv = D[v].pv, nv = D[v].nx;
    if (D[pu].E + N[pu].s > N[v].l || N[u].e + N[u].s > D[nv].L) return false;
    int d1 = dist(pu, v), d2 = dist(v, nu), d3 = dist(pv, u), d4 = dist(u, nv);
    int delta = d1 + d2 + d3 + d4 - D[pu].dn - D[u].dn - D[pv].dn - D[v].dn;
    if (delta >= 0) return false;
    int t = std::max(D[pu].E + N[pu].s + d1, N[v].e);
    if (t > N[v].l) return false;
    t = std::max(t + N[v].s + d2, N[nu].e);
    if (t > N[nu].l) return false;
    int z = nu;
    while (z != pv) {
      if (t == D[z].E) { t = D[pv].E; break; }
      int nz = D[z].nx;
      t = std::max(t + N[z].s + D[z].dn, N[nz].e);
      if (t > N[nz].l) return false;
      z = nz;
    }
    t = std::max(t + N[pv].s + d3, N[u].e);
    if (t > N[u].l) return false;
    if (std::max(t + N[u].s + d4, N[nv].e) > D[nv].L) return false;
    remove(u);
    remove(v);
    insertAfter(v, pu);
    insertAfter(u, pv);
    statIntraSw++;
    if (trackQ) { pushQ(pu); pushQ(nu); pushQ(pv); pushQ(nv); pushQ(u); pushQ(v); }
    return true;
  }

  // Verificação EXATA (somente leitura) de TW ao remover `rem` e inserir `ins` após `after` na mesma rota
  bool canSwapInRoute(int rem, int ins, int after) const {
    int r = D[rem].rt;
    if (after == rem) return false;
    if (after == D[rem].pv) {
      int nxt = D[rem].nx;
      int t = std::max(D[after].E + N[after].s + dist(after, ins), N[ins].e);
      if (t > N[ins].l) return false;
      return std::max(t + N[ins].s + dist(ins, nxt), N[nxt].e) <= D[nxt].L;
    }
    auto simFrom = [&](int start) -> int {
      int cur = start, t = D[start].E;
      bool pRem = false, pIns = false;
      while (cur != T(r)) {
        if (cur == after) {
          pIns = true;
          t = std::max(t + N[cur].s + dist(cur, ins), N[ins].e);
          if (t > N[ins].l) return 0;
          int nxt = D[cur].nx;
          if (nxt == rem) { pRem = true; nxt = D[nxt].nx; }
          t = std::max(t + N[ins].s + dist(ins, nxt), N[nxt].e);
          if (pRem) return t <= D[nxt].L ? 1 : 0;
          if (t > N[nxt].l) return 0;
          cur = nxt;
        } else {
          int nxt = D[cur].nx;
          if (nxt == rem) {
            pRem = true;
            nxt = D[nxt].nx;
            t = std::max(t + N[cur].s + dist(cur, nxt), N[nxt].e);
          } else {
            t = std::max(t + N[cur].s + D[cur].dn, N[nxt].e);
          }
          if (pRem && pIns) return t <= D[nxt].L ? 1 : 0;
          if (t > N[nxt].l) return 0;
          cur = nxt;
        }
      }
      return (pRem && pIns) ? 1 : -1;
    };
    int start = (after == S(r) || D[after].E < D[rem].E) ? after : D[rem].pv;
    int res = simFrom(start);
    if (res >= 0) return res == 1;
    return simFrom(S(r)) == 1;
  }

  // O6: SWAP* granular por par de rotas (Vidal 2022 + folga temporal)
  bool tryRouteSwapStar(int r1, int r2, bool trackQ = false) {
    if (r1 == r2 || !R[r1].cnt || !R[r2].cnt) return false;
    int maxS1 = 0, maxS2 = 0;
    for (int u = D[S(r1)].nx; u != T(r1); u = D[u].nx) if (N[u].s > maxS1) maxS1 = N[u].s;
    for (int v = D[S(r2)].nx; v != T(r2); v = D[v].nx) if (N[v].s > maxS2) maxS2 = N[v].s;
    int slack1 = maxS1 + 80, slack2 = maxS2 + 80;

    auto buildCands = [&](int ra, int rb, int slackB, vector<SwCand>& out) {
      out.clear();
      bool fullScan = (R[rb].cnt <= 24);
      int sb = S(rb), tb = T(rb), lb = D[tb].pv;
      int lim = std::min(24, K);
      for (int u = D[S(ra)].nx; u != T(ra); u = D[u].nx) {
        int pu = D[u].pv, nu = D[u].nx;
        int rem = D[pu].dn + D[u].dn - dist(pu, nu);
        SwCand c; c.u = u; c.rem = rem; c.cnt = 0;
        const Node& U = N[u];
        auto evalPos = [&](int a) {
          int b = D[a].nx;
          if (D[a].E + N[a].s > U.l + slackB || U.e + U.s > D[b].L + slackB) return;
          int au = dist(a, u);
          int tu = std::max(D[a].E + N[a].s + au, U.e);
          if (tu > U.l + slackB) return;
          int ub = dist(u, b);
          if (std::max(tu + U.s + ub, N[b].e) > D[b].L + slackB) return;
          int ins = au + ub - D[a].dn;
          if (c.cnt < 3 || ins < c.ins[c.cnt - 1]) {
            int pos = c.cnt < 3 ? c.cnt++ : 2;
            while (pos > 0 && ins < c.ins[pos - 1]) {
              c.ins[pos] = c.ins[pos - 1];
              c.pos[pos] = c.pos[pos - 1];
              pos--;
            }
            c.ins[pos] = ins;
            c.pos[pos] = a;
          }
        };
        if (fullScan) {
          for (int a = sb; a != tb; a = D[a].nx) evalPos(a);
        } else {
          uint32_t mk = ++markEpoch;
          auto tryPos = [&](int a) {
            if (posMark[a] == mk) return;
            posMark[a] = mk;
            evalPos(a);
          };
          tryPos(sb);
          tryPos(lb);
          const int* nb = &nbr[(size_t)u * K];
          for (int k = 1; k < lim; k++) {
            int w = nb[k];
            if (D[w].rt != rb) continue;
            tryPos(D[w].pv);
            tryPos(w);
          }
        }
        if (c.cnt > 0) {
          c.bestGain = c.ins[0] - rem;
          out.push_back(c);
        }
      }
      std::sort(out.begin(), out.end(), [](const SwCand& a, const SwCand& b) { return a.bestGain < b.bestGain; });
    };

    buildCands(r1, r2, slack2, swU);
    if (swU.empty()) return false;
    buildCands(r2, r1, slack1, swV);
    if (swV.empty()) return false;
    if (swU[0].bestGain + swV[0].bestGain >= 0) return false;

    int bestDelta = 0, bu = -1, bv = -1, ba1 = -1, ba2 = -1;
    int l1 = R[r1].load, l2 = R[r2].load;
    for (const auto& cu : swU) {
      if (cu.bestGain + swV[0].bestGain >= bestDelta) break;
      int u = cu.u, qu = N[u].q, pu = D[u].pv, nu = D[u].nx;
      for (const auto& cv : swV) {
        if (cu.bestGain + cv.bestGain >= bestDelta) break;
        int v = cv.u, qv = N[v].q;
        if (l1 - qu + qv > Q || l2 - qv + qu > Q) continue;
        int pv = D[v].pv, nv = D[v].nx;
        int a2 = -1, insU = INT32_MAX;
        for (int i = 0; i < cu.cnt; i++) {
          if (cu.pos[i] != v && cu.pos[i] != pv) { a2 = cu.pos[i]; insU = cu.ins[i]; break; }
        }
        if (D[pv].E + N[pv].s <= N[u].l && N[u].e + N[u].s <= D[nv].L) {
          int c_in = dist(pv, u) + dist(u, nv) - dist(pv, nv);
          if (c_in < insU) { a2 = pv; insU = c_in; }
        }
        if (a2 < 0) continue;

        int a1 = -1, insV = INT32_MAX;
        for (int i = 0; i < cv.cnt; i++) {
          if (cv.pos[i] != u && cv.pos[i] != pu) { a1 = cv.pos[i]; insV = cv.ins[i]; break; }
        }
        if (D[pu].E + N[pu].s <= N[v].l && N[v].e + N[v].s <= D[nu].L) {
          int c_in = dist(pu, v) + dist(v, nu) - dist(pu, nu);
          if (c_in < insV) { a1 = pu; insV = c_in; }
        }
        if (a1 < 0) continue;

        int delta = (insU - cu.rem) + (insV - cv.rem);
        if (delta >= bestDelta) continue;
        if (!canSwapInRoute(u, v, a1) || !canSwapInRoute(v, u, a2)) continue;
        bestDelta = delta; bu = u; bv = v; ba1 = a1; ba2 = a2;
      }
    }
    if (bu < 0) return false;
    int pbu = D[bu].pv, pbv = D[bv].pv;
    remove(bu);
    remove(bv);
    insertAfter(bv, ba1);
    insertAfter(bu, ba2);
    statSwStar++;
    if (trackQ) { pushQ(bu); pushQ(bv); pushQ(ba1); pushQ(ba2); pushQ(pbu); pushQ(pbv); }
    return true;
  }

  // O9: Cadeia composta 3-rotas (u: r1 -> r2 no lugar de v; v: r2 -> r3) em O(1) por par (u, v)!
  void computeOutBest(int v, int lim) {
    OutIns& o = outBest[v];
    o.cost[0] = o.cost[1] = INT32_MAX;
    o.after[0] = o.after[1] = -1;
    o.rt[0] = o.rt[1] = -1;
    int rv = D[v].rt;
    if (rv < 0) return;
    const Node& V = N[v];
    const int* nb = &nbr[(size_t)v * K];
    const int* nd = &nbrD[(size_t)v * K];
    auto trySlot = [&](int a, int r3, int av, int vb) {
      int b = D[a].nx;
      if (D[a].E + N[a].s > V.l || V.e + V.s > D[b].L) return;
      if (av < 0) av = dist(a, v);
      int tv = std::max(D[a].E + N[a].s + av, V.e);
      if (tv > V.l) return;
      if (vb < 0) vb = dist(v, b);
      int cost = av + vb - D[a].dn;
      if (cost >= o.cost[1]) return;
      if (std::max(tv + V.s + vb, N[b].e) > D[b].L) return;
      if (r3 == o.rt[0]) {
        if (cost < o.cost[0]) o.cost[0] = cost, o.after[0] = a;
      } else if (cost < o.cost[0]) {
        o.cost[1] = o.cost[0]; o.after[1] = o.after[0]; o.rt[1] = o.rt[0];
        o.cost[0] = cost; o.after[0] = a; o.rt[0] = r3;
      } else if (r3 == o.rt[1]) {
        o.cost[1] = cost; o.after[1] = a;
      } else {
        o.cost[1] = cost; o.after[1] = a; o.rt[1] = r3;
      }
    };
    for (int k = 1; k < lim; k++) {
      int w = nb[k], r3 = D[w].rt;
      if (r3 < 0 || r3 == rv || R[r3].load + V.q > Q) continue;
      int dvw = nd[k];
      trySlot(D[w].pv, r3, -1, dvw);
      trySlot(w, r3, dvw, -1);
    }
  }
  bool tryChain3OnNodes(const vector<int>& nodes, bool trackQ = false) {
    if (!P.chain3 || used < 3) return false;
    int limV = std::min(16, K);
    int limU = std::min(12, K);
    // pré-calcula outBest apenas para vizinhos dos nós candidatos
    uint32_t mk = ++markEpoch;
    for (int u : nodes) {
      if (!isCust(u) || D[u].rt < 0) continue;
      const int* nb = &nbr[(size_t)u * K];
      for (int k = 1; k < limU; k++) {
        int v = nb[k];
        if (posMark[v] != mk && D[v].rt >= 0) {
          posMark[v] = mk;
          computeOutBest(v, limV);
        }
      }
    }
    bool any = false;
    for (int u : nodes) {
      int r1 = D[u].rt;
      if (!isCust(u) || r1 < 0) continue;
      int pu = D[u].pv, nu = D[u].nx;
      int d_punu = dist(pu, nu);
      if (N[u].s == 0 && std::max(D[pu].E + N[pu].s + d_punu, N[nu].e) > D[nu].L) continue;
      int remU = D[pu].dn + D[u].dn - d_punu;
      bool empR1 = (R[r1].cnt == 1);
      const int* nb = &nbr[(size_t)u * K];
      for (int k = 1; k < limU; k++) {
        int v = nb[k], r2 = D[v].rt;
        if (r2 < 0 || r2 == r1) continue;
        if (R[r2].load - N[v].q + N[u].q > Q) continue;
        const OutIns& o = outBest[v];
        int idx = (o.rt[0] >= 0 && o.rt[0] != r1 && o.rt[0] != r2) ? 0
                : (o.rt[1] >= 0 && o.rt[1] != r1 && o.rt[1] != r2) ? 1 : -1;
        if (idx < 0) continue;
        int pv = D[v].pv, nv = D[v].nx;
        if (D[pv].E + N[pv].s > N[u].l || N[u].e + N[u].s > D[nv].L) continue;
        int d1 = dist(pv, u);
        int tu = std::max(D[pv].E + N[pv].s + d1, N[u].e);
        if (tu > N[u].l) continue;
        int d2 = dist(u, nv);
        if (std::max(tu + N[u].s + d2, N[nv].e) > D[nv].L) continue;
        int insU = d1 + d2 - D[pv].dn - D[v].dn;
        // revalida o slot em r3 exatamente (caso r3 tenha mudado em um passo anterior deste loop)
        int a3 = o.after[idx], r3 = o.rt[idx];
        if (D[a3].rt != r3 || !R[r3].cnt || R[r3].load + N[v].q > Q) continue;
        int b3 = D[a3].nx;
        int av = dist(a3, v), vb = dist(v, b3);
        int tv = std::max(D[a3].E + N[a3].s + av, N[v].e);
        if (tv > N[v].l || std::max(tv + N[v].s + vb, N[b3].e) > D[b3].L) continue;
        int c3 = av + vb - D[a3].dn;
        int delta = -remU + insU + c3;
        if (!empR1 && delta >= 0) continue;
        remove(u);
        remove(v);
        insertAfter(u, pv);
        insertAfter(v, a3);
        statChain3++;
        any = true;
        if (trackQ) { pushQ(pu); pushQ(nu); pushQ(pv); pushQ(nv); pushQ(a3); pushQ(b3); pushQ(u); pushQ(v); }
        break;
      }
    }
    return any;
  }

  // O7: Concatenação direta de duas rotas (reduz frota imediatamente!)
  bool tryConcatRoutes(bool trackQ = false) {
    actRoutes.clear();
    for (int r = 0; r < n; r++) if (R[r].cnt) actRoutes.push_back(r);
    bool any = false;
    int m = (int)actRoutes.size();
    for (int i = 0; i < m; i++) {
      int r1 = actRoutes[i];
      if (!R[r1].cnt) continue;
      int a = D[T(r1)].pv;
      int ea = D[a].E + N[a].s;
      int l1 = R[r1].load;
      for (int j = 0; j < m; j++) {
        if (i == j) continue;
        int r2 = actRoutes[j];
        if (!R[r2].cnt || l1 + R[r2].load > Q) continue;
        int d = D[S(r2)].nx;
        if (ea > D[d].L) continue;
        if (try2opt(a, d, -1, trackQ)) {
          statConcat++;
          any = true;
          a = D[T(r1)].pv;
          ea = D[a].E + N[a].s;
          l1 = R[r1].load;
        }
      }
    }
    return any;
  }

  // O8: Eliminação dirigida das rotas mais curtas (absorção + cadeia de ejeção 1-passo + modo folga temporal)
  bool findInsExcluding(int c, int ex1, int ex2, bool minSlack = false) {
    bestCost = INT32_MAX; bestAfter = -1;
    const int* nb = &nbr[(size_t)c * K];
    const int* nd = &nbrD[(size_t)c * K];
    int q = N[c].q;
    const Node& C = N[c];
    for (int k = 1; k < K; k++) {
      int u = nb[k], r = D[u].rt;
      if (r < 0 || r == ex1 || r == ex2 || R[r].load + q > Q) continue;
      int dcu = nd[k];
      if (!minSlack) {
        considerPost(D[u].pv, c, dcu, false);
        considerPre(u, c, dcu, false);
      } else {
        auto evalSlack = [&](int a, int ac_pre, int cb_pre) {
          const Dyn& A = D[a];
          int b = A.nx;
          if (A.E + N[a].s > C.l || C.e + C.s > D[b].L) return;
          int ac = ac_pre >= 0 ? ac_pre : dist(a, c);
          int tc = std::max(A.E + N[a].s + ac, C.e);
          if (tc > C.l) return;
          int cb = cb_pre >= 0 ? cb_pre : dist(c, b);
          int tb = std::max(tc + C.s + cb, N[b].e);
          if (tb > D[b].L) return;
          int delay = std::max(0, tb - D[b].E);
          int dcost = ac + cb - A.dn;
          int score = delay * 8 + dcost;
          if (score < bestCost) { bestCost = score; bestAfter = a; }
        };
        evalSlack(D[u].pv, -1, dcu);
        evalSlack(u, dcu, -1);
      }
    }
    return bestAfter >= 0;
  }
  bool tryEliminateRoutes(int maxTry = 8, int maxLen = 26) {
    if (used <= 1) return false;
    vector<std::pair<int, int>> sh;
    for (int r = 0; r < n; r++)
      if (R[r].cnt > 0 && R[r].cnt <= maxLen) sh.push_back({R[r].cnt, r});
    if (sh.empty()) return false;
    std::sort(sh.begin(), sh.end());
    if ((int)sh.size() > maxTry) sh.resize(maxTry);
    bool anyElim = false;
    vector<int> remList, stuck;
    for (auto [cnt, r] : sh) {
      if (!R[r].cnt || R[r].cnt > maxLen) continue;
      bool done = false;
      for (int ord = 0; ord < 3 && !done; ord++) {
        begin();
        remList.clear();
        while (R[r].cnt) { int c = D[S(r)].nx; remList.push_back(c); remove(c); }
        if (ord == 1)
          std::sort(remList.begin(), remList.end(), [&](int a, int b) { return (N[a].s + N[a].q) > (N[b].s + N[b].q); });
        else
          std::sort(remList.begin(), remList.end(), [&](int a, int b) { return (N[a].l - N[a].e) < (N[b].l - N[b].e); });
        bool minSlack = (ord == 2);
        stuck.clear();
        for (int c : remList) {
          if (findInsExcluding(c, r, -1, minSlack)) insertAfter(c, bestAfter);
          else stuck.push_back(c);
        }
        if (!stuck.empty() && (int)stuck.size() <= 5) {
          vector<int> stillStuck;
          int eLim = std::min(40, K);
          for (int c : stuck) {
            bool placed = false;
            const int* nb = &nbr[(size_t)c * K];
            for (int k = 1; k < eLim && !placed; k++) {
              int w = nb[k], r2 = D[w].rt;
              if (r2 < 0 || r2 == r) continue;
              if (R[r2].load - N[w].q + N[c].q > Q) continue;
              if (!findInsExcluding(w, r, r2, minSlack)) continue;
              int after3 = bestAfter;
              int a2 = -1;
              if (canSwapInRoute(w, c, D[w].pv)) a2 = D[w].pv;
              else {
                for (int j = 1; j < std::min(12, K); j++) {
                  int z = nb[j];
                  if (D[z].rt != r2) continue;
                  if (z != w && canSwapInRoute(w, c, z)) { a2 = z; break; }
                  int pz = D[z].pv;
                  if (pz != w && canSwapInRoute(w, c, pz)) { a2 = pz; break; }
                }
              }
              if (a2 >= 0) {
                remove(w);
                insertAfter(c, a2);
                insertAfter(w, after3);
                placed = true;
              }
            }
            if (!placed) stillStuck.push_back(c);
          }
          stuck.swap(stillStuck);
        }
        if (stuck.empty()) {
          commit(true);
          statElim++;
          anyElim = true;
          done = true;
        } else {
          rollback();
        }
      }
    }
    return anyElim;
  }

  // Tier 1: busca ultra-leve em torno de u (para microLS dentro do SA)
  bool searchNodeFast(int u, int lim) {
    if (D[u].rt < 0) return false;
    const int* nb = &nbr[(size_t)u * K];
    const int* nd = &nbrD[(size_t)u * K];
    int pu = D[u].pv, nu = D[u].nx;
    int d_punu = dist(pu, nu);
    int ilim = std::min(P.intrask + 1, lim);
    bool improved = false;
    for (int k = 1; k < lim; k++) {
      int v = nb[k];
      int ru = D[u].rt, rv = D[v].rt;
      if (ru < 0 || rv < 0) continue;
      int duv = nd[k];
      if (ru == rv) {
        if (k < ilim) {
          if (P.intra2 && tryIntra2opt(u, v, duv, false)) {
            improved = true; pu = D[u].pv; nu = D[u].nx; d_punu = dist(pu, nu); continue;
          }
          if (P.intra && (tryIntra1(u, v, duv, -1, d_punu) || tryIntra1(u, D[v].pv, -1, duv, d_punu))) {
            improved = true; pu = D[u].pv; nu = D[u].nx; d_punu = dist(pu, nu); continue;
          }
        }
        continue;
      }
      if (try2opt(u, v, duv, false) || try2opt(v, u, duv, false)) {
        improved = true; pu = D[u].pv; nu = D[u].nx; d_punu = dist(pu, nu); continue;
      }
      if (tryMove(u, v, duv, -1, d_punu, false, false) || tryMove(u, D[v].pv, -1, duv, d_punu, false, false)) {
        improved = true; pu = D[u].pv; nu = D[u].nx; d_punu = dist(pu, nu); continue;
      }
      if (tryMove(v, u, duv, -1, -1, false, false) || tryMove(v, pu, -1, duv, -1, false, false)) {
        improved = true; pu = D[u].pv; nu = D[u].nx; d_punu = dist(pu, nu); continue;
      }
      if (P.cross && (tryCross(u, v, duv, false) || tryCross(v, u, duv, false))) {
        improved = true; pu = D[u].pv; nu = D[u].nx; d_punu = dist(pu, nu); continue;
      }
    }
    return improved;
  }

  // Tier 2: busca completa em torno de u (para VND com fila Don't-Look)
  bool searchNodeFull(int u, int lim) {
    if (D[u].rt < 0) return false;
    const int* nb = &nbr[(size_t)u * K];
    const int* nd = &nbrD[(size_t)u * K];
    int pu = D[u].pv, nu = D[u].nx;
    int d_punu = dist(pu, nu);
    bool improved = false;
    for (int k = 1; k < lim; k++) {
      int v = nb[k];
      int ru = D[u].rt, rv = D[v].rt;
      if (ru < 0 || rv < 0) continue;
      int duv = nd[k];
      if (ru == rv) {
        if (P.intra2 && tryIntra2opt(u, v, duv, true)) {
          improved = true; pu = D[u].pv; nu = D[u].nx; d_punu = dist(pu, nu); continue;
        }
        if (P.intra && (tryIntraOr(u, v, duv, -1, d_punu, true) || tryIntraOr(u, D[v].pv, -1, duv, d_punu, true))) {
          improved = true; pu = D[u].pv; nu = D[u].nx; d_punu = dist(pu, nu); continue;
        }
        if (P.intraswap && tryIntraSwap(u, v, true)) {
          improved = true; pu = D[u].pv; nu = D[u].nx; d_punu = dist(pu, nu); continue;
        }
        continue;
      }
      if (try2opt(u, v, duv, true) || try2opt(v, u, duv, true)) {
        improved = true; pu = D[u].pv; nu = D[u].nx; d_punu = dist(pu, nu); continue;
      }
      if (tryMove(u, v, duv, -1, d_punu, true, true) || tryMove(u, D[v].pv, -1, duv, d_punu, true, true)) {
        improved = true; pu = D[u].pv; nu = D[u].nx; d_punu = dist(pu, nu); continue;
      }
      if (tryMove(v, u, duv, -1, -1, true, true) || tryMove(v, pu, -1, duv, -1, true, true)) {
        improved = true; pu = D[u].pv; nu = D[u].nx; d_punu = dist(pu, nu); continue;
      }
      if (P.cross) {
        if (tryCross(u, v, duv, true) || tryCross(v, u, duv, true)) {
          improved = true; pu = D[u].pv; nu = D[u].nx; d_punu = dist(pu, nu); continue;
        }
        if (P.crossdir && tryCross(pu, v, -1, true)) {
          improved = true; pu = D[u].pv; nu = D[u].nx; d_punu = dist(pu, nu); continue;
        }
      }
    }
    return improved;
  }

  void microLS(const vector<int>& who) {
    int lim = std::min(P.lsk + 1, K);
    for (int u : who) searchNodeFast(u, lim);
  }

  void runSwapStarOnRoutes(const vector<int>& routes, bool onlyUpper, int maxNbrR) {
    if (!P.swapstar || used <= 1) return;
    int nLim = std::min(10, K);
    for (int r1 : routes) {
      if (!R[r1].cnt) continue;
      uint32_t mk = ++markEpoch;
      rtMark[r1] = mk;
      nbrRoutes.clear();
      for (int u = D[S(r1)].nx; u != T(r1); u = D[u].nx) {
        const int* nb = &nbr[(size_t)u * K];
        for (int k = 1; k < nLim; k++) {
          int r2 = D[nb[k]].rt;
          if (r2 >= 0 && r2 != r1 && (!onlyUpper || r2 > r1) && rtMark[r2] != mk) {
            rtMark[r2] = mk;
            nbrRoutes.push_back(r2);
            if ((int)nbrRoutes.size() >= maxNbrR) break;
          }
        }
        if ((int)nbrRoutes.size() >= maxNbrR) break;
      }
      for (int r2 : nbrRoutes) {
        for (int rep = 0; rep < 3 && R[r1].cnt && R[r2].cnt; rep++) {
          if (!tryRouteSwapStar(r1, r2, true)) break;
        }
      }
    }
  }

  // VND incremental (opera só nos nós e rotas modificados desde o último VND -> ~1-3 ms em n=5061!)
  void dirtyVND(int maxPasses = 3) {
    if (vndNodes.empty() && vndRoutes.empty()) return;
    qBuf.clear();
    for (int u : vndNodes) if (D[u].rt >= 0) pushQ(u);
    int lim = std::min(P.vndk + 1, K);
    int head = 0;
    long long budget = std::max<long long>(256, (long long)qBuf.size() * maxPasses);
    while (head < (int)qBuf.size() && budget-- > 0) {
      int u = qBuf[head++];
      inQ[u] = 0;
      searchNodeFull(u, lim);
    }
    while (head < (int)qBuf.size()) inQ[qBuf[head++]] = 0;

    int prevQ = (int)qBuf.size();
    if (P.swapstar && !vndRoutes.empty()) runSwapStarOnRoutes(vndRoutes, false, 12);
    if (P.chain3 && !vndNodes.empty()) tryChain3OnNodes(vndNodes, true);
    if ((int)qBuf.size() > prevQ) {
      long long b2 = std::max<long long>(256, (long long)(qBuf.size() - prevQ) * 3);
      while (head < (int)qBuf.size() && b2-- > 0) {
        int u = qBuf[head++];
        inQ[u] = 0;
        searchNodeFull(u, lim);
      }
    }
    for (int u : qBuf) inQ[u] = 0;
    qBuf.clear();
    clearVndDirty();
  }

  // VND completo em toda a solução (pos-vnd0 e polimento final)
  void fullVND(int maxPasses = 4) {
    qBuf.clear();
    vector<int> allNodes;
    allNodes.reserve(n);
    for (int u = 1; u <= n; u++) if (D[u].rt >= 0) { inQ[u] = 1; qBuf.push_back(u); allNodes.push_back(u); }
    int lim = std::min(P.vndk + 1, K);
    int head = 0;
    long long budget = (long long)n * maxPasses;
    while (head < (int)qBuf.size() && budget-- > 0) {
      int u = qBuf[head++];
      inQ[u] = 0;
      searchNodeFull(u, lim);
    }
    while (head < (int)qBuf.size()) inQ[qBuf[head++]] = 0;

    if (P.concat) tryConcatRoutes(true);

    int prevQ = (int)qBuf.size();
    if (P.swapstar && used > 1) {
      actRoutes.clear();
      for (int r = 0; r < n; r++) if (R[r].cnt) actRoutes.push_back(r);
      runSwapStarOnRoutes(actRoutes, true, 16);
    }
    if (P.chain3 && used >= 3) tryChain3OnNodes(allNodes, true);
    if ((int)qBuf.size() > prevQ) {
      long long b2 = (long long)n * 2;
      while (head < (int)qBuf.size() && b2-- > 0) {
        int u = qBuf[head++];
        inQ[u] = 0;
        searchNodeFull(u, lim);
      }
      while (head < (int)qBuf.size()) inQ[qBuf[head++]] = 0;
      if (P.concat) tryConcatRoutes(false);
    }
    for (int u : qBuf) inQ[u] = 0;
    qBuf.clear();
    clearVndDirty();
  }

  vector<int> order, cand, still, scar;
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
    if (mode && m > 1) {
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
        if (!keep || i < kf || i >= kf + keep) {
          int a = D[cand[i]].pv;
          if (P.ext && isCust(a)) scar.push_back(a);
          remove(cand[i]);
          absent.push_back(cand[i]);
        }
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
        if (D[a].E + N[a].s > N[c].l) continue;
        int tc = std::max(D[a].E + N[a].s + dist(a, c), N[c].e);
        if (tc > N[c].l) continue;
        long long w = 0;
        int load = R[r].load + qc, v = D[a].nx;
        for (int k = 1; k <= P.elen && isCust(v); k++, v = D[v].nx) {
          w += cnt[v]; load -= N[v].q;
          if (w > bestW) break;
          if (load > Q) continue;
          int b = D[v].nx;
          if (tc + N[c].s > D[b].L) continue;
          if (std::max(tc + N[c].s + dist(c, b), N[b].e) > D[b].L) continue;
          if (w < bestW) bestW = w, ties = 0;
          if (w == bestW && w < cnt[c] && rng.below(++ties) == 0) ba = a, bk = k;
          break;
        }
      }
    }
    if (ba < 0) return false;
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
      {"split", &P.split}, {"beta", &P.beta}, {"fleet", &P.fleet}, {"stall", &P.stall}, {"eject", &P.eject}, {"scan", &P.scan},
      {"facc", &P.facc}, {"fdecay", &P.fdecay}, {"fcbar", &P.fcbar}, {"fblink", &P.fblink}, {"flmax", &P.flmax}, {"aseed", &P.aseed},
      {"gate", &P.gate}, {"gmin", &P.gmin}, {"gmax", &P.gmax}, {"gstart", &P.gstart}, {"vnd_int", &P.vnd_int}, {"elim_int", &P.elim_int},
      {"wr", &P.wr}, {"wq", &P.wq}, {"wfar", &P.wfar}, {"wclose", &P.wclose}, {"we", &P.we}, {"wl", &P.wl}, {"ww", &P.ww}};
  for (auto& [k, v] : opt) {
    if (keys.count(k)) *keys[k] = atof(v.c_str());
    else if (k == "knn") P.knn = atoi(v.c_str());
    else if (k == "gran") P.gran = atoi(v.c_str());
    else if (k == "fgran") P.fgran = atoi(v.c_str());
    else if (k == "lsk") P.lsk = atoi(v.c_str());
    else if (k == "intrask") P.intrask = atoi(v.c_str());
    else if (k == "vndk") P.vndk = atoi(v.c_str());
    else if (k == "seg") P.seg = std::min(4, atoi(v.c_str()));
    else if (k == "maxrev") P.maxrev = std::min(32, atoi(v.c_str()));
    else if (k == "intra") P.intra = atoi(v.c_str());
    else if (k == "intra2") P.intra2 = atoi(v.c_str());
    else if (k == "intraswap") P.intraswap = atoi(v.c_str());
    else if (k == "cross") P.cross = atoi(v.c_str());
    else if (k == "crossdir") P.crossdir = atoi(v.c_str());
    else if (k == "swapstar") P.swapstar = atoi(v.c_str());
    else if (k == "chain3") P.chain3 = atoi(v.c_str());
    else if (k == "concat") P.concat = atoi(v.c_str());
    else if (k == "elim") P.elim = atoi(v.c_str());
    else if (k == "ext") P.ext = atoi(v.c_str());
    else if (k == "elen") P.elen = atoi(v.c_str());
  }
  Solver s(P, seed);
  s.load(argv[1]);
  s.buildNeighbors();
  s.init();
  int n = s.n;
  if (opt.count("init")) s.readInit(opt["init"].c_str());
  if (!s.absent.empty()) {
    s.begin();
    s.recreate();
    s.commit();
  }
  s.saveBest();
  long long sumq = 0;
  for (int c = 1; c <= n; c++) sumq += s.N[c].q;
  int lb = (int)((sumq + s.Q - 1) / s.Q);
  long long it = 0;
  fprintf(stderr, "inicio: rotas=%d dist=%lld lb=%d t=%.2f\n", s.used, s.total, lb, elapsed());
  double nextLog = 0;
  // ---- fase 1: frota ----
  if (!opt.count("init") && P.fleet > 0 && s.used > lb) {
    vector<long long> absCnt(n + 1, 0);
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
    s.restoreBest();
    s.absent.clear();
    fprintf(stderr, "frota: fim rotas=%d dist=%lld it=%lld t=%.2f\n", s.used, s.total, it, elapsed());
  }

  // ---- polimento VND + eliminação de rotas antes da fase 2 ----
  s.begin();
  s.fullVND(4);
  s.commit();
  int maxElimLen = std::max(16, (int)(1.05 * n / std::max(1, s.used)));
  if (P.elim && s.used > lb && s.tryEliminateRoutes(8, maxElimLen)) {
    s.begin();
    s.dirtyVND(3);
    s.commit();
  }
  if (s.used < s.bUsed || (s.used == s.bUsed && s.total < s.bTotal)) s.saveBest();
  s.maxRoutes = s.used;
  s.clearVndDirty();
  fprintf(stderr, "pos-vnd0: rotas=%d dist=%lld t=%.2f\n", s.used, s.total, elapsed());

  // ---- fase 2: distância ----
  double start = elapsed(), span = std::max(1e-9, limit - start);
  double T = P.t0, ratio = P.tf / P.t0;
  double avgArc = (double)s.bTotal / std::max(1, n);
  double margin = 0;
  long long it2 = 0, chk = 0;
  double lastVnd = start, lastElim = start;
  nextLog = 0;
  while (!g_stop) {
    if ((it2 & 127) == 0) {
      double t = elapsed();
      double frac = (t - start) / span;
      if (frac >= 1) break;
      T = P.t0 * std::pow(ratio, frac);
      avgArc = (double)s.bTotal / std::max(1, n);
      margin = (frac < P.gstart) ? 0.0 : std::min(P.gmax * avgArc, std::max(P.gmin * avgArc, P.gate * T));
      if (P.elim && P.elim_int > 0 && s.used > lb && t - lastElim >= P.elim_int && t < limit - 0.1) {
        maxElimLen = std::max(16, (int)(1.05 * n / std::max(1, s.used)));
        if (s.tryEliminateRoutes(6, maxElimLen)) {
          s.begin();
          s.dirtyVND(3);
          s.commit();
          if (s.used < s.bUsed || (s.used == s.bUsed && s.total < s.bTotal)) {
            s.saveBest();
            s.maxRoutes = s.used;
          }
        }
        lastElim = elapsed();
      }
      if (t > nextLog) { nextLog = t + limit / 20; fprintf(stderr, "dist: rotas=%d melhor=%lld atual=%lld it=%lld t=%.1f\n", s.bUsed, s.bTotal, s.total, it2, t); }
    }
    it2++;
    s.begin();
    s.ruin();
    s.recreate();
    double thr = -T * std::log(s.rng.real() + 1e-300);
    if (s.P.lsk > 0 && s.absent.empty() && (s.used < s.oUsed || s.total < s.oTotal + thr + margin)) {
      s.microLS(s.order);
      if (P.ext && !s.scar.empty()) s.microLS(s.scar);
    }
    bool ok = s.absent.empty() && (s.used < s.oUsed || s.total < s.oTotal + thr);
    if (!ok) { s.rollback(); s.absent.clear(); continue; }
    s.commit(true);
    if (s.used < s.bUsed || (s.used == s.bUsed && s.total < s.bTotal)) {
      double t = elapsed();
      if (P.vnd_int > 0 && t - lastVnd >= P.vnd_int && t < limit - 0.05) {
        s.begin();
        s.dirtyVND(3);
        s.commit();
        lastVnd = elapsed();
      }
      s.saveBest();
      s.maxRoutes = s.used;
    }
    if (++chk >= 20LL * n) {
      chk = 0;
      if (s.total > s.bTotal * 1.05 || s.used > s.bUsed) { s.restoreBest(); s.clearVndDirty(); }
    }
  }
  s.restoreBest();
  // polimento final completo sobre a melhor solução
  s.begin();
  s.fullVND(6);
  s.commit();
  maxElimLen = std::max(16, (int)(1.05 * n / std::max(1, s.used)));
  if (P.elim && s.used > lb && s.tryEliminateRoutes(10, maxElimLen)) {
    s.begin();
    s.fullVND(4);
    s.commit();
  }
  if (s.used < s.bUsed || (s.used == s.bUsed && s.total < s.bTotal)) s.saveBest();
  s.restoreBest();
  s.print();
  fprintf(stderr, "iter=%lld rotas=%d dist=%lld t=%.2f | ops: 2opt*=%lld move=%lld cross=%lld intra2=%lld intraOr=%lld intraSw=%lld swap*=%lld chain3=%lld concat=%lld elim=%lld\n",
      it + it2, s.bUsed, s.bTotal, elapsed(),
      s.stat2opt, s.statMove, s.statCross, s.statIntra2, s.statIntraOr, s.statIntraSw, s.statSwStar, s.statChain3, s.statConcat, s.statElim);
  return 0;
}
