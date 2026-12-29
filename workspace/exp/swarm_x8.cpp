// swarm_x8.cpp: Large-scale VRPTW solver extending neon_solver.cpp
// Focus (Worker 8): Advanced Local Search on neon_solver's linked lists:
//  1. SWAP* (Vidal 2022) adapted for VRPTW with versioned per-(customer, route)
//     top-3 TW-feasible + top-2 relaxed insertion cache (monotonicity-safe,
//     half-sqrt sequential scan, exact triangle-bound + net-gain sorting pruning).
//  2. Granular intra-route Or-opt (len 1..3, forward & reversed) + inter-route
//     Or-opt with len-2 reversal.
//  3. Granular intra-route 3-opt (all 4 pure reconnections: block swap without
//     reversal + 3 reversal variants) via unified L1-cached subsequence verifier
//     and linked-list reconnector with route-version memoization.
//  4. Layered active-queue VND integrating granular inter-route operators,
//     full route-level intra polish (2-opt + Or-opt + 3-opt), and SWAP* with
//     incremental dirty-route tracking, plus lightweight post-record polish.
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
static double elapsed() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - T0).count();
}

struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed)
      : s(seed * 0x9E3779B97F4A7C15ULL + 0x2545F4914F6CDD1DULL) {
    for (int i = 0; i < 8; i++) next();
  }
  inline uint64_t next() {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return s;
  }
  inline int below(int n) { return (int)(((next() >> 32) * (uint64_t)n) >> 32); }
  inline double real() { return (next() >> 11) * (1.0 / 9007199254740992.0); }
};

struct Node {
  float x, y;
  int e, l, s, q;
};

struct Dyn {
  int nx, pv, rt, E, L, dn;
};

struct Rt {
  int load, cnt;
};

struct Nbr {
  uint16_t id, d;
};

static constexpr int INF_COST = 1000000000;
static constexpr uint32_t CACHE_BITS = 16;
static constexpr uint32_t CACHE_SIZE = 1u << CACHE_BITS;
static constexpr uint32_t CACHE_MASK = CACHE_SIZE - 1u;

struct InsSlot {
  int pos;
  int cost;
};

struct BestIns {
  uint32_t ver;
  int u;
  int r;
  InsSlot top[3];    // Top-3 currently TW-feasible insertions in route r
  InsSlot relax[2];  // Top-2 statically-compatible cheaper insertions (TW-relaxed)
};

struct SwapCand {
  int c, pv, nu, rem, minIns, lbNet;
  BestIns ins;
};

struct Params {
  double cbar = 10, lmax = 10, blink = 0.01, split = 0.75, beta = 0.1;
  double fleet = 0.52, aseed = 0.55;
  int knn = 80, dirk = 36, gran = 50, elen = 6, lsk = 8, seg = 3;
  double fcbar = 12, fblink = 0.005, flmax = 28;
  double wr = 4, wq = 4, wfar = 2, wclose = 1, we = 2, wl = 2, ww = 2;
};

struct Solver {
  int n = 0, Q = 0, H = 0, K = 0, Kd = 0;
  int minQ = INT32_MAX;
  long long sumQ = 0;
  Params P;
  Rng rng;

  vector<Node> N;
  vector<Dyn> D;
  vector<Rt> R;
  vector<int> orig;

  vector<Nbr> nbr;      // undirected spatio-temporal neighbors (n+1) * K
  vector<Nbr> predNbr;  // statically feasible predecessors u -> c, (n+1) * Kd
  vector<Nbr> succNbr;  // statically feasible successors c -> v, (n+1) * Kd
  vector<int> predCnt, succCnt;

  // Compact active/free route pools
  vector<int> freeR, fpos;
  vector<int> activeR, apos;
  int nextRouteId = 0;

  vector<int> absent;
  long long total = 0;
  int used = 0, maxRoutes = 0;

  // Journal for O(touched) rollback
  vector<uint32_t> stamp, rstamp, ruined;
  uint32_t epoch = 1;
  vector<std::pair<int, Dyn>> jn;
  vector<std::pair<int, Rt>> jr;
  vector<std::pair<int, int>> jf;  // (2, r) new id | (1, r) freeAdd | (-p-1, r) freeDel
  vector<std::pair<int, int>> ja;  // (1, r) activeAdd | (-p-1, r) activeDel
  long long oTotal = 0;
  int oUsed = 0;

  // Dirty tracking for O(modified) saveBest / restoreBest
  vector<char> dirtyFlag;
  vector<int> dirty;
  vector<Dyn> bD;
  vector<Rt> bR;
  vector<int> bFree, bActive;
  int bNextRouteId = 0;
  long long bTotal = 0;
  int bUsed = 0;

  // Route versioning & SWAP* insertion cache
  uint32_t globalRouteVer = 1;
  vector<uint32_t> routeVer;
  vector<uint32_t> intraPolishedVer;
  vector<uint32_t> swapCheckedVer;
  vector<BestIns> insCache;

  // Reusable scratch buffers for intra-route 2-opt/Or-opt/3-opt & SWAP*
  vector<int> rtSeq, rtPref, rtSub, rtSubDist;
  vector<int> rtPos;
  vector<uint32_t> rtPosStamp;
  uint32_t rtPosEpoch = 1;

  vector<int> rtMarkCnt, rtAdjList, swapRoutes;
  vector<uint32_t> rtMarkStamp;
  uint32_t rtMarkEpoch = 1;
  vector<SwapCand> ssU, ssV;

  // Blink state
  int blinkLeft = 0;
  double blinkDen = 1;

  // Fleet-phase state
  bool fleetMode = false;
  bool capTight = false;
  const vector<long long>* absW = nullptr;

  // Reusable scratch buffers
  vector<int> order, cand, still, outBuf, vndQ;
  vector<char> inVndQ;
  vector<std::pair<double, int>> keys;

  explicit Solver(Params p, uint64_t seed) : P(p), rng(seed) {}

  inline int S(int r) const { return n + 1 + 2 * r; }
  inline int T(int r) const { return n + 2 + 2 * r; }
  inline bool isCust(int i) const { return i >= 1 && i <= n; }

  // Exact EUC_2D rounding matching harness/verify.py
  inline int dist(int a, int b) const {
    double dx = (double)N[a].x - (double)N[b].x;
    double dy = (double)N[a].y - (double)N[b].y;
    return (int)(std::sqrt(dx * dx + dy * dy) + 0.5);
  }

  // Exact L_inf lower bound (zero sqrt): always <= dist(a, b)
  inline int lbDist(int a, int b) const {
    double dx = std::abs((double)N[a].x - (double)N[b].x);
    double dy = std::abs((double)N[a].y - (double)N[b].y);
    return (int)(dx > dy ? dx : dy);
  }

  static uint64_t hilbert(uint32_t x, uint32_t y) {
    uint64_t d = 0;
    for (uint32_t s = 1u << 15; s; s >>= 1) {
      uint32_t rx = (x & s) > 0, ry = (y & s) > 0;
      d += (uint64_t)s * s * ((3 * rx) ^ ry);
      if (!ry) {
        if (rx) x = s - 1 - x, y = s - 1 - y;
        std::swap(x, y);
      }
    }
    return d;
  }

  void load(const char* path) {
    std::ifstream in(path);
    if (!in) {
      fprintf(stderr, "erro: nao abriu %s\n", path);
      exit(2);
    }
    std::string line, sec;
    int dim = 0;
    vector<Node> raw;
    while (std::getline(in, line)) {
      std::istringstream is(line);
      std::string tok;
      if (!(is >> tok)) continue;
      if (tok == "DIMENSION" || tok == "CAPACITY") {
        std::string c;
        int v;
        is >> c >> v;
        if (tok == "DIMENSION")
          dim = v, raw.assign(v, Node{0, 0, 0, 0, 0, 0});
        else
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
      if (sec == "NODE_COORD_SECTION")
        is >> raw[i].x >> raw[i].y;
      else if (sec == "DEMAND_SECTION")
        is >> raw[i].q;
      else if (sec == "SERVICE_TIME_SECTION")
        is >> raw[i].s;
      else if (sec == "TIME_WINDOW_SECTION")
        is >> raw[i].e >> raw[i].l;
    }
    n = dim - 1;
    H = raw[0].l;
    vector<std::pair<uint64_t, int>> ord;
    ord.reserve(n);
    for (int i = 1; i <= n; i++) {
      uint32_t hx = raw[i].x < 0 ? 0u : (uint32_t)(raw[i].x * 32.0f);
      uint32_t hy = raw[i].y < 0 ? 0u : (uint32_t)(raw[i].y * 32.0f);
      ord.push_back({hilbert(hx, hy), i});
    }
    std::sort(ord.begin(), ord.end());
    orig.assign(n + 1, 0);
    N.assign(3 * n + 1, raw[0]);
    N[0] = raw[0];
    N[0].s = 0;
    sumQ = 0;
    minQ = INT32_MAX;
    for (int k = 0; k < n; k++) {
      orig[k + 1] = ord[k].second;
      N[k + 1] = raw[ord[k].second];
      sumQ += N[k + 1].q;
      if (N[k + 1].q > 0 && N[k + 1].q < minQ) minQ = N[k + 1].q;
    }
    if (minQ == INT32_MAX) minQ = 1;
    for (int i = n + 1; i <= 3 * n; i++)
      N[i] = Node{raw[0].x, raw[0].y, raw[0].e, H, 0, 0};
  }

  void buildNeighbors() {
    K = std::min(P.knn, n);
    Kd = std::min(P.dirk, std::max(1, n - 1));
    nbr.assign((size_t)(n + 1) * K, Nbr{0, 0});
    predNbr.assign((size_t)(n + 1) * Kd, Nbr{0, 0});
    succNbr.assign((size_t)(n + 1) * Kd, Nbr{0, 0});
    predCnt.assign(n + 1, 0);
    succCnt.assign(n + 1, 0);

    struct Entry {
      float score;
      uint16_t id, d;
    };
    vector<Entry> tmp(n), tmpSucc, tmpPred;
    tmpSucc.reserve(n);
    tmpPred.reserve(n);
    auto cmp = [](const Entry& x, const Entry& y) { return x.score < y.score; };

    for (int a = 1; a <= n; a++) {
      const Node& A = N[a];
      tmpSucc.clear();
      tmpPred.clear();
      for (int b = 1; b <= n; b++) {
        if (a == b) {
          tmp[b - 1] = {-1.f, (uint16_t)a, 0};
          continue;
        }
        const Node& B = N[b];
        int d = dist(a, b);
        int w1 = std::max(0, B.e - A.s - d - A.l);
        int l1 = std::max(0, A.e + A.s + d - B.l);
        int w2 = std::max(0, A.e - B.s - d - B.l);
        int l2 = std::max(0, B.e + B.s + d - A.l);
        float p1 = d + 0.2f * w1 + 1.5f * l1;
        float p2 = d + 0.2f * w2 + 1.5f * l2;
        tmp[b - 1] = {std::min(p1, p2), (uint16_t)b, (uint16_t)d};
        if (l1 == 0 && A.q + B.q <= Q)
          tmpSucc.push_back({d + 0.2f * w1, (uint16_t)b, (uint16_t)d});
        if (l2 == 0 && A.q + B.q <= Q)
          tmpPred.push_back({d + 0.2f * w2, (uint16_t)b, (uint16_t)d});
      }
      std::nth_element(tmp.begin(), tmp.begin() + K - 1, tmp.end(), cmp);
      std::sort(tmp.begin(), tmp.begin() + K, cmp);
      Nbr* nb = &nbr[(size_t)a * K];
      for (int k = 0; k < K; k++) nb[k] = Nbr{tmp[k].id, tmp[k].d};

      int sc = std::min(Kd, (int)tmpSucc.size());
      if (sc > 0) {
        if ((int)tmpSucc.size() > sc)
          std::nth_element(tmpSucc.begin(), tmpSucc.begin() + sc - 1, tmpSucc.end(), cmp);
        std::sort(tmpSucc.begin(), tmpSucc.begin() + sc, cmp);
        Nbr* sn = &succNbr[(size_t)a * Kd];
        for (int k = 0; k < sc; k++) sn[k] = Nbr{tmpSucc[k].id, tmpSucc[k].d};
      }
      succCnt[a] = sc;

      int pc = std::min(Kd, (int)tmpPred.size());
      if (pc > 0) {
        if ((int)tmpPred.size() > pc)
          std::nth_element(tmpPred.begin(), tmpPred.begin() + pc - 1, tmpPred.end(), cmp);
        std::sort(tmpPred.begin(), tmpPred.begin() + pc, cmp);
        Nbr* pn = &predNbr[(size_t)a * Kd];
        for (int k = 0; k < pc; k++) pn[k] = Nbr{tmpPred[k].id, tmpPred[k].d};
      }
      predCnt[a] = pc;
    }
  }

  void init() {
    D.assign(3 * n + 1, Dyn{0, 0, -1, 0, H, 0});
    R.assign(n, Rt{0, 0});
    stamp.assign(3 * n + 1, 0);
    rstamp.assign(n, 0);
    ruined.assign(n, 0);
    dirtyFlag.assign(3 * n + 1, 0);
    inVndQ.assign(n + 1, 0);

    globalRouteVer = 1;
    routeVer.assign(n, 1);
    intraPolishedVer.assign(n, 0);
    swapCheckedVer.assign(n, 0);
    insCache.assign(CACHE_SIZE, BestIns{0, -1, -1, {{-1, INF_COST}, {-1, INF_COST}, {-1, INF_COST}},
                                        {{-1, INF_COST}, {-1, INF_COST}}});
    rtPos.assign(3 * n + 1, 0);
    rtPosStamp.assign(3 * n + 1, 0);
    rtPosEpoch = 1;
    rtMarkCnt.assign(n, 0);
    rtMarkStamp.assign(n, 0);
    rtMarkEpoch = 1;

    for (int r = 0; r < n; r++) {
      D[S(r)] = Dyn{T(r), -1, r, N[0].e, H, 0};
      D[T(r)] = Dyn{-1, S(r), r, N[0].e, H, 0};
    }
    freeR.clear();
    fpos.assign(n, -1);
    activeR.clear();
    apos.assign(n, -1);
    nextRouteId = 0;
    maxRoutes = n;
    used = 0;
    total = 0;
    absent.clear();
    for (int c = 1; c <= n; c++) absent.push_back(c);
    bD = D;
    bR = R;
    bFree = freeR;
    bActive = activeR;
    bNextRouteId = nextRouteId;
    bTotal = 0;
    bUsed = 0;
    setPhase(P.blink, P.cbar, P.lmax);
  }

  void setPhase(double blink, double cbar, double lmax) {
    P.blink = blink;
    P.cbar = cbar;
    P.lmax = lmax;
    blinkDen = blink > 0 ? 1.0 / std::log(1.0 - blink) : 0;
    newBlink();
  }
  inline void newBlink() {
    blinkLeft = P.blink > 0 ? (int)(std::log(rng.real() + 1e-300) * blinkDen) : (1 << 30);
  }

  inline int peekFreeRoute() const {
    return !freeR.empty() ? freeR.back() : nextRouteId;
  }

  inline void bumpRoute(int r) {
    if (++globalRouteVer == 0) {
      globalRouteVer = 1;
      std::fill(routeVer.begin(), routeVer.end(), 1);
      std::fill(intraPolishedVer.begin(), intraPolishedVer.end(), 0);
      std::fill(swapCheckedVer.begin(), swapCheckedVer.end(), 0);
      for (auto& e : insCache) e.ver = 0;
    }
    routeVer[r] = globalRouteVer;
  }

  inline void touch(int i) {
    if (stamp[i] == epoch) return;
    stamp[i] = epoch;
    jn.push_back({i, D[i]});
  }
  inline void touchR(int r) {
    bumpRoute(r);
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

  inline void freeAdd(int r) {
    fpos[r] = (int)freeR.size();
    freeR.push_back(r);
    jf.push_back({1, r});
  }
  inline void freeDel(int r) {
    int p = fpos[r], top = freeR.back();
    freeR[p] = top;
    fpos[top] = p;
    freeR.pop_back();
    fpos[r] = -1;
    jf.push_back({-p - 1, r});
  }
  inline void activeAdd(int r) {
    apos[r] = (int)activeR.size();
    activeR.push_back(r);
    ja.push_back({1, r});
  }
  inline void activeDel(int r) {
    int p = apos[r], top = activeR.back();
    activeR[p] = top;
    apos[top] = p;
    activeR.pop_back();
    apos[r] = -1;
    ja.push_back({-p - 1, r});
  }

  void insertAfter(int c, int a) {
    int b = D[a].nx, r = D[a].rt;
    touch(a);
    touch(b);
    touch(c);
    touchR(r);
    if (R[r].cnt == 0) {
      if (fpos[r] >= 0) {
        freeDel(r);
      } else {
        nextRouteId++;
        jf.push_back({2, r});
      }
      activeAdd(r);
      used++;
    }
    int ac = dist(a, c), cb = dist(c, b);
    total += ac + cb - D[a].dn;
    D[a].nx = c;
    D[b].pv = c;
    D[c].pv = a;
    D[c].nx = b;
    D[c].rt = r;
    D[c].dn = cb;
    D[a].dn = ac;
    D[c].E = std::max(D[a].E + N[a].s + ac, N[c].e);
    D[c].L = std::min(N[c].l, D[b].L - cb - N[c].s);
    R[r].cnt++;
    R[r].load += N[c].q;
    fwd(c);
    bwd(c);
  }

  void remove(int c) {
    int a = D[c].pv, b = D[c].nx, r = D[c].rt;
    touch(a);
    touch(b);
    touch(c);
    touchR(r);
    int ab = dist(a, b);
    total += ab - D[a].dn - D[c].dn;
    D[a].nx = b;
    D[b].pv = a;
    D[a].dn = ab;
    D[c].rt = -1;
    R[r].cnt--;
    R[r].load -= N[c].q;
    if (R[r].cnt == 0) {
      used--;
      activeDel(r);
      freeAdd(r);
    }
    fwd(a);
    bwd(b);
  }

  void begin() {
    ++epoch;
    jn.clear();
    jr.clear();
    jf.clear();
    ja.clear();
    oTotal = total;
    oUsed = used;
  }

  void commit() {
    for (auto& [i, d] : jn)
      if (!dirtyFlag[i]) dirtyFlag[i] = 1, dirty.push_back(i);
    for (auto& [r, v] : jr) {
      int i = S(r);
      if (!dirtyFlag[i]) dirtyFlag[i] = 1, dirty.push_back(i);
    }
  }

  void rollback() {
    for (auto& [i, d] : jn) D[i] = d;
    for (auto& [r, v] : jr) {
      R[r] = v;
      bumpRoute(r);
    }
    for (int k = (int)jf.size() - 1; k >= 0; k--) {
      auto [op, r] = jf[k];
      if (op == 2) {
        nextRouteId--;
      } else if (op == 1) {
        fpos[r] = -1;
        freeR.pop_back();
      } else {
        int p = -op - 1;
        if (p == (int)freeR.size()) {
          freeR.push_back(r);
        } else {
          int moved = freeR[p];
          fpos[moved] = (int)freeR.size();
          freeR.push_back(moved);
          freeR[p] = r;
        }
        fpos[r] = p;
      }
    }
    for (int k = (int)ja.size() - 1; k >= 0; k--) {
      auto [op, r] = ja[k];
      if (op == 1) {
        apos[r] = -1;
        activeR.pop_back();
      } else {
        int p = -op - 1;
        if (p == (int)activeR.size()) {
          activeR.push_back(r);
        } else {
          int moved = activeR[p];
          apos[moved] = (int)activeR.size();
          activeR.push_back(moved);
          activeR[p] = r;
        }
        apos[r] = p;
      }
    }
    total = oTotal;
    used = oUsed;
  }

  void saveBest() {
    for (int i : dirty) {
      bD[i] = D[i];
      if (i > n && ((i - n - 1) & 1) == 0)
        bR[(i - n - 1) / 2] = R[(i - n - 1) / 2];
      dirtyFlag[i] = 0;
    }
    dirty.clear();
    bFree = freeR;
    bActive = activeR;
    bNextRouteId = nextRouteId;
    bTotal = total;
    bUsed = used;
  }

  void restoreBest() {
    for (int i : dirty) {
      D[i] = bD[i];
      if (i > n && ((i - n - 1) & 1) == 0) {
        int r = (i - n - 1) / 2;
        R[r] = bR[r];
        bumpRoute(r);
      }
      dirtyFlag[i] = 0;
    }
    dirty.clear();
    for (int r : freeR) fpos[r] = -1;
    freeR = bFree;
    for (int i = 0; i < (int)freeR.size(); i++) fpos[freeR[i]] = i;
    for (int r : activeR) apos[r] = -1;
    activeR = bActive;
    for (int i = 0; i < (int)activeR.size(); i++) apos[activeR[i]] = i;
    nextRouteId = bNextRouteId;
    total = bTotal;
    used = bUsed;
  }

  // ---- Fast Insertion with Precomputed Distances & Gentle Best-Fit Packing ----
  int bestAfter = -1;
  int bestScore = INT32_MAX;

  inline int packAdj(int r, int q) const {
    if (!capTight) return 0;
    int rem = Q - (R[r].load + q);
    if (rem >= minQ) return 0;
    return rem - (minQ >> 1);
  }

  inline void considerKnownAfter(int a, int c, int ac) {
    const Dyn& A = D[a];
    const Node& C = N[c];
    int tc = std::max(A.E + N[a].s + ac, C.e);
    if (tc > C.l) return;
    int b = A.nx;
    if (tc + C.s > D[b].L) return;
    int cb = dist(c, b);
    if (std::max(tc + C.s + cb, N[b].e) > D[b].L) return;
    int sc = ac + cb - A.dn + packAdj(A.rt, C.q);
    if (sc >= bestScore) return;
    if (blinkLeft-- == 0) {
      newBlink();
      return;
    }
    bestScore = sc;
    bestAfter = a;
  }

  inline void considerKnownBefore(int b, int c, int cb) {
    const Node& C = N[c];
    if (C.e + C.s + cb > D[b].L) return;
    int a = D[b].pv;
    const Dyn& A = D[a];
    if (A.E + N[a].s > C.l) return;
    int ac = dist(a, c);
    int tc = std::max(A.E + N[a].s + ac, C.e);
    if (tc > C.l) return;
    if (std::max(tc + C.s + cb, N[b].e) > D[b].L) return;
    int sc = ac + cb - A.dn + packAdj(A.rt, C.q);
    if (sc >= bestScore) return;
    if (blinkLeft-- == 0) {
      newBlink();
      return;
    }
    bestScore = sc;
    bestAfter = a;
  }

  inline void considerGeneric(int a, int c, int r) {
    const Dyn& A = D[a];
    int b = A.nx;
    const Node& C = N[c];
    if (A.E + N[a].s > C.l || D[b].L < C.e + C.s) return;
    int ac = dist(a, c);
    int tc = std::max(A.E + N[a].s + ac, C.e);
    if (tc > C.l) return;
    int cb = dist(c, b);
    if (std::max(tc + C.s + cb, N[b].e) > D[b].L) return;
    int sc = ac + cb - A.dn + packAdj(r, C.q);
    if (sc >= bestScore) return;
    if (blinkLeft-- == 0) {
      newBlink();
      return;
    }
    bestScore = sc;
    bestAfter = a;
  }

  bool findInsertion(int c, bool fastOnly = false, int forbidRoute = -1) {
    bestScore = INT32_MAX;
    bestAfter = -1;
    int q = N[c].q;

    // 1. Directed feasible predecessors u -> c (insert AFTER u)
    int pc = predCnt[c];
    const Nbr* pn = &predNbr[(size_t)c * Kd];
    for (int k = 0; k < pc; k++) {
      int u = pn[k].id, r = D[u].rt;
      if (r < 0 || r == forbidRoute || R[r].load + q > Q) continue;
      considerKnownAfter(u, c, pn[k].d);
    }

    // 2. Directed feasible successors c -> v (insert BEFORE v)
    int sc = succCnt[c];
    const Nbr* sn = &succNbr[(size_t)c * Kd];
    for (int k = 0; k < sc; k++) {
      int v = sn[k].id, r = D[v].rt;
      if (r < 0 || r == forbidRoute || R[r].load + q > Q) continue;
      considerKnownBefore(v, c, sn[k].d);
    }

    if (bestAfter >= 0 || fastOnly) return bestAfter >= 0;

    // 3. Fallback to spatio-temporal neighbor list
    const Nbr* nb = &nbr[(size_t)c * K];
    int lim = fleetMode ? K : std::min(P.gran, K);
    for (int k = 1; k < lim; k++) {
      int u = nb[k].id, r = D[u].rt;
      if (r < 0 || r == forbidRoute || R[r].load + q > Q) continue;
      considerKnownBefore(u, c, nb[k].d);
      considerKnownAfter(u, c, nb[k].d);
    }
    if (bestAfter >= 0) return true;

    if (used < maxRoutes) {
      bestAfter = S(peekFreeRoute());
      return true;
    }

    // 4. Compact O(used) active-route scan when uninserted
    bool doScan = fleetMode ? (absent.size() <= 16 || rng.real() < 0.15)
                            : (rng.real() < 0.08);
    if (doScan) {
      for (int r : activeR) {
        if (r == forbidRoute || R[r].load + q > Q) continue;
        for (int a = S(r); a != T(r); a = D[a].nx) considerGeneric(a, c, r);
      }
    }
    return bestAfter >= 0;
  }

  // ---- Local Search Operators ----
  inline int prefLoad(int a) const {
    int w = 0;
    while (isCust(a)) {
      w += N[a].q;
      a = D[a].pv;
    }
    return w;
  }

  inline bool checkChain(int from, const int* seg, int len, int to) const {
    int t = D[from].E, p = from;
    for (int k = 0; k < len; k++) {
      int c = seg[k];
      t = std::max(t + N[p].s + dist(p, c), N[c].e);
      if (t > N[c].l) return false;
      p = c;
    }
    return std::max(t + N[p].s + dist(p, to), N[to].e) <= D[to].L;
  }

  // 2-opt* creating arc (a, d); accepts route merge even if delta >= 0!
  bool try2optStar(int a, int d, int adKnown = -1) {
    int r1 = D[a].rt, r2 = D[d].rt;
    if (r1 == r2 || r1 < 0 || r2 < 0) return false;
    int b = D[a].nx, c = D[d].pv;
    int t1 = T(r1), t2 = T(r2);
    bool e1 = (b == t1);
    bool dropR2 = (e1 && c == S(r2));
    if (a == S(r1) && c == S(r2)) return false;

    int ad = adKnown >= 0 ? adKnown : dist(a, d);
    if (std::max(D[a].E + N[a].s + ad, N[d].e) > D[d].L) return false;
    int cb = dropR2 ? 0 : dist(c, b);
    int delta = ad + cb - D[a].dn - D[c].dn;
    if (!dropR2 && delta >= 0) return false;
    if (!dropR2 && std::max(D[c].E + N[c].s + cb, N[b].e) > D[b].L) return false;

    int p1 = prefLoad(a), p2 = prefLoad(c);
    int s1 = R[r1].load - p1, s2 = R[r2].load - p2;
    if (p1 + s2 > Q || p2 + s1 > Q) return false;

    int l1 = D[t1].pv, l2 = D[t2].pv;
    touch(a);
    touch(c);
    touch(t1);
    touch(t2);
    touchR(r1);
    touchR(r2);
    int m1 = 0, m2 = 0;
    for (int v = d; v != t2; v = D[v].nx) {
      touch(v);
      D[v].rt = r1;
      m2++;
    }
    if (!e1) {
      for (int v = b; v != t1; v = D[v].nx) {
        touch(v);
        D[v].rt = r2;
        m1++;
      }
    }
    D[a].nx = d;
    D[d].pv = a;
    D[a].dn = ad;
    D[l2].nx = t1;
    D[t1].pv = l2;
    if (!e1) {
      D[c].nx = b;
      D[b].pv = c;
      D[c].dn = cb;
      D[l1].nx = t2;
      D[t2].pv = l1;
    } else {
      D[c].nx = t2;
      D[t2].pv = c;
      D[c].dn = cb;
    }
    total += delta;
    R[r1].cnt += m2 - m1;
    R[r1].load = p1 + s2;
    R[r2].cnt += m1 - m2;
    R[r2].load = p2 + s1;

    fwd(a);
    int t1E = std::max(D[l2].E + N[l2].s + D[l2].dn, N[t1].e);
    if (D[t1].E != t1E) {
      touch(t1);
      D[t1].E = t1E;
    }
    fwd(c);
    int last2 = D[t2].pv;
    int t2E = std::max(D[last2].E + N[last2].s + D[last2].dn, N[t2].e);
    if (D[t2].E != t2E) {
      touch(t2);
      D[t2].E = t2E;
    }
    bwd(d);
    bwd(e1 ? t2 : b);

    if (R[r2].cnt == 0) {
      used--;
      activeDel(r2);
      freeAdd(r2);
    }
    return true;
  }

  // Inter-route Or-opt 1..P.seg (forward + reversed len-2); accepts route-eliminating moves!
  bool tryMove(int u, int w, int wuKnown = -1) {
    int r = D[w].rt, ru = D[u].rt;
    if (r < 0 || ru < 0 || r == ru) return false;
    int x = D[w].nx, p = D[u].pv;
    int wu = wuKnown >= 0 ? wuKnown : dist(w, u);
    int bestLen = 0, bestDelta = 0;
    bool bestDrops = false, bestRev = false;

    int t = std::max(D[w].E + N[w].s + wu, N[u].e);
    int v = u, load = R[r].load;
    if (t <= N[u].l) {
      for (int len = 1; len <= P.seg && isCust(v); len++) {
        load += N[v].q;
        if (load > Q) break;
        int nv = D[v].nx;
        int vx = dist(v, x);
        bool drops = (len == R[ru].cnt);
        int delta = dist(p, nv) - D[p].dn - D[v].dn + wu + vx - D[w].dn;
        bool better = drops ? (!bestDrops || delta < bestDelta)
                            : (!bestDrops && delta < bestDelta);
        if (better && std::max(t + N[v].s + vx, N[x].e) <= D[x].L) {
          bestDelta = delta;
          bestLen = len;
          bestDrops = drops;
          bestRev = false;
        }
        if (!isCust(nv)) break;
        t = std::max(t + N[v].s + D[v].dn, N[nv].e);
        if (t > N[nv].l) break;
        v = nv;
      }
    }

    // Reversed len-2 inter-route Or-opt: w -> v2 -> u -> x (saves when segment runs backwards)
    int v2 = D[u].nx;
    if (isCust(v2) && R[r].load + N[u].q + N[v2].q <= Q) {
      if (D[w].E + N[w].s <= N[v2].l && N[u].e + N[u].s <= D[x].L) {
        int nv2 = D[v2].nx;
        int wv2 = dist(w, v2);
        int tv2 = std::max(D[w].E + N[w].s + wv2, N[v2].e);
        if (tv2 <= N[v2].l) {
          int tu2 = std::max(tv2 + N[v2].s + D[u].dn, N[u].e);
          if (tu2 <= N[u].l) {
            int ux = dist(u, x);
            if (std::max(tu2 + N[u].s + ux, N[x].e) <= D[x].L) {
              bool drops = (2 == R[ru].cnt);
              int delta = dist(p, nv2) - D[p].dn - D[v2].dn + wv2 + ux - D[w].dn;
              bool better = drops ? (!bestDrops || delta < bestDelta)
                                  : (!bestDrops && delta < bestDelta);
              if (better) {
                bestDelta = delta;
                bestLen = 2;
                bestDrops = drops;
                bestRev = true;
              }
            }
          }
        }
      }
    }

    if (!bestLen) return false;
    int seg[8];
    for (int i = 0, z = u; i < bestLen; i++, z = D[z].nx) seg[i] = z;
    for (int i = 0; i < bestLen; i++) remove(seg[i]);
    int after = w;
    if (!bestRev) {
      for (int i = 0; i < bestLen; i++) {
        insertAfter(seg[i], after);
        after = seg[i];
      }
    } else {
      for (int i = bestLen - 1; i >= 0; i--) {
        insertAfter(seg[i], after);
        after = seg[i];
      }
    }
    return true;
  }

  // Fast inter-route 1-1 swap
  bool trySwap11(int u, int v) {
    int r1 = D[u].rt, r2 = D[v].rt;
    if (r1 < 0 || r2 < 0 || r1 == r2) return false;
    int qu = N[u].q, qv = N[v].q;
    if (R[r1].load - qu + qv > Q || R[r2].load - qv + qu > Q) return false;

    int pu = D[u].pv, nu = D[u].nx;
    int pv = D[v].pv, nv = D[v].nx;
    if (D[pu].E + N[pu].s > N[v].l || D[nu].L < N[v].e + N[v].s) return false;
    if (D[pv].E + N[pv].s > N[u].l || D[nv].L < N[u].e + N[u].s) return false;

    int d1 = dist(pu, v), d2 = dist(v, nu);
    int d3 = dist(pv, u), d4 = dist(u, nv);
    int delta = d1 + d2 + d3 + d4 - D[pu].dn - D[u].dn - D[pv].dn - D[v].dn;
    if (delta >= 0) return false;

    int tv = std::max(D[pu].E + N[pu].s + d1, N[v].e);
    if (tv > N[v].l || std::max(tv + N[v].s + d2, N[nu].e) > D[nu].L) return false;
    int tu = std::max(D[pv].E + N[pv].s + d3, N[u].e);
    if (tu > N[u].l || std::max(tu + N[u].s + d4, N[nv].e) > D[nv].L) return false;

    remove(u);
    remove(v);
    insertAfter(v, pu);
    insertAfter(u, pv);
    return true;
  }

  // Inter-route CROSS-exchange (1..2 x 1..2)
  bool tryCross(int u, int v, int uvKnown = -1) {
    int r1 = D[u].rt, r2 = D[v].rt;
    if (r1 < 0 || r2 < 0 || r1 == r2) return false;
    int x = D[u].nx;
    if (!isCust(x)) return false;
    int pv = D[v].pv;
    int uv = uvKnown >= 0 ? uvKnown : dist(u, v);
    int pvx = dist(pv, x);
    if (uv + pvx - D[u].dn - D[pv].dn >= std::max(D[u].dn, D[pv].dn)) return false;

    int A[2], B[2], na = 0, nb = 0;
    for (int z = x; na < 2 && isCust(z); z = D[z].nx) A[na++] = z;
    for (int z = v; nb < 2 && isCust(z); z = D[z].nx) B[nb++] = z;

    int best = 0, bi = 0, bj = 0, qa = 0;
    for (int i = 1; i <= na; i++) {
      int al = A[i - 1], an = D[al].nx;
      qa += N[al].q;
      int qb = 0;
      for (int j = 1; j <= nb; j++) {
        int bl = B[j - 1], bn = D[bl].nx;
        qb += N[bl].q;
        if (i == 1 && j == 1) continue;
        int delta = uv + dist(bl, an) + pvx + dist(al, bn) -
                    D[u].dn - D[al].dn - D[pv].dn - D[bl].dn;
        if (delta >= best) continue;
        if (R[r1].load - qa + qb > Q || R[r2].load - qb + qa > Q) continue;
        if (!checkChain(u, B, j, an) || !checkChain(pv, A, i, bn)) continue;
        best = delta;
        bi = i;
        bj = j;
      }
    }
    if (!bi) return false;
    for (int k = 0; k < bj; k++) remove(B[k]);
    for (int k = 0; k < bi; k++) remove(A[k]);
    for (int k = 0, a = u; k < bj; k++) insertAfter(B[k], a), a = B[k];
    for (int k = 0, a = pv; k < bi; k++) insertAfter(A[k], a), a = A[k];
    return true;
  }

  // Intra-route 2-opt: reverse segment [b .. c]
  bool tryIntra2opt(int a, int c, int acKnown = -1) {
    int r = D[a].rt;
    if (r < 0 || D[c].rt != r || a == c) return false;
    int b = D[a].nx;
    if (!isCust(b) || b == c) return false;
    int d = D[c].nx;
    int ac = acKnown >= 0 ? acKnown : dist(a, c);
    int bd = dist(b, d);
    int delta = ac + bd - D[a].dn - D[c].dn;
    if (delta >= 0) return false;

    int seg[28];
    int len = 0;
    for (int z = b; isCust(z) && len < 26; z = D[z].nx) {
      seg[len++] = z;
      if (z == c) break;
    }
    if (len < 2 || seg[len - 1] != c) return false;

    int t = std::max(D[a].E + N[a].s + ac, N[c].e);
    if (t > N[c].l) return false;
    for (int k = len - 1; k >= 1; k--) {
      int u = seg[k], v = seg[k - 1];
      t = std::max(t + N[u].s + D[v].dn, N[v].e);
      if (t > N[v].l) return false;
    }
    if (std::max(t + N[b].s + bd, N[d].e) > D[d].L) return false;

    int oldDn[28];
    for (int k = 0; k < len - 1; k++) oldDn[k] = D[seg[k]].dn;
    touchR(r);
    touch(a);
    touch(d);
    for (int k = 0; k < len; k++) touch(seg[k]);

    D[a].nx = c;
    D[a].dn = ac;
    D[c].pv = a;
    for (int k = len - 1; k >= 1; k--) {
      int u = seg[k], v = seg[k - 1];
      D[u].nx = v;
      D[v].pv = u;
      D[u].dn = oldDn[k - 1];
    }
    D[b].nx = d;
    D[b].dn = bd;
    D[d].pv = b;
    total += delta;

    int curE = D[a].E, prev = a;
    for (int k = len - 1; k >= 0; k--) {
      int u = seg[k];
      curE = std::max(curE + N[prev].s + D[prev].dn, N[u].e);
      D[u].E = curE;
      prev = u;
    }
    fwd(b);
    int curL = D[d].L;
    for (int k = 0; k < len; k++) {
      int u = seg[k];
      curL = std::min(N[u].l, curL - D[u].dn - N[u].s);
      D[u].L = curL;
    }
    bwd(c);
    return true;
  }

  // Granular intra-route Or-opt (len 1..3 forward, plus len 2 reversed)
  bool tryIntraOrOpt(int u, int w, int wuKnown = -1) {
    int r = D[u].rt;
    if (r < 0 || D[w].rt != r || w == u || D[u].pv == w) return false;
    int p = D[u].pv, y = D[w].nx;
    int wu = wuKnown >= 0 ? wuKnown : dist(w, u);

    int seg[3], segLen = 0;
    for (int z = u; segLen < 3 && isCust(z); z = D[z].nx) {
      if (z == w) break;
      seg[segLen++] = z;
    }
    if (segLen == 0) return false;

    int bestLen = 0, bestDelta = 0;
    bool bestRev = false;
    int dpx[3] = {-1, -1, -1};
    for (int len = 1; len <= segLen; len++) {
      int v = seg[len - 1], x = D[v].nx;
      dpx[len - 1] = dist(p, x);
      int delta = dpx[len - 1] + wu + dist(v, y) - D[p].dn - D[v].dn - D[w].dn;
      if (delta < bestDelta) {
        bestDelta = delta;
        bestLen = len;
        bestRev = false;
      }
    }
    // Check reversed len-2 if available
    if (segLen >= 2) {
      int v = seg[1];
      int delta = dpx[1] + dist(w, v) + dist(u, y) - D[p].dn - D[v].dn - D[w].dn;
      if (delta < bestDelta) {
        bestDelta = delta;
        bestLen = 2;
        bestRev = true;
      }
    }
    if (!bestLen) return false;

    // Determine relative order between segment [u..v] and w
    int v = seg[bestLen - 1], x = D[v].nx;
    bool uBeforeW = false, found = false;
    int zf = x, zb = p;
    for (int step = 0; step < 64; step++) {
      if (zf >= 0) {
        if (zf == w) { uBeforeW = true; found = true; break; }
        zf = D[zf].nx;
      }
      if (zb >= 0) {
        if (zb == w) { uBeforeW = false; found = true; break; }
        zb = D[zb].pv;
      }
      if (zf < 0 && zb < 0) break;
    }
    if (!found) return false;

    // Verify exact TW feasibility (and fallback to len=1 if multi-node failed)
    auto checkCand = [&](int len, bool rev) -> bool {
      int sv = seg[len - 1], sx = D[sv].nx;
      int seq[3];
      for (int i = 0; i < len; i++) seq[i] = rev ? seg[len - 1 - i] : seg[i];
      if (!uBeforeW) {
        // w -> seq[0..len-1] -> y -> ... -> p -> sx
        int t = D[w].E, prev = w;
        for (int i = 0; i < len; i++) {
          int c = seq[i];
          int d = (i == 0 && !rev) ? wu : (i == 0 ? dist(w, c) : (rev ? D[c].dn : D[prev].dn));
          t = std::max(t + N[prev].s + d, N[c].e);
          if (t > N[c].l) return false;
          prev = c;
        }
        int dy = dist(prev, y);
        t = std::max(t + N[prev].s + dy, N[y].e);
        if (t > N[y].l) return false;
        prev = y;
        for (int q = y; q != p;) {
          int nq = D[q].nx;
          t = std::max(t + N[q].s + D[q].dn, N[nq].e);
          if (t > N[nq].l) return false;
          q = nq;
          prev = q;
        }
        return std::max(t + N[prev].s + dpx[len - 1], N[sx].e) <= D[sx].L;
      } else {
        // p -> sx -> ... -> w -> seq[0..len-1] -> y
        int t = std::max(D[p].E + N[p].s + dpx[len - 1], N[sx].e);
        if (t > N[sx].l) return false;
        int prev = sx;
        for (int q = sx; q != w;) {
          int nq = D[q].nx;
          t = std::max(t + N[q].s + D[q].dn, N[nq].e);
          if (t > N[nq].l) return false;
          q = nq;
          prev = q;
        }
        for (int i = 0; i < len; i++) {
          int c = seq[i];
          int d = (i == 0 && !rev) ? wu : (i == 0 ? dist(w, c) : (rev ? D[c].dn : D[prev].dn));
          t = std::max(t + N[prev].s + d, N[c].e);
          if (t > N[c].l) return false;
          prev = c;
        }
        return std::max(t + N[prev].s + dist(prev, y), N[y].e) <= D[y].L;
      }
    };

    if (!checkCand(bestLen, bestRev)) {
      // Fallback: if best was len > 1, still try len == 1 if it also improves
      if (bestLen > 1) {
        int d1 = dpx[0] + wu + dist(u, y) - D[p].dn - D[u].dn - D[w].dn;
        if (d1 < 0 && checkCand(1, false)) {
          bestLen = 1;
          bestRev = false;
        } else {
          return false;
        }
      } else {
        return false;
      }
    }

    int seq[3];
    for (int i = 0; i < bestLen; i++) seq[i] = bestRev ? seg[bestLen - 1 - i] : seg[i];
    for (int i = 0; i < bestLen; i++) remove(seg[i]);
    int after = w;
    for (int i = 0; i < bestLen; i++) {
      insertAfter(seq[i], after);
      after = seq[i];
    }
    return true;
  }

  // ---- Unified Intra-Route Subsequence Verifier & Reconnector (2-opt / Or-opt / 3-opt) ----
  // Replaces strictly-interior nodes between 'a' and 'f' on route 'r' with sub[0..subLen-1]
  // (a permutation of the existing nodes between 'a' and 'f').
  bool tryReconnectSubseq(int r, int a, int f, const int* sub, int subLen, int oldCost) {
    rtSubDist.resize(subLen);
    int newCost = 0;
    int t = D[a].E;
    int prev = a;
    for (int k = 0; k < subLen; k++) {
      int u = sub[k];
      int d;
      if (D[prev].nx == u)
        d = D[prev].dn;
      else if (D[u].nx == prev)
        d = D[u].dn;
      else
        d = dist(prev, u);
      rtSubDist[k] = d;
      newCost += d;
      t = std::max(t + N[prev].s + d, N[u].e);
      if (t > N[u].l) return false;
      prev = u;
    }
    int dLast;
    if (D[prev].nx == f)
      dLast = D[prev].dn;
    else if (D[f].nx == prev)
      dLast = D[f].dn;
    else
      dLast = dist(prev, f);
    newCost += dLast;
    if (newCost >= oldCost) return false;
    if (std::max(t + N[prev].s + dLast, N[f].e) > D[f].L) return false;

    touchR(r);
    touch(a);
    touch(f);
    for (int k = 0; k < subLen; k++) touch(sub[k]);

    prev = a;
    int curE = D[a].E;
    for (int k = 0; k < subLen; k++) {
      int u = sub[k];
      int d = rtSubDist[k];
      D[prev].nx = u;
      D[prev].dn = d;
      D[u].pv = prev;
      curE = std::max(curE + N[prev].s + d, N[u].e);
      D[u].E = curE;
      prev = u;
    }
    D[prev].nx = f;
    D[prev].dn = dLast;
    D[f].pv = prev;
    total += (long long)(newCost - oldCost);
    fwd(prev);

    int curL = D[f].L;
    for (int k = subLen - 1; k >= 0; k--) {
      int u = sub[k];
      curL = std::min(N[u].l, curL - D[u].dn - N[u].s);
      D[u].L = curL;
    }
    bwd(sub[0]);
    return true;
  }

  // Full route-level intra polish: 2-opt (incl. depot) + Or-opt 1..3 (fwd/rev) + granular 3-opt (all 4 cases)
  bool polishRouteIntra(int r, bool do3opt = true) {
    if (R[r].cnt < 2) {
      intraPolishedVer[r] = routeVer[r];
      return false;
    }
    if (intraPolishedVer[r] == routeVer[r]) return false;

    bool anyImproved = false;
    for (int pass = 0; pass < 32; pass++) {
      int m = R[r].cnt;
      if (m < 2) break;
      rtSeq.resize(m + 2);
      rtPref.resize(m + 2);
      if (++rtPosEpoch == 0) {
        std::fill(rtPosStamp.begin(), rtPosStamp.end(), 0);
        rtPosEpoch = 1;
      }
      int idx = 0, acc = 0;
      for (int z = S(r); z != T(r); z = D[z].nx) {
        rtSeq[idx] = z;
        rtPref[idx] = acc;
        rtPos[z] = idx;
        rtPosStamp[z] = rtPosEpoch;
        acc += D[z].dn;
        idx++;
      }
      rtSeq[idx] = T(r);
      rtPref[idx] = acc;
      rtPos[T(r)] = idx;
      rtPosStamp[T(r)] = rtPosEpoch;

      bool improved = false;

      // 1. Granular Intra 2-opt (including depot start i == 0 and adjacent swap j == i+2)
      for (int i = 0; i <= m - 2 && !improved; i++) {
        int a = rtSeq[i], b = rtSeq[i + 1];
        auto try2 = [&](int j, int acKnown) -> bool {
          int c = rtSeq[j], d = rtSeq[j + 1];
          int ac = acKnown >= 0 ? acKnown : dist(a, c);
          if (D[a].E + N[a].s + ac > N[c].l) return false;
          int delta = ac + dist(b, d) - D[a].dn - D[c].dn;
          if (delta >= 0) return false;
          int len = j - i;
          rtSub.resize(len);
          for (int k = 0; k < len; k++) rtSub[k] = rtSeq[j - k];
          return tryReconnectSubseq(r, a, d, rtSub.data(), len, rtPref[j + 1] - rtPref[i]);
        };
        if (try2(i + 2, -1)) { improved = true; break; }
        if (i == 0) {
          int limJ = std::min(m, 14);
          for (int j = 3; j <= limJ; j++) {
            if (try2(j, -1)) { improved = true; break; }
          }
        } else {
          int sc = std::min(20, succCnt[a]);
          const Nbr* sn = &succNbr[(size_t)a * Kd];
          for (int k = 0; k < sc; k++) {
            int c = sn[k].id;
            if (rtPosStamp[c] != rtPosEpoch) continue;
            int j = rtPos[c];
            if (j <= i + 2 || j > m) continue;
            if (try2(j, sn[k].d)) { improved = true; break; }
          }
        }
      }
      if (improved) { anyImproved = true; continue; }

      // 2. Granular Intra Or-opt (len 1..3, forward and reversed) using O(1) rtPos
      auto tryOrAt = [&](int i, int wIdx, int wuKnown) -> bool {
        int p = rtSeq[i - 1], u = rtSeq[i];
        int w = rtSeq[wIdx], y = rtSeq[wIdx + 1];
        int maxLen = std::min(3, m - i + 1);
        for (int len = 1; len <= maxLen; len++) {
          int endIdx = i + len - 1;
          if (wIdx >= i - 1 && wIdx <= endIdx) continue;
          int v = rtSeq[endIdx], x = rtSeq[endIdx + 1];
          int dpx = dist(p, x);
          int wu = wuKnown >= 0 ? wuKnown : dist(w, u);
          int deltaFwd = dpx + wu + dist(v, y) - D[p].dn - D[v].dn - D[w].dn;
          if (deltaFwd < 0) {
            int fromIdx = (wIdx < i - 1) ? wIdx : (i - 1);
            int toIdx = (wIdx < i - 1) ? (endIdx + 1) : (wIdx + 1);
            int subLen = toIdx - fromIdx - 1;
            rtSub.resize(subLen);
            int pos = 0;
            if (wIdx < i - 1) {
              for (int k = i; k <= endIdx; k++) rtSub[pos++] = rtSeq[k];
              for (int k = wIdx + 1; k <= i - 1; k++) rtSub[pos++] = rtSeq[k];
            } else {
              for (int k = endIdx + 1; k <= wIdx; k++) rtSub[pos++] = rtSeq[k];
              for (int k = i; k <= endIdx; k++) rtSub[pos++] = rtSeq[k];
            }
            if (tryReconnectSubseq(r, rtSeq[fromIdx], rtSeq[toIdx], rtSub.data(), subLen,
                                   rtPref[toIdx] - rtPref[fromIdx]))
              return true;
          }
          if (len >= 2) {
            int deltaRev = dpx + dist(w, v) + dist(u, y) - D[p].dn - D[v].dn - D[w].dn;
            if (deltaRev < 0) {
              int fromIdx = (wIdx < i - 1) ? wIdx : (i - 1);
              int toIdx = (wIdx < i - 1) ? (endIdx + 1) : (wIdx + 1);
              int subLen = toIdx - fromIdx - 1;
              rtSub.resize(subLen);
              int pos = 0;
              if (wIdx < i - 1) {
                for (int k = endIdx; k >= i; k--) rtSub[pos++] = rtSeq[k];
                for (int k = wIdx + 1; k <= i - 1; k++) rtSub[pos++] = rtSeq[k];
              } else {
                for (int k = endIdx + 1; k <= wIdx; k++) rtSub[pos++] = rtSeq[k];
                for (int k = endIdx; k >= i; k--) rtSub[pos++] = rtSeq[k];
              }
              if (tryReconnectSubseq(r, rtSeq[fromIdx], rtSeq[toIdx], rtSub.data(), subLen,
                                     rtPref[toIdx] - rtPref[fromIdx]))
                return true;
            }
          }
        }
        return false;
      };

      for (int i = 1; i <= m && !improved; i++) {
        int u = rtSeq[i];
        // Depot start & route end positions
        if (i > 1 && tryOrAt(i, 0, -1)) { improved = true; break; }
        if (i < m && tryOrAt(i, m, -1)) { improved = true; break; }
        // Granular predecessors w -> u
        int pc = std::min(16, predCnt[u]);
        const Nbr* pn = &predNbr[(size_t)u * Kd];
        for (int k = 0; k < pc; k++) {
          int w = pn[k].id;
          if (rtPosStamp[w] != rtPosEpoch) continue;
          int wIdx = rtPos[w];
          if (wIdx <= 0 || wIdx > m) continue;
          if (tryOrAt(i, wIdx, pn[k].d)) { improved = true; break; }
        }
        if (improved) break;
        // Granular successors u -> y (insert after y's predecessor)
        int sc = std::min(12, succCnt[u]);
        const Nbr* sn = &succNbr[(size_t)u * Kd];
        for (int k = 0; k < sc; k++) {
          int y = sn[k].id;
          if (rtPosStamp[y] != rtPosEpoch) continue;
          int wIdx = rtPos[y] - 1;
          if (wIdx <= 0 || wIdx > m) continue;
          if (tryOrAt(i, wIdx, -1)) { improved = true; break; }
        }
      }
      if (improved) { anyImproved = true; continue; }

      // 3. Granular Intra 3-opt (all 4 pure reconnections!)
      if (do3opt && m >= 4) {
        for (int i = 0; i <= m - 3 && !improved; i++) {
          int a = rtSeq[i], b = rtSeq[i + 1];

          // --- Cases 1 & 3: new arc (a, d) ---
          auto tryCases13 = [&](int j, int ad) -> bool {
            int c = rtSeq[j - 1], d = rtSeq[j];
            if (D[a].E + N[a].s + ad > N[d].l) return false;
            int baseRem = D[a].dn + D[c].dn;

            // Helper for Case 1: a -> [d..e] -> [b..c] -> f (NO reversals — prime for VRPTW!)
            auto checkCase1 = [&](int kIdx, int ebKnown) -> bool {
              int e = rtSeq[kIdx], f = rtSeq[kIdx + 1];
              int eb = ebKnown >= 0 ? ebKnown : dist(e, b);
              int delta = ad + eb + dist(c, f) - baseRem - D[e].dn;
              if (delta >= 0) return false;
              int subLen = kIdx - i;
              rtSub.resize(subLen);
              int pos = 0;
              for (int z = j; z <= kIdx; z++) rtSub[pos++] = rtSeq[z];
              for (int z = i + 1; z <= j - 1; z++) rtSub[pos++] = rtSeq[z];
              return tryReconnectSubseq(r, a, f, rtSub.data(), subLen,
                                        rtPref[kIdx + 1] - rtPref[i]);
            };

            // Short block S2 = [d..e] (len 1..5)
            int kShort = std::min(m, j + 4);
            for (int kIdx = j; kIdx <= kShort; kIdx++) {
              if (checkCase1(kIdx, -1)) return true;
            }
            // Arbitrary-length S2 via predNbr[b] (short arc e -> b)
            int pb = std::min(14, predCnt[b]);
            const Nbr* pnb = &predNbr[(size_t)b * Kd];
            for (int t = 0; t < pb; t++) {
              int e = pnb[t].id;
              if (rtPosStamp[e] != rtPosEpoch) continue;
              int kIdx = rtPos[e];
              if (kIdx <= kShort || kIdx > m) continue;
              if (checkCase1(kIdx, pnb[t].d)) return true;
            }

            // Case 3: a -> [d..e] -> [c..b] -> f (reverses S1, requires |S1| >= 2)
            if (j - 1 > i + 1) {
              auto checkCase3 = [&](int kIdx, int ecKnown) -> bool {
                int e = rtSeq[kIdx], f = rtSeq[kIdx + 1];
                int ec = ecKnown >= 0 ? ecKnown : dist(e, c);
                int delta = ad + ec + dist(b, f) - baseRem - D[e].dn;
                if (delta >= 0) return false;
                int subLen = kIdx - i;
                rtSub.resize(subLen);
                int pos = 0;
                for (int z = j; z <= kIdx; z++) rtSub[pos++] = rtSeq[z];
                for (int z = j - 1; z >= i + 1; z--) rtSub[pos++] = rtSeq[z];
                return tryReconnectSubseq(r, a, f, rtSub.data(), subLen,
                                          rtPref[kIdx + 1] - rtPref[i]);
              };
              int kShort3 = std::min(m, j + 3);
              for (int kIdx = j; kIdx <= kShort3; kIdx++) {
                if (checkCase3(kIdx, -1)) return true;
              }
              int pc3 = std::min(10, predCnt[c]);
              const Nbr* pnc = &predNbr[(size_t)c * Kd];
              for (int t = 0; t < pc3; t++) {
                int e = pnc[t].id;
                if (rtPosStamp[e] != rtPosEpoch) continue;
                int kIdx = rtPos[e];
                if (kIdx <= kShort3 || kIdx > m) continue;
                if (checkCase3(kIdx, pnc[t].d)) return true;
              }
            }
            return false;
          };

          if (i == 0) {
            int limJ = std::min(m, 10);
            for (int j = 2; j <= limJ; j++) {
              if (tryCases13(j, dist(a, rtSeq[j]))) { improved = true; break; }
            }
          } else {
            int sc = std::min(16, succCnt[a]);
            const Nbr* sn = &succNbr[(size_t)a * Kd];
            for (int k = 0; k < sc && !improved; k++) {
              int d = sn[k].id;
              if (rtPosStamp[d] != rtPosEpoch) continue;
              int j = rtPos[d];
              if (j < i + 2 || j > m) continue;
              if (tryCases13(j, sn[k].d)) { improved = true; break; }
            }

            // --- Case 4: a -> [e..d] -> [b..c] -> f (reverses S2, requires |S2| >= 2) ---
            int sc4 = std::min(12, succCnt[a]);
            for (int k = 0; k < sc4 && !improved; k++) {
              int e = sn[k].id;
              if (rtPosStamp[e] != rtPosEpoch) continue;
              int kIdx = rtPos[e];
              if (kIdx < i + 3 || kIdx > m) continue;
              int ae = sn[k].d;
              if (D[a].E + N[a].s + ae > N[e].l) continue;
              int f = rtSeq[kIdx + 1];

              auto checkCase4 = [&](int j, int dbKnown) -> bool {
                int c = rtSeq[j - 1], d = rtSeq[j];
                int db = dbKnown >= 0 ? dbKnown : dist(d, b);
                int delta = ae + db + dist(c, f) - D[a].dn - D[c].dn - D[e].dn;
                if (delta >= 0) return false;
                int subLen = kIdx - i;
                rtSub.resize(subLen);
                int pos = 0;
                for (int z = kIdx; z >= j; z--) rtSub[pos++] = rtSeq[z];
                for (int z = i + 1; z <= j - 1; z++) rtSub[pos++] = rtSeq[z];
                return tryReconnectSubseq(r, a, f, rtSub.data(), subLen,
                                          rtPref[kIdx + 1] - rtPref[i]);
              };

              int jLow = std::max(i + 2, kIdx - 3);
              for (int j = jLow; j <= kIdx - 1; j++) {
                if (checkCase4(j, -1)) { improved = true; break; }
              }
              if (improved) break;
              int pb4 = std::min(10, predCnt[b]);
              const Nbr* pnb = &predNbr[(size_t)b * Kd];
              for (int t = 0; t < pb4; t++) {
                int d = pnb[t].id;
                if (rtPosStamp[d] != rtPosEpoch) continue;
                int j = rtPos[d];
                if (j < i + 2 || j >= jLow) continue;
                if (checkCase4(j, pnb[t].d)) { improved = true; break; }
              }
            }

            // --- Case 2: a -> [c..b] -> [e..d] -> f (reverses both S1 and S2) ---
            int sc2 = std::min(10, succCnt[a]);
            for (int k = 0; k < sc2 && !improved; k++) {
              int c = sn[k].id;
              if (rtPosStamp[c] != rtPosEpoch) continue;
              int idxC = rtPos[c];
              if (idxC < i + 2 || idxC > m - 2) continue;
              int ac = sn[k].d;
              if (D[a].E + N[a].s + ac > N[c].l) continue;
              int d = rtSeq[idxC + 1];

              auto checkCase2 = [&](int kIdx, int beKnown) -> bool {
                int e = rtSeq[kIdx], f = rtSeq[kIdx + 1];
                int be = beKnown >= 0 ? beKnown : dist(b, e);
                int delta = ac + be + dist(d, f) - D[a].dn - D[c].dn - D[e].dn;
                if (delta >= 0) return false;
                int subLen = kIdx - i;
                rtSub.resize(subLen);
                int pos = 0;
                for (int z = idxC; z >= i + 1; z--) rtSub[pos++] = rtSeq[z];
                for (int z = kIdx; z >= idxC + 1; z--) rtSub[pos++] = rtSeq[z];
                return tryReconnectSubseq(r, a, f, rtSub.data(), subLen,
                                          rtPref[kIdx + 1] - rtPref[i]);
              };

              int kHi = std::min(m, idxC + 4);
              for (int kIdx = idxC + 2; kIdx <= kHi; kIdx++) {
                if (checkCase2(kIdx, -1)) { improved = true; break; }
              }
              if (improved) break;
              int sb2 = std::min(10, succCnt[b]);
              const Nbr* snb = &succNbr[(size_t)b * Kd];
              for (int t = 0; t < sb2; t++) {
                int e = snb[t].id;
                if (rtPosStamp[e] != rtPosEpoch) continue;
                int kIdx = rtPos[e];
                if (kIdx <= kHi || kIdx > m) continue;
                if (checkCase2(kIdx, snb[t].d)) { improved = true; break; }
              }
            }
          }
        }
      }
      if (improved) {
        anyImproved = true;
      } else {
        break;
      }
    }
    intraPolishedVer[r] = routeVer[r];
    return anyImproved;
  }

  // ---- SWAP* (Vidal 2022) for VRPTW with Versioned Per-(Customer, Route) Insertion Cache ----
  inline uint32_t insHash(int u, int r) const {
    uint64_t h = (uint64_t)(uint32_t)u * 2654435761ULL ^ (uint64_t)(uint32_t)r * 2246822519ULL;
    h ^= h >> 16;
    return (uint32_t)(h & CACHE_MASK);
  }

  void computeBestIns(int u, int r, BestIns& e) const {
    e.u = u;
    e.r = r;
    e.ver = routeVer[r];
    e.top[0] = e.top[1] = e.top[2] = InsSlot{-1, INF_COST};
    e.relax[0] = e.relax[1] = InsSlot{-1, INF_COST};

    const Node& U = N[u];
    const int ue = U.e, ul = U.l, us = U.s;
    const int sNode = S(r), tNode = T(r);
    const int dDepot = dist(sNode, u);

    int dA = dDepot;
    for (int a = sNode; a != tNode;) {
      const Dyn& A = D[a];
      int b = A.nx;
      int dB = -1;

      if (N[a].e + N[a].s <= ul && ue + us <= N[b].l) {
        int cutoff = e.top[2].cost;
        bool skip = false;
        if (cutoff < INF_COST) {
          int la = (dA >= 0) ? dA : lbDist(a, u);
          int lb = (b == tNode) ? dDepot : lbDist(u, b);
          if (la + lb - A.dn >= cutoff) skip = true;
        }
        if (!skip) {
          if (dA < 0) dA = dist(a, u);
          if (N[a].e + N[a].s + dA <= ul) {
            dB = (b == tNode) ? dDepot : dist(u, b);
            if (ue + us + dB <= N[b].l) {
              int cost = dA + dB - A.dn;
              bool feas = false;
              if (A.E + N[a].s + dA <= ul && ue + us + dB <= D[b].L) {
                int tu = std::max(A.E + N[a].s + dA, ue);
                if (tu <= ul && std::max(tu + us + dB, N[b].e) <= D[b].L) feas = true;
              }
              if (feas) {
                if (cost < e.top[2].cost) {
                  if (cost < e.top[0].cost) {
                    e.top[2] = e.top[1];
                    e.top[1] = e.top[0];
                    e.top[0] = InsSlot{a, cost};
                  } else if (cost < e.top[1].cost) {
                    e.top[2] = e.top[1];
                    e.top[1] = InsSlot{a, cost};
                  } else {
                    e.top[2] = InsSlot{a, cost};
                  }
                }
              } else if (cost < e.top[2].cost && cost < e.relax[1].cost) {
                if (cost < e.relax[0].cost) {
                  e.relax[1] = e.relax[0];
                  e.relax[0] = InsSlot{a, cost};
                } else {
                  e.relax[1] = InsSlot{a, cost};
                }
              }
            }
          }
        }
      }
      a = b;
      dA = dB;
    }
  }

  inline const BestIns& getBestIns(int u, int r) {
    BestIns& e = insCache[insHash(u, r)];
    if (e.u == u && e.r == r && e.ver == routeVer[r]) return e;
    computeBestIns(u, r, e);
    return e;
  }

  // Exact O(|r|) TW feasibility check for route r with remNode removed and insNode inserted after afterNode
  bool checkRouteSwapStarTW(int r, int remNode, int insNode, int afterNode) const {
    int prev = S(r);
    int t = D[prev].E;
    if (afterNode == prev) {
      int d = dist(prev, insNode);
      t = std::max(t + N[prev].s + d, N[insNode].e);
      if (t > N[insNode].l) return false;
      prev = insNode;
    }
    const int tNode = T(r);
    for (int x = D[S(r)].nx; x != tNode; x = D[x].nx) {
      if (x == remNode) continue;
      int d = (prev == D[x].pv) ? D[prev].dn : dist(prev, x);
      t = std::max(t + N[prev].s + d, N[x].e);
      if (t > N[x].l) return false;
      prev = x;
      if (x == afterNode) {
        int di = dist(prev, insNode);
        t = std::max(t + N[prev].s + di, N[insNode].e);
        if (t > N[insNode].l) return false;
        prev = insNode;
      }
    }
    int dt = (prev == D[tNode].pv) ? D[prev].dn : dist(prev, tNode);
    return std::max(t + N[prev].s + dt, N[tNode].e) <= D[tNode].L;
  }

  // Best-improvement SWAP* between routes r1 and r2
  bool trySwapStarPair(int r1, int r2) {
    int n1 = R[r1].cnt, n2 = R[r2].cnt;
    if (n1 == 0 || n2 == 0 || (n1 == 1 && n2 == 1)) return false;

    ssU.clear();
    ssU.reserve(n1);
    for (int u = D[S(r1)].nx; u != T(r1); u = D[u].nx) {
      int pu = D[u].pv, nu = D[u].nx;
      int rem = dist(pu, nu) - D[pu].dn - D[u].dn;
      BestIns bu = getBestIns(u, r2);
      int minIns = std::min(bu.top[0].cost, bu.relax[0].cost);
      int lbNet = (minIns < INF_COST) ? (rem + minIns) : INF_COST;
      ssU.push_back(SwapCand{u, pu, nu, rem, minIns, lbNet, bu});
    }

    ssV.clear();
    ssV.reserve(n2);
    for (int v = D[S(r2)].nx; v != T(r2); v = D[v].nx) {
      int pv = D[v].pv, nv = D[v].nx;
      int rem = dist(pv, nv) - D[pv].dn - D[v].dn;
      BestIns bv = getBestIns(v, r1);
      int minIns = std::min(bv.top[0].cost, bv.relax[0].cost);
      int lbNet = (minIns < INF_COST) ? (rem + minIns) : INF_COST;
      ssV.push_back(SwapCand{v, pv, nv, rem, minIns, lbNet, bv});
    }

    std::sort(ssU.begin(), ssU.end(),
              [](const SwapCand& a, const SwapCand& b) { return a.lbNet < b.lbNet; });
    std::sort(ssV.begin(), ssV.end(),
              [](const SwapCand& a, const SwapCand& b) { return a.lbNet < b.lbNet; });

    int bestDelta = 0;
    int bestU = -1, bestV = -1, bestPosU = -1, bestPosV = -1;
    const int load1 = R[r1].load, load2 = R[r2].load;

    // Phase 1: Exact non-inplace cache search with algebraic regrouping bound lbNetU + lbNetV >= bestDelta
    if (ssU[0].lbNet < INF_COST && ssV[0].lbNet < INF_COST) {
      for (int i = 0; i < n1; i++) {
        const SwapCand& U = ssU[i];
        if (U.lbNet >= INF_COST || U.lbNet + ssV[0].lbNet >= bestDelta) break;
        int u = U.c, qu = N[u].q, pu = U.pv;
        for (int j = 0; j < n2; j++) {
          const SwapCand& V = ssV[j];
          if (V.lbNet >= INF_COST || U.lbNet + V.lbNet >= bestDelta) break;
          int v = V.c, qv = N[v].q;
          if (load1 - qu + qv > Q || load2 - qv + qu > Q) continue;
          int pv = V.pv;

          int sCostU = INF_COST, sPosU = -1;
          for (int k = 0; k < 3; k++) {
            int p = U.ins.top[k].pos;
            if (p < 0) break;
            if (p != pv && p != v) {
              sPosU = p;
              sCostU = U.ins.top[k].cost;
              break;
            }
          }
          int sCostV = INF_COST, sPosV = -1;
          for (int k = 0; k < 3; k++) {
            int p = V.ins.top[k].pos;
            if (p < 0) break;
            if (p != pu && p != u) {
              sPosV = p;
              sCostV = V.ins.top[k].cost;
              break;
            }
          }

          if (sPosU >= 0 && sPosV >= 0) {
            int delta = U.rem + sCostV + V.rem + sCostU;
            if (delta < bestDelta) {
              bestDelta = delta;
              bestU = u;
              bestV = v;
              bestPosU = sPosU;
              bestPosV = sPosV;
            }
          }

          int rCostU = INF_COST, rPosU = -1;
          for (int k = 0; k < 2; k++) {
            int p = U.ins.relax[k].pos;
            if (p < 0) break;
            if (p != pv && p != v) {
              rPosU = p;
              rCostU = U.ins.relax[k].cost;
              break;
            }
          }
          int rCostV = INF_COST, rPosV = -1;
          for (int k = 0; k < 2; k++) {
            int p = V.ins.relax[k].pos;
            if (p < 0) break;
            if (p != pu && p != u) {
              rPosV = p;
              rCostV = V.ins.relax[k].cost;
              break;
            }
          }

          bool uRelChk = false, uRelOk = false;
          bool vRelChk = false, vRelOk = false;
          if (rPosU >= 0 && rCostU < sCostU && sPosV >= 0) {
            int delta = U.rem + sCostV + V.rem + rCostU;
            if (delta < bestDelta) {
              uRelChk = true;
              uRelOk = checkRouteSwapStarTW(r2, v, u, rPosU);
              if (uRelOk) {
                bestDelta = delta;
                bestU = u;
                bestV = v;
                bestPosU = rPosU;
                bestPosV = sPosV;
              }
            }
          }
          if (rPosV >= 0 && rCostV < sCostV && sPosU >= 0) {
            int delta = U.rem + rCostV + V.rem + sCostU;
            if (delta < bestDelta) {
              vRelChk = true;
              vRelOk = checkRouteSwapStarTW(r1, u, v, rPosV);
              if (vRelOk) {
                bestDelta = delta;
                bestU = u;
                bestV = v;
                bestPosU = sPosU;
                bestPosV = rPosV;
              }
            }
          }
          if (rPosU >= 0 && rPosV >= 0 && rCostU < sCostU && rCostV < sCostV) {
            int delta = U.rem + rCostV + V.rem + rCostU;
            if (delta < bestDelta) {
              if (!uRelChk) {
                uRelChk = true;
                uRelOk = checkRouteSwapStarTW(r2, v, u, rPosU);
              }
              if (uRelOk) {
                if (!vRelChk) {
                  vRelChk = true;
                  vRelOk = checkRouteSwapStarTW(r1, u, v, rPosV);
                }
                if (vRelOk) {
                  bestDelta = delta;
                  bestU = u;
                  bestV = v;
                  bestPosU = rPosU;
                  bestPosV = rPosV;
                }
              }
            }
          }
        }
      }
    }

    // Phase 2: In-place & hybrid (one in-place + other in cache) with zero-sqrt TW & L_inf pruning
    auto evalInplacePair = [&](const SwapCand& U, const SwapCand& V) {
      int u = U.c, v = V.c;
      int qu = N[u].q, qv = N[v].q;
      if (load1 - qu + qv > Q || load2 - qv + qu > Q) return;
      if (U.rem + V.rem - 2 >= bestDelta) return;

      int pu = U.pv, nu = U.nu, pv = V.pv, nv = V.nu;
      bool canInU = (D[pv].E + N[pv].s <= N[u].l && N[u].e + N[u].s <= D[nv].L);
      bool canInV = (D[pu].E + N[pu].s <= N[v].l && N[v].e + N[v].s <= D[nu].L);
      if (!canInU && !canInV) return;

      int inDeltaR2 = INF_COST;
      if (canInU) {
        int lbR2 = lbDist(pv, u) + lbDist(u, nv) - D[pv].dn - D[v].dn;
        int bestR1 = std::min(V.minIns < INF_COST ? U.rem + V.minIns : INF_COST,
                              canInV ? (U.rem - 1) : INF_COST);
        if (bestR1 < INF_COST && lbR2 + bestR1 < bestDelta) {
          int d1 = dist(pv, u);
          int tu = std::max(D[pv].E + N[pv].s + d1, N[u].e);
          if (tu <= N[u].l) {
            int d2 = dist(u, nv);
            if (std::max(tu + N[u].s + d2, N[nv].e) <= D[nv].L)
              inDeltaR2 = d1 + d2 - D[pv].dn - D[v].dn;
          }
        }
      }

      int inDeltaR1 = INF_COST;
      if (canInV) {
        int lbR1 = lbDist(pu, v) + lbDist(v, nu) - D[pu].dn - D[u].dn;
        int bestR2 = std::min(U.minIns < INF_COST ? V.rem + U.minIns : INF_COST, inDeltaR2);
        if (bestR2 < INF_COST && lbR1 + bestR2 < bestDelta) {
          int d3 = dist(pu, v);
          int tv = std::max(D[pu].E + N[pu].s + d3, N[v].e);
          if (tv <= N[v].l) {
            int d4 = dist(v, nu);
            if (std::max(tv + N[v].s + d4, N[nu].e) <= D[nu].L)
              inDeltaR1 = d3 + d4 - D[pu].dn - D[u].dn;
          }
        }
      }

      // 2a. Pure in-place (1-1 swap)
      if (inDeltaR1 < INF_COST && inDeltaR2 < INF_COST) {
        if (inDeltaR1 + inDeltaR2 < bestDelta) {
          bestDelta = inDeltaR1 + inDeltaR2;
          bestU = u;
          bestV = v;
          bestPosU = pv;
          bestPosV = pu;
        }
      }
      // 2b. u in-place in r2, v in cache of r1
      if (inDeltaR2 < INF_COST && V.minIns < INF_COST &&
          inDeltaR2 + U.rem + V.minIns < bestDelta) {
        int sCostV = INF_COST, sPosV = -1;
        for (int k = 0; k < 3; k++) {
          int p = V.ins.top[k].pos;
          if (p < 0) break;
          if (p != pu && p != u) {
            sPosV = p;
            sCostV = V.ins.top[k].cost;
            break;
          }
        }
        if (sPosV >= 0 && inDeltaR2 + U.rem + sCostV < bestDelta) {
          bestDelta = inDeltaR2 + U.rem + sCostV;
          bestU = u;
          bestV = v;
          bestPosU = pv;
          bestPosV = sPosV;
        }
        for (int k = 0; k < 2; k++) {
          int p = V.ins.relax[k].pos;
          if (p < 0) break;
          if (p != pu && p != u) {
            int delta = inDeltaR2 + U.rem + V.ins.relax[k].cost;
            if (delta < bestDelta && checkRouteSwapStarTW(r1, u, v, p)) {
              bestDelta = delta;
              bestU = u;
              bestV = v;
              bestPosU = pv;
              bestPosV = p;
              break;
            }
          }
        }
      }
      // 2c. v in-place in r1, u in cache of r2
      if (inDeltaR1 < INF_COST && U.minIns < INF_COST &&
          inDeltaR1 + V.rem + U.minIns < bestDelta) {
        int sCostU = INF_COST, sPosU = -1;
        for (int k = 0; k < 3; k++) {
          int p = U.ins.top[k].pos;
          if (p < 0) break;
          if (p != pv && p != v) {
            sPosU = p;
            sCostU = U.ins.top[k].cost;
            break;
          }
        }
        if (sPosU >= 0 && inDeltaR1 + V.rem + sCostU < bestDelta) {
          bestDelta = inDeltaR1 + V.rem + sCostU;
          bestU = u;
          bestV = v;
          bestPosU = sPosU;
          bestPosV = pu;
        }
        for (int k = 0; k < 2; k++) {
          int p = U.ins.relax[k].pos;
          if (p < 0) break;
          if (p != pv && p != v) {
            int delta = inDeltaR1 + V.rem + U.ins.relax[k].cost;
            if (delta < bestDelta && checkRouteSwapStarTW(r2, v, u, p)) {
              bestDelta = delta;
              bestU = u;
              bestV = v;
              bestPosU = p;
              bestPosV = pu;
              break;
            }
          }
        }
      }
    };

    if ((long long)n1 * n2 <= 2500) {
      for (int i = 0; i < n1; i++)
        for (int j = 0; j < n2; j++) evalInplacePair(ssU[i], ssV[j]);
    } else {
      int lim1 = std::min(n1, 36), lim2 = std::min(n2, 36);
      for (int i = 0; i < lim1; i++)
        for (int j = 0; j < n2; j++) evalInplacePair(ssU[i], ssV[j]);
      for (int i = lim1; i < n1; i++)
        for (int j = 0; j < lim2; j++) evalInplacePair(ssU[i], ssV[j]);
    }

    if (bestU < 0) return false;
    remove(bestU);
    remove(bestV);
    insertAfter(bestU, bestPosU);
    insertAfter(bestV, bestPosV);
    return true;
  }

  // Collect spatially/temporally adjacent routes to r1 ranked by shared neighbor count
  void collectNeighborRoutes(int r1, int nbLim, int maxRts, vector<int>& out) {
    out.clear();
    if (R[r1].cnt == 0) return;
    if (++rtMarkEpoch == 0) {
      std::fill(rtMarkStamp.begin(), rtMarkStamp.end(), 0);
      rtMarkEpoch = 1;
    }
    rtAdjList.clear();
    int lim = std::min(nbLim, K);
    for (int u = D[S(r1)].nx; u != T(r1); u = D[u].nx) {
      const Nbr* nb = &nbr[(size_t)u * K];
      for (int k = 1; k < lim; k++) {
        int r2 = D[nb[k].id].rt;
        if (r2 < 0 || r2 == r1) continue;
        if (rtMarkStamp[r2] != rtMarkEpoch) {
          rtMarkStamp[r2] = rtMarkEpoch;
          rtMarkCnt[r2] = 1;
          rtAdjList.push_back(r2);
        } else {
          rtMarkCnt[r2]++;
        }
      }
    }
    if ((int)rtAdjList.size() > maxRts) {
      std::nth_element(rtAdjList.begin(), rtAdjList.begin() + maxRts, rtAdjList.end(),
                       [&](int a, int b) { return rtMarkCnt[a] > rtMarkCnt[b]; });
      rtAdjList.resize(maxRts);
    }
    std::sort(rtAdjList.begin(), rtAdjList.end(),
              [&](int a, int b) { return rtMarkCnt[a] > rtMarkCnt[b]; });
    out = rtAdjList;
  }

  // Lean inline LS inside SA (enhanced with intra Or-opt 1..3 + inter Or-opt rev-2)
  void leanLocalSearch(const vector<int>& who, int lim) {
    for (int u : who) {
      if (D[u].rt < 0) continue;
      int sc = std::min(lim, succCnt[u]);
      const Nbr* sn = &succNbr[(size_t)u * Kd];
      for (int k = 0; k < sc; k++) {
        int v = sn[k].id, d = sn[k].d;
        if (D[v].rt < 0) continue;
        if (D[v].rt == D[u].rt) {
          if (tryIntra2opt(u, v, d) || tryIntraOrOpt(v, u, d)) break;
          continue;
        }
        if (try2optStar(u, v, d) || tryMove(v, u, d)) break;
        if (k < 4 && tryCross(u, v, d)) break;
      }
      if (D[u].rt < 0) continue;
      int nl = std::min(5, K);
      const Nbr* nb = &nbr[(size_t)u * K];
      for (int k = 1; k < nl; k++) {
        int v = nb[k].id;
        if (D[v].rt < 0 || D[v].rt == D[u].rt) continue;
        if (trySwap11(u, v)) break;
      }
    }
  }

  // Thorough node polish for active-queue VND
  bool polishNodeFull(int u, int lim) {
    if (D[u].rt < 0) return false;
    bool improved = false;

    int sc = std::min(lim, succCnt[u]);
    const Nbr* sn = &succNbr[(size_t)u * Kd];
    for (int k = 0; k < sc; k++) {
      int v = sn[k].id, d = sn[k].d;
      if (D[v].rt < 0) continue;
      if (D[v].rt == D[u].rt) {
        if (tryIntra2opt(u, v, d) || tryIntraOrOpt(v, u, d)) {
          improved = true;
          if (D[u].rt < 0) return true;
        }
        continue;
      }
      if (try2optStar(u, v, d) || tryMove(v, u, d) || tryCross(u, v, d)) {
        improved = true;
        if (D[u].rt < 0) return true;
      }
    }

    int pc = std::min(lim, predCnt[u]);
    const Nbr* pn = &predNbr[(size_t)u * Kd];
    for (int k = 0; k < pc; k++) {
      int w = pn[k].id, d = pn[k].d;
      if (D[w].rt < 0) continue;
      if (D[w].rt == D[u].rt) {
        if (tryIntraOrOpt(u, w, d)) {
          improved = true;
          if (D[u].rt < 0) return true;
        }
        continue;
      }
      if (try2optStar(w, u, d) || tryMove(u, w, d)) {
        improved = true;
        if (D[u].rt < 0) return true;
      }
    }

    int nl = std::min(lim, K);
    const Nbr* nb = &nbr[(size_t)u * K];
    for (int k = 1; k < nl; k++) {
      int v = nb[k].id;
      if (D[v].rt < 0 || D[v].rt == D[u].rt) continue;
      if (trySwap11(u, v)) {
        improved = true;
        if (D[u].rt < 0) return true;
      }
    }
    return improved;
  }

  // Focused ultra-fast polish on recently modified routes (called when a new global best is found)
  void polishTouchedRoutes(const vector<int>& touchedCusts, double maxSec = 0.015) {
    double tStart = elapsed();
    if (++rtMarkEpoch == 0) {
      std::fill(rtMarkStamp.begin(), rtMarkStamp.end(), 0);
      rtMarkEpoch = 1;
    }
    swapRoutes.clear();
    for (int c : touchedCusts) {
      int r = D[c].rt;
      if (r >= 0 && R[r].cnt > 0 && rtMarkStamp[r] != rtMarkEpoch) {
        rtMarkStamp[r] = rtMarkEpoch;
        swapRoutes.push_back(r);
      }
    }
    if (swapRoutes.empty()) return;

    begin();
    // 1. Route-level intra polish (2-opt + Or-opt 1..3 + 3-opt)
    for (int r : swapRoutes) {
      if (g_stop || elapsed() - tStart > maxSec) break;
      if (R[r].cnt >= 2) polishRouteIntra(r, true);
    }
    // 2. Focused SWAP* between touched routes and their top neighboring routes
    vector<int> adj;
    for (int r1 : swapRoutes) {
      if (g_stop || elapsed() - tStart > maxSec) break;
      if (R[r1].cnt == 0) continue;
      collectNeighborRoutes(r1, 14, 8, adj);
      for (int r2 : adj) {
        if (g_stop || elapsed() - tStart > maxSec) break;
        if (R[r1].cnt == 0 || R[r2].cnt == 0) continue;
        if (trySwapStarPair(r1, r2)) {
          polishRouteIntra(r1, true);
          polishRouteIntra(r2, true);
        }
      }
    }
    commit();
  }

  // Layered Active-Queue Granular VND:
  //  Layer 1: Granular node queue (2-opt*, inter Or-opt fwd+rev2, 1-1 swap, CROSS, intra 2-opt, intra Or-opt)
  //  Layer 2: Full route-level intra polish (depot 2-opt + Or-opt 1..3 fwd/rev + granular 3-opt 4 cases)
  //  Layer 3: Cached SWAP* over adjacent route pairs (re-queues modified routes into Layer 1 & 2!)
  //  Layer 4: Explicit route merge
  void fullVND(int lim = 16, double maxSec = 0.4, bool enableSwapStar = true) {
    double tStart = elapsed();
    begin();
    vndQ.clear();
    for (int i = 1; i <= n; i++) {
      if (D[i].rt >= 0) {
        vndQ.push_back(i);
        inVndQ[i] = 1;
      } else {
        inVndQ[i] = 0;
      }
    }
    for (int i = (int)vndQ.size() - 1; i > 0; i--)
      std::swap(vndQ[i], vndQ[rng.below(i + 1)]);

    auto enqueueNbrs = [&](int u) {
      if (isCust(u) && !inVndQ[u] && D[u].rt >= 0) inVndQ[u] = 1, vndQ.push_back(u);
      int pu = D[u].pv, nu = D[u].nx;
      if (isCust(pu) && !inVndQ[pu]) inVndQ[pu] = 1, vndQ.push_back(pu);
      if (isCust(nu) && !inVndQ[nu]) inVndQ[nu] = 1, vndQ.push_back(nu);
      int kmax = std::min(6, K);
      const Nbr* nb = &nbr[(size_t)u * K];
      for (int k = 1; k < kmax; k++) {
        int v = nb[k].id;
        if (!inVndQ[v] && D[v].rt >= 0) inVndQ[v] = 1, vndQ.push_back(v);
      }
    };

    auto enqueueRoute = [&](int r) {
      if (R[r].cnt == 0) return;
      for (int u = D[S(r)].nx; u != T(r); u = D[u].nx) {
        if (!inVndQ[u]) inVndQ[u] = 1, vndQ.push_back(u);
      }
    };

    size_t head = 0;
    int ops = 0;
    vector<int> adj;

    for (int round = 0; round < 6; round++) {
      if (g_stop || elapsed() - tStart > maxSec) break;

      // Layer 1: Granular node-queue descent
      while (head < vndQ.size()) {
        if ((++ops & 255) == 0 && (g_stop || elapsed() - tStart > maxSec)) break;
        int u = vndQ[head++];
        inVndQ[u] = 0;
        if (D[u].rt < 0) continue;
        if (polishNodeFull(u, lim)) enqueueNbrs(u);
      }
      if (g_stop || elapsed() - tStart > maxSec) break;

      // Layer 2: Route-level intra polish (2-opt + Or-opt 1..3 + 3-opt) on unpolished routes
      bool intraImp = false;
      swapRoutes = activeR;
      for (int r : swapRoutes) {
        if (g_stop || elapsed() - tStart > maxSec) break;
        if (R[r].cnt < 2 || intraPolishedVer[r] == routeVer[r]) continue;
        if (polishRouteIntra(r, true)) {
          intraImp = true;
          enqueueRoute(r);
        }
      }
      if (g_stop || elapsed() - tStart > maxSec) break;

      // Layer 3: Cached SWAP* on adjacent route pairs (skipping unchanged pairs across rounds)
      bool swapImp = false;
      if (enableSwapStar && activeR.size() >= 2) {
        swapRoutes = activeR;
        for (int i = (int)swapRoutes.size() - 1; i > 0; i--)
          std::swap(swapRoutes[i], swapRoutes[rng.below(i + 1)]);
        int maxNbrRts = (round == 0) ? 14 : 10;
        uint32_t roundStartVer = globalRouteVer;
        for (int r1 : swapRoutes) {
          if (g_stop || elapsed() - tStart > maxSec) break;
          if (R[r1].cnt == 0) continue;
          bool r1Changed = (swapCheckedVer[r1] != routeVer[r1]);
          collectNeighborRoutes(r1, 18, maxNbrRts, adj);
          for (int r2 : adj) {
            if (g_stop || elapsed() - tStart > maxSec) break;
            if (R[r1].cnt == 0 || R[r2].cnt == 0) continue;
            bool r2Changed = (swapCheckedVer[r2] != routeVer[r2]);
            if (!r1Changed && !r2Changed) continue;
            // Skip duplicate symmetric pair (r2, r1) within the same round if neither mutated yet
            if (r1 > r2 && routeVer[r1] <= roundStartVer && routeVer[r2] <= roundStartVer &&
                r1Changed && r2Changed)
              continue;
            if (trySwapStarPair(r1, r2)) {
              swapImp = true;
              r1Changed = true;
              polishRouteIntra(r1, true);
              polishRouteIntra(r2, true);
              enqueueRoute(r1);
              enqueueRoute(r2);
            }
          }
          if (!g_stop && elapsed() - tStart <= maxSec && R[r1].cnt > 0)
            swapCheckedVer[r1] = routeVer[r1];
        }
      }

      if (!intraImp && !swapImp) break;
    }

    while (head < vndQ.size()) inVndQ[vndQ[head++]] = 0;

    // Layer 4: Explicit route-to-route merge check
    swapRoutes = activeR;
    for (int r1 : swapRoutes) {
      if (!R[r1].cnt) continue;
      int last1 = D[T(r1)].pv;
      if (!isCust(last1)) continue;
      int sc = succCnt[last1];
      const Nbr* sn = &succNbr[(size_t)last1 * Kd];
      for (int k = 0; k < sc; k++) {
        int d = sn[k].id, r2 = D[d].rt;
        if (r2 < 0 || r2 == r1 || D[d].pv != S(r2)) continue;
        if (R[r1].load + R[r2].load <= Q && try2optStar(last1, d, sn[k].d)) break;
      }
    }
    commit();
  }

  // ---- Ruin & Recreate ----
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

    if (absW && m > 1 && rng.real() < 0.30) {
      std::stable_sort(order.begin(), order.end(),
                       [&](int a, int b) { return (*absW)[a] > (*absW)[b]; });
    } else if (capTight && m > 1 && rng.real() < 0.30) {
      std::stable_sort(order.begin(), order.end(),
                       [&](int a, int b) { return N[a].q > N[b].q; });
    } else if (mode && m > 1) {
      keys.clear();
      keys.reserve(m);
      for (int c : order) {
        const Node& C = N[c];
        double k = mode == 1   ? -C.q
                   : mode == 2 ? -dist(0, c)
                   : mode == 3 ? dist(0, c)
                   : mode == 4 ? C.e
                   : mode == 5 ? -C.l
                               : (C.l - C.e);
        keys.push_back({k, c});
      }
      std::stable_sort(keys.begin(), keys.end(),
                       [](const auto& a, const auto& b) { return a.first < b.first; });
      for (int i = 0; i < m; i++) order[i] = keys[i].second;
    }

    for (int c : order) {
      if (findInsertion(c))
        insertAfter(c, bestAfter);
      else
        absent.push_back(c);
    }
  }

  int pickSeed(bool detourBias) {
    if (!absent.empty() && rng.real() < P.aseed)
      return absent[rng.below((int)absent.size())];
    if (!detourBias || used == 0) return 1 + rng.below(n);
    int bestC = 1 + rng.below(n);
    int bestDetour = -1000000;
    for (int t = 0; t < 4; t++) {
      int c = 1 + rng.below(n);
      if (D[c].rt < 0) continue;
      int pv = D[c].pv, nx = D[c].nx;
      int det = D[pv].dn + D[c].dn - dist(pv, nx);
      if (det > bestDetour) bestDetour = det, bestC = c;
    }
    return bestC;
  }

  void ruin(double cbarUse, double lmaxUse, bool detourBias = false) {
    double avg = used ? (double)(n - absent.size()) / used : 1.0;
    double lsmax = std::min(lmaxUse, avg);
    double ksmax = std::max(1.0, 4.0 * cbarUse / (1.0 + lsmax) - 1.0);
    int ks = (int)(1 + rng.real() * ksmax);
    int seed = pickSeed(detourBias);
    int done = 0;
    const Nbr* nb = &nbr[(size_t)seed * K];
    for (int k = 0; k < K && done < ks; k++) {
      int c = nb[k].id, r = D[c].rt;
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
      for (int i = 0, v = st; i < len && isCust(v); i++, v = D[v].nx)
        cand.push_back(v);
      for (int v = D[st].pv; (int)cand.size() < len && isCust(v); v = D[v].pv)
        cand.insert(cand.begin(), v);
      int kf = keep ? rng.below(len - keep + 1) : 0;
      for (int i = 0; i < (int)cand.size(); i++) {
        if (!keep || i < kf || i >= kf + keep) {
          remove(cand[i]);
          absent.push_back(cand[i]);
        }
      }
    }
  }

  // ---- Guided Ejection Search Operators ----

  bool trySqueeze1(int c) {
    int qc = N[c].q;
    int lim = std::min(20, K);
    const Nbr* nb = &nbr[(size_t)c * K];
    for (int z = 1; z < lim; z++) {
      int u = nb[z].id, r = D[u].rt;
      if (r < 0) continue;
      if (R[r].load - N[u].q + qc <= Q) {
        int a = D[u].pv, b = D[u].nx;
        int tc = std::max(D[a].E + N[a].s + dist(a, c), N[c].e);
        if (tc <= N[c].l && std::max(tc + N[c].s + dist(c, b), N[b].e) <= D[b].L) {
          if (findInsertion(u, true, r)) {
            int dest = bestAfter;
            remove(u);
            insertAfter(c, a);
            insertAfter(u, dest);
            return true;
          }
        }
      }
    }
    return false;
  }

  bool tryCapFreeSwap(int c) {
    int qc = N[c].q;
    int pc = std::min(14, predCnt[c]);
    const Nbr* pn = &predNbr[(size_t)c * Kd];
    for (int k = 0; k < pc; k++) {
      int a = pn[k].id, r = D[a].rt;
      if (r < 0) continue;
      int need = R[r].load + qc - Q;
      if (need <= 0 || need > 50) continue;
      int b = D[a].nx;
      int tc = std::max(D[a].E + N[a].s + pn[k].d, N[c].e);
      if (tc > N[c].l || std::max(tc + N[c].s + dist(c, b), N[b].e) > D[b].L)
        continue;

      for (int u = D[S(r)].nx; u != T(r); u = D[u].nx) {
        if (u == a || u == b) continue;
        int qu = N[u].q;
        if (qu - minQ < need) continue;
        int pu = D[u].pv, nu = D[u].nx;
        const Nbr* unb = &nbr[(size_t)u * K];
        int ulim = std::min(16, K);
        for (int j = 1; j < ulim; j++) {
          int v = unb[j].id, r2 = D[v].rt;
          if (r2 < 0 || r2 == r) continue;
          int qv = N[v].q;
          if (qu - qv < need) continue;
          if (R[r2].load - qv + qu > Q) continue;
          int pv = D[v].pv, nv = D[v].nx;
          int tv = std::max(D[pu].E + N[pu].s + dist(pu, v), N[v].e);
          if (tv > N[v].l || std::max(tv + N[v].s + dist(v, nu), N[nu].e) > D[nu].L)
            continue;
          int tu = std::max(D[pv].E + N[pv].s + dist(pv, u), N[u].e);
          if (tu > N[u].l || std::max(tu + N[u].s + dist(u, nv), N[nv].e) > D[nv].L)
            continue;
          remove(u);
          remove(v);
          insertAfter(v, pu);
          insertAfter(u, pv);
          int savedBlink = blinkLeft;
          blinkLeft = 1 << 30;
          bestScore = INT32_MAX;
          bestAfter = -1;
          for (int pos = S(r); pos != T(r); pos = D[pos].nx) considerGeneric(pos, c, r);
          blinkLeft = savedBlink;
          if (bestAfter >= 0) {
            insertAfter(c, bestAfter);
            return true;
          }
          return false;
        }
      }
    }
    return false;
  }

  bool tryEject(int c, const vector<long long>& cnt, vector<int>& out) {
    long long bestW = cnt[c];
    int ba = -1, bk = 0, ties = 0;
    int lim = std::min(40, K), qc = N[c].q;
    const Nbr* nb = &nbr[(size_t)c * K];
    for (int z = 1; z < lim; z++) {
      int u = nb[z].id, r = D[u].rt;
      if (r < 0) continue;
      int a0 = D[u].pv;
      if (isCust(a0)) a0 = D[a0].pv;
      for (int j = 0, a = a0; j < 3 && D[a].nx >= 0; j++, a = D[a].nx) {
        int tc = std::max(D[a].E + N[a].s + dist(a, c), N[c].e);
        if (tc > N[c].l) continue;
        long long w = 0;
        int load = R[r].load + qc, v = D[a].nx;
        for (int k = 1; k <= P.elen && isCust(v); k++, v = D[v].nx) {
          w += cnt[v];
          load -= N[v].q;
          if (w >= cnt[c] || w > bestW) break;
          if (load > Q) continue;
          int b = D[v].nx;
          if (std::max(tc + N[c].s + dist(c, b), N[b].e) > D[b].L) continue;
          if (w < bestW) bestW = w, ties = 0;
          if (w == bestW && rng.below(++ties) == 0) ba = a, bk = k;
          break;
        }
      }
    }
    if (ba < 0) return false;
    int ejected[12];
    for (int k = 0; k < bk; k++) {
      int v = D[ba].nx;
      ejected[k] = v;
      remove(v);
    }
    insertAfter(c, ba);
    for (int k = 0; k < bk; k++) {
      int v = ejected[k];
      if (findInsertion(v, true))
        insertAfter(v, bestAfter);
      else
        out.push_back(v);
    }
    return true;
  }

  // Short Distance Compression Burst inside Phase 1 when stalled on a route
  long long compressDistance(double duration, double t0, double tf) {
    restoreBest();
    absent.clear();
    fleetMode = false;
    capTight = false;
    absW = nullptr;
    maxRoutes = used;

    fullVND(14, std::min(0.25, duration * 0.2), true);
    if (used < bUsed || (used == bUsed && total < bTotal)) {
      saveBest();
      maxRoutes = used;
    }

    double start = elapsed();
    double endT = start + duration;
    double span = std::max(1e-9, endT - start);
    double ratio = tf / std::max(1e-6, t0);
    double T = t0;
    long long it = 0, chk = 0;

    while (!g_stop) {
      if ((it & 127) == 0) {
        double t = elapsed();
        double frac = (t - start) / span;
        if (frac >= 1.0) break;
        T = t0 * std::pow(ratio, frac);
      }
      it++;
      begin();
      ruin(P.cbar, P.lmax, rng.real() < 0.25);
      recreate();
      double thr = -T * std::log(rng.real() + 1e-300);
      if (absent.empty() && (used < oUsed || total < oTotal + thr + 25.0)) {
        if ((it & 1) == 0) leanLocalSearch(order, P.lsk);
      }
      bool ok = absent.empty() && (used < oUsed || total < oTotal + thr);
      if (!ok) {
        rollback();
        absent.clear();
        continue;
      }
      commit();
      if (used < bUsed || (used == bUsed && total < bTotal)) {
        polishTouchedRoutes(order, 0.012);
        saveBest();
        maxRoutes = used;
      }
      if (++chk >= std::max(30000LL, 10LL * n)) {
        chk = 0;
        if (total > bTotal * 1.03 || used > bUsed) restoreBest();
      }
    }
    restoreBest();
    absent.clear();
    fullVND(16, 0.25, true);
    if (used < bUsed || (used == bUsed && total < bTotal)) {
      saveBest();
      maxRoutes = used;
    }
    restoreBest();
    return it;
  }

  // Fleet Reduction Engine (Phase 1 & Opportunistic Phase-2 Probes)
  bool runFleetReduction(double deadline, double stallPolishSec, double stallGiveUpSec,
                         int lb, bool allowMidPolish, long long& itTotal) {
    if (bUsed <= lb || elapsed() >= deadline) return false;
    vector<long long> absCnt(n + 1, 1);
    absW = &absCnt;
    fleetMode = true;

    double db = P.blink, dc = P.cbar, dl = P.lmax;
    setPhase(P.fblink, P.fcbar, P.flmax);

    int startUsed = bUsed;
    int polishesAtCurrentK = 0;

    auto dropRoute = [&] {
      int pick = -1;
      double bestVal = 1e300;
      for (int r : activeR) {
        if (!R[r].cnt) continue;
        double v = 0;
        for (int c = D[S(r)].nx; c != T(r); c = D[c].nx) v += (double)absCnt[c];
        v += 1e-3 * R[r].cnt + 1e-6 * rng.real();
        if (v < bestVal) bestVal = v, pick = r;
      }
      begin();
      while (R[pick].cnt) {
        int c = D[S(pick)].nx;
        remove(c);
        absent.push_back(c);
      }
      commit();
      maxRoutes = used;
      capTight = ((double)sumQ > 0.90 * (double)maxRoutes * (double)Q);
    };

    restoreBest();
    absent.clear();
    maxRoutes = used;
    dropRoute();

    vector<int> oldAbs;
    int bestAbs = (int)absent.size();
    double lastDrop = elapsed();
    double lastProgress = lastDrop;
    long long it = 0;

    while (!absent.empty() && !g_stop) {
      if ((it & 63) == 0) {
        double t = elapsed();
        if (t >= deadline) break;
        double stalled = t - lastProgress;
        double sinceDrop = t - lastDrop;

        // Interleaved Distance Compression to break the conservation-of-time wall!
        if (allowMidPolish && polishesAtCurrentK < 2 &&
            (stalled > stallPolishSec || sinceDrop > stallPolishSec * 2.2) &&
            deadline - t > 3.0) {
          long long distBefore = bTotal;
          int routesBefore = bUsed;
          double burstDur = std::min(2.4, (deadline - t) * 0.28);
          double avgE = (double)bTotal / std::max(1, n + bUsed);
          double bt0 = std::clamp(1.6 * avgE, 40.0, 90.0);
          setPhase(db, dc, dl);
          itTotal += compressDistance(burstDur, bt0, 0.8);
          setPhase(P.fblink, P.fcbar, P.flmax);
          fleetMode = true;
          absW = &absCnt;

          if (bUsed < routesBefore) {
            polishesAtCurrentK = 0;
          } else {
            polishesAtCurrentK++;
            if (bTotal > (long long)(distBefore * 0.985)) polishesAtCurrentK = 2;
          }
          if (bUsed <= lb) break;
          for (int i = 1; i <= n; i++) absCnt[i] = std::max(1LL, absCnt[i] >> 1);
          dropRoute();
          bestAbs = (int)absent.size();
          lastDrop = elapsed();
          lastProgress = lastDrop;
          continue;
        }
        if (stalled > stallGiveUpSec || sinceDrop > stallGiveUpSec * 2.2) break;
      }

      it++;
      itTotal++;
      oldAbs = absent;
      begin();
      ruin(P.cbar, P.lmax, false);
      recreate();

      if (!absent.empty()) {
        if (absent.size() <= 8 && (it & 3) == 0) {
          still.clear();
          for (int c : absent) {
            if (!trySqueeze1(c)) still.push_back(c);
          }
          absent.swap(still);
        }
        if (capTight && !absent.empty() && absent.size() <= 12 && (it & 7) == 0) {
          still.clear();
          for (int c : absent) {
            if (!tryCapFreeSwap(c)) still.push_back(c);
          }
          absent.swap(still);
        }
        if (!absent.empty()) {
          still.clear();
          outBuf.clear();
          for (int c : absent) {
            if (!tryEject(c, absCnt, outBuf)) still.push_back(c);
          }
          still.insert(still.end(), outBuf.begin(), outBuf.end());
          absent.swap(still);
        }
      }

      long long sn = 0, so = 0;
      for (int c : absent) sn += absCnt[c];
      for (int c : oldAbs) so += absCnt[c];

      int newSz = (int)absent.size(), oldSz = (int)oldAbs.size();
      int capAbs = std::max(bestAbs + 8, std::min(oldSz + 4, (int)(oldSz * 1.35 + 4)));
      bool accept = (newSz < oldSz) || (newSz == oldSz && sn <= so) ||
                    (newSz <= capAbs && sn < so);

      for (int c : absent) absCnt[c]++;
      if ((it & 4095) == 0) {
        long long mx = 0;
        for (int i = 1; i <= n; i++)
          if (absCnt[i] > mx) mx = absCnt[i];
        if (mx > 100000)
          for (int i = 1; i <= n; i++) absCnt[i] = std::max(1LL, absCnt[i] >> 1);
      }

      if (accept) {
        commit();
      } else {
        rollback();
        absent = oldAbs;
      }

      if ((int)absent.size() < bestAbs) {
        bestAbs = (int)absent.size();
        if (bestAbs <= 18) lastProgress = elapsed();
      }

      if (absent.empty()) {
        saveBest();
        lastDrop = elapsed();
        lastProgress = lastDrop;
        polishesAtCurrentK = 0;
        if (bUsed <= lb) break;
        if ((startUsed - bUsed) % 10 == 0 && bUsed > lb) {
          fullVND(12, 0.15, true);
          if (used < bUsed || (used == bUsed && total < bTotal)) saveBest();
          if (bUsed <= lb) break;
        }
        dropRoute();
        bestAbs = (int)absent.size();
      }
    }

    setPhase(db, dc, dl);
    fleetMode = false;
    capTight = false;
    absW = nullptr;
    restoreBest();
    absent.clear();
    return bUsed < startUsed;
  }

  // Fast Hilbert-order initial construction + immediate Layered Granular VND (with SWAP* & 3-opt)
  void buildInitial() {
    begin();
    double oldBlink = P.blink;
    setPhase(0.0, P.cbar, P.lmax);
    recreate();
    setPhase(oldBlink, P.cbar, P.lmax);
    commit();
    saveBest();
    fullVND(12, 0.25, true);
    if (used < bUsed || (used == bUsed && total < bTotal)) saveBest();
    restoreBest();
  }

  void print() const {
    int k = 1;
    for (int r : activeR) {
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

  Params P;
  Solver s(P, seed);
  s.load(argv[1]);
  s.buildNeighbors();
  s.init();
  s.buildInitial();

  int lb = (int)((s.sumQ + s.Q - 1) / s.Q);
  long long itTotal = 0;
  fprintf(stderr, "inicio: rotas=%d dist=%lld lb=%d t=%.2f\n", s.bUsed, s.bTotal, lb,
          elapsed());

  // ---- Phase 1: Interleaved Fleet Reduction + Distance Compression ----
  if (s.bUsed > lb && limit > 2.0) {
    double fleetDeadline = limit * P.fleet;
    double stallPolish = std::clamp(limit * 0.055, 1.2, 3.3);
    double stallGiveUp = std::clamp(limit * 0.16, 2.5, 9.6);
    s.runFleetReduction(fleetDeadline, stallPolish, stallGiveUp, lb, true, itTotal);
    fprintf(stderr, "frota: fim rotas=%d dist=%lld it=%lld t=%.2f\n", s.bUsed, s.bTotal,
            itTotal, elapsed());
  }

  // ---- Phase 2: Calibrated Multi-Scale SISR + Advanced LS (SWAP* + Or-opt + 3-opt) ----
  s.restoreBest();
  s.fullVND(16, std::min(0.45, std::max(0.15, (limit - elapsed()) * 0.15)), true);
  if (s.used < s.bUsed || (s.used == s.bUsed && s.total < s.bTotal)) s.saveBest();
  s.restoreBest();
  s.maxRoutes = s.bUsed;
  s.fleetMode = false;
  s.capTight = false;
  s.absW = nullptr;

  double start = elapsed();
  double reserveEnd = std::min(0.30, limit * 0.05);
  double span = std::max(1e-9, limit - start - reserveEnd);
  double avgEdge = (double)s.bTotal / std::max(1, s.n + s.bUsed);
  double t0 = std::clamp(1.75 * avgEdge, 55.0, 95.0);
  double tf = 0.4;
  double ratio = tf / t0;
  double T = t0;

  long long it2 = 0, chk = 0;
  long long lastProbeDist = s.bTotal;
  double nextLog = start + std::max(2.0, limit / 12.0);
  double lastVnd = start;
  double vndInterval = std::clamp(limit * 0.08, 1.0, 4.5);
  bool dirtySinceVnd = false;

  while (!g_stop) {
    if ((it2 & 127) == 0) {
      double t = elapsed();
      double frac = (t - start) / span;
      if (frac >= 1.0 || t >= limit - reserveEnd) break;
      T = t0 * std::pow(ratio, frac);

      if (t >= nextLog) {
        nextLog = t + std::max(2.0, limit / 12.0);
        fprintf(stderr, "dist: rotas=%d melhor=%lld atual=%lld T=%.1f it=%lld t=%.2f\n",
                s.bUsed, s.bTotal, s.total, T, itTotal + it2, t);
      }

      // Opportunistic fleet-drop probe if distance shrank >= 2.5%
      if (s.bUsed > lb && t < limit * 0.72 && (limit - t) > 10.0 &&
          s.bTotal < (long long)(lastProbeDist * 0.975)) {
        double probeDur = std::min(3.5, (limit - t) * 0.20);
        bool dropped = s.runFleetReduction(t + probeDur, 1.2, 2.5, lb, false, itTotal);
        lastProbeDist = s.bTotal;
        s.restoreBest();
        if (dropped) {
          fprintf(stderr, "probe: DROPPED -> rotas=%d dist=%lld t=%.2f\n", s.bUsed,
                  s.bTotal, elapsed());
          s.fullVND(16, 0.35, true);
          if (s.used < s.bUsed || (s.used == s.bUsed && s.total < s.bTotal)) s.saveBest();
          s.restoreBest();
          s.maxRoutes = s.bUsed;
          start = elapsed();
          span = std::max(1e-9, limit - start - reserveEnd);
          avgEdge = (double)s.bTotal / std::max(1, s.n + s.bUsed);
          t0 = std::clamp(1.6 * avgEdge, 50.0, 90.0);
          ratio = tf / t0;
          T = t0;
        }
        s.fleetMode = false;
        s.capTight = false;
        s.absW = nullptr;
        s.maxRoutes = s.bUsed;
        continue;
      }

      // Periodic full VND + SWAP* + 3-opt polish during Phase 2
      if (frac > 0.30 && dirtySinceVnd && t - lastVnd > vndInterval &&
          (limit - t) > reserveEnd + 0.5 && s.total <= s.bTotal * 1.008) {
        lastVnd = t;
        dirtySinceVnd = false;
        s.fullVND(14, std::min(0.25, (limit - t) * 0.15), true);
        if (s.used < s.bUsed || (s.used == s.bUsed && s.total < s.bTotal)) {
          s.saveBest();
          s.maxRoutes = s.used;
        }
      }
    }

    it2++;
    s.begin();
    // 90% classic SISR (30% detour-seeded), 10% wider coupled multi-route ruin
    if (s.rng.real() < 0.10)
      s.ruin(18.0, 7.0, s.rng.real() < 0.35);
    else
      s.ruin(P.cbar, P.lmax, s.rng.real() < 0.30);
    s.recreate();

    double thr = -T * std::log(s.rng.real() + 1e-300);
    if (s.absent.empty()) {
      if (s.total < s.oTotal + thr + std::max(25.0, 1.5 * T)) {
        if (T < 35.0 || (it2 & 1) == 0) s.leanLocalSearch(s.order, P.lsk);
      }
    }

    bool ok = s.absent.empty() && (s.used < s.oUsed || s.total < s.oTotal + thr);
    if (!ok) {
      s.rollback();
      s.absent.clear();
      continue;
    }
    s.commit();
    if (s.used < s.bUsed || (s.used == s.bUsed && s.total < s.bTotal)) {
      // Immediate focused intra + SWAP* polish on the routes touched by this new global best!
      s.polishTouchedRoutes(s.order, 0.015);
      s.saveBest();
      s.maxRoutes = s.used;
      dirtySinceVnd = true;
    }
    if (++chk >= 20LL * s.n) {
      chk = 0;
      if (s.total > s.bTotal * 1.04 || s.used > s.bUsed) s.restoreBest();
    }
  }

  // Final thorough Layered VND + SWAP* + 3-opt polish
  s.restoreBest();
  if (!g_stop && elapsed() < limit - 0.05) {
    s.fullVND(20, std::min(0.45, std::max(0.05, limit - elapsed())), true);
    if (s.used < s.bUsed || (s.used == s.bUsed && s.total < s.bTotal)) s.saveBest();
    s.restoreBest();
  }

  s.print();
  fprintf(stderr, "iter=%lld rotas=%d dist=%lld t=%.2f\n", itTotal + it2, s.bUsed, s.bTotal,
          elapsed());
  return 0;
}
