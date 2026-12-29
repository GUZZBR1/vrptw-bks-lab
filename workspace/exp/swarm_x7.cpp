// swarm_x7.cpp: Large-scale VRPTW Fleet-Elimination Specialist (n=5000..10000)
// Built on neon_solver.cpp with specialized fleet-minimization machinery:
//  1. Slack/Overlap/Absorbability-aware dropRoute() with route-failure diversification
//     and immediate greedy drain of easily-absorbable customers.
//  2. True 2-Step Chain Squeezing (trySqueeze2: c -> r1 -> u -> r2 -> v -> r3 with
//     bucket-brigade demand reduction in cap-tight regimes & TW-slack widening in
//     TW-tight regimes), plus decoupled 1-step squeeze & feasible slack-consolidating
//     1-1 swaps (consolidateCapSlack).
//  3. Adaptive-Penalty Infeasible Squeeze Engine (Nagata-Braysy exact O(1) time-warp
//     + capacity overload with scale-normalized adaptive (alpha_cap, alpha_tw), tabu
//     diffusion, inter-route relocate, 1-1 swap, 2-1 swap, 2-opt*, intra-2opt, and
//     intra-relocate) supporting both multi-customer and sequential 1-by-1 cascades
//     (breaking ultra-tight bin-packing walls like n10001 k=262->260).
//  4. Targeted local neighborhood compression (targetedCompress) around absent
//     customers + stronger interleaved Fleet <-> Distance compression (breaking
//     conservation-of-time walls like n5061 k=218->215) + stronger Best-Fit packing.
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

struct PDyn {
  int nx, pv, rt, dn, Ef, Lb, TWf, TWb, prefQ;
};

struct PRt {
  int load, cnt, capV, twV;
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
  int minQ = INT32_MAX, maxQ = 0;
  double avgQ = 1.0;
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

  // Blink state
  int blinkLeft = 0;
  double blinkDen = 1;

  // Fleet-phase state
  bool fleetMode = false;
  bool capTight = false;
  bool capUltraTight = false;
  const vector<long long>* absW = nullptr;

  // Reusable scratch buffers
  vector<int> order, cand, still, outBuf, vndQ;
  vector<char> inVndQ;
  vector<std::pair<double, int>> keys;

  // ---- Adaptive Penalty Squeeze Engine Buffers ----
  vector<PDyn> PD;
  vector<PRt> PR;
  vector<int> pActiveR, pInfeasR, pIpos, pTabu, pRouteTabu, pSeq;
  vector<char> pSeenCust;
  int pTotCapV = 0, pTotTwV = 0;
  double pAlphaCap = 1.0, pAlphaTw = 1.0;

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
    maxQ = 0;
    for (int k = 0; k < n; k++) {
      orig[k + 1] = ord[k].second;
      N[k + 1] = raw[ord[k].second];
      sumQ += N[k + 1].q;
      if (N[k + 1].q > 0 && N[k + 1].q < minQ) minQ = N[k + 1].q;
      if (N[k + 1].q > maxQ) maxQ = N[k + 1].q;
    }
    if (minQ == INT32_MAX) minQ = 1;
    if (maxQ <= 0) maxQ = 1;
    avgQ = std::max(1.0, (double)sumQ / std::max(1, n));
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

    // Preallocate SqueezeEngine buffers
    PD.assign(3 * n + 1, PDyn{0, 0, -1, 0, 0, H, 0, 0, 0});
    PR.assign(n, PRt{0, 0, 0, 0});
    pIpos.assign(n, -1);
    pTabu.assign(n + 1, 0);
    pRouteTabu.assign(n, 0);
    pSeenCust.assign(n + 1, 0);
    pSeq.reserve(256);

    setPhase(P.blink, P.cbar, P.lmax);
  }

  inline void markDirty(int i) {
    if (!dirtyFlag[i]) {
      dirtyFlag[i] = 1;
      dirty.push_back(i);
    }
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
    for (auto& [i, d] : jn) markDirty(i);
    for (auto& [r, v] : jr) markDirty(S(r));
  }

  void rollback() {
    for (auto& [i, d] : jn) D[i] = d;
    for (auto& [r, v] : jr) R[r] = v;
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
      if (i > n && ((i - n - 1) & 1) == 0)
        R[(i - n - 1) / 2] = bR[(i - n - 1) / 2];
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

  // ---- Fast Insertion with Precomputed Distances & Adaptive Best-Fit Packing ----
  int bestAfter = -1;
  int bestScore = INT32_MAX;

  inline void updateCapFlags() {
    if (maxRoutes <= 0) {
      capTight = false;
      capUltraTight = false;
      return;
    }
    double capTotal = (double)maxRoutes * (double)Q;
    capTight = ((double)sumQ > 0.88 * capTotal);
    double avgSlack = (capTotal - (double)sumQ) / (double)maxRoutes;
    capUltraTight = capTight && (avgSlack < (double)minQ * 1.15);
  }

  inline int packAdj(int r, int q) const {
    if (!capTight) return 0;
    int rem = Q - (R[r].load + q);
    if (rem >= minQ) return 0;
    int w = capUltraTight ? 3 : 1;
    return w * (rem - (minQ >> 1));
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

  bool findInsertion(int c, bool fastOnly = false, int forbidRoute = -1,
                     int forbidRoute2 = -1) {
    bestScore = INT32_MAX;
    bestAfter = -1;
    int q = N[c].q;

    // 1. Directed feasible predecessors u -> c (insert AFTER u)
    int pc = predCnt[c];
    const Nbr* pn = &predNbr[(size_t)c * Kd];
    for (int k = 0; k < pc; k++) {
      int u = pn[k].id, r = D[u].rt;
      if (r < 0 || r == forbidRoute || r == forbidRoute2 || R[r].load + q > Q) continue;
      considerKnownAfter(u, c, pn[k].d);
    }

    // 2. Directed feasible successors c -> v (insert BEFORE v)
    int sc = succCnt[c];
    const Nbr* sn = &succNbr[(size_t)c * Kd];
    for (int k = 0; k < sc; k++) {
      int v = sn[k].id, r = D[v].rt;
      if (r < 0 || r == forbidRoute || r == forbidRoute2 || R[r].load + q > Q) continue;
      considerKnownBefore(v, c, sn[k].d);
    }

    if (bestAfter >= 0 || fastOnly) return bestAfter >= 0;

    // 3. Fallback to spatio-temporal neighbor list
    const Nbr* nb = &nbr[(size_t)c * K];
    int lim = fleetMode ? K : std::min(P.gran, K);
    for (int k = 1; k < lim; k++) {
      int u = nb[k].id, r = D[u].rt;
      if (r < 0 || r == forbidRoute || r == forbidRoute2 || R[r].load + q > Q) continue;
      considerKnownBefore(u, c, nb[k].d);
      considerKnownAfter(u, c, nb[k].d);
    }
    if (bestAfter >= 0) return true;

    if (used < maxRoutes && forbidRoute < 0 && forbidRoute2 < 0) {
      bestAfter = S(peekFreeRoute());
      return true;
    }

    // 4. Compact O(used) active-route scan when uninserted
    bool doScan = fleetMode ? (absent.size() <= 16 || rng.real() < 0.15)
                            : (rng.real() < 0.08);
    if (doScan) {
      for (int r : activeR) {
        if (r == forbidRoute || r == forbidRoute2 || R[r].load + q > Q) continue;
        for (int a = S(r); a != T(r); a = D[a].nx) considerGeneric(a, c, r);
      }
    }
    return bestAfter >= 0;
  }

  // Deterministic (no-blink) insertion helper for squeezers
  bool findInsertionNoBlink(int c, bool fastOnly = false, int forbid1 = -1,
                            int forbid2 = -1) {
    int saved = blinkLeft;
    blinkLeft = 1 << 30;
    bool ok = findInsertion(c, fastOnly, forbid1, forbid2);
    blinkLeft = saved;
    return ok;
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

  // Inter-route Or-opt 1..P.seg; accepts route-eliminating moves even if delta >= 0!
  bool tryMove(int u, int w, int wuKnown = -1) {
    int r = D[w].rt, ru = D[u].rt;
    if (r < 0 || ru < 0 || r == ru) return false;
    int wu = wuKnown >= 0 ? wuKnown : dist(w, u);
    int t = std::max(D[w].E + N[w].s + wu, N[u].e);
    if (t > N[u].l) return false;
    int x = D[w].nx, p = D[u].pv;
    int v = u, load = R[r].load;
    int bestLen = 0, bestDelta = 0;
    bool bestDrops = false;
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
      }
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
    for (int i = 0; i < bestLen; i++) {
      insertAfter(seg[i], after);
      after = seg[i];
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

  // Exact intra-route 1-relocate
  bool tryIntraReloc(int u, int w, int wuKnown = -1) {
    int r = D[u].rt;
    if (r < 0 || D[w].rt != r || w == u || D[u].pv == w) return false;
    int p = D[u].pv, x = D[u].nx, y = D[w].nx;
    int wu = wuKnown >= 0 ? wuKnown : dist(w, u);
    int delta = dist(p, x) + wu + dist(u, y) - D[p].dn - D[u].dn - D[w].dn;
    if (delta >= 0) return false;

    bool uBeforeW = false, found = false;
    int z = x;
    for (int step = 0; step < 32 && z >= 0; step++, z = D[z].nx) {
      if (z == w) {
        uBeforeW = true;
        found = true;
        break;
      }
    }
    if (!found) {
      z = p;
      for (int step = 0; step < 32 && z >= 0; step++, z = D[z].pv) {
        if (z == w) {
          uBeforeW = false;
          found = true;
          break;
        }
      }
    }
    if (!found) return false;

    if (!uBeforeW) {
      int t = std::max(D[w].E + N[w].s + wu, N[u].e);
      if (t > N[u].l) return false;
      int prev = u;
      for (int q = y; q != u; q = D[q].nx) {
        int dq = (prev == u) ? dist(u, q) : D[prev].dn;
        t = std::max(t + N[prev].s + dq, N[q].e);
        if (t > N[q].l) return false;
        prev = q;
      }
      if (std::max(t + N[prev].s + dist(prev, x), N[x].e) > D[x].L) return false;
    } else {
      int t = std::max(D[p].E + N[p].s + dist(p, x), N[x].e);
      if (t > N[x].l) return false;
      int prev = x;
      for (int q = x; q != w;) {
        int nq = D[q].nx;
        t = std::max(t + N[q].s + D[q].dn, N[nq].e);
        if (t > N[nq].l) return false;
        q = nq;
        prev = q;
      }
      t = std::max(t + N[prev].s + wu, N[u].e);
      if (t > N[u].l) return false;
      if (std::max(t + N[u].s + dist(u, y), N[y].e) > D[y].L) return false;
    }
    remove(u);
    insertAfter(u, w);
    return true;
  }

  // Lean inline LS inside SA
  void leanLocalSearch(const vector<int>& who, int lim) {
    for (int u : who) {
      if (D[u].rt < 0) continue;
      int sc = std::min(lim, succCnt[u]);
      const Nbr* sn = &succNbr[(size_t)u * Kd];
      for (int k = 0; k < sc; k++) {
        int v = sn[k].id, d = sn[k].d;
        if (D[v].rt < 0) continue;
        if (D[v].rt == D[u].rt) {
          if (tryIntra2opt(u, v, d)) break;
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
        if (tryIntra2opt(u, v, d) || tryIntraReloc(v, u, d)) {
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
        if (tryIntraReloc(u, w, d)) {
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

  void fullVND(int lim = 16, double maxSec = 0.4) {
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

    size_t head = 0;
    int ops = 0;
    while (head < vndQ.size()) {
      if ((++ops & 255) == 0 && (g_stop || elapsed() - tStart > maxSec)) break;
      int u = vndQ[head++];
      inVndQ[u] = 0;
      if (D[u].rt < 0) continue;
      if (polishNodeFull(u, lim)) enqueueNbrs(u);
    }
    while (head < vndQ.size()) inVndQ[vndQ[head++]] = 0;

    // Explicit route-to-route merge check
    for (int idx = 0; idx < (int)activeR.size(); idx++) {
      int r1 = activeR[idx];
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

  // Targeted neighborhood VND around absent customers' routes (frees time slack fast!)
  void targetedCompress(const vector<int>& absList, double maxSec = 0.04) {
    if (absList.empty()) return;
    double tStart = elapsed();
    begin();
    vndQ.clear();
    int limN = std::min(16, K);
    for (int c : absList) {
      const Nbr* nb = &nbr[(size_t)c * K];
      for (int k = 1; k < limN; k++) {
        int r = D[nb[k].id].rt;
        if (r < 0 || ruined[r] == epoch) continue;
        ruined[r] = epoch;
        for (int u = D[S(r)].nx; u != T(r); u = D[u].nx) {
          if (!inVndQ[u]) {
            inVndQ[u] = 1;
            vndQ.push_back(u);
          }
        }
      }
    }
    size_t head = 0;
    int ops = 0;
    while (head < vndQ.size()) {
      if ((++ops & 63) == 0 && (g_stop || elapsed() - tStart > maxSec)) break;
      int u = vndQ[head++];
      inVndQ[u] = 0;
      if (D[u].rt < 0) continue;
      if (polishNodeFull(u, 14)) {
        if (isCust(u) && !inVndQ[u] && D[u].rt >= 0) inVndQ[u] = 1, vndQ.push_back(u);
        int pu = D[u].pv, nu = D[u].nx;
        if (isCust(pu) && !inVndQ[pu]) inVndQ[pu] = 1, vndQ.push_back(pu);
        if (isCust(nu) && !inVndQ[nu]) inVndQ[nu] = 1, vndQ.push_back(nu);
      }
    }
    while (head < vndQ.size()) inVndQ[vndQ[head++]] = 0;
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
    } else if (capTight && m > 1 && rng.real() < 0.40) {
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

  // ---- Guided Ejection Search & 2-Step Squeezing Operators ----

  // Exact forward check of route r if customer u is removed and c is inserted after a1
  // (where u != a1 and u != D[a1].nx).
  bool checkRouteRemoveInsert(int r, int u, int a1, int c) const {
    if (R[r].load - N[u].q + N[c].q > Q) return false;
    int t = N[0].e;
    int prev = S(r);
    for (int v = D[S(r)].nx;; v = D[v].nx) {
      if (v == u) continue;
      int d = (prev == D[v].pv) ? D[prev].dn : dist(prev, v);
      t = std::max(t + N[prev].s + d, N[v].e);
      if (t > N[v].l) return false;
      prev = v;
      if (v == a1) {
        int dc = dist(prev, c);
        t = std::max(t + N[prev].s + dc, N[c].e);
        if (t > N[c].l) return false;
        prev = c;
      }
      if (v == T(r)) break;
    }
    return true;
  }

  // Enhanced 1-step squeeze: in-place OR decoupled capacity-freeing ejection
  bool trySqueeze1(int c) {
    int qc = N[c].q;
    int lim = std::min(24, K);
    const Nbr* nb = &nbr[(size_t)c * K];
    for (int z = 1; z < lim; z++) {
      int u = nb[z].id, r = D[u].rt;
      if (r < 0) continue;
      if (R[r].load - N[u].q + qc <= Q) {
        int a = D[u].pv, b = D[u].nx;
        int tc = std::max(D[a].E + N[a].s + dist(a, c), N[c].e);
        if (tc <= N[c].l && std::max(tc + N[c].s + dist(c, b), N[b].e) <= D[b].L) {
          if (findInsertionNoBlink(u, true, r)) {
            int dest = bestAfter;
            remove(u);
            insertAfter(c, a);
            insertAfter(u, dest);
            return true;
          }
        }
      }
    }
    // Decoupled 1-step squeeze when capacity-tight: c fits TW after a1, eject another u in r
    if (capTight) {
      int pc = std::min(12, predCnt[c]);
      const Nbr* pn = &predNbr[(size_t)c * Kd];
      for (int k = 0; k < pc; k++) {
        int a1 = pn[k].id, r = D[a1].rt;
        if (r < 0) continue;
        int need = R[r].load + qc - Q;
        if (need <= 0 || need > maxQ) continue;
        int b1 = D[a1].nx;
        int tc = std::max(D[a1].E + N[a1].s + pn[k].d, N[c].e);
        if (tc > N[c].l || std::max(tc + N[c].s + dist(c, b1), N[b1].e) > D[b1].L)
          continue;
        for (int u = D[S(r)].nx; u != T(r); u = D[u].nx) {
          if (u == a1 || u == b1 || N[u].q < need) continue;
          if (!findInsertionNoBlink(u, true, r)) continue;
          int dest = bestAfter;
          if (!checkRouteRemoveInsert(r, u, a1, c)) continue;
          remove(u);
          insertAfter(c, a1);
          insertAfter(u, dest);
          return true;
        }
      }
    }
    return false;
  }

  // True 2-Step Chain Squeeze: c -> r1 (eject u) -> r2 (eject v) -> r3 (direct fit)
  // All 3 routes r1, r2, r3 are pairwise distinct, guaranteeing exact feasibility!
  bool trySqueeze2(int c) {
    struct Step1 {
      int score, r1, a1, u;
      bool inPlace;
    };
    Step1 cands[16];
    int nc = 0;
    int qc = N[c].q;

    // Gather in-place Step-1 replacements for c
    int lim = std::min(28, K);
    const Nbr* nb = &nbr[(size_t)c * K];
    for (int z = 1; z < lim && nc < 12; z++) {
      int u = nb[z].id, r1 = D[u].rt;
      if (r1 < 0 || R[r1].load - N[u].q + qc > Q) continue;
      int a1 = D[u].pv, b1 = D[u].nx;
      int tc = std::max(D[a1].E + N[a1].s + dist(a1, c), N[c].e);
      if (tc > N[c].l || std::max(tc + N[c].s + dist(c, b1), N[b1].e) > D[b1].L)
        continue;
      int sc = capTight ? N[u].q : -(N[u].l - N[u].e);
      cands[nc++] = {sc, r1, a1, u, true};
    }

    // In cap-tight regimes, also gather decoupled bucket-brigade candidates (smallest valid q_u)
    if (capTight && nc < 14) {
      int pc = std::min(10, predCnt[c]);
      const Nbr* pn = &predNbr[(size_t)c * Kd];
      for (int k = 0; k < pc && nc < 16; k++) {
        int a1 = pn[k].id, r1 = D[a1].rt;
        if (r1 < 0) continue;
        int need = R[r1].load + qc - Q;
        if (need <= 0 || need > maxQ) continue;
        int b1 = D[a1].nx;
        int tc = std::max(D[a1].E + N[a1].s + pn[k].d, N[c].e);
        if (tc > N[c].l || std::max(tc + N[c].s + dist(c, b1), N[b1].e) > D[b1].L)
          continue;
        int bestU = -1, bestUq = INT32_MAX;
        for (int u = D[S(r1)].nx; u != T(r1); u = D[u].nx) {
          if (u == a1 || u == b1) continue;
          if (N[u].q >= need && N[u].q < bestUq) {
            bestUq = N[u].q;
            bestU = u;
          }
        }
        if (bestU > 0 && checkRouteRemoveInsert(r1, bestU, a1, c)) {
          cands[nc++] = {bestUq, r1, a1, bestU, false};
        }
      }
    }
    if (nc == 0) return false;
    std::sort(cands, cands + nc,
              [](const Step1& x, const Step1& y) { return x.score < y.score; });

    int try1 = std::min(nc, 8);
    for (int i = 0; i < try1; i++) {
      int r1 = cands[i].r1, a1 = cands[i].a1, u = cands[i].u;
      // Fast 1-step check first
      if (findInsertionNoBlink(u, true, r1)) {
        int dest = bestAfter;
        remove(u);
        insertAfter(c, a1);
        insertAfter(u, dest);
        return true;
      }
      // Step 2: u replaces v in r2 != r1, and v directly fits in r3 != r1, r2
      int qu = N[u].q;
      int ulim = std::min(24, K);
      const Nbr* unb = &nbr[(size_t)u * K];
      int tried2 = 0;
      for (int j = 1; j < ulim && tried2 < 8; j++) {
        int v = unb[j].id, r2 = D[v].rt;
        if (r2 < 0 || r2 == r1) continue;
        if (capTight && N[v].q >= qu) continue;  // enforce strict demand reduction
        if (R[r2].load - N[v].q + qu > Q) continue;
        int a2 = D[v].pv, b2 = D[v].nx;
        int tu = std::max(D[a2].E + N[a2].s + dist(a2, u), N[u].e);
        if (tu > N[u].l || std::max(tu + N[u].s + dist(u, b2), N[b2].e) > D[b2].L)
          continue;
        tried2++;
        if (findInsertionNoBlink(v, true, r1, r2)) {
          int dest3 = bestAfter;
          remove(u);
          insertAfter(c, a1);
          remove(v);
          insertAfter(u, a2);
          insertAfter(v, dest3);
          return true;
        }
      }
    }
    return false;
  }

  // Feasible Capacity-Slack Consolidating 1-1 Swaps around absent customer c:
  // Picks a TW-compatible neighbor route r and repeatedly performs feasible 1-1 swaps
  // transferring load OUT of r into surrounding routes' tiny slacks until c fits in r!
  bool tryCapFreeSwap(int c) {
    int qc = N[c].q;
    int pc = std::min(16, predCnt[c]);
    const Nbr* pn = &predNbr[(size_t)c * Kd];
    for (int k = 0; k < pc; k++) {
      int a = pn[k].id, r = D[a].rt;
      if (r < 0) continue;
      int need = R[r].load + qc - Q;
      if (need <= 0 || need > maxQ) continue;
      int b = D[a].nx;
      int tc = std::max(D[a].E + N[a].s + pn[k].d, N[c].e);
      if (tc > N[c].l || std::max(tc + N[c].s + dist(c, b), N[b].e) > D[b].L)
        continue;

      // Try up to 3 cumulative feasible load-shedding 1-1 swaps out of route r!
      int swapsDone = 0;
      while (R[r].load + qc > Q && swapsDone < 3) {
        int curNeed = R[r].load + qc - Q;
        bool moved = false;
        int bestU = -1, bestV = -1, bestGain = 0;
        for (int u = D[S(r)].nx; u != T(r); u = D[u].nx) {
          int qu = N[u].q;
          if (qu <= minQ) continue;
          int pu = D[u].pv, nu = D[u].nx;
          const Nbr* unb = &nbr[(size_t)u * K];
          int ulim = std::min(18, K);
          for (int j = 1; j < ulim; j++) {
            int v = unb[j].id, r2 = D[v].rt;
            if (r2 < 0 || r2 == r) continue;
            int qv = N[v].q;
            int gain = qu - qv;
            if (gain <= bestGain) continue;
            if (R[r2].load + gain > Q) continue;
            int pv = D[v].pv, nv = D[v].nx;
            int tv = std::max(D[pu].E + N[pu].s + dist(pu, v), N[v].e);
            if (tv > N[v].l || std::max(tv + N[v].s + dist(v, nu), N[nu].e) > D[nu].L)
              continue;
            int tu = std::max(D[pv].E + N[pv].s + dist(pv, u), N[u].e);
            if (tu > N[u].l || std::max(tu + N[u].s + dist(u, nv), N[nv].e) > D[nv].L)
              continue;
            bestGain = gain;
            bestU = u;
            bestV = v;
            if (bestGain >= curNeed) break;
          }
          if (bestGain >= curNeed) break;
        }
        if (bestU > 0) {
          int pu = D[bestU].pv, pv = D[bestV].pv;
          remove(bestU);
          remove(bestV);
          insertAfter(bestV, pu);
          insertAfter(bestU, pv);
          swapsDone++;
          moved = true;
        }
        if (!moved) break;
      }

      if (R[r].load + qc <= Q) {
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
      }
      if (swapsDone > 0) return false;  // caller can still keep consolidated slack or rollback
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

  // ============================================================================
  // Adaptive-Penalty Infeasible Squeeze Engine (Nagata-Braysy O(1) Time-Warp)
  // ============================================================================

  inline void pInfeasAdd(int r) {
    if (pIpos[r] >= 0) return;
    pIpos[r] = (int)pInfeasR.size();
    pInfeasR.push_back(r);
  }
  inline void pInfeasDel(int r) {
    int p = pIpos[r];
    if (p < 0) return;
    int top = pInfeasR.back();
    pInfeasR[p] = top;
    pIpos[top] = p;
    pInfeasR.pop_back();
    pIpos[r] = -1;
  }

  void pRecomputeRoute(int r) {
    pTotCapV -= PR[r].capV;
    pTotTwV -= PR[r].twV;
    int sr = S(r), tr = T(r);
    PD[sr].rt = r;
    PD[sr].pv = -1;
    PD[sr].Ef = N[0].e;
    PD[sr].TWf = 0;
    PD[sr].prefQ = 0;
    int cur = sr;
    int cnt = 0, load = 0;
    while (true) {
      int nx = PD[cur].nx;
      int d = (cur == sr && nx == tr) ? 0 : dist(cur, nx);
      PD[cur].dn = d;
      PD[nx].pv = cur;
      PD[nx].rt = r;
      int arr = PD[cur].Ef + N[cur].s + d;
      int tw = arr > N[nx].l ? arr - N[nx].l : 0;
      PD[nx].TWf = PD[cur].TWf + tw;
      PD[nx].Ef = arr < N[nx].e ? N[nx].e : (arr > N[nx].l ? N[nx].l : arr);
      if (nx == tr) {
        PD[nx].nx = -1;
        PD[nx].dn = 0;
        PD[nx].prefQ = load;
        break;
      }
      cnt++;
      load += N[nx].q;
      PD[nx].prefQ = load;
      cur = nx;
    }

    PD[tr].Lb = H;
    PD[tr].TWb = 0;
    cur = tr;
    while (cur != sr) {
      int pv = PD[cur].pv;
      int dep = PD[cur].Lb - PD[pv].dn - N[pv].s;
      int tw = dep < N[pv].e ? N[pv].e - dep : 0;
      PD[pv].TWb = PD[cur].TWb + tw;
      PD[pv].Lb = dep > N[pv].l ? N[pv].l : (dep < N[pv].e ? N[pv].e : dep);
      cur = pv;
    }

    PR[r].cnt = cnt;
    PR[r].load = load;
    PR[r].capV = load > Q ? load - Q : 0;
    PR[r].twV = PD[tr].TWf;
    pTotCapV += PR[r].capV;
    pTotTwV += PR[r].twV;
    if (PR[r].capV > 0 || PR[r].twV > 0)
      pInfeasAdd(r);
    else
      pInfeasDel(r);
  }

  void pLoadFromSolver() {
    for (int r : pInfeasR) pIpos[r] = -1;
    pInfeasR.clear();
    pActiveR = activeR;
    pTotCapV = 0;
    pTotTwV = 0;
    for (int i = 1; i <= n; i++) PD[i].rt = -1;
    for (int r : pActiveR) {
      int sr = S(r), tr = T(r);
      int cur = sr;
      while (true) {
        PD[cur].nx = D[cur].nx;
        PD[cur].pv = D[cur].pv;
        PD[cur].rt = r;
        PD[cur].dn = D[cur].dn;
        if (cur == tr) break;
        cur = D[cur].nx;
      }
      PR[r].capV = 0;
      PR[r].twV = 0;
      pRecomputeRoute(r);
    }
  }

  inline int pEvalRemoveTW(int u) const {
    int p = PD[u].pv, x = PD[u].nx, r = PD[u].rt;
    int dpx = (p == S(r) && x == T(r)) ? 0 : dist(p, x);
    int arr = PD[p].Ef + N[p].s + dpx;
    int tw = arr > PD[x].Lb ? arr - PD[x].Lb : 0;
    return (PD[p].TWf + PD[x].TWb + tw) - PR[r].twV;
  }

  inline int pEvalInsertTW(int a, int c, int ac, int& cbOut) const {
    int b = PD[a].nx, r = PD[a].rt;
    int arr = PD[a].Ef + N[a].s + ac;
    int tw1 = arr > N[c].l ? arr - N[c].l : 0;
    int ec = arr < N[c].e ? N[c].e : (arr > N[c].l ? N[c].l : arr);
    int cb = dist(c, b);
    cbOut = cb;
    int arr2 = ec + N[c].s + cb;
    int tw2 = arr2 > PD[b].Lb ? arr2 - PD[b].Lb : 0;
    return (PD[a].TWf + PD[b].TWb + tw1 + tw2) - PR[r].twV;
  }

  inline int pEvalReplace1TW(int u, int v, int& d1Out, int& d2Out) const {
    int p = PD[u].pv, x = PD[u].nx, r = PD[u].rt;
    int d1 = dist(p, v), d2 = dist(v, x);
    d1Out = d1;
    d2Out = d2;
    int arr = PD[p].Ef + N[p].s + d1;
    int tw1 = arr > N[v].l ? arr - N[v].l : 0;
    int ev = arr < N[v].e ? N[v].e : (arr > N[v].l ? N[v].l : arr);
    int arr2 = ev + N[v].s + d2;
    int tw2 = arr2 > PD[x].Lb ? arr2 - PD[x].Lb : 0;
    return (PD[p].TWf + PD[x].TWb + tw1 + tw2) - PR[r].twV;
  }

  // Insert unrouted customer c into PD at minimum-penalty position
  bool pInsertMinPen(int c, double aCap, double aTw, double aDist) {
    int qc = N[c].q;
    double bestSc = 1e300;
    int bestA = -1;

    auto evalA = [&](int a, int ac) {
      int r = PD[a].rt;
      if (r < 0) return;
      int cb = 0;
      int dTw = pEvalInsertTW(a, c, ac, cb);
      int nCap = std::max(0, PR[r].load + qc - Q);
      int dCap = nCap - PR[r].capV;
      int dDist = ac + cb - PD[a].dn;
      double sc = aCap * dCap + aTw * dTw + aDist * dDist;
      if (sc < bestSc) {
        bestSc = sc;
        bestA = a;
      }
    };

    int pc = predCnt[c];
    const Nbr* pn = &predNbr[(size_t)c * Kd];
    for (int k = 0; k < pc; k++) {
      int u = pn[k].id;
      if (PD[u].rt >= 0) evalA(u, pn[k].d);
    }
    int sc = succCnt[c];
    const Nbr* sn = &succNbr[(size_t)c * Kd];
    for (int k = 0; k < sc; k++) {
      int v = sn[k].id;
      if (PD[v].rt >= 0) {
        int a = PD[v].pv;
        evalA(a, dist(a, c));
      }
    }
    int nl = std::min(40, K);
    const Nbr* nb = &nbr[(size_t)c * K];
    for (int k = 1; k < nl; k++) {
      int u = nb[k].id;
      if (PD[u].rt < 0) continue;
      evalA(u, nb[k].d);
      int a = PD[u].pv;
      evalA(a, dist(a, c));
    }

    // Fallback scan of active routes if nothing found or best has huge violation
    if (bestA < 0) {
      for (int r : pActiveR) {
        if (!PR[r].cnt) continue;
        for (int a = S(r); a != T(r); a = PD[a].nx) evalA(a, dist(a, c));
      }
    }
    if (bestA < 0) return false;

    int b = PD[bestA].nx, r = PD[bestA].rt;
    PD[bestA].nx = c;
    PD[c].pv = bestA;
    PD[c].nx = b;
    PD[b].pv = c;
    PD[c].rt = r;
    pRecomputeRoute(r);
    return true;
  }

  // Independent exact verifier + importer from SqueezeEngine back to Solver
  // (MUST be called outside any open begin()/commit() transaction!)
  bool pVerifyAndImport(const vector<int>& remainingAbs) {
    if (pTotCapV != 0 || pTotTwV != 0) return false;

    std::fill(pSeenCust.begin(), pSeenCust.end(), 0);
    for (int c : remainingAbs) {
      if (!isCust(c) || pSeenCust[c]) return false;
      pSeenCust[c] = 2;  // marked absent
    }

    int routeCount = 0;
    long long checkTotal = 0;
    for (int r : pActiveR) {
      if (PR[r].cnt == 0) continue;
      routeCount++;
      int sr = S(r), tr = T(r);
      int t = N[0].e, prev = sr, load = 0, cnt = 0;
      for (int v = PD[sr].nx; v != tr; v = PD[v].nx) {
        if (!isCust(v) || pSeenCust[v]) return false;
        pSeenCust[v] = 1;
        int d = dist(prev, v);
        checkTotal += d;
        t = std::max(t + N[prev].s + d, N[v].e);
        if (t > N[v].l) return false;
        load += N[v].q;
        if (load > Q) return false;
        cnt++;
        prev = v;
      }
      int dend = dist(prev, tr);
      checkTotal += dend;
      if (t + N[prev].s + dend > H) return false;
      if (cnt != PR[r].cnt || load != PR[r].load) return false;
    }
    if (routeCount > maxRoutes) return false;
    for (int i = 1; i <= n; i++) {
      if (pSeenCust[i] == 0) return false;
    }

    // Passed 100% independent verification! Now import cleanly into Solver.
    int maxRId = std::max(nextRouteId, bNextRouteId);
    for (int r : pActiveR)
      if (r + 1 > maxRId) maxRId = r + 1;
    nextRouteId = maxRId;

    for (int i = 1; i <= n; i++) {
      markDirty(i);
      D[i] = Dyn{0, 0, -1, 0, H, 0};
    }
    for (int r = 0; r < nextRouteId; r++) {
      markDirty(S(r));
      markDirty(T(r));
      D[S(r)] = Dyn{T(r), -1, r, N[0].e, H, 0};
      D[T(r)] = Dyn{-1, S(r), r, N[0].e, H, 0};
      R[r] = Rt{0, 0};
      fpos[r] = -1;
      apos[r] = -1;
    }
    activeR.clear();
    freeR.clear();

    vector<char> usedR(nextRouteId, 0);
    for (int r : pActiveR) {
      if (PR[r].cnt == 0) continue;
      usedR[r] = 1;
      apos[r] = (int)activeR.size();
      activeR.push_back(r);
      int sr = S(r), tr = T(r);
      int cur = sr;
      while (true) {
        int nx = PD[cur].nx;
        D[cur].nx = nx;
        D[cur].pv = PD[cur].pv;
        D[cur].rt = r;
        D[cur].dn = PD[cur].dn;
        D[cur].E = PD[cur].Ef;
        D[cur].L = PD[cur].Lb;
        if (cur == tr) break;
        cur = nx;
      }
      R[r] = Rt{PR[r].load, PR[r].cnt};
    }
    for (int r = 0; r < nextRouteId; r++) {
      if (!usedR[r]) {
        fpos[r] = (int)freeR.size();
        freeR.push_back(r);
      }
    }
    used = (int)activeR.size();
    total = checkTotal;
    absent = remainingAbs;
    return true;
  }

  // Run adaptive-penalty tabu descent on PD to drive (pTotCapV, pTotTwV) -> (0, 0)
  bool pRunTabu(int maxSteps, double maxSec) {
    if (pTotCapV == 0 && pTotTwV == 0) return true;
    double tStart = elapsed();
    double baseCap = 1.0 / std::max(1.0, avgQ);
    double baseTw = 1.0 / std::max(1.0, (double)H * 0.04);
    double wCap = capTight ? 1.5 : 1.0;
    double wTw = capTight ? 1.5 : 1.5;
    double aDist = 0.0005 / std::max(1.0, (double)H * 0.02);

    std::fill(pTabu.begin(), pTabu.end(), 0);
    std::fill(pRouteTabu.begin(), pRouteTabu.end(), 0);
    double bestNorm = pTotCapV * baseCap + pTotTwV * baseTw;

    enum MoveType { MV_NONE = 0, MV_RELOC, MV_SWAP11, MV_SWAP21, MV_2OPTS, MV_INTRA_REL, MV_INTRA_2OPT };

    for (int step = 1; step <= maxSteps; step++) {
      if (pTotCapV == 0 && pTotTwV == 0) return true;
      if ((step & 15) == 0 && (g_stop || elapsed() - tStart > maxSec)) break;
      if (pInfeasR.empty()) break;

      // Adaptive penalty weights
      if ((step & 7) == 0) {
        if (pTotCapV > 0 && pTotTwV == 0) {
          wCap = std::min(wCap * 1.22, 40.0);
          wTw = std::max(wTw * 0.88, 0.30);
        } else if (pTotTwV > 0 && pTotCapV == 0) {
          wTw = std::min(wTw * 1.22, 40.0);
          wCap = std::max(wCap * 0.88, 0.30);
        } else if (pTotCapV > 0 && pTotTwV > 0) {
          if (pTotCapV * baseCap > pTotTwV * baseTw)
            wCap = std::min(wCap * 1.12, 40.0);
          else
            wTw = std::min(wTw * 1.12, 40.0);
        }
      }
      double aCap = wCap * baseCap;
      double aTw = wTw * baseTw;

      // Pick infeasible route: 50% smallest violation (extinguish fast), 50% random (diffuse)
      int r = pInfeasR[0];
      if (pInfeasR.size() > 1) {
        if (step & 1) {
          r = pInfeasR[rng.below((int)pInfeasR.size())];
        } else {
          double bestV = 1e300;
          for (int candR : pInfeasR) {
            double v = PR[candR].capV * baseCap + PR[candR].twV * baseTw;
            if (v < bestV) bestV = v, r = candR;
          }
        }
      }

      MoveType bType = MV_NONE, fbType = MV_NONE;
      int bA = -1, bB = -1, fbA = -1, fbB = -1;
      double bSc = 1e300, fbSc = 1e300;

      auto offer = [&](MoveType tp, int arg1, int arg2, int dCap, int dTw, int dDist,
                       bool isTabu) {
        int nCap = pTotCapV + dCap;
        int nTw = pTotTwV + dTw;
        double sc = aCap * dCap + aTw * dTw + aDist * dDist + 1e-6 * rng.real();
        bool feasible = (nCap == 0 && nTw == 0);
        double norm = nCap * baseCap + nTw * baseTw;
        bool asp = feasible || (norm < bestNorm - 1e-9);
        if (!isTabu || asp) {
          if (feasible) sc -= 1e9;
          if (sc < bSc) {
            bSc = sc;
            bType = tp;
            bA = arg1;
            bB = arg2;
          }
        } else {
          if (sc < fbSc) {
            fbSc = sc;
            fbType = tp;
            fbA = arg1;
            fbB = arg2;
          }
        }
      };

      bool rCapOnly = (PR[r].capV > 0 && PR[r].twV == 0);
      int rCapV = PR[r].capV, rLoad = PR[r].load;

      // Scan every customer u on infeasible route r
      for (int u = PD[S(r)].nx; u != T(r); u = PD[u].nx) {
        int qu = N[u].q;
        int remCap1 = std::max(0, rLoad - qu - Q) - rCapV;
        int remTw1 = pEvalRemoveTW(u);
        int pu = PD[u].pv, nu = PD[u].nx;
        int remDist1 = ((pu == S(r) && nu == T(r)) ? 0 : dist(pu, nu)) - PD[pu].dn - PD[u].dn;
        bool uTabu = (pTabu[u] > step);

        // 1. Inter-route Relocate OUT (u -> after w in r2 != r)
        int pc = std::min(18, predCnt[u]);
        const Nbr* pn = &predNbr[(size_t)u * Kd];
        for (int k = 0; k < pc; k++) {
          int w = pn[k].id, r2 = PD[w].rt;
          if (r2 < 0 || r2 == r) continue;
          int dCap2 = std::max(0, PR[r2].load + qu - Q) - PR[r2].capV;
          if (rCapOnly && (remCap1 >= 0 || remCap1 + dCap2 > 25)) continue;
          int cb = 0;
          int dTw2 = pEvalInsertTW(w, u, pn[k].d, cb);
          int dDist = remDist1 + pn[k].d + cb - PD[w].dn;
          bool rTabu = (dCap2 > 0 || dTw2 > 0) && (pRouteTabu[r2] > step);
          offer(MV_RELOC, u, w, remCap1 + dCap2, remTw1 + dTw2, dDist, uTabu || rTabu);
        }
        int sc = std::min(18, succCnt[u]);
        const Nbr* sn = &succNbr[(size_t)u * Kd];
        for (int k = 0; k < sc; k++) {
          int v = sn[k].id, r2 = PD[v].rt;
          if (r2 < 0 || r2 == r) continue;
          int dCap2 = std::max(0, PR[r2].load + qu - Q) - PR[r2].capV;
          if (rCapOnly && (remCap1 >= 0 || remCap1 + dCap2 > 25)) continue;
          int w = PD[v].pv;
          int wu = dist(w, u);
          int cb = 0;
          int dTw2 = pEvalInsertTW(w, u, wu, cb);
          int dDist = remDist1 + wu + cb - PD[w].dn;
          bool rTabu = (dCap2 > 0 || dTw2 > 0) && (pRouteTabu[r2] > step);
          offer(MV_RELOC, u, w, remCap1 + dCap2, remTw1 + dTw2, dDist, uTabu || rTabu);
        }

        // 2. Inter-route 1-1 Swap (u in r <-> v in r2 != r)
        int nl = std::min(24, K);
        const Nbr* nb = &nbr[(size_t)u * K];
        for (int k = 1; k < nl; k++) {
          int v = nb[k].id, r2 = PD[v].rt;
          if (r2 < 0 || r2 == r) continue;
          int qv = N[v].q;
          if (rCapOnly && PR[r2].twV == 0 && qv >= qu) continue;
          int dCap1 = std::max(0, rLoad - qu + qv - Q) - rCapV;
          int dCap2 = std::max(0, PR[r2].load - qv + qu - Q) - PR[r2].capV;
          if (rCapOnly && (dCap1 >= 0 || dCap1 + dCap2 > 25)) continue;
          int d1, d2, d3, d4;
          int dTw1 = pEvalReplace1TW(u, v, d1, d2);
          int dTw2 = pEvalReplace1TW(v, u, d3, d4);
          int pv = PD[v].pv;
          int dDist = d1 + d2 + d3 + d4 - PD[pu].dn - PD[u].dn - PD[pv].dn - PD[v].dn;
          bool rTabu = (dCap2 > 0 || dTw2 > 0) && (pRouteTabu[r2] > step);
          offer(MV_SWAP11, u, v, dCap1 + dCap2, dTw1 + dTw2, dDist,
                uTabu || (pTabu[v] > step) || rTabu);
        }

        // Extra capacity-reducing 1-1 swaps via directed TW-compatible neighbors
        if (rCapV > 0) {
          int pc2 = std::min(12, predCnt[u]);
          for (int k = 0; k < pc2; k++) {
            int v = pn[k].id, r2 = PD[v].rt;
            if (r2 < 0 || r2 == r || N[v].q >= qu) continue;
            int qv = N[v].q;
            int dCap1 = std::max(0, rLoad - qu + qv - Q) - rCapV;
            int dCap2 = std::max(0, PR[r2].load - qv + qu - Q) - PR[r2].capV;
            if (rCapOnly && (dCap1 >= 0 || dCap1 + dCap2 > 25)) continue;
            int d1, d2, d3, d4;
            int dTw1 = pEvalReplace1TW(u, v, d1, d2);
            int dTw2 = pEvalReplace1TW(v, u, d3, d4);
            int pv = PD[v].pv;
            int dDist = d1 + d2 + d3 + d4 - PD[pu].dn - PD[u].dn - PD[pv].dn - PD[v].dn;
            bool rTabu = (dCap2 > 0 || dTw2 > 0) && (pRouteTabu[r2] > step);
            offer(MV_SWAP11, u, v, dCap1 + dCap2, dTw1 + dTw2, dDist,
                  uTabu || (pTabu[v] > step) || rTabu);
          }
        }

        // 3. Inter-route 2-1 Swap ((u, u2) in r <-> v in r2) when capacity-overloaded
        if (rCapV > 0 && isCust(nu)) {
          int u2 = nu;
          int qu12 = qu + N[u2].q;
          int nu2 = PD[u2].nx;
          int nl2 = std::min(10, K);
          for (int k = 1; k < nl2; k++) {
            int v = nb[k].id, r2 = PD[v].rt;
            if (r2 < 0 || r2 == r) continue;
            int shift = qu12 - N[v].q;
            if (shift <= 0) continue;
            int dCap1 = std::max(0, rLoad - shift - Q) - rCapV;
            int dCap2 = std::max(0, PR[r2].load + shift - Q) - PR[r2].capV;
            if (rCapOnly && (dCap1 >= 0 || dCap1 + dCap2 > 25)) continue;
            // O(1) TW of r1: pu -> v -> nu2
            int d1 = dist(pu, v), d2 = dist(v, nu2);
            int arr = PD[pu].Ef + N[pu].s + d1;
            int tw1a = arr > N[v].l ? arr - N[v].l : 0;
            int ev = arr < N[v].e ? N[v].e : (arr > N[v].l ? N[v].l : arr);
            int arr2 = ev + N[v].s + d2;
            int tw1b = arr2 > PD[nu2].Lb ? arr2 - PD[nu2].Lb : 0;
            int dTw1 = (PD[pu].TWf + PD[nu2].TWb + tw1a + tw1b) - PR[r].twV;
            // O(1) TW of r2: pv -> u -> u2 -> nv
            int pv = PD[v].pv, nv = PD[v].nx;
            int d3 = dist(pv, u), d4 = PD[u].dn, d5 = dist(u2, nv);
            int a1 = PD[pv].Ef + N[pv].s + d3;
            int t2a = a1 > N[u].l ? a1 - N[u].l : 0;
            int eu = a1 < N[u].e ? N[u].e : (a1 > N[u].l ? N[u].l : a1);
            int a2 = eu + N[u].s + d4;
            int t2b = a2 > N[u2].l ? a2 - N[u2].l : 0;
            int eu2 = a2 < N[u2].e ? N[u2].e : (a2 > N[u2].l ? N[u2].l : a2);
            int a3 = eu2 + N[u2].s + d5;
            int t2c = a3 > PD[nv].Lb ? a3 - PD[nv].Lb : 0;
            int dTw2 = (PD[pv].TWf + PD[nv].TWb + t2a + t2b + t2c) - PR[r2].twV;
            int dDist = (d1 + d2 + d3 + d4 + d5) -
                        (PD[pu].dn + PD[u].dn + PD[u2].dn + PD[pv].dn + PD[v].dn);
            offer(MV_SWAP21, u, v, dCap1 + dCap2, dTw1 + dTw2, dDist,
                  uTabu || (pTabu[u2] > step) || (pTabu[v] > step));
          }
        }

        // 4. Inter-route 2-opt* (both a=u -> d and a -> d=u)
        int sc2 = std::min(12, succCnt[u]);
        for (int k = 0; k < sc2; k++) {
          int d = sn[k].id, r2 = PD[d].rt;
          if (r2 < 0 || r2 == r) continue;
          int a = u, b = PD[a].nx, c = PD[d].pv;
          bool e1 = (b == T(r));
          bool dropR2 = (e1 && c == S(r2));
          int p1 = PD[a].prefQ, s1 = rLoad - p1;
          int p2 = PD[c].prefQ, s2 = PR[r2].load - p2;
          int dCap1 = std::max(0, p1 + s2 - Q) - rCapV;
          int dCap2 = std::max(0, p2 + s1 - Q) - PR[r2].capV;
          if (rCapOnly && (dCap1 >= 0 || dCap1 + dCap2 > 25)) continue;
          int ad = sn[k].d;
          int tw1 = PD[a].TWf + PD[d].TWb +
                    std::max(0, PD[a].Ef + N[a].s + ad - PD[d].Lb);
          int cb = dropR2 ? 0 : dist(c, b);
          int tw2 = dropR2 ? 0
                           : (PD[c].TWf + PD[b].TWb +
                              std::max(0, PD[c].Ef + N[c].s + cb - PD[b].Lb));
          int dTw = (tw1 + tw2) - (PR[r].twV + PR[r2].twV);
          int dDist = ad + cb - PD[a].dn - PD[c].dn;
          offer(MV_2OPTS, a, d, dCap1 + dCap2, dTw, dDist, uTabu || (pTabu[d] > step));
        }
        int pc3 = std::min(12, predCnt[u]);
        for (int k = 0; k < pc3; k++) {
          int a = pn[k].id, r1 = PD[a].rt;
          if (r1 < 0 || r1 == r) continue;
          int d = u, b = PD[a].nx, c = PD[d].pv;
          bool e1 = (b == T(r1));
          bool dropR2 = (e1 && c == S(r));
          int p1 = PD[a].prefQ, s1 = PR[r1].load - p1;
          int p2 = PD[c].prefQ, s2 = rLoad - p2;
          int dCap1 = std::max(0, p1 + s2 - Q) - PR[r1].capV;
          int dCap2 = std::max(0, p2 + s1 - Q) - rCapV;
          if (rCapOnly && (dCap2 >= 0 || dCap1 + dCap2 > 25)) continue;
          int ad = pn[k].d;
          int tw1 = PD[a].TWf + PD[d].TWb +
                    std::max(0, PD[a].Ef + N[a].s + ad - PD[d].Lb);
          int cb = dropR2 ? 0 : dist(c, b);
          int tw2 = dropR2 ? 0
                           : (PD[c].TWf + PD[b].TWb +
                              std::max(0, PD[c].Ef + N[c].s + cb - PD[b].Lb));
          int dTw = (tw1 + tw2) - (PR[r1].twV + PR[r].twV);
          int dDist = ad + cb - PD[a].dn - PD[c].dn;
          offer(MV_2OPTS, a, d, dCap1 + dCap2, dTw, dDist, uTabu || (pTabu[a] > step));
        }
      }

      // 5. Intra-route Relocate & Intra-route 2-opt when route r has TW violation!
      if (PR[r].twV > 0 && PR[r].cnt >= 2) {
        pSeq.clear();
        for (int v = S(r);; v = PD[v].nx) {
          pSeq.push_back(v);
          if (v == T(r)) break;
        }
        int m = (int)pSeq.size() - 2;
        int win = std::min(14, m);

        // Intra-route 2-opt: reverse pSeq[i..j]
        for (int i = 1; i <= m; i++) {
          int a = pSeq[i - 1];
          int b = pSeq[i];
          int jMax = std::min(m, i + win);
          for (int j = i + 1; j <= jMax; j++) {
            int c = pSeq[j], d = pSeq[j + 1];
            int ac = dist(a, c), bd = dist(b, d);
            int dDist = ac + bd - PD[a].dn - PD[c].dn;
            int t = PD[a].Ef, tw = PD[a].TWf;
            int arr = t + N[a].s + ac;
            if (arr > N[c].l) tw += arr - N[c].l, t = N[c].l;
            else t = arr < N[c].e ? N[c].e : arr;
            for (int k = j; k > i; k--) {
              int u1 = pSeq[k], u2 = pSeq[k - 1];
              arr = t + N[u1].s + PD[u2].dn;
              if (arr > N[u2].l) tw += arr - N[u2].l, t = N[u2].l;
              else t = arr < N[u2].e ? N[u2].e : arr;
            }
            arr = t + N[b].s + bd;
            if (arr > PD[d].Lb) tw += arr - PD[d].Lb;
            int dTw = (tw + PD[d].TWb) - PR[r].twV;
            if (dTw < 0 || (dTw == 0 && dDist < 0)) {
              offer(MV_INTRA_2OPT, b, c, 0, dTw, dDist,
                    (pTabu[b] > step) || (pTabu[c] > step));
            }
          }
        }

        // Intra-route relocate: move pSeq[i] to after pSeq[j]
        for (int i = 1; i <= m; i++) {
          int u = pSeq[i];
          int jMin = std::max(0, i - win);
          int jMax = std::min(m, i + win);
          for (int j = jMin; j <= jMax; j++) {
            if (j == i || j == i - 1) continue;
            int w = pSeq[j];
            int p = pSeq[i - 1], x = pSeq[i + 1], y = pSeq[j + 1];
            int wu = dist(w, u), uy = dist(u, y), px = dist(p, x);
            int dDist = px + wu + uy - PD[p].dn - PD[u].dn - PD[w].dn;
            int t, tw;
            if (j < i) {
              // w -> u -> pSeq[j+1 .. i-1] -> x
              t = PD[w].Ef;
              tw = PD[w].TWf;
              int arr = t + N[w].s + wu;
              if (arr > N[u].l) tw += arr - N[u].l, t = N[u].l;
              else t = arr < N[u].e ? N[u].e : arr;
              int prev = u;
              for (int k = j + 1; k < i; k++) {
                int z = pSeq[k];
                int dz = (k == j + 1) ? uy : PD[prev].dn;
                arr = t + N[prev].s + dz;
                if (arr > N[z].l) tw += arr - N[z].l, t = N[z].l;
                else t = arr < N[z].e ? N[z].e : arr;
                prev = z;
              }
              arr = t + N[prev].s + px;
              if (arr > PD[x].Lb) tw += arr - PD[x].Lb;
              tw += PD[x].TWb;
            } else {
              // p -> pSeq[i+1 .. j] -> u -> y
              t = PD[p].Ef;
              tw = PD[p].TWf;
              int prev = p;
              for (int k = i + 1; k <= j; k++) {
                int z = pSeq[k];
                int dz = (k == i + 1) ? px : PD[prev].dn;
                int arr = t + N[prev].s + dz;
                if (arr > N[z].l) tw += arr - N[z].l, t = N[z].l;
                else t = arr < N[z].e ? N[z].e : arr;
                prev = z;
              }
              int arr = t + N[prev].s + wu;
              if (arr > N[u].l) tw += arr - N[u].l, t = N[u].l;
              else t = arr < N[u].e ? N[u].e : arr;
              arr = t + N[u].s + uy;
              if (arr > PD[y].Lb) tw += arr - PD[y].Lb;
              tw += PD[y].TWb;
            }
            int dTw = tw - PR[r].twV;
            if (dTw < 0 || (dTw == 0 && dDist < 0)) {
              offer(MV_INTRA_REL, u, w, 0, dTw, dDist, pTabu[u] > step);
            }
          }
        }
      }

      if (bType == MV_NONE) {
        bType = fbType;
        bA = fbA;
        bB = fbB;
      }
      if (bType == MV_NONE) break;

      int tenure = 5 + rng.below(7);
      int rTenure = 3 + rng.below(4);
      if (bType == MV_RELOC) {
        int u = bA, w = bB;
        int r1 = PD[u].rt, r2 = PD[w].rt;
        int oldV1 = PR[r1].capV + PR[r1].twV;
        int pu = PD[u].pv, nu = PD[u].nx;
        PD[pu].nx = nu;
        PD[nu].pv = pu;
        int nw = PD[w].nx;
        PD[w].nx = u;
        PD[u].pv = w;
        PD[u].nx = nw;
        PD[nw].pv = u;
        PD[u].rt = r2;
        pRecomputeRoute(r1);
        pRecomputeRoute(r2);
        pTabu[u] = step + tenure;
        if (PR[r1].capV + PR[r1].twV < oldV1) pRouteTabu[r1] = step + rTenure;
      } else if (bType == MV_SWAP11) {
        int u = bA, v = bB;
        int r1 = PD[u].rt, r2 = PD[v].rt;
        int oldV1 = PR[r1].capV + PR[r1].twV;
        int oldV2 = PR[r2].capV + PR[r2].twV;
        int pu = PD[u].pv, nu = PD[u].nx;
        int pv = PD[v].pv, nv = PD[v].nx;
        PD[pu].nx = v;
        PD[v].pv = pu;
        PD[v].nx = nu;
        PD[nu].pv = v;
        PD[pv].nx = u;
        PD[u].pv = pv;
        PD[u].nx = nv;
        PD[nv].pv = u;
        pRecomputeRoute(r1);
        pRecomputeRoute(r2);
        pTabu[u] = step + tenure;
        pTabu[v] = step + tenure;
        if (PR[r1].capV + PR[r1].twV < oldV1) pRouteTabu[r1] = step + rTenure;
        if (PR[r2].capV + PR[r2].twV < oldV2) pRouteTabu[r2] = step + rTenure;
      } else if (bType == MV_SWAP21) {
        int u = bA, u2 = PD[u].nx, v = bB;
        int r1 = PD[u].rt, r2 = PD[v].rt;
        int oldV1 = PR[r1].capV + PR[r1].twV;
        int pu = PD[u].pv, nu2 = PD[u2].nx;
        int pv = PD[v].pv, nv = PD[v].nx;
        PD[pu].nx = v;
        PD[v].pv = pu;
        PD[v].nx = nu2;
        PD[nu2].pv = v;
        PD[pv].nx = u;
        PD[u].pv = pv;
        PD[u2].nx = nv;
        PD[nv].pv = u2;
        pRecomputeRoute(r1);
        pRecomputeRoute(r2);
        pTabu[u] = step + tenure;
        pTabu[u2] = step + tenure;
        pTabu[v] = step + tenure;
        if (PR[r1].capV + PR[r1].twV < oldV1) pRouteTabu[r1] = step + rTenure;
      } else if (bType == MV_2OPTS) {
        int a = bA, d = bB;
        int r1 = PD[a].rt, r2 = PD[d].rt;
        int oldV1 = PR[r1].capV + PR[r1].twV;
        int oldV2 = PR[r2].capV + PR[r2].twV;
        int b = PD[a].nx, c = PD[d].pv;
        int t1 = T(r1), t2 = T(r2);
        int l1 = PD[t1].pv, l2 = PD[t2].pv;
        PD[a].nx = d;
        PD[d].pv = a;
        PD[l2].nx = t1;
        PD[t1].pv = l2;
        if (b != t1) {
          PD[c].nx = b;
          PD[b].pv = c;
          PD[l1].nx = t2;
          PD[t2].pv = l1;
        } else {
          PD[c].nx = t2;
          PD[t2].pv = c;
        }
        pRecomputeRoute(r1);
        pRecomputeRoute(r2);
        pTabu[a] = step + tenure;
        pTabu[d] = step + tenure;
        if (PR[r1].capV + PR[r1].twV < oldV1) pRouteTabu[r1] = step + rTenure;
        if (PR[r2].capV + PR[r2].twV < oldV2) pRouteTabu[r2] = step + rTenure;
      } else if (bType == MV_INTRA_REL) {
        int u = bA, w = bB, r1 = PD[u].rt;
        int pu = PD[u].pv, nu = PD[u].nx;
        PD[pu].nx = nu;
        PD[nu].pv = pu;
        int nw = PD[w].nx;
        PD[w].nx = u;
        PD[u].pv = w;
        PD[u].nx = nw;
        PD[nw].pv = u;
        pRecomputeRoute(r1);
        pTabu[u] = step + tenure;
      } else if (bType == MV_INTRA_2OPT) {
        int b = bA, c = bB, r1 = PD[b].rt;
        int a = PD[b].pv, d = PD[c].nx;
        pSeq.clear();
        for (int v = b;; v = PD[v].nx) {
          pSeq.push_back(v);
          if (v == c) break;
        }
        int len = (int)pSeq.size();
        PD[a].nx = c;
        PD[c].pv = a;
        for (int k = len - 1; k >= 1; k--) {
          PD[pSeq[k]].nx = pSeq[k - 1];
          PD[pSeq[k - 1]].pv = pSeq[k];
        }
        PD[b].nx = d;
        PD[d].pv = b;
        pRecomputeRoute(r1);
        pTabu[b] = step + tenure;
        pTabu[c] = step + tenure;
      }

      double curNorm = pTotCapV * baseCap + pTotTwV * baseTw;
      if (curNorm < bestNorm) bestNorm = curNorm;
    }

    return (pTotCapV == 0 && pTotTwV == 0);
  }

  // Try squeezing ALL customers in `targets` (a subset of `absent`) into Solver
  // using the adaptive-penalty tabu engine. Must be called outside begin()/commit().
  bool runPenaltySqueeze(const vector<int>& targets, int maxSteps, double maxSec) {
    if (targets.empty() || activeR.empty()) return false;
    pLoadFromSolver();
    double baseCap = 1.0 / std::max(1.0, avgQ);
    double baseTw = 1.0 / std::max(1.0, (double)H * 0.04);
    double aCap = (capTight ? 1.0 : 1.0) * baseCap;
    double aTw = (capTight ? 2.2 : 1.2) * baseTw;
    double aDist = 0.0005 / std::max(1.0, (double)H * 0.02);

    for (int c : targets) {
      if (!pInsertMinPen(c, aCap, aTw, aDist)) return false;
    }
    if (!pRunTabu(maxSteps, maxSec)) return false;

    vector<int> remAbs;
    remAbs.reserve(absent.size());
    for (int a : absent) {
      bool absorbed = false;
      for (int c : targets) {
        if (a == c) {
          absorbed = true;
          break;
        }
      }
      if (!absorbed) remAbs.push_back(a);
    }
    return pVerifyAndImport(remAbs);
  }

  // Sequential 1-by-1 Squeeze Cascade (crushes ultra-tight cap-packing walls like n10001!)
  int runSequentialSqueezeCascade(double maxSec) {
    if (absent.empty()) return 0;
    double tStart = elapsed();
    int absorbed = 0;

    // Sort absent by largest demand first when cap-tight, else tightest TW first
    vector<int> todo = absent;
    if (capTight) {
      std::sort(todo.begin(), todo.end(),
                [&](int a, int b) { return N[a].q > N[b].q; });
    } else {
      std::sort(todo.begin(), todo.end(),
                [&](int a, int b) { return (N[a].l - N[a].e) < (N[b].l - N[b].e); });
    }

    int consecFail = 0;
    for (int c : todo) {
      if (g_stop || elapsed() - tStart > maxSec) break;
      if (D[c].rt >= 0) continue;

      // 1. Direct deterministic insertion
      if (findInsertionNoBlink(c, false)) {
        begin();
        insertAfter(c, bestAfter);
        commit();
        absent.erase(std::remove(absent.begin(), absent.end(), c), absent.end());
        absorbed++;
        consecFail = 0;
        continue;
      }

      // 2. Feasible 2-step chain squeeze or cumulative cap-free swap
      begin();
      bool okFeas = trySqueeze2(c) || (capTight && tryCapFreeSwap(c));
      if (okFeas) {
        commit();
        absent.erase(std::remove(absent.begin(), absent.end(), c), absent.end());
        absorbed++;
        consecFail = 0;
        continue;
      }
      rollback();

      // 3. Adaptive-Penalty Tabu Squeeze for single customer c
      int remItems = (int)absent.size();
      int steps = remItems <= 3 ? 900 : (remItems <= 8 ? 500 : 280);
      double itemSec = std::min(remItems <= 3 ? 0.25 : 0.10,
                                std::max(0.02, maxSec - (elapsed() - tStart)));
      vector<int> one = {c};
      if (runPenaltySqueeze(one, steps, itemSec)) {
        absorbed++;
        consecFail = 0;
      } else {
        consecFail++;
        if (consecFail >= 3) break;
      }
    }
    return absorbed;
  }

  // Short Distance Compression Burst inside Phase 1 when stalled on a route
  long long compressDistance(double duration, double t0, double tf) {
    restoreBest();
    absent.clear();
    fleetMode = false;
    capTight = false;
    capUltraTight = false;
    absW = nullptr;
    maxRoutes = used;

    fullVND(14, std::min(0.25, duration * 0.2));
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
    fullVND(16, 0.25);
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
    vector<int> routeFailCnt(n, 0);
    absW = &absCnt;
    fleetMode = true;

    double db = P.blink, dc = P.cbar, dl = P.lmax;
    setPhase(P.fblink, P.fcbar, P.flmax);

    int startUsed = bUsed;
    int polishesAtCurrentK = 0;
    int lastDroppedR = -1;

    // Smart dropRoute() scoring each route by absorbability, spatio-temporal overlap,
    // time/capacity slack, historical hardness (absCnt), and failure diversification,
    // followed by immediate deterministic greedy drain of easy customers.
    auto dropRoute = [&](bool diversify) {
      int pick = -1;
      double bestVal = 1e300;
      double capTotalNext = (double)std::max(1, used - 1) * (double)Q;
      bool nextCapTight = ((double)sumQ > 0.88 * capTotalNext);

      for (int r : activeR) {
        int m = R[r].cnt;
        if (!m) continue;
        double unfitW = 0.0;
        int unfitCnt = 0, twFitCnt = 0, overlapSum = 0;

        for (int c = D[S(r)].nx; c != T(r); c = D[c].nx) {
          int qc = N[c].q;
          bool canFit = false, twFit = false;
          int ov = 0;

          int pc = std::min(8, predCnt[c]);
          const Nbr* pn = &predNbr[(size_t)c * Kd];
          for (int k = 0; k < pc; k++) {
            int u = pn[k].id, r2 = D[u].rt;
            if (r2 < 0 || r2 == r) continue;
            ov++;
            if (!canFit) {
              int b = D[u].nx;
              int tc = std::max(D[u].E + N[u].s + pn[k].d, N[c].e);
              if (tc <= N[c].l && std::max(tc + N[c].s + dist(c, b), N[b].e) <= D[b].L) {
                twFit = true;
                if (R[r2].load + qc <= Q) canFit = true;
              }
            }
          }
          int sc = std::min(8, succCnt[c]);
          const Nbr* sn = &succNbr[(size_t)c * Kd];
          for (int k = 0; k < sc; k++) {
            int v = sn[k].id, r2 = D[v].rt;
            if (r2 < 0 || r2 == r) continue;
            ov++;
            if (!canFit) {
              int a = D[v].pv;
              int tc = std::max(D[a].E + N[a].s + dist(a, c), N[c].e);
              if (tc <= N[c].l && std::max(tc + N[c].s + sn[k].d, N[v].e) <= D[v].L) {
                twFit = true;
                if (R[r2].load + qc <= Q) canFit = true;
              }
            }
          }

          overlapSum += std::min(ov, 10);
          if (twFit) twFitCnt++;
          if (canFit) {
            unfitW += 0.25 * (double)absCnt[c];
          } else {
            unfitW += (double)absCnt[c];
            unfitCnt++;
          }
        }

        double overlapFrac = (double)overlapSum / (10.0 * m);
        double twFitFrac = (double)twFitCnt / (double)m;
        double timeSlack = (double)((D[S(r)].L - N[0].e) + (H - D[T(r)].E)) / std::max(1.0, (double)H);
        timeSlack = std::clamp(timeSlack, 0.0, 1.0);
        double capSlack = 1.0 - (double)R[r].load / std::max(1.0, (double)Q);
        double slackBonus = nextCapTight ? capSlack : timeSlack;

        double val = (unfitW + 0.35 * unfitCnt + 0.12 * m) *
                     (1.0 - 0.32 * overlapFrac) *
                     (1.0 - 0.22 * twFitFrac) *
                     (1.0 - 0.22 * slackBonus);
        if (nextCapTight) {
          // Prefer dropping lighter-loaded routes when capacity is tight!
          val *= (0.75 + 0.50 * ((double)R[r].load / std::max(1.0, (double)Q)));
        }
        val *= (1.0 + 0.55 * routeFailCnt[r]);
        if (diversify) val *= (0.85 + 0.30 * rng.real());
        else val += 1e-6 * rng.real();

        if (val < bestVal) bestVal = val, pick = r;
      }

      lastDroppedR = pick;
      begin();
      while (R[pick].cnt) {
        int c = D[S(pick)].nx;
        remove(c);
        absent.push_back(c);
      }
      commit();
      maxRoutes = used;
      updateCapFlags();

      // Immediate deterministic greedy drain of easily-absorbable customers
      if (!absent.empty()) {
        vector<int> initOrd = absent;
        if (capTight) {
          std::sort(initOrd.begin(), initOrd.end(),
                    [&](int a, int b) { return N[a].q > N[b].q; });
        } else {
          std::sort(initOrd.begin(), initOrd.end(),
                    [&](int a, int b) { return (N[a].l - N[a].e) < (N[b].l - N[b].e); });
        }
        absent.clear();
        begin();
        for (int c : initOrd) {
          if (findInsertionNoBlink(c, false))
            insertAfter(c, bestAfter);
          else
            absent.push_back(c);
        }
        commit();
      }
    };

    restoreBest();
    absent.clear();
    maxRoutes = used;
    dropRoute(false);

    vector<int> oldAbs;
    int bestAbs = (int)absent.size();
    double lastDrop = elapsed();
    double lastProgress = lastDrop;
    double lastSqueezeT = lastDrop - 1.0;
    double lastCascadeT = lastDrop - 1.0;
    double lastTargetCompT = lastDrop - 1.0;
    long long it = 0, itSinceDrop = 0;

    // Immediate quick squeeze if greedy drain already got absent down to <= 4
    if (!absent.empty() && absent.size() <= 4 && elapsed() < deadline) {
      if (runPenaltySqueeze(absent, 180, 0.04)) {
        bestAbs = 0;
      }
    }

    while (!g_stop) {
      if (absent.empty()) {
        saveBest();
        lastDrop = elapsed();
        lastProgress = lastDrop;
        polishesAtCurrentK = 0;
        itSinceDrop = 0;
        std::fill(routeFailCnt.begin(), routeFailCnt.end(), 0);
        if (bUsed <= lb || lastDrop >= deadline) break;
        if ((startUsed - bUsed) % 10 == 0 && bUsed > lb) {
          fullVND(12, 0.15);
          if (used < bUsed || (used == bUsed && total < bTotal)) saveBest();
          if (bUsed <= lb) break;
        }
        dropRoute(false);
        bestAbs = (int)absent.size();
        if (!absent.empty() && absent.size() <= 4 && elapsed() < deadline) {
          runPenaltySqueeze(absent, 180, 0.04);
          if ((int)absent.size() < bestAbs) bestAbs = (int)absent.size();
        }
        continue;
      }

      if ((it & 63) == 0) {
        double t = elapsed();
        if (t >= deadline) break;
        double stalled = t - lastProgress;
        double sinceDrop = t - lastDrop;

        // Interleaved Distance Compression to break the conservation-of-time wall!
        int maxPolishes = (n >= 3500 && !capTight) ? 4 : 2;
        if (allowMidPolish && polishesAtCurrentK < maxPolishes &&
            (stalled > stallPolishSec || sinceDrop > stallPolishSec * 2.2) &&
            deadline - t > 3.0) {
          if (lastDroppedR >= 0 && lastDroppedR < n) routeFailCnt[lastDroppedR]++;
          long long distBefore = bTotal;
          int routesBefore = bUsed;
          double maxBurst = (n >= 4000) ? 3.2 : 2.4;
          double burstDur = std::min(maxBurst, (deadline - t) * 0.28);
          double avgE = (double)bTotal / std::max(1, n + bUsed);
          double bt0 = std::clamp(1.6 * avgE, 40.0, 90.0);
          setPhase(db, dc, dl);
          itTotal += compressDistance(burstDur, bt0, 0.8);
          setPhase(P.fblink, P.fcbar, P.flmax);
          fleetMode = true;
          absW = &absCnt;

          if (bUsed < routesBefore) {
            polishesAtCurrentK = 0;
            std::fill(routeFailCnt.begin(), routeFailCnt.end(), 0);
          } else {
            polishesAtCurrentK++;
            // Even a 0.15% distance cut on n=5061 frees substantial time slack!
            if (bTotal > (long long)(distBefore * 0.9985) && polishesAtCurrentK >= 2)
              polishesAtCurrentK = maxPolishes;
          }
          if (bUsed <= lb) break;
          for (int i = 1; i <= n; i++) absCnt[i] = std::max(1LL, absCnt[i] >> 1);
          dropRoute(true);
          bestAbs = (int)absent.size();
          lastDrop = elapsed();
          lastProgress = lastDrop;
          itSinceDrop = 0;
          continue;
        }
        if (stalled > stallGiveUpSec || sinceDrop > stallGiveUpSec * 2.2) break;
      }

      // ---- Specialized Fleet-Elimination Rescue Triggers (outside open journal!) ----
      double nowT = elapsed();

      // Trigger B: Sequential 1-by-1 Adaptive-Penalty Cascade for ultra-tight capacity
      // (e.g., n10001 at k=262->261->260 where avgSlack < minQ!)
      if (capTight && !absent.empty() &&
          (itSinceDrop >= 40 || capUltraTight) &&
          (nowT - lastCascadeT > (capUltraTight ? 0.35 : 0.70)) &&
          nowT < deadline - 0.15) {
        lastCascadeT = nowT;
        double cascBudget = std::min(capUltraTight ? 1.8 : 0.8,
                                     std::max(0.08, (deadline - nowT) * 0.25));
        int gained = runSequentialSqueezeCascade(cascBudget);
        if (gained > 0) {
          if ((int)absent.size() < bestAbs) bestAbs = (int)absent.size();
          lastProgress = elapsed();
        }
        if (absent.empty()) continue;
      }

      // Trigger C: Targeted Local Neighborhood Compression around absent customers
      // (breaks TW bottlenecks on n5061 without full-instance overhead!)
      if (!capTight && !absent.empty() && absent.size() <= 10 &&
          (nowT - lastTargetCompT > 0.45) && (nowT - lastProgress > 0.25) &&
          nowT < deadline - 0.10) {
        lastTargetCompT = nowT;
        targetedCompress(absent, 0.045);
        // Immediately try deterministic insert + 2-step squeeze after local compression
        begin();
        still.clear();
        for (int c : absent) {
          if (findInsertionNoBlink(c, false)) {
            insertAfter(c, bestAfter);
          } else if (!trySqueeze2(c)) {
            still.push_back(c);
          }
        }
        absent.swap(still);
        commit();
        if ((int)absent.size() < bestAbs) {
          bestAbs = (int)absent.size();
          lastProgress = elapsed();
        }
        if (absent.empty()) continue;
      }

      // Trigger A: Adaptive-Penalty Tabu Squeeze when absent is small (1..6)
      if (!absent.empty() && (int)absent.size() <= (capTight ? 6 : 5) &&
          (nowT - lastSqueezeT > (absent.size() == 1 ? 0.22 : 0.14)) &&
          nowT < deadline - 0.08) {
        lastSqueezeT = nowT;
        bool squeezed = false;
        if (absent.size() <= 3) {
          int steps = (absent.size() == 1) ? 700 : 320;
          double sec = (absent.size() == 1) ? 0.14 : 0.07;
          squeezed = runPenaltySqueeze(absent, steps, std::min(sec, deadline - nowT));
        }
        if (!squeezed && !absent.empty()) {
          // Squeeze the hardest single customer in absent
          int hard = absent[0];
          for (int c : absent) {
            if (capTight ? (N[c].q > N[hard].q) : (absCnt[c] > absCnt[hard])) hard = c;
          }
          vector<int> one = {hard};
          squeezed = runPenaltySqueeze(one, 360, std::min(0.07, deadline - nowT));
        }
        if (squeezed) {
          if ((int)absent.size() < bestAbs) bestAbs = (int)absent.size();
          lastProgress = elapsed();
          if (absent.empty()) continue;
        }
      }

      // ---- Core Guided Ejection Search + 1-Step / 2-Step Feasible Squeezing ----
      it++;
      itTotal++;
      itSinceDrop++;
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
        if (!absent.empty() && absent.size() <= 6 && (it & 7) == 0) {
          still.clear();
          for (int c : absent) {
            if (!trySqueeze2(c)) still.push_back(c);
          }
          absent.swap(still);
        }
        if (capTight && !absent.empty() && absent.size() <= 14 && (it & 7) == 0) {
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
    }

    setPhase(db, dc, dl);
    fleetMode = false;
    capTight = false;
    capUltraTight = false;
    absW = nullptr;
    restoreBest();
    absent.clear();
    return bUsed < startUsed;
  }

  // Fast Hilbert-order initial construction + immediate Granular VND
  void buildInitial() {
    begin();
    double oldBlink = P.blink;
    setPhase(0.0, P.cbar, P.lmax);
    recreate();
    setPhase(oldBlink, P.cbar, P.lmax);
    commit();
    saveBest();
    fullVND(12, 0.25);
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

  // ---- Phase 1: Interleaved Fleet Reduction + Adaptive-Penalty Squeeze + Compression ----
  if (s.bUsed > lb && limit > 2.0) {
    double fleetFrac = (s.n >= 3500) ? 0.62 : P.fleet;
    double fleetDeadline = limit * fleetFrac;
    double stallPolish = std::clamp(limit * 0.055, 1.2, 3.3);
    double stallGiveUp = std::clamp(limit * (s.n >= 3500 ? 0.20 : 0.16), 2.5, 12.0);
    s.runFleetReduction(fleetDeadline, stallPolish, stallGiveUp, lb, true, itTotal);
    fprintf(stderr, "frota: fim rotas=%d dist=%lld it=%lld t=%.2f\n", s.bUsed, s.bTotal,
            itTotal, elapsed());
  }

  // ---- Phase 2: Calibrated Multi-Scale SISR + Lean Inline LS + VND ----
  s.restoreBest();
  s.fullVND(16, 0.35);
  if (s.used < s.bUsed || (s.used == s.bUsed && s.total < s.bTotal)) s.saveBest();
  s.restoreBest();
  s.maxRoutes = s.bUsed;
  s.fleetMode = false;
  s.capTight = false;
  s.capUltraTight = false;
  s.absW = nullptr;

  double start = elapsed();
  double span = std::max(1e-9, limit - start - 0.45);
  double avgEdge = (double)s.bTotal / std::max(1, s.n + s.bUsed);
  double t0 = std::clamp(1.75 * avgEdge, 55.0, 95.0);
  double tf = 0.4;
  double ratio = tf / t0;
  double T = t0;

  long long it2 = 0, chk = 0;
  long long lastProbeDist = s.bTotal;
  double nextLog = start + std::max(2.0, limit / 12.0);
  double lastVnd = start;
  bool dirtySinceVnd = false;

  while (!g_stop) {
    if ((it2 & 127) == 0) {
      double t = elapsed();
      double frac = (t - start) / span;
      if (frac >= 1.0 || t >= limit - 0.45) break;
      T = t0 * std::pow(ratio, frac);

      if (t >= nextLog) {
        nextLog = t + std::max(2.0, limit / 12.0);
        fprintf(stderr, "dist: rotas=%d melhor=%lld atual=%lld T=%.1f it=%lld t=%.2f\n",
                s.bUsed, s.bTotal, s.total, T, itTotal + it2, t);
      }

      // Opportunistic fleet-drop probe if distance shrank >= 1.6%
      if (s.bUsed > lb && t < limit * 0.78 && (limit - t) > 8.0 &&
          s.bTotal < (long long)(lastProbeDist * 0.984)) {
        double probeDur = std::min(4.0, (limit - t) * 0.22);
        bool dropped = s.runFleetReduction(t + probeDur, 1.2, 2.8, lb, false, itTotal);
        lastProbeDist = s.bTotal;
        s.restoreBest();
        if (dropped) {
          fprintf(stderr, "probe: DROPPED -> rotas=%d dist=%lld t=%.2f\n", s.bUsed,
                  s.bTotal, elapsed());
          s.fullVND(16, 0.30);
          if (s.used < s.bUsed || (s.used == s.bUsed && s.total < s.bTotal)) s.saveBest();
          s.restoreBest();
          s.maxRoutes = s.bUsed;
          start = elapsed();
          span = std::max(1e-9, limit - start - 0.45);
          avgEdge = (double)s.bTotal / std::max(1, s.n + s.bUsed);
          t0 = std::clamp(1.6 * avgEdge, 50.0, 90.0);
          ratio = tf / t0;
          T = t0;
        }
        s.fleetMode = false;
        s.capTight = false;
        s.capUltraTight = false;
        s.absW = nullptr;
        s.maxRoutes = s.bUsed;
        continue;
      }

      // Cool-phase periodic VND polish
      if (frac > 0.50 && dirtySinceVnd && t - lastVnd > 5.0 && (limit - t) > 2.0 &&
          s.total <= s.bTotal * 1.008) {
        lastVnd = t;
        dirtySinceVnd = false;
        s.fullVND(14, 0.20);
        if (s.used < s.bUsed || (s.used == s.bUsed && s.total < s.bTotal)) {
          s.saveBest();
          s.maxRoutes = s.used;
        }
      }
    }

    it2++;
    s.begin();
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
      s.saveBest();
      s.maxRoutes = s.used;
      dirtySinceVnd = true;
    }
    if (++chk >= 20LL * s.n) {
      chk = 0;
      if (s.total > s.bTotal * 1.04 || s.used > s.bUsed) s.restoreBest();
    }
  }

  // Final thorough VND polish
  s.restoreBest();
  if (!g_stop && elapsed() < limit - 0.05) {
    s.fullVND(20, std::min(0.40, std::max(0.05, limit - elapsed())));
    if (s.used < s.bUsed || (s.used == s.bUsed && s.total < s.bTotal)) s.saveBest();
    s.restoreBest();
  }

  s.print();
  fprintf(stderr, "iter=%lld rotas=%d dist=%lld t=%.2f\n", itTotal + it2, s.bUsed, s.bTotal,
          elapsed());
  return 0;
}
