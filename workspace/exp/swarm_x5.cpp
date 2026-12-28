// swarm_x5.cpp: Large-scale VRPTW solver (Worker 5)
// Built on workspace/exp/neon_solver.cpp with two focused algorithmic advances:
//  A. Deep Ejection Chains (Depth 2-3, Nagata & Bräysy):
//     1. Phase 1 (Fleet Reduction):
//        - Exact Depth 1/2/3 Feasible Ejection Chains (bounded-beam BFS over
//          distinct routes, combining adjacent TW/cap replacement and O(1)-verified
//          non-adjacent capacity ejection).
//        - Generalized Nagata & Bräysy ejection (tryEjectDeep): contiguous TW/cap
//          ejection + non-contiguous 1..2-customer capacity ejection + depth-2
//          cascade closing of ejected customers.
//        - Dedicated Nagata & Bräysy GES / Ejection Pool iterations (when |absent|
//          is small) with touched-neighborhood feasible perturbation (perturbAround).
//     2. Phase 2 (Distance Improvement & Repair):
//        - Improving Depth 2-3 Distance Ejection Chains inside VND / deep polish:
//          open multi-route chains (r0->r1->r2[->r3->r4]) AND cyclic transfers
//          (generalized non-adjacent 2-cycle r0->r1->r0, 3-cycle r0->r1->r2->r0,
//          and 4-cycle r0->r1->r2->r3->r0), plus singleton-route elimination.
//        - Near-feasible Depth 1-2 Ejection Repair for SA candidates left with
//          1..2 uninserted customers after coupled ruin + recreate.
//  B. Coupled Ruin of Overlapping Routes:
//     - Overlap-tension seed selection (high cross-route spatio-temporal conflict).
//     - Dynamic overlapping-route discovery via schedule-aware spatio-temporal
//       corridor scanning (O(touched), zero full-array clears).
//     - Three aligned multi-route overlap ruin modes:
//       (1) Aligned Multi-Route Overlap Corridor (3-6 overlapping routes),
//       (2) Deep 2-3 Route Overlap Dissolution,
//       (3) Transitive Overlap Chain (r0 -> r1 -> r2 -> r3 -> r4).
//     - Fast one-pass Static Regret-2 ordering in recreate() to force coupled
//       re-assignment across overlapping routes.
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

struct EjectMove {
  int r, a, u;  // insert c after a on route r, eject u (u != a)
  int delta;    // exact distance delta on route r
  int score;    // ranking key (lower is better)
};

struct NoBlink {
  int& bl;
  int saved;
  explicit NoBlink(int& b) : bl(b), saved(b) { bl = 1 << 30; }
  ~NoBlink() { bl = saved; }
};

struct Params {
  double cbar = 10, lmax = 10, blink = 0.01, split = 0.75, beta = 0.1;
  double fleet = 0.52, aseed = 0.55;
  int knn = 80, dirk = 36, gran = 50, elen = 6, lsk = 8, seg = 3;
  double fcbar = 12, fblink = 0.005, flmax = 28;
  double wr = 4, wq = 4, wfar = 2, wclose = 1, we = 2, wl = 2, ww = 2;
};

struct Stats {
  long long ejFleetD1 = 0, ejFleetD2 = 0, ejFleetD3 = 0;
  long long ejNonAdjCap = 0, ejCascadeClose = 0;
  long long ejDistD1 = 0, ejDistD2 = 0, ejDistD3 = 0, ejDistCyc = 0;
  long long ejDistDrop = 0;
  long long ejRepairOk = 0;
  long long ovRuinTried = 0, ovRuinAcc = 0;
};

struct Solver {
  int n = 0, Q = 0, H = 0, K = 0, Kd = 0;
  int minQ = INT32_MAX;
  long long sumQ = 0;
  Params P;
  Rng rng;
  Stats st;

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
  const vector<long long>* absW = nullptr;

  // Overlapping-route coupled ruin scratch (O(touched), no full clears)
  vector<uint32_t> ovRtStamp, ovNodeStamp;
  vector<float> ovRtScore, ovBestHitW;
  vector<int> ovRtAnchor, ovRtList, ovCorridor, ovChosenRts;
  uint32_t ovEpoch = 1;

  // Ejection chain scratch
  vector<uint32_t> ejRtSeen;
  uint32_t ejEpoch = 1;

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
    ovRtStamp.assign(n, 0);
    ovNodeStamp.assign(n + 1, 0);
    ovRtScore.assign(n, 0.0f);
    ovBestHitW.assign(n, 0.0f);
    ovRtAnchor.assign(n, 0);
    ejRtSeen.assign(n, 0);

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
    for (auto& [i, d] : jn)
      if (!dirtyFlag[i]) dirtyFlag[i] = 1, dirty.push_back(i);
    for (auto& [r, v] : jr) {
      int i = S(r);
      if (!dirtyFlag[i]) dirtyFlag[i] = 1, dirty.push_back(i);
    }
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

  // Exact deterministic no-blink insertion forbidding up to 4 routes (never opens new route)
  bool findInsertionExactNoBlink(int c, int f1, int f2, int f3, int& outAfter,
                                 int& outDelta, int nbrLim = 24, int f4 = -1) const {
    outAfter = -1;
    outDelta = INT32_MAX;
    const Node& C = N[c];
    int q = C.q;

    auto tryAfter = [&](int a, int ac) {
      const Dyn& A = D[a];
      int tc = std::max(A.E + N[a].s + ac, C.e);
      if (tc > C.l) return;
      int b = A.nx;
      if (tc + C.s > D[b].L) return;
      int cb = dist(c, b);
      if (std::max(tc + C.s + cb, N[b].e) > D[b].L) return;
      int delta = ac + cb - A.dn;
      if (delta < outDelta) {
        outDelta = delta;
        outAfter = a;
      }
    };
    auto tryBefore = [&](int b, int cb) {
      if (C.e + C.s + cb > D[b].L) return;
      int a = D[b].pv;
      const Dyn& A = D[a];
      if (A.E + N[a].s > C.l) return;
      int ac = dist(a, c);
      int tc = std::max(A.E + N[a].s + ac, C.e);
      if (tc > C.l) return;
      if (std::max(tc + C.s + cb, N[b].e) > D[b].L) return;
      int delta = ac + cb - A.dn;
      if (delta < outDelta) {
        outDelta = delta;
        outAfter = a;
      }
    };

    int pc = predCnt[c];
    const Nbr* pn = &predNbr[(size_t)c * Kd];
    for (int k = 0; k < pc; k++) {
      int u = pn[k].id, r = D[u].rt;
      if (r < 0 || r == f1 || r == f2 || r == f3 || r == f4 || R[r].load + q > Q) continue;
      tryAfter(u, pn[k].d);
    }

    int sc = succCnt[c];
    const Nbr* sn = &succNbr[(size_t)c * Kd];
    for (int k = 0; k < sc; k++) {
      int v = sn[k].id, r = D[v].rt;
      if (r < 0 || r == f1 || r == f2 || r == f3 || r == f4 || R[r].load + q > Q) continue;
      tryBefore(v, sn[k].d);
    }

    if (outAfter < 0 && nbrLim > 0) {
      int nl = std::min(nbrLim, K);
      const Nbr* nb = &nbr[(size_t)c * K];
      for (int k = 1; k < nl; k++) {
        int u = nb[k].id, r = D[u].rt;
        if (r < 0 || r == f1 || r == f2 || r == f3 || r == f4 || R[r].load + q > Q) continue;
        tryBefore(u, nb[k].d);
        tryAfter(u, nb[k].d);
      }
    }
    return outAfter >= 0;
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

  // ============================================================================
  // A. DEEP EJECTION CHAINS (DEPTH 2-3, NAGATA & BRAYSY)
  // ============================================================================

  // Generates exact single-customer ejection moves (insert c after a on route r,
  // eject u != a on route r), keeping route r 100% feasible (TW + capacity).
  // Combines:
  //   Case 1: Adjacent replacement (u == D[a].nx) -- resolves TW &/or capacity.
  //   Case 2: Non-adjacent capacity ejection (u != a, b) when a->c->b is TW-feasible
  //           and d(pv(u), nx(u)) <= dn(pv(u)) + s[u] + dn(u) (exact monotonicity!).
  int genSingleEjectMoves(int c, int f1, int f2, int f3, EjectMove* out, int maxOut,
                          const vector<long long>* wPtr, bool distMode,
                          int maxDelta = INT32_MAX) {
    const Node& C = N[c];
    int qc = C.q;
    EjectMove buf[48];
    int cnt = 0;

    auto pushMove = [&](int r, int a, int u, int delta) {
      if (delta > maxDelta) return;
      int sc;
      if (distMode) {
        sc = delta;
      } else {
        long long wv = wPtr ? std::min(100000LL, (*wPtr)[u]) : 1LL;
        int tw = N[u].l - N[u].e;
        sc = (int)wv * 120 + (N[u].q >> 3) + (delta >> 2) - (tw >> 4);
      }
      // Deduplicate by (r, u), keeping better score
      for (int i = 0; i < cnt; i++) {
        if (buf[i].r == r && buf[i].u == u) {
          if (sc < buf[i].score) buf[i] = EjectMove{r, a, u, delta, sc};
          return;
        }
      }
      if (cnt < 48) {
        buf[cnt++] = EjectMove{r, a, u, delta, sc};
      } else {
        int wi = 0;
        for (int i = 1; i < 48; i++)
          if (buf[i].score > buf[wi].score) wi = i;
        if (sc < buf[wi].score) buf[wi] = EjectMove{r, a, u, delta, sc};
      }
    };

    // Case 1a: Adjacent replacement u = D[a].nx (from spatio-temporal neighbors)
    int nl = std::min(distMode ? 18 : 24, K);
    const Nbr* nb = &nbr[(size_t)c * K];
    for (int k = 1; k < nl; k++) {
      int u = nb[k].id, r = D[u].rt;
      if (r < 0 || r == f1 || r == f2 || r == f3) continue;
      if (R[r].load - N[u].q + qc > Q) continue;
      int a = D[u].pv, b = D[u].nx;
      if (D[a].E + N[a].s > C.l || D[b].L < C.e + C.s) continue;
      int ac = dist(a, c);
      int tc = std::max(D[a].E + N[a].s + ac, C.e);
      if (tc > C.l) continue;
      int cb = dist(c, b);
      if (std::max(tc + C.s + cb, N[b].e) > D[b].L) continue;
      int delta = ac + cb - D[a].dn - D[u].dn;
      pushMove(r, a, u, delta);
    }

    // Case 1b: Directed predecessor-blocked replacement (a -> c -> D[u].nx, eject u=D[a].nx)
    int pc1 = std::min(distMode ? 14 : 18, predCnt[c]);
    const Nbr* pn1 = &predNbr[(size_t)c * Kd];
    for (int k = 0; k < pc1; k++) {
      int a = pn1[k].id, r = D[a].rt;
      if (r < 0 || r == f1 || r == f2 || r == f3) continue;
      int u = D[a].nx;
      if (!isCust(u) || R[r].load - N[u].q + qc > Q) continue;
      int ac = pn1[k].d;
      int tc = std::max(D[a].E + N[a].s + ac, C.e);
      if (tc > C.l) continue;
      int b = D[u].nx;
      if (tc + C.s > D[b].L) continue;
      int cb = dist(c, b);
      if (std::max(tc + C.s + cb, N[b].e) > D[b].L) continue;
      int delta = ac + cb - D[a].dn - D[u].dn;
      pushMove(r, a, u, delta);
    }

    // Case 1c: Directed successor-blocked replacement (D[u].pv -> c -> b, eject u=D[b].pv)
    int sc1 = std::min(distMode ? 14 : 18, succCnt[c]);
    const Nbr* sn1 = &succNbr[(size_t)c * Kd];
    for (int k = 0; k < sc1; k++) {
      int b = sn1[k].id, r = D[b].rt;
      if (r < 0 || r == f1 || r == f2 || r == f3) continue;
      int u = D[b].pv;
      if (!isCust(u) || R[r].load - N[u].q + qc > Q) continue;
      int cb = sn1[k].d;
      if (C.e + C.s + cb > D[b].L) continue;
      int a = D[u].pv;
      if (D[a].E + N[a].s > C.l) continue;
      int ac = dist(a, c);
      int tc = std::max(D[a].E + N[a].s + ac, C.e);
      if (tc > C.l) continue;
      if (std::max(tc + C.s + cb, N[b].e) > D[b].L) continue;
      int delta = ac + cb - D[a].dn - D[u].dn;
      pushMove(r, a, u, delta);
    }

    // Case 2: Non-adjacent capacity ejection on routes where a->c->b is TW-feasible
    uint32_t mark = ++ejEpoch;
    auto checkNonAdjAt = [&](int a, int ac, int r) {
      int need = R[r].load + qc - Q;
      if (need <= 0) return;  // Direct insertion would already fit without ejection
      int b = D[a].nx;
      int tc = std::max(D[a].E + N[a].s + ac, C.e);
      if (tc > C.l || tc + C.s > D[b].L) return;
      int cb = dist(c, b);
      if (std::max(tc + C.s + cb, N[b].e) > D[b].L) return;
      int insDelta = ac + cb - D[a].dn;

      // Scan route r for the best single non-adjacent customer u with q[u] >= need
      int bestU = -1, bestUDelta = 0, bestUScore = INT32_MAX;
      for (int u = D[S(r)].nx; u != T(r); u = D[u].nx) {
        if (u == a || u == b || N[u].q < need) continue;
        int pu = D[u].pv, nu = D[u].nx;
        int dpn = dist(pu, nu);
        // Exact monotonicity condition: removing u cannot worsen E downstream or L upstream
        if (dpn > D[pu].dn + N[u].s + D[u].dn) continue;
        int del = insDelta + (dpn - D[pu].dn - D[u].dn);
        if (del > maxDelta) continue;
        int sc = distMode ? del
                          : (int)(wPtr ? std::min(100000LL, (*wPtr)[u]) : 1LL) * 120 +
                                (N[u].q >> 3) + (del >> 2);
        if (sc < bestUScore) {
          bestUScore = sc;
          bestU = u;
          bestUDelta = del;
        }
      }
      if (bestU > 0) pushMove(r, a, bestU, bestUDelta);
    };

    int pc = std::min(distMode ? 12 : 16, predCnt[c]);
    const Nbr* pn = &predNbr[(size_t)c * Kd];
    for (int k = 0; k < pc; k++) {
      int a = pn[k].id, r = D[a].rt;
      if (r < 0 || r == f1 || r == f2 || r == f3) continue;
      if (R[r].load + qc <= Q) continue;
      if (ejRtSeen[r] == mark) continue;
      ejRtSeen[r] = mark;
      checkNonAdjAt(a, pn[k].d, r);
    }

    int scCnt = std::min(distMode ? 10 : 12, succCnt[c]);
    const Nbr* sn = &succNbr[(size_t)c * Kd];
    for (int k = 0; k < scCnt; k++) {
      int b = sn[k].id, r = D[b].rt;
      if (r < 0 || r == f1 || r == f2 || r == f3) continue;
      if (R[r].load + qc <= Q) continue;
      if (ejRtSeen[r] == mark) continue;
      ejRtSeen[r] = mark;
      int a = D[b].pv;
      if (D[a].E + N[a].s > C.l) continue;
      checkNonAdjAt(a, dist(a, c), r);
    }

    int ret = std::min(cnt, maxOut);
    if (cnt > 1) {
      std::sort(buf, buf + cnt,
                [](const EjectMove& x, const EjectMove& y) { return x.score < y.score; });
    }
    for (int i = 0; i < ret; i++) out[i] = buf[i];
    return ret;
  }

  // Depth 1-3 Feasible Ejection Chain (Nagata & Bräysy) to insert uninserted customer c0
  // with ZERO net increase in absent (purely shrinks |absent| by 1!).
  // forbidInitRt: optional route forbidden throughout chain (prevents immediate undo).
  bool tryFeasibleEjectionChain(int c0, int maxDepth, const vector<long long>* wPtr,
                                int forbidInitRt = -1, bool distMode = false) {
    EjectMove m1[18];
    int n1 = genSingleEjectMoves(c0, forbidInitRt, -1, -1, m1, 16, wPtr, distMode);
    if (n1 == 0) return false;

    // --- Depth 1 closing: c0 -> r1 (eject u1) -> r2 ---
    int bestI = -1, bestAfter1 = -1, bestTot1 = INT32_MAX;
    for (int i = 0; i < n1; i++) {
      int aClose, dClose;
      if (findInsertionExactNoBlink(m1[i].u, m1[i].r, forbidInitRt, -1, aClose, dClose,
                                    24)) {
        int tot = m1[i].delta + dClose;
        if (tot < bestTot1) {
          bestTot1 = tot;
          bestI = i;
          bestAfter1 = aClose;
          if (!distMode) break;
        }
      }
    }
    if (bestI >= 0) {
      remove(m1[bestI].u);
      insertAfter(c0, m1[bestI].a);
      insertAfter(m1[bestI].u, bestAfter1);
      st.ejFleetD1++;
      return true;
    }
    if (maxDepth < 2) return false;

    // --- Depth 2 closing: c0 -> r1 (u1) -> r2 (u2) -> r3 ---
    struct State2 {
      EjectMove m1, m2;
      int score;
    };
    State2 beam2[16];
    int nb2 = 0;
    int w1 = std::min(n1, 8);
    for (int i = 0; i < w1; i++) {
      EjectMove m2[12];
      int n2 = genSingleEjectMoves(m1[i].u, m1[i].r, forbidInitRt, -1, m2, 9, wPtr,
                                   distMode);
      for (int j = 0; j < n2; j++) {
        int aClose, dClose;
        if (findInsertionExactNoBlink(m2[j].u, m1[i].r, m2[j].r, forbidInitRt, aClose,
                                      dClose, 20)) {
          // Found Depth-2 feasible closing chain!
          remove(m1[i].u);
          insertAfter(c0, m1[i].a);
          remove(m2[j].u);
          insertAfter(m1[i].u, m2[j].a);
          insertAfter(m2[j].u, aClose);
          st.ejFleetD2++;
          return true;
        }
        if (maxDepth >= 3) {
          int sc = m2[j].score + (m1[i].score >> 2);
          if (nb2 < 12) {
            beam2[nb2++] = State2{m1[i], m2[j], sc};
          } else {
            int wi = 0;
            for (int t = 1; t < 12; t++)
              if (beam2[t].score > beam2[wi].score) wi = t;
            if (sc < beam2[wi].score) beam2[wi] = State2{m1[i], m2[j], sc};
          }
        }
      }
    }
    if (maxDepth < 3 || nb2 == 0) return false;

    // --- Depth 3 closing: c0 -> r1 (u1) -> r2 (u2) -> r3 (u3) -> r4 ---
    std::sort(beam2, beam2 + nb2,
              [](const State2& x, const State2& y) { return x.score < y.score; });
    for (int b = 0; b < nb2; b++) {
      const EjectMove& s1 = beam2[b].m1;
      const EjectMove& s2 = beam2[b].m2;
      EjectMove m3[8];
      int n3 = genSingleEjectMoves(s2.u, s1.r, s2.r, forbidInitRt, m3, 7, wPtr, distMode);
      for (int k = 0; k < n3; k++) {
        int aClose, dClose;
        if (findInsertionExactNoBlink(m3[k].u, s1.r, s2.r, m3[k].r, aClose, dClose, 18,
                                      forbidInitRt)) {
          // Found Depth-3 feasible closing chain!
          remove(s1.u);
          insertAfter(c0, s1.a);
          remove(s2.u);
          insertAfter(s1.u, s2.a);
          remove(m3[k].u);
          insertAfter(s2.u, m3[k].a);
          insertAfter(m3[k].u, aClose);
          st.ejFleetD3++;
          return true;
        }
      }
    }
    return false;
  }

  // Closing insertion helper for Distance Ejection Chains (supports BOTH open paths
  // into any untouched route AND cyclic transfers back into r0 after removing u0!).
  bool findDistCloseInsertion(int u, int f1, int f2, int f3, int r0, int u0, int p0,
                              int n0, int d_p0n0, bool allowCyclicR0, int& outAfter,
                              int& outDelta, bool& outIsCyclic) const {
    outAfter = -1;
    outDelta = INT32_MAX;
    outIsCyclic = false;
    const Node& C = N[u];
    int qu = C.q;

    // 1. Open path closing into untouched routes != {r0, f1, f2, f3}
    int openAfter = -1, openDelta = INT32_MAX;
    auto tryOpenAfter = [&](int a, int ac) {
      const Dyn& A = D[a];
      int tc = std::max(A.E + N[a].s + ac, C.e);
      if (tc > C.l) return;
      int b = A.nx;
      if (tc + C.s > D[b].L) return;
      int cb = dist(u, b);
      if (std::max(tc + C.s + cb, N[b].e) > D[b].L) return;
      int del = ac + cb - A.dn;
      if (del < openDelta) openDelta = del, openAfter = a;
    };
    auto tryOpenBefore = [&](int b, int cb) {
      if (C.e + C.s + cb > D[b].L) return;
      int a = D[b].pv;
      const Dyn& A = D[a];
      if (A.E + N[a].s > C.l) return;
      int ac = dist(a, u);
      int tc = std::max(A.E + N[a].s + ac, C.e);
      if (tc > C.l) return;
      if (std::max(tc + C.s + cb, N[b].e) > D[b].L) return;
      int del = ac + cb - A.dn;
      if (del < openDelta) openDelta = del, openAfter = a;
    };

    int pc = std::min(20, predCnt[u]);
    const Nbr* pn = &predNbr[(size_t)u * Kd];
    for (int k = 0; k < pc; k++) {
      int a = pn[k].id, r = D[a].rt;
      if (r < 0 || r == r0 || r == f1 || r == f2 || r == f3 || R[r].load + qu > Q)
        continue;
      tryOpenAfter(a, pn[k].d);
    }

    int sc = std::min(20, succCnt[u]);
    const Nbr* sn = &succNbr[(size_t)u * Kd];
    for (int k = 0; k < sc; k++) {
      int b = sn[k].id, r = D[b].rt;
      if (r < 0 || r == r0 || r == f1 || r == f2 || r == f3 || R[r].load + qu > Q)
        continue;
      tryOpenBefore(b, sn[k].d);
    }

    if (openAfter >= 0) {
      outAfter = openAfter;
      outDelta = openDelta;
      outIsCyclic = false;
    }

    // 2. Cyclic transfer closing back into r0 (after removing u0 from r0!)
    if (allowCyclicR0 && R[r0].load - N[u0].q + qu <= Q) {
      // 2a. Exact gap (p0, n0) where u0 was removed
      if (D[p0].E + N[p0].s <= C.l && D[n0].L >= C.e + C.s) {
        int ac = dist(p0, u);
        int tc = std::max(D[p0].E + N[p0].s + ac, C.e);
        if (tc <= C.l) {
          int cb = dist(u, n0);
          if (std::max(tc + C.s + cb, N[n0].e) <= D[n0].L) {
            int del = ac + cb - d_p0n0;
            if (del < outDelta) {
              outDelta = del;
              outAfter = p0;
              outIsCyclic = true;
            }
          }
        }
      }
      // 2b. Any other slot (a, b) on r0 (a != p0 && a != u0): guaranteed TW-feasible
      //     with old E[a], L[b] because d_p0n0 <= D[p0].dn + s[u0] + D[u0].dn!
      for (int k = 0; k < pc; k++) {
        int a = pn[k].id;
        if (D[a].rt != r0 || a == p0 || a == u0) continue;
        const Dyn& A = D[a];
        int tc = std::max(A.E + N[a].s + pn[k].d, C.e);
        if (tc > C.l) continue;
        int b = A.nx;
        if (tc + C.s > D[b].L) continue;
        int cb = dist(u, b);
        if (std::max(tc + C.s + cb, N[b].e) > D[b].L) continue;
        int del = pn[k].d + cb - A.dn;
        if (del < outDelta) {
          outDelta = del;
          outAfter = a;
          outIsCyclic = true;
        }
      }
      for (int k = 0; k < sc; k++) {
        int b = sn[k].id;
        if (D[b].rt != r0) continue;
        int a = D[b].pv;
        if (a == p0 || a == u0) continue;
        if (C.e + C.s + sn[k].d > D[b].L) continue;
        const Dyn& A = D[a];
        if (A.E + N[a].s > C.l) continue;
        int ac = dist(a, u);
        int tc = std::max(A.E + N[a].s + ac, C.e);
        if (tc > C.l) continue;
        if (std::max(tc + C.s + sn[k].d, N[b].e) > D[b].L) continue;
        int del = ac + sn[k].d - A.dn;
        if (del < outDelta) {
          outDelta = del;
          outAfter = a;
          outIsCyclic = true;
        }
      }
    }
    return outAfter >= 0;
  }

  // Improving Distance Ejection Chain (Depth 1-3: open paths & 2/3/4-route cyclic transfers)
  bool tryDistEjectionChain(int u0, int maxDepth = 3) {
    int r0 = D[u0].rt;
    if (r0 < 0) return false;
    int p0 = D[u0].pv, n0 = D[u0].nx;
    int d_p0n0 = dist(p0, n0);
    // Exact monotonicity guard so removing u0 cannot violate TW on r0
    if (d_p0n0 > D[p0].dn + N[u0].s + D[u0].dn) return false;

    bool dropsR0 = (R[r0].cnt == 1);
    bool allowCyc = !dropsR0;
    int d0 = d_p0n0 - D[p0].dn - D[u0].dn;  // <= 0 saving from removing u0

    // Level 1: insert u0 into r1 != r0, eject u1
    int cap1 = dropsR0 ? INT32_MAX : (25 - d0);
    EjectMove m1[14];
    int n1 = genSingleEjectMoves(u0, r0, -1, -1, m1, 12, nullptr, true, cap1);
    if (n1 == 0) return false;

    // Best improving move across Depth 1, 2, 3
    int bestDepth = 0, bestDelta = 0, bestCloseA = -1;
    bool bestIsCyc = false;
    EjectMove bm1{}, bm2{}, bm3{};

    // --- Check Depth 1 closing (r0->r1->r2 or generalized 2-cycle r0->r1->r0) ---
    for (int i = 0; i < n1; i++) {
      int d1 = d0 + m1[i].delta;
      if (!dropsR0 && d1 >= bestDelta) continue;
      int aClose, cDelta;
      bool isCyc = false;
      if (findDistCloseInsertion(m1[i].u, m1[i].r, -1, -1, r0, u0, p0, n0, d_p0n0,
                                 allowCyc, aClose, cDelta, isCyc)) {
        int tot = d1 + cDelta;
        if (dropsR0 || tot < bestDelta) {
          bestDepth = 1;
          bestDelta = tot;
          bestCloseA = aClose;
          bestIsCyc = isCyc;
          bm1 = m1[i];
          if (dropsR0) break;
        }
      }
    }
    if (bestDepth == 1 && (dropsR0 || bestDelta <= -4)) {
      remove(u0);
      remove(bm1.u);
      insertAfter(u0, bm1.a);
      insertAfter(bm1.u, bestCloseA);
      st.ejDistD1++;
      if (bestIsCyc) st.ejDistCyc++;
      if (dropsR0) st.ejDistDrop++;
      return true;
    }

    if (maxDepth >= 2) {
      struct Beam2 {
        EjectMove m1, m2;
        int d2;
      };
      Beam2 beam2[16];
      int nb2 = 0;
      int w1 = std::min(n1, 6);

      // --- Check Depth 2 closing (r0->r1->r2->r3 or 3-route cycle r0->r1->r2->r0!) ---
      for (int i = 0; i < w1; i++) {
        int d1 = d0 + m1[i].delta;
        if (!dropsR0 && d1 > 20) continue;
        int cap2 = dropsR0 ? INT32_MAX : (15 - d1);
        EjectMove m2[10];
        int n2 = genSingleEjectMoves(m1[i].u, r0, m1[i].r, -1, m2, 8, nullptr, true, cap2);
        for (int j = 0; j < n2; j++) {
          int d2 = d1 + m2[j].delta;
          if (dropsR0 || d2 < bestDelta) {
            int aClose, cDelta;
            bool isCyc = false;
            if (findDistCloseInsertion(m2[j].u, m1[i].r, m2[j].r, -1, r0, u0, p0, n0,
                                       d_p0n0, allowCyc, aClose, cDelta, isCyc)) {
              int tot = d2 + cDelta;
              if (dropsR0 || tot < bestDelta) {
                bestDepth = 2;
                bestDelta = tot;
                bestCloseA = aClose;
                bestIsCyc = isCyc;
                bm1 = m1[i];
                bm2 = m2[j];
                if (dropsR0) break;
              }
            }
          }
          if (maxDepth >= 3 && (dropsR0 || d2 < 12)) {
            if (nb2 < 10) {
              beam2[nb2++] = Beam2{m1[i], m2[j], d2};
            } else {
              int wi = 0;
              for (int t = 1; t < 10; t++)
                if (beam2[t].d2 > beam2[wi].d2) wi = t;
              if (d2 < beam2[wi].d2) beam2[wi] = Beam2{m1[i], m2[j], d2};
            }
          }
        }
        if (dropsR0 && bestDepth > 0) break;
      }

      // --- Check Depth 3 closing (r0->r1->r2->r3->r4 or 4-route cycle r0->r1->r2->r3->r0!) ---
      if (maxDepth >= 3 && !(dropsR0 && bestDepth > 0) && bestDelta >= -2 && nb2 > 0) {
        std::sort(beam2, beam2 + nb2,
                  [](const Beam2& x, const Beam2& y) { return x.d2 < y.d2; });
        int limB = std::min(nb2, 6);
        for (int b = 0; b < limB; b++) {
          const EjectMove& s1 = beam2[b].m1;
          const EjectMove& s2 = beam2[b].m2;
          int d2 = beam2[b].d2;
          int cap3 = dropsR0 ? INT32_MAX : (bestDelta - 1 - d2);
          EjectMove m3[8];
          int n3 = genSingleEjectMoves(s2.u, r0, s1.r, s2.r, m3, 6, nullptr, true, cap3);
          for (int k = 0; k < n3; k++) {
            int d3 = d2 + m3[k].delta;
            if (!dropsR0 && d3 >= bestDelta) continue;
            int aClose, cDelta;
            bool isCyc = false;
            if (findDistCloseInsertion(m3[k].u, s1.r, s2.r, m3[k].r, r0, u0, p0, n0,
                                       d_p0n0, allowCyc, aClose, cDelta, isCyc)) {
              int tot = d3 + cDelta;
              if (dropsR0 || tot < bestDelta) {
                bestDepth = 3;
                bestDelta = tot;
                bestCloseA = aClose;
                bestIsCyc = isCyc;
                bm1 = s1;
                bm2 = s2;
                bm3 = m3[k];
                if (dropsR0) break;
              }
            }
          }
          if (dropsR0 && bestDepth > 0) break;
        }
      }
    }

    if (bestDepth == 0) return false;
    remove(u0);
    remove(bm1.u);
    insertAfter(u0, bm1.a);
    if (bestDepth == 1) {
      insertAfter(bm1.u, bestCloseA);
      st.ejDistD1++;
    } else if (bestDepth == 2) {
      remove(bm2.u);
      insertAfter(bm1.u, bm2.a);
      insertAfter(bm2.u, bestCloseA);
      st.ejDistD2++;
    } else {
      remove(bm2.u);
      insertAfter(bm1.u, bm2.a);
      remove(bm3.u);
      insertAfter(bm2.u, bm3.a);
      insertAfter(bm3.u, bestCloseA);
      st.ejDistD3++;
    }
    if (bestIsCyc) st.ejDistCyc++;
    if (dropsR0) st.ejDistDrop++;
    return true;
  }

  // Budgeted Depth 2-3 Distance Ejection Chain Polish (prioritizes high-detour seeds)
  int distEjectionPolish(double maxSec, int maxDepth = 3) {
    double tStart = elapsed();
    keys.clear();
    keys.reserve(n);
    for (int u = 1; u <= n; u++) {
      if (D[u].rt < 0) continue;
      int p = D[u].pv, nx = D[u].nx;
      int det = D[p].dn + D[u].dn - dist(p, nx);
      // Prioritize singleton routes first (instant fleet drop!), then high detour
      double score = (R[D[u].rt].cnt == 1) ? 1e9 : (det + 3.0 * rng.real());
      keys.push_back({-score, u});
    }
    int m = (int)keys.size();
    int scanLim = std::min(m, std::max(240, m / 2));
    if (scanLim < m) {
      std::nth_element(keys.begin(), keys.begin() + scanLim, keys.end(),
                       [](const auto& a, const auto& b) { return a.first < b.first; });
    }
    std::sort(keys.begin(), keys.begin() + scanLim,
              [](const auto& a, const auto& b) { return a.first < b.first; });

    int improved = 0;
    for (int i = 0; i < scanLim; i++) {
      if ((i & 15) == 0 && (g_stop || elapsed() - tStart > maxSec)) break;
      int u = keys[i].second;
      if (D[u].rt < 0) continue;
      if (tryDistEjectionChain(u, maxDepth)) {
        improved++;
        // Quick local cleanup around u after a compound chain improves structure
        if (D[u].rt >= 0) polishNodeFull(u, 10);
      }
    }
    return improved;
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

  void fullVND(int lim = 16, double maxSec = 0.4, bool withEjection = true) {
    double tStart = elapsed();
    double vndBudget = withEjection ? maxSec * 0.65 : maxSec;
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
      if ((++ops & 255) == 0 && (g_stop || elapsed() - tStart > vndBudget)) break;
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

    // Depth 2-3 Distance Ejection Chain Polish (open chains & 2/3/4-route cycles!)
    double rem = maxSec - (elapsed() - tStart);
    if (withEjection && !g_stop && rem > 0.015) {
      distEjectionPolish(rem, 3);
    }
    commit();
  }

  // ============================================================================
  // B. COUPLED RUIN OF OVERLAPPING ROUTES + STATIC REGRET-2 RECREATE
  // ============================================================================

  // Fast static regret-2 score for a single absent customer (best2 - best1 across routes)
  int computeStaticRegret(int c) const {
    const Node& C = N[c];
    int q = C.q;
    int b1 = INT32_MAX, r1 = -1, b2 = INT32_MAX;

    auto upd = [&](int r, int sc) {
      if (sc < b1) {
        if (r != r1) b2 = b1;
        b1 = sc;
        r1 = r;
      } else if (r != r1 && sc < b2) {
        b2 = sc;
      }
    };

    int pc = std::min(18, predCnt[c]);
    const Nbr* pn = &predNbr[(size_t)c * Kd];
    for (int k = 0; k < pc; k++) {
      int a = pn[k].id, r = D[a].rt;
      if (r < 0 || R[r].load + q > Q) continue;
      const Dyn& A = D[a];
      int tc = std::max(A.E + N[a].s + pn[k].d, C.e);
      if (tc > C.l) continue;
      int b = A.nx;
      if (tc + C.s > D[b].L) continue;
      int cb = dist(c, b);
      if (std::max(tc + C.s + cb, N[b].e) > D[b].L) continue;
      upd(r, pn[k].d + cb - A.dn);
    }

    int sc = std::min(18, succCnt[c]);
    const Nbr* sn = &succNbr[(size_t)c * Kd];
    for (int k = 0; k < sc; k++) {
      int b = sn[k].id, r = D[b].rt;
      if (r < 0 || R[r].load + q > Q) continue;
      if (C.e + C.s + sn[k].d > D[b].L) continue;
      int a = D[b].pv;
      const Dyn& A = D[a];
      if (A.E + N[a].s > C.l) continue;
      int ac = dist(a, c);
      int tc = std::max(A.E + N[a].s + ac, C.e);
      if (tc > C.l) continue;
      if (std::max(tc + C.s + sn[k].d, N[b].e) > D[b].L) continue;
      upd(r, ac + sn[k].d - A.dn);
    }

    if (b1 == INT32_MAX) return 200000;
    if (b2 == INT32_MAX) return 100000;
    return b2 - b1;
  }

  void recreate(bool preferRegret = false) {
    order.swap(absent);
    absent.clear();
    int m = (int)order.size();
    for (int i = m - 1; i > 0; i--) std::swap(order[i], order[rng.below(i + 1)]);

    bool useRegret = (m > 2 && m <= 48 &&
                      (preferRegret ? (rng.real() < 0.45) : (rng.real() < 0.10)));

    if (useRegret) {
      keys.clear();
      keys.reserve(m);
      for (int c : order) {
        int reg = computeStaticRegret(c);
        keys.push_back({-(double)reg - 8.0 * rng.real(), c});
      }
      std::stable_sort(keys.begin(), keys.end(),
                       [](const auto& a, const auto& b) { return a.first < b.first; });
      for (int i = 0; i < m; i++) order[i] = keys[i].second;
    } else if (absW && m > 1 && rng.real() < 0.30) {
      std::stable_sort(order.begin(), order.end(),
                       [&](int a, int b) { return (*absW)[a] > (*absW)[b]; });
    } else if (capTight && m > 1 && rng.real() < 0.30) {
      std::stable_sort(order.begin(), order.end(),
                       [&](int a, int b) { return N[a].q > N[b].q; });
    } else {
      double tot = P.wr + P.wq + P.wfar + P.wclose + P.we + P.wl + P.ww;
      double u = rng.real() * tot;
      int mode = 0;
      double acc = P.wr;
      const double w[] = {P.wq, P.wfar, P.wclose, P.we, P.wl, P.ww};
      while (u >= acc && mode < 6) acc += w[mode++];
      if (mode && m > 1) {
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

  // Pick a seed customer with high cross-route spatio-temporal overlap tension
  int pickOverlapSeed() {
    if (!absent.empty() && rng.real() < P.aseed) {
      int a = absent[rng.below((int)absent.size())];
      const Nbr* nb = &nbr[(size_t)a * K];
      for (int k = 1; k < std::min(16, K); k++) {
        if (D[nb[k].id].rt >= 0) return nb[k].id;
      }
    }
    int bestC = -1;
    double bestScore = -1e18;
    int trials = 5;
    int kCheck = std::min(7, K);
    for (int t = 0; t < trials; t++) {
      int c = 1 + rng.below(n);
      int r = D[c].rt;
      if (r < 0) continue;
      int crossHits = 0;
      double sc = 0.0;
      const Nbr* nb = &nbr[(size_t)c * K];
      for (int k = 1; k < kCheck; k++) {
        int v = nb[k].id, rv = D[v].rt;
        if (rv < 0 || rv == r) continue;
        int timeGap = std::max(0, std::max(D[v].E - D[c].L, D[c].E - D[v].L));
        crossHits++;
        sc += (timeGap == 0 ? 25.0 : 6.0) / (1.0 + 0.05 * nb[k].d);
      }
      int pv = D[c].pv, nx = D[c].nx;
      int det = D[pv].dn + D[c].dn - dist(pv, nx);
      sc += 0.35 * det + 4.0 * crossHits;
      if (sc > bestScore) bestScore = sc, bestC = c;
    }
    return bestC > 0 ? bestC : (1 + rng.below(n));
  }

  // Scan corridor around anchor on route r0 and discover overlapping partner routes
  void scanRouteOverlap(int r0, int anchor, int halfSpan, int& tLo, int& tHi) {
    ovCorridor.clear();
    int stNode = anchor;
    for (int i = 0; i < halfSpan && isCust(D[stNode].pv); i++) stNode = D[stNode].pv;
    int maxLen = 2 * halfSpan + 1;
    for (int v = stNode, i = 0; isCust(v) && i < maxLen; v = D[v].nx, i++)
      ovCorridor.push_back(v);
    for (int v = D[stNode].pv; (int)ovCorridor.size() < maxLen && isCust(v); v = D[v].pv)
      ovCorridor.insert(ovCorridor.begin(), v);

    if (ovCorridor.empty()) {
      tLo = 0;
      tHi = H;
      return;
    }
    tLo = D[ovCorridor.front()].E;
    tHi = D[ovCorridor.back()].E;

    uint32_t mark = ++ovEpoch;
    ovRtList.clear();
    int kScan = std::min(14, K);
    for (int u : ovCorridor) {
      ovNodeStamp[u] = mark;
      const Nbr* nb = &nbr[(size_t)u * K];
      for (int k = 1; k < kScan; k++) {
        int v = nb[k].id, rv = D[v].rt;
        if (rv < 0 || rv == r0) continue;
        int timeGap = std::max(0, std::max(D[v].E - D[u].L, D[u].E - D[v].L));
        int curDiff = std::abs(D[v].E - D[u].E);
        float w = (timeGap == 0 ? 3.0f : 0.7f) /
                  (1.0f + 0.05f * nb[k].d + 0.008f * curDiff);
        if (ovRtStamp[rv] != mark) {
          ovRtStamp[rv] = mark;
          ovRtScore[rv] = w;
          ovBestHitW[rv] = w;
          ovRtAnchor[rv] = v;
          ovRtList.push_back(rv);
        } else {
          ovRtScore[rv] += w;
          if (w > ovBestHitW[rv] || (w > 0.7f * ovBestHitW[rv] && rng.real() < 0.25)) {
            ovBestHitW[rv] = w;
            ovRtAnchor[rv] = v;
          }
        }
        ovNodeStamp[v] = mark;
      }
    }
  }

  // Helper: remove an overlap-aligned segment on route r centered on anchor/overlap hits
  int removeAlignedSegment(int r, int anchor, int tLo, int tHi, int maxRem,
                           bool allowSplit, uint32_t mark) {
    if (r < 0 || R[r].cnt == 0 || maxRem <= 0) return 0;
    // Collect overlap-aligned nodes around anchor (either stamped as overlap hits or
    // inside the corridor's time span [tLo, tHi]).
    cand.clear();
    int a = anchor;
    if (!isCust(a) || D[a].rt != r) a = D[S(r)].nx;
    if (!isCust(a)) return 0;

    int backSteps = std::min(maxRem, 1 + rng.below(std::max(1, maxRem)));
    int cur = a;
    for (int i = 0; i < backSteps && isCust(D[cur].pv); i++) {
      int p = D[cur].pv;
      bool inSpan = (ovNodeStamp[p] == mark) || (D[p].E >= tLo - 40 && D[p].E <= tHi + 40);
      cur = p;
      if (!inSpan && i >= 2) break;
    }

    int keep = 0;
    if (allowSplit && maxRem < R[r].cnt && maxRem >= 4 && rng.real() < 0.35) {
      keep = 1 + (rng.real() < 0.35 ? 1 : 0);
    }
    int targetLen = std::min(R[r].cnt, maxRem + keep);

    for (int v = cur; isCust(v) && (int)cand.size() < targetLen; v = D[v].nx)
      cand.push_back(v);
    for (int v = D[cur].pv; isCust(v) && (int)cand.size() < targetLen; v = D[v].pv)
      cand.insert(cand.begin(), v);

    int len = (int)cand.size();
    int kf = (keep > 0 && len > keep) ? rng.below(len - keep + 1) : -1;
    int removed = 0;
    for (int i = 0; i < len; i++) {
      if (kf >= 0 && i >= kf && i < kf + keep) continue;
      int v = cand[i];
      if (D[v].rt < 0) continue;
      remove(v);
      absent.push_back(v);
      removed++;
    }
    return removed;
  }

  // Coupled Ruin of Overlapping Routes (Modes A: aligned corridor, B: deep 2-3 route
  // overlap dissolution, C: transitive overlap chain r0->r1->r2->r3->r4)
  bool ruinOverlapping() {
    if (used < 2) return false;
    int seed = pickOverlapSeed();
    int r0 = D[seed].rt;
    if (r0 < 0) return false;

    double uMode = rng.real();
    int totalRemoved = 0;

    if (uMode < 0.50) {
      // --- Mode A: Aligned Multi-Route Overlap Corridor (3..6 overlapping routes) ---
      int halfSpan = 3 + rng.below(5);  // 7..15 nodes scanned on r0
      int tLo = 0, tHi = H;
      scanRouteOverlap(r0, seed, halfSpan, tLo, tHi);
      if (ovRtList.empty()) return false;
      uint32_t mark = ovEpoch;

      // Rank partner routes by overlap score with slight stochasticity
      keys.clear();
      keys.reserve(ovRtList.size());
      for (int rv : ovRtList)
        keys.push_back({-(double)ovRtScore[rv] * (0.75 + 0.5 * rng.real()), rv});
      std::sort(keys.begin(), keys.end(),
                [](const auto& a, const auto& b) { return a.first < b.first; });

      int M = std::min((int)keys.size() + 1, 3 + rng.below(4));  // 3..6 routes
      int budget = 18 + rng.below(24);                           // 18..41 customers
      int perRt = std::max(3, budget / M);

      totalRemoved += removeAlignedSegment(r0, seed, tLo, tHi, perRt, true, mark);
      for (int i = 0; i < M - 1 && totalRemoved < budget + 6; i++) {
        int rv = keys[i].second;
        int anch = ovRtAnchor[rv];
        int rem = std::min(perRt + (rng.below(3) - 1), budget + 6 - totalRemoved);
        if (rem < 2) rem = 2;
        totalRemoved += removeAlignedSegment(rv, anch, tLo, tHi, rem, true, mark);
      }
    } else if (uMode < 0.75) {
      // --- Mode B: Deep 2-3 Route Overlap Dissolution ---
      int halfSpan = 6 + rng.below(7);
      int tLo = 0, tHi = H;
      scanRouteOverlap(r0, seed, halfSpan, tLo, tHi);
      if (ovRtList.empty()) return false;
      uint32_t mark = ovEpoch;

      keys.clear();
      keys.reserve(ovRtList.size());
      for (int rv : ovRtList)
        keys.push_back({-(double)ovRtScore[rv] * (0.8 + 0.4 * rng.real()), rv});
      std::sort(keys.begin(), keys.end(),
                [](const auto& a, const auto& b) { return a.first < b.first; });

      int M = std::min((int)keys.size() + 1, 2 + (rng.real() < 0.45 ? 1 : 0));  // 2..3 rts
      int budget = 20 + rng.below(28);                                         // 20..47
      int perRt = std::max(6, budget / M);

      totalRemoved += removeAlignedSegment(r0, seed, tLo, tHi, perRt, false, mark);
      for (int i = 0; i < M - 1 && totalRemoved < budget + 8; i++) {
        int rv = keys[i].second;
        int anch = ovRtAnchor[rv];
        int rem = std::min(perRt, budget + 8 - totalRemoved);
        totalRemoved += removeAlignedSegment(rv, anch, tLo, tHi, rem, false, mark);
      }
    } else {
      // --- Mode C: Transitive Overlap Chain (r0 -> r1 -> r2 -> r3 [-> r4]) ---
      int chainLen = 3 + rng.below(3);  // 3..5 routes in overlap chain
      int chainRts[8], chainAnchors[8];
      int M = 0;
      chainRts[M] = r0;
      chainAnchors[M] = seed;
      M++;
      ruined[r0] = epoch;

      int curR = r0, curA = seed;
      int tLo = D[seed].E, tHi = D[seed].E;
      for (int step = 1; step < chainLen; step++) {
        int stepLo = 0, stepHi = H;
        scanRouteOverlap(curR, curA, 4, stepLo, stepHi);
        int bestNext = -1;
        double bestSc = -1.0;
        for (int rv : ovRtList) {
          if (ruined[rv] == epoch) continue;
          double sc = (double)ovRtScore[rv] * (0.7 + 0.6 * rng.real());
          if (sc > bestSc) bestSc = sc, bestNext = rv;
        }
        if (bestNext < 0) break;
        ruined[bestNext] = epoch;
        chainRts[M] = bestNext;
        chainAnchors[M] = ovRtAnchor[bestNext];
        M++;
        curR = bestNext;
        curA = ovRtAnchor[bestNext];
        tLo = std::min(tLo, D[curA].E);
        tHi = std::max(tHi, D[curA].E);
      }
      if (M < 2) return false;
      int perRt = std::max(3, (18 + rng.below(20)) / M);
      uint32_t mark = ovEpoch;
      for (int i = 0; i < M; i++) {
        totalRemoved +=
            removeAlignedSegment(chainRts[i], chainAnchors[i], tLo, tHi, perRt, true, mark);
      }
    }

    return totalRemoved > 0;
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
      int back = rng.below(len), stNode = c;
      for (int i = 0; i < back && isCust(D[stNode].pv); i++) stNode = D[stNode].pv;
      cand.clear();
      for (int i = 0, v = stNode; i < len && isCust(v); i++, v = D[v].nx)
        cand.push_back(v);
      for (int v = D[stNode].pv; (int)cand.size() < len && isCust(v); v = D[v].pv)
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

  // ---- Guided Ejection Search Operators (Nagata & Bräysy) ----

  // Nagata & Bräysy feasible perturbation around a customer to refresh TW/cap slacks
  void perturbAround(int seedCust, int maxMoves = 5) {
    int nl = std::min(24, K);
    const Nbr* nb = &nbr[(size_t)seedCust * K];
    int done = 0;
    for (int tries = 0; tries < maxMoves * 4 && done < maxMoves; tries++) {
      int u = nb[1 + rng.below(std::max(1, nl - 1))].id;
      int r1 = D[u].rt;
      if (r1 < 0) continue;

      if (rng.real() < 0.55) {
        // Random feasible 1-relocate to another route (never opens new route)
        int pc = predCnt[u];
        if (pc == 0) continue;
        int a = predNbr[(size_t)u * Kd + rng.below(std::min(16, pc))].id;
        int r2 = D[a].rt;
        if (r2 < 0 || r2 == r1 || R[r2].load + N[u].q > Q) continue;
        int pu = D[u].pv, nu = D[u].nx;
        if (dist(pu, nu) > D[pu].dn + N[u].s + D[u].dn) continue;
        int b = D[a].nx;
        int au = dist(a, u);
        int tu = std::max(D[a].E + N[a].s + au, N[u].e);
        if (tu > N[u].l || std::max(tu + N[u].s + dist(u, b), N[b].e) > D[b].L) continue;
        remove(u);
        insertAfter(u, a);
        done++;
      } else {
        // Random feasible 1-1 swap with a neighbor on another route
        const Nbr* unb = &nbr[(size_t)u * K];
        int v = unb[1 + rng.below(std::min(12, K - 1))].id;
        int r2 = D[v].rt;
        if (r2 < 0 || r2 == r1) continue;
        int qu = N[u].q, qv = N[v].q;
        if (R[r1].load - qu + qv > Q || R[r2].load - qv + qu > Q) continue;
        int pu = D[u].pv, nu = D[u].nx, pv = D[v].pv, nv = D[v].nx;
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
        done++;
      }
    }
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
          {
            NoBlink nbGuard(blinkLeft);
            bestScore = INT32_MAX;
            bestAfter = -1;
            for (int pos = S(r); pos != T(r); pos = D[pos].nx) considerGeneric(pos, c, r);
          }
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

  // Generalized Nagata & Bräysy Ejection:
  //  1. Contiguous block ejection (k=1..P.elen) with sum(cnt) < cnt[c].
  //  2. Non-contiguous 1..2-customer capacity ejection on TW-feasible slots (a, b).
  //  3. Cascade closing of each ejected customer: direct insert -> Depth-2 Ejection Chain!
  bool tryEjectDeep(int c, const vector<long long>& cnt, vector<int>& out,
                    bool allowCascadeChain = true) {
    long long bestW = cnt[c];
    int ba = -1, bk = 0, ties = 0;
    bool bestNonAdj = false;
    int bestU1 = -1, bestU2 = -1;
    int lim = std::min(40, K), qc = N[c].q;
    const Nbr* nb = &nbr[(size_t)c * K];

    // 1. Contiguous TW/capacity ejection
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
          if (w == bestW && rng.below(++ties) == 0) {
            ba = a;
            bk = k;
            bestNonAdj = false;
          }
          break;
        }
      }
    }

    // 2. Non-contiguous 1..2-customer capacity ejection on TW-feasible slots
    int pc = std::min(14, predCnt[c]);
    const Nbr* pn = &predNbr[(size_t)c * Kd];
    for (int k = 0; k < pc; k++) {
      int a = pn[k].id, r = D[a].rt;
      if (r < 0) continue;
      int need = R[r].load + qc - Q;
      if (need <= 0) continue;
      int b = D[a].nx;
      int tc = std::max(D[a].E + N[a].s + pn[k].d, N[c].e);
      if (tc > N[c].l || tc + N[c].s > D[b].L) continue;
      if (std::max(tc + N[c].s + dist(c, b), N[b].e) > D[b].L) continue;

      // Collect triangle-safe non-adjacent customers on r with cnt[u] < bestW
      int candU[32];
      int nCand = 0;
      for (int u = D[S(r)].nx; u != T(r); u = D[u].nx) {
        if (u == a || u == b || cnt[u] >= cnt[c] || cnt[u] > bestW) continue;
        int pu = D[u].pv, nu = D[u].nx;
        if (dist(pu, nu) > D[pu].dn + N[u].s + D[u].dn) continue;
        if (N[u].q >= need) {
          long long w = cnt[u];
          if (w < bestW) bestW = w, ties = 0;
          if (w == bestW && rng.below(++ties) == 0) {
            ba = a;
            bk = 1;
            bestNonAdj = true;
            bestU1 = u;
            bestU2 = -1;
          }
        } else if (nCand < 32) {
          candU[nCand++] = u;
        }
      }
      // Try non-adjacent pair {u1, u2} if single didn't beat bestW
      for (int i = 0; i < nCand; i++) {
        int u1 = candU[i];
        long long w1 = cnt[u1];
        if (w1 >= bestW) continue;
        int remNeed = need - N[u1].q;
        for (int j = i + 1; j < nCand; j++) {
          int u2 = candU[j];
          if (N[u2].q < remNeed) continue;
          if (D[u1].nx == u2 || D[u2].nx == u1) continue;
          long long w = w1 + cnt[u2];
          if (w >= cnt[c] || w > bestW) continue;
          if (w < bestW) bestW = w, ties = 0;
          if (w == bestW && rng.below(++ties) == 0) {
            ba = a;
            bk = 2;
            bestNonAdj = true;
            bestU1 = u1;
            bestU2 = u2;
          }
        }
      }
    }

    if (ba < 0) return false;
    int targetR = D[ba].rt;
    int ejected[12];
    if (!bestNonAdj) {
      for (int k = 0; k < bk; k++) {
        int v = D[ba].nx;
        ejected[k] = v;
        remove(v);
      }
    } else {
      st.ejNonAdjCap++;
      ejected[0] = bestU1;
      remove(bestU1);
      if (bk == 2) {
        ejected[1] = bestU2;
        remove(bestU2);
      }
    }
    insertAfter(c, ba);

    // Cascade closing: direct insertion first, then Depth-2 Feasible Ejection Chain!
    for (int k = 0; k < bk; k++) {
      int v = ejected[k];
      int aClose, dClose;
      if (findInsertionExactNoBlink(v, targetR, -1, -1, aClose, dClose, 24)) {
        insertAfter(v, aClose);
      } else if (allowCascadeChain &&
                 tryFeasibleEjectionChain(v, 2, &cnt, targetR, false)) {
        st.ejCascadeClose++;
      } else {
        out.push_back(v);
      }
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
      bool didOv = (rng.real() < 0.25) && ruinOverlapping();
      if (!didOv) ruin(P.cbar, P.lmax, rng.real() < 0.25);
      recreate(didOv);
      if (!absent.empty() && absent.size() == 1) {
        int c0 = absent[0];
        if (tryFeasibleEjectionChain(c0, 2, nullptr, -1, true)) {
          absent.clear();
          st.ejRepairOk++;
        }
      }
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

      // Focused Nagata & Bräysy GES mode when |absent| is small (50% of steps):
      // avoids destructive random SISR ruin and applies Depth 1-3 Ejection Chains!
      if ((int)absent.size() <= 8 && (it & 1) == 0) {
        begin();
        int idx = 0;
        if (rng.real() < 0.70) {
          for (int i = 1; i < (int)absent.size(); i++)
            if (absCnt[absent[i]] > absCnt[absent[idx]]) idx = i;
        } else {
          idx = rng.below((int)absent.size());
        }
        int c = absent[idx];
        absent.erase(absent.begin() + idx);

        bool closed = false;
        // 1. Deterministic full-scan insertion
        {
          NoBlink nbGuard(blinkLeft);
          bestScore = INT32_MAX;
          bestAfter = -1;
          for (int r : activeR) {
            if (R[r].load + N[c].q > Q) continue;
            for (int a = S(r); a != T(r); a = D[a].nx) considerGeneric(a, c, r);
          }
          if (bestAfter >= 0) {
            insertAfter(c, bestAfter);
            closed = true;
          }
        }
        // 2. Depth 1-3 Feasible Ejection Chain
        if (!closed && tryFeasibleEjectionChain(c, 3, &absCnt, -1, false)) {
          closed = true;
        }
        // 3. Capacity-freeing swap
        if (!closed && capTight && tryCapFreeSwap(c)) {
          closed = true;
        }
        // 4. Generalized Nagata & Bräysy ejection + cascade closing + perturbation
        if (!closed) {
          outBuf.clear();
          if (tryEjectDeep(c, absCnt, outBuf, true)) {
            absent.insert(absent.end(), outBuf.begin(), outBuf.end());
            perturbAround(c, 5);
            closed = true;
          } else {
            absent.push_back(c);
          }
        }

        long long sn = 0, so = 0;
        for (int x : absent) sn += absCnt[x];
        for (int x : oldAbs) so += absCnt[x];
        int newSz = (int)absent.size(), oldSz = (int)oldAbs.size();
        int capAbs = std::max(bestAbs + 8, std::min(oldSz + 4, (int)(oldSz * 1.35 + 4)));
        bool accept = closed && ((newSz < oldSz) || (newSz == oldSz && sn <= so) ||
                                 (newSz <= capAbs && sn < so));

        for (int x : absent) absCnt[x]++;
        if (accept) {
          commit();
        } else {
          rollback();
          absent = oldAbs;
          // Small feasible perturbation around stuck customer to open new slacks
          begin();
          perturbAround(c, 4);
          commit();
        }
      } else {
        // Hybrid Ruin & Recreate + Coupled Overlapping-Route Ruin + Deep Ejection
        begin();
        bool didOv = (rng.real() < 0.30) && ruinOverlapping();
        if (!didOv) ruin(P.cbar, P.lmax, false);
        recreate(didOv);

        if (!absent.empty()) {
          // Depth 2-3 Feasible Ejection Chains when close to closing
          if ((int)absent.size() <= 6 && (it & 1) == 0) {
            int depth = (int)absent.size() <= 3 ? 3 : 2;
            still.clear();
            for (int c : absent) {
              if (!tryFeasibleEjectionChain(c, depth, &absCnt, -1, false))
                still.push_back(c);
            }
            absent.swap(still);
          }
          if (capTight && !absent.empty() && (int)absent.size() <= 12 && (it & 3) == 0) {
            still.clear();
            for (int c : absent) {
              if (!tryCapFreeSwap(c)) still.push_back(c);
            }
            absent.swap(still);
          }
          if (!absent.empty()) {
            still.clear();
            outBuf.clear();
            bool cascade = ((int)absent.size() <= 8);
            for (int c : absent) {
              if (!tryEjectDeep(c, absCnt, outBuf, cascade)) still.push_back(c);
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
        if (accept) {
          commit();
        } else {
          rollback();
          absent = oldAbs;
        }
      }

      if ((it & 4095) == 0) {
        long long mx = 0;
        for (int i = 1; i <= n; i++)
          if (absCnt[i] > mx) mx = absCnt[i];
        if (mx > 100000)
          for (int i = 1; i <= n; i++) absCnt[i] = std::max(1LL, absCnt[i] >> 1);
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
          fullVND(12, 0.15, false);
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

  // Fast Hilbert-order initial construction + immediate Granular VND
  void buildInitial(double vndCap = 0.25) {
    begin();
    double oldBlink = P.blink;
    setPhase(0.0, P.cbar, P.lmax);
    recreate(false);
    setPhase(oldBlink, P.cbar, P.lmax);
    commit();
    saveBest();
    fullVND(12, vndCap, false);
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
  s.buildInitial(std::min(0.25, limit * 0.04));

  int lb = (int)((s.sumQ + s.Q - 1) / s.Q);
  long long itTotal = 0;
  fprintf(stderr, "inicio: rotas=%d dist=%lld lb=%d t=%.2f\n", s.bUsed, s.bTotal, lb,
          elapsed());

  // ---- Phase 1: Interleaved Fleet Reduction (Deep GES + Coupled Overlap Ruin) ----
  if (s.bUsed > lb && limit > 2.0) {
    double fleetDeadline = limit * P.fleet;
    double stallPolish = std::clamp(limit * 0.055, 1.0, 3.3);
    double stallGiveUp = std::clamp(limit * 0.16, 2.2, 9.6);
    s.runFleetReduction(fleetDeadline, stallPolish, stallGiveUp, lb, true, itTotal);
    fprintf(stderr, "frota: fim rotas=%d dist=%lld it=%lld t=%.2f\n", s.bUsed, s.bTotal,
            itTotal, elapsed());
  }

  // ---- Phase 2: Coupled Overlap Ruin + SISR + Ejection Repair + Depth 2-3 VND ----
  s.restoreBest();
  s.fullVND(16, std::min(0.35, std::max(0.08, limit * 0.05)), true);
  if (s.used < s.bUsed || (s.used == s.bUsed && s.total < s.bTotal)) s.saveBest();
  s.restoreBest();
  s.maxRoutes = s.bUsed;
  s.fleetMode = false;
  s.capTight = false;
  s.absW = nullptr;

  double start = elapsed();
  double reserve = std::min(0.45, std::max(0.18, limit * 0.06));
  double span = std::max(1e-9, limit - start - reserve);
  double avgEdge = (double)s.bTotal / std::max(1, s.n + s.bUsed);
  double t0 = std::clamp(1.75 * avgEdge, 55.0, 95.0);
  double tf = 0.4;
  double ratio = tf / t0;
  double T = t0;

  long long it2 = 0, chk = 0;
  long long lastProbeDist = s.bTotal;
  double nextLog = start + std::max(1.5, limit / 12.0);
  double lastVnd = start;
  bool dirtySinceVnd = false;

  while (!g_stop) {
    if ((it2 & 127) == 0) {
      double t = elapsed();
      double frac = (t - start) / span;
      if (frac >= 1.0 || t >= limit - reserve) break;
      T = t0 * std::pow(ratio, frac);

      if (t >= nextLog) {
        nextLog = t + std::max(1.5, limit / 12.0);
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
          s.fullVND(16, 0.30, true);
          if (s.used < s.bUsed || (s.used == s.bUsed && s.total < s.bTotal)) s.saveBest();
          s.restoreBest();
          s.maxRoutes = s.bUsed;
          start = elapsed();
          span = std::max(1e-9, limit - start - reserve);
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

      // Cool-phase periodic VND + Depth 2-3 Distance Ejection Chain polish
      if (frac > 0.45 && dirtySinceVnd && t - lastVnd > std::min(5.0, span * 0.35) &&
          (limit - t) > reserve + 0.5 && s.total <= s.bTotal * 1.008) {
        lastVnd = t;
        dirtySinceVnd = false;
        s.fullVND(14, std::min(0.28, (limit - t) * 0.15), true);
        if (s.used < s.bUsed || (s.used == s.bUsed && s.total < s.bTotal)) {
          s.saveBest();
          s.maxRoutes = s.used;
        }
      }
    }

    it2++;
    s.begin();
    // 30% Coupled Ruin of Overlapping Routes, 62% classic SISR, 8% wide SISR
    double rPick = s.rng.real();
    bool didOv = false;
    if (rPick < 0.30) {
      s.st.ovRuinTried++;
      didOv = s.ruinOverlapping();
      if (!didOv) s.ruin(P.cbar, P.lmax, s.rng.real() < 0.30);
    } else if (rPick < 0.38) {
      s.ruin(18.0, 7.0, s.rng.real() < 0.35);
    } else {
      s.ruin(P.cbar, P.lmax, s.rng.real() < 0.30);
    }
    s.recreate(didOv);

    // Near-feasible Depth 1-2 Ejection Chain repair when 1..2 customers didn't fit!
    if (!s.absent.empty() && s.absent.size() <= 2) {
      bool allFixed = true;
      for (int c : s.absent) {
        if (!s.tryFeasibleEjectionChain(c, 2, nullptr, -1, true)) {
          allFixed = false;
          break;
        }
      }
      if (allFixed) {
        s.absent.clear();
        s.st.ejRepairOk++;
      }
    }

    double thr = -T * std::log(s.rng.real() + 1e-300);
    if (s.absent.empty()) {
      // Lean inline LS on promising candidates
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
    if (didOv) s.st.ovRuinAcc++;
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

  // Final thorough VND + Depth 2-3 Distance Ejection Chain Polish
  s.restoreBest();
  if (!g_stop && elapsed() < limit - 0.05) {
    s.fullVND(20, std::min(0.45, std::max(0.06, limit - elapsed() - 0.03)), true);
    if (s.used < s.bUsed || (s.used == s.bUsed && s.total < s.bTotal)) s.saveBest();
    s.restoreBest();
  }

  s.print();
  fprintf(stderr,
          "iter=%lld rotas=%d dist=%lld t=%.2f | "
          "ejF=%lld/%lld/%lld nonAdj=%lld casc=%lld | "
          "ejD=%lld/%lld/%lld cyc=%lld drop=%lld rep=%lld | ov=%lld/%lld\n",
          itTotal + it2, s.bUsed, s.bTotal, elapsed(), s.st.ejFleetD1, s.st.ejFleetD2,
          s.st.ejFleetD3, s.st.ejNonAdjCap, s.st.ejCascadeClose, s.st.ejDistD1,
          s.st.ejDistD2, s.st.ejDistD3, s.st.ejDistCyc, s.st.ejDistDrop, s.st.ejRepairOk,
          s.st.ovRuinAcc, s.st.ovRuinTried);
  return 0;
}
