// swarm_x9.cpp: Large-scale VRPTW solver (1k..10k+ customers)
// Based on workspace/exp/neon_solver.cpp, enhanced with:
//  1. Compact L2-resident Guided Local Search (EdgePenMap + per-node incident
//     counters) with exact augmented objective across all 6 LS operators and
//     insertion, zero overhead when inactive, and VRPTW-aware arc badness
//     (distance + excess over feasible neighbor baseline + waiting time).
//  2. Stagnation-triggered KGLS Escape Bursts: iterative top-utility arc
//     penalization -> targeted GLS-augmented VND -> bad-arc bridge ruin &
//     GLS-guided recreate -> true-distance basin descent + gentle reheat.
//  3. Directed Perturbation operators for both Distance and Fleet phases:
//     - Bad-Arc / Penalized-Arc Bridge Ruin (directed succNbr[a] + predNbr[b])
//     - Waiting-Time Bottleneck & Worst-Route Overlap Ruin
//     - Fleet-Stall Directed Spillover Ruin + Targeted Slack-Opening Polish +
//       temporary GLS avoidance on blocking arcs.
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

// Compact, cache-resident open-addressing map for directed GLS edge penalties.
// Key packs (u+1, v+1) where 0 represents depot and 1..n are customers.
struct EdgePenMap {
  static constexpr uint32_t CAP = 16384;
  static constexpr uint32_t MASK = CAP - 1;
  static constexpr int MAX_ENTRIES = 6000;
  static constexpr int MAX_PEN = 16;

  struct Slot {
    uint64_t key;
    uint16_t val;
  };

  vector<Slot> slots;
  vector<uint16_t> penOut, penIn;
  int count = 0;

  static inline uint64_t packKey(int u, int v) {
    return ((uint64_t)(u + 1) << 24) | (uint64_t)(v + 1);
  }
  static inline uint32_t hashKey(uint64_t k) {
    k ^= k >> 30;
    k *= 0xbf58476d1ce4e5b9ULL;
    k ^= k >> 27;
    return (uint32_t)k;
  }

  void init(int numCust) {
    slots.assign(CAP, Slot{0, 0});
    penOut.assign(numCust + 1, 0);
    penIn.assign(numCust + 1, 0);
    count = 0;
  }

  void clear() {
    if (count == 0) return;
    std::fill(slots.begin(), slots.end(), Slot{0, 0});
    std::fill(penOut.begin(), penOut.end(), 0);
    std::fill(penIn.begin(), penIn.end(), 0);
    count = 0;
  }

  inline int get(int u, int v) const {
    if (!penOut[u] || !penIn[v]) return 0;
    uint64_t k = packKey(u, v);
    uint32_t idx = hashKey(k) & MASK;
    while (slots[idx].key) {
      if (slots[idx].key == k) return slots[idx].val;
      idx = (idx + 1) & MASK;
    }
    return 0;
  }

  void decay() {
    if (count == 0) return;
    vector<Slot> keep;
    keep.reserve(count);
    for (uint32_t i = 0; i < CAP; i++) {
      if (slots[i].key) {
        uint16_t nv = (uint16_t)(slots[i].val >> 1);
        if (nv > 0) keep.push_back(Slot{slots[i].key, nv});
      }
    }
    std::fill(slots.begin(), slots.end(), Slot{0, 0});
    std::fill(penOut.begin(), penOut.end(), 0);
    std::fill(penIn.begin(), penIn.end(), 0);
    count = 0;
    for (const Slot& s : keep) {
      int u = (int)((s.key >> 24) - 1);
      int v = (int)((s.key & 0xFFFFFFULL) - 1);
      uint32_t idx = hashKey(s.key) & MASK;
      while (slots[idx].key) idx = (idx + 1) & MASK;
      slots[idx] = s;
      penOut[u]++;
      penIn[v]++;
      count++;
    }
  }

  void inc(int u, int v, int add = 1) {
    if (u == 0 && v == 0) return;
    if (count >= MAX_ENTRIES) decay();
    uint64_t k = packKey(u, v);
    uint32_t idx = hashKey(k) & MASK;
    while (slots[idx].key) {
      if (slots[idx].key == k) {
        int nv = (int)slots[idx].val + add;
        slots[idx].val = (uint16_t)(nv > MAX_PEN ? MAX_PEN : nv);
        return;
      }
      idx = (idx + 1) & MASK;
    }
    slots[idx] = Slot{k, (uint16_t)(add > MAX_PEN ? MAX_PEN : add)};
    penOut[u]++;
    penIn[v]++;
    count++;
  }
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
  vector<int> minOutD, minInD;  // feasible arc distance baselines for GLS badness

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

  // GLS state
  EdgePenMap penMap;
  bool glsActive = false;
  int glsLambda = 0;
  int glsBursts = 0;
  int glsWins = 0;
  int dirWins = 0;
  int fleetPolishWins = 0;

  // Reusable scratch buffers
  vector<int> order, cand, still, outBuf, vndQ;
  vector<char> inVndQ;
  vector<std::pair<double, int>> keys;
  vector<int> glsTouched, glsSeeds;
  vector<char> glsTouchedFlag;

  explicit Solver(Params p, uint64_t seed) : P(p), rng(seed) {}

  inline int S(int r) const { return n + 1 + 2 * r; }
  inline int T(int r) const { return n + 2 + 2 * r; }
  inline bool isCust(int i) const { return i >= 1 && i <= n; }
  inline int normNode(int i) const { return isCust(i) ? i : 0; }

  inline int edgePen(int a, int b) const {
    if (!glsActive) return 0;
    return penMap.get(normNode(a), normNode(b));
  }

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
    minOutD.assign(n + 1, 0);
    minInD.assign(n + 1, 0);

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

      // Baseline minimum feasible outgoing/incoming distance for arc badness
      int d0 = dist(0, a);
      int mo = d0;
      int slim = std::min(sc, 8);
      const Nbr* sn = &succNbr[(size_t)a * Kd];
      for (int k = 0; k < slim; k++)
        if (sn[k].d < mo) mo = sn[k].d;
      if (slim == 0 && K > 1) mo = std::min(mo, (int)nb[1].d);
      minOutD[a] = mo;

      int mi = d0;
      int plim = std::min(pc, 8);
      const Nbr* pn = &predNbr[(size_t)a * Kd];
      for (int k = 0; k < plim; k++)
        if (pn[k].d < mi) mi = pn[k].d;
      if (plim == 0 && K > 1) mi = std::min(mi, (int)nb[1].d);
      minInD[a] = mi;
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
    glsTouchedFlag.assign(n + 1, 0);
    penMap.init(n);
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

  // ---- VRPTW-Aware Arc Badness for GLS & Directed Perturbation ----
  inline double arcBadness(int a, int b) const {
    int na = normNode(a), nb = normNode(b);
    if (na == 0 && nb == 0) return 0.0;
    int d = D[a].dn;
    if (na > 0 && nb > 0) {
      double base = 0.5 * (minOutD[na] + minInD[nb]);
      double excess = std::max(0.0, (double)d - base);
      int wait = std::max(0, N[nb].e - (D[a].E + N[a].s + d));
      double wTerm = std::min((double)wait, 1.5 * std::max(1, d));
      return 0.45 * d + 0.55 * excess + 0.12 * wTerm;
    }
    int c = (na > 0) ? na : nb;
    int base = (na > 0) ? minOutD[c] : minInD[c];
    double excess = std::max(0.0, (double)d - (double)base);
    return 0.35 * d + 0.35 * excess;
  }

  // ---- Fast Insertion with Precomputed Distances, Best-Fit & Optional GLS ----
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
    if (glsActive) sc += glsLambda * (edgePen(a, c) + edgePen(c, b) - edgePen(a, b));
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
    if (glsActive) sc += glsLambda * (edgePen(a, c) + edgePen(c, b) - edgePen(a, b));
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
    if (glsActive) sc += glsLambda * (edgePen(a, c) + edgePen(c, b) - edgePen(a, b));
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

  // ---- Local Search Operators (Exact True + Optional GLS Augmented Cost) ----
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
    if (!dropR2) {
      int aug = delta;
      if (glsActive) {
        aug += glsLambda * (edgePen(a, d) + edgePen(c, b) - edgePen(a, b) - edgePen(c, d));
      }
      if (aug >= 0) return false;
      if (std::max(D[c].E + N[c].s + cb, N[b].e) > D[b].L) return false;
    }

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
    int bestLen = 0, bestAug = 0;
    bool bestDrops = false;
    int basePen = glsActive ? (edgePen(w, u) - edgePen(p, u) - edgePen(w, x)) : 0;
    for (int len = 1; len <= P.seg && isCust(v); len++) {
      load += N[v].q;
      if (load > Q) break;
      int nv = D[v].nx;
      int vx = dist(v, x);
      bool drops = (len == R[ru].cnt);
      int delta = dist(p, nv) - D[p].dn - D[v].dn + wu + vx - D[w].dn;
      int aug = delta;
      if (glsActive) {
        int pnv = drops ? 0 : edgePen(p, nv);
        aug += glsLambda * (basePen + pnv + edgePen(v, x) - edgePen(v, nv));
      }
      bool better = drops ? (!bestDrops || aug < bestAug)
                          : (!bestDrops && aug < bestAug);
      if (better && std::max(t + N[v].s + vx, N[x].e) <= D[x].L) {
        bestAug = aug;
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
    int aug = delta;
    if (glsActive) {
      aug += glsLambda * (edgePen(pu, v) + edgePen(v, nu) + edgePen(pv, u) + edgePen(u, nv) -
                          edgePen(pu, u) - edgePen(u, nu) - edgePen(pv, v) - edgePen(v, nv));
    }
    if (aug >= 0) return false;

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
    if (!glsActive && uv + pvx - D[u].dn - D[pv].dn >= std::max(D[u].dn, D[pv].dn))
      return false;

    int A[2], B[2], na = 0, nb = 0;
    for (int z = x; na < 2 && isCust(z); z = D[z].nx) A[na++] = z;
    for (int z = v; nb < 2 && isCust(z); z = D[z].nx) B[nb++] = z;

    int best = 0, bi = 0, bj = 0, qa = 0;
    int basePen = glsActive ? (edgePen(u, v) + edgePen(pv, x) - edgePen(u, x) - edgePen(pv, v)) : 0;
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
        int aug = delta;
        if (glsActive) {
          aug += glsLambda * (basePen + edgePen(bl, an) + edgePen(al, bn) -
                              edgePen(al, an) - edgePen(bl, bn));
        }
        if (aug >= best) continue;
        if (R[r1].load - qa + qb > Q || R[r2].load - qb + qa > Q) continue;
        if (!checkChain(u, B, j, an) || !checkChain(pv, A, i, bn)) continue;
        best = aug;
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
    if (!glsActive && delta >= 0) return false;

    int seg[28];
    int len = 0;
    for (int z = b; isCust(z) && len < 26; z = D[z].nx) {
      seg[len++] = z;
      if (z == c) break;
    }
    if (len < 2 || seg[len - 1] != c) return false;

    if (glsActive) {
      int penDelta = edgePen(a, c) + edgePen(b, d) - edgePen(a, b) - edgePen(c, d);
      for (int k = 0; k < len - 1; k++)
        penDelta += edgePen(seg[k + 1], seg[k]) - edgePen(seg[k], seg[k + 1]);
      if (delta + glsLambda * penDelta >= 0) return false;
    }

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
    int aug = delta;
    if (glsActive) {
      aug += glsLambda * (edgePen(p, x) + edgePen(w, u) + edgePen(u, y) -
                          edgePen(p, u) - edgePen(u, x) - edgePen(w, y));
    }
    if (aug >= 0) return false;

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

  // Targeted active-queue VND (works under both true and GLS-augmented objectives)
  bool targetedVND(const vector<int>& seeds, int lim, double maxSec, int maxOps,
                   bool checkMerges, bool trackNewBest, vector<int>* recordTouched = nullptr) {
    double tStart = elapsed();
    bool anyImp = false;
    begin();
    vndQ.clear();
    auto pushQ = [&](int u) {
      if (isCust(u) && !inVndQ[u] && D[u].rt >= 0) {
        inVndQ[u] = 1;
        vndQ.push_back(u);
      }
    };
    for (int s : seeds) {
      if (!isCust(s) || D[s].rt < 0) continue;
      pushQ(s);
      pushQ(D[s].pv);
      pushQ(D[s].nx);
      int kmax = std::min(5, K);
      const Nbr* nb = &nbr[(size_t)s * K];
      for (int k = 1; k < kmax; k++) pushQ(nb[k].id);
    }
    auto enqueueNbrs = [&](int u) {
      pushQ(u);
      pushQ(D[u].pv);
      pushQ(D[u].nx);
      int kmax = std::min(6, K);
      const Nbr* nb = &nbr[(size_t)u * K];
      for (int k = 1; k < kmax; k++) pushQ(nb[k].id);
    };

    size_t head = 0;
    int ops = 0;
    while (head < vndQ.size()) {
      if ((++ops & 63) == 0 && (g_stop || ops >= maxOps || elapsed() - tStart > maxSec))
        break;
      int u = vndQ[head++];
      inVndQ[u] = 0;
      if (D[u].rt < 0) continue;
      if (polishNodeFull(u, lim)) {
        anyImp = true;
        if (recordTouched && !glsTouchedFlag[u]) {
          glsTouchedFlag[u] = 1;
          recordTouched->push_back(u);
        }
        enqueueNbrs(u);
        if (trackNewBest && absent.empty() &&
            (used < bUsed || (used == bUsed && total < bTotal))) {
          commit();
          saveBest();
          maxRoutes = used;
          begin();
        }
      }
    }
    while (head < vndQ.size()) inVndQ[vndQ[head++]] = 0;

    if (checkMerges && !g_stop && elapsed() - tStart <= maxSec) {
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
          if (R[r1].load + R[r2].load <= Q && try2optStar(last1, d, sn[k].d)) {
            anyImp = true;
            break;
          }
        }
      }
    }
    commit();
    if (trackNewBest && absent.empty() &&
        (used < bUsed || (used == bUsed && total < bTotal))) {
      saveBest();
      maxRoutes = used;
    }
    return anyImp;
  }

  void fullVND(int lim = 16, double maxSec = 0.4) {
    bool prevGls = glsActive;
    glsActive = false;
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
    glsActive = prevGls;
  }

  // ---- Ruin & Recreate + Directed Perturbation Operators ----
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

    if (absW && m > 1 && rng.real() < 0.35) {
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

  // Ruin one string (or split string) containing customer c on its route
  bool ruinRouteAt(int c, double lsmax, bool noSplit = false) {
    if (!isCust(c)) return false;
    int r = D[c].rt;
    if (r < 0 || ruined[r] == epoch) return false;
    ruined[r] = epoch;
    int m = R[r].cnt;
    int lt = (int)(1 + rng.real() * std::min((double)m, lsmax));
    int keep = 0;
    if (!noSplit && lt < m && rng.real() < P.split) {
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
    return true;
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
      if (ruinRouteAt(nb[k].id, lsmax, false)) done++;
    }
  }

  // Directed Perturbation 1: Bad-Arc / Penalized-Arc Bridge Ruin
  // Breaks arc (a, b) and ruins compatible succNbr[a] and predNbr[b] routes!
  void ruinDirectedBridge(int a, int b, double cbarUse, double lmaxUse) {
    double avg = used ? (double)(n - absent.size()) / used : 1.0;
    double lsmax = std::min(lmaxUse, avg);
    double ksmax = std::max(2.0, 4.0 * cbarUse / (1.0 + lsmax) - 1.0);
    int ks = std::clamp((int)(2 + rng.real() * ksmax), 2, 10);
    int done = 0;

    int anchor = isCust(a) ? a : b;
    if (isCust(anchor) && ruinRouteAt(anchor, std::max(2.0, lsmax), true)) done++;

    int ka = 0, kb = 0;
    int scA = isCust(a) ? succCnt[a] : 0;
    int pcB = isCust(b) ? predCnt[b] : 0;
    const Nbr* snA = isCust(a) ? &succNbr[(size_t)a * Kd] : nullptr;
    const Nbr* pnB = isCust(b) ? &predNbr[(size_t)b * Kd] : nullptr;

    // Interleave directed feasible successors of a and predecessors of b
    while (done < ks && (ka < scA || kb < pcB)) {
      if (ka < scA) {
        if (ruinRouteAt(snA[ka++].id, lsmax, false)) done++;
        if (done >= ks) break;
      }
      if (kb < pcB) {
        if (ruinRouteAt(pnB[kb++].id, lsmax, false)) done++;
      }
    }
    // Fallback to undirected spatio-temporal neighborhood of anchor
    if (done < ks && isCust(anchor)) {
      const Nbr* nb = &nbr[(size_t)anchor * K];
      for (int k = 1; k < K && done < ks; k++) {
        if (ruinRouteAt(nb[k].id, lsmax, false)) done++;
      }
    }
  }

  // Directed Perturbation 2: Sample worst / penalized arc and apply Bridge Ruin
  void ruinDirectedBadArc(double cbarUse, double lmaxUse) {
    int bestA = -1, bestB = -1;
    double bestSc = -1.0;
    int samples = std::min(18, n);
    for (int t = 0; t < samples; t++) {
      int c = 1 + rng.below(n);
      if (D[c].rt < 0) continue;
      int a = c, b = D[c].nx;
      double sc = arcBadness(a, b) * (1.0 + 1.6 * penMap.get(normNode(a), normNode(b)));
      if (sc > bestSc) bestSc = sc, bestA = a, bestB = b;
      int pv = D[c].pv;
      if (!isCust(pv)) {
        double sc0 = arcBadness(pv, c) * (1.0 + 1.6 * penMap.get(0, c));
        if (sc0 > bestSc) bestSc = sc0, bestA = pv, bestB = c;
      }
    }
    if (bestA >= 0)
      ruinDirectedBridge(bestA, bestB, cbarUse, lmaxUse);
    else
      ruin(cbarUse, lmaxUse, true);
  }

  // Directed Perturbation 3: Waiting-Time Bottleneck OR Worst-Route Overlap Ruin
  void ruinDirectedWaitOrCluster(double cbarUse, double lmaxUse) {
    if (activeR.empty()) {
      ruin(cbarUse, lmaxUse, true);
      return;
    }
    double avg = used ? (double)(n - absent.size()) / used : 1.0;
    double lsmax = std::min(lmaxUse, avg);
    double ksmax = std::max(2.0, 4.0 * cbarUse / (1.0 + lsmax) - 1.0);
    int ks = std::clamp((int)(2 + rng.real() * ksmax), 2, 10);

    if (rng.real() < 0.50) {
      // Waiting-time / detour bottleneck customer
      int bestC = -1;
      double bestW = -1.0;
      int samples = std::min(20, n);
      for (int t = 0; t < samples; t++) {
        int c = 1 + rng.below(n);
        if (D[c].rt < 0) continue;
        int pv = D[c].pv, nx = D[c].nx;
        int wait = std::max(0, N[c].e - (D[pv].E + N[pv].s + D[pv].dn));
        double w = 0.5 * wait + arcBadness(pv, c) + arcBadness(c, nx);
        if (w > bestW) bestW = w, bestC = c;
      }
      if (bestC < 0) {
        ruin(cbarUse, lmaxUse, true);
        return;
      }
      int done = 0;
      if (ruinRouteAt(bestC, lsmax, true)) done++;
      int pc = predCnt[bestC], sc = succCnt[bestC];
      const Nbr* pn = &predNbr[(size_t)bestC * Kd];
      const Nbr* sn = &succNbr[(size_t)bestC * Kd];
      int kp = 0, ksIdx = 0;
      while (done < ks && (kp < pc || ksIdx < sc)) {
        if (kp < pc && ruinRouteAt(pn[kp++].id, lsmax, false)) done++;
        if (done >= ks) break;
        if (ksIdx < sc && ruinRouteAt(sn[ksIdx++].id, lsmax, false)) done++;
      }
      return;
    }

    // Worst-route overlap ruin: find a bloated route and ruin its overlapping neighbors
    int bestR = -1;
    double bestBad = -1.0;
    int rSamples = std::min(8, (int)activeR.size());
    for (int t = 0; t < rSamples; t++) {
      int r = activeR[rng.below((int)activeR.size())];
      if (!R[r].cnt) continue;
      double sumB = 0.0;
      for (int a = S(r); a != T(r); a = D[a].nx) {
        int b = D[a].nx;
        sumB += arcBadness(a, b) * (1.0 + 1.2 * penMap.get(normNode(a), normNode(b)));
      }
      double avgB = sumB / (R[r].cnt + 1);
      if (avgB > bestBad) bestBad = avgB, bestR = r;
    }
    if (bestR < 0) {
      ruin(cbarUse, lmaxUse, true);
      return;
    }
    // Collect 2-3 spaced anchors along bestR before ruining bestR
    int anchors[3], na = 0;
    int m = R[bestR].cnt;
    int step = std::max(1, m / 3);
    int idx = 0;
    for (int v = D[S(bestR)].nx; v != T(bestR) && na < 3; v = D[v].nx, idx++) {
      if (idx == 0 || idx == step || idx == m - 1) anchors[na++] = v;
    }
    int done = 0;
    if (na > 0 && ruinRouteAt(anchors[rng.below(na)], std::max(3.0, lsmax), false)) done++;
    for (int k = 1; k < K && done < ks; k++) {
      for (int j = 0; j < na && done < ks; j++) {
        int u = nbr[(size_t)anchors[j] * K + k].id;
        if (ruinRouteAt(u, lsmax, false)) done++;
      }
    }
  }

  // Directed Perturbation 4: Fleet-Stall Spillover Ruin around stubborn absent customer
  void ruinFleetDirected(const vector<long long>& absCnt, double cbarUse, double lmaxUse) {
    if (absent.empty()) {
      ruin(cbarUse, lmaxUse, false);
      return;
    }
    // Pick stubborn absent customer (high absCnt with mild jitter)
    int seedC = absent[0];
    double bestScoreC = -1.0;
    for (int c : absent) {
      double sc = (double)absCnt[c] * (0.85 + 0.30 * rng.real());
      if (sc > bestScoreC) bestScoreC = sc, seedC = c;
    }

    double avg = used ? (double)(n - absent.size()) / used : 1.0;
    double lsmax = std::min(lmaxUse, avg);
    double ksmax = std::max(2.0, 4.0 * cbarUse / (1.0 + lsmax) - 1.0);
    int ks = std::clamp((int)(2 + rng.real() * ksmax), 2, 12);
    int primaryLim = std::min(ks, 4);
    int done = 0;
    int spillSeeds[8], nSpill = 0;

    auto ruinTargetCust = [&](int u) {
      int r = D[u].rt;
      if (r < 0 || ruined[r] == epoch) return false;
      int anchor = u;
      // Half the time, ruin around the worst arc on target route to open maximum slack!
      if (rng.real() < 0.50) {
        double worstB = -1.0;
        for (int a = S(r); a != T(r); a = D[a].nx) {
          int b = D[a].nx;
          double bd = arcBadness(a, b) * (1.0 + 1.5 * penMap.get(normNode(a), normNode(b)));
          if (bd > worstB) {
            worstB = bd;
            anchor = isCust(a) ? a : (isCust(b) ? b : u);
          }
        }
      }
      if (ruinRouteAt(anchor, lsmax, false)) {
        if (nSpill < 8) spillSeeds[nSpill++] = anchor;
        return true;
      }
      return false;
    };

    // 1. Ruin routes that are temporally/spatially compatible with seedC
    int pc = predCnt[seedC], sc = succCnt[seedC];
    const Nbr* pn = &predNbr[(size_t)seedC * Kd];
    const Nbr* sn = &succNbr[(size_t)seedC * Kd];
    int kp = 0, ksIdx = 0;
    while (done < primaryLim && (kp < pc || ksIdx < sc)) {
      if (kp < pc && ruinTargetCust(pn[kp++].id)) done++;
      if (done >= primaryLim) break;
      if (ksIdx < sc && ruinTargetCust(sn[ksIdx++].id)) done++;
    }
    // 2. Spillover routes adjacent to the ruined primary routes so displaced load can move
    for (int k = 1; k < K && done < ks; k++) {
      for (int j = 0; j < nSpill && done < ks; j++) {
        int v = nbr[(size_t)spillSeeds[j] * K + k].id;
        if (ruinRouteAt(v, lsmax, false)) done++;
      }
      if (nSpill == 0) {
        int v = nbr[(size_t)seedC * K + k].id;
        if (ruinRouteAt(v, lsmax, false)) done++;
      }
    }
  }

  // ---- Stagnation-Triggered KGLS + Directed Perturbation Escape Burst ----
  bool glsEscapeBurst(double maxBurstSec, double avgEdge, int cycleIdx, double limit) {
    double burstStart = elapsed();
    if (g_stop || burstStart >= limit - 0.50) return false;
    double budget = std::min(maxBurstSec, std::max(0.08, (limit - burstStart - 0.45) * 0.25));

    glsBursts++;
    long long startBestTotal = bTotal;
    int startBestUsed = bUsed;

    // Start near a strong local optimum
    if (used > bUsed || total > bTotal * 1.012) {
      restoreBest();
      absent.clear();
    }

    // Adaptive penalty weight alpha cycling across stagnation rounds
    static constexpr double alphas[4] = {0.16, 0.24, 0.34, 0.20};
    if ((cycleIdx & 3) == 3 && penMap.count > 0) penMap.decay();
    double alpha = alphas[cycleIdx & 3];
    glsLambda = std::clamp((int)(alpha * avgEdge), 1, 100000);

    int numSteps = (budget >= 0.22) ? 5 : 3;
    int topM = std::clamp(std::max(3, used / 12), 3, 12);
    int vndOpsPerStep = std::clamp(n / 2, 350, 2200);

    glsTouched.clear();
    struct ArcCand {
      double util;
      int a, b;
    };
    vector<ArcCand> topArcs;
    topArcs.reserve(topM + 1);

    for (int step = 0; step < numSteps && !g_stop; step++) {
      double now = elapsed();
      if (now - burstStart >= budget * 0.78) break;

      // 1. Find top-M highest-utility bad arcs in current solution
      topArcs.clear();
      for (int r : activeR) {
        if (!R[r].cnt) continue;
        for (int a = S(r); a != T(r); a = D[a].nx) {
          int b = D[a].nx;
          int na = normNode(a), nb = normNode(b);
          if (na == 0 && nb == 0) continue;
          double bd = arcBadness(a, b);
          if (bd <= 1e-6) continue;
          int p = penMap.get(na, nb);
          double util = (bd / (1.0 + p)) * (0.97 + 0.06 * rng.real());
          if ((int)topArcs.size() < topM) {
            topArcs.push_back(ArcCand{util, a, b});
            if ((int)topArcs.size() == topM) {
              std::sort(topArcs.begin(), topArcs.end(),
                        [](const ArcCand& x, const ArcCand& y) { return x.util > y.util; });
            }
          } else if (util > topArcs.back().util) {
            topArcs.back() = ArcCand{util, a, b};
            for (int i = topM - 1; i > 0 && topArcs[i].util > topArcs[i - 1].util; i--)
              std::swap(topArcs[i], topArcs[i - 1]);
          }
        }
      }
      if (topArcs.empty()) break;

      // 2. Penalize selected arcs and gather seed customers
      glsSeeds.clear();
      for (const ArcCand& ac : topArcs) {
        penMap.inc(normNode(ac.a), normNode(ac.b), 1);
        if (isCust(ac.a)) {
          glsSeeds.push_back(ac.a);
          if (!glsTouchedFlag[ac.a]) glsTouchedFlag[ac.a] = 1, glsTouched.push_back(ac.a);
        }
        if (isCust(ac.b)) {
          glsSeeds.push_back(ac.b);
          if (!glsTouchedFlag[ac.b]) glsTouchedFlag[ac.b] = 1, glsTouched.push_back(ac.b);
        }
      }

      // 3. Targeted GLS-augmented local search around newly penalized arcs
      glsActive = true;
      double stepSec = std::max(0.015, (budget * 0.72) / numSteps);
      targetedVND(glsSeeds, 14, stepSec, vndOpsPerStep, false, true, &glsTouched);
      glsActive = false;

      // 4. Directed Bridge Ruin + GLS-guided Recreate on a still-surviving penalized arc
      if (!g_stop && elapsed() - burstStart < budget * 0.78) {
        int pickA = -1, pickB = -1;
        for (const ArcCand& ac : topArcs) {
          bool stillPresent = false;
          if (isCust(ac.a) && D[ac.a].rt >= 0 &&
              (D[ac.a].nx == ac.b || (!isCust(ac.b) && !isCust(D[ac.a].nx))))
            stillPresent = true;
          else if (!isCust(ac.a) && isCust(ac.b) && D[ac.b].rt >= 0 &&
                   !isCust(D[ac.b].pv))
            stillPresent = true;
          if (stillPresent) {
            pickA = ac.a;
            pickB = ac.b;
            break;
          }
        }
        if (pickA >= 0) {
          begin();
          ruinDirectedBridge(pickA, pickB, 14.0, 8.0);
          glsActive = true;
          recreate();
          glsActive = false;
          if (absent.empty()) {
            leanLocalSearch(order, P.lsk);
            long long tol = std::max(20LL, (long long)(glsLambda * 2.5));
            if (used < oUsed || total <= oTotal + tol) {
              commit();
              for (int c : order) {
                if (isCust(c) && !glsTouchedFlag[c]) {
                  glsTouchedFlag[c] = 1;
                  glsTouched.push_back(c);
                }
              }
              if (used < bUsed || (used == bUsed && total < bTotal)) {
                saveBest();
                maxRoutes = used;
              }
            } else {
              rollback();
              absent.clear();
            }
          } else {
            rollback();
            absent.clear();
          }
        }
      }
    }

    // 5. True-distance local descent on the entire modified basin
    glsActive = false;
    if (!glsTouched.empty() && !g_stop) {
      double rem = std::max(0.02, budget - (elapsed() - burstStart));
      targetedVND(glsTouched, 16, rem, std::clamp(n, 800, 4500), true, true, nullptr);
    }
    for (int u : glsTouched) glsTouchedFlag[u] = 0;
    glsTouched.clear();

    bool improved = (bUsed < startBestUsed) ||
                    (bUsed == startBestUsed && bTotal < startBestTotal);
    if (improved) {
      glsWins++;
      if (penMap.count > 160) penMap.decay();
      restoreBest();
      return true;
    }

    // Keep the new perturbed basin if close enough for SA-SISR to explore; else restore
    if (used > bUsed || total > bTotal * 1.018) {
      restoreBest();
    }
    return false;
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

  // Short Distance Compression Burst inside Phase 1 (with Directed Ruin + mini-GLS)
  long long compressDistance(double duration, double t0, double tf) {
    restoreBest();
    absent.clear();
    fleetMode = false;
    capTight = false;
    absW = nullptr;
    glsActive = false;
    penMap.clear();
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
    double lastImpT = start;
    bool didGls = false;

    while (!g_stop) {
      if ((it & 127) == 0) {
        double t = elapsed();
        double frac = (t - start) / span;
        if (frac >= 1.0) break;
        T = t0 * std::pow(ratio, frac);

        // One quick GLS burst if distance compression stalls mid-burst
        if (!didGls && duration >= 1.1 && frac > 0.35 && frac < 0.78 &&
            (t - lastImpT) > duration * 0.28) {
          didGls = true;
          double avgE = (double)bTotal / std::max(1, n + bUsed);
          if (glsEscapeBurst(std::min(0.25, duration * 0.18), avgE, 0, endT + 0.45)) {
            lastImpT = elapsed();
          }
          penMap.clear();
          glsActive = false;
        }
      }
      it++;
      begin();
      double rv = rng.real();
      if (rv < 0.12)
        ruinDirectedBadArc(P.cbar + 3.0, P.lmax);
      else if (rv < 0.20)
        ruinDirectedWaitOrCluster(P.cbar + 2.0, P.lmax);
      else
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
        lastImpT = elapsed();
      }
      if (++chk >= std::max(30000LL, 10LL * n)) {
        chk = 0;
        if (total > bTotal * 1.03 || used > bUsed) restoreBest();
      }
    }
    glsActive = false;
    penMap.clear();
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
  // Enhanced with Directed Spillover Ruin, Targeted Slack-Opening Polish & Blocking-Arc GLS
  bool runFleetReduction(double deadline, double stallPolishSec, double stallGiveUpSec,
                         int lb, bool allowMidPolish, long long& itTotal) {
    if (bUsed <= lb || elapsed() >= deadline) return false;
    vector<long long> absCnt(n + 1, 1);
    absW = &absCnt;
    fleetMode = true;
    glsActive = false;
    penMap.clear();

    double db = P.blink, dc = P.cbar, dl = P.lmax;
    setPhase(P.fblink, P.fcbar, P.flmax);

    int startUsed = bUsed;
    int polishesAtCurrentK = 0;
    vector<int> fleetLocalBuf;
    fleetLocalBuf.reserve(96);

    auto dropRoute = [&](bool diversify) {
      int pick = -1;
      double bestVal = 1e300;
      for (int r : activeR) {
        if (!R[r].cnt) continue;
        double v = 0;
        for (int c = D[S(r)].nx; c != T(r); c = D[c].nx) v += (double)absCnt[c];
        v += 1e-3 * R[r].cnt;
        if (diversify) v *= (0.80 + 0.40 * rng.real());
        v += 1e-6 * rng.real();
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
      penMap.clear();
    };

    restoreBest();
    absent.clear();
    maxRoutes = used;
    dropRoute(false);

    vector<int> oldAbs;
    int bestAbs = (int)absent.size();
    double lastDrop = elapsed();
    double lastProgress = lastDrop;
    long long it = 0;
    int itersSinceBestAbs = 0;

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
          // Penalize currently stuck absent customers so next drop tries a different route
          for (int c : absent) absCnt[c] += 6;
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
          dropRoute(polishesAtCurrentK > 0);
          bestAbs = (int)absent.size();
          itersSinceBestAbs = 0;
          lastDrop = elapsed();
          lastProgress = lastDrop;
          continue;
        }
        if (stalled > stallGiveUpSec || sinceDrop > stallGiveUpSec * 2.2) break;

        // Targeted Slack-Opening Local Polish on routes compatible with stubborn absent nodes
        if (absent.size() <= 8 && itersSinceBestAbs >= 64) {
          fleetLocalBuf.clear();
          int seenR[8], nSeenR = 0;
          for (int c : absent) {
            int pc = std::min(6, predCnt[c]);
            const Nbr* pn = &predNbr[(size_t)c * Kd];
            for (int k = 0; k < pc && nSeenR < 8; k++) {
              int r = D[pn[k].id].rt;
              if (r < 0) continue;
              bool dup = false;
              for (int j = 0; j < nSeenR; j++)
                if (seenR[j] == r) dup = true;
              if (!dup) seenR[nSeenR++] = r;
            }
            int sc = std::min(6, succCnt[c]);
            const Nbr* sn = &succNbr[(size_t)c * Kd];
            for (int k = 0; k < sc && nSeenR < 8; k++) {
              int r = D[sn[k].id].rt;
              if (r < 0) continue;
              bool dup = false;
              for (int j = 0; j < nSeenR; j++)
                if (seenR[j] == r) dup = true;
              if (!dup) seenR[nSeenR++] = r;
            }
          }
          for (int j = 0; j < nSeenR && (int)fleetLocalBuf.size() < 72; j++) {
            int r = seenR[j];
            for (int v = D[S(r)].nx; v != T(r) && (int)fleetLocalBuf.size() < 72; v = D[v].nx)
              fleetLocalBuf.push_back(v);
          }
          if (!fleetLocalBuf.empty()) {
            begin();
            glsActive = false;
            leanLocalSearch(fleetLocalBuf, 8);
            still.clear();
            int insCnt = 0;
            for (int c : absent) {
              if (findInsertion(c)) {
                insertAfter(c, bestAfter);
                insCnt++;
              } else {
                still.push_back(c);
              }
            }
            if (insCnt > 0 || used < oUsed || total < oTotal) {
              commit();
              if (insCnt > 0) {
                absent.swap(still);
                fleetPolishWins++;
              }
            } else {
              rollback();
            }
            if (absent.empty()) {
              saveBest();
              lastDrop = elapsed();
              lastProgress = lastDrop;
              polishesAtCurrentK = 0;
              itersSinceBestAbs = 0;
              if (bUsed <= lb) break;
              dropRoute(false);
              bestAbs = (int)absent.size();
              continue;
            }
          }
        }

        // On deeper fleet stall, penalize worst arcs on blocking routes around absent nodes
        if (itersSinceBestAbs >= 200 && (it & 127) == 0 && !absent.empty()) {
          int c = absent[rng.below((int)absent.size())];
          int pc = std::min(8, predCnt[c]);
          const Nbr* pn = &predNbr[(size_t)c * Kd];
          int penDone = 0;
          for (int k = 0; k < pc && penDone < 4; k++) {
            int r = D[pn[k].id].rt;
            if (r < 0 || !R[r].cnt) continue;
            int ba = -1, bb = -1;
            double bestU = -1.0;
            for (int a = S(r); a != T(r); a = D[a].nx) {
              int b = D[a].nx;
              double u = arcBadness(a, b) / (1.0 + penMap.get(normNode(a), normNode(b)));
              if (u > bestU) bestU = u, ba = a, bb = b;
            }
            if (ba >= 0) {
              penMap.inc(normNode(ba), normNode(bb), 1);
              penDone++;
            }
          }
        }
      }

      it++;
      itTotal++;
      itersSinceBestAbs++;
      oldAbs = absent;
      begin();
      bool useDirFleet = (itersSinceBestAbs >= 96 && rng.real() < 0.35);
      if (useDirFleet) {
        ruinFleetDirected(absCnt, P.cbar, P.lmax);
        if (penMap.count > 0) {
          double avgE = (double)bTotal / std::max(1, n + bUsed);
          glsLambda = std::clamp((int)(0.18 * avgE), 1, 50000);
          glsActive = true;
        }
        recreate();
        glsActive = false;
      } else {
        ruin(P.cbar, P.lmax, false);
        recreate();
      }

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
        itersSinceBestAbs = 0;
        if (bestAbs <= 18) lastProgress = elapsed();
      }

      if (absent.empty()) {
        saveBest();
        lastDrop = elapsed();
        lastProgress = lastDrop;
        polishesAtCurrentK = 0;
        itersSinceBestAbs = 0;
        if (bUsed <= lb) break;
        if ((startUsed - bUsed) % 10 == 0 && bUsed > lb) {
          fullVND(12, 0.15);
          if (used < bUsed || (used == bUsed && total < bTotal)) saveBest();
          if (bUsed <= lb) break;
        }
        dropRoute(false);
        bestAbs = (int)absent.size();
      }
    }

    setPhase(db, dc, dl);
    fleetMode = false;
    capTight = false;
    absW = nullptr;
    glsActive = false;
    penMap.clear();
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

  // ---- Phase 1: Interleaved Fleet Reduction + Distance Compression ----
  if (s.bUsed > lb && limit > 2.0) {
    double fleetDeadline = limit * P.fleet;
    double stallPolish = std::clamp(limit * 0.055, 1.2, 3.3);
    double stallGiveUp = std::clamp(limit * 0.16, 2.5, 9.6);
    s.runFleetReduction(fleetDeadline, stallPolish, stallGiveUp, lb, true, itTotal);
    fprintf(stderr, "frota: fim rotas=%d dist=%lld it=%lld fpol=%d t=%.2f\n", s.bUsed,
            s.bTotal, itTotal, s.fleetPolishWins, elapsed());
  }

  // ---- Phase 2: Calibrated Multi-Scale SISR + GLS Escape + Directed Perturbation ----
  s.restoreBest();
  s.glsActive = false;
  s.penMap.clear();
  s.fullVND(16, 0.35);
  if (s.used < s.bUsed || (s.used == s.bUsed && s.total < s.bTotal)) s.saveBest();
  s.restoreBest();
  s.maxRoutes = s.bUsed;
  s.fleetMode = false;
  s.capTight = false;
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
  double lastBestTime = start;
  double lastSigTime = start;
  long long lastSigDist = s.bTotal;
  int lastSigUsed = s.bUsed;
  double lastGlsTime = start;
  double reheatUntil = 0.0;
  double reheatFloor = 0.0;
  int glsCycle = 0;
  bool dirtySinceVnd = false;

  double glsStallSec = std::clamp(span * 0.11, 0.35, 2.0);
  double glsSigStallSec = std::clamp(span * 0.18, 0.55, 3.8);
  double glsCooldownSec = std::clamp(span * 0.13, 0.45, 2.5);
  double glsMaxBurstSec = std::clamp(span * 0.045, 0.14, 0.38);
  double dirProb = 0.14;

  while (!g_stop) {
    if ((it2 & 127) == 0) {
      double t = elapsed();
      double frac = (t - start) / span;
      if (frac >= 1.0 || t >= limit - 0.45) break;
      T = t0 * std::pow(ratio, frac);
      if (t < reheatUntil && T < reheatFloor) T = reheatFloor;
      double stallFrac = (t - lastBestTime) / std::max(0.2, glsStallSec);
      dirProb = (stallFrac > 0.5 || s.penMap.count > 0) ? 0.28 : 0.14;

      if (t >= nextLog) {
        nextLog = t + std::max(2.0, limit / 12.0);
        fprintf(stderr,
                "dist: rotas=%d melhor=%lld atual=%lld T=%.1f gls=%d/%d dir=%d it=%lld t=%.2f\n",
                s.bUsed, s.bTotal, s.total, T, s.glsWins, s.glsBursts, s.dirWins,
                itTotal + it2, t);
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
          lastBestTime = start;
          lastSigTime = start;
          lastSigDist = s.bTotal;
          lastSigUsed = s.bUsed;
          lastGlsTime = start;
          glsCycle = 0;
          s.penMap.clear();
          glsStallSec = std::clamp(span * 0.11, 0.35, 2.0);
          glsSigStallSec = std::clamp(span * 0.18, 0.55, 3.8);
          glsCooldownSec = std::clamp(span * 0.13, 0.45, 2.5);
          glsMaxBurstSec = std::clamp(span * 0.045, 0.14, 0.38);
        }
        s.fleetMode = false;
        s.capTight = false;
        s.absW = nullptr;
        s.glsActive = false;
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
          lastBestTime = elapsed();
        }
      }

      // Stagnation-triggered Guided Local Search + Directed Escape Burst
      // Fires on either pure stagnation OR macro-stagnation (<0.15% gain over glsSigStallSec)
      double stalled = t - lastBestTime;
      double sigStalled = t - lastSigTime;
      bool triggerGls = (stalled >= glsStallSec) ||
                        (frac > 0.25 && sigStalled >= glsSigStallSec);
      if (frac > 0.10 && frac < 0.94 && triggerGls &&
          (t - lastGlsTime) >= glsCooldownSec && (limit - t) > 0.55) {
        avgEdge = (double)s.bTotal / std::max(1, s.n + s.bUsed);
        bool won = s.glsEscapeBurst(glsMaxBurstSec, avgEdge, glsCycle++, limit);
        lastGlsTime = elapsed();
        if (won) {
          lastBestTime = lastGlsTime;
          if (s.bUsed < lastSigUsed ||
              s.bTotal <= lastSigDist - std::max(1LL, (long long)(lastSigDist * 0.0015))) {
            lastSigUsed = s.bUsed;
            lastSigDist = s.bTotal;
            lastSigTime = lastGlsTime;
          }
          dirtySinceVnd = true;
          glsCycle = 0;
        } else if (frac < 0.88 && T < 14.0) {
          // Gentle short reheat so SISR explores the newly perturbed GLS basin
          reheatFloor = std::min(t0 * 0.30, std::max(8.0, 0.22 * avgEdge));
          reheatUntil = lastGlsTime + std::clamp(span * 0.05, 0.20, 1.2);
          T = std::max(T, reheatFloor);
        }
        s.glsActive = false;
        s.maxRoutes = s.bUsed;
        continue;
      }
    }

    it2++;
    s.begin();
    double rv = s.rng.real();
    bool usedDir = false;
    bool usedGlsRec = false;

    if (rv < dirProb) {
      usedDir = true;
      if (s.rng.real() < 0.62) {
        s.ruinDirectedBadArc(13.0, 8.5);
        // When GLS penalties exist, bias recreation away from penalized bad arcs
        if (s.penMap.count > 0 && s.rng.real() < 0.55) {
          s.glsLambda = std::clamp((int)(0.16 * avgEdge), 1, 50000);
          s.glsActive = true;
          usedGlsRec = true;
        }
      } else {
        s.ruinDirectedWaitOrCluster(15.0, 8.0);
      }
    } else if (rv < dirProb + 0.08) {
      s.ruin(18.0, 7.0, s.rng.real() < 0.35);
    } else {
      s.ruin(P.cbar, P.lmax, s.rng.real() < 0.30);
    }

    s.recreate();
    if (usedGlsRec) s.glsActive = false;

    double thr = -T * std::log(s.rng.real() + 1e-300);
    if (s.absent.empty()) {
      // Lean inline LS on promising candidates (always true distance!)
      if (s.total < s.oTotal + thr + std::max(25.0, 1.5 * T)) {
        if (usedDir || T < 35.0 || (it2 & 1) == 0) s.leanLocalSearch(s.order, P.lsk);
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
      double nowT = elapsed();
      lastBestTime = nowT;
      if (s.bUsed < lastSigUsed ||
          s.bTotal <= lastSigDist - std::max(1LL, (long long)(lastSigDist * 0.0015))) {
        lastSigUsed = s.bUsed;
        lastSigDist = s.bTotal;
        lastSigTime = nowT;
      }
      if (usedDir) s.dirWins++;
    }
    if (++chk >= 20LL * s.n) {
      chk = 0;
      if (s.total > s.bTotal * 1.04 || s.used > s.bUsed) s.restoreBest();
    }
  }

  // Final thorough true-distance VND polish
  s.glsActive = false;
  s.restoreBest();
  if (!g_stop && elapsed() < limit - 0.05) {
    s.fullVND(20, std::min(0.40, std::max(0.05, limit - elapsed())));
    if (s.used < s.bUsed || (s.used == s.bUsed && s.total < s.bTotal)) s.saveBest();
    s.restoreBest();
  }

  s.print();
  fprintf(stderr, "iter=%lld rotas=%d dist=%lld gls=%d/%d dir=%d fpol=%d t=%.2f\n",
          itTotal + it2, s.bUsed, s.bTotal, s.glsWins, s.glsBursts, s.dirWins,
          s.fleetPolishWins, elapsed());
  return 0;
}
