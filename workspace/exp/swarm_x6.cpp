// swarm_x6.cpp: Population / SREX Memetic Hybrid over neon_solver.cpp
// Focus: Small diverse elite pool + Multi-Strategy SREX (Bipartite Overlap-Closure
//        + Polar-Angle Sector + Nagata-Bräysy 1-1 swap refinement + 3-mode duplicate
//        stripping + targeted ejection repair) + Seam-Focused Education via the
//        neon_solver engine (SISR + lean inline LS + active-queue Granular VND).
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

struct Params {
  double cbar = 10, lmax = 10, blink = 0.01, split = 0.75, beta = 0.1;
  double fleet = 0.52, aseed = 0.55;
  int knn = 80, dirk = 36, gran = 50, elen = 6, lsk = 8, seg = 3;
  double fcbar = 12, fblink = 0.005, flmax = 28;
  double wr = 4, wq = 4, wfar = 2, wclose = 1, we = 2, wl = 2, ww = 2;
};

// Compact Elite Individual for Population / SREX
struct Elite {
  long long cost = (1LL << 60);
  int used = INT32_MAX;
  vector<vector<int>> routes;  // internal customer IDs 1..n
  vector<int> nx;              // n+1: directed successor (0 if depot)
  vector<int> pv;              // n+1: directed predecessor (0 if depot)
  vector<int> rtOf;            // n+1: route index 0..used-1
  vector<float> rx, ry;        // route barycenters
  vector<int> rCost;           // exact distance cost per route
  vector<float> angle;         // polar angle of barycenter around customer centroid
};

struct ElitePool {
  int maxSize = 6;
  int nEliteProtected = 2;
  vector<Elite> pool;

  static double edgeDist(const Elite& a, const Elite& b, int n) {
    int same = 0;
    for (int c = 1; c <= n; c++)
      if (a.nx[c] == b.nx[c]) same++;
    return 1.0 - (double)same / std::max(1, n);
  }

  void clear() { pool.clear(); }
  int size() const { return (int)pool.size(); }

  int bestIdx() const {
    int bi = 0;
    for (int i = 1; i < (int)pool.size(); i++) {
      if (pool[i].used < pool[bi].used ||
          (pool[i].used == pool[bi].used && pool[i].cost < pool[bi].cost))
        bi = i;
    }
    return bi;
  }

  // HGS-style biased fitness: cost rank + diversity weight * diversity rank (lower is better)
  vector<double> biasedFitness(int n) const {
    int P = (int)pool.size();
    vector<double> bf(P, 0.0);
    if (P <= 1) return bf;

    vector<int> ord(P);
    for (int i = 0; i < P; i++) ord[i] = i;
    std::sort(ord.begin(), ord.end(), [&](int i, int j) {
      if (pool[i].used != pool[j].used) return pool[i].used < pool[j].used;
      return pool[i].cost < pool[j].cost;
    });
    vector<int> cRank(P);
    for (int r = 0; r < P; r++) cRank[ord[r]] = r;

    int nClose = std::min(2, P - 1);
    vector<double> div(P, 0.0), dists;
    dists.reserve(P);
    for (int i = 0; i < P; i++) {
      dists.clear();
      for (int j = 0; j < P; j++)
        if (i != j) dists.push_back(edgeDist(pool[i], pool[j], n));
      std::sort(dists.begin(), dists.end());
      double s = 0;
      for (int k = 0; k < nClose; k++) s += dists[k];
      div[i] = s / nClose;
    }
    std::sort(ord.begin(), ord.end(), [&](int i, int j) { return div[i] > div[j]; });
    vector<int> dRank(P);
    for (int r = 0; r < P; r++) dRank[ord[r]] = r;

    double wDiv = 1.0 - (double)std::min(nEliteProtected, P) / (double)P;
    for (int i = 0; i < P; i++) bf[i] = (double)cRank[i] + wDiv * (double)dRank[i];
    return bf;
  }

  // Returns: 2 = new best in pool, 1 = accepted/updated, 0 = rejected
  int add(Elite cand, int n, double cloneThr) {
    if (!pool.empty()) {
      int bi = bestIdx();
      if (cand.used < pool[bi].used) {
        pool.clear();
        pool.push_back(std::move(cand));
        return 2;
      }
      if (cand.used > pool[bi].used) return 0;
    }

    bool isNewBest = pool.empty() || cand.cost < pool[bestIdx()].cost;

    int closest = -1;
    double minD = 1e9;
    for (int i = 0; i < (int)pool.size(); i++) {
      double d = edgeDist(cand, pool[i], n);
      if (d < minD) minD = d, closest = i;
    }

    // Near-clone: only keep if strictly better cost (replaces closest in-place)
    if (closest >= 0 && minD < cloneThr) {
      if (cand.cost < pool[closest].cost) {
        pool[closest] = std::move(cand);
        return isNewBest ? 2 : 1;
      }
      return 0;
    }

    pool.push_back(std::move(cand));
    if ((int)pool.size() > maxSize) {
      int bi = bestIdx();
      auto bf = biasedFitness(n);
      int worst = -1;
      double worstBf = -1e9;
      for (int i = 0; i < (int)pool.size(); i++) {
        if (i == bi) continue;
        if (bf[i] > worstBf) worstBf = bf[i], worst = i;
      }
      bool droppedSelf = (worst == (int)pool.size() - 1);
      if (worst >= 0) pool.erase(pool.begin() + worst);
      if (droppedSelf) return 0;
    }
    return isNewBest ? 2 : 1;
  }

  double avgDiversity(int n) const {
    int P = (int)pool.size();
    if (P < 2) return 0.0;
    double sum = 0;
    int cnt = 0;
    for (int i = 0; i < P; i++)
      for (int j = i + 1; j < P; j++) sum += edgeDist(pool[i], pool[j], n), cnt++;
    return cnt ? sum / cnt : 0.0;
  }

  int selectParent(const vector<double>& bf, Rng& rng, int forbid = -1) const {
    int P = (int)pool.size();
    if (P <= 1) return 0;
    auto pick = [&]() {
      int x = rng.below(P);
      if (x == forbid) x = (x + 1 + rng.below(P - 1)) % P;
      return x;
    };
    int a = pick(), b = pick();
    return bf[a] <= bf[b] ? a : b;
  }
};

struct Solver {
  int n = 0, Q = 0, H = 0, K = 0, Kd = 0;
  int minQ = INT32_MAX;
  long long sumQ = 0;
  float centX = 0.0f, centY = 0.0f;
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
  const vector<long long>* absW = nullptr;

  // Optional ruin-seeding guidance (seam-focused SREX education / anti-elite diversification)
  const vector<int>* focusSeeds = nullptr;
  double focusProb = 0.0;
  const vector<int>* avoidNx = nullptr;
  double avoidProb = 0.0;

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
    double sx = 0, sy = 0;
    for (int k = 0; k < n; k++) {
      orig[k + 1] = ord[k].second;
      N[k + 1] = raw[ord[k].second];
      sumQ += N[k + 1].q;
      sx += N[k + 1].x;
      sy += N[k + 1].y;
      if (N[k + 1].q > 0 && N[k + 1].q < minQ) minQ = N[k + 1].q;
    }
    centX = n > 0 ? (float)(sx / n) : N[0].x;
    centY = n > 0 ? (float)(sy / n) : N[0].y;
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

  // Full O(n) sync of working state into bD/bR (called once per elite switch / SREX)
  void syncBestFull() {
    bD = D;
    bR = R;
    bFree = freeR;
    bActive = activeR;
    bNextRouteId = nextRouteId;
    bTotal = total;
    bUsed = used;
    std::fill(dirtyFlag.begin(), dirtyFlag.end(), 0);
    dirty.clear();
  }

  // Extract compact route list from current working state
  vector<vector<int>> extractRawRoutes() const {
    vector<vector<int>> rts;
    rts.reserve(used);
    for (int r : activeR) {
      if (!R[r].cnt) continue;
      rts.emplace_back();
      auto& seq = rts.back();
      seq.reserve(R[r].cnt);
      for (int v = D[S(r)].nx; v != T(r); v = D[v].nx) seq.push_back(v);
    }
    return rts;
  }

  // Extract full Elite struct from current working state (assumes absent.empty())
  Elite extractElite() const {
    Elite e;
    e.cost = total;
    e.used = 0;
    e.nx.assign(n + 1, 0);
    e.pv.assign(n + 1, 0);
    e.rtOf.assign(n + 1, -1);
    e.routes.reserve(used);
    e.rx.reserve(used);
    e.ry.reserve(used);
    e.rCost.reserve(used);
    e.angle.reserve(used);

    for (int r : activeR) {
      if (!R[r].cnt) continue;
      int idx = (int)e.routes.size();
      e.routes.emplace_back();
      auto& seq = e.routes.back();
      seq.reserve(R[r].cnt);
      double sx = 0, sy = 0;
      int rc = D[S(r)].dn;
      for (int v = D[S(r)].nx; v != T(r); v = D[v].nx) {
        seq.push_back(v);
        e.rtOf[v] = idx;
        e.nx[v] = isCust(D[v].nx) ? D[v].nx : 0;
        e.pv[v] = isCust(D[v].pv) ? D[v].pv : 0;
        sx += N[v].x;
        sy += N[v].y;
        rc += D[v].dn;
      }
      float mx = (float)(sx / (double)seq.size());
      float my = (float)(sy / (double)seq.size());
      e.rx.push_back(mx);
      e.ry.push_back(my);
      e.rCost.push_back(rc);
      e.angle.push_back(std::atan2(my - centY, mx - centX));
    }
    e.used = (int)e.routes.size();
    return e;
  }

  // Load arbitrary route list into working state, verifying exact cap/TW feasibility.
  // Any omitted, duplicated, or infeasible customer is cleanly placed into `absent`.
  void loadRoutes(const vector<vector<int>>& rts) {
    for (int c = 1; c <= n; c++) D[c] = Dyn{0, 0, -1, 0, H, 0};
    for (int r = 0; r < n; r++) {
      D[S(r)] = Dyn{T(r), -1, r, N[0].e, H, 0};
      D[T(r)] = Dyn{-1, S(r), r, N[0].e, H, 0};
      R[r] = Rt{0, 0};
      fpos[r] = -1;
      apos[r] = -1;
    }
    freeR.clear();
    activeR.clear();
    nextRouteId = 0;
    used = 0;
    total = 0;
    absent.clear();

    vector<char> seen(n + 1, 0);
    vector<int> valid;
    valid.reserve(64);

    for (const auto& seq : rts) {
      if (seq.empty() || nextRouteId >= n) continue;
      valid.clear();
      int load = 0;
      int prev = 0;
      int curE = N[0].e;
      for (int c : seq) {
        if (c < 1 || c > n || seen[c]) continue;
        int d = dist(prev, c);
        int tc = std::max(curE + N[prev].s + d, N[c].e);
        int ret = tc + N[c].s + dist(c, 0);
        if (load + N[c].q <= Q && tc <= N[c].l && ret <= H) {
          seen[c] = 1;
          valid.push_back(c);
          load += N[c].q;
          curE = tc;
          prev = c;
        }
      }
      if (valid.empty()) continue;

      int r = nextRouteId++;
      apos[r] = (int)activeR.size();
      activeR.push_back(r);
      used++;
      R[r] = Rt{load, (int)valid.size()};

      int sr = S(r), tr = T(r);
      int p = sr;
      int eVal = N[0].e;
      for (int c : valid) {
        int d = dist(p, c);
        D[p].nx = c;
        D[p].dn = d;
        total += d;
        eVal = std::max(eVal + N[p].s + d, N[c].e);
        D[c].pv = p;
        D[c].rt = r;
        D[c].E = eVal;
        p = c;
      }
      int dEnd = dist(p, tr);
      D[p].nx = tr;
      D[p].dn = dEnd;
      total += dEnd;
      D[tr].pv = p;
      D[tr].E = std::max(eVal + N[p].s + dEnd, N[tr].e);
      D[tr].L = H;
      D[tr].dn = 0;

      int curL = H;
      for (int k = (int)valid.size() - 1; k >= 0; k--) {
        int c = valid[k];
        curL = std::min(N[c].l, curL - D[c].dn - N[c].s);
        D[c].L = curL;
      }
      D[sr].L = std::min(N[sr].l, curL - D[sr].dn - N[sr].s);
    }

    for (int c = 1; c <= n; c++) {
      if (!seen[c]) absent.push_back(c);
    }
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

  bool findInsertion(int c, bool fastOnly = false, int forbidRoute = -1,
                     bool forceScan = false) {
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
    int lim = (fleetMode || forceScan) ? K : std::min(P.gran, K);
    for (int k = 1; k < lim; k++) {
      int u = nb[k].id, r = D[u].rt;
      if (r < 0 || r == forbidRoute || R[r].load + q > Q) continue;
      considerKnownBefore(u, c, nb[k].d);
      considerKnownAfter(u, c, nb[k].d);
    }
    if (bestAfter >= 0) return true;

    // When forceScan is enabled (SREX greedy recreate), exhaust active routes BEFORE
    // opening a free route, enabling opportunistic route drops.
    if (forceScan) {
      for (int r : activeR) {
        if (r == forbidRoute || R[r].load + q > Q) continue;
        for (int a = S(r); a != T(r); a = D[a].nx) considerGeneric(a, c, r);
      }
      if (bestAfter >= 0) return true;
    }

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

  // Active-queue VND (optional initial seed list; empty => all routed customers)
  void fullVND(int lim = 16, double maxSec = 0.4,
               const vector<int>* initSeeds = nullptr) {
    double tStart = elapsed();
    begin();
    vndQ.clear();
    if (initSeeds && !initSeeds->empty()) {
      for (int u : *initSeeds) {
        if (isCust(u) && D[u].rt >= 0 && !inVndQ[u]) {
          vndQ.push_back(u);
          inVndQ[u] = 1;
        }
      }
    } else {
      for (int i = 1; i <= n; i++) {
        if (D[i].rt >= 0) {
          vndQ.push_back(i);
          inVndQ[i] = 1;
        } else {
          inVndQ[i] = 0;
        }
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

  // Deterministic/greedy recreate with forceScan (for SREX child reconstruction)
  void recreateGreedy(int orderMode) {
    order.swap(absent);
    absent.clear();
    int m = (int)order.size();
    if (m == 0) return;

    keys.clear();
    keys.reserve(m);
    for (int c : order) {
      const Node& C = N[c];
      double k = orderMode == 0   ? (double)(C.l - C.e)
                 : orderMode == 1 ? -(double)C.q
                                  : -(double)dist(0, c);
      keys.push_back({k, c});
    }
    std::stable_sort(keys.begin(), keys.end(),
                     [](const auto& a, const auto& b) { return a.first < b.first; });
    for (int i = 0; i < m; i++) order[i] = keys[i].second;

    int savedBlink = blinkLeft;
    blinkLeft = 1 << 30;
    for (int c : order) {
      if (findInsertion(c, false, -1, true))
        insertAfter(c, bestAfter);
      else
        absent.push_back(c);
    }
    blinkLeft = savedBlink;
  }

  int pickSeed(bool detourBias) {
    if (!absent.empty() && rng.real() < P.aseed)
      return absent[rng.below((int)absent.size())];
    if (focusSeeds && !focusSeeds->empty() && rng.real() < focusProb)
      return (*focusSeeds)[rng.below((int)focusSeeds->size())];
    if (avoidNx && used > 0 && rng.real() < avoidProb) {
      int bestC = 1 + rng.below(n);
      int bestScoreS = -1000000;
      for (int t = 0; t < 5; t++) {
        int c = 1 + rng.below(n);
        if (D[c].rt < 0) continue;
        int curNx = isCust(D[c].nx) ? D[c].nx : 0;
        int matchBonus = (curNx == (*avoidNx)[c]) ? 500000 : 0;
        int pv = D[c].pv, nx = D[c].nx;
        int det = D[pv].dn + D[c].dn - dist(pv, nx);
        int sc = matchBonus + det;
        if (sc > bestScoreS) bestScoreS = sc, bestC = c;
      }
      return bestC;
    }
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

  // ---- SREX (Selective Route Exchange Crossover) + Targeted Repair ----

  bool targetedRepair(int maxIter, double maxSec, long long& itTotal) {
    if (absent.empty()) return true;
    double tStart = elapsed();
    vector<long long> absCnt(n + 1, 1);
    double db = P.blink, dc = P.cbar, dl = P.lmax, da = P.aseed;
    setPhase(0.005, 9.0, 14.0);
    P.aseed = 0.90;
    fleetMode = true;
    capTight = ((double)sumQ > 0.90 * (double)maxRoutes * (double)Q);
    absW = &absCnt;

    vector<int> oldAbs;
    int bestAbs = (int)absent.size();

    for (int it = 0; it < maxIter && !absent.empty() && !g_stop; it++) {
      if ((it & 31) == 0 && elapsed() - tStart >= maxSec) break;
      itTotal++;
      oldAbs = absent;
      begin();
      ruin(P.cbar, P.lmax, false);
      recreate();

      if (!absent.empty()) {
        if (absent.size() <= 8 && (it & 1) == 0) {
          still.clear();
          for (int c : absent)
            if (!trySqueeze1(c)) still.push_back(c);
          absent.swap(still);
        }
        if (capTight && !absent.empty() && absent.size() <= 12 && (it & 3) == 0) {
          still.clear();
          for (int c : absent)
            if (!tryCapFreeSwap(c)) still.push_back(c);
          absent.swap(still);
        }
        if (!absent.empty()) {
          still.clear();
          outBuf.clear();
          for (int c : absent)
            if (!tryEject(c, absCnt, outBuf)) still.push_back(c);
          still.insert(still.end(), outBuf.begin(), outBuf.end());
          absent.swap(still);
        }
      }

      long long sn = 0, so = 0;
      for (int c : absent) sn += absCnt[c];
      for (int c : oldAbs) so += absCnt[c];

      int newSz = (int)absent.size(), oldSz = (int)oldAbs.size();
      int capAbs = std::max(bestAbs + 6, std::min(oldSz + 3, (int)(oldSz * 1.3 + 3)));
      bool accept = (newSz < oldSz) || (newSz == oldSz && sn <= so) ||
                    (newSz <= capAbs && sn < so);
      for (int c : absent) absCnt[c]++;
      if (accept) {
        commit();
        if (newSz < bestAbs) bestAbs = newSz;
      } else {
        rollback();
        absent = oldAbs;
      }
    }

    setPhase(db, dc, dl);
    P.aseed = da;
    fleetMode = false;
    capTight = false;
    absW = nullptr;
    return absent.empty();
  }

  // Multi-trial SREX: runs 3 fast SREX subset trials (Bipartite Overlap-Closure
  // + Polar Sector + Nagata-Bräysy 1-1 swap refinement + 3 duplicate-strip modes),
  // picks the best candidate, repairs any remaining absent customers, and outputs
  // the splice seam customers for focused education.
  bool srexCrossover(const Elite& pA, const Elite& pB, int routeCap,
                     vector<int>& seamOut, long long& itTotal) {
    const Elite* Ap = &pA;
    const Elite* Bp = &pB;
    if (Ap->used > Bp->used) std::swap(Ap, Bp);
    const Elite& A = *Ap;
    const Elite& B = *Bp;
    int KA = A.used, KB = B.used;
    if (KA < 2 || KB < 2) return false;

    // 1. Per-route arc disagreement between A and B
    vector<int> diffA(KA, 0), diffB(KB, 0);
    int totalDiff = 0;
    for (int c = 1; c <= n; c++) {
      if (A.nx[c] != B.nx[c] || A.pv[c] != B.pv[c]) {
        totalDiff++;
        if (A.rtOf[c] >= 0) diffA[A.rtOf[c]]++;
        if (B.rtOf[c] >= 0) diffB[B.rtOf[c]]++;
      }
    }
    if (totalDiff == 0) return false;

    maxRoutes = routeCap;
    double cpc = (double)A.cost / std::max(1, n);

    bool haveBest = false;
    int bestAbsCnt = INT32_MAX;
    long long bestCost = (1LL << 60);
    vector<vector<int>> bestRts;
    vector<int> bestSeam;

    vector<char> inA(KA), inB(KB);
    vector<int> ovA(KA), ovB(KB), listA, listB;
    vector<char> inBase(n + 1), inDonor(n + 1), seamMark(n + 1);

    for (int trial = 0; trial < 3; trial++) {
      std::fill(inA.begin(), inA.end(), 0);
      std::fill(inB.begin(), inB.end(), 0);
      std::fill(ovA.begin(), ovA.end(), 0);
      std::fill(ovB.begin(), ovB.end(), 0);
      listA.clear();
      listB.clear();

      int totA = 0, totB = 0, common = 0, diffCluster = 0;
      long long costSA = 0, costSB = 0;

      auto addA = [&](int rA) {
        inA[rA] = 1;
        listA.push_back(rA);
        costSA += A.rCost[rA];
        diffCluster += diffA[rA];
        totA += (int)A.routes[rA].size();
        for (int c : A.routes[rA]) {
          int rB = B.rtOf[c];
          ovB[rB]++;
          if (inB[rB]) common++;
        }
      };
      auto remA = [&](int rA) {
        inA[rA] = 0;
        costSA -= A.rCost[rA];
        diffCluster -= diffA[rA];
        totA -= (int)A.routes[rA].size();
        for (int c : A.routes[rA]) {
          int rB = B.rtOf[c];
          if (inB[rB]) common--;
          ovB[rB]--;
        }
      };
      auto addB = [&](int rB) {
        inB[rB] = 1;
        listB.push_back(rB);
        costSB += B.rCost[rB];
        totB += (int)B.routes[rB].size();
        for (int c : B.routes[rB]) {
          int rA = A.rtOf[c];
          ovA[rA]++;
          if (inA[rA]) common++;
        }
      };
      auto remB = [&](int rB) {
        inB[rB] = 0;
        costSB -= B.rCost[rB];
        totB -= (int)B.routes[rB].size();
        for (int c : B.routes[rB]) {
          int rA = A.rtOf[c];
          if (inA[rA]) common--;
          ovA[rA]--;
        }
      };

      bool useBipartite = (trial < 2);
      if (useBipartite) {
        // Trial 0: localized cluster; Trial 1: medium/macro cluster
        int mMax;
        if (trial == 0) {
          int hi = std::max(2, std::min(KA - 1, std::max(8, std::min(KA / 3, 28))));
          mMax = 2 + rng.below(std::max(1, hi - 1));
        } else {
          int lo = std::max(2, KA / 5);
          int hi = std::max(lo, std::min(KA - 1, KA / 2));
          mMax = lo + rng.below(std::max(1, hi - lo + 1));
        }
        mMax = std::clamp(mMax, 1, KA - 1);

        // Pick a differing seed route in A weighted by diffA[r]
        int rA0 = -1;
        long long wSum = 0;
        for (int r = 0; r < KA; r++) {
          if (diffA[r] > 0) {
            wSum += diffA[r];
            if (rng.real() * (double)wSum < (double)diffA[r]) rA0 = r;
          }
        }
        if (rA0 < 0) continue;

        addA(rA0);
        // Best overlapping route in B
        int rB0 = -1;
        double bestSc = -1e18;
        for (int r = 0; r < KB; r++) {
          if (ovB[r] == 0) continue;
          double sc = 2.0 * ovB[r] - (double)B.routes[r].size() + 0.5 * rng.real();
          if (sc > bestSc) bestSc = sc, rB0 = r;
        }
        if (rB0 < 0) rB0 = rng.below(KB);
        addB(rB0);

        int bestStep = 1;
        double bestCutScore = 1e18;
        int exactStep = -1;

        for (int step = 2; step <= mMax; step++) {
          // Pick next route in A minimizing delta symDiff = szA - 2*ovA
          int pickA = -1;
          double bestSA = -1e18;
          for (int r = 0; r < KA; r++) {
            if (inA[r] || ovA[r] == 0) continue;
            double sc = 2.0 * ovA[r] - (double)A.routes[r].size() + 0.4 * rng.real();
            if (sc > bestSA) bestSA = sc, pickA = r;
          }
          if (pickA < 0) {
            // Closed component reached: fallback to spatially closest differing route
            double bestD2 = 1e30;
            for (int r = 0; r < KA; r++) {
              if (inA[r]) continue;
              double dx = A.rx[r] - A.rx[rA0], dy = A.ry[r] - A.ry[rA0];
              double d2 = dx * dx + dy * dy + (diffA[r] > 0 ? 0.0 : 1e12);
              if (d2 < bestD2) bestD2 = d2, pickA = r;
            }
          }
          if (pickA < 0) break;
          addA(pickA);

          // Pick next route in B minimizing delta symDiff = szB - 2*ovB
          int pickB = -1;
          double bestSB = -1e18;
          for (int r = 0; r < KB; r++) {
            if (inB[r] || ovB[r] == 0) continue;
            double sc = 2.0 * ovB[r] - (double)B.routes[r].size() + 0.4 * rng.real();
            if (sc > bestSB) bestSB = sc, pickB = r;
          }
          if (pickB < 0) {
            double bestD2 = 1e30;
            for (int r = 0; r < KB; r++) {
              if (inB[r]) continue;
              double dx = B.rx[r] - A.rx[rA0], dy = B.ry[r] - A.ry[rA0];
              double d2 = dx * dx + dy * dy;
              if (d2 < bestD2) bestD2 = d2, pickB = r;
            }
          }
          if (pickB < 0) {
            remA(listA.back());
            listA.pop_back();
            break;
          }
          addB(pickB);

          int symDiff = (totA - common) + (totB - common);
          if (diffCluster > 0) {
            if (symDiff == 0 && (costSB != costSA)) {
              exactStep = step;
              break;
            }
            double cutSc = ((double)symDiff + 1.0) / std::sqrt((double)std::max(1, totA));
            cutSc *= (0.85 + 0.30 * rng.real());
            if (cutSc < bestCutScore) bestCutScore = cutSc, bestStep = step;
          }
        }

        int targetStep = exactStep > 0 ? exactStep : bestStep;
        while ((int)listA.size() > targetStep) {
          remA(listA.back());
          listA.pop_back();
        }
        while ((int)listB.size() > targetStep) {
          remB(listB.back());
          listB.pop_back();
        }
      } else {
        // Trial 2: Classic Polar-Angle Sector SREX (Nagata & Bräysy 2010)
        int lo = std::max(1, KA / 6);
        int hi = std::max(lo, std::min(KA - 1, KA / 2));
        int m = lo + rng.below(std::max(1, hi - lo + 1));
        m = std::clamp(m, 1, KA - 1);
        float theta0 = (float)((rng.real() * 2.0 - 1.0) * 3.14159265);
        constexpr float TWO_PI = 6.2831853f;
        auto wrapAngle = [&](float a) {
          float d = a - theta0;
          while (d < 0.0f) d += TWO_PI;
          while (d >= TWO_PI) d -= TWO_PI;
          return d;
        };
        vector<int> ordA(KA), ordB(KB);
        for (int r = 0; r < KA; r++) ordA[r] = r;
        for (int r = 0; r < KB; r++) ordB[r] = r;
        std::sort(ordA.begin(), ordA.end(), [&](int i, int j) {
          return wrapAngle(A.angle[i]) < wrapAngle(A.angle[j]);
        });
        std::sort(ordB.begin(), ordB.end(), [&](int i, int j) {
          return wrapAngle(B.angle[i]) < wrapAngle(B.angle[j]);
        });
        for (int i = 0; i < m; i++) addA(ordA[i]);
        for (int i = 0; i < m; i++) addB(ordB[i]);
      }

      // 2. Nagata-Bräysy 1-1 Route Swap Refinement to minimize symmetric difference
      for (int sw = 0; sw < 24; sw++) {
        int symDiff = (totA - common) + (totB - common);
        if (symDiff == 0) break;
        bool improved = false;

        // Best 1-1 swap in S_A
        int outA = -1, inAnew = -1;
        int bestOutA = INT32_MAX, bestInA = INT32_MAX;
        for (int r = 0; r < KA; r++) {
          int sz = (int)A.routes[r].size();
          if (inA[r]) {
            int d = 2 * ovA[r] - sz;
            if (d < bestOutA) bestOutA = d, outA = r;
          } else {
            int d = sz - 2 * ovA[r];
            if (d < bestInA) bestInA = d, inAnew = r;
          }
        }
        if (outA >= 0 && inAnew >= 0 && bestOutA + bestInA < 0 &&
            diffCluster - diffA[outA] + diffA[inAnew] > 0) {
          remA(outA);
          addA(inAnew);
          improved = true;
        }

        // Best 1-1 swap in S_B
        int outB = -1, inBnew = -1;
        int bestOutB = INT32_MAX, bestInB = INT32_MAX;
        for (int r = 0; r < KB; r++) {
          int sz = (int)B.routes[r].size();
          if (inB[r]) {
            int d = 2 * ovB[r] - sz;
            if (d < bestOutB) bestOutB = d, outB = r;
          } else {
            int d = sz - 2 * ovB[r];
            if (d < bestInB) bestInB = d, inBnew = r;
          }
        }
        if (outB >= 0 && inBnew >= 0 && bestOutB + bestInB < 0) {
          remB(outB);
          addB(inBnew);
          improved = true;
        }
        if (!improved) break;
      }

      if (diffCluster <= 0) continue;

      // 3. Choose Base/Donor direction using customer-normalized cost estimate
      int symDiff = (totA - common) + (totB - common);
      double estAB = (double)(A.cost - costSA + costSB) + cpc * (double)(totA - totB);
      double estBA = (double)(B.cost - costSB + costSA) + cpc * (double)(totB - totA);
      bool baseIsA = true;
      if (KA == KB) {
        baseIsA = (estAB <= estBA);
        if (symDiff > 0 && rng.real() < 0.12) baseIsA = !baseIsA;
      }

      const Elite& Base = baseIsA ? A : B;
      const Elite& Donor = baseIsA ? B : A;
      const vector<char>& inBaseSub = baseIsA ? inA : inB;
      const vector<char>& inDonorSub = baseIsA ? inB : inA;

      std::fill(inBase.begin(), inBase.end(), 0);
      std::fill(inDonor.begin(), inDonor.end(), 0);
      for (int r = 0; r < Base.used; r++) {
        if (inBaseSub[r]) continue;
        for (int c : Base.routes[r]) inBase[c] = 1;
      }
      for (int r = 0; r < Donor.used; r++) {
        if (!inDonorSub[r]) continue;
        for (int c : Donor.routes[r]) inDonor[c] = 1;
      }

      int nDup = 0;
      for (int c = 1; c <= n; c++)
        if (inBase[c] && inDonor[c]) nDup++;

      // Test duplicate-stripping modes: 0=strip Donor, 1=strip Base, 2=cost-aware
      int nModes = (nDup == 0) ? 1 : 3;
      vector<vector<int>> candRts;
      vector<int> candSeam;

      for (int mode = 0; mode < nModes; mode++) {
        candRts.clear();
        candRts.reserve(Base.used);
        std::fill(seamMark.begin(), seamMark.end(), 0);
        candSeam.clear();

        auto markSeam = [&](int c) {
          if (c >= 1 && c <= n && !seamMark[c]) {
            seamMark[c] = 1;
            candSeam.push_back(c);
          }
        };

        auto shouldStripFromBase = [&](int c) -> bool {
          if (!(inBase[c] && inDonor[c])) return false;
          if (mode == 0) return false;
          if (mode == 1) return true;
          int p1 = Base.pv[c], n1 = Base.nx[c];
          int s1 = dist(p1, c) + dist(c, n1) - dist(p1, n1);
          int p2 = Donor.pv[c], n2 = Donor.nx[c];
          int s2 = dist(p2, c) + dist(c, n2) - dist(p2, n2);
          return s1 > s2;
        };

        // Base routes outside S_Base
        for (int r = 0; r < Base.used; r++) {
          if (inBaseSub[r]) continue;
          candRts.emplace_back();
          auto& out = candRts.back();
          out.reserve(Base.routes[r].size());
          bool prevStripped = false;
          for (int c : Base.routes[r]) {
            if (shouldStripFromBase(c)) {
              if (!out.empty()) markSeam(out.back());
              prevStripped = true;
            } else {
              if (prevStripped) markSeam(c);
              out.push_back(c);
              prevStripped = false;
            }
          }
        }

        // Donor routes inside S_Donor
        for (int r = 0; r < Donor.used; r++) {
          if (!inDonorSub[r]) continue;
          candRts.emplace_back();
          auto& out = candRts.back();
          out.reserve(Donor.routes[r].size());
          bool prevStripped = false;
          for (int c : Donor.routes[r]) {
            bool isDup = (inBase[c] && inDonor[c]);
            bool stripHere = isDup && !shouldStripFromBase(c);
            if (stripHere) {
              if (!out.empty()) markSeam(out.back());
              prevStripped = true;
            } else {
              if (prevStripped) markSeam(c);
              out.push_back(c);
              prevStripped = false;
            }
          }
        }

        for (int c = 1; c <= n; c++)
          if (!inBase[c] && !inDonor[c]) markSeam(c);

        // Try tightest-TW-first greedy recreate; if uninserted remain, try largest-demand-first
        loadRoutes(candRts);
        begin();
        recreateGreedy(0);
        if (!absent.empty()) {
          int a0 = (int)absent.size();
          long long c0 = total;
          vector<vector<int>> r0 = extractRawRoutes();
          loadRoutes(candRts);
          begin();
          recreateGreedy(1);
          if ((int)absent.size() > a0 ||
              ((int)absent.size() == a0 && total > c0)) {
            loadRoutes(r0);
          }
        }

        int curAbs = (int)absent.size();
        bool better = !haveBest || curAbs < bestAbsCnt ||
                      (curAbs == bestAbsCnt && total < bestCost);
        if (better) {
          haveBest = true;
          bestAbsCnt = curAbs;
          bestCost = total;
          bestRts = extractRawRoutes();
          bestSeam = candSeam;
        }
      }

      // Early exit if we already found a zero-absent offspring beating both parents!
      if (haveBest && bestAbsCnt == 0 && bestCost < std::min(A.cost, B.cost)) break;
    }

    if (!haveBest) return false;

    loadRoutes(bestRts);
    if (!absent.empty()) {
      for (int c : absent) bestSeam.push_back(c);
      syncBestFull();
      if (!targetedRepair(250, 0.08, itTotal)) return false;
    }

    // Augment seam with neighbors of repaired customers
    seamOut.clear();
    std::fill(seamMark.begin(), seamMark.end(), 0);
    auto pushSeam = [&](int c) {
      if (isCust(c) && !seamMark[c]) {
        seamMark[c] = 1;
        seamOut.push_back(c);
      }
    };
    for (int c : bestSeam) {
      pushSeam(c);
      if (isCust(c) && D[c].rt >= 0) {
        pushSeam(D[c].pv);
        pushSeam(D[c].nx);
      }
    }

    syncBestFull();
    return true;
  }

  // ---- Calibrated Education / Intensification Burst (uses neon_solver SA-SISR engine) ----
  long long educateBurst(double duration, double t0, double tf,
                         const vector<int>* seamSeeds, double seamFrac,
                         bool doFinalVnd, double vndMaxSec,
                         Elite& gBest, bool& droppedRoute) {
    droppedRoute = false;
    if (duration <= 0.01 || g_stop) return 0;

    absent.clear();
    fleetMode = false;
    capTight = false;
    absW = nullptr;
    maxRoutes = bUsed;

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
        if (seamSeeds && !seamSeeds->empty() && frac < seamFrac) {
          focusSeeds = seamSeeds;
          focusProb = 0.40;
        } else {
          focusSeeds = nullptr;
          focusProb = 0.0;
        }
      }
      it++;
      begin();
      if (focusSeeds && rng.real() < 0.35)
        ruin(12.0, 10.0, false);
      else if (rng.real() < 0.10)
        ruin(18.0, 7.0, rng.real() < 0.35);
      else
        ruin(P.cbar, P.lmax, rng.real() < 0.30);
      recreate();

      double thr = -T * std::log(rng.real() + 1e-300);
      if (absent.empty() && (used < oUsed || total < oTotal + thr + std::max(25.0, 1.5 * T))) {
        if (T < 35.0 || (it & 1) == 0) leanLocalSearch(order, P.lsk);
      }
      bool ok = absent.empty() && (used < oUsed || total < oTotal + thr);
      if (!ok) {
        rollback();
        absent.clear();
        continue;
      }
      commit();
      if (used < bUsed || (used == bUsed && total < bTotal)) {
        if (used < bUsed) droppedRoute = true;
        saveBest();
        maxRoutes = used;
        if (bUsed < gBest.used || (bUsed == gBest.used && bTotal < gBest.cost)) {
          gBest = extractElite();
        }
      }
      if (++chk >= std::max(25000LL, 10LL * n)) {
        chk = 0;
        if (total > bTotal * 1.035 || used > bUsed) restoreBest();
      }
    }

    focusSeeds = nullptr;
    focusProb = 0.0;
    restoreBest();
    absent.clear();
    if (doFinalVnd && !g_stop) {
      fullVND(16, vndMaxSec);
      if (used < bUsed || (used == bUsed && total < bTotal)) {
        if (used < bUsed) droppedRoute = true;
        saveBest();
        maxRoutes = used;
      }
      restoreBest();
      if (bUsed < gBest.used || (bUsed == gBest.used && bTotal < gBest.cost)) {
        gBest = extractElite();
      }
    }
    return it;
  }

  // ---- Diversifier Burst: Anti-Elite Warm Kick + Fresh Basin Descent ----
  long long diversifyAndEducate(const Elite& startFrom, const Elite& avoidRef,
                                int profile, double duration, double avgEdge,
                                Elite& gBest, bool& droppedRoute) {
    droppedRoute = false;
    loadRoutes(startFrom.routes);
    syncBestFull();
    if (!absent.empty() || duration <= 0.02 || g_stop) return 0;

    double db = P.blink, dc = P.cbar, dl = P.lmax;
    double kickCbar = profile == 0 ? 16.0 : (profile == 1 ? 12.0 : 22.0);
    double kickLmax = profile == 0 ? 8.0 : (profile == 1 ? 18.0 : 6.0);
    double kickBlink = profile == 0 ? 0.020 : (profile == 1 ? 0.015 : 0.022);
    double tKick = std::clamp((profile == 0 ? 2.1 : (profile == 1 ? 1.9 : 2.3)) * avgEdge,
                              55.0, 115.0);

    // Phase A: Warm Anti-Elite Kick (35% of duration) -> move into distinct feasible basin
    double kickDur = duration * 0.35;
    double start = elapsed();
    double endKick = start + kickDur;
    setPhase(kickBlink, kickCbar, kickLmax);
    fleetMode = false;
    capTight = false;
    absW = nullptr;
    maxRoutes = used;
    avoidNx = &avoidRef.nx;
    avoidProb = 0.50;

    long long it = 0;
    while (!g_stop) {
      if ((it & 63) == 0 && elapsed() >= endKick) break;
      it++;
      begin();
      ruin(kickCbar, kickLmax, true);
      recreate();
      double thr = -tKick * std::log(rng.real() + 1e-300);
      bool ok = absent.empty() && (used < oUsed || total < oTotal + thr);
      if (!ok) {
        rollback();
        absent.clear();
        continue;
      }
      commit();
      if (used < maxRoutes) {
        maxRoutes = used;
        droppedRoute = true;
      }
      if (used < gBest.used || (used == gBest.used && total < gBest.cost)) {
        gBest = extractElite();
      }
    }

    avoidNx = nullptr;
    avoidProb = 0.0;
    setPhase(db, dc, dl);

    // Re-anchor local best to the NEW basin before cooling descent!
    syncBestFull();
    double remDur = duration - (elapsed() - start);
    if (remDur > 0.03 && !g_stop) {
      double tMid = std::clamp(1.25 * avgEdge, 35.0, 70.0);
      bool dr2 = false;
      it += educateBurst(remDur, tMid, 1.4, nullptr, 0.0, true,
                         std::min(0.22, remDur * 0.25), gBest, dr2);
      if (dr2) droppedRoute = true;
    }
    return it;
  }

  // Short Distance Compression Burst inside Phase 1 when stalled on a route
  long long compressDistance(double duration, double t0, double tf) {
    restoreBest();
    absent.clear();
    fleetMode = false;
    capTight = false;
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
          fullVND(12, 0.15);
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
    fprintf(stderr, "frota: fim rotas=%d dist=%lld it=%lld t=%.2f\n", s.bUsed, s.bTotal,
            itTotal, elapsed());
  }

  // ---- Phase 2: Population / SREX Hybrid over neon_solver Engine ----
  s.restoreBest();
  s.fullVND(16, 0.35);
  if (s.used < s.bUsed || (s.used == s.bUsed && s.total < s.bTotal)) s.saveBest();
  s.restoreBest();
  s.maxRoutes = s.bUsed;
  s.fleetMode = false;
  s.capTight = false;
  s.absW = nullptr;

  Elite gBest = s.extractElite();
  double start = elapsed();
  double hardEnd = limit - 0.45;
  double rem = std::max(0.0, hardEnd - start);

  auto avgEdgeNow = [&]() {
    return (double)gBest.cost / std::max(1, s.n + gBest.used);
  };

  if (rem > 0.25 && !g_stop) {
    ElitePool pool;
    pool.maxSize = (rem < 4.0) ? 4 : (rem < 12.0) ? 5 : 7;
    int pInit = (rem < 2.2) ? 2 : (rem < 7.0) ? 3 : 4;
    double cloneThr = std::clamp(30.0 / std::max(1, s.n), 0.008, 0.03);

    double stage2AEnd = start + rem * 0.36;
    double stage2BEnd = start + rem * 0.85;
    long long lastProbeDist = gBest.cost;

    // ---- Stage 2A: Build Small Diverse Elite Pool ----
    // Elite 0: polished anchor solution
    {
      double e0Dur = std::min(std::clamp(rem * 0.10, 0.15, 2.4),
                              std::max(0.0, stage2AEnd - elapsed()));
      if (e0Dur > 0.08 && !g_stop) {
        double t0 = std::clamp(1.65 * avgEdgeNow(), 45.0, 90.0);
        bool dr = false;
        itTotal += s.educateBurst(e0Dur, t0, 1.8, nullptr, 0.0, true,
                                  std::min(0.22, e0Dur * 0.25), gBest, dr);
      }
      pool.add(s.extractElite(), s.n, cloneThr);
      if (gBest.used < pool.pool[pool.bestIdx()].used ||
          (gBest.used == pool.pool[pool.bestIdx()].used &&
           gBest.cost < pool.pool[pool.bestIdx()].cost)) {
        pool.add(gBest, s.n, cloneThr);
      }
    }

    // Diverse Elites 1 .. pInit-1 via Anti-Elite Warm Kick + Fresh Basin Descent
    for (int k = 1; k < pInit && !g_stop && elapsed() < stage2AEnd - 0.12; k++) {
      if (gBest.used < 2) break;
      double divDur = std::min(std::clamp(rem * 0.065, 0.22, 1.9),
                               std::max(0.0, stage2AEnd - elapsed()));
      if (divDur < 0.12) break;
      const Elite& baseRef = pool.pool[s.rng.below(pool.size())];
      bool dr = false;
      itTotal += s.diversifyAndEducate(baseRef, gBest, (k - 1) % 3, divDur,
                                       avgEdgeNow(), gBest, dr);
      Elite cand = s.extractElite();
      pool.add(std::move(cand), s.n, cloneThr);
      if (dr) {
        // Fleet dropped during diversification: keep gBest at new fleet count
        pool.add(gBest, s.n, cloneThr);
        lastProbeDist = gBest.cost;
      }
    }

    fprintf(stderr, "pool-init: sz=%d rotas=%d best=%lld div=%.3f it=%lld t=%.2f\n",
            pool.size(), gBest.used, gBest.cost, pool.avgDiversity(s.n), itTotal,
            elapsed());

    // ---- Stage 2B: Memetic SREX + Seam-Focused Education Loop ----
    int gen = 0, srexOk = 0, srexBeatPar = 0, srexNewBest = 0, staleGens = 0;
    int divProfile = 0;
    double nextLog = elapsed() + std::max(2.0, limit / 12.0);
    vector<int> seamNodes;

    while (!g_stop && elapsed() < stage2BEnd - 0.08) {
      double tNow = elapsed();

      // Opportunistic fleet-drop probe if distance shrank >= 2.5%
      if (gBest.used > lb && tNow < limit * 0.72 && (limit - tNow) > 10.0 &&
          gBest.cost < (long long)(lastProbeDist * 0.975)) {
        s.loadRoutes(gBest.routes);
        s.syncBestFull();
        double probeDur = std::min(3.5, (limit - tNow) * 0.20);
        bool dropped = s.runFleetReduction(tNow + probeDur, 1.2, 2.5, lb, false, itTotal);
        if (dropped) {
          s.restoreBest();
          s.fullVND(16, 0.30);
          if (s.used < s.bUsed || (s.used == s.bUsed && s.total < s.bTotal)) s.saveBest();
          s.restoreBest();
          gBest = s.extractElite();
          pool.clear();
          pool.add(gBest, s.n, cloneThr);
          staleGens = 0;
          fprintf(stderr, "probe: DROPPED -> rotas=%d dist=%lld t=%.2f\n", gBest.used,
                  gBest.cost, elapsed());
        }
        lastProbeDist = gBest.cost;
        s.fleetMode = false;
        s.capTight = false;
        s.absW = nullptr;
        s.maxRoutes = gBest.used;
        continue;
      }

      if (gBest.used < 2) {
        // Degenerate 1-route instance: standard intensification
        double d = std::max(0.0, stage2BEnd - elapsed());
        s.loadRoutes(gBest.routes);
        s.syncBestFull();
        bool dr = false;
        itTotal += s.educateBurst(d, std::clamp(1.2 * avgEdgeNow(), 30.0, 75.0), 0.6,
                                  nullptr, 0.0, true, 0.25, gBest, dr);
        break;
      }

      // Inject a fresh diverse elite if pool is small, stagnant, or losing diversity
      if (pool.size() < 2 || staleGens >= 4 || pool.avgDiversity(s.n) < 0.045) {
        double divDur = std::min(std::clamp(rem * 0.045, 0.22, 1.5),
                                 std::max(0.0, stage2BEnd - elapsed()));
        if (divDur < 0.10) break;
        const Elite& baseRef = pool.pool[s.rng.below(pool.size())];
        bool dr = false;
        itTotal += s.diversifyAndEducate(baseRef, gBest, (divProfile++) % 3, divDur,
                                         avgEdgeNow(), gBest, dr);
        Elite cand = s.extractElite();
        int res = pool.add(std::move(cand), s.n, cloneThr);
        if (dr) {
          pool.add(gBest, s.n, cloneThr);
          lastProbeDist = gBest.cost;
        }
        if (res == 2) srexNewBest++;
        staleGens = 0;
        continue;
      }

      gen++;
      // Select two diverse parents via binary tournament on HGS biased fitness
      auto bf = pool.biasedFitness(s.n);
      int idxA = pool.selectParent(bf, s.rng, -1);
      int idxB = pool.selectParent(bf, s.rng, idxA);
      if (ElitePool::edgeDist(pool.pool[idxA], pool.pool[idxB], s.n) < 0.015) {
        int farIdx = idxB;
        double farD = -1.0;
        for (int i = 0; i < pool.size(); i++) {
          if (i == idxA) continue;
          double d = ElitePool::edgeDist(pool.pool[idxA], pool.pool[i], s.n);
          if (d > farD) farD = d, farIdx = i;
        }
        idxB = farIdx;
      }

      const Elite pA = pool.pool[idxA];
      const Elite pB = pool.pool[idxB];
      long long parMin = std::min(pA.cost, pB.cost);
      long long prevBestCost = gBest.cost;
      int prevBestUsed = gBest.used;

      seamNodes.clear();
      bool ok = s.srexCrossover(pA, pB, gBest.used, seamNodes, itTotal);
      if (!ok) {
        staleGens++;
        continue;
      }
      srexOk++;

      // Immediate Seam Polish (focused VND on boundary seam, then quick global merge check)
      if (!seamNodes.empty()) {
        s.begin();
        s.leanLocalSearch(seamNodes, 12);
        s.commit();
        s.fullVND(16, 0.14, &seamNodes);
      } else {
        s.fullVND(16, 0.18);
      }
      if (s.used < s.bUsed || (s.used == s.bUsed && s.total < s.bTotal)) {
        s.saveBest();
        s.maxRoutes = s.used;
      }
      s.restoreBest();

      bool droppedDuringSrex = (s.used < gBest.used);
      if (s.used < gBest.used || (s.used == gBest.used && s.total < gBest.cost)) {
        gBest = s.extractElite();
      }

      // Calibrated Seam-Focused Education Burst using neon_solver SA-SISR engine
      double frac2B = std::clamp((elapsed() - start) / std::max(1e-9, rem * 0.85), 0.0, 1.0);
      double eduDur = std::min(std::clamp(rem * 0.048, 0.22, 1.6),
                               std::max(0.0, stage2BEnd - elapsed()));
      if (eduDur > 0.06 && !g_stop) {
        double avgE = avgEdgeNow();
        double tEdu0 = std::clamp(avgE * (1.35 - 0.70 * frac2B), 18.0, 75.0);
        double tEduF = std::max(0.45, 1.25 - 0.75 * frac2B);
        bool dr = false;
        itTotal += s.educateBurst(eduDur, tEdu0, tEduF, &seamNodes, 0.35, true,
                                  std::min(0.20, eduDur * 0.25), gBest, dr);
        if (dr) droppedDuringSrex = true;
      }

      Elite off = s.extractElite();
      bool beatPar = (off.used < std::min(pA.used, pB.used)) ||
                     (off.used == std::min(pA.used, pB.used) && off.cost < parMin);
      if (beatPar) srexBeatPar++;

      if (off.used < gBest.used || (off.used == gBest.used && off.cost < gBest.cost)) {
        gBest = off;
      }
      pool.add(std::move(off), s.n, cloneThr);
      if (droppedDuringSrex) {
        pool.add(gBest, s.n, cloneThr);
        lastProbeDist = gBest.cost;
      }
      if (gBest.used < prevBestUsed || gBest.cost < prevBestCost) {
        srexNewBest++;
        staleGens = 0;
      } else {
        staleGens++;
      }

      if (elapsed() >= nextLog) {
        nextLog = elapsed() + std::max(2.0, limit / 12.0);
        fprintf(stderr,
                "srex: gen=%d ok=%d beatP=%d newB=%d sz=%d rotas=%d best=%lld div=%.3f "
                "it=%lld t=%.2f\n",
                gen, srexOk, srexBeatPar, srexNewBest, pool.size(), gBest.used,
                gBest.cost, pool.avgDiversity(s.n), itTotal, elapsed());
      }
    }

    // ---- Stage 2C: Final Champion Intensification & Polish ----
    double remFinal = hardEnd - elapsed();
    if (remFinal > 0.10 && !g_stop) {
      s.loadRoutes(gBest.routes);
      s.syncBestFull();
      double tFin0 = std::clamp(0.50 * avgEdgeNow(), 14.0, 38.0);
      bool dr = false;
      itTotal += s.educateBurst(remFinal, tFin0, 0.35, nullptr, 0.0, true,
                                std::min(0.25, remFinal * 0.25), gBest, dr);
      fprintf(stderr, "final-int: rotas=%d best=%lld srex=%d/%d beatP=%d it=%lld t=%.2f\n",
              gBest.used, gBest.cost, srexOk, gen, srexBeatPar, itTotal, elapsed());
    }
  }

  // Final thorough VND polish on Global Champion
  s.loadRoutes(gBest.routes);
  s.syncBestFull();
  if (!g_stop && elapsed() < limit - 0.05) {
    s.fullVND(20, std::min(0.40, std::max(0.05, limit - elapsed())));
    if (s.used < s.bUsed || (s.used == s.bUsed && s.total < s.bTotal)) s.saveBest();
    s.restoreBest();
  }

  s.print();
  fprintf(stderr, "iter=%lld rotas=%d dist=%lld t=%.2f\n", itTotal, s.bUsed, s.bTotal,
          elapsed());
  return 0;
}
