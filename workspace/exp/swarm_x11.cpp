// swarm_x11.cpp: Online Adaptive Policy Large-Scale VRPTW Solver
// Built on workspace/exp/neon_solver.cpp with three integrated adaptive engines:
//  1. Instance Profile Fingerprinting: automatically classifies TW tightness,
//     capacity tightness, route length, and edge scale to set scale-invariant
//     priors and schedules across 1k..10k+ instances.
//  2. Cost-Aware Non-Stationary Multi-Armed Bandits (Discounted UCB-Softmax
//     with probability floor) over:
//      - 8 complementary Phase-2 Ruin operators (Medium SISR, Surgical Detour,
//        Wide Coupled Multi-Route, Deep Split-String, Spatio-Temporal Radial,
//        Worst-Detour/Wait Bottleneck, Synchronized Time-Slice, Macro Shake)
//      - 8 Recreate ordering modes (including static-degree hardest-first)
//      - 4 Fleet-Phase Ruin operators (Classic, Surgical Absent, Absent-Radial,
//        Wide Multi-Route)
//     Rewards are normalized by actual ruined-customer cost (maximizing gain/sec)
//     and exponentially discounted to track hot->cold->reheat non-stationarity.
//  3. Adaptive SA Temperature Thermostat + Stagnation-Triggered Reheating:
//     scale-invariant t0/tf from avgEdge, bounded acceptance-rate thermostat,
//     stagnation-triggered reheating with calibrated escape kicks, final quench
//     protection, adaptive drift guard, and yield-gated inline LS.
//  4. Dynamic Bidirectional Fleet <-> SA Controller:
//     elastic Phase-1 budget (exits early when stalled after low-yield distance
//     bursts; extends up to hard ceiling while routes are actively dropping),
//     distance-burst yield feedback, and adaptive Phase-2 fleet probes driven
//     by cumulative distance shrinkage and prior probe proximity (bestAbs).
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
  double fleet = 0.50, aseed = 0.55;
  int knn = 80, dirk = 36, gran = 50, elen = 6, lsk = 8, seg = 3;
  double fcbar = 12, fblink = 0.005, flmax = 28;
};

struct InstanceProfile {
  int lb = 1;
  double avgTWFrac = 1.0;
  double tightTWFrac = 0.0;
  double avgDemFrac = 0.0;
  double avgRouteLen = 10.0;
  double capUtil = 0.0;
  double avgEdge = 30.0;
  bool twTight = false;
  bool twVeryTight = false;
  bool capDominated = false;
  bool longRoutes = false;
  bool shortRoutes = false;
};

// Cost-aware non-stationary multi-armed bandit (Discounted UCB-Rate + Softmax + Floor)
struct Bandit {
  int m = 0;
  double pMin = 0.035;
  double tau = 0.28;
  double cExp = 0.22;
  double gamma = 0.92;
  int decayPeriod = 128;
  int rebuildPeriod = 32;
  long long updates = 0;

  vector<double> ewReward, ewCost, ewPulls;
  vector<double> prob, cdf;
  vector<long long> totalPulls, totalWins, totalImp;

  Bandit() = default;
  void init(int arms, const vector<double>& priorW, double pMin_ = 0.035,
            double tau_ = 0.28, double cExp_ = 0.22, double gamma_ = 0.92) {
    m = arms;
    pMin = std::min(pMin_, 0.5 / std::max(1, m));
    tau = tau_;
    cExp = cExp_;
    gamma = gamma_;
    updates = 0;
    ewReward.assign(m, 0.0);
    ewCost.assign(m, 10.0);
    ewPulls.assign(m, 2.0);
    prob.assign(m, 1.0 / m);
    cdf.assign(m, 1.0);
    totalPulls.assign(m, 0);
    totalWins.assign(m, 0);
    totalImp.assign(m, 0);

    double sumP = 0.0;
    for (int i = 0; i < m; i++) sumP += (i < (int)priorW.size() ? priorW[i] : 1.0);
    if (sumP <= 0) sumP = 1.0;
    for (int i = 0; i < m; i++) {
      double pw = (i < (int)priorW.size() ? priorW[i] : 1.0) / sumP;
      ewReward[i] = 1.0 + 3.0 * pw * m;
      ewCost[i] = 10.0;
      ewPulls[i] = 2.0;
    }
    rebuild();
  }

  void rebuild() {
    double sumPulls = 0.0;
    double minR = 1e300, maxR = -1e300;
    double rates[16];
    for (int i = 0; i < m; i++) {
      sumPulls += ewPulls[i];
      rates[i] = ewReward[i] / std::max(1.0, ewCost[i]);
      if (rates[i] < minR) minR = rates[i];
      if (rates[i] > maxR) maxR = rates[i];
    }
    double span = std::max(1e-6, maxR - minR);
    double logN = std::log(sumPulls + 2.0);
    double scores[16];
    double maxS = -1e300;
    for (int i = 0; i < m; i++) {
      double normR = (rates[i] - minR) / span;
      double bonus = std::min(0.60, cExp * std::sqrt(logN / (ewPulls[i] + 0.5)));
      scores[i] = (normR + bonus) / tau;
      if (scores[i] > maxS) maxS = scores[i];
    }
    double sumW = 0.0;
    double ws[16];
    for (int i = 0; i < m; i++) {
      ws[i] = std::exp(std::max(-20.0, scores[i] - maxS));
      sumW += ws[i];
    }
    double adaptMass = 1.0 - m * pMin;
    double acc = 0.0;
    for (int i = 0; i < m; i++) {
      prob[i] = pMin + adaptMass * (ws[i] / sumW);
      acc += prob[i];
      cdf[i] = acc;
    }
    cdf[m - 1] = 1.0;
  }

  inline int pick(Rng& rng) const {
    double u = rng.real();
    for (int i = 0; i < m - 1; i++) {
      if (u < cdf[i]) return i;
    }
    return m - 1;
  }

  inline void update(int arm, double reward, double cost, bool isWin = false,
                     bool isImp = false) {
    ewReward[arm] += reward;
    ewCost[arm] += std::max(1.0, cost);
    ewPulls[arm] += 1.0;
    totalPulls[arm]++;
    if (isWin) totalWins[arm]++;
    if (isImp) totalImp[arm]++;
    updates++;
    if ((updates & (decayPeriod - 1)) == 0) {
      for (int i = 0; i < m; i++) {
        ewReward[i] *= gamma;
        ewCost[i] = std::max(1.0, ewCost[i] * gamma);
        ewPulls[i] = std::max(0.25, ewPulls[i] * gamma);
      }
    }
    if ((updates & (rebuildPeriod - 1)) == 0) rebuild();
  }

  void softReset(double keepFrac = 0.55) {
    double avgRate = 0.0;
    for (int i = 0; i < m; i++) avgRate += ewReward[i] / std::max(1.0, ewCost[i]);
    avgRate /= std::max(1, m);
    for (int i = 0; i < m; i++) {
      ewReward[i] = ewReward[i] * keepFrac + avgRate * 6.0 * (1.0 - keepFrac);
      ewCost[i] = std::max(2.0, ewCost[i] * keepFrac + 6.0 * (1.0 - keepFrac));
      ewPulls[i] = std::max(0.5, ewPulls[i] * keepFrac + 1.0 * (1.0 - keepFrac));
    }
    rebuild();
  }

  int bestArm() const {
    int b = 0;
    for (int i = 1; i < m; i++)
      if (prob[i] > prob[b]) b = i;
    return b;
  }
};

struct Solver {
  int n = 0, Q = 0, H = 0, K = 0, Kd = 0;
  int minQ = INT32_MAX;
  long long sumQ = 0;
  Params P;
  InstanceProfile prof;
  Rng rng;

  // Online bandits
  Bandit ruinBandit;
  Bandit recBandit;
  Bandit fleetBandit;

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
  double curBlink = -1.0;
  int blinkLeft = 0;
  double blinkDen = 1.0;

  // Fleet-phase state
  bool fleetMode = false;
  bool capTight = false;
  const vector<long long>* absW = nullptr;
  int lastFleetBestAbs = 1000000;

  // Adaptive inline LS yield tracker
  double emaLsYield = 0.20;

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

  void computeStaticProfile() {
    prof.lb = (int)((sumQ + Q - 1) / std::max(1, Q));
    double twSum = 0.0;
    int tightCnt = 0;
    double hSpan = std::max(1.0, (double)(H - N[0].e));
    for (int i = 1; i <= n; i++) {
      double w = std::max(0, N[i].l - N[i].e) / hSpan;
      twSum += w;
      if (w < 0.20) tightCnt++;
    }
    prof.avgTWFrac = twSum / std::max(1, n);
    prof.tightTWFrac = (double)tightCnt / std::max(1, n);
    prof.avgDemFrac = (double)sumQ / (std::max(1, n) * (double)std::max(1, Q));
    prof.twTight = (prof.avgTWFrac < 0.32 || prof.tightTWFrac > 0.45);
    prof.twVeryTight = (prof.avgTWFrac < 0.16 || prof.tightTWFrac > 0.70);
  }

  void updateDynamicProfile() {
    int kRoutes = std::max(1, bUsed);
    prof.avgRouteLen = (double)n / kRoutes;
    prof.capUtil = (double)sumQ / ((double)kRoutes * (double)std::max(1, Q));
    prof.avgEdge = (double)bTotal / std::max(1, n + bUsed);
    prof.capDominated = (prof.capUtil > 0.88);
    prof.longRoutes = (prof.avgRouteLen >= 22.0);
    prof.shortRoutes = (prof.avgRouteLen <= 10.0);
  }

  void initBandits() {
    // 8 Phase-2 Ruin arms:
    // 0: Classic SISR (med), 1: Surgical Detour, 2: Wide Multi-Route,
    // 3: Deep Split-String, 4: Spatio-Temporal Radial, 5: Worst-Detour/Wait,
    // 6: Synchronized Time-Slice, 7: Macro Coupled Shake
    vector<double> rPrior = {2.4, 1.3, 1.4, 1.1, 1.2, 1.2, 1.2, 0.7};
    if (prof.twTight) {
      rPrior[6] += 0.6;  // Time-slice shines on tight TWs
      rPrior[5] += 0.3;  // Wait/detour bottleneck
    }
    if (prof.longRoutes) {
      rPrior[3] += 0.6;  // Deep split-string shines on long routes
    }
    if (prof.shortRoutes) {
      rPrior[2] += 0.5;  // Wide multi-route shines on short routes
      rPrior[4] += 0.4;  // Radial hole shines on short routes
      rPrior[3] *= 0.6;
    }
    if (prof.capDominated) {
      rPrior[4] += 0.4;  // Radial swaps free capacity across routes
      rPrior[2] += 0.3;
    }
    ruinBandit.init(8, rPrior, 0.032, 0.28, 0.22, 0.92);

    // 8 Recreate ordering modes:
    // 0: rand, 1: q-desc, 2: far, 3: close, 4: e-asc, 5: l-desc, 6: narrow-TW, 7: low-deg
    vector<double> recPrior = {3.5, 3.0, 2.0, 1.0, 2.0, 2.0, 2.0, 1.8};
    if (prof.twTight) {
      recPrior[4] += 1.0;
      recPrior[5] += 1.0;
      recPrior[6] += 1.5;
      recPrior[7] += 1.5;
    }
    if (prof.capDominated) {
      recPrior[1] += 2.0;
    }
    recBandit.init(8, recPrior, 0.035, 0.32, 0.20, 0.93);

    // 4 Fleet-Phase Ruin arms:
    // 0: Classic Fleet SISR, 1: Surgical Absent SISR, 2: Absent Radial, 3: Wide Shake
    vector<double> fPrior = {2.2, 1.4, 1.3, 1.1};
    if (prof.twTight) fPrior[2] += 0.4;
    if (prof.shortRoutes) fPrior[3] += 0.4;
    fleetBandit.init(4, fPrior, 0.05, 0.30, 0.22, 0.92);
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
    curBlink = -1.0;
    setBlink(P.blink);
  }

  inline void setBlink(double blink) {
    if (blink == curBlink) return;
    curBlink = blink;
    P.blink = blink;
    blinkDen = blink > 0 ? 1.0 / std::log(1.0 - blink) : 0.0;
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
    updateDynamicProfile();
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

  // Lean inline LS inside SA; returns true if cost/routes improved
  bool leanLocalSearch(const vector<int>& who, int lim) {
    long long beforeT = total;
    int beforeU = used;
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
    return (used < beforeU || total < beforeT);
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

  // ---- Adaptive Ruin & Recreate Portfolio ----
  void recreateWithMode(int mode) {
    order.swap(absent);
    absent.clear();
    int m = (int)order.size();
    for (int i = m - 1; i > 0; i--) std::swap(order[i], order[rng.below(i + 1)]);

    if (absW && m > 1 && rng.real() < 0.30) {
      std::stable_sort(order.begin(), order.end(),
                       [&](int a, int b) { return (*absW)[a] > (*absW)[b]; });
    } else if (capTight && m > 1 && rng.real() < 0.25) {
      std::stable_sort(order.begin(), order.end(),
                       [&](int a, int b) { return N[a].q > N[b].q; });
    } else if (mode > 0 && m > 1) {
      keys.clear();
      keys.reserve(m);
      for (int c : order) {
        const Node& C = N[c];
        double k = mode == 1   ? -(double)C.q
                   : mode == 2 ? -(double)dist(0, c)
                   : mode == 3 ? (double)dist(0, c)
                   : mode == 4 ? (double)C.e
                   : mode == 5 ? -(double)C.l
                   : mode == 6 ? (double)(C.l - C.e)
                               : (double)(predCnt[c] + succCnt[c]);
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

  int pickSeed(bool detourBias, double aseedProb = -1.0) {
    double ap = aseedProb >= 0.0 ? aseedProb : P.aseed;
    if (!absent.empty() && rng.real() < ap)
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

  void ruinSISR(double cbarUse, double lmaxUse, bool detourBias, double splitUse,
                double aseedProb = -1.0) {
    double avg = used ? (double)(n - (int)absent.size()) / used : 1.0;
    double lsmax = std::min(lmaxUse, std::max(1.0, avg));
    double ksmax = std::max(1.0, 4.0 * cbarUse / (1.0 + lsmax) - 1.0);
    int ks = (int)(1 + rng.real() * ksmax);
    int seed = pickSeed(detourBias, aseedProb);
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
      if (lt < m && rng.real() < splitUse) {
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

  // Spatio-Temporal Radial / Related Ruin (Shaw-style hole across routes)
  void ruinRadial(int minM, int maxM, double detourProb, double aseedProb = -1.0,
                  double acceptProb = 0.80) {
    int seed = pickSeed(rng.real() < detourProb, aseedProb);
    int target = minM + rng.below(std::max(1, maxM - minM + 1));
    const Nbr* nb = &nbr[(size_t)seed * K];
    int removed = 0;
    for (int k = 0; k < K && removed < target; k++) {
      int c = nb[k].id;
      if (D[c].rt < 0) continue;
      if (k > 0 && rng.real() > acceptProb) continue;
      remove(c);
      absent.push_back(c);
      removed++;
    }
    if (removed == 0) {
      for (int k = 0; k < K && removed < std::min(4, target); k++) {
        int c = nb[k].id;
        if (D[c].rt < 0) continue;
        remove(c);
        absent.push_back(c);
        removed++;
      }
    }
  }

  // Worst-Detour & Waiting-Time Bottleneck Ruin (O(1) tournament)
  void ruinWorstDetour() {
    int topId[3] = {-1, -1, -1};
    double topSc[3] = {-1e18, -1e18, -1e18};
    int nPick = 2 + rng.below(2);
    for (int t = 0; t < 28; t++) {
      int c = 1 + rng.below(n);
      if (D[c].rt < 0) continue;
      bool dup = false;
      for (int j = 0; j < nPick; j++)
        if (topId[j] == c) dup = true;
      if (dup) continue;
      int pv = D[c].pv, nx = D[c].nx;
      int det = D[pv].dn + D[c].dn - dist(pv, nx);
      int wait = std::max(0, N[c].e - (D[pv].E + N[pv].s + D[pv].dn));
      double sc = (double)det + 0.30 * (double)wait + rng.real() * 0.5;
      int minIdx = 0;
      for (int j = 1; j < nPick; j++)
        if (topSc[j] < topSc[minIdx]) minIdx = j;
      if (sc > topSc[minIdx]) {
        topSc[minIdx] = sc;
        topId[minIdx] = c;
      }
    }
    int removed = 0;
    int maxTotal = 16;
    for (int j = 0; j < nPick && removed < maxTotal; j++) {
      int c = topId[j];
      if (c < 0 || D[c].rt < 0) continue;
      int len = 1 + rng.below(3);
      int st = c;
      if (len >= 2 && isCust(D[st].pv) && rng.real() < 0.5) st = D[st].pv;
      cand.clear();
      for (int i = 0, v = st; i < len && isCust(v); i++, v = D[v].nx)
        cand.push_back(v);
      int rSelf = D[c].rt;
      for (int v : cand) {
        if (D[v].rt >= 0 && removed < maxTotal) {
          remove(v);
          absent.push_back(v);
          removed++;
        }
      }
      int nbrGoal = 2 + rng.below(2);
      int got = 0;
      const Nbr* nb = &nbr[(size_t)c * K];
      int lim = std::min(20, K);
      for (int k = 1; k < lim && got < nbrGoal && removed < maxTotal; k++) {
        int u = nb[k].id;
        if (D[u].rt < 0 || D[u].rt == rSelf) continue;
        if (rng.real() < 0.75) {
          remove(u);
          absent.push_back(u);
          removed++;
          got++;
        }
      }
    }
    if (removed == 0) {
      ruinSISR(8.0, std::min(8.0, std::max(3.0, prof.avgRouteLen)), true, 0.65);
    }
  }

  // Synchronized Time-Slice Multi-Route Ruin
  void ruinTimeSlice() {
    int seed = pickSeed(rng.real() < 0.35);
    if (D[seed].rt < 0) {
      ruinSISR(12.0, std::min(10.0, std::max(4.0, prof.avgRouteLen)), false, 0.75);
      return;
    }
    int tRef = D[seed].E;
    double dTLo = std::max(25.0, 2.0 * prof.avgEdge);
    double dTHi = std::max(dTLo, std::max(60.0, 0.16 * (double)H));
    int dT = (int)std::clamp(0.18 * prof.avgTWFrac * (double)H, dTLo, dTHi);
    int ks = 3 + rng.below(6);
    int maxPerRoute = std::min(5, std::max(2, (int)(prof.avgRouteLen * 0.35)));
    int maxTotal = 22;
    int removed = 0, done = 0;
    const Nbr* nb = &nbr[(size_t)seed * K];
    for (int k = 0; k < K && done < ks && removed < maxTotal; k++) {
      int c = nb[k].id, r = D[c].rt;
      if (r < 0 || ruined[r] == epoch) continue;
      ruined[r] = epoch;
      done++;
      cand.clear();
      cand.push_back(c);
      for (int v = D[c].pv; isCust(v) && (int)cand.size() < maxPerRoute; v = D[v].pv) {
        if (std::abs(D[v].E - tRef) > dT) break;
        cand.push_back(v);
      }
      for (int v = D[c].nx; isCust(v) && (int)cand.size() < maxPerRoute; v = D[v].nx) {
        if (std::abs(D[v].E - tRef) > dT) break;
        cand.push_back(v);
      }
      for (int v : cand) {
        if (removed >= maxTotal) break;
        remove(v);
        absent.push_back(v);
        removed++;
      }
    }
    if (removed == 0) {
      ruinSISR(10.0, std::min(10.0, std::max(4.0, prof.avgRouteLen)), false, 0.75);
    }
  }

  // Dispatch Phase-2 Ruin Arm (returns count of removed customers)
  int runRuinArm(int arm, double blinkScale = 1.0) {
    int before = (int)absent.size();
    double rlen = std::max(3.0, prof.avgRouteLen);
    switch (arm) {
      case 0:  // Classic SISR (Medium)
        setBlink(0.010 * blinkScale);
        ruinSISR(10.0, std::min(10.0, rlen), rng.real() < 0.25, 0.75);
        break;
      case 1:  // Surgical Detour SISR (Small & Fast)
        setBlink(0.008 * blinkScale);
        ruinSISR(5.5, std::min(6.0, std::max(3.0, rlen * 0.60)), rng.real() < 0.70, 0.55);
        break;
      case 2:  // Wide Coupled Multi-Route SISR
        setBlink(0.012 * blinkScale);
        ruinSISR(18.0, std::min(6.0, std::max(3.0, rlen * 0.50)), rng.real() < 0.35, 0.85);
        break;
      case 3:  // Deep Split-String Ruin
        setBlink(0.012 * blinkScale);
        ruinSISR(15.0, std::clamp(rlen * 0.55, 10.0, 22.0), rng.real() < 0.20, 0.90);
        break;
      case 4:  // Spatio-Temporal Radial / Related Hole
        setBlink(0.012 * blinkScale);
        ruinRadial(6, 20, 0.45, -1.0, 0.80);
        break;
      case 5:  // Worst-Detour & Waiting Bottleneck
        setBlink(0.010 * blinkScale);
        ruinWorstDetour();
        break;
      case 6:  // Synchronized Time-Slice Multi-Route
        setBlink(0.012 * blinkScale);
        ruinTimeSlice();
        break;
      default:  // 7: Macro Coupled Shake
        setBlink(0.025 * blinkScale);
        ruinSISR(26.0, std::min(10.0, std::max(5.0, rlen * 0.45)), rng.real() < 0.30, 0.80);
        break;
    }
    return (int)absent.size() - before;
  }

  // Dispatch Fleet-Phase Ruin Arm (returns count of removed customers)
  int runFleetRuinArm(int arm) {
    int before = (int)absent.size();
    double rlen = std::max(4.0, prof.avgRouteLen);
    switch (arm) {
      case 0:  // Classic Fleet SISR
        setBlink(P.fblink);
        ruinSISR(P.fcbar, std::min(P.flmax, std::max(8.0, rlen * 1.2)), false, 0.75, 0.60);
        break;
      case 1:  // Surgical Absent-Focused SISR
        setBlink(P.fblink * 0.8);
        ruinSISR(7.0, std::min(12.0, std::max(5.0, rlen * 0.7)), false, 0.55, 0.88);
        break;
      case 2:  // Absent-Centered Spatio-Temporal Radial Hole
        setBlink(P.fblink);
        ruinRadial(7, 19, 0.0, 0.90, 0.82);
        break;
      default:  // 3: Wide Multi-Route Packing Shake
        setBlink(P.fblink * 1.5);
        ruinSISR(20.0, std::min(10.0, std::max(5.0, rlen * 0.5)), false, 0.85, 0.65);
        break;
    }
    return (int)absent.size() - before;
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

  // Distance Compression Burst inside Phase 1 (shares & warms Phase-2 Bandits!)
  long long compressDistance(double duration, double t0, double tf) {
    restoreBest();
    absent.clear();
    fleetMode = false;
    capTight = false;
    absW = nullptr;
    maxRoutes = used;

    fullVND(14, std::min(0.22, duration * 0.20));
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
      int rArm = ruinBandit.pick(rng);
      int recArm = recBandit.pick(rng);
      double blinkScale = (T < 3.0) ? 0.65 : 1.0;
      int removed = runRuinArm(rArm, blinkScale);
      recreateWithMode(recArm);

      double thr = -T * std::log(rng.real() + 1e-300);
      if (absent.empty() &&
          (used < oUsed || total < oTotal + thr + std::max(0.5 * prof.avgEdge, 1.5 * T))) {
        if ((it & 1) == 0) leanLocalSearch(order, P.lsk);
      }
      bool ok = absent.empty() && (used < oUsed || total < oTotal + thr);
      double cost = (double)(removed + 2);
      if (!ok) {
        ruinBandit.update(rArm, 0.0, cost);
        recBandit.update(recArm, 0.0, cost);
        rollback();
        absent.clear();
        continue;
      }
      commit();
      bool isWin = false, isImp = false;
      double rew = 0.0;
      double normEdge = std::max(1.0, prof.avgEdge);
      if (used < bUsed) {
        rew = 45.0;
        isWin = isImp = true;
        saveBest();
        maxRoutes = used;
      } else if (used == bUsed && total < bTotal) {
        rew = 12.0 + std::clamp(8.0 * (double)(bTotal - total) / normEdge, 0.0, 12.0);
        isWin = isImp = true;
        saveBest();
        maxRoutes = used;
      } else if (total < oTotal) {
        rew = 3.0 + std::clamp(3.0 * (double)(oTotal - total) / normEdge, 0.0, 4.0);
        isImp = true;
      } else if (total != oTotal) {
        rew = 0.25;
      }
      ruinBandit.update(rArm, rew, cost, isWin, isImp);
      recBandit.update(recArm, rew, cost, isWin, isImp);

      if (++chk >= std::max(4000LL, 4LL * n)) {
        chk = 0;
        if (total > bTotal * 1.03 || used > bUsed) restoreBest();
      }
    }
    restoreBest();
    absent.clear();
    fullVND(16, 0.22);
    if (used < bUsed || (used == bUsed && total < bTotal)) {
      saveBest();
      maxRoutes = used;
    }
    restoreBest();
    return it;
  }

  // Dynamic Fleet Reduction Engine (Adaptive Phase 1 & Phase-2 Probes)
  bool runFleetReduction(double softDeadline, double hardDeadline,
                         double baseStallPolish, double baseStallGiveUp,
                         int lb, bool allowMidPolish, bool isProbe,
                         long long& itTotal) {
    lastFleetBestAbs = 1000000;
    if (bUsed <= lb || elapsed() >= hardDeadline) return false;
    vector<long long> absCnt(n + 1, 1);
    absW = &absCnt;
    fleetMode = true;

    int startUsed = bUsed;
    int polishesAtCurrentK = 0;
    int maxPolishesAtK = 2;
    double emaDropInterval = 2.0;
    double giveUpMult = 1.0;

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
    lastFleetBestAbs = bestAbs;
    double phaseStart = elapsed();
    double lastDrop = phaseStart;
    double lastProgress = phaseStart;
    long long it = 0;

    while (!absent.empty() && !g_stop) {
      if ((it & 63) == 0) {
        double t = elapsed();
        if (t >= hardDeadline) break;

        // Elastic soft-deadline check: extend past softDeadline ONLY while actively dropping
        // or on the verge of dropping a route!
        if (t >= softDeadline) {
          bool activeMomentum =
              (t - lastDrop < std::max(2.0, 1.5 * emaDropInterval)) ||
              (bestAbs <= 4 && (t - lastProgress) < 1.6);
          if (!activeMomentum) break;
        }

        double stalled = t - lastProgress;
        double sinceDrop = t - lastDrop;

        // Fast-fail for hopeless probes: don't burn full probe budget if far from 0
        if (isProbe && bUsed == startUsed) {
          double probeElapsed = t - phaseStart;
          double probeSpan = std::max(0.5, hardDeadline - phaseStart);
          if (probeElapsed > probeSpan * 0.55 && bestAbs >= 14) break;
        }

        // Dynamic stall thresholds based on proximity (bestAbs)
        double nearBoost = (bestAbs <= 3) ? 1.45 : (bestAbs <= 6 ? 1.15 : 1.0);
        double farCut = (bestAbs >= 18 && polishesAtCurrentK >= 1) ? 0.55 : 1.0;
        double effPolish = baseStallPolish * nearBoost;
        double effGiveUp = baseStallGiveUp * nearBoost * farCut * giveUpMult;

        // Interleaved Distance Compression to break the conservation-of-time wall!
        if (allowMidPolish && polishesAtCurrentK < maxPolishesAtK &&
            (stalled > effPolish || sinceDrop > effPolish * 2.2) &&
            hardDeadline - t > 2.5) {
          long long distBefore = bTotal;
          int routesBefore = bUsed;
          double burstDur =
              std::clamp(std::min((hardDeadline - t) * 0.24, 1.4 + 0.00025 * (double)n),
                         1.0, 3.6);
          double bt0 = std::clamp(1.55 * prof.avgEdge,
                                  std::max(14.0, 0.85 * prof.avgEdge),
                                  std::max(95.0, 2.2 * prof.avgEdge));
          double btf = std::clamp(0.015 * prof.avgEdge, 0.4, 1.5);
          itTotal += compressDistance(burstDur, bt0, btf);
          fleetMode = true;
          absW = &absCnt;

          double gainFrac =
              (double)(distBefore - bTotal) / (double)std::max(1LL, distBefore);
          if (bUsed < routesBefore) {
            polishesAtCurrentK = 0;
            maxPolishesAtK = 2;
            giveUpMult = 1.0;
          } else {
            polishesAtCurrentK++;
            if (gainFrac >= 0.020 && maxPolishesAtK < 3) {
              maxPolishesAtK = 3;  // Big distance slack unlocked -> worth another try
              giveUpMult = 1.0;
            } else if (gainFrac < 0.008) {
              // Routes already tightly compressed -> stop further bursts & fail fast
              polishesAtCurrentK = maxPolishesAtK;
              giveUpMult = 0.65;
            }
          }
          if (bUsed <= lb) break;
          for (int i = 1; i <= n; i++) absCnt[i] = std::max(1LL, absCnt[i] >> 1);
          dropRoute();
          bestAbs = (int)absent.size();
          lastDrop = elapsed();
          lastProgress = lastDrop;
          continue;
        }
        if (stalled > effGiveUp || sinceDrop > effGiveUp * 2.1) break;
      }

      it++;
      itTotal++;
      oldAbs = absent;
      begin();
      int fArm = fleetBandit.pick(rng);
      int recArm = recBandit.pick(rng);
      int removed = runFleetRuinArm(fArm);
      recreateWithMode(recArm);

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

      double cost = (double)(removed + 2);
      double fRew = 0.0;
      bool fWin = false, fImp = false;

      if (accept) {
        commit();
        if (absent.empty()) {
          fRew = 25.0;
          fWin = fImp = true;
        } else if (newSz < bestAbs) {
          fRew = 8.0 + 1.5 * (double)(bestAbs - newSz);
          fImp = true;
        } else if (newSz < oldSz) {
          fRew = 3.0;
          fImp = true;
        } else if (sn < so) {
          fRew = 0.6;
        }
      } else {
        rollback();
        absent = oldAbs;
      }
      fleetBandit.update(fArm, fRew, cost, fWin, fImp);

      if ((int)absent.size() < bestAbs) {
        bestAbs = (int)absent.size();
        if (bestAbs < lastFleetBestAbs) lastFleetBestAbs = bestAbs;
        if (bestAbs <= 18) lastProgress = elapsed();
      }

      if (absent.empty()) {
        saveBest();
        double now = elapsed();
        double dt = now - lastDrop;
        emaDropInterval = 0.65 * emaDropInterval + 0.35 * std::clamp(dt, 0.1, 10.0);
        lastDrop = now;
        lastProgress = now;
        polishesAtCurrentK = 0;
        maxPolishesAtK = 2;
        giveUpMult = 1.0;
        if (bUsed <= lb) break;
        if ((startUsed - bUsed) % 10 == 0 && bUsed > lb) {
          fullVND(12, 0.15);
          if (used < bUsed || (used == bUsed && total < bTotal)) saveBest();
          if (bUsed <= lb) break;
        }
        dropRoute();
        bestAbs = (int)absent.size();
        lastFleetBestAbs = bestAbs;
      }
    }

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
    setBlink(0.0);
    recreateWithMode(0);
    setBlink(P.blink);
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
  s.computeStaticProfile();
  s.buildNeighbors();
  s.init();
  s.buildInitial();
  s.initBandits();

  int lb = s.prof.lb;
  long long itTotal = 0;
  fprintf(stderr,
          "inicio: rotas=%d dist=%lld lb=%d tw=%.2f tight=%.2f rlen=%.1f capU=%.2f "
          "edge=%.1f t=%.2f\n",
          s.bUsed, s.bTotal, lb, s.prof.avgTWFrac, s.prof.tightTWFrac,
          s.prof.avgRouteLen, s.prof.capUtil, s.prof.avgEdge, elapsed());

  // ---- Phase 1: Dynamic Interleaved Fleet Reduction + Distance Compression ----
  if (s.bUsed > lb && limit > 2.0) {
    int gap = s.bUsed - lb;
    double baseFleetFrac = (gap >= std::max(5, lb / 5)) ? 0.54
                           : (gap <= 2 ? 0.40 : 0.48);
    double softDeadline = limit * baseFleetFrac;
    double hardDeadline = limit * 0.65;
    double stallPolish = std::clamp(limit * 0.048, 1.0, 3.0);
    double stallGiveUp = std::clamp(limit * 0.13, 2.2, 7.8);
    s.runFleetReduction(softDeadline, hardDeadline, stallPolish, stallGiveUp, lb, true,
                        false, itTotal);
    fprintf(stderr, "frota: fim rotas=%d dist=%lld bestAbs=%d it=%lld t=%.2f\n", s.bUsed,
            s.bTotal, s.lastFleetBestAbs, itTotal, elapsed());
  }

  // ---- Phase 2: Adaptive Bandit SISR + Thermostat SA + Reheating + Dynamic Probes ----
  s.restoreBest();
  s.fullVND(16, 0.35);
  if (s.used < s.bUsed || (s.used == s.bUsed && s.total < s.bTotal)) s.saveBest();
  s.restoreBest();
  s.maxRoutes = s.bUsed;
  s.fleetMode = false;
  s.capTight = false;
  s.absW = nullptr;

  double phase2Start = elapsed();
  double endMargin = std::min(0.45, std::max(0.12, limit * 0.04));
  double cycleStart = phase2Start;
  double cycleSpan = std::max(1e-9, limit - cycleStart - endMargin);

  auto calcT0 = [&]() {
    double ae = std::max(1.0, s.prof.avgEdge);
    return std::clamp(1.65 * ae, std::max(15.0, 0.90 * ae), std::max(115.0, 2.40 * ae));
  };
  auto calcTf = [&]() {
    return std::clamp(0.01 * std::max(1.0, s.prof.avgEdge), 0.25, 1.5);
  };

  double t0 = calcT0();
  double tf = calcTf();
  double cycleT0 = t0;
  double tempScale = 1.0;
  double T = cycleT0;

  // Online SA dynamics & reheating trackers
  double emaAccWorse = 0.25;
  double emaPosDelta = std::max(5.0, 1.2 * s.prof.avgEdge);
  long long worseSeen = 0;

  double lastMeaningfulBestTime = phase2Start;
  long long refBestTotal = s.bTotal;
  long long lastReheatIt = 0;
  int reheatCount = 0;
  double quenchReserve = std::clamp(limit * 0.16, 1.8, 12.0);
  double stagSec = std::clamp((limit - phase2Start) * 0.17, 2.0, 8.5);

  // Dynamic Phase-2 Fleet Probe controller
  long long lastProbeDist = s.bTotal;
  double probeThreshold = (s.prof.twTight || s.lastFleetBestAbs <= 5) ? 0.982 : 0.975;
  double nextProbeTime = phase2Start + 3.0;
  int failedProbes = 0;

  long long it2 = 0, chk = 0;
  double lastDriftCheck = phase2Start;
  double nextLog = phase2Start + std::max(2.0, limit / 12.0);
  double lastVnd = phase2Start;
  bool dirtySinceVnd = false;

  while (!g_stop) {
    if ((it2 & 127) == 0) {
      double t = elapsed();
      double rem = (limit - endMargin) - t;
      double frac = (t - cycleStart) / cycleSpan;
      if (frac >= 1.0 || rem <= 0.0) break;

      double T_sched = cycleT0 * std::pow(tf / std::max(1e-6, cycleT0), frac);

      // Gentle bounded acceptance-rate thermostat
      if ((it2 & 255) == 0 && worseSeen >= 80 && frac < 0.88) {
        double targetAcc = 0.28 * std::pow(0.015, frac);
        if (emaAccWorse > targetAcc * 1.45) {
          tempScale = std::max(0.55, tempScale * 0.96);
        } else if (emaAccWorse < targetAcc * 0.55 && frac < 0.75) {
          tempScale = std::min(1.85, tempScale * 1.04);
        }
      }
      T = std::max(tf, T_sched * tempScale);

      if (t >= nextLog) {
        nextLog = t + std::max(2.0, limit / 12.0);
        fprintf(stderr,
                "dist: rotas=%d melhor=%lld atual=%lld T=%.1f(x%.2f) accW=%.2f "
                "arm=%d rec=%d it=%lld t=%.2f\n",
                s.bUsed, s.bTotal, s.total, T, tempScale, emaAccWorse,
                s.ruinBandit.bestArm(), s.recBandit.bestArm(), itTotal + it2, t);
      }

      // Dynamic Opportunistic Fleet-Drop Probe
      if (s.bUsed > lb && failedProbes < 3 && t >= nextProbeTime &&
          t < limit * 0.80 && (limit - t) > std::max(5.0, limit * 0.14) &&
          s.bTotal < (long long)(lastProbeDist * probeThreshold)) {
        double probeDur = std::min(3.6, (limit - t) * 0.18);
        bool dropped = s.runFleetReduction(t + probeDur, t + probeDur, 1.2, 2.4, lb,
                                           false, true, itTotal);
        lastProbeDist = s.bTotal;
        s.restoreBest();
        if (dropped) {
          failedProbes = 0;
          probeThreshold = 0.982;
          nextProbeTime = elapsed() + 4.0;
          fprintf(stderr, "probe: DROPPED -> rotas=%d dist=%lld t=%.2f\n", s.bUsed,
                  s.bTotal, elapsed());
          s.fullVND(16, 0.30);
          if (s.used < s.bUsed || (s.used == s.bUsed && s.total < s.bTotal)) s.saveBest();
          s.restoreBest();
          s.maxRoutes = s.bUsed;
          cycleStart = elapsed();
          cycleSpan = std::max(1e-9, limit - cycleStart - endMargin);
          t0 = calcT0();
          tf = calcTf();
          cycleT0 = t0;
          tempScale = 1.0;
          T = cycleT0;
          lastMeaningfulBestTime = cycleStart;
          refBestTotal = s.bTotal;
          lastReheatIt = it2;
          s.ruinBandit.softReset(0.65);
        } else {
          failedProbes++;
          if (s.lastFleetBestAbs <= 3) {
            probeThreshold = 0.985;
            nextProbeTime = elapsed() + 4.5;
          } else if (s.lastFleetBestAbs <= 10) {
            probeThreshold = 0.975;
            nextProbeTime = elapsed() + 7.5;
          } else {
            probeThreshold = 0.960;
            nextProbeTime = elapsed() + 12.0;
          }
          fprintf(stderr, "probe: miss bestAbs=%d nextThr=%.3f t=%.2f\n",
                  s.lastFleetBestAbs, probeThreshold, elapsed());
        }
        s.fleetMode = false;
        s.capTight = false;
        s.absW = nullptr;
        s.maxRoutes = s.bUsed;
        continue;
      }

      // Stagnation-Triggered Adaptive SA Reheating (never inside final quench window)
      if (reheatCount < 4 && rem > quenchReserve + 1.5 &&
          (t - lastMeaningfulBestTime) >= stagSec &&
          (it2 - lastReheatIt) >= std::max(1500LL, 2LL * s.n) &&
          T < 0.42 * t0 && emaAccWorse < 0.055) {
        if (dirtySinceVnd) {
          s.restoreBest();
          s.fullVND(14, std::min(0.22, rem * 0.08));
          if (s.used < s.bUsed || (s.used == s.bUsed && s.total < s.bTotal)) {
            s.saveBest();
            s.maxRoutes = s.used;
          }
          dirtySinceVnd = false;
          lastVnd = elapsed();
        }
        s.restoreBest();
        s.absent.clear();
        reheatCount++;

        double targetReheatAcc = (reheatCount % 2 == 1) ? 0.16 : 0.24;
        double estT = (emaPosDelta > 1.0)
                          ? (-emaPosDelta / std::log(targetReheatAcc))
                          : (0.45 * t0);
        cycleT0 = std::clamp(estT, 0.28 * t0, 0.72 * t0);
        cycleStart = elapsed();
        cycleSpan = std::max(1.0, (limit - endMargin) - cycleStart);
        tempScale = 1.0;
        T = cycleT0;
        lastMeaningfulBestTime = cycleStart;
        refBestTotal = s.bTotal;
        lastReheatIt = it2;

        // Controlled feasible escape kick on repeated reheats
        if (reheatCount >= 2) {
          for (int att = 0; att < 4; att++) {
            s.begin();
            s.runRuinArm(7, 1.3);
            int recArm = s.recBandit.pick(s.rng);
            s.recreateWithMode(recArm);
            if (s.absent.empty() && s.used <= s.bUsed &&
                s.total <= (long long)(s.bTotal * 1.018) && s.total != s.bTotal) {
              s.commit();
              if (s.used < s.bUsed || (s.used == s.bUsed && s.total < s.bTotal)) {
                s.saveBest();
                s.maxRoutes = s.used;
                refBestTotal = s.bTotal;
              }
              break;
            }
            s.rollback();
            s.absent.clear();
          }
        }
        s.ruinBandit.softReset(0.55);
        s.recBandit.softReset(0.65);
        fprintf(stderr, "reheat #%d: T=%.1f best=%lld curr=%lld t=%.2f\n", reheatCount,
                T, s.bTotal, s.total, elapsed());
        continue;
      }

      // Cool-phase periodic VND polish
      if (frac > 0.45 && dirtySinceVnd && t - lastVnd > 4.5 && rem > 1.8 &&
          s.total <= s.bTotal * 1.008) {
        lastVnd = t;
        dirtySinceVnd = false;
        s.fullVND(14, 0.20);
        if (s.used < s.bUsed || (s.used == s.bUsed && s.total < s.bTotal)) {
          s.saveBest();
          s.maxRoutes = s.used;
          if (s.bTotal <= refBestTotal - std::max(1LL, (long long)(0.00015 * refBestTotal))) {
            refBestTotal = s.bTotal;
            lastMeaningfulBestTime = elapsed();
          }
        }
      }

      // Time-based adaptive drift guard (scales cleanly to n=10k!)
      if (t - lastDriftCheck >= 2.0) {
        lastDriftCheck = t;
        double maxDrift = 1.015 + 0.025 * std::min(1.0, T / std::max(1.0, t0));
        if (s.used > s.bUsed || s.total > (long long)(s.bTotal * maxDrift)) {
          s.restoreBest();
        }
      }
    }

    it2++;
    s.begin();
    int rArm = s.ruinBandit.pick(s.rng);
    int recArm = s.recBandit.pick(s.rng);
    double blinkScale = (T < 2.5) ? 0.60 : 1.0;
    int removed = s.runRuinArm(rArm, blinkScale);
    s.recreateWithMode(recArm);

    double thr = -T * std::log(s.rng.real() + 1e-300);
    if (s.absent.empty()) {
      double lsMargin = std::max(0.55 * s.prof.avgEdge, 1.5 * T);
      if (s.used < s.oUsed || s.total < s.oTotal + thr + lsMargin) {
        bool runLs = (T < 0.45 * t0) || (s.emaLsYield > 0.14) || ((it2 & 1) == 0);
        if (runLs) {
          int lskUse = (s.n >= 4000 && T > 0.45 * t0 && s.emaLsYield < 0.10) ? 5 : P.lsk;
          bool lsHit = s.leanLocalSearch(s.order, lskUse);
          s.emaLsYield = 0.985 * s.emaLsYield + 0.015 * (lsHit ? 1.0 : 0.0);
        }
      }
    }

    bool ok = s.absent.empty() && (s.used < s.oUsed || s.total < s.oTotal + thr);

    // Track worsening-move acceptance & typical delta for SA thermostat / reheating
    if (s.absent.empty() && s.used == s.oUsed && s.total > s.oTotal) {
      double d = (double)(s.total - s.oTotal);
      if (d < 12.0 * std::max(1.0, s.prof.avgEdge)) {
        emaPosDelta = 0.98 * emaPosDelta + 0.02 * d;
      }
      emaAccWorse = 0.985 * emaAccWorse + 0.015 * (ok ? 1.0 : 0.0);
      worseSeen++;
    }

    double cost = (double)(removed + 2);
    if (!ok) {
      s.ruinBandit.update(rArm, 0.0, cost);
      s.recBandit.update(recArm, 0.0, cost);
      s.rollback();
      s.absent.clear();
      continue;
    }

    s.commit();
    double rew = 0.0;
    bool isWin = false, isImp = false;
    double normEdge = std::max(1.0, s.prof.avgEdge);

    if (s.used < s.bUsed) {
      rew = 45.0;
      isWin = isImp = true;
      s.saveBest();
      s.maxRoutes = s.used;
      dirtySinceVnd = true;
      refBestTotal = s.bTotal;
      lastMeaningfulBestTime = elapsed();
    } else if (s.used == s.bUsed && s.total < s.bTotal) {
      rew = 12.0 + std::clamp(8.0 * (double)(s.bTotal - s.total) / normEdge, 0.0, 12.0);
      isWin = isImp = true;
      s.saveBest();
      s.maxRoutes = s.used;
      dirtySinceVnd = true;
      if (s.bTotal <= refBestTotal - std::max(1LL, (long long)(0.00015 * refBestTotal))) {
        refBestTotal = s.bTotal;
        lastMeaningfulBestTime = elapsed();
      }
    } else if (s.total < s.oTotal) {
      rew = 3.0 + std::clamp(3.0 * (double)(s.oTotal - s.total) / normEdge, 0.0, 4.0);
      isImp = true;
    } else if (s.total != s.oTotal) {
      rew = 0.25;
    }

    s.ruinBandit.update(rArm, rew, cost, isWin, isImp);
    s.recBandit.update(recArm, rew, cost, isWin, isImp);

    if (++chk >= std::max(4000LL, 6LL * s.n)) {
      chk = 0;
      double maxDrift = 1.015 + 0.025 * std::min(1.0, T / std::max(1.0, t0));
      if (s.total > (long long)(s.bTotal * maxDrift) || s.used > s.bUsed) s.restoreBest();
    }
  }

  // Final thorough VND polish
  s.restoreBest();
  if (!g_stop && elapsed() < limit - 0.04) {
    s.fullVND(20, std::min(0.40, std::max(0.04, limit - elapsed())));
    if (s.used < s.bUsed || (s.used == s.bUsed && s.total < s.bTotal)) s.saveBest();
    s.restoreBest();
  }

  s.print();
  fprintf(stderr, "bandit_ruin:");
  for (int i = 0; i < s.ruinBandit.m; i++) {
    fprintf(stderr, " [%d:%.0f%%/%lldw]", i, 100.0 * s.ruinBandit.prob[i],
            s.ruinBandit.totalWins[i]);
  }
  fprintf(stderr, "\n");
  fprintf(stderr, "iter=%lld rotas=%d dist=%lld reheats=%d t=%.2f\n", itTotal + it2,
          s.bUsed, s.bTotal, reheatCount, elapsed());
  return 0;
}
