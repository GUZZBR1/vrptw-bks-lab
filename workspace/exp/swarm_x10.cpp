// swarm_x10.cpp: Extreme CPU/Cache-accelerated VRPTW solver based on neon_solver.cpp
// Target: maximize iterations/s on large-scale VRPTW (n = 5,000..10,000+) while
// preserving 100% exact EUC_2D distances (matching harness/verify.py) and exact
// feasibility/objective semantics.
//
// Systems & micro-architectural optimizations over neon_solver.cpp:
//  1. 16-byte cache-aligned Dyn (Dep=E+s, L, rt, dn, nx, pv) -> 4 nodes/cache line,
//     never splits a cache line, single 128-bit copy on journal/rollback/saveBest.
//  2. SoA split: 4-byte shifted int16 XY (16 nodes/cache line, Hilbert-local),
//     16-byte StaticNode (e,l,s,q), separate 4-byte Rload[] (L1d-resident),
//     separate jnIdx[]/jnVal[] & jrIdx[]/jrLoad[]/jrCnt[] journals so commit()
//     never reads Dyn payloads and touch() uses raw pre-allocated counters.
//  3. Algebraic elimination of N[a].s and N[b].e reads in all hot checks via
//     Dep[a] = E[a] + s[a] and invariance e[b] <= L[b] on feasible routes.
//  4. Exact branchless SSE2 sqrt (vsqrtsd + vcvtsd2si, zero errno/libm overhead)
//     paired with exact integer squared-distance & Cauchy-Schwarz octagonal lower-
//     bound pruning (sq <= lim*lim + lim) eliminating ~95%+ of sqrt calls in
//     findInsertion, try2optStar, tryMove, trySwap11, tryCross, tryIntra2opt,
//     tryIntraReloc, trySqueeze1, tryCapFreeSwap, and tryEject.
//  5. Precomputed depotDist[], known-distance insertAfterKnown() eliminating
//     redundant sqrts on accepted insertions, and zero-allocation packed-key
//     insertion/introsort in recreate() (replacing heap-allocating stable_sort).
//  6. AVX2-vectorized exact buildNeighbors() with Hilbert-seeded exact threshold
//     filtering (~20x faster startup at n=10,000) and fast buffered file parser.
#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64) || defined(__SSE2__)
#include <immintrin.h>
#endif

using std::vector;

static volatile std::sig_atomic_t g_stop = 0;
static void on_term(int) { g_stop = 1; }
static std::chrono::steady_clock::time_point T0;
static inline double elapsed() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - T0).count();
}

static constexpr uint16_t NONE = 0xFFFFu;
static constexpr int INF_SCORE = 1000000000;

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

struct RawNode {
  int x, y, e, l, s, q;
};

struct alignas(4) XY16 {
  int16_t x, y;
};

struct alignas(16) StaticNode {
  int32_t e, l, s, q;
};

struct alignas(16) Dyn {
  int32_t Dep;   // earliest departure time = E + s
  int32_t L;     // latest service start time
  int16_t rt;    // route id (-1 if absent)
  uint16_t dn;   // distance to nx
  uint16_t nx;   // next node index (NONE if tail)
  uint16_t pv;   // prev node index (NONE if head)
};
static_assert(sizeof(Dyn) == 16, "Dyn must be 16 bytes");

struct Nbr {
  uint16_t id, d;
};

// Exact EUC_2D rounding: floor(sqrt(sq) + 0.5), mathematically identical to
// harness/verify.py isqrt formula for all integer sq <= 2^50 (dist <= 3.3e7).
static inline int exactSqrt(int64_t sq) {
#if defined(__SSE2__)
  __m128d v = _mm_cvtsi64_sd(_mm_setzero_pd(), sq);
  return _mm_cvtsd_si32(_mm_sqrt_sd(v, v));
#else
  return (int)(std::sqrt((double)sq) + 0.5);
#endif
}

// Guaranteed mathematical lower bound <= floor(sqrt(dx^2 + dy^2) + 0.5)
// Proof: 114^2 + 57^2 = 16245 < 16384 = 128^2 => (57*(2*mx+mn))/128 < sqrt(mx^2+mn^2).
// Worst-case tightness across all angles: >= 94.5% of true Euclidean distance.
static inline int distLB_dxy(int dx, int dy) {
  int ax = dx < 0 ? -dx : dx;
  int ay = dy < 0 ? -dy : dy;
  int mx = ax > ay ? ax : ay;
  int mn = ax > ay ? ay : ax;
  int oct = (57 * (2 * mx + mn)) >> 7;
  return mx > oct ? mx : oct;
}

struct Params {
  double cbar = 10, lmax = 10, blink = 0.01, split = 0.75, beta = 0.1;
  double fleet = 0.52, aseed = 0.55;
  int knn = 80, dirk = 36, gran = 50, elen = 6, lsk = 8, seg = 3;
  double fcbar = 12, fblink = 0.005, flmax = 28;
  double wr = 4, wq = 4, wfar = 2, wclose = 1, we = 2, wl = 2, ww = 2;
};

struct Solver {
  int n = 0, Q = 0, H = 0, K = 0, Kd = 0;
  int e0 = 0;
  int minQ = INT32_MAX, halfMinQ = 0;
  int maxCoordSpan = 0;
  long long sumQ = 0;
  Params P;
  Rng rng;

  // SoA static arrays
  vector<XY16> XY;
  vector<StaticNode> TW;
  vector<int> depotDist;
  vector<int> orig;

  // Compact 16-byte dynamic node state + SoA route load/cnt
  vector<Dyn> D;
  vector<int32_t> Rload, Rcnt;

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

  // Zero-allocation SoA journal for O(touched) rollback & commit
  vector<uint32_t> stamp, rstamp, ruined;
  uint32_t epoch = 1;
  vector<int32_t> jnIdx;
  vector<Dyn> jnVal;
  int jnLen = 0;
  vector<int32_t> jrIdx, jrLoad, jrCnt;
  int jrLen = 0;
  vector<std::pair<int, int>> jf;  // (2, r) new id | (1, r) freeAdd | (-p-1, r) freeDel
  vector<std::pair<int, int>> ja;  // (1, r) activeAdd | (-p-1, r) activeDel
  long long oTotal = 0;
  int oUsed = 0;

  // Separate node & route dirty tracking for O(modified) saveBest / restoreBest
  vector<uint8_t> dirtyFlag, dirtyRFlag;
  vector<int32_t> dirty, dirtyR;
  int dirtyLen = 0, dirtyRLen = 0;
  vector<Dyn> bD;
  vector<int32_t> bRload, bRcnt;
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
  const vector<uint32_t>* absW = nullptr;

  // Reusable pre-allocated scratch buffers (zero heap allocations in search loops)
  vector<int> order, still, outBuf, vndQ, oldAbsBuf;
  vector<uint8_t> inVndQ;
  vector<uint64_t> sortKeys;

  // Best insertion result (also caches exact ac, cb to avoid recomputing in insertAfter)
  int bestAfter = -1;
  int bestScore = INF_SCORE;
  int bestAc = 0;
  int bestCb = 0;

  explicit Solver(Params p, uint64_t seed) : P(p), rng(seed) {}

  inline int S(int r) const { return n + 1 + 2 * r; }
  inline int T(int r) const { return n + 2 + 2 * r; }
  inline bool isCust(int i) const { return (uint32_t)(i - 1) < (uint32_t)n; }

  inline int64_t sqdist(int a, int b) const {
    int64_t dx = (int64_t)XY[a].x - (int64_t)XY[b].x;
    int64_t dy = (int64_t)XY[a].y - (int64_t)XY[b].y;
    return dx * dx + dy * dy;
  }

  inline int dist(int a, int b) const {
    return exactSqrt(sqdist(a, b));
  }

  inline int distLB(int a, int b) const {
    return distLB_dxy((int)XY[a].x - (int)XY[b].x, (int)XY[a].y - (int)XY[b].y);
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
    FILE* f = std::fopen(path, "rb");
    if (!f) {
      fprintf(stderr, "erro: nao abriu %s\n", path);
      exit(2);
    }
    std::fseek(f, 0, SEEK_END);
    long fsz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    std::string buf((size_t)std::max(0L, fsz), '\0');
    if (fsz > 0) {
      size_t rd = std::fread(&buf[0], 1, (size_t)fsz, f);
      buf.resize(rd);
    }
    std::fclose(f);

    const char* p = buf.c_str();
    const char* end = p + buf.size();
    auto skipWs = [&] {
      while (p < end && (*p == ' ' || *p == '\t' || *p == '\r')) p++;
    };
    auto readInt = [&]() -> int {
      skipWs();
      int sign = 1;
      if (p < end && *p == '-') {
        sign = -1;
        p++;
      }
      int v = 0;
      while (p < end && (unsigned)(*p - '0') < 10u) {
        v = v * 10 + (*p - '0');
        p++;
      }
      return sign * v;
    };

    int dim = 0;
    int sec = 0;  // 1=COORD, 2=DEMAND, 3=SERVICE, 4=TW
    vector<RawNode> raw;

    while (p < end) {
      while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) p++;
      if (p >= end) break;
      const char* lineStart = p;
      const char* lineEnd = (const char*)std::memchr(p, '\n', (size_t)(end - p));
      if (!lineEnd) lineEnd = end;

      if ((unsigned)(*p - '0') < 10u && sec != 0) {
        int i = readInt() - 1;
        if (i >= 0 && i < dim) {
          if (sec == 1) {
            raw[i].x = readInt();
            raw[i].y = readInt();
          } else if (sec == 2) {
            raw[i].q = readInt();
          } else if (sec == 3) {
            raw[i].s = readInt();
          } else if (sec == 4) {
            raw[i].e = readInt();
            raw[i].l = readInt();
          }
        }
      } else {
        size_t len = (size_t)(lineEnd - lineStart);
        if (len >= 9 && std::memcmp(lineStart, "DIMENSION", 9) == 0) {
          const char* col = (const char*)std::memchr(lineStart, ':', len);
          if (col) {
            p = col + 1;
            dim = readInt();
            raw.assign(dim, RawNode{0, 0, 0, 0, 0, 0});
          }
        } else if (len >= 8 && std::memcmp(lineStart, "CAPACITY", 8) == 0) {
          const char* col = (const char*)std::memchr(lineStart, ':', len);
          if (col) {
            p = col + 1;
            Q = readInt();
          }
        } else if (len >= 18 && std::memcmp(lineStart, "NODE_COORD_SECTION", 18) == 0) {
          sec = 1;
        } else if (len >= 14 && std::memcmp(lineStart, "DEMAND_SECTION", 14) == 0) {
          sec = 2;
        } else if (len >= 20 && std::memcmp(lineStart, "SERVICE_TIME_SECTION", 20) == 0) {
          sec = 3;
        } else if (len >= 19 && std::memcmp(lineStart, "TIME_WINDOW_SECTION", 19) == 0) {
          sec = 4;
        } else if (std::memchr(lineStart, '_', len) != nullptr) {
          sec = 0;
        }
      }
      p = lineEnd + (lineEnd < end ? 1 : 0);
    }

    n = dim - 1;
    if (n <= 0 || 3 * n + 1 >= (int)NONE) {
      fprintf(stderr, "erro: dimensao fora do limite uint16 (%d)\n", dim);
      exit(2);
    }
    e0 = raw[0].e;
    H = raw[0].l;

    int minX = raw[0].x, maxX = raw[0].x;
    int minY = raw[0].y, maxY = raw[0].y;
    for (int i = 1; i <= n; i++) {
      if (raw[i].x < minX) minX = raw[i].x;
      if (raw[i].x > maxX) maxX = raw[i].x;
      if (raw[i].y < minY) minY = raw[i].y;
      if (raw[i].y > maxY) maxY = raw[i].y;
    }
    maxCoordSpan = std::max(maxX - minX, maxY - minY);
    if (maxCoordSpan > 65534) {
      fprintf(stderr, "erro: span de coordenadas excede int16 (%d)\n", maxCoordSpan);
      exit(2);
    }
    int ox = (minX + maxX) / 2;
    int oy = (minY + maxY) / 2;

    vector<std::pair<uint64_t, int>> ord;
    ord.reserve(n);
    for (int i = 1; i <= n; i++) {
      uint32_t hx = raw[i].x < 0 ? 0u : (uint32_t)((float)raw[i].x * 32.0f);
      uint32_t hy = raw[i].y < 0 ? 0u : (uint32_t)((float)raw[i].y * 32.0f);
      ord.push_back({hilbert(hx, hy), i});
    }
    std::sort(ord.begin(), ord.end());

    orig.assign(n + 1, 0);
    XY.assign(3 * n + 1, XY16{(int16_t)(raw[0].x - ox), (int16_t)(raw[0].y - oy)});
    TW.assign(3 * n + 1, StaticNode{e0, H, 0, 0});
    depotDist.assign(n + 1, 0);

    sumQ = 0;
    minQ = INT32_MAX;
    for (int k = 0; k < n; k++) {
      int oi = ord[k].second;
      orig[k + 1] = oi;
      XY[k + 1] = XY16{(int16_t)(raw[oi].x - ox), (int16_t)(raw[oi].y - oy)};
      TW[k + 1] = StaticNode{raw[oi].e, raw[oi].l, raw[oi].s, raw[oi].q};
      depotDist[k + 1] = dist(0, k + 1);
      sumQ += raw[oi].q;
      if (raw[oi].q > 0 && raw[oi].q < minQ) minQ = raw[oi].q;
    }
    if (minQ == INT32_MAX) minQ = 1;
    halfMinQ = minQ >> 1;
  }

  struct CandEntry {
    float score;
    uint16_t id, d;
  };

  static int extractTopK(const float* __restrict scores,
                         const int32_t* __restrict distRow,
                         int n, int nPad, int kNeed, int centerIdx,
                         vector<CandEntry>& cand, vector<float>& sample,
                         Nbr* __restrict out) {
    constexpr float INF_F = 1e30f;
    constexpr float FIN_CUT = 1e29f;
    cand.clear();

    float thresh = FIN_CUT;
    if (n > 512) {
      int lo = std::max(0, centerIdx - 128);
      int hi = std::min(n, lo + 256);
      lo = std::max(0, hi - 256);
      sample.clear();
      for (int i = lo; i < hi; i++) {
        float sc = scores[i];
        if (sc < FIN_CUT) sample.push_back(sc);
      }
      if ((int)sample.size() >= kNeed) {
        std::nth_element(sample.begin(), sample.begin() + kNeed - 1, sample.end());
        thresh = sample[kNeed - 1];
      }
    }

#if defined(__AVX2__)
    const __m256 vTh = _mm256_set1_ps(thresh);
    for (int i = 0; i < nPad; i += 8) {
      __m256 vs = _mm256_loadu_ps(scores + i);
      int mask = _mm256_movemask_ps(_mm256_cmp_ps(vs, vTh, _CMP_LE_OQ));
      while (mask) {
        int bit = __builtin_ctz(mask);
        mask &= mask - 1;
        int idx = i + bit;
        if (idx < n && scores[idx] < FIN_CUT) {
          cand.push_back({scores[idx], (uint16_t)(idx + 1), (uint16_t)distRow[idx]});
        }
      }
    }
#else
    for (int i = 0; i < n; i++) {
      float sc = scores[i];
      if (sc <= thresh && sc < FIN_CUT) {
        cand.push_back({sc, (uint16_t)(i + 1), (uint16_t)distRow[i]});
      }
    }
#endif
    (void)INF_F;
    int got = std::min(kNeed, (int)cand.size());
    if (got > 0) {
      auto cmp = [](const CandEntry& x, const CandEntry& y) { return x.score < y.score; };
      if ((int)cand.size() > got)
        std::nth_element(cand.begin(), cand.begin() + got - 1, cand.end(), cmp);
      std::sort(cand.begin(), cand.begin() + got, cmp);
      for (int k = 0; k < got; k++) out[k] = Nbr{cand[k].id, cand[k].d};
    }
    return got;
  }

  void buildNeighbors() {
    K = std::min(P.knn, n);
    Kd = std::min(P.dirk, std::max(1, n - 1));
    nbr.assign((size_t)(n + 1) * K, Nbr{0, 0});
    predNbr.assign((size_t)(n + 1) * Kd, Nbr{0, 0});
    succNbr.assign((size_t)(n + 1) * Kd, Nbr{0, 0});
    predCnt.assign(n + 1, 0);
    succCnt.assign(n + 1, 0);

    const int nPad = (n + 7) & ~7;
    vector<int32_t> bx(nPad, 0), by(nPad, 0), be(nPad, 0), bl(nPad, 0);
    vector<int32_t> bes(nPad, 0), bsl(nPad, 0), bq(nPad, Q + 1);
    for (int b = 1; b <= n; b++) {
      int idx = b - 1;
      bx[idx] = XY[b].x;
      by[idx] = XY[b].y;
      be[idx] = TW[b].e;
      bl[idx] = TW[b].l;
      bes[idx] = TW[b].e + TW[b].s;
      bsl[idx] = TW[b].s + TW[b].l;
      bq[idx] = TW[b].q;
    }

    constexpr float INF_F = 1e30f;
    vector<float> scoreU(nPad, INF_F), scoreS(nPad, INF_F), scoreP(nPad, INF_F);
    vector<int32_t> distRow(nPad, 0);
    vector<CandEntry> cand;
    cand.reserve(n);
    vector<float> sample;
    sample.reserve(256);

    const bool useSimdSqrt = (maxCoordSpan <= 2000);

    for (int a = 1; a <= n; a++) {
      const int ax = XY[a].x, ay = XY[a].y;
      const int ae = TW[a].e, al = TW[a].l;
      const int aes = ae + TW[a].s, asl = TW[a].s + al;
      const int qRem = Q - TW[a].q;

#if defined(__AVX2__)
      if (useSimdSqrt) {
        const __m256i vax = _mm256_set1_epi32(ax);
        const __m256i vay = _mm256_set1_epi32(ay);
        const __m256i vae = _mm256_set1_epi32(ae);
        const __m256i val = _mm256_set1_epi32(al);
        const __m256i vaes = _mm256_set1_epi32(aes);
        const __m256i vasl = _mm256_set1_epi32(asl);
        const __m256i vqLim = _mm256_set1_epi32(qRem + 1);
        const __m256i vZero = _mm256_setzero_si256();
        const __m256i vOne = _mm256_set1_epi32(1);
        const __m256 vW = _mm256_set1_ps(0.2f);
        const __m256 vL = _mm256_set1_ps(1.5f);
        const __m256 vInf = _mm256_set1_ps(INF_F);

        for (int i = 0; i < nPad; i += 8) {
          __m256i vdx = _mm256_sub_epi32(vax, _mm256_loadu_si256((const __m256i*)(bx.data() + i)));
          __m256i vdy = _mm256_sub_epi32(vay, _mm256_loadu_si256((const __m256i*)(by.data() + i)));
          __m256i vsq = _mm256_add_epi32(_mm256_mullo_epi32(vdx, vdx),
                                         _mm256_mullo_epi32(vdy, vdy));
          __m256i vd = _mm256_cvtps_epi32(_mm256_sqrt_ps(_mm256_cvtepi32_ps(vsq)));
          __m256i vd2 = _mm256_mullo_epi32(vd, vd);
          // Exact integer fixup: +1 if sq > d*d + d, -1 if d > 0 && sq <= d*d - d
          __m256i vhi = _mm256_cmpgt_epi32(vsq, _mm256_add_epi32(vd2, vd));
          __m256i vlo = _mm256_and_si256(
              _mm256_cmpgt_epi32(vd, vZero),
              _mm256_cmpgt_epi32(_mm256_add_epi32(_mm256_sub_epi32(vd2, vd), vOne), vsq));
          vd = _mm256_add_epi32(_mm256_sub_epi32(vd, vhi), vlo);
          _mm256_storeu_si256((__m256i*)(distRow.data() + i), vd);

          __m256i vbe = _mm256_loadu_si256((const __m256i*)(be.data() + i));
          __m256i vbl = _mm256_loadu_si256((const __m256i*)(bl.data() + i));
          __m256i vbes = _mm256_loadu_si256((const __m256i*)(bes.data() + i));
          __m256i vbsl = _mm256_loadu_si256((const __m256i*)(bsl.data() + i));
          __m256i vbq = _mm256_loadu_si256((const __m256i*)(bq.data() + i));

          __m256i vw1 = _mm256_max_epi32(vZero, _mm256_sub_epi32(_mm256_sub_epi32(vbe, vasl), vd));
          __m256i vl1 = _mm256_max_epi32(vZero, _mm256_sub_epi32(_mm256_add_epi32(vaes, vd), vbl));
          __m256i vw2 = _mm256_max_epi32(vZero, _mm256_sub_epi32(_mm256_sub_epi32(vae, vbsl), vd));
          __m256i vl2 = _mm256_max_epi32(vZero, _mm256_sub_epi32(_mm256_add_epi32(vbes, vd), val));

          __m256 vdf = _mm256_cvtepi32_ps(vd);
          __m256 vp1f = _mm256_fmadd_ps(vW, _mm256_cvtepi32_ps(vw1), vdf);
          __m256 vp1 = _mm256_fmadd_ps(vL, _mm256_cvtepi32_ps(vl1), vp1f);
          __m256 vp2f = _mm256_fmadd_ps(vW, _mm256_cvtepi32_ps(vw2), vdf);
          __m256 vp2 = _mm256_fmadd_ps(vL, _mm256_cvtepi32_ps(vl2), vp2f);

          _mm256_storeu_ps(scoreU.data() + i, _mm256_min_ps(vp1, vp2));

          __m256i vqOk = _mm256_cmpgt_epi32(vqLim, vbq);
          __m256i vsOk = _mm256_and_si256(_mm256_cmpeq_epi32(vl1, vZero), vqOk);
          __m256i vpOk = _mm256_and_si256(_mm256_cmpeq_epi32(vl2, vZero), vqOk);

          _mm256_storeu_ps(scoreS.data() + i,
                           _mm256_blendv_ps(vInf, vp1f, _mm256_castsi256_ps(vsOk)));
          _mm256_storeu_ps(scoreP.data() + i,
                           _mm256_blendv_ps(vInf, vp2f, _mm256_castsi256_ps(vpOk)));
        }
      } else
#endif
      {
        for (int i = 0; i < n; i++) {
          int64_t dx = (int64_t)ax - bx[i], dy = (int64_t)ay - by[i];
          int d = exactSqrt(dx * dx + dy * dy);
          distRow[i] = d;
          int w1 = std::max(0, be[i] - asl - d);
          int l1 = std::max(0, aes + d - bl[i]);
          int w2 = std::max(0, ae - bsl[i] - d);
          int l2 = std::max(0, bes[i] + d - al);
          float p1f = d + 0.2f * w1;
          float p1 = p1f + 1.5f * l1;
          float p2f = d + 0.2f * w2;
          float p2 = p2f + 1.5f * l2;
          scoreU[i] = std::min(p1, p2);
          bool qOk = (bq[i] <= qRem);
          scoreS[i] = (l1 == 0 && qOk) ? p1f : INF_F;
          scoreP[i] = (l2 == 0 && qOk) ? p2f : INF_F;
        }
      }

      // Self and tail sentinel cleanup
      scoreU[a - 1] = -1.f;
      distRow[a - 1] = 0;
      scoreS[a - 1] = INF_F;
      scoreP[a - 1] = INF_F;
      for (int i = n; i < nPad; i++) {
        scoreU[i] = INF_F;
        scoreS[i] = INF_F;
        scoreP[i] = INF_F;
      }

      extractTopK(scoreU.data(), distRow.data(), n, nPad, K, a - 1, cand, sample,
                  &nbr[(size_t)a * K]);
      succCnt[a] = extractTopK(scoreS.data(), distRow.data(), n, nPad, Kd, a - 1, cand, sample,
                               &succNbr[(size_t)a * Kd]);
      predCnt[a] = extractTopK(scoreP.data(), distRow.data(), n, nPad, Kd, a - 1, cand, sample,
                               &predNbr[(size_t)a * Kd]);
    }
  }

  void init() {
    const int totN = 3 * n + 1;
    D.assign(totN, Dyn{0, H, -1, 0, NONE, NONE});
    Rload.assign(n, 0);
    Rcnt.assign(n, 0);
    stamp.assign(totN, 0);
    rstamp.assign(n, 0);
    ruined.assign(n, 0);
    dirtyFlag.assign(totN, 0);
    dirtyRFlag.assign(n, 0);
    inVndQ.assign(n + 1, 0);

    // Pre-allocate journals and scratch buffers so search loops NEVER allocate
    jnIdx.resize(totN);
    jnVal.resize(totN);
    jnLen = 0;
    jrIdx.resize(n);
    jrLoad.resize(n);
    jrCnt.resize(n);
    jrLen = 0;
    dirty.resize(totN);
    dirtyLen = 0;
    dirtyR.resize(n);
    dirtyRLen = 0;
    jf.reserve(2 * n);
    ja.reserve(2 * n);

    for (int r = 0; r < n; r++) {
      D[S(r)] = Dyn{e0, H, (int16_t)r, 0, (uint16_t)T(r), NONE};
      D[T(r)] = Dyn{e0, H, (int16_t)r, 0, NONE, (uint16_t)S(r)};
    }
    freeR.clear();
    freeR.reserve(n);
    fpos.assign(n, -1);
    activeR.clear();
    activeR.reserve(n);
    apos.assign(n, -1);
    nextRouteId = 0;
    maxRoutes = n;
    used = 0;
    total = 0;

    absent.clear();
    absent.reserve(n);
    for (int c = 1; c <= n; c++) absent.push_back(c);
    order.reserve(n);
    still.reserve(n);
    outBuf.reserve(n);
    oldAbsBuf.reserve(n);
    vndQ.reserve(4 * n);
    sortKeys.resize(n);

    bD = D;
    bRload = Rload;
    bRcnt = Rcnt;
    bFree.reserve(n);
    bFree = freeR;
    bActive.reserve(n);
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
    int pos = jnLen++;
    jnIdx[pos] = i;
    jnVal[pos] = D[i];
  }

  inline void touchR(int r) {
    if (rstamp[r] == epoch) return;
    rstamp[r] = epoch;
    int pos = jrLen++;
    jrIdx[pos] = r;
    jrLoad[pos] = Rload[r];
    jrCnt[pos] = Rcnt[r];
  }

  inline void fwd(int cur) {
    int curDep = D[cur].Dep;
    int curDn = (int)D[cur].dn;
    int nx = (int)D[cur].nx;
    while (nx != NONE) {
      const StaticNode& SN = TW[nx];
      int arr = curDep + curDn;
      int v = (arr > SN.e ? arr : SN.e) + SN.s;
      Dyn& DN = D[nx];
      if (v == DN.Dep) return;
      touch(nx);
      DN.Dep = v;
      curDep = v;
      curDn = (int)DN.dn;
      nx = (int)DN.nx;
    }
  }

  inline void bwd(int cur) {
    int curL = D[cur].L;
    int pv = (int)D[cur].pv;
    while (pv != NONE) {
      Dyn& DP = D[pv];
      const StaticNode& SP = TW[pv];
      int candL = curL - (int)DP.dn - SP.s;
      int v = SP.l < candL ? SP.l : candL;
      if (v == DP.L) return;
      touch(pv);
      DP.L = v;
      curL = v;
      pv = (int)DP.pv;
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

  inline void insertAfterKnown(int c, int a, int ac, int cb) {
    int b = (int)D[a].nx, r = (int)D[a].rt;
    touch(a);
    touch(b);
    touch(c);
    touchR(r);
    if (Rcnt[r] == 0) {
      if (fpos[r] >= 0) {
        freeDel(r);
      } else {
        nextRouteId++;
        jf.push_back({2, r});
      }
      activeAdd(r);
      used++;
    }
    total += ac + cb - (int)D[a].dn;
    D[a].nx = (uint16_t)c;
    D[b].pv = (uint16_t)c;
    D[c].pv = (uint16_t)a;
    D[c].nx = (uint16_t)b;
    D[c].rt = (int16_t)r;
    D[c].dn = (uint16_t)cb;
    D[a].dn = (uint16_t)ac;
    const StaticNode& TC = TW[c];
    int arr = D[a].Dep + ac;
    D[c].Dep = (arr > TC.e ? arr : TC.e) + TC.s;
    int candL = D[b].L - cb - TC.s;
    D[c].L = TC.l < candL ? TC.l : candL;
    Rcnt[r]++;
    Rload[r] += TC.q;
    fwd(c);
    bwd(c);
  }

  inline void insertAfter(int c, int a) {
    int b = (int)D[a].nx;
    int ac = isCust(a) ? dist(a, c) : depotDist[c];
    int cb = isCust(b) ? dist(c, b) : depotDist[c];
    insertAfterKnown(c, a, ac, cb);
  }

  inline void remove(int c) {
    int a = (int)D[c].pv, b = (int)D[c].nx, r = (int)D[c].rt;
    touch(a);
    touch(b);
    touch(c);
    touchR(r);
    int ab;
    if (isCust(a)) {
      ab = isCust(b) ? dist(a, b) : depotDist[a];
    } else {
      ab = isCust(b) ? depotDist[b] : 0;
    }
    total += ab - (int)D[a].dn - (int)D[c].dn;
    D[a].nx = (uint16_t)b;
    D[b].pv = (uint16_t)a;
    D[a].dn = (uint16_t)ab;
    D[c].rt = -1;
    Rcnt[r]--;
    Rload[r] -= TW[c].q;
    if (Rcnt[r] == 0) {
      used--;
      activeDel(r);
      freeAdd(r);
    }
    fwd(a);
    bwd(b);
  }

  inline void begin() {
    if (++epoch == 0) {
      std::fill(stamp.begin(), stamp.end(), 0);
      std::fill(rstamp.begin(), rstamp.end(), 0);
      std::fill(ruined.begin(), ruined.end(), 0);
      epoch = 1;
    }
    jnLen = 0;
    jrLen = 0;
    jf.clear();
    ja.clear();
    oTotal = total;
    oUsed = used;
  }

  inline void commit() {
    const int nLen = jnLen;
    const int32_t* __restrict idx = jnIdx.data();
    uint8_t* __restrict dFlag = dirtyFlag.data();
    int32_t* __restrict dBuf = dirty.data();
    int dLen = dirtyLen;
    for (int k = 0; k < nLen; k++) {
      int i = idx[k];
      if (!dFlag[i]) {
        dFlag[i] = 1;
        dBuf[dLen++] = i;
      }
    }
    dirtyLen = dLen;

    const int rLen = jrLen;
    const int32_t* __restrict ridx = jrIdx.data();
    uint8_t* __restrict drFlag = dirtyRFlag.data();
    int32_t* __restrict drBuf = dirtyR.data();
    int drLen = dirtyRLen;
    for (int k = 0; k < rLen; k++) {
      int r = ridx[k];
      if (!drFlag[r]) {
        drFlag[r] = 1;
        drBuf[drLen++] = r;
      }
    }
    dirtyRLen = drLen;
  }

  inline void rollback() {
    const int nLen = jnLen;
    const int32_t* __restrict idx = jnIdx.data();
    const Dyn* __restrict val = jnVal.data();
    Dyn* __restrict dArr = D.data();
    for (int k = 0; k < nLen; k++) dArr[idx[k]] = val[k];

    const int rLen = jrLen;
    const int32_t* __restrict ridx = jrIdx.data();
    const int32_t* __restrict rld = jrLoad.data();
    const int32_t* __restrict rct = jrCnt.data();
    for (int k = 0; k < rLen; k++) {
      int r = ridx[k];
      Rload[r] = rld[k];
      Rcnt[r] = rct[k];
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
    for (int k = 0; k < dirtyLen; k++) {
      int i = dirty[k];
      bD[i] = D[i];
      dirtyFlag[i] = 0;
    }
    dirtyLen = 0;
    for (int k = 0; k < dirtyRLen; k++) {
      int r = dirtyR[k];
      bRload[r] = Rload[r];
      bRcnt[r] = Rcnt[r];
      dirtyRFlag[r] = 0;
    }
    dirtyRLen = 0;
    bFree = freeR;
    bActive = activeR;
    bNextRouteId = nextRouteId;
    bTotal = total;
    bUsed = used;
  }

  void restoreBest() {
    for (int k = 0; k < dirtyLen; k++) {
      int i = dirty[k];
      D[i] = bD[i];
      dirtyFlag[i] = 0;
    }
    dirtyLen = 0;
    for (int k = 0; k < dirtyRLen; k++) {
      int r = dirtyR[k];
      Rload[r] = bRload[r];
      Rcnt[r] = bRcnt[r];
      dirtyRFlag[r] = 0;
    }
    dirtyRLen = 0;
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

  // ---- Zero-Sqrt Fast Insertion ----
  template <bool CapTight>
  inline void considerGenericFast(int a, int qLim, int rload,
                                  int ce, int cl, int cs, int cx, int cy) {
    const Dyn A = D[a];
    const int b = (int)A.nx;
    const int Lb = D[b].L;
    if (A.Dep > cl || ce + cs > Lb) return;
    const int pack = CapTight ? ((qLim - rload < minQ) ? (qLim - rload - halfMinQ) : 0) : 0;
    const int acTwLim = (cl < Lb - cs ? cl : Lb - cs) - A.Dep;
    if (acTwLim < 0) return;
    const int64_t adx = (int64_t)cx - XY[a].x, ady = (int64_t)cy - XY[a].y;
    const int64_t sqAC = adx * adx + ady * ady;
    if (sqAC > (int64_t)acTwLim * acTwLim + acTwLim) return;

    const int cbTwMax = Lb - ce - cs;
    const int64_t bdx = (int64_t)cx - XY[b].x, bdy = (int64_t)cy - XY[b].y;
    const int64_t sqCB = bdx * bdx + bdy * bdy;
    if (sqCB > (int64_t)cbTwMax * cbTwMax + cbTwMax) return;

    const int ac = exactSqrt(sqAC);
    const int arr = A.Dep + ac;
    const int depC = (arr > ce ? arr : ce) + cs;
    const int twLim = Lb - depC;
    const int scLim = bestScore - 1 - ac + (int)A.dn - pack;
    const int cbLim = twLim < scLim ? twLim : scLim;
    if (cbLim < 0 || sqCB > (int64_t)cbLim * cbLim + cbLim) return;

    const int cb = exactSqrt(sqCB);
    if (blinkLeft-- == 0) {
      newBlink();
      return;
    }
    bestScore = ac + cb - (int)A.dn + pack;
    bestAfter = a;
    bestAc = ac;
    bestCb = cb;
  }

  template <bool CapTight, bool HasForbid>
  bool findInsertionImpl(int c, bool fastOnly, int forbidRoute) {
    bestScore = INF_SCORE;
    bestAfter = -1;

    const StaticNode TC = TW[c];
    const int ce = TC.e, cl = TC.l, cs = TC.s, qLim = Q - TC.q;
    const int cx = XY[c].x, cy = XY[c].y;
    const Dyn* __restrict dArr = D.data();
    const XY16* __restrict xyArr = XY.data();
    const int32_t* __restrict rldArr = Rload.data();

    // 1. Directed feasible predecessors u -> c (insert AFTER u)
    {
      const int pc = predCnt[c];
      const Nbr* __restrict pn = predNbr.data() + (size_t)c * Kd;
      for (int k = 0; k < pc; k++) {
        const int u = pn[k].id;
        const Dyn A = dArr[u];
        const int r = (int)A.rt;
        const int ac = pn[k].d;
        const int arr = A.Dep + ac;
        if (HasForbid) {
          if ((r < 0) | (r == forbidRoute) | (arr > cl)) continue;
        } else {
          if ((r < 0) | (arr > cl)) continue;
        }
        const int rload = rldArr[r];
        if (rload > qLim) continue;
        const int depC = (arr > ce ? arr : ce) + cs;
        const int b = (int)A.nx;
        const int twLim = dArr[b].L - depC;
        const int pack = CapTight ? ((qLim - rload < minQ) ? (qLim - rload - halfMinQ) : 0) : 0;
        const int scLim = bestScore - 1 - ac + (int)A.dn - pack;
        const int cbLim = twLim < scLim ? twLim : scLim;
        if (cbLim < 0) continue;
        const int64_t dx = (int64_t)cx - xyArr[b].x;
        const int64_t dy = (int64_t)cy - xyArr[b].y;
        const int64_t sq = dx * dx + dy * dy;
        if (sq > (int64_t)cbLim * cbLim + cbLim) continue;
        const int cb = exactSqrt(sq);
        if (blinkLeft-- == 0) {
          newBlink();
          continue;
        }
        bestScore = ac + cb - (int)A.dn + pack;
        bestAfter = u;
        bestAc = ac;
        bestCb = cb;
      }
    }

    // 2. Directed feasible successors c -> v (insert BEFORE v)
    {
      const int sc = succCnt[c];
      const Nbr* __restrict sn = succNbr.data() + (size_t)c * Kd;
      for (int k = 0; k < sc; k++) {
        const int v = sn[k].id;
        const Dyn B = dArr[v];
        const int r = (int)B.rt;
        const int cb = sn[k].d;
        const int maxArrB = B.L - cs - cb;
        if (HasForbid) {
          if ((r < 0) | (r == forbidRoute) | (ce > maxArrB)) continue;
        } else {
          if ((r < 0) | (ce > maxArrB)) continue;
        }
        const int rload = rldArr[r];
        if (rload > qLim) continue;
        const int a = (int)B.pv;
        const Dyn A = dArr[a];
        const int maxStart = cl < maxArrB ? cl : maxArrB;
        const int twLim = maxStart - A.Dep;
        const int pack = CapTight ? ((qLim - rload < minQ) ? (qLim - rload - halfMinQ) : 0) : 0;
        const int scLim = bestScore - 1 - cb + (int)A.dn - pack;
        const int acLim = twLim < scLim ? twLim : scLim;
        if (acLim < 0) continue;
        const int64_t dx = (int64_t)cx - xyArr[a].x;
        const int64_t dy = (int64_t)cy - xyArr[a].y;
        const int64_t sq = dx * dx + dy * dy;
        if (sq > (int64_t)acLim * acLim + acLim) continue;
        const int ac = exactSqrt(sq);
        if (blinkLeft-- == 0) {
          newBlink();
          continue;
        }
        bestScore = ac + cb - (int)A.dn + pack;
        bestAfter = a;
        bestAc = ac;
        bestCb = cb;
      }
    }

    if (bestAfter >= 0 || fastOnly) return bestAfter >= 0;

    // 3. Fallback to spatio-temporal neighbor list
    {
      const Nbr* __restrict nb = nbr.data() + (size_t)c * K;
      const int lim = fleetMode ? K : std::min(P.gran, K);
      for (int k = 1; k < lim; k++) {
        const int u = nb[k].id;
        const Dyn U = dArr[u];
        const int r = (int)U.rt;
        if (HasForbid) {
          if ((r < 0) | (r == forbidRoute)) continue;
        } else {
          if (r < 0) continue;
        }
        const int rload = rldArr[r];
        if (rload > qLim) continue;
        const int d = nb[k].d;
        const int pack = CapTight ? ((qLim - rload < minQ) ? (qLim - rload - halfMinQ) : 0) : 0;

        // Consider BEFORE u (cb = d)
        {
          const int maxArrB = U.L - cs - d;
          if (ce <= maxArrB) {
            const int a = (int)U.pv;
            const Dyn A = dArr[a];
            const int maxStart = cl < maxArrB ? cl : maxArrB;
            const int twLim = maxStart - A.Dep;
            const int scLim = bestScore - 1 - d + (int)A.dn - pack;
            const int acLim = twLim < scLim ? twLim : scLim;
            if (acLim >= 0) {
              const int64_t dx = (int64_t)cx - xyArr[a].x;
              const int64_t dy = (int64_t)cy - xyArr[a].y;
              const int64_t sq = dx * dx + dy * dy;
              if (sq <= (int64_t)acLim * acLim + acLim) {
                const int ac = exactSqrt(sq);
                if (blinkLeft-- == 0) {
                  newBlink();
                } else {
                  bestScore = ac + d - (int)A.dn + pack;
                  bestAfter = a;
                  bestAc = ac;
                  bestCb = d;
                }
              }
            }
          }
        }
        // Consider AFTER u (ac = d)
        {
          const int arr = U.Dep + d;
          if (arr <= cl) {
            const int depC = (arr > ce ? arr : ce) + cs;
            const int b = (int)U.nx;
            const int twLim = dArr[b].L - depC;
            const int scLim = bestScore - 1 - d + (int)U.dn - pack;
            const int cbLim = twLim < scLim ? twLim : scLim;
            if (cbLim >= 0) {
              const int64_t dx = (int64_t)cx - xyArr[b].x;
              const int64_t dy = (int64_t)cy - xyArr[b].y;
              const int64_t sq = dx * dx + dy * dy;
              if (sq <= (int64_t)cbLim * cbLim + cbLim) {
                const int cb = exactSqrt(sq);
                if (blinkLeft-- == 0) {
                  newBlink();
                } else {
                  bestScore = d + cb - (int)U.dn + pack;
                  bestAfter = u;
                  bestAc = d;
                  bestCb = cb;
                }
              }
            }
          }
        }
      }
    }
    if (bestAfter >= 0) return true;

    if (used < maxRoutes) {
      bestAfter = S(peekFreeRoute());
      bestAc = depotDist[c];
      bestCb = depotDist[c];
      return true;
    }

    // 4. Compact O(used) active-route scan when uninserted (with Dep monotonicity break!)
    bool doScan = fleetMode ? (absent.size() <= 16 || rng.real() < 0.15)
                            : (rng.real() < 0.08);
    if (doScan) {
      for (int r : activeR) {
        if (HasForbid && r == forbidRoute) continue;
        const int rload = rldArr[r];
        if (rload > qLim) continue;
        const int tr = T(r);
        for (int a = S(r); a != tr; a = (int)dArr[a].nx) {
          if (dArr[a].Dep > cl) break;
          considerGenericFast<CapTight>(a, qLim, rload, ce, cl, cs, cx, cy);
        }
      }
    }
    return bestAfter >= 0;
  }

  inline bool findInsertion(int c, bool fastOnly = false, int forbidRoute = -1) {
    if (!capTight) {
      if (forbidRoute < 0)
        return findInsertionImpl<false, false>(c, fastOnly, -1);
      else
        return findInsertionImpl<false, true>(c, fastOnly, forbidRoute);
    } else {
      if (forbidRoute < 0)
        return findInsertionImpl<true, false>(c, fastOnly, -1);
      else
        return findInsertionImpl<true, true>(c, fastOnly, forbidRoute);
    }
  }

  // ---- Local Search Operators ----
  inline int prefLoad(int a) const {
    int w = 0;
    while (isCust(a)) {
      w += TW[a].q;
      a = (int)D[a].pv;
    }
    return w;
  }

  // 2-opt* creating arc (a, d); accepts route merge even if delta >= 0!
  bool try2optStar(int a, int d, int adKnown = -1) {
    const Dyn A = D[a], DD = D[d];
    const int r1 = (int)A.rt, r2 = (int)DD.rt;
    if (r1 == r2 || r1 < 0 || r2 < 0) return false;
    const int b = (int)A.nx, c = (int)DD.pv;
    const int t1 = T(r1), t2 = T(r2);
    const bool e1 = (b == t1);
    const bool dropR2 = (e1 && c == S(r2));
    if (a == S(r1) && c == S(r2)) return false;

    const int ad = adKnown >= 0 ? adKnown : dist(a, d);
    if (A.Dep + ad > DD.L) return false;

    int cb = 0;
    int delta;
    if (!dropR2) {
      const Dyn C = D[c];
      const int dnSum = (int)A.dn + (int)C.dn;
      const int twLim = D[b].L - C.Dep;
      const int dlLim = dnSum - ad - 1;
      const int cbLim = twLim < dlLim ? twLim : dlLim;
      if (cbLim < 0) return false;
      const int64_t sqCB = sqdist(c, b);
      if (sqCB > (int64_t)cbLim * cbLim + cbLim) return false;
      // Check capacity before paying for sqrt!
      const int p1 = prefLoad(a), p2 = prefLoad(c);
      const int s1 = Rload[r1] - p1, s2 = Rload[r2] - p2;
      if (p1 + s2 > Q || p2 + s1 > Q) return false;
      cb = exactSqrt(sqCB);
      delta = ad + cb - dnSum;

      const int l1 = (int)D[t1].pv, l2 = (int)D[t2].pv;
      touch(a);
      touch(c);
      touch(t1);
      touch(t2);
      touchR(r1);
      touchR(r2);
      int m1 = 0, m2 = 0;
      for (int v = d; v != t2; v = (int)D[v].nx) {
        touch(v);
        D[v].rt = (int16_t)r1;
        m2++;
      }
      if (!e1) {
        for (int v = b; v != t1; v = (int)D[v].nx) {
          touch(v);
          D[v].rt = (int16_t)r2;
          m1++;
        }
      }
      D[a].nx = (uint16_t)d;
      D[d].pv = (uint16_t)a;
      D[a].dn = (uint16_t)ad;
      D[l2].nx = (uint16_t)t1;
      D[t1].pv = (uint16_t)l2;
      if (!e1) {
        D[c].nx = (uint16_t)b;
        D[b].pv = (uint16_t)c;
        D[c].dn = (uint16_t)cb;
        D[l1].nx = (uint16_t)t2;
        D[t2].pv = (uint16_t)l1;
      } else {
        D[c].nx = (uint16_t)t2;
        D[t2].pv = (uint16_t)c;
        D[c].dn = (uint16_t)cb;
      }
      total += delta;
      Rcnt[r1] += m2 - m1;
      Rload[r1] = p1 + s2;
      Rcnt[r2] += m1 - m2;
      Rload[r2] = p2 + s1;

      fwd(a);
      int t1Arr = D[l2].Dep + (int)D[l2].dn;
      int t1Dep = t1Arr > e0 ? t1Arr : e0;
      if (D[t1].Dep != t1Dep) {
        touch(t1);
        D[t1].Dep = t1Dep;
      }
      fwd(c);
      int last2 = (int)D[t2].pv;
      int t2Arr = D[last2].Dep + (int)D[last2].dn;
      int t2Dep = t2Arr > e0 ? t2Arr : e0;
      if (D[t2].Dep != t2Dep) {
        touch(t2);
        D[t2].Dep = t2Dep;
      }
      bwd(d);
      bwd(e1 ? t2 : b);

      if (Rcnt[r2] == 0) {
        used--;
        activeDel(r2);
        freeAdd(r2);
      }
      return true;
    }

    // Route-merge case: e1 && c == S(r2), dropR2 == true, cb == 0
    if (Rload[r1] + Rload[r2] > Q) return false;
    delta = ad - (int)A.dn - (int)D[c].dn;
    const int l2 = (int)D[t2].pv;
    touch(a);
    touch(c);
    touch(t1);
    touch(t2);
    touchR(r1);
    touchR(r2);
    int m2 = 0;
    for (int v = d; v != t2; v = (int)D[v].nx) {
      touch(v);
      D[v].rt = (int16_t)r1;
      m2++;
    }
    D[a].nx = (uint16_t)d;
    D[d].pv = (uint16_t)a;
    D[a].dn = (uint16_t)ad;
    D[l2].nx = (uint16_t)t1;
    D[t1].pv = (uint16_t)l2;
    D[c].nx = (uint16_t)t2;
    D[t2].pv = (uint16_t)c;
    D[c].dn = 0;

    total += delta;
    Rcnt[r1] += m2;
    Rload[r1] += Rload[r2];
    Rcnt[r2] = 0;
    Rload[r2] = 0;

    fwd(a);
    int t1Arr = D[l2].Dep + (int)D[l2].dn;
    int t1Dep = t1Arr > e0 ? t1Arr : e0;
    if (D[t1].Dep != t1Dep) {
      touch(t1);
      D[t1].Dep = t1Dep;
    }
    if (D[t2].Dep != e0) {
      touch(t2);
      D[t2].Dep = e0;
    }
    bwd(d);
    bwd(t2);

    used--;
    activeDel(r2);
    freeAdd(r2);
    return true;
  }

  // Inter-route Or-opt 1..P.seg; accepts route-eliminating moves even if delta >= 0!
  bool tryMove(int u, int w, int wuKnown = -1) {
    const Dyn W = D[w], U = D[u];
    const int r = (int)W.rt, ru = (int)U.rt;
    if (r < 0 || ru < 0 || r == ru) return false;
    int load = Rload[r];
    if (load + TW[u].q > Q) return false;

    const int wu = wuKnown >= 0 ? wuKnown : dist(w, u);
    const StaticNode TU = TW[u];
    const int arr0 = W.Dep + wu;
    if (arr0 > TU.l) return false;
    int t = arr0 > TU.e ? arr0 : TU.e;

    const int x = (int)W.nx, p = (int)U.pv;
    const int Lx = D[x].L;
    const int dnW = (int)W.dn, dnP = (int)D[p].dn;
    const int ruCnt = Rcnt[ru];
    const int px = XY[p].x, py = XY[p].y;
    const int xx = XY[x].x, xy = XY[x].y;

    int v = u;
    int bestLen = 0, bestDelta = 0;
    for (int len = 1; len <= P.seg && isCust(v); len++) {
      const StaticNode TV = TW[v];
      load += TV.q;
      if (load > Q) break;
      const int depV = t + TV.s;
      const int vxTwLim = Lx - depV;
      if (vxTwLim < 0) break;  // depV is monotonically non-decreasing along segment

      const Dyn V = D[v];
      const int nv = (int)V.nx;
      const int dnV = (int)V.dn;
      const bool drops = (len == ruCnt);
      const int dnAll = dnP + dnV + dnW;

      int vxLim = vxTwLim;
      if (!drops) {
        const int dlLim = bestDelta - 1 - wu + dnAll;
        if (dlLim < vxLim) vxLim = dlLim;
      }
      if (vxLim >= 0) {
        const int64_t vdx = (int64_t)XY[v].x - xx, vdy = (int64_t)XY[v].y - xy;
        const int64_t sqVX = vdx * vdx + vdy * vdy;
        if (sqVX <= (int64_t)vxLim * vxLim + vxLim) {
          const int vx = exactSqrt(sqVX);
          if (drops) {
            const int64_t pdx = (int64_t)px - XY[nv].x, pdy = (int64_t)py - XY[nv].y;
            const int pnv = exactSqrt(pdx * pdx + pdy * pdy);
            bestDelta = pnv - dnAll + wu + vx;
            bestLen = len;
          } else {
            const int pnvLim = bestDelta - 1 - wu - vx + dnAll;
            if (pnvLim >= 0) {
              const int64_t pdx = (int64_t)px - XY[nv].x, pdy = (int64_t)py - XY[nv].y;
              const int64_t sqPNV = pdx * pdx + pdy * pdy;
              if (sqPNV <= (int64_t)pnvLim * pnvLim + pnvLim) {
                const int pnv = exactSqrt(sqPNV);
                bestDelta = pnv - dnAll + wu + vx;
                bestLen = len;
              }
            }
          }
        }
      }
      if (!isCust(nv)) break;
      const int nextArr = depV + dnV;
      if (nextArr > TW[nv].l) break;
      t = nextArr > TW[nv].e ? nextArr : TW[nv].e;
      v = nv;
    }
    if (!bestLen) return false;
    int seg[8];
    for (int i = 0, z = u; i < bestLen; i++, z = (int)D[z].nx) seg[i] = z;
    for (int i = 0; i < bestLen; i++) remove(seg[i]);
    int after = w;
    for (int i = 0; i < bestLen; i++) {
      insertAfter(seg[i], after);
      after = seg[i];
    }
    return true;
  }

  // Zero-sqrt fast inter-route 1-1 swap
  bool trySwap11(int u, int v) {
    const Dyn U = D[u], V = D[v];
    const int r1 = (int)U.rt, r2 = (int)V.rt;
    if (r1 < 0 || r2 < 0 || r1 == r2) return false;
    const StaticNode TU = TW[u], TV = TW[v];
    if (Rload[r1] - TU.q + TV.q > Q || Rload[r2] - TV.q + TU.q > Q) return false;

    const int pu = (int)U.pv, nu = (int)U.nx;
    const int pv = (int)V.pv, nv = (int)V.nx;
    const Dyn PU = D[pu], PV = D[pv];
    const int Lnu = D[nu].L, Lnv = D[nv].L;
    if (TV.e + TV.s > Lnu || TU.e + TU.s > Lnv) return false;

    const int d1Tw = (TV.l < Lnu - TV.s ? TV.l : Lnu - TV.s) - PU.Dep;
    const int d3Tw = (TU.l < Lnv - TU.s ? TU.l : Lnv - TU.s) - PV.Dep;
    if ((d1Tw | d3Tw) < 0) return false;

    const int base = (int)PU.dn + (int)U.dn + (int)PV.dn + (int)V.dn;
    const int d2TwMax = Lnu - TV.e - TV.s;
    const int d4TwMax = Lnv - TU.e - TU.s;

    const int vx = XY[v].x, vy = XY[v].y, ux = XY[u].x, uy = XY[u].y;
    const int dx1 = XY[pu].x - vx, dy1 = XY[pu].y - vy;
    const int lb1 = distLB_dxy(dx1, dy1);
    if (lb1 > d1Tw || lb1 >= base) return false;

    const int dx2 = vx - XY[nu].x, dy2 = vy - XY[nu].y;
    const int lb2 = distLB_dxy(dx2, dy2);
    if (lb2 > d2TwMax || lb1 + lb2 >= base) return false;

    const int dx3 = XY[pv].x - ux, dy3 = XY[pv].y - uy;
    const int lb3 = distLB_dxy(dx3, dy3);
    if (lb3 > d3Tw || lb1 + lb2 + lb3 >= base) return false;

    const int dx4 = ux - XY[nv].x, dy4 = uy - XY[nv].y;
    const int lb4 = distLB_dxy(dx4, dy4);
    if (lb4 > d4TwMax || lb1 + lb2 + lb3 + lb4 >= base) return false;

    const int d1Lim = d1Tw < (base - 1 - lb2 - lb3 - lb4) ? d1Tw : (base - 1 - lb2 - lb3 - lb4);
    const int64_t sq1 = (int64_t)dx1 * dx1 + (int64_t)dy1 * dy1;
    if (d1Lim < 0 || sq1 > (int64_t)d1Lim * d1Lim + d1Lim) return false;
    const int d1 = exactSqrt(sq1);

    const int arrV = PU.Dep + d1;
    const int tv = arrV > TV.e ? arrV : TV.e;
    const int d2Tw = Lnu - tv - TV.s;
    const int d2Lim = d2Tw < (base - 1 - d1 - lb3 - lb4) ? d2Tw : (base - 1 - d1 - lb3 - lb4);
    if (d2Lim < 0) return false;
    const int64_t sq2 = (int64_t)dx2 * dx2 + (int64_t)dy2 * dy2;
    if (sq2 > (int64_t)d2Lim * d2Lim + d2Lim) return false;
    const int d2 = exactSqrt(sq2);

    const int rem = base - 1 - d1 - d2;
    const int d3Lim = d3Tw < (rem - lb4) ? d3Tw : (rem - lb4);
    if (d3Lim < 0) return false;
    const int64_t sq3 = (int64_t)dx3 * dx3 + (int64_t)dy3 * dy3;
    if (sq3 > (int64_t)d3Lim * d3Lim + d3Lim) return false;
    const int d3 = exactSqrt(sq3);

    const int arrU = PV.Dep + d3;
    const int tu = arrU > TU.e ? arrU : TU.e;
    const int d4Tw = Lnv - tu - TU.s;
    const int d4Lim = d4Tw < (rem - d3) ? d4Tw : (rem - d3);
    if (d4Lim < 0) return false;
    const int64_t sq4 = (int64_t)dx4 * dx4 + (int64_t)dy4 * dy4;
    if (sq4 > (int64_t)d4Lim * d4Lim + d4Lim) return false;
    const int d4 = exactSqrt(sq4);

    remove(u);
    remove(v);
    insertAfterKnown(v, pu, d1, d2);
    insertAfterKnown(u, pv, d3, d4);
    return true;
  }

  // Inter-route CROSS-exchange (1..2 x 1..2) reusing precomputed distances
  bool tryCross(int u, int v, int uvKnown = -1) {
    if (!isCust(v)) return false;
    const Dyn U = D[u], V = D[v];
    const int r1 = (int)U.rt, r2 = (int)V.rt;
    if (r1 < 0 || r2 < 0 || r1 == r2) return false;
    const int x = (int)U.nx;
    if (!isCust(x)) return false;
    const int pv = (int)V.pv;
    const int uv = uvKnown >= 0 ? uvKnown : dist(u, v);

    // Quick TW check on u -> v before computing pvx!
    const int arrV = U.Dep + uv;
    if (arrV > TW[v].l) return false;

    const int dnU = (int)U.dn, dnPv = (int)D[pv].dn;
    const int pvxCut = (dnU > dnPv ? dnU : dnPv) + dnU + dnPv - uv - 1;
    const int pvxTw = TW[x].l - D[pv].Dep;
    const int pvxLim = pvxCut < pvxTw ? pvxCut : pvxTw;
    if (pvxLim < 0) return false;
    const int64_t sqPvx = sqdist(pv, x);
    if (sqPvx > (int64_t)pvxLim * pvxLim + pvxLim) return false;
    const int pvx = exactSqrt(sqPvx);

    int A[2], B[2], na = 0, nb = 0;
    for (int z = x; na < 2 && isCust(z); z = (int)D[z].nx) A[na++] = z;
    for (int z = v; nb < 2 && isCust(z); z = (int)D[z].nx) B[nb++] = z;

    // Precompute departure time after B[0..j-1] starting from u, and A[0..i-1] from pv
    int depB[2];
    depB[0] = (arrV > TW[B[0]].e ? arrV : TW[B[0]].e) + TW[B[0]].s;
    if (nb == 2) {
      int a1 = depB[0] + (int)D[B[0]].dn;
      if (a1 > TW[B[1]].l) nb = 1;
      else depB[1] = (a1 > TW[B[1]].e ? a1 : TW[B[1]].e) + TW[B[1]].s;
    }
    int depA[2];
    int arrX = D[pv].Dep + pvx;
    depA[0] = (arrX > TW[A[0]].e ? arrX : TW[A[0]].e) + TW[A[0]].s;
    if (na == 2) {
      int a1 = depA[0] + (int)D[A[0]].dn;
      if (a1 > TW[A[1]].l) na = 1;
      else depA[1] = (a1 > TW[A[1]].e ? a1 : TW[A[1]].e) + TW[A[1]].s;
    }
    if (na == 1 && nb == 1) return false;

    const int rl1 = Rload[r1], rl2 = Rload[r2];
    int best = 0, bi = 0, bj = 0, qa = 0;
    for (int i = 1; i <= na; i++) {
      const int al = A[i - 1], an = (int)D[al].nx;
      const int dnAl = (int)D[al].dn, Lan = D[an].L;
      qa += TW[al].q;
      int qb = 0;
      for (int j = 1; j <= nb; j++) {
        const int bl = B[j - 1], bn = (int)D[bl].nx;
        qb += TW[bl].q;
        if (i == 1 && j == 1) continue;
        // Check capacity FIRST (zero sqrt!)
        if (rl1 - qa + qb > Q || rl2 - qb + qa > Q) continue;
        const int dBlAnTw = Lan - depB[j - 1];
        const int dAlBnTw = D[bn].L - depA[i - 1];
        if ((dBlAnTw | dAlBnTw) < 0) continue;

        const int dnSum = dnU + dnAl + dnPv + (int)D[bl].dn;
        const int remLim = best - 1 - uv - pvx + dnSum;
        if (remLim < 0) continue;

        const int dx1 = XY[bl].x - XY[an].x, dy1 = XY[bl].y - XY[an].y;
        const int lb1 = distLB_dxy(dx1, dy1);
        if (lb1 > dBlAnTw || lb1 > remLim) continue;
        const int dx2 = XY[al].x - XY[bn].x, dy2 = XY[al].y - XY[bn].y;
        const int lb2 = distLB_dxy(dx2, dy2);
        if (lb2 > dAlBnTw || lb1 + lb2 > remLim) continue;

        const int lim1 = dBlAnTw < (remLim - lb2) ? dBlAnTw : (remLim - lb2);
        const int64_t sq1 = (int64_t)dx1 * dx1 + (int64_t)dy1 * dy1;
        if (lim1 < 0 || sq1 > (int64_t)lim1 * lim1 + lim1) continue;
        const int dBlAn = exactSqrt(sq1);

        const int lim2 = dAlBnTw < (remLim - dBlAn) ? dAlBnTw : (remLim - dBlAn);
        const int64_t sq2 = (int64_t)dx2 * dx2 + (int64_t)dy2 * dy2;
        if (lim2 < 0 || sq2 > (int64_t)lim2 * lim2 + lim2) continue;
        const int dAlBn = exactSqrt(sq2);

        best = uv + dBlAn + pvx + dAlBn - dnSum;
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
    const Dyn A = D[a], C = D[c];
    const int r = (int)A.rt;
    if (r < 0 || (int)C.rt != r || a == c) return false;
    const int b = (int)A.nx;
    if (!isCust(b) || b == c) return false;
    const int d = (int)C.nx;
    const int ac = acKnown >= 0 ? acKnown : dist(a, c);
    const int arrC = A.Dep + ac;
    if (arrC > TW[c].l) return false;

    const int dnSum = (int)A.dn + (int)C.dn;
    const int bdLim = dnSum - ac - 1;
    if (bdLim < 0) return false;
    const int64_t sqBD = sqdist(b, d);
    if (sqBD > (int64_t)bdLim * bdLim + bdLim) return false;

    int seg[28];
    int len = 0;
    for (int z = b; isCust(z) && len < 26; z = (int)D[z].nx) {
      seg[len++] = z;
      if (z == c) break;
    }
    if (len < 2 || seg[len - 1] != c) return false;

    int t = arrC > TW[c].e ? arrC : TW[c].e;
    for (int k = len - 1; k >= 1; k--) {
      const int u = seg[k], v = seg[k - 1];
      const int arr = t + TW[u].s + (int)D[v].dn;
      if (arr > TW[v].l) return false;
      t = arr > TW[v].e ? arr : TW[v].e;
    }
    const int bdTwLim = D[d].L - t - TW[b].s;
    if (bdTwLim < 0 || sqBD > (int64_t)bdTwLim * bdTwLim + bdTwLim) return false;
    const int bd = exactSqrt(sqBD);
    const int delta = ac + bd - dnSum;

    uint16_t oldDn[28];
    for (int k = 0; k < len - 1; k++) oldDn[k] = D[seg[k]].dn;
    touch(a);
    touch(d);
    for (int k = 0; k < len; k++) touch(seg[k]);

    D[a].nx = (uint16_t)c;
    D[a].dn = (uint16_t)ac;
    D[c].pv = (uint16_t)a;
    for (int k = len - 1; k >= 1; k--) {
      int u = seg[k], v = seg[k - 1];
      D[u].nx = (uint16_t)v;
      D[v].pv = (uint16_t)u;
      D[u].dn = oldDn[k - 1];
    }
    D[b].nx = (uint16_t)d;
    D[b].dn = (uint16_t)bd;
    D[d].pv = (uint16_t)b;
    total += delta;

    int curDep = D[a].Dep, prevDn = ac;
    for (int k = len - 1; k >= 0; k--) {
      int u = seg[k];
      int arr = curDep + prevDn;
      curDep = (arr > TW[u].e ? arr : TW[u].e) + TW[u].s;
      D[u].Dep = curDep;
      prevDn = (int)D[u].dn;
    }
    fwd(b);
    int curL = D[d].L;
    for (int k = 0; k < len; k++) {
      int u = seg[k];
      int candL = curL - (int)D[u].dn - TW[u].s;
      curL = TW[u].l < candL ? TW[u].l : candL;
      D[u].L = curL;
    }
    bwd(c);
    return true;
  }

  // Exact intra-route 1-relocate with zero-sqrt pruning and distance reuse
  bool tryIntraReloc(int u, int w, int wuKnown = -1) {
    const Dyn U = D[u], W = D[w];
    const int r = (int)U.rt;
    if (r < 0 || (int)W.rt != r || w == u || (int)U.pv == w) return false;
    const int p = (int)U.pv, x = (int)U.nx, y = (int)W.nx;
    const int wu = wuKnown >= 0 ? wuKnown : dist(w, u);
    const int base = (int)D[p].dn + (int)U.dn + (int)W.dn - wu - 1;
    if (base < 0) return false;

    const int dx1 = XY[p].x - XY[x].x, dy1 = XY[p].y - XY[x].y;
    const int lb1 = distLB_dxy(dx1, dy1);
    if (lb1 > base) return false;
    const int dx2 = XY[u].x - XY[y].x, dy2 = XY[u].y - XY[y].y;
    const int lb2 = distLB_dxy(dx2, dy2);
    if (lb1 + lb2 > base) return false;

    const int lim1 = base - lb2;
    const int64_t sqPX = (int64_t)dx1 * dx1 + (int64_t)dy1 * dy1;
    if (sqPX > (int64_t)lim1 * lim1 + lim1) return false;
    const int px = exactSqrt(sqPX);

    const int lim2 = base - px;
    if (lim2 < 0) return false;
    const int64_t sqUY = (int64_t)dx2 * dx2 + (int64_t)dy2 * dy2;
    if (sqUY > (int64_t)lim2 * lim2 + lim2) return false;
    const int uy = exactSqrt(sqUY);

    bool uBeforeW = false, found = false;
    int z = x;
    for (int step = 0; step < 32 && z != NONE; step++, z = (int)D[z].nx) {
      if (z == w) {
        uBeforeW = true;
        found = true;
        break;
      }
    }
    if (!found) {
      z = p;
      for (int step = 0; step < 32 && z != NONE; step++, z = (int)D[z].pv) {
        if (z == w) {
          uBeforeW = false;
          found = true;
          break;
        }
      }
    }
    if (!found) return false;

    if (!uBeforeW) {
      int arr = W.Dep + wu;
      if (arr > TW[u].l) return false;
      int dep = (arr > TW[u].e ? arr : TW[u].e) + TW[u].s;
      int dq = uy;
      for (int q = y; q != u; q = (int)D[q].nx) {
        arr = dep + dq;
        if (arr > TW[q].l) return false;
        dep = (arr > TW[q].e ? arr : TW[q].e) + TW[q].s;
        dq = (int)D[q].dn;
      }
      // prev is p, edge to x has length px!
      if (dep + px > D[x].L) return false;
    } else {
      int arr = D[p].Dep + px;
      if (arr > TW[x].l) return false;
      int dep = (arr > TW[x].e ? arr : TW[x].e) + TW[x].s;
      for (int q = x; q != w;) {
        int nq = (int)D[q].nx;
        arr = dep + (int)D[q].dn;
        if (arr > TW[nq].l) return false;
        dep = (arr > TW[nq].e ? arr : TW[nq].e) + TW[nq].s;
        q = nq;
      }
      arr = dep + wu;
      if (arr > TW[u].l) return false;
      dep = (arr > TW[u].e ? arr : TW[u].e) + TW[u].s;
      if (dep + uy > D[y].L) return false;
    }
    remove(u);
    insertAfterKnown(u, w, wu, uy);
    return true;
  }

  // Lean inline LS inside SA (hoisted u state + combined inter-route TW filter)
  void leanLocalSearch(const vector<int>& who, int lim) {
    for (int u : who) {
      int ru = (int)D[u].rt;
      if (ru < 0) continue;
      const int uDep = D[u].Dep;
      const int sc = std::min(lim, succCnt[u]);
      const Nbr* __restrict sn = succNbr.data() + (size_t)u * Kd;
      for (int k = 0; k < sc; k++) {
        const int v = sn[k].id, d = sn[k].d;
        const int rv = (int)D[v].rt;
        if (rv < 0) continue;
        if (uDep + d > TW[v].l) continue;  // prunes ALL 4 ops (intra2opt, 2opt*, move, cross)!
        if (rv == ru) {
          if (tryIntra2opt(u, v, d)) break;
          continue;
        }
        if (try2optStar(u, v, d) || tryMove(v, u, d)) break;
        if (k < 4 && tryCross(u, v, d)) break;
      }
      ru = (int)D[u].rt;
      if (ru < 0) continue;
      const int nl = std::min(5, K);
      const Nbr* __restrict nb = nbr.data() + (size_t)u * K;
      for (int k = 1; k < nl; k++) {
        const int v = nb[k].id;
        const int rv = (int)D[v].rt;
        if (rv < 0 || rv == ru) continue;
        if (trySwap11(u, v)) break;
      }
    }
  }

  // Thorough node polish for active-queue VND
  bool polishNodeFull(int u, int lim) {
    if (D[u].rt < 0) return false;
    bool improved = false;

    {
      const int sc = std::min(lim, succCnt[u]);
      const Nbr* __restrict sn = succNbr.data() + (size_t)u * Kd;
      for (int k = 0; k < sc; k++) {
        const int v = sn[k].id, d = sn[k].d;
        const int ru = (int)D[u].rt, rv = (int)D[v].rt;
        if (rv < 0) continue;
        if (rv == ru) {
          if (tryIntra2opt(u, v, d) || tryIntraReloc(v, u, d)) {
            improved = true;
            if (D[u].rt < 0) return true;
          }
          continue;
        }
        if (D[u].Dep + d > TW[v].l) continue;
        if (try2optStar(u, v, d) || tryMove(v, u, d) || tryCross(u, v, d)) {
          improved = true;
          if (D[u].rt < 0) return true;
        }
      }
    }

    {
      const int uL = TW[u].l;
      const int pc = std::min(lim, predCnt[u]);
      const Nbr* __restrict pn = predNbr.data() + (size_t)u * Kd;
      for (int k = 0; k < pc; k++) {
        const int w = pn[k].id, d = pn[k].d;
        const int ru = (int)D[u].rt, rw = (int)D[w].rt;
        if (rw < 0) continue;
        if (rw == ru) {
          if (tryIntraReloc(u, w, d)) {
            improved = true;
            if (D[u].rt < 0) return true;
          }
          continue;
        }
        if (D[w].Dep + d > uL) continue;
        if (try2optStar(w, u, d) || tryMove(u, w, d)) {
          improved = true;
          if (D[u].rt < 0) return true;
        }
      }
    }

    {
      const int nl = std::min(lim, K);
      const Nbr* __restrict nb = nbr.data() + (size_t)u * K;
      for (int k = 1; k < nl; k++) {
        const int v = nb[k].id;
        const int ru = (int)D[u].rt, rv = (int)D[v].rt;
        if (rv < 0 || rv == ru) continue;
        if (trySwap11(u, v)) {
          improved = true;
          if (D[u].rt < 0) return true;
        }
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
      int pu = (int)D[u].pv, nu = (int)D[u].nx;
      if (isCust(pu) && !inVndQ[pu]) inVndQ[pu] = 1, vndQ.push_back(pu);
      if (isCust(nu) && !inVndQ[nu]) inVndQ[nu] = 1, vndQ.push_back(nu);
      int kmax = std::min(6, K);
      const Nbr* nb = nbr.data() + (size_t)u * K;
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
      if (!Rcnt[r1]) continue;
      int last1 = (int)D[T(r1)].pv;
      if (!isCust(last1)) continue;
      int sc = succCnt[last1];
      const Nbr* sn = succNbr.data() + (size_t)last1 * Kd;
      for (int k = 0; k < sc; k++) {
        int d = sn[k].id, r2 = (int)D[d].rt;
        if (r2 < 0 || r2 == r1 || (int)D[d].pv != S(r2)) continue;
        if (Rload[r1] + Rload[r2] <= Q && try2optStar(last1, d, sn[k].d)) break;
      }
    }
    commit();
  }

  // ---- Zero-Allocation Recreate ----
  static inline void sortPackedKeys(uint64_t* a, int m) {
    if (m <= 32) {
      for (int i = 1; i < m; i++) {
        uint64_t key = a[i];
        int j = i - 1;
        while (j >= 0 && a[j] > key) {
          a[j + 1] = a[j];
          j--;
        }
        a[j + 1] = key;
      }
    } else {
      std::sort(a, a + m);
    }
  }

  void recreate() {
    order.swap(absent);
    absent.clear();
    double tot = P.wr + P.wq + P.wfar + P.wclose + P.we + P.wl + P.ww;
    double u = rng.real() * tot;
    int mode = 0;
    double acc = P.wr;
    const double w[] = {P.wq, P.wfar, P.wclose, P.we, P.wl, P.ww};
    while (u >= acc && mode < 6) acc += w[mode++];
    const int m = (int)order.size();
    int* __restrict ord = order.data();
    for (int i = m - 1; i > 0; i--) std::swap(ord[i], ord[rng.below(i + 1)]);

    if (m > 1) {
      uint64_t* __restrict sk = sortKeys.data();
      bool doSort = false;
      if (absW && rng.real() < 0.30) {
        const uint32_t* __restrict aw = absW->data();
        for (int i = 0; i < m; i++) {
          int c = ord[i];
          sk[i] = ((uint64_t)(UINT32_MAX - aw[c]) << 32) | ((uint64_t)(uint32_t)i << 16) | (uint32_t)c;
        }
        doSort = true;
      } else if (capTight && rng.real() < 0.30) {
        for (int i = 0; i < m; i++) {
          int c = ord[i];
          sk[i] = ((uint64_t)(UINT32_MAX - (uint32_t)(TW[c].q ^ 0x80000000u)) << 32) |
                  ((uint64_t)(uint32_t)i << 16) | (uint32_t)c;
        }
        doSort = true;
      } else if (mode) {
        switch (mode) {
          case 1:
            for (int i = 0; i < m; i++) {
              int c = ord[i];
              sk[i] = ((uint64_t)(UINT32_MAX - (uint32_t)(TW[c].q ^ 0x80000000u)) << 32) |
                      ((uint64_t)(uint32_t)i << 16) | (uint32_t)c;
            }
            break;
          case 2:
            for (int i = 0; i < m; i++) {
              int c = ord[i];
              sk[i] = ((uint64_t)(UINT32_MAX - (uint32_t)depotDist[c]) << 32) |
                      ((uint64_t)(uint32_t)i << 16) | (uint32_t)c;
            }
            break;
          case 3:
            for (int i = 0; i < m; i++) {
              int c = ord[i];
              sk[i] = ((uint64_t)(uint32_t)depotDist[c] << 32) |
                      ((uint64_t)(uint32_t)i << 16) | (uint32_t)c;
            }
            break;
          case 4:
            for (int i = 0; i < m; i++) {
              int c = ord[i];
              sk[i] = ((uint64_t)(uint32_t)(TW[c].e ^ 0x80000000u) << 32) |
                      ((uint64_t)(uint32_t)i << 16) | (uint32_t)c;
            }
            break;
          case 5:
            for (int i = 0; i < m; i++) {
              int c = ord[i];
              sk[i] = ((uint64_t)(UINT32_MAX - (uint32_t)(TW[c].l ^ 0x80000000u)) << 32) |
                      ((uint64_t)(uint32_t)i << 16) | (uint32_t)c;
            }
            break;
          default:
            for (int i = 0; i < m; i++) {
              int c = ord[i];
              sk[i] = ((uint64_t)(uint32_t)((TW[c].l - TW[c].e) ^ 0x80000000u) << 32) |
                      ((uint64_t)(uint32_t)i << 16) | (uint32_t)c;
            }
            break;
        }
        doSort = true;
      }
      if (doSort) {
        sortPackedKeys(sk, m);
        for (int i = 0; i < m; i++) ord[i] = (int)(sk[i] & 0xFFFFu);
      }
    }

    for (int i = 0; i < m; i++) {
      int c = ord[i];
      if (findInsertion(c))
        insertAfterKnown(c, bestAfter, bestAc, bestCb);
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
      int pv = (int)D[c].pv, nx = (int)D[c].nx;
      int det = (int)D[pv].dn + (int)D[c].dn - dist(pv, nx);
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
    const Nbr* __restrict nb = nbr.data() + (size_t)seed * K;
    int candBuf[256];
    for (int k = 0; k < K && done < ks; k++) {
      int c = nb[k].id, r = (int)D[c].rt;
      if (r < 0 || ruined[r] == epoch) continue;
      ruined[r] = epoch;
      done++;
      int m = Rcnt[r];
      int lt = (int)(1 + rng.real() * std::min((double)m, lsmax));
      int keep = 0;
      if (lt < m && rng.real() < P.split) {
        keep = 1;
        while (lt + keep < m && rng.real() > P.beta) keep++;
      }
      int len = lt + keep;
      int back = rng.below(len), st = c;
      for (int i = 0; i < back && isCust((int)D[st].pv); i++) st = (int)D[st].pv;

      // Two-sided stack buffer avoids O(len^2) cand.insert(begin())!
      int left = 128, right = 128;
      if (len <= 128) {
        for (int i = 0, v = st; i < len && isCust(v); i++, v = (int)D[v].nx)
          candBuf[right++] = v;
        for (int v = (int)D[st].pv; right - left < len && isCust(v); v = (int)D[v].pv)
          candBuf[--left] = v;
        int sz = right - left;
        int kf = keep ? rng.below(len - keep + 1) : 0;
        for (int i = 0; i < sz; i++) {
          if (!keep || i < kf || i >= kf + keep) {
            int node = candBuf[left + i];
            remove(node);
            absent.push_back(node);
          }
        }
      } else {
        still.clear();
        for (int i = 0, v = st; i < len && isCust(v); i++, v = (int)D[v].nx)
          still.push_back(v);
        int extra = 0;
        for (int v = (int)D[st].pv; (int)still.size() + extra < len && isCust(v); v = (int)D[v].pv) {
          outBuf.push_back(v);
          extra++;
        }
        int sz = (int)still.size() + extra;
        int kf = keep ? rng.below(len - keep + 1) : 0;
        int idx = 0;
        for (int i = extra - 1; i >= 0; i--, idx++) {
          if (!keep || idx < kf || idx >= kf + keep) {
            remove(outBuf[i]);
            absent.push_back(outBuf[i]);
          }
        }
        outBuf.clear();
        for (int i = 0; i < (int)still.size(); i++, idx++) {
          if (!keep || idx < kf || idx >= kf + keep) {
            remove(still[i]);
            absent.push_back(still[i]);
          }
        }
        (void)sz;
      }
    }
  }

  // ---- Guided Ejection Search Operators (Zero-Sqrt Pruned) ----

  bool trySqueeze1(int c) {
    const StaticNode TC = TW[c];
    const int qc = TC.q, ce = TC.e, cl = TC.l, cs = TC.s;
    const int cx = XY[c].x, cy = XY[c].y;
    const int lim = std::min(20, K);
    const Nbr* __restrict nb = nbr.data() + (size_t)c * K;
    for (int z = 1; z < lim; z++) {
      const int u = nb[z].id;
      const Dyn U = D[u];
      const int r = (int)U.rt;
      if (r < 0) continue;
      if (Rload[r] - TW[u].q + qc <= Q) {
        const int a = (int)U.pv, b = (int)U.nx;
        const int depA = D[a].Dep, Lb = D[b].L;
        const int acTwLim = (cl < Lb - cs ? cl : Lb - cs) - depA;
        if (acTwLim < 0 || ce + cs > Lb) continue;
        const int64_t adx = (int64_t)cx - XY[a].x, ady = (int64_t)cy - XY[a].y;
        const int64_t sqAC = adx * adx + ady * ady;
        if (sqAC > (int64_t)acTwLim * acTwLim + acTwLim) continue;
        const int cbMax = Lb - ce - cs;
        const int64_t bdx = (int64_t)cx - XY[b].x, bdy = (int64_t)cy - XY[b].y;
        const int64_t sqCB = bdx * bdx + bdy * bdy;
        if (sqCB > (int64_t)cbMax * cbMax + cbMax) continue;
        const int ac = exactSqrt(sqAC);
        const int arr = depA + ac;
        const int tc = arr > ce ? arr : ce;
        const int cbLim = Lb - tc - cs;
        if (cbLim < 0 || sqCB > (int64_t)cbLim * cbLim + cbLim) continue;
        if (findInsertion(u, true, r)) {
          int dest = bestAfter, dAc = bestAc, dCb = bestCb;
          int cb = exactSqrt(sqCB);
          remove(u);
          insertAfterKnown(c, a, ac, cb);
          insertAfterKnown(u, dest, dAc, dCb);
          return true;
        }
      }
    }
    return false;
  }

  bool tryCapFreeSwap(int c) {
    const StaticNode TC = TW[c];
    const int qc = TC.q, ce = TC.e, cl = TC.l, cs = TC.s;
    const int cx = XY[c].x, cy = XY[c].y;
    const int pc = std::min(14, predCnt[c]);
    const Nbr* __restrict pn = predNbr.data() + (size_t)c * Kd;
    for (int k = 0; k < pc; k++) {
      const int a = pn[k].id;
      const Dyn A = D[a];
      const int r = (int)A.rt;
      if (r < 0) continue;
      const int need = Rload[r] + qc - Q;
      if (need <= 0 || need > 50) continue;
      const int arr = A.Dep + pn[k].d;
      if (arr > cl) continue;
      const int depC = (arr > ce ? arr : ce) + cs;
      const int b = (int)A.nx;
      const int cbTwLim = D[b].L - depC;
      if (cbTwLim < 0 || sqdist(c, b) > (int64_t)cbTwLim * cbTwLim + cbTwLim) continue;

      const int tr = T(r);
      for (int u = (int)D[S(r)].nx; u != tr; u = (int)D[u].nx) {
        if (u == a || u == b) continue;
        const StaticNode TU = TW[u];
        const int qu = TU.q;
        if (qu - minQ < need) continue;
        const Dyn U = D[u];
        const int pu = (int)U.pv, nu = (int)U.nx;
        const int depPu = D[pu].Dep, Lnu = D[nu].L;
        const Nbr* __restrict unb = nbr.data() + (size_t)u * K;
        const int ulim = std::min(16, K);
        for (int j = 1; j < ulim; j++) {
          const int v = unb[j].id;
          const Dyn V = D[v];
          const int r2 = (int)V.rt;
          if (r2 < 0 || r2 == r) continue;
          const StaticNode TV = TW[v];
          const int qv = TV.q;
          if (qu - qv < need) continue;
          if (Rload[r2] - qv + qu > Q) continue;
          const int pv = (int)V.pv, nv = (int)V.nx;
          const int depPv = D[pv].Dep, Lnv = D[nv].L;

          if (TV.e + TV.s > Lnu || TU.e + TU.s > Lnv) continue;
          const int d1Tw = (TV.l < Lnu - TV.s ? TV.l : Lnu - TV.s) - depPu;
          const int d3Tw = (TU.l < Lnv - TU.s ? TU.l : Lnv - TU.s) - depPv;
          if ((d1Tw | d3Tw) < 0) continue;

          const int64_t sq1 = sqdist(pu, v);
          if (sq1 > (int64_t)d1Tw * d1Tw + d1Tw) continue;
          const int64_t sq3 = sqdist(pv, u);
          if (sq3 > (int64_t)d3Tw * d3Tw + d3Tw) continue;

          const int d1 = exactSqrt(sq1);
          const int tv = (depPu + d1 > TV.e ? depPu + d1 : TV.e);
          const int d2Tw = Lnu - tv - TV.s;
          const int64_t sq2 = sqdist(v, nu);
          if (d2Tw < 0 || sq2 > (int64_t)d2Tw * d2Tw + d2Tw) continue;

          const int d3 = exactSqrt(sq3);
          const int tu = (depPv + d3 > TU.e ? depPv + d3 : TU.e);
          const int d4Tw = Lnv - tu - TU.s;
          const int64_t sq4 = sqdist(u, nv);
          if (d4Tw < 0 || sq4 > (int64_t)d4Tw * d4Tw + d4Tw) continue;

          const int d2 = exactSqrt(sq2), d4 = exactSqrt(sq4);
          remove(u);
          remove(v);
          insertAfterKnown(v, pu, d1, d2);
          insertAfterKnown(u, pv, d3, d4);
          int savedBlink = blinkLeft;
          blinkLeft = 1 << 30;
          bestScore = INF_SCORE;
          bestAfter = -1;
          const int qLim = Q - qc;
          const int rload = Rload[r];
          for (int pos = S(r); pos != tr; pos = (int)D[pos].nx) {
            if (D[pos].Dep > cl) break;
            if (capTight)
              considerGenericFast<true>(pos, qLim, rload, ce, cl, cs, cx, cy);
            else
              considerGenericFast<false>(pos, qLim, rload, ce, cl, cs, cx, cy);
          }
          blinkLeft = savedBlink;
          if (bestAfter >= 0) {
            insertAfterKnown(c, bestAfter, bestAc, bestCb);
            return true;
          }
          return false;
        }
      }
    }
    return false;
  }

  bool tryEject(int c, const vector<uint32_t>& cnt, vector<int>& out) {
    const uint32_t cntC = cnt[c];
    uint32_t bestW = cntC;
    int ba = -1, bk = 0, ties = 0;
    const int lim = std::min(40, K);
    const StaticNode TC = TW[c];
    const int qc = TC.q, ce = TC.e, cl = TC.l, cs = TC.s;
    const int cx = XY[c].x, cy = XY[c].y;
    const Nbr* __restrict nb = nbr.data() + (size_t)c * K;
    const Dyn* __restrict dArr = D.data();
    const XY16* __restrict xyArr = XY.data();
    const uint32_t* __restrict cntArr = cnt.data();

    for (int z = 1; z < lim; z++) {
      const int u = nb[z].id;
      const int r = (int)dArr[u].rt;
      if (r < 0) continue;
      int a0 = (int)dArr[u].pv;
      if (isCust(a0)) a0 = (int)dArr[a0].pv;
      const int baseLoad = Rload[r] + qc;

      for (int j = 0, a = a0; j < 3 && dArr[a].nx != NONE; j++, a = (int)dArr[a].nx) {
        const int depA = dArr[a].Dep;
        const int acTwLim = cl - depA;
        if (acTwLim < 0) break;

        int tc;
        if (a == u) {
          const int arr = depA + nb[z].d;
          if (arr > cl) continue;
          tc = arr > ce ? arr : ce;
        } else {
          const int64_t adx = (int64_t)cx - xyArr[a].x;
          const int64_t ady = (int64_t)cy - xyArr[a].y;
          const int64_t sqAC = adx * adx + ady * ady;
          if (sqAC > (int64_t)acTwLim * acTwLim + acTwLim) continue;
          const int ceGap = ce - depA;
          if (ceGap >= 0 && sqAC <= (int64_t)ceGap * ceGap + ceGap) {
            tc = ce;  // ZERO sqrt when arrival is before e[c]!
          } else {
            const int arr = depA + exactSqrt(sqAC);
            tc = arr > ce ? arr : ce;
          }
        }
        const int depC = tc + cs;

        uint32_t w = 0;
        int load = baseLoad, v = (int)dArr[a].nx;
        for (int k = 1; k <= P.elen && isCust(v); k++, v = (int)dArr[v].nx) {
          w += cntArr[v];
          load -= TW[v].q;
          if (w >= cntC || w > bestW) break;
          if (load > Q) continue;
          const int b = (int)dArr[v].nx;
          const int cbTwLim = dArr[b].L - depC;
          if (cbTwLim < 0) continue;
          const int64_t bdx = (int64_t)cx - xyArr[b].x;
          const int64_t bdy = (int64_t)cy - xyArr[b].y;
          // ZERO sqrt for cb feasibility check!
          if (bdx * bdx + bdy * bdy > (int64_t)cbTwLim * cbTwLim + cbTwLim) continue;
          if (w < bestW) bestW = w, ties = 0;
          if (w == bestW && rng.below(++ties) == 0) ba = a, bk = k;
          break;
        }
      }
    }
    if (ba < 0) return false;
    int ejected[12];
    for (int k = 0; k < bk; k++) {
      int v = (int)D[ba].nx;
      ejected[k] = v;
      remove(v);
    }
    insertAfter(c, ba);
    for (int k = 0; k < bk; k++) {
      int v = ejected[k];
      if (findInsertion(v, true))
        insertAfterKnown(v, bestAfter, bestAc, bestCb);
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
    vector<uint32_t> absCnt(n + 1, 1);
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
        if (!Rcnt[r]) continue;
        double v = 0;
        const int tr = T(r);
        for (int c = (int)D[S(r)].nx; c != tr; c = (int)D[c].nx) v += (double)absCnt[c];
        v += 1e-3 * Rcnt[r] + 1e-6 * rng.real();
        if (v < bestVal) bestVal = v, pick = r;
      }
      begin();
      while (Rcnt[pick]) {
        int c = (int)D[S(pick)].nx;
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
          for (int i = 1; i <= n; i++) absCnt[i] = std::max(1u, absCnt[i] >> 1);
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
      oldAbsBuf = absent;  // pre-reserved, zero heap alloc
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

      uint64_t sn = 0, so = 0;
      for (int c : absent) sn += absCnt[c];
      for (int c : oldAbsBuf) so += absCnt[c];

      int newSz = (int)absent.size(), oldSz = (int)oldAbsBuf.size();
      int capAbs = std::max(bestAbs + 8, std::min(oldSz + 4, (int)(oldSz * 1.35 + 4)));
      bool accept = (newSz < oldSz) || (newSz == oldSz && sn <= so) ||
                    (newSz <= capAbs && sn < so);

      for (int c : absent) absCnt[c]++;
      if ((it & 4095) == 0) {
        uint32_t mx = 0;
        for (int i = 1; i <= n; i++)
          if (absCnt[i] > mx) mx = absCnt[i];
        if (mx > 100000u)
          for (int i = 1; i <= n; i++) absCnt[i] = std::max(1u, absCnt[i] >> 1);
      }

      if (accept) {
        commit();
      } else {
        rollback();
        absent.swap(oldAbsBuf);  // O(1) swap instead of O(|absent|) copy!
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
      if (!Rcnt[r]) continue;
      printf("Route #%d:", k++);
      const int tr = T(r);
      for (int v = (int)D[S(r)].nx; v != tr; v = (int)D[v].nx) printf(" %d", orig[v]);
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

  // ---- Phase 2: Calibrated Multi-Scale SISR + Lean Inline LS + VND ----
  s.restoreBest();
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
        }
        s.fleetMode = false;
        s.capTight = false;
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
