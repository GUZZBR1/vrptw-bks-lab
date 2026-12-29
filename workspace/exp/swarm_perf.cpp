// VRPTW em grande escala: SISR + LS granular com layout EvalNode de 32B
// (dados de pv e nx embutidos para avaliação sem pointer chasing e branchless via SSE2/AVX2),
// kNN com distâncias embutidas, AVX-512/AVX2 em buildNeighbors, scan com MLP de 4 rotas,
// eliminação de sqrt por cota quadrática exata + lower bound de octógono, e edição em bloco.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <immintrin.h>
#include <limits>
#include <map>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>
using std::vector;

static volatile std::sig_atomic_t g_stop = 0;
static void on_term(int) { g_stop = 1; }
static std::chrono::steady_clock::time_point T0;
static double elapsed() { return std::chrono::duration<double>(std::chrono::steady_clock::now() - T0).count(); }

struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ULL + 0x2545F4914F6CDD1DULL) {
    for (int i = 0; i < 8; i++) next();
  }
  inline uint64_t next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
  inline int below(int n) { return (int)(((next() >> 32) * (uint64_t)n) >> 32); }
  inline double real() { return (next() >> 11) * (1.0 / 9007199254740992.0); }
};

struct RawNode { int x, y, e, l, s, q; };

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

struct RawInstance {
  int n = 0, Q = 0, H = 0;
  vector<RawNode> raw;
  int maxCoord = 0, minCoord = 0, maxS = 0, maxQ = 0, maxTW = 0;

  void load(const char* path) {
    std::ifstream in(path);
    if (!in) { fprintf(stderr, "não abriu %s\n", path); exit(2); }
    std::string line, sec;
    int dim = 0;
    while (std::getline(in, line)) {
      std::istringstream is(line);
      std::string tok;
      if (!(is >> tok)) continue;
      if (tok == "DIMENSION" || tok == "CAPACITY") {
        std::string c; int v; is >> c >> v;
        if (tok == "DIMENSION") dim = v, raw.assign(v, RawNode{0, 0, 0, 0, 0, 0});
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
    raw[0].s = 0;
    minCoord = raw[0].x; maxCoord = raw[0].x;
    for (int i = 0; i <= n; i++) {
      minCoord = std::min({minCoord, raw[i].x, raw[i].y});
      maxCoord = std::max({maxCoord, raw[i].x, raw[i].y});
      maxS = std::max(maxS, raw[i].s);
      maxQ = std::max(maxQ, raw[i].q);
      maxTW = std::max({maxTW, raw[i].e + raw[i].s, raw[i].l + raw[i].s});
    }
  }
};

// Raiz inteira arredondada exata via SSE2 inline (zero branch, zero errno, idêntica a isqrt+round)
static inline int isqrt_round(int64_t sq) {
#if defined(__SSE2__)
  __m128d v = _mm_cvtsi64_sd(_mm_setzero_pd(), sq);
  v = _mm_sqrt_sd(v, v);
  return _mm_cvttsd_si32(_mm_add_sd(v, _mm_set_sd(0.5)));
#else
  return (int)(std::sqrt((double)sq) + 0.5);
#endif
}

static inline int isqrt_round32(int32_t sq) {
#if defined(__SSE2__)
  __m128d v = _mm_cvtsi32_sd(_mm_setzero_pd(), sq);
  v = _mm_sqrt_sd(v, v);
  return _mm_cvttsd_si32(_mm_add_sd(v, _mm_set_sd(0.5)));
#else
  return (int)(std::sqrt((double)sq) + 0.5);
#endif
}

// Lower bound garantido <= sqrt(dx^2 + dy^2) <= dist (181/256 = 0.70703125 < 1/sqrt(2))
static inline int distLB(int dx, int dy) {
  int ax = dx < 0 ? -dx : dx;
  int ay = dy < 0 ? -dy : dy;
  int mx = ax > ay ? ax : ay;
  int oct = ((ax + ay) * 181) >> 8;
  return mx > oct ? mx : oct;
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

template <bool Compact>
struct Solver {
  using IdxT = std::conditional_t<Compact, uint16_t, int32_t>;
  using DistT = std::conditional_t<Compact, uint16_t, int32_t>;
  using TimeT = std::conditional_t<Compact, int16_t, int32_t>;
  using SmallT = std::conditional_t<Compact, int16_t, int32_t>;
  static constexpr int NONE_RT = Compact ? 65535 : -1;
  static constexpr int INF_COST = 1 << 28;

  // Layout de 32 bytes exatos no modo Compact:
  // offset 16..23: [pvX, pvY, nxX, nxY] (8B alinhados -> 1 vmovq + vpmaddwd em findInsertion!)
  // offset 20..27: [nxX, nxY, x, y]     (8B -> 1 vmovq + vpmaddwd em considerScan!)
  struct alignas(Compact ? 32 : 64) EvalNode {
    IdxT   rt, pv, nx;
    DistT  dn;
    TimeT  F, L;
    TimeT  pvF;
    DistT  pvDn;
    SmallT pvX, pvY;
    SmallT nxX, nxY;
    SmallT x, y;
    TimeT  nxL;
    SmallT s;
  };
  static_assert(!Compact || sizeof(EvalNode) == 32, "EvalNode deve ter exatamente 32 bytes");

  struct alignas(Compact ? 8 : 16) StaticNode {
    TimeT  e, l;
    SmallT s, q;
  };

  struct Nbr {
    IdxT u;
    DistT d;
  };

  int n = 0, Q = 0, H = 0, K = 0;
  Params P;
  Rng rng;
  RawNode depot{};
  vector<EvalNode> V;          // 0 = depósito; 1..n clientes; n+1.. sentinelas S(r), T(r)
  vector<StaticNode> ST;       // estáticos (e, l, s, q) — 8B/nó
  vector<int32_t> rLoad, rCnt; // arrays densos separados: rLoad fica 100% em L1!
  vector<int> orig;            // id interno -> id original (1..n)
  vector<int> d0;              // distância pré-calculada ao depósito
  vector<Nbr> nbr;             // [a * K + k] -> {vizinho u, dist(a, u)}
  vector<int> freeR, fpos, absent;
  long long total = 0;
  int used = 0, maxRoutes = 0, hiRoute = 0;

  // diário de undo
  vector<uint32_t> stamp, rstamp, ruined;
  uint32_t epoch = 1;
  vector<int> jnIdx;
  vector<EvalNode> jnVal;
  struct RtSave { int32_t r, load, cnt; };
  vector<RtSave> jr;
  vector<std::pair<int, int>> jf;
  long long oTotal = 0;
  int oUsed = 0;

  // melhor solução
  vector<uint8_t> dirtyN, dirtyR;
  vector<int> dirtyNList, dirtyRList;
  vector<EvalNode> bV;
  vector<int32_t> bLoad, bCnt;
  vector<int> bFree;
  long long bTotal = 0;
  int bUsed = 0;

  int blinkLeft = 0;
  double blinkDen = 1;

  // buffers reutilizáveis
  vector<int> order, tmpOrder, still, scar;
  const vector<uint32_t>* absW = nullptr;
  vector<uint64_t> sortKeys;

  explicit Solver(Params p, uint64_t seed) : P(p), rng(seed) {}

  inline int S(int r) const { return n + 1 + 2 * r; }
  inline int T(int r) const { return n + 2 + 2 * r; }
  inline bool isCust(int i) const { return (uint32_t)(i - 1) < (uint32_t)n; }

  static inline int32_t sqLimit32(int32_t ub) {
    int32_t c = ub < 32767 ? ub : 32767;
    uint32_t u = (uint32_t)c;
    return (int32_t)((u * (u + 1u)) | (uint32_t)(c >> 31));
  }
  static inline int64_t sqLimit(int ub) {
    if constexpr (Compact) {
      return sqLimit32(ub);
    } else {
      return ub < 0 ? -1LL : (int64_t)ub * ((int64_t)ub + 1);
    }
  }

  inline int64_t distSq(int a, int b) const {
    if constexpr (Compact) {
      int32_t dx = (int32_t)V[a].x - (int32_t)V[b].x;
      int32_t dy = (int32_t)V[a].y - (int32_t)V[b].y;
      return dx * dx + dy * dy;
    } else {
      int64_t dx = (int64_t)V[a].x - (int64_t)V[b].x;
      int64_t dy = (int64_t)V[a].y - (int64_t)V[b].y;
      return dx * dx + dy * dy;
    }
  }
  inline int dist(int a, int b) const {
    if constexpr (Compact) return isqrt_round32((int32_t)distSq(a, b));
    else return isqrt_round(distSq(a, b));
  }

  void loadFromRaw(const RawInstance& inst) {
    n = inst.n; Q = inst.Q; H = inst.H;
    depot = inst.raw[0];
    vector<std::pair<uint64_t, int>> ord;
    ord.reserve(n);
    int shift = inst.minCoord < 0 ? -inst.minCoord : 0;
    for (int i = 1; i <= n; i++) {
      uint32_t hx = (uint32_t)(inst.raw[i].x + shift) * 32u;
      uint32_t hy = (uint32_t)(inst.raw[i].y + shift) * 32u;
      ord.push_back({hilbert(hx, hy), i});
    }
    std::sort(ord.begin(), ord.end());
    orig.assign(n + 1, 0);
    V.resize(3 * n + 1);
    ST.resize(3 * n + 1);
    auto setNode = [&](int idx, const RawNode& rn) {
      EvalNode nd{};
      nd.rt = (IdxT)NONE_RT; nd.pv = 0; nd.nx = 0; nd.dn = 0;
      nd.F = (TimeT)(rn.e + rn.s); nd.L = (TimeT)rn.l;
      nd.x = (SmallT)rn.x; nd.y = (SmallT)rn.y; nd.s = (SmallT)rn.s;
      V[idx] = nd;
      ST[idx] = StaticNode{(TimeT)rn.e, (TimeT)rn.l, (SmallT)rn.s, (SmallT)rn.q};
    };
    setNode(0, depot);
    d0.assign(n + 1, 0);
    for (int k = 0; k < n; k++) {
      int id = ord[k].second;
      orig[k + 1] = id;
      setNode(k + 1, inst.raw[id]);
      d0[k + 1] = dist(0, k + 1);
    }
  }

  void buildNeighbors() {
    K = std::min(P.knn, n);
    nbr.assign((size_t)(n + 1) * K, Nbr{0, 0});
    int npad = (n + 15) & ~15;
    auto alloc64 = [](size_t count) -> float* {
      void* p = nullptr;
      if (posix_memalign(&p, 64, std::max<size_t>(64, count * sizeof(float))) != 0) exit(3);
      return (float*)p;
    };
    float* px = alloc64(npad);
    float* py = alloc64(npad);
    float* pe = alloc64(npad);
    float* pl = alloc64(npad);
    float* ps = alloc64(npad);
    float* sc = alloc64(npad);
    for (int i = 0; i < n; i++) {
      px[i] = (float)V[i + 1].x;
      py[i] = (float)V[i + 1].y;
      pe[i] = (float)ST[i + 1].e;
      pl[i] = (float)ST[i + 1].l;
      ps[i] = (float)ST[i + 1].s;
    }
    for (int i = n; i < npad; i++) px[i] = py[i] = pe[i] = pl[i] = ps[i] = 0.f;

    vector<std::pair<float, int>> cand;
    cand.reserve(std::min(n, 8 * K + 64));

    for (int ai = 0; ai < n; ai++) {
      const float ax = px[ai], ay = py[ai], ae = pe[ai], al = pl[ai], as = ps[ai];
      const float ae_as = ae + as;
      const float al_as = al + as;

#if defined(__AVX512F__)
      const __m512 vax = _mm512_set1_ps(ax), vay = _mm512_set1_ps(ay);
      const __m512 vae = _mm512_set1_ps(ae), val = _mm512_set1_ps(al);
      const __m512 vae_as = _mm512_set1_ps(ae_as), val_as = _mm512_set1_ps(al_as);
      const __m512 vhalf = _mm512_set1_ps(0.5f), vzero = _mm512_setzero_ps(), v02 = _mm512_set1_ps(0.2f);
      for (int bi = 0; bi < npad; bi += 16) {
        __m512 dx = _mm512_sub_ps(vax, _mm512_load_ps(px + bi));
        __m512 dy = _mm512_sub_ps(vay, _mm512_load_ps(py + bi));
        __m512 sq = _mm512_fmadd_ps(dx, dx, _mm512_mul_ps(dy, dy));
        __m512 d = _mm512_floor_ps(_mm512_add_ps(_mm512_sqrt_ps(sq), vhalf));
        __m512 be = _mm512_load_ps(pe + bi), bl = _mm512_load_ps(pl + bi), bs = _mm512_load_ps(ps + bi);
        __m512 w1 = _mm512_max_ps(vzero, _mm512_sub_ps(_mm512_sub_ps(be, val_as), d));
        __m512 l1 = _mm512_max_ps(vzero, _mm512_sub_ps(_mm512_add_ps(vae_as, d), bl));
        __m512 w2 = _mm512_max_ps(vzero, _mm512_sub_ps(_mm512_sub_ps(_mm512_sub_ps(vae, bs), bl), d));
        __m512 l2 = _mm512_max_ps(vzero, _mm512_sub_ps(_mm512_add_ps(_mm512_add_ps(be, bs), d), val));
        __m512 c1 = _mm512_fmadd_ps(v02, w1, l1);
        __m512 c2 = _mm512_fmadd_ps(v02, w2, l2);
        _mm512_store_ps(sc + bi, _mm512_add_ps(d, _mm512_min_ps(c1, c2)));
      }
#elif defined(__AVX2__)
      const __m256 vax = _mm256_set1_ps(ax), vay = _mm256_set1_ps(ay);
      const __m256 vae = _mm256_set1_ps(ae), val = _mm256_set1_ps(al);
      const __m256 vae_as = _mm256_set1_ps(ae_as), val_as = _mm256_set1_ps(al_as);
      const __m256 vhalf = _mm256_set1_ps(0.5f), vzero = _mm256_setzero_ps(), v02 = _mm256_set1_ps(0.2f);
      for (int bi = 0; bi < npad; bi += 8) {
        __m256 dx = _mm256_sub_ps(vax, _mm256_load_ps(px + bi));
        __m256 dy = _mm256_sub_ps(vay, _mm256_load_ps(py + bi));
        __m256 sq = _mm256_fmadd_ps(dx, dx, _mm256_mul_ps(dy, dy));
        __m256 d = _mm256_floor_ps(_mm256_add_ps(_mm256_sqrt_ps(sq), vhalf));
        __m256 be = _mm256_load_ps(pe + bi), bl = _mm256_load_ps(pl + bi), bs = _mm256_load_ps(ps + bi);
        __m256 w1 = _mm256_max_ps(vzero, _mm256_sub_ps(_mm256_sub_ps(be, val_as), d));
        __m256 l1 = _mm256_max_ps(vzero, _mm256_sub_ps(_mm256_add_ps(vae_as, d), bl));
        __m256 w2 = _mm256_max_ps(vzero, _mm256_sub_ps(_mm256_sub_ps(_mm256_sub_ps(vae, bs), bl), d));
        __m256 l2 = _mm256_max_ps(vzero, _mm256_sub_ps(_mm256_add_ps(_mm256_add_ps(be, bs), d), val));
        __m256 c1 = _mm256_fmadd_ps(v02, w1, l1);
        __m256 c2 = _mm256_fmadd_ps(v02, w2, l2);
        _mm256_store_ps(sc + bi, _mm256_add_ps(d, _mm256_min_ps(c1, c2)));
      }
#else
      for (int bi = 0; bi < n; bi++) {
        float dx = ax - px[bi], dy = ay - py[bi];
        float d = std::floor(std::sqrt(dx * dx + dy * dy) + 0.5f);
        float w1 = std::max(0.f, pe[bi] - al_as - d);
        float l1 = std::max(0.f, ae_as + d - pl[bi]);
        float w2 = std::max(0.f, ae - ps[bi] - pl[bi] - d);
        float l2 = std::max(0.f, pe[bi] + ps[bi] + d - al);
        sc[bi] = d + std::min(0.2f * w1 + l1, 0.2f * w2 + l2);
      }
#endif
      sc[ai] = -1.f;
      for (int bi = n; bi < npad; bi++) sc[bi] = 1e30f;

      cand.clear();
      int lo = std::max(0, ai - 2 * K);
      int hi = std::min(n, ai + 2 * K + 1);
      if (hi - lo < K) { lo = 0; hi = n; }
      for (int bi = lo; bi < hi; bi++) cand.push_back({sc[bi], bi});
      if ((int)cand.size() > K) {
        std::nth_element(cand.begin(), cand.begin() + K - 1, cand.end());
        cand.resize(K);
      }
      float cutoff = -1e30f;
      if ((int)cand.size() == K) {
        for (int i = 0; i < K; i++) if (cand[i].first > cutoff) cutoff = cand[i].first;
      } else {
        cutoff = 1e30f;
      }

      auto shrinkCand = [&] {
        std::nth_element(cand.begin(), cand.begin() + K - 1, cand.end());
        cand.resize(K);
        cutoff = cand[K - 1].first;
        for (int i = 0; i < K - 1; i++) if (cand[i].first > cutoff) cutoff = cand[i].first;
      };

      auto scanRange = [&](int l, int r) {
        const int cap = 4 * K;
        int bi = l;
#if defined(__AVX512F__)
        int l16 = (l + 15) & ~15;
        int r16 = r & ~15;
        for (; bi < l16 && bi < r; bi++) {
          float v = sc[bi];
          if (v <= cutoff) { cand.push_back({v, bi}); if ((int)cand.size() >= cap) shrinkCand(); }
        }
        __m512 vcut = _mm512_set1_ps(cutoff);
        for (; bi < r16; bi += 16) {
          __mmask16 m = _mm512_cmp_ps_mask(_mm512_load_ps(sc + bi), vcut, _CMP_LE_OQ);
          if (__builtin_expect(m != 0, 0)) {
            uint32_t mask = (uint32_t)m;
            while (mask) {
              int off = __builtin_ctz(mask);
              mask &= mask - 1;
              int idx = bi + off;
              cand.push_back({sc[idx], idx});
            }
            if ((int)cand.size() >= cap) {
              shrinkCand();
              vcut = _mm512_set1_ps(cutoff);
            }
          }
        }
#endif
        for (; bi < r; bi++) {
          float v = sc[bi];
          if (v <= cutoff) { cand.push_back({v, bi}); if ((int)cand.size() >= cap) shrinkCand(); }
        }
      };

      if (lo > 0) scanRange(0, lo);
      if (hi < n) scanRange(hi, n);

      if ((int)cand.size() > K) {
        std::nth_element(cand.begin(), cand.begin() + K - 1, cand.end());
        cand.resize(K);
      }
      std::sort(cand.begin(), cand.end());
      int a = ai + 1;
      Nbr* dst = &nbr[(size_t)a * K];
      for (int k = 0; k < K; k++) {
        int b = cand[k].second + 1;
        dst[k] = Nbr{(IdxT)b, (DistT)dist(a, b)};
      }
    }
    free(px); free(py); free(pe); free(pl); free(ps); free(sc);
  }

  void allocRouteSentinel(int r) {
    int s = S(r), t = T(r);
    EvalNode ns{};
    ns.rt = (IdxT)r; ns.pv = 0; ns.nx = (IdxT)t; ns.dn = 0;
    ns.F = (TimeT)depot.e; ns.L = (TimeT)H;
    ns.pvF = 0; ns.pvDn = 0; ns.pvX = 0; ns.pvY = 0;
    ns.nxX = (SmallT)depot.x; ns.nxY = (SmallT)depot.y;
    ns.x = (SmallT)depot.x; ns.y = (SmallT)depot.y;
    ns.nxL = (TimeT)H; ns.s = 0;

    EvalNode nt{};
    nt.rt = (IdxT)r; nt.pv = (IdxT)s; nt.nx = 0; nt.dn = 0;
    nt.F = (TimeT)depot.e; nt.L = (TimeT)H;
    nt.pvF = (TimeT)depot.e; nt.pvDn = 0;
    nt.pvX = (SmallT)depot.x; nt.pvY = (SmallT)depot.y;
    nt.nxX = 0; nt.nxY = 0;
    nt.x = (SmallT)depot.x; nt.y = (SmallT)depot.y;
    nt.nxL = (TimeT)H; nt.s = 0;

    V[s] = ns; V[t] = nt;
    bV[s] = ns; bV[t] = nt;
    StaticNode st0{(TimeT)depot.e, (TimeT)H, 0, 0};
    ST[s] = st0; ST[t] = st0;
    rLoad[r] = 0; rCnt[r] = 0;
    bLoad[r] = 0; bCnt[r] = 0;
  }

  inline void ensureFreeRouteForInit() {
    if (freeR.empty()) {
      int r = hiRoute++;
      allocRouteSentinel(r);
      fpos[r] = 0;
      freeR.push_back(r);
    }
  }

  void init() {
    rLoad.assign(n, 0); rCnt.assign(n, 0);
    bLoad.assign(n, 0); bCnt.assign(n, 0);
    bV.resize(3 * n + 1);
    for (int i = 0; i <= n; i++) bV[i] = V[i];
    stamp.assign(3 * n + 1, 0);
    rstamp.assign(n, 0);
    ruined.assign(n, 0);
    dirtyN.assign(3 * n + 1, 0);
    dirtyR.assign(n, 0);
    fpos.assign(n, 0);
    freeR.clear(); freeR.reserve(n);
    hiRoute = 0;
    used = 0; total = 0;
    maxRoutes = n;
    absent.clear(); absent.reserve(n);
    for (int c = 1; c <= n; c++) absent.push_back(c);

    jnIdx.reserve(1024); jnVal.reserve(1024);
    jr.reserve(256); jf.reserve(64);
    dirtyNList.reserve(2048); dirtyRList.reserve(512);
    order.reserve(n); tmpOrder.reserve(n); still.reserve(256); scar.reserve(256);
    sortKeys.reserve(n);

    blinkDen = P.blink > 0 ? 1.0 / std::log(1 - P.blink) : 0;
    newBlink();
  }

  void setPhase(double blink, double cbar, double lmax) {
    P.blink = blink; P.cbar = cbar; P.lmax = lmax;
    blinkDen = blink > 0 ? 1.0 / std::log(1 - blink) : 0;
    newBlink();
  }
  inline void newBlink() {
    blinkLeft = P.blink > 0 ? (int)(std::log(rng.real() + 1e-300) * blinkDen) : 1 << 30;
  }

  inline void touch(int i) {
    if (stamp[i] == epoch) return;
    stamp[i] = epoch;
    jnIdx.push_back(i);
    jnVal.push_back(V[i]);
  }
  inline void touchR(int r) {
    if (rstamp[r] == epoch) return;
    rstamp[r] = epoch;
    jr.push_back(RtSave{r, rLoad[r], rCnt[r]});
  }

  inline void link(int a, int b, int ab) {
    EvalNode& A = V[a];
    EvalNode& B = V[b];
    A.nx = (IdxT)b; A.dn = (DistT)ab;
    A.nxL = B.L; A.nxX = B.x; A.nxY = B.y;
    B.pv = (IdxT)a; B.pvDn = (DistT)ab;
    B.pvF = A.F; B.pvX = A.x; B.pvY = A.y;
  }

  inline void fwd(int cur) {
    int Fcur = V[cur].F;
    int dnCur = V[cur].dn;
    int nx = V[cur].nx;
    while (nx != 0) {
      EvalNode& X = V[nx];
      if (X.pvF != Fcur) {
        touch(nx);
        X.pvF = (TimeT)Fcur;
      }
      if (!isCust(nx)) return;
      int arr = Fcur + dnCur;
      int xe = ST[nx].e;
      int v = (arr > xe ? arr : xe) + X.s;
      if (v == X.F) return;
      touch(nx);
      X.F = (TimeT)v;
      Fcur = v;
      dnCur = X.dn;
      nx = X.nx;
    }
  }

  inline void bwd(int cur) {
    int Lcur = V[cur].L;
    int pv = V[cur].pv;
    while (pv != 0) {
      EvalNode& Pv = V[pv];
      if (Pv.nxL != Lcur) {
        touch(pv);
        Pv.nxL = (TimeT)Lcur;
      }
      if (!isCust(pv)) return;
      int v = Lcur - (int)Pv.dn - (int)Pv.s;
      int pl = ST[pv].l;
      if (v > pl) v = pl;
      if (v == Pv.L) return;
      touch(pv);
      Pv.L = (TimeT)v;
      Lcur = v;
      pv = Pv.pv;
    }
  }

  inline void freeAdd(int r) {
    fpos[r] = (int)freeR.size();
    freeR.push_back(r);
    jf.push_back({1, r});
  }
  inline void freeDel(int r) {
    int p = fpos[r], top = freeR.back();
    freeR[p] = top; fpos[top] = p; freeR.pop_back();
    jf.push_back({-p - 1, r});
  }

  inline void insertAfterKnown(int c, int a, int ac, int cb) {
    EvalNode& A = V[a];
    int b = A.nx, r = A.rt;
    EvalNode& B = V[b];
    EvalNode& C = V[c];
    touch(a); touch(b); touch(c); touchR(r);
    if (rCnt[r] == 0) { freeDel(r); used++; }
    total += ac + cb - A.dn;
    C.rt = (IdxT)r;
    int tc = A.F + ac;
    if (tc < ST[c].e) tc = ST[c].e;
    C.F = (TimeT)(tc + C.s);
    int lc = B.L - cb - C.s;
    if (lc > ST[c].l) lc = ST[c].l;
    C.L = (TimeT)lc;
    link(a, c, ac);
    link(c, b, cb);
    rCnt[r]++; rLoad[r] += ST[c].q;
    fwd(c);
    bwd(c);
  }

  inline void insertAfter(int c, int a) {
    int b = V[a].nx;
    insertAfterKnown(c, a, dist(a, c), dist(c, b));
  }

  inline void remove(int c) {
    EvalNode& C = V[c];
    int a = C.pv, b = C.nx, r = C.rt;
    touch(a); touch(b); touch(c); touchR(r);
    int ab = (a > n && b > n) ? 0 : dist(a, b);
    total += ab - V[a].dn - C.dn;
    C.rt = (IdxT)NONE_RT;
    link(a, b, ab);
    rCnt[r]--; rLoad[r] -= ST[c].q;
    if (rCnt[r] == 0) {
      used--;
      freeAdd(r);
    } else {
      fwd(a);
      bwd(b);
    }
  }

  inline void removeSegment(int first, int last) {
    int a = V[first].pv, b = V[last].nx, r = V[first].rt;
    touch(a); touch(b); touchR(r);
    int sumDn = 0, sumQ = 0, cntRem = 0;
    for (int v = first; ; v = V[v].nx) {
      touch(v);
      sumDn += V[v].dn;
      sumQ += ST[v].q;
      cntRem++;
      V[v].rt = (IdxT)NONE_RT;
      if (v == last) break;
    }
    int ab = (a > n && b > n) ? 0 : dist(a, b);
    total += ab - V[a].dn - sumDn;
    link(a, b, ab);
    rCnt[r] -= cntRem; rLoad[r] -= sumQ;
    if (rCnt[r] == 0) {
      used--;
      freeAdd(r);
    } else {
      fwd(a);
      bwd(b);
    }
  }

  inline void insertSegmentAfter(const int* seg, int len, int w, int wu, int vx) {
    int x = V[w].nx, r = V[w].rt;
    touch(w); touch(x); touchR(r);
    if (rCnt[r] == 0) { freeDel(r); used++; }
    int sumQ = 0, innerDn = 0;
    for (int i = 0; i < len; i++) {
      int u = seg[i];
      touch(u);
      V[u].rt = (IdxT)r;
      sumQ += ST[u].q;
      if (i + 1 < len) innerDn += V[u].dn;
    }
    int first = seg[0], last = seg[len - 1];
    total += wu + innerDn + vx - V[w].dn;
    int prevF = V[w].F;
    int Fcur = prevF + wu;
    for (int i = 0; i < len; i++) {
      int u = seg[i];
      EvalNode& U = V[u];
      U.pvF = (TimeT)prevF;
      int t = Fcur > ST[u].e ? Fcur : ST[u].e;
      U.F = (TimeT)(t + U.s);
      prevF = U.F;
      Fcur = prevF + U.dn;
    }
    int Lcur = V[x].L;
    for (int i = len - 1; i >= 0; i--) {
      int u = seg[i];
      EvalNode& U = V[u];
      U.nxL = (TimeT)Lcur;
      int dOut = (i == len - 1) ? vx : (int)U.dn;
      int lc = Lcur - dOut - U.s;
      if (lc > ST[u].l) lc = ST[u].l;
      U.L = (TimeT)lc;
      Lcur = lc;
    }
    link(w, first, wu);
    link(last, x, vx);
    rCnt[r] += len; rLoad[r] += sumQ;
    fwd(last);
    bwd(first);
  }

  inline void begin() {
    ++epoch;
    jnIdx.clear(); jnVal.clear();
    jr.clear(); jf.clear();
    oTotal = total; oUsed = used;
  }
  inline void commit() {
    for (int i : jnIdx) {
      if (!dirtyN[i]) { dirtyN[i] = 1; dirtyNList.push_back(i); }
    }
    for (const auto& s : jr) {
      if (!dirtyR[s.r]) { dirtyR[s.r] = 1; dirtyRList.push_back(s.r); }
    }
  }
  inline void rollback() {
    const size_t m = jnIdx.size();
    EvalNode* vp = V.data();
    const int* ip = jnIdx.data();
    const EvalNode* sp = jnVal.data();
    for (size_t k = 0; k < m; k++) vp[ip[k]] = sp[k];
    for (const auto& s : jr) { rLoad[s.r] = s.load; rCnt[s.r] = s.cnt; }
    for (int k = (int)jf.size() - 1; k >= 0; k--) {
      int op = jf[k].first, r = jf[k].second;
      if (op == 1) freeR.pop_back();
      else {
        int p = -op - 1;
        if (p == (int)freeR.size()) freeR.push_back(r);
        else {
          int moved = freeR[p];
          fpos[moved] = (int)freeR.size();
          freeR.push_back(moved);
          freeR[p] = r;
        }
        fpos[r] = p;
      }
    }
    total = oTotal; used = oUsed;
  }
  void saveBest() {
    for (int i : dirtyNList) { bV[i] = V[i]; dirtyN[i] = 0; }
    dirtyNList.clear();
    for (int r : dirtyRList) { bLoad[r] = rLoad[r]; bCnt[r] = rCnt[r]; dirtyR[r] = 0; }
    dirtyRList.clear();
    bFree = freeR; bTotal = total; bUsed = used;
  }
  void restoreBest() {
    for (int i : dirtyNList) { V[i] = bV[i]; dirtyN[i] = 0; }
    dirtyNList.clear();
    for (int r : dirtyRList) { rLoad[r] = bLoad[r]; rCnt[r] = bCnt[r]; dirtyR[r] = 0; }
    dirtyRList.clear();
    freeR = bFree;
    for (int i = 0; i < (int)freeR.size(); i++) fpos[freeR[i]] = i;
    total = bTotal; used = bUsed;
  }

  int bestAfter = -1, bestCost = INF_COST, bestAc = 0, bestCb = 0;

  // Avalia inserção de c entre a e A.nx sem sqrt em >99.5% dos casos usando ambos os bounds + octógono!
  __attribute__((always_inline)) inline void considerScan(
      int a, const EvalNode& A, int Cx, int Cy, int Ce, int Cl, int Cs, int CeCs,
      int& bCost, int& bAfter, int& bAc, int& bCb) {
    int slackTw = (int)A.nxL - (int)A.F - Cs;
    int slackCost = bCost + (int)A.dn - 1;
    int slack = slackTw < slackCost ? slackTw : slackCost;
    int ubAc0 = Cl - (int)A.F;
    if (slack < ubAc0) ubAc0 = slack;
    int ubCb0 = (int)A.nxL - CeCs;
    if (slack < ubCb0) ubCb0 = slack;
    if ((ubAc0 | ubCb0) < 0) return;

    int dx1 = (int)A.x - Cx, dy1 = (int)A.y - Cy;
    int dx2 = (int)A.nxX - Cx, dy2 = (int)A.nxY - Cy;
    if (distLB(dx1, dy1) + distLB(dx2, dy2) > slack) return;

    int64_t sq1 = (int64_t)dx1 * dx1 + (int64_t)dy1 * dy1;
    if (sq1 > sqLimit(ubAc0)) return;
    int64_t sq2 = (int64_t)dx2 * dx2 + (int64_t)dy2 * dy2;
    if (sq2 > sqLimit(ubCb0)) return;

    int ac = Compact ? isqrt_round32((int32_t)sq1) : isqrt_round(sq1);
    int tc = (int)A.F + ac;
    if (tc < Ce) tc = Ce;
    int maxCb = (int)A.nxL - tc - Cs;
    int costCb = bCost + (int)A.dn - ac - 1;
    int ubCb = maxCb < costCb ? maxCb : costCb;
    if (sq2 > sqLimit(ubCb)) return;
    int cb = Compact ? isqrt_round32((int32_t)sq2) : isqrt_round(sq2);
    if (blinkLeft-- == 0) { newBlink(); return; }
    bCost = ac + cb - (int)A.dn;
    bAfter = a;
    bAc = ac;
    bCb = cb;
  }

  // Corpo inlined de avaliação de 1 vizinho (bCost em registrador, zero pointer chasing, 1 branch!)
  __attribute__((always_inline)) inline void evalOneNbr(
      int u, int d, int Cx, int Cy, int Ce, int Cl, int Cs, int CeCs, int maxQ,
#if defined(__SSE2__)
      __m128i vCxy,
#endif
      const EvalNode* __restrict vp, const int32_t* __restrict rlp,
      int& bCost, int& bAfter, int& bAc, int& bCb) {
    const EvalNode& U = vp[u];
    const int r = U.rt;
    if (r == NONE_RT || rlp[r] > maxQ) return;

    if constexpr (Compact) {
      int32_t Lmd = (int32_t)U.L - d;
      int32_t maxTc = Lmd - Cs;
      if (maxTc > Cl) maxTc = Cl;
      int32_t ubB1 = maxTc - (int32_t)U.pvF;
      int32_t ubB2 = bCost + (int32_t)U.pvDn - d - 1;
      int32_t ubB = ubB1 < ubB2 ? ubB1 : ubB2;
      ubB |= (Lmd - CeCs) >> 31;
      int32_t limB = sqLimit32(ubB);

      int32_t tc = (int32_t)U.F + d;
      int32_t tcClamp = tc > Ce ? tc : Ce;
      int32_t ubA1 = (int32_t)U.nxL - tcClamp - Cs;
      int32_t ubA2 = bCost + (int32_t)U.dn - d - 1;
      int32_t ubA = ubA1 < ubA2 ? ubA1 : ubA2;
      ubA |= (Cl - tc) >> 31;
      int32_t limA = sqLimit32(ubA);

#if defined(__SSE2__)
      __m128i vxy = _mm_loadl_epi64((const __m128i*)&U.pvX);
      __m128i vdiff = _mm_sub_epi16(vxy, vCxy);
      __m128i vsq = _mm_madd_epi16(vdiff, vdiff);
      int32_t sqB = _mm_cvtsi128_si32(vsq);
      int32_t sqA = _mm_cvtsi128_si32(_mm_srli_si128(vsq, 4));
#else
      int32_t dxB = (int32_t)U.pvX - Cx, dyB = (int32_t)U.pvY - Cy;
      int32_t sqB = dxB * dxB + dyB * dyB;
      int32_t dxA = (int32_t)U.nxX - Cx, dyA = (int32_t)U.nxY - Cy;
      int32_t sqA = dxA * dxA + dyA * dyA;
#endif
      if (__builtin_expect(((limB - sqB) & (limA - sqA)) >= 0, 0)) {
        if (sqB <= limB) {
          int ac = isqrt_round32(sqB);
          int cost = ac + d - (int)U.pvDn;
          if (cost < bCost) {
            if (blinkLeft-- == 0) { newBlink(); }
            else { bCost = cost; bAfter = U.pv; bAc = ac; bCb = d; }
          }
        }
        if (sqA <= limA) {
          int cb = isqrt_round32(sqA);
          int cost = d + cb - (int)U.dn;
          if (cost < bCost) {
            if (blinkLeft-- == 0) { newBlink(); }
            else { bCost = cost; bAfter = u; bAc = d; bCb = cb; }
          }
        }
      }
    } else {
      int Lmd = U.L - d;
      int maxTc = std::min(Cl, Lmd - Cs);
      int ubB = std::min(maxTc - U.pvF, bCost + U.pvDn - d - 1);
      if (Lmd < CeCs) ubB = -1;
      if (ubB >= 0) {
        int64_t dxB = (int64_t)U.pvX - Cx, dyB = (int64_t)U.pvY - Cy;
        int64_t sqB = dxB * dxB + dyB * dyB;
        if (sqB <= (int64_t)ubB * ((int64_t)ubB + 1)) {
          int ac = isqrt_round(sqB);
          if (blinkLeft-- == 0) { newBlink(); }
          else { bCost = ac + d - U.pvDn; bAfter = U.pv; bAc = ac; bCb = d; }
        }
      }
      int tc = U.F + d;
      if (tc <= Cl) {
        int tcClamp = tc > Ce ? tc : Ce;
        int ubA = std::min(U.nxL - tcClamp - Cs, bCost + U.dn - d - 1);
        if (ubA >= 0) {
          int64_t dxA = (int64_t)U.nxX - Cx, dyA = (int64_t)U.nxY - Cy;
          int64_t sqA = dxA * dxA + dyA * dyA;
          if (sqA <= (int64_t)ubA * ((int64_t)ubA + 1)) {
            int cb = isqrt_round(sqA);
            if (blinkLeft-- == 0) { newBlink(); }
            else { bCost = d + cb - U.dn; bAfter = u; bAc = d; bCb = cb; }
          }
        }
      }
    }
  }

  // Fallback scan com MLP de 4 rotas paralelas para esconder latência L2 de pointer chasing!
  __attribute__((noinline)) void fullScanRoutes(
      int Cx, int Cy, int Ce, int Cl, int Cs, int CeCs, int maxQ,
      int& bCost, int& bAfter, int& bAc, int& bCb) {
    const EvalNode* __restrict vp = V.data();
    const int32_t* __restrict rlp = rLoad.data();
    const int32_t* __restrict rcp = rCnt.data();

    int cur[4], end[4];
    int active = 0;
    int rNext = 0;
    auto fillSlot = [&](int s) -> bool {
      while (rNext < hiRoute) {
        int r = rNext++;
        if (rcp[r] && rlp[r] <= maxQ) {
          cur[s] = S(r);
          end[s] = T(r);
          __builtin_prefetch(vp + cur[s], 0, 3);
          return true;
        }
      }
      cur[s] = -1;
      return false;
    };

    for (int s = 0; s < 4; s++) {
      if (fillSlot(s)) active++;
    }
    while (active > 0) {
      // Prefetch do próximo nó de cada uma das 4 rotas ativas em paralelo!
      for (int s = 0; s < 4; s++) {
        int a = cur[s];
        if (a < 0) continue;
        const EvalNode& A = vp[a];
        if (A.F > Cl) {
          if (!fillSlot(s)) active--;
          continue;
        }
        int nx = A.nx;
        if (nx != end[s]) __builtin_prefetch(vp + nx, 0, 3);
        if (A.nxL >= CeCs) considerScan(a, A, Cx, Cy, Ce, Cl, Cs, CeCs, bCost, bAfter, bAc, bCb);
        if (nx == end[s]) {
          if (!fillSlot(s)) active--;
        } else {
          cur[s] = nx;
        }
      }
    }
  }

  bool findInsertion(int c, bool initMode = false) {
    int bCost = INF_COST, bAfter = -1, bAc = 0, bCb = 0;
    const EvalNode& C = V[c];
    const StaticNode& SC = ST[c];
    const int Cx = C.x, Cy = C.y, Ce = SC.e, Cl = SC.l, Cs = C.s;
    const int CeCs = Ce + Cs;
    const int maxQ = Q - SC.q;
    const Nbr* __restrict nb = &nbr[(size_t)c * K];
    const int lim = std::min(P.gran, K);
    const EvalNode* __restrict vp = V.data();
    const int32_t* __restrict rlp = rLoad.data();

#if defined(__SSE2__)
    const __m128i vCxy = _mm_set_epi16(0, 0, 0, 0, (int16_t)Cy, (int16_t)Cx, (int16_t)Cy, (int16_t)Cx);
#endif

    // Loop principal com prefetcht0 incondicional (sem branch k+6 < lim!)
    const int preEnd = lim - 6;
    int k = 1;
    for (; k < preEnd; k++) {
      __builtin_prefetch(vp + nb[k + 6].u, 0, 3);
      evalOneNbr(nb[k].u, nb[k].d, Cx, Cy, Ce, Cl, Cs, CeCs, maxQ,
#if defined(__SSE2__)
                 vCxy,
#endif
                 vp, rlp, bCost, bAfter, bAc, bCb);
    }
    for (; k < lim; k++) {
      evalOneNbr(nb[k].u, nb[k].d, Cx, Cy, Ce, Cl, Cs, CeCs, maxQ,
#if defined(__SSE2__)
                 vCxy,
#endif
                 vp, rlp, bCost, bAfter, bAc, bCb);
    }

    if (__builtin_expect(bAfter >= 0, 1)) {
      bestAfter = bAfter; bestCost = bCost; bestAc = bAc; bestCb = bCb;
      return true;
    }
    if (used < maxRoutes) {
      if (initMode) ensureFreeRouteForInit();
      bestAfter = S(freeR.back());
      bestAc = d0[c];
      bestCb = d0[c];
      return true;
    }
    if (rng.real() < P.scan) {
      const int preEnd2 = K - 6;
      int k2 = lim;
      for (; k2 < preEnd2; k2++) {
        __builtin_prefetch(vp + nb[k2 + 6].u, 0, 3);
        evalOneNbr(nb[k2].u, nb[k2].d, Cx, Cy, Ce, Cl, Cs, CeCs, maxQ,
#if defined(__SSE2__)
                   vCxy,
#endif
                   vp, rlp, bCost, bAfter, bAc, bCb);
      }
      for (; k2 < K; k2++) {
        evalOneNbr(nb[k2].u, nb[k2].d, Cx, Cy, Ce, Cl, Cs, CeCs, maxQ,
#if defined(__SSE2__)
                   vCxy,
#endif
                   vp, rlp, bCost, bAfter, bAc, bCb);
      }
      if (bAfter < 0 && rng.real() < P.scan) {
        fullScanRoutes(Cx, Cy, Ce, Cl, Cs, CeCs, maxQ, bCost, bAfter, bAc, bCb);
      }
    }
    bestAfter = bAfter; bestCost = bCost; bestAc = bAc; bestCb = bCb;
    return bAfter >= 0;
  }

  // ---- busca local granular ----
  inline int prefLoad(int a) const {
    int w = 0;
    while (isCust(a)) { w += ST[a].q; a = V[a].pv; }
    return w;
  }

  inline bool try2opt(int a, int d, int ad) {
    const EvalNode& A = V[a];
    const EvalNode& Dd = V[d];
    int r1 = A.rt, r2 = Dd.rt;
    if (r1 == r2 || r1 == NONE_RT || r2 == NONE_RT) return false;
    if (A.F + ad > Dd.L) return false;
    int ubCost = A.dn + Dd.pvDn - ad - 1;
    int ubTw = A.nxL - Dd.pvF;
    int ub = ubCost < ubTw ? ubCost : ubTw;
    if (ub < 0) return false;
    int64_t dx = (int64_t)Dd.pvX - A.nxX, dy = (int64_t)Dd.pvY - A.nxY;
    int64_t sq = dx * dx + dy * dy;
    if (sq > sqLimit(ub)) return false;
    int b = A.nx, c = Dd.pv;
    int p1 = prefLoad(a), p2 = prefLoad(c), s1 = rLoad[r1] - p1, s2 = rLoad[r2] - p2;
    if (p1 + s2 > Q || p2 + s1 > Q) return false;
    int cb = Compact ? isqrt_round32((int32_t)sq) : isqrt_round(sq);
    int delta = ad + cb - A.dn - Dd.pvDn;
    int t1 = T(r1), t2 = T(r2), l1 = V[t1].pv, l2 = V[t2].pv;
    bool e1 = (b == t1);
    touch(a); touch(c); touch(t1); touch(t2); touchR(r1); touchR(r2);
    int m1 = 0, m2 = 0;
    for (int v = d; v != t2; v = V[v].nx) { touch(v); V[v].rt = (IdxT)r1; m2++; }
    if (!e1) { for (int v = b; v != t1; v = V[v].nx) { touch(v); V[v].rt = (IdxT)r2; m1++; } }
    link(a, d, ad);
    link(l2, t1, V[l2].dn);
    if (!e1) {
      link(c, b, cb);
      link(l1, t2, V[l1].dn);
    } else {
      link(c, t2, cb);
    }
    total += delta;
    rCnt[r1] += m2 - m1; rLoad[r1] = p1 + s2;
    rCnt[r2] += m1 - m2; rLoad[r2] = p2 + s1;
    fwd(a); fwd(c);
    bwd(d); bwd(e1 ? t2 : b);
    if (rCnt[r2] == 0) { used--; freeAdd(r2); }
    return true;
  }

  inline bool tryMoveBody(int u, int w, int wu, int wF, int wDn, int xL, int xX, int xY, int r) {
    const EvalNode& U = V[u];
    const StaticNode& SU = ST[u];
    int load = rLoad[r] + SU.q;
    int t = wF + wu;
    if (t < SU.e) t = SU.e;
    int ft = t + U.s;
    if (ft > xL) return false; // Corte exato para todos os len >= 1!
    const int baseSub = U.pvDn + wDn - wu;
    const int p = U.pv;
    const int pX = U.pvX, pY = U.pvY;
    int bestLen = 0, best = 0, bestVx = 0;
    int seg[8];

    seg[0] = u;
    int nv = U.nx;
    {
      int ubTw = xL - ft;
      int ubCost = baseSub + U.dn - 1;
      int ubVx = ubTw < ubCost ? ubTw : ubCost;
      if (ubVx >= 0) {
        int dx = (int)U.x - xX, dy = (int)U.y - xY;
        int64_t sqVx = (int64_t)dx * dx + (int64_t)dy * dy;
        if (sqVx <= sqLimit(ubVx)) {
          int dxp = pX - (int)U.nxX, dyp = pY - (int)U.nxY;
          int64_t sqPnv = (p > n && nv > n) ? 0 : ((int64_t)dxp * dxp + (int64_t)dyp * dyp);
          int lbVx = distLB(dx, dy);
          int ubPnvLB = baseSub + U.dn - lbVx - 1;
          if (ubPnvLB >= 0 && sqPnv <= sqLimit(ubPnvLB)) {
            int vx = Compact ? isqrt_round32((int32_t)sqVx) : isqrt_round(sqVx);
            int ubPnv = baseSub + U.dn - vx - 1;
            if (ubPnv >= 0 && sqPnv <= sqLimit(ubPnv)) {
              int pnv = (sqPnv == 0) ? 0 : (Compact ? isqrt_round32((int32_t)sqPnv) : isqrt_round(sqPnv));
              int delta = pnv + vx - baseSub - U.dn;
              if (delta < 0) { best = delta; bestLen = 1; bestVx = vx; }
            }
          }
        }
      }
    }
    if (P.seg > 1 && isCust(nv)) {
      const StaticNode& SN = ST[nv];
      load += SN.q;
      if (load <= Q) {
        t = ft + U.dn;
        if (t < SN.e) t = SN.e;
        if (t <= SN.l) {
          int v = nv;
          for (int len = 2; len <= P.seg; len++) {
            seg[len - 1] = v;
            const EvalNode& Vn = V[v];
            int nnv = Vn.nx;
            int ft2 = t + Vn.s;
            if (ft2 > xL) break;
            int ubTw2 = xL - ft2;
            int ubCost2 = best + baseSub + Vn.dn - 1;
            int ubVx2 = ubTw2 < ubCost2 ? ubTw2 : ubCost2;
            if (ubVx2 >= 0) {
              int dx2 = (int)Vn.x - xX, dy2 = (int)Vn.y - xY;
              int64_t sqVx2 = (int64_t)dx2 * dx2 + (int64_t)dy2 * dy2;
              if (sqVx2 <= sqLimit(ubVx2)) {
                int dxp2 = pX - (int)Vn.nxX, dyp2 = pY - (int)Vn.nxY;
                int64_t sqPnv2 = (p > n && nnv > n) ? 0 : ((int64_t)dxp2 * dxp2 + (int64_t)dyp2 * dyp2);
                int lbVx2 = distLB(dx2, dy2);
                int ubPnvLB2 = best + baseSub + Vn.dn - lbVx2 - 1;
                if (ubPnvLB2 >= 0 && sqPnv2 <= sqLimit(ubPnvLB2)) {
                  int vx2 = Compact ? isqrt_round32((int32_t)sqVx2) : isqrt_round(sqVx2);
                  int ubPnv2 = best + baseSub + Vn.dn - vx2 - 1;
                  if (ubPnv2 >= 0 && sqPnv2 <= sqLimit(ubPnv2)) {
                    int pnv2 = (sqPnv2 == 0) ? 0 : (Compact ? isqrt_round32((int32_t)sqPnv2) : isqrt_round(sqPnv2));
                    int delta2 = pnv2 + vx2 - baseSub - Vn.dn;
                    if (delta2 < best) { best = delta2; bestLen = len; bestVx = vx2; }
                  }
                }
              }
            }
            if (len == P.seg || !isCust(nnv)) break;
            const StaticNode& SNN = ST[nnv];
            load += SNN.q;
            if (load > Q) break;
            t = ft2 + Vn.dn;
            if (t < SNN.e) t = SNN.e;
            if (t > SNN.l) break;
            v = nnv;
          }
        }
      }
    }
    if (!bestLen) return false;
    removeSegment(seg[0], seg[bestLen - 1]);
    insertSegmentAfter(seg, bestLen, w, wu, bestVx);
    return true;
  }

  inline bool tryMoveAfter(int u, int w, int wu) {
    const EvalNode& W = V[w];
    int r = W.rt, ru = V[u].rt;
    if (r == NONE_RT || ru == NONE_RT || r == ru) return false;
    const StaticNode& SU = ST[u];
    if (rLoad[r] + SU.q > Q) return false;
    int t = W.F + wu;
    if (t > SU.l) return false;
    if (t < SU.e) t = SU.e;
    if (t + V[u].s > W.nxL) return false;
    return tryMoveBody(u, w, wu, W.F, W.dn, W.nxL, W.nxX, W.nxY, r);
  }

  inline bool tryMoveBefore(int u, int v) {
    const EvalNode& Vv = V[v];
    int r = Vv.rt, ru = V[u].rt;
    if (r == NONE_RT || ru == NONE_RT || r == ru) return false;
    const StaticNode& SU = ST[u];
    if (rLoad[r] + SU.q > Q) return false;
    const EvalNode& U = V[u];
    int ubWu1 = SU.l - Vv.pvF;
    int ubWu2 = Vv.L - Vv.pvF - U.s;
    int ubWu = ubWu1 < ubWu2 ? ubWu1 : ubWu2;
    if (ubWu < 0 || SU.e + U.s > Vv.L) return false;
    int dx = (int)Vv.pvX - U.x, dy = (int)Vv.pvY - U.y;
    int64_t sqWu = (int64_t)dx * dx + (int64_t)dy * dy;
    if (sqWu > sqLimit(ubWu)) return false;
    int wu = Compact ? isqrt_round32((int32_t)sqWu) : isqrt_round(sqWu);
    return tryMoveBody(u, Vv.pv, wu, Vv.pvF, Vv.pvDn, Vv.L, Vv.x, Vv.y, r);
  }

  // Cross-exchange com filtro geométrico pré-ST, cache local dos segmentos A/B (zero load no loop 3x3!)
  // e eliminação de sqrt via lower bound de d1 antes de calcular d1!
  inline bool tryCross(int u, int v, int uv) {
    const EvalNode& U = V[u];
    const EvalNode& Vv = V[v];
    int r1 = U.rt, r2 = Vv.rt;
    if (r1 == NONE_RT || r2 == NONE_RT || r1 == r2) return false;
    int x = U.nx;
    if (!isCust(x)) return false;
    int dnu = U.dn, dnpv = Vv.pvDn;
    int ubPvx = (dnu > dnpv ? dnu : dnpv) + dnu + dnpv - uv - 1;
    if (ubPvx < 0) return false;
    int dx0 = (int)Vv.pvX - U.nxX, dy0 = (int)Vv.pvY - U.nxY;
    int64_t sqPvx = (int64_t)dx0 * dx0 + (int64_t)dy0 * dy0;
    if (sqPvx > sqLimit(ubPvx)) return false;
    const StaticNode& SV = ST[v];
    if (U.F + uv > SV.l) return false;
    const StaticNode& SX = ST[x];
    int ubTwPvx = SX.l - Vv.pvF;
    if (ubTwPvx < 0 || sqPvx > sqLimit(ubTwPvx)) return false;
    int pvx = Compact ? isqrt_round32((int32_t)sqPvx) : isqrt_round(sqPvx);
    int pv = Vv.pv;

    // Cache local de B[0..nb-1] e A[0..na-1]: ZERO acesso a V[] no loop 3x3!
    int B[3], tB[3], qB[3], bDn[3], bX[3], bY[3], bNxL[3], bNxX[3], bNxY[3];
    int nb = 0;
    {
      int t = U.F + uv, q = 0;
      int z = v;
      // Primeiro nó z == v já está em Vv e SV!
      if (t < SV.e) t = SV.e;
      t += Vv.s; q = SV.q;
      B[0] = v; tB[0] = t; qB[0] = q;
      bDn[0] = Vv.dn; bX[0] = Vv.x; bY[0] = Vv.y;
      bNxL[0] = Vv.nxL; bNxX[0] = Vv.nxX; bNxY[0] = Vv.nxY;
      nb = 1;
      t += Vv.dn; z = Vv.nx;
      while (nb < 3 && isCust(z)) {
        const StaticNode& SZ = ST[z];
        if (t < SZ.e) t = SZ.e;
        if (t > SZ.l) break;
        const EvalNode& Z = V[z];
        t += Z.s; q += SZ.q;
        B[nb] = z; tB[nb] = t; qB[nb] = q;
        bDn[nb] = Z.dn; bX[nb] = Z.x; bY[nb] = Z.y;
        bNxL[nb] = Z.nxL; bNxX[nb] = Z.nxX; bNxY[nb] = Z.nxY;
        nb++;
        t += Z.dn; z = Z.nx;
      }
    }

    int A[3], tA[3], qA[3], aDn[3], aX[3], aY[3], aNxL[3], aNxX[3], aNxY[3];
    int na = 0;
    {
      int t = Vv.pvF + pvx, q = 0;
      for (int z = x; na < 3 && isCust(z); ) {
        const StaticNode& SZ = (na == 0) ? SX : ST[z];
        if (t < SZ.e) t = SZ.e;
        if (t > SZ.l) break;
        const EvalNode& Z = V[z];
        t += Z.s; q += SZ.q;
        A[na] = z; tA[na] = t; qA[na] = q;
        aDn[na] = Z.dn; aX[na] = Z.x; aY[na] = Z.y;
        aNxL[na] = Z.nxL; aNxX[na] = Z.nxX; aNxY[na] = Z.nxY;
        na++;
        t += Z.dn; z = Z.nx;
      }
    }
    if (!na) return false;

    const int load1 = rLoad[r1], load2 = rLoad[r2];
    const int baseFixed = dnu + dnpv - uv - pvx;
    int best = 0, bi = 0, bj = 0, bestD1 = 0, bestD2 = 0;
    for (int i = 0; i < na; i++) {
      int qa = qA[i], dnal = aDn[i], tAi = tA[i];
      int Lan = aNxL[i], anX = aNxX[i], anY = aNxY[i];
      int alX = aX[i], alY = aY[i];
      for (int j = 0; j < nb; j++) {
        int qb = qB[j];
        if (load1 - qa + qb > Q || load2 - qb + qa > Q) continue;
        int budget = best + baseFixed + dnal + bDn[j];
        if (budget <= 0) continue;
        int ub1 = Lan - tB[j];
        if (budget - 1 < ub1) ub1 = budget - 1;
        int ub2Max = bNxL[j] - tAi;
        if (budget - 1 < ub2Max) ub2Max = budget - 1;
        if ((ub1 | ub2Max) < 0) continue;

        int dx1 = bX[j] - anX, dy1 = bY[j] - anY;
        int dx2 = alX - bNxX[j], dy2 = alY - bNxY[j];
        if (distLB(dx1, dy1) + distLB(dx2, dy2) >= budget) continue;

        int64_t sq1 = (int64_t)dx1 * dx1 + (int64_t)dy1 * dy1;
        if (sq1 > sqLimit(ub1)) continue;
        int64_t sq2 = (int64_t)dx2 * dx2 + (int64_t)dy2 * dy2;
        if (sq2 > sqLimit(ub2Max)) continue;

        int d1 = Compact ? isqrt_round32((int32_t)sq1) : isqrt_round(sq1);
        int ub2 = bNxL[j] - tAi;
        int rem = budget - d1 - 1;
        if (rem < ub2) ub2 = rem;
        if (sq2 > sqLimit(ub2)) continue;
        int d2 = Compact ? isqrt_round32((int32_t)sq2) : isqrt_round(sq2);
        best = d1 + d2 - baseFixed - dnal - bDn[j];
        bi = i + 1; bj = j + 1; bestD1 = d1; bestD2 = d2;
      }
    }
    if (!bi) return false;
    removeSegment(A[0], A[bi - 1]);
    removeSegment(B[0], B[bj - 1]);
    insertSegmentAfter(B, bj, u, uv, bestD1);
    insertSegmentAfter(A, bi, pv, pvx, bestD2);
    return true;
  }

  bool tryIntra(int u, int w, int wuKnown) {
    int r = V[u].rt;
    if (r == NONE_RT || V[w].rt != r || w == u || V[u].pv == w) return false;
    int p = V[u].pv, x = V[u].nx, y = V[w].nx;
    int wu = wuKnown >= 0 ? wuKnown : dist(w, u);
    int px = (p > n && x > n) ? 0 : dist(p, x);
    int uy = dist(u, y);
    int delta = px + wu + uy - V[p].dn - V[u].dn - V[w].dn;
    if (delta >= 0) return false;
    bool wFirst = (V[w].F - V[w].s) < (V[u].F - V[u].s);
    if (wFirst) {
      int t = V[w].F + wu;
      if (t < ST[u].e) t = ST[u].e;
      if (t > ST[u].l) return false;
      t += V[u].s + uy;
      int prev = u;
      for (int z = y; z != u; z = V[z].nx) {
        const StaticNode& SZ = ST[z];
        if (t < SZ.e) t = SZ.e;
        if (t > SZ.l) return false;
        const EvalNode& Z = V[z];
        t += Z.s + (Z.nx == u ? 0 : Z.dn);
        prev = z;
      }
      int px2 = (prev == p) ? px : dist(prev, x);
      if (t + px2 > V[x].L) return false;
    } else {
      int t = V[p].F + px;
      for (int z = x; ; z = V[z].nx) {
        const StaticNode& SZ = ST[z];
        if (t < SZ.e) t = SZ.e;
        if (t > SZ.l) return false;
        const EvalNode& Z = V[z];
        t += Z.s;
        if (z == w) break;
        if (!isCust(Z.nx)) return false;
        t += Z.dn;
      }
      t += wu;
      if (t < ST[u].e) t = ST[u].e;
      if (t > ST[u].l) return false;
      if (t + V[u].s + uy > V[y].L) return false;
    }
    remove(u);
    insertAfterKnown(u, w, wu, uy);
    return true;
  }

  void localSearch(const vector<int>& who) {
    int lim = std::min(P.lsk + 1, K);
    const EvalNode* vp = V.data();
    for (int u : who) {
      int ru = vp[u].rt;
      if (ru == NONE_RT) continue;
      const Nbr* nb = &nbr[(size_t)u * K];
      for (int k = 1; k < lim; k++) {
        if (k + 3 < lim) __builtin_prefetch(vp + nb[k + 3].u, 0, 3);
        int v = nb[k].u;
        int rv = vp[v].rt;
        if (rv == NONE_RT) continue;
        int d = nb[k].d;
        if (rv == ru) {
          if (P.intra) {
            if (tryIntra(u, v, d) || tryIntra(u, vp[v].pv, -1)) ru = vp[u].rt;
          }
          continue;
        }
        if (try2opt(u, v, d) || try2opt(v, u, d)) { ru = vp[u].rt; continue; }
        if (tryMoveAfter(u, v, d) || tryMoveBefore(u, v)) { ru = vp[u].rt; continue; }
        if (tryMoveAfter(v, u, d) || tryMoveBefore(v, u)) { ru = vp[u].rt; continue; }
        if (P.cross && (tryCross(u, v, d) || tryCross(v, u, d))) { ru = vp[u].rt; continue; }
      }
    }
  }

  void sortOrderByKeys(int m) {
    if (m <= 32) {
      uint64_t* a = sortKeys.data();
      for (int i = 1; i < m; i++) {
        uint64_t key = a[i];
        int j = i - 1;
        while (j >= 0 && a[j] > key) { a[j + 1] = a[j]; j--; }
        a[j + 1] = key;
      }
    } else {
      std::sort(sortKeys.begin(), sortKeys.end());
    }
    for (int i = 0; i < m; i++) order[i] = tmpOrder[(uint32_t)sortKeys[i]];
  }

  void recreate(bool initMode = false) {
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
      tmpOrder.assign(order.begin(), order.end());
      sortKeys.resize(m);
      for (int i = 0; i < m; i++) {
        int c = tmpOrder[i];
        const StaticNode& SC = ST[c];
        int32_t kv = mode == 1 ? -SC.q : mode == 2 ? -d0[c] : mode == 3 ? d0[c] : mode == 4 ? SC.e : mode == 5 ? -SC.l : (SC.l - SC.e);
        uint32_t uk = (uint32_t)kv ^ 0x80000000u;
        sortKeys[i] = ((uint64_t)uk << 32) | (uint32_t)i;
      }
      sortOrderByKeys(m);
    }
    for (int c : order) {
      if (findInsertion(c, initMode)) insertAfterKnown(c, bestAfter, bestAc, bestCb);
      else absent.push_back(c);
    }
  }

  void ruin() {
    if (P.ext) scar.clear();
    double avg = used ? (double)(n - absent.size()) / used : 1;
    double lsmax = std::min(P.lmax, avg);
    double ksmax = 4.0 * P.cbar / (1.0 + lsmax) - 1.0;
    int ks = (int)(1 + rng.real() * ksmax);
    int seed = (!absent.empty() && rng.real() < P.aseed) ? absent[rng.below((int)absent.size())] : 1 + rng.below(n);
    int done = 0;
    const Nbr* nb = &nbr[(size_t)seed * K];
    int buf[256];
    for (int k = 0; k < K && done < ks; k++) {
      int c = nb[k].u, r = V[c].rt;
      if (r == NONE_RT || ruined[r] == epoch) continue;
      ruined[r] = epoch;
      done++;
      int m = rCnt[r];
      int lt = (int)(1 + rng.real() * std::min((double)m, lsmax));
      int keep = 0;
      if (lt < m && rng.real() < P.split) {
        keep = 1;
        while (lt + keep < m && rng.real() > P.beta) keep++;
      }
      int len = lt + keep;
      int back = rng.below(len), st = c;
      for (int i = 0; i < back && isCust(V[st].pv); i++) st = V[st].pv;
      int head = 128, tail = 128;
      if (len <= 120) {
        for (int i = 0, v = st; i < len && isCust(v); i++, v = V[v].nx) buf[tail++] = v;
        for (int v = V[st].pv; tail - head < len && isCust(v); v = V[v].pv) buf[--head] = v;
        int sz = tail - head;
        int kf = keep ? rng.below(len - keep + 1) : 0;
        if (!keep) {
          if (P.ext) { int a = V[buf[head]].pv; if (isCust(a)) scar.push_back(a); }
          removeSegment(buf[head], buf[tail - 1]);
          for (int i = head; i < tail; i++) absent.push_back(buf[i]);
        } else {
          if (kf > 0) {
            int e1 = std::min(kf, sz);
            if (P.ext) { int a = V[buf[head]].pv; if (isCust(a)) scar.push_back(a); }
            removeSegment(buf[head], buf[head + e1 - 1]);
            for (int i = 0; i < e1; i++) absent.push_back(buf[head + i]);
          }
          int s2 = kf + keep;
          if (s2 < sz) {
            if (P.ext) { int a = V[buf[head + s2]].pv; if (isCust(a)) scar.push_back(a); }
            removeSegment(buf[head + s2], buf[tail - 1]);
            for (int i = s2; i < sz; i++) absent.push_back(buf[head + i]);
          }
        }
      } else {
        vector<int> cand;
        cand.reserve(len);
        for (int i = 0, v = st; i < len && isCust(v); i++, v = V[v].nx) cand.push_back(v);
        for (int v = V[st].pv; (int)cand.size() < len && isCust(v); v = V[v].pv) cand.insert(cand.begin(), v);
        int kf = keep ? rng.below(len - keep + 1) : 0;
        for (int i = 0; i < (int)cand.size(); i++)
          if (!keep || i < kf || i >= kf + keep) {
            int a = V[cand[i]].pv;
            if (P.ext && isCust(a)) scar.push_back(a);
            remove(cand[i]);
            absent.push_back(cand[i]);
          }
      }
    }
  }

  // Ejeção de trecho curto com cálculo lazy de ac + exploração direta dos campos espelhados em U
  bool tryEject(int c, const vector<uint32_t>& cnt, vector<int>& out) {
    const uint64_t cntc = cnt[c];
    uint64_t bestW = cntc;
    int ba = -1, bk = 0, ties = 0;
    int lim = std::min(P.gran, K);
    const EvalNode& C = V[c];
    const StaticNode& SC = ST[c];
    const int Cx = C.x, Cy = C.y, Ce = SC.e, Cl = SC.l, Cs = C.s, qc = SC.q;
    const Nbr* nb = &nbr[(size_t)c * K];
    const EvalNode* __restrict vp = V.data();
    const uint32_t* __restrict cp = cnt.data();

    auto evalAnchor = [&](int a, int firstV, int aF, int aX, int aY, int acKnown, int baseLoad) {
      if (!isCust(firstV) || cp[firstV] > bestW || cp[firstV] >= cntc) return;
      int ac = acKnown;
      int64_t sqAc = 0;
      int lbAc = acKnown;
      if (ac < 0) {
        int ubAc = Cl - aF;
        if (ubAc < 0) return;
        int dx = aX - Cx, dy = aY - Cy;
        lbAc = distLB(dx, dy);
        if (lbAc > ubAc) return;
        sqAc = (int64_t)dx * dx + (int64_t)dy * dy;
        if (sqAc > sqLimit(ubAc)) return;
      } else {
        if (aF + ac > Cl) return;
      }
      int tcLB = aF + lbAc;
      if (tcLB < Ce) tcLB = Ce;
      int tcCsLB = tcLB + Cs;
      uint64_t w = 0;
      int load = baseLoad;
      for (int k = 1, v = firstV; k <= P.elen && isCust(v); k++, v = vp[v].nx) {
        w += cp[v]; load -= ST[v].q;
        if (w > bestW || w >= cntc) break;
        if (load > Q) continue;
        const EvalNode& Vv = vp[v];
        int ubCbLB = (int)Vv.nxL - tcCsLB;
        if (ubCbLB < 0) continue;
        int64_t dx = (int64_t)Vv.nxX - Cx, dy = (int64_t)Vv.nxY - Cy;
        int64_t sqCb = dx * dx + dy * dy;
        if (sqCb > sqLimit(ubCbLB)) continue;
        if (ac < 0) {
          ac = Compact ? isqrt_round32((int32_t)sqAc) : isqrt_round(sqAc);
          if (aF + ac > Cl) break;
        }
        int tc = aF + ac;
        if (tc < Ce) tc = Ce;
        int ubCb = (int)Vv.nxL - tc - Cs;
        if (sqCb > sqLimit(ubCb)) continue;
        if (w < bestW) { bestW = w; ties = 0; }
        if (w == bestW && rng.below(++ties) == 0) { ba = a; bk = k; }
        break;
      }
    };

    for (int z = 1; z < lim; z++) {
      if (z + 4 < lim) __builtin_prefetch(vp + nb[z + 4].u, 0, 3);
      int u = nb[z].u;
      const EvalNode& U = vp[u];
      int r = U.rt;
      if (r == NONE_RT) continue;
      int d_cu = nb[z].d;
      int baseLoad = rLoad[r] + qc;
      int p1 = U.pv;
      // 1) a = pv[pv[u]] (só se p1 é cliente e cp[p1] tem chance!)
      if (isCust(p1)) {
        if (cp[p1] <= bestW && cp[p1] < cntc) {
          const EvalNode& P1 = vp[p1];
          evalAnchor(P1.pv, p1, P1.pvF, P1.pvX, P1.pvY, -1, baseLoad);
        }
        // 2) a = pv[u] (zero leitura de vp[p1] — tudo já está em U!)
        evalAnchor(p1, u, U.pvF, U.pvX, U.pvY, -1, baseLoad);
        // 3) a = u (ac = d_cu conhecido, zero leitura extra!)
        evalAnchor(u, U.nx, U.F, U.x, U.y, d_cu, baseLoad);
      } else {
        // p1 é S(r): testa a = S(r), a = u, a = nx[u] (exatamente os 3 a partir de a0=S(r))
        evalAnchor(p1, u, U.pvF, U.pvX, U.pvY, -1, baseLoad);
        evalAnchor(u, U.nx, U.F, U.x, U.y, d_cu, baseLoad);
        int nx = U.nx;
        if (isCust(nx)) {
          const EvalNode& NX = vp[nx];
          evalAnchor(nx, NX.nx, NX.F, NX.x, NX.y, -1, baseLoad);
        }
      }
    }
    if (ba < 0) return false;
    int first = V[ba].nx, last = first;
    out.push_back(first);
    for (int k = 1; k < bk; k++) { last = V[last].nx; out.push_back(last); }
    removeSegment(first, last);
    insertAfter(c, ba);
    return true;
  }

#ifdef DEBUG_INV
  void checkInvariants() const {
    long long tot = 0;
    int ucnt = 0;
    for (int r = 0; r < hiRoute; r++) {
      if (!rCnt[r]) continue;
      ucnt++;
      int cnt = 0, load = 0;
      int cur = S(r), t = T(r);
      if (V[cur].F != depot.e) { fprintf(stderr, "INV FAIL S(r).F\n"); exit(9); }
      while (cur != t) {
        int nx = V[cur].nx;
        int d = (cur > n && nx > n) ? 0 : dist(cur, nx);
        if (V[cur].dn != d || V[nx].pv != cur || V[nx].pvDn != d) { fprintf(stderr, "INV FAIL link %d->%d\n", cur, nx); exit(9); }
        if (V[cur].nxL != V[nx].L || V[cur].nxX != V[nx].x || V[cur].nxY != V[nx].y) { fprintf(stderr, "INV FAIL nx-mirror %d->%d\n", cur, nx); exit(9); }
        if (V[nx].pvF != V[cur].F || V[nx].pvX != V[cur].x || V[nx].pvY != V[cur].y) { fprintf(stderr, "INV FAIL pv-mirror %d->%d\n", cur, nx); exit(9); }
        tot += d;
        if (isCust(nx)) {
          cnt++; load += ST[nx].q;
          int expF = std::max((int)V[cur].F + d, (int)ST[nx].e) + V[nx].s;
          if (V[nx].F != expF || V[nx].F - V[nx].s > ST[nx].l) { fprintf(stderr, "INV FAIL F at %d (%d vs %d)\n", nx, V[nx].F, expF); exit(9); }
        }
        cur = nx;
      }
      if (cnt != rCnt[r] || load != rLoad[r]) { fprintf(stderr, "INV FAIL rt %d\n", r); exit(9); }
      int cur2 = t;
      while (cur2 != S(r)) {
        int pv = V[cur2].pv;
        if (isCust(pv)) {
          int expL = std::min((int)ST[pv].l, (int)V[cur2].L - (int)V[pv].dn - (int)V[pv].s);
          if (V[pv].L != expL) { fprintf(stderr, "INV FAIL L at %d (%d vs %d)\n", pv, V[pv].L, expL); exit(9); }
        }
        cur2 = pv;
      }
    }
    if (tot != total || ucnt != used) { fprintf(stderr, "INV FAIL tot/used %lld/%lld %d/%d\n", tot, total, ucnt, used); exit(9); }
  }
#endif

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
        if (c < 1 || c > n || V[inv[c]].rt != NONE_RT) continue;
        if (last < 0) { ensureFreeRouteForInit(); last = S(freeR.back()); }
        insertAfter(inv[c], last);
        last = inv[c];
      }
    }
    commit();
    absent.clear();
    for (int c = 1; c <= n; c++)
      if (V[c].rt == NONE_RT) absent.push_back(c);
  }

  void print() {
    int k = 1;
    for (int r = 0; r < hiRoute; r++) {
      if (!rCnt[r]) continue;
      printf("Route #%d:", k++);
      for (int v = V[S(r)].nx; v != T(r); v = V[v].nx) printf(" %d", orig[v]);
      printf("\n");
    }
    printf("Cost %lld\n", total);
  }

  void solve(double limit, const std::map<std::string, std::string>& opt) {
    buildNeighbors();
    init();
    if (opt.count("init")) readInit(opt.at("init").c_str());
    if (!absent.empty()) {
      begin();
      recreate(true);
      commit();
    }
    saveBest();
    long long sumq = 0;
    for (int c = 1; c <= n; c++) sumq += ST[c].q;
    int lb = (int)((sumq + Q - 1) / Q);
    long long it = 0;
    fprintf(stderr, "inicio: rotas=%d dist=%lld lb=%d t=%.2f\n", used, total, lb, elapsed());
    double nextLog = 0;

    // ---- fase 1: frota ----
    if (!opt.count("init") && P.fleet > 0 && used > lb) {
      vector<uint32_t> absCnt(n + 1, 0);
      absW = &absCnt;
      auto dropRoute = [&] {
        int pick = -1;
        double val = 1e300;
        for (int r = 0; r < hiRoute; r++) {
          if (!rCnt[r]) continue;
          double v = 0;
          for (int c = V[S(r)].nx; c != T(r); c = V[c].nx) v += absCnt[c];
          v += 1e-3 * rCnt[r] + 1e-6 * rng.real();
          if (v < val) val = v, pick = r;
        }
        begin();
        int first = V[S(pick)].nx, last = V[T(pick)].pv;
        for (int c = first; c != T(pick); c = V[c].nx) absent.push_back(c);
        removeSegment(first, last);
        commit();
        maxRoutes = used;
      };
      double lastGain = elapsed();
      double db = P.blink, dc = P.cbar, dl = P.lmax;
      setPhase(P.fblink, P.fcbar, P.flmax);
      int dg = P.gran; P.gran = P.fgran;
      maxRoutes = used;
      dropRoute();
      vector<int> oldAbs, out;
      oldAbs.reserve(n); out.reserve(256);
      int bestAbs = 1 << 30;
      while (!absent.empty()) {
        if ((it & 127) == 0) {
          double t = elapsed();
          if (g_stop || t > limit * P.fleet || t - lastGain > limit * P.stall) break;
          if (t > nextLog) {
            nextLog = t + limit / 20;
            fprintf(stderr, "frota: rotas=%d ausentes=%zu it=%lld t=%.1f\n", used, absent.size(), it, t);
          }
        }
        it++;
        oldAbs = absent;
        begin();
        ruin();
        recreate(false);
        if (P.eject > 0 && !absent.empty()) {
          still.clear(); out.clear();
          for (int c : absent)
            if (!tryEject(c, absCnt, out)) still.push_back(c);
          still.insert(still.end(), out.begin(), out.end());
          absent.swap(still);
        }
        if (P.fls) localSearch(order);
#ifdef DEBUG_INV
        if ((it & 63) == 0) checkInvariants();
#endif
        uint64_t sn = 0, so = 0;
        for (int c : absent) sn += absCnt[c];
        for (int c : oldAbs) so += absCnt[c];
        bool accept = absent.size() < oldAbs.size() || sn < so || (sn == so && (P.facc > 0 || absent.size() == oldAbs.size()));
        for (int c : absent) absCnt[c]++;
        if (P.fdecay > 0 && it % (long long)(P.fdecay * n) == 0)
          for (auto& v : absCnt) v >>= 1;
        if (accept) commit();
        else { rollback(); absent = oldAbs; }
        if ((int)absent.size() < bestAbs) { bestAbs = (int)absent.size(); if (bestAbs < 20) lastGain = elapsed(); }
        if (absent.empty()) {
          saveBest();
          lastGain = elapsed();
          bestAbs = 1 << 30;
          if (used <= lb) break;
          dropRoute();
        }
      }
      setPhase(db, dc, dl);
      P.gran = dg;
      absW = nullptr;
      restoreBest();
      absent.clear();
      fprintf(stderr, "frota: fim rotas=%d dist=%lld it=%lld t=%.1f\n", used, total, it, elapsed());
    }

    // ---- fase 2: distância ----
    saveBest();
    maxRoutes = used;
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
        if (t > nextLog) {
          nextLog = t + limit / 20;
          fprintf(stderr, "dist: rotas=%d melhor=%lld atual=%lld it=%lld t=%.1f\n", bUsed, bTotal, total, it2, t);
        }
      }
      it2++;
      begin();
      ruin();
      recreate(false);
      double thr = -T * std::log(rng.real() + 1e-300);
      if (P.lsk > 0 && absent.empty() && total < oTotal + thr + P.gate * T) {
        localSearch(order);
        if (P.ext && !scar.empty()) localSearch(scar);
      }
#ifdef DEBUG_INV
      if ((it2 & 63) == 0) checkInvariants();
#endif
      bool ok = absent.empty() && (used < oUsed || total < oTotal + thr);
      if (!ok) { rollback(); absent.clear(); continue; }
      commit();
      if (used < bUsed || (used == bUsed && total < bTotal)) {
        saveBest();
        maxRoutes = used;
      }
      if (++chk >= 20LL * n) {
        chk = 0;
        if (total > bTotal * 1.05 || used > bUsed) restoreBest();
      }
    }
    restoreBest();
#ifdef DEBUG_INV
    checkInvariants();
#endif
    print();
    fprintf(stderr, "iter=%lld rotas=%d dist=%lld t=%.1f\n", it + it2, bUsed, bTotal, elapsed());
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
  std::map<std::string, double*> keys = {
      {"cbar", &P.cbar}, {"lmax", &P.lmax}, {"blink", &P.blink}, {"t0", &P.t0}, {"tf", &P.tf},
      {"split", &P.split}, {"beta", &P.beta}, {"fleet", &P.fleet}, {"stall", &P.stall},
      {"eject", &P.eject}, {"scan", &P.scan}, {"facc", &P.facc}, {"fdecay", &P.fdecay},
      {"fcbar", &P.fcbar}, {"fblink", &P.fblink}, {"flmax", &P.flmax}, {"aseed", &P.aseed},
      {"gate", &P.gate}, {"pcnt", &P.pcnt}, {"wr", &P.wr}, {"wq", &P.wq}, {"wfar", &P.wfar},
      {"wclose", &P.wclose}, {"we", &P.we}, {"wl", &P.wl}, {"ww", &P.ww}};
  for (auto& kv : opt) {
    const auto& k = kv.first;
    const auto& v = kv.second;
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

  RawInstance inst;
  inst.load(argv[1]);
  int64_t spanCoord = (int64_t)inst.maxCoord - (int64_t)inst.minCoord;
  bool canCompact = (3LL * inst.n + 2 < 65535) &&
                    (inst.minCoord >= -16000 && inst.maxCoord <= 16000) &&
                    (spanCoord <= 16000) &&
                    (inst.maxS <= 30000 && inst.maxQ <= 30000) &&
                    (inst.maxTW <= 30000);
  if (canCompact) {
    Solver<true> s(P, seed);
    s.loadFromRaw(inst);
    s.solve(limit, opt);
  } else {
    Solver<false> s(P, seed);
    s.loadFromRaw(inst);
    s.solve(limit, opt);
  }
  return 0;
}
