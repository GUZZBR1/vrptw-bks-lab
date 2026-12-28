// VRPTW em grande escala: SISR + busca local granular + política adaptativa Soft-Drain SA <-> Frota.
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
  double fleet = 0.5, stall = 0.3, eject = 1, aseed = 0.5, faseed = 0.85, scan = 0.2, facc = 0, fdecay = 0.5;
  // política adaptativa Soft-Drain SA <-> Frota
  double fstall0 = 0.04, fstall1 = 0.065, fburst0 = 0.22, fburst1 = 0.20;
  double sacycle = 0.14, tail = 0.22, ftemp = 40.0;
  double drainSeed = 0.15, drainW = 110.0;
  int drainPen = 120, drainMove = 90, drainMaxCnt = 55;
  int absGrow = 4, absMargin = 12, fpick = 4, dissolveEvery = 4000, dissolveMax = 14;
  int lsk = 10, seg = 3, fls = 1, flsEvery = 16, cross = 1, intra = 0, ext = 0;
  double pcnt = 0.35;
  double gate = 5;
  int knn = 80, gran = 50, elen = 6, fgran = 30;
  double fcbar = 16, fblink = 0.005, flmax = 10;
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
  vector<int> minOut;   // menor distância de cada cliente a outro nó (limite inferior temporal)
  vector<int> freeR, fpos, absent;
  long long total = 0;
  int used = 0, maxRoutes;
  // estado de drenagem suave (Soft-Drain SA)
  int drainR = -1;
  bool capTight = false;
  double drainQBonus = 0.0;
  // diário
  vector<uint32_t> stamp, rstamp, ruined, ejStamp;
  uint32_t epoch = 1, ejEpoch = 1;
  vector<std::pair<int, Dyn>> jn;
  vector<std::pair<int, Rt>> jr;
  vector<std::pair<int, int>> jf;  // (1 empilhou, rota) | (-p-1 desempilhou, rota)
  long long oTotal; int oUsed;
  vector<char> dirtyFlag; vector<int> dirty;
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
    minOut.assign(n + 1, INT32_MAX);
    vector<std::pair<float, int>> tmp(n);
    for (int a = 1; a <= n; a++) {
      const Node& A = N[a];
      int md = dist(a, 0);
      for (int b = 1; b <= n; b++) {
        const Node& B = N[b];
        int d = dist(a, b);
        if (a != b && d < md) md = d;
        float w1 = std::max(0, B.e - A.s - d - A.l), l1 = std::max(0, A.e + A.s + d - B.l);
        float w2 = std::max(0, A.e - B.s - d - B.l), l2 = std::max(0, B.e + B.s + d - A.l);
        float p = d + std::min(0.2f * w1 + l1, 0.2f * w2 + l2);
        tmp[b - 1] = {a == b ? -1.f : p, b};
      }
      minOut[a] = md;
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
    ejStamp.assign(3 * n + 1, 0);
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
  void setPhase(double blink, double cbar, double lmax) {
    P.blink = blink; P.cbar = cbar; P.lmax = lmax;
    blinkDen = blink > 0 ? 1.0 / std::log(1 - blink) : 0;
    newBlink();
  }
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
    int cost = ac + cb - A.dn + (A.rt == drainR ? P.drainPen : 0);
    if (cost >= bestCost) return;
    if (std::max(tc + C.s + cb, N[b].e) > D[b].L) return;
    if (blinkLeft-- == 0) { newBlink(); return; }
    bestCost = cost; bestAfter = a;
  }
  inline void considerDet(int a, int c) {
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
    bestCost = cost; bestAfter = a;
  }
  bool findInsertion(int c) {
    bestCost = INT32_MAX; bestAfter = -1;
    const int* nb = &nbr[(size_t)c * K];
    int lim = capTight ? K : std::min(P.gran, K), q = N[c].q;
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
      double fullP = P.scan * std::min(1.0, 2000.0 / std::max(1, n));
      if (bestAfter < 0 && absent.size() <= 10 && rng.real() < fullP)
        for (int r = 0; r < n; r++)
          if (R[r].cnt && R[r].load + q <= Q)
            for (int a = S(r); a != T(r); a = D[a].nx) consider(a, c);
    }
    return bestAfter >= 0;
  }
  bool findInsertionDet(int c, int exclR = -1, int scanLim = -1, bool fullScan = false) {
    bestCost = INT32_MAX; bestAfter = -1;
    const int* nb = &nbr[(size_t)c * K];
    int lim = scanLim > 0 ? std::min(scanLim, K) : (capTight ? K : std::min(P.gran, K));
    int q = N[c].q;
    for (int k = 1; k < lim; k++) {
      int u = nb[k], r = D[u].rt;
      if (r < 0 || r == exclR || R[r].load + q > Q) continue;
      considerDet(D[u].pv, c);
      considerDet(u, c);
    }
    if (bestAfter >= 0) return true;
    if (fullScan) {
      for (int k = lim; k < K; k++) {
        int u = nb[k], r = D[u].rt;
        if (r < 0 || r == exclR || R[r].load + q > Q) continue;
        considerDet(D[u].pv, c);
        considerDet(u, c);
      }
      if (bestAfter >= 0) return true;
      for (int r = 0; r < n; r++)
        if (r != exclR && R[r].cnt && R[r].load + q <= Q)
          for (int a = S(r); a != T(r); a = D[a].nx) considerDet(a, c);
    }
    return bestAfter >= 0;
  }

  // ---- busca local granular ----
  int prefLoad(int a) const { int w = 0; while (isCust(a)) { w += N[a].q; a = D[a].pv; } return w; }
  void refreshE(int from) {
    for (int cur = from; D[cur].nx >= 0; cur = D[cur].nx) {
      int nx = D[cur].nx;
      int v = std::max(D[cur].E + N[cur].s + D[cur].dn, N[nx].e);
      if (v != D[nx].E) touch(nx), D[nx].E = v;
    }
  }
  bool try2opt(int a, int d) {
    int r1 = D[a].rt, r2 = D[d].rt;
    if (r1 == r2 || r1 < 0 || r2 < 0) return false;
    int b = D[a].nx, c = D[d].pv;
    int t1 = T(r1), t2 = T(r2);
    bool merge = (b == t1 && c == S(r2));
    int ad = dist(a, d), cb = dist(c, b);
    int delta = ad + cb - D[a].dn - D[c].dn;
    if (!merge && delta >= 0) return false;
    if (std::max(D[a].E + N[a].s + ad, N[d].e) > D[d].L) return false;
    if (std::max(D[c].E + N[c].s + cb, N[b].e) > D[b].L) return false;
    if (R[r1].load + R[r2].load > Q) {
      int p1 = prefLoad(a), p2 = prefLoad(c), s1 = R[r1].load - p1, s2 = R[r2].load - p2;
      if (p1 + s2 > Q || p2 + s1 > Q) return false;
    }
    int l1 = D[t1].pv, l2 = D[t2].pv;
    bool e1 = b == t1;
    touch(a); touch(c); touch(t1); touch(t2); touchR(r1); touchR(r2);
    int m1 = 0, m2 = 0, q1 = 0, q2 = 0;
    for (int v = d; v != t2; v = D[v].nx) touch(v), D[v].rt = r1, m2++, q2 += N[v].q;
    if (!e1) for (int v = b; v != t1; v = D[v].nx) touch(v), D[v].rt = r2, m1++, q1 += N[v].q;
    D[a].nx = d; D[d].pv = a; D[a].dn = ad;
    D[l2].nx = t1; D[t1].pv = l2;
    if (!e1) { D[c].nx = b; D[b].pv = c; D[c].dn = cb; D[l1].nx = t2; D[t2].pv = l1; }
    else { D[c].nx = t2; D[t2].pv = c; D[c].dn = cb; }
    total += delta;
    R[r1].cnt += m2 - m1; R[r1].load += q2 - q1;
    R[r2].cnt += m1 - m2; R[r2].load += q1 - q2;
    refreshE(a); refreshE(c);
    bwd(d); bwd(e1 ? t2 : b);
    if (R[r2].cnt == 0) { used--; freeAdd(r2); }
    return true;
  }
  bool tryMove(int u, int w) {
    int r = D[w].rt, ru = D[u].rt;
    if (r < 0 || ru < 0 || r == ru) return false;
    int x = D[w].nx, p = D[u].pv;
    int wu = dist(w, u);
    int t = std::max(D[w].E + N[w].s + wu, N[u].e);
    if (t > N[u].l) return false;
    int v = u, load = R[r].load, qSeg = 0, bestLen = 0, best = 0;
    bool bestEmpty = false;
    bool outDrain = (drainR >= 0 && ru == drainR);
    bool inDrain = (drainR >= 0 && r == drainR);
    for (int len = 1; len <= P.seg && isCust(v); len++) {
      load += N[v].q; qSeg += N[v].q;
      if (load > Q) break;
      int nv = D[v].nx;
      int vx = dist(v, x);
      int delta = dist(p, nv) - D[p].dn - D[v].dn + wu + vx - D[w].dn;
      int eff = delta;
      if (outDrain) eff -= capTight ? (int)(drainQBonus * qSeg) : (P.drainMove * len);
      else if (inDrain) eff += capTight ? (int)(drainQBonus * qSeg) : (P.drainMove * len);
      bool empties = (p == S(ru) && nv == T(ru));
      if (std::max(t + N[v].s + vx, N[x].e) <= D[x].L) {
        if (empties) {
          if (!bestEmpty || delta < best) best = delta, bestLen = len, bestEmpty = true;
        } else if (!bestEmpty && eff < best) {
          best = eff, bestLen = len;
        }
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
    for (int i = 0; i < bestLen; i++) insertAfter(seg[i], after), after = seg[i];
    return true;
  }

  bool tryCross(int u, int v) {
    int r1 = D[u].rt, r2 = D[v].rt;
    if (r1 < 0 || r2 < 0 || r1 == r2) return false;
    int x = D[u].nx;
    if (!isCust(x)) return false;
    int pv = D[v].pv;
    int uv = dist(u, v), pvx = dist(pv, x);
    bool hitsDrain = (drainR >= 0 && (r1 == drainR || r2 == drainR));
    int pruneLim = std::max(D[u].dn, D[pv].dn) + (hitsDrain ? 2 * P.drainMove : 0);
    if (uv + pvx - D[u].dn - D[pv].dn >= pruneLim) return false;
    int A[3], B[3], na = 0, nb = 0;
    for (int z = x; na < 3 && isCust(z); z = D[z].nx) A[na++] = z;
    for (int z = v; nb < 3 && isCust(z); z = D[z].nx) B[nb++] = z;
    int best = 0, bi = 0, bj = 0, qa = 0;
    for (int i = 1; i <= na; i++) {
      int al = A[i - 1], an = D[al].nx;
      qa += N[al].q;
      int qb = 0;
      for (int j = 1; j <= nb; j++) {
        int bl = B[j - 1], bn = D[bl].nx;
        qb += N[bl].q;
        int delta = uv + dist(bl, an) + pvx + dist(al, bn) - D[u].dn - D[al].dn - D[pv].dn - D[bl].dn;
        int eff = delta;
        if (hitsDrain) {
          if (capTight) {
            int netQOut = (r1 == drainR) ? (qa - qb) : (qb - qa);
            eff -= (int)(drainQBonus * netQOut);
          } else {
            int netCOut = (r1 == drainR) ? (i - j) : (j - i);
            eff -= P.drainMove * netCOut;
          }
        }
        if (eff >= best) continue;
        if (R[r1].load - qa + qb > Q || R[r2].load - qb + qa > Q) continue;
        if (!chain(u, B, j, an) || !chain(pv, A, i, bn)) continue;
        best = eff, bi = i, bj = j;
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
  bool tryIntra(int u, int w) {
    int r = D[u].rt;
    if (r < 0 || D[w].rt != r || w == u || D[u].pv == w) return false;
    int p = D[u].pv, x = D[u].nx, y = D[w].nx;
    int delta = dist(p, x) + dist(w, u) + dist(u, y) - D[p].dn - D[u].dn - D[w].dn;
    if (delta >= 0) return false;
    bool wFirst = D[w].E < D[u].E;
    if (wFirst) {
      int t = std::max(D[w].E + N[w].s + dist(w, u), N[u].e);
      if (t > N[u].l) return false;
      int prev = u;
      for (int z = y; z != u; z = D[z].nx) {
        t = std::max(t + N[prev].s + dist(prev, z), N[z].e);
        if (t > N[z].l) return false;
        prev = z;
      }
      if (std::max(t + N[prev].s + dist(prev, x), N[x].e) > D[x].L) return false;
    } else {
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
    double wqEff = (absW && capTight) ? (P.wq * 3.0) : P.wq;
    double tot = P.wr + wqEff + P.wfar + P.wclose + P.we + P.wl + P.ww;
    double u = rng.real() * tot;
    int mode = 0;
    double acc = P.wr;
    const double w[] = {wqEff, P.wfar, P.wclose, P.we, P.wl, P.ww};
    while (u >= acc && mode < 6) acc += w[mode++];
    int m = (int)order.size();
    for (int i = m - 1; i > 0; i--) std::swap(order[i], order[rng.below(i + 1)]);
    if (absW && P.pcnt > 0 && m > 1 && rng.real() < P.pcnt) {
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

  int pickCustInRoute(int r) {
    int m = R[r].cnt;
    if (m <= 0) return -1;
    int steps = rng.below(m);
    int v = D[S(r)].nx;
    while (steps-- > 0 && isCust(D[v].nx)) v = D[v].nx;
    return isCust(v) ? v : -1;
  }

  void ruin() {
    scar.clear();
    double avg = used ? (double)(n - absent.size()) / used : 1;
    double lsmax = std::min(P.lmax, avg);
    double ksmax = 4.0 * P.cbar / (1.0 + lsmax) - 1.0;
    int ks = (int)(1 + rng.real() * ksmax);
    int seed = -1;
    if (!absent.empty() && rng.real() < P.aseed) {
      seed = absent[rng.below((int)absent.size())];
    } else if (drainR >= 0 && R[drainR].cnt > 0 && rng.real() < P.drainSeed) {
      seed = pickCustInRoute(drainR);
    }
    if (seed < 1) seed = 1 + rng.below(n);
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

  // caminho aumentante de 2 passos: substitui 1 cliente u por c em r e reinsere u imediatamente em r2 != r
  bool tryAugment1(int c, int scanLim) {
    int lim = capTight ? K : std::min(P.gran, K), qc = N[c].q;
    for (int z = 1; z < lim; z++) {
      int u = nbr[(size_t)c * K + z], r = D[u].rt;
      if (r < 0) continue;
      if (R[r].load - N[u].q + qc > Q) continue;
      int a = D[u].pv, b = D[u].nx;
      if (D[a].E + N[a].s > N[c].l || D[b].L < N[c].e + N[c].s) continue;
      int tc = std::max(D[a].E + N[a].s + dist(a, c), N[c].e);
      if (tc > N[c].l) continue;
      if (std::max(tc + N[c].s + dist(c, b), N[b].e) > D[b].L) continue;
      if (findInsertionDet(u, r, scanLim, false)) {
        int target = bestAfter;
        remove(u);
        insertAfter(c, a);
        insertAfter(u, target);
        return true;
      }
    }
    return false;
  }

  bool tryEject(int c, const vector<long long>& cnt, vector<int>& out, int maxK) {
    long long bestW = cnt[c];
    int bestK = INT32_MAX, bestD = INT32_MAX;
    int ba = -1, bk = 0, ties = 0;
    int lim = capTight ? std::min(50, K) : std::min(P.gran, K), qc = N[c].q;
    const Node& C = N[c];
    ++ejEpoch;
    for (int z = 1; z < lim; z++) {
      int u = nbr[(size_t)c * K + z], r = D[u].rt;
      if (r < 0) continue;
      int a0 = D[u].pv;
      if (isCust(a0)) a0 = D[a0].pv;
      for (int j = 0, a = a0; j < 3 && D[a].nx >= 0; j++, a = D[a].nx) {
        if (ejStamp[a] == ejEpoch) continue;
        ejStamp[a] = ejEpoch;
        if (D[a].E + N[a].s > C.l) continue;
        int ac = dist(a, c);
        int tc = std::max(D[a].E + N[a].s + ac, C.e);
        if (tc > C.l) continue;
        long long w = 0;
        int load = R[r].load + qc, v = D[a].nx;
        int remDist = D[a].dn;
        for (int k = 1; k <= maxK && isCust(v); k++, v = D[v].nx) {
          w += cnt[v]; load -= N[v].q; remDist += D[v].dn;
          if (w > bestW || (w == bestW && k > bestK)) break;
          if (load > Q) continue;
          int b = D[v].nx;
          if (D[b].L < tc + C.s) continue;
          int cb = dist(c, b);
          if (std::max(tc + C.s + cb, N[b].e) > D[b].L) continue;
          if (w < cnt[c]) {
            int dd = ac + cb - remDist;
            if (w < bestW || k < bestK || (dd < bestD && rng.real() < 0.75)) {
              bestW = w; bestK = k; bestD = dd; ba = a; bk = k; ties = 1;
            } else if (w == bestW && k == bestK && rng.below(++ties) == 0) {
              ba = a; bk = k;
            }
          }
          break;
        }
      }
    }
    if (ba < 0) return false;
    for (int k = 0; k < bk; k++) { int v = D[ba].nx; remove(v); out.push_back(v); }
    insertAfter(c, ba);
    return true;
  }

  // tenta dissolver uma rota específica imediatamente (determinístico + 1-ejeção aumentante)
  bool tryDissolveRoute(int r) {
    if (r < 0 || R[r].cnt <= 0 || used <= 1) return false;
    int savedMax = maxRoutes;
    begin();
    absent.clear();
    while (R[r].cnt) { int c = D[S(r)].nx; remove(c); absent.push_back(c); }
    maxRoutes = used;
    std::sort(absent.begin(), absent.end(), [&](int a, int b) {
      if (capTight && N[a].q != N[b].q) return N[a].q > N[b].q;
      int wa = N[a].l - N[a].e, wb = N[b].l - N[b].e;
      if (wa != wb) return wa < wb;
      return N[a].q > N[b].q;
    });
    still.clear();
    for (int c : absent) {
      if (findInsertionDet(c, -1, K, true)) insertAfter(c, bestAfter);
      else still.push_back(c);
    }
    if (!still.empty() && still.size() <= 6) {
      order.clear();
      for (int c : still)
        if (!tryAugment1(c, K)) order.push_back(c);
      still.swap(order);
    }
    if (still.empty()) {
      absent.clear();
      commit();
      maxRoutes = used;
      return true;
    }
    rollback();
    absent.clear();
    maxRoutes = savedMax;
    return false;
  }

  bool tryDissolveSmall(int maxRoutesTry, int maxCnt) {
    if (used <= 1) return false;
    vector<std::pair<int, int>> cands;
    cands.reserve(used);
    for (int r = 0; r < n; r++) {
      if (R[r].cnt <= 0) continue;
      if (R[r].cnt <= maxCnt || (capTight && R[r].load <= Q * 0.75)) {
        int key = capTight ? R[r].load : R[r].cnt;
        cands.push_back({key, r});
      }
    }
    if (cands.empty()) return false;
    int m = std::min((int)cands.size(), maxRoutesTry);
    std::partial_sort(cands.begin(), cands.begin() + m, cands.end());
    for (int i = 0; i < m; i++)
      if (tryDissolveRoute(cands[i].second)) return true;
    return false;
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
      {"facc", &P.facc}, {"fdecay", &P.fdecay}, {"fcbar", &P.fcbar}, {"fblink", &P.fblink}, {"flmax", &P.flmax}, {"aseed", &P.aseed}, {"faseed", &P.faseed},
      {"fstall0", &P.fstall0}, {"fstall1", &P.fstall1}, {"fburst0", &P.fburst0}, {"fburst1", &P.fburst1},
      {"sacycle", &P.sacycle}, {"tail", &P.tail}, {"ftemp", &P.ftemp}, {"drainSeed", &P.drainSeed}, {"drainW", &P.drainW},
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
    else if (k == "flsEvery") P.flsEvery = atoi(v.c_str());
    else if (k == "elen") P.elen = atoi(v.c_str());
    else if (k == "absGrow") P.absGrow = atoi(v.c_str());
    else if (k == "absMargin") P.absMargin = atoi(v.c_str());
    else if (k == "fpick") P.fpick = atoi(v.c_str());
    else if (k == "dissolveEvery") P.dissolveEvery = atoi(v.c_str());
    else if (k == "dissolveMax") P.dissolveMax = atoi(v.c_str());
    else if (k == "drainPen") P.drainPen = atoi(v.c_str());
    else if (k == "drainMove") P.drainMove = atoi(v.c_str());
    else if (k == "drainMaxCnt") P.drainMaxCnt = atoi(v.c_str());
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
  long long sumq = 0, sumt = 0;
  for (int c = 1; c <= n; c++) { sumq += s.N[c].q; sumt += s.N[c].s + s.minOut[c]; }
  double avgQ = std::max(1.0, (double)sumq / std::max(1, n));
  int lbCap = (int)((sumq + s.Q - 1) / s.Q);
  int hSpan = std::max(1, s.H - s.N[0].e);
  int lbTime = (int)((sumt + hSpan - 1) / hSpan);
  int lb = std::max(lbCap, lbTime);
  double tBuild = elapsed();
  double budget = std::max(0.05, limit - tBuild);
  auto prog = [&] { return (elapsed() - tBuild) / budget; };
  fprintf(stderr, "inicio: rotas=%d dist=%lld lb=%d (cap=%d tempo=%d) t=%.2f\n", s.used, s.total, lb, lbCap, lbTime, tBuild);

  auto updateRegime = [&]() -> std::pair<double, int> {
    double capUtil = (double)sumq / std::max(1.0, (double)s.used * s.Q);
    s.capTight = (capUtil > 0.85);
    s.drainQBonus = (double)P.drainMove / avgQ;
    long long totSlack = 0;
    int minCnt = INT32_MAX;
    for (int r = 0; r < n; r++) {
      if (!s.R[r].cnt) continue;
      totSlack += std::max(0, s.H - s.D[s.T(r)].E);
      if (s.R[r].cnt < minCnt) minCnt = s.R[r].cnt;
    }
    return {(double)totSlack / (double)hSpan, minCnt};
  };

  auto pickDrainRoute = [&](int avoidR) -> int {
    vector<std::pair<int, int>> cands;
    cands.reserve(s.used);
    for (int r = 0; r < n; r++) {
      if (!s.R[r].cnt || r == avoidR) continue;
      int key = s.capTight ? s.R[r].load : s.R[r].cnt;
      cands.push_back({key, r});
    }
    if (cands.empty()) return -1;
    int m = std::min((int)cands.size(), 3);
    std::partial_sort(cands.begin(), cands.begin() + m, cands.end());
    int chosen = cands[s.rng.below(m)].second;
    if (!s.capTight && s.R[chosen].cnt > P.drainMaxCnt) return -1;
    return chosen;
  };

  vector<long long> absCnt(n + 1, 1);
  long long totFleetIt = 0, totSaIt = 0;
  double baseBlink = s.P.blink, baseCbar = s.P.cbar, baseLmax = s.P.lmax, baseAseed = s.P.aseed;
  int baseGran = s.P.gran;
  long long decayStep = P.fdecay > 0 ? std::max(400LL, (long long)(P.fdecay * n)) : 0;

  // Escolhe rota para remover (ou usa forcedR se vindo de Soft-Drain) e faz absorção gulosa inicial
  auto dropRoute = [&](bool deepPick, int forcedR) -> bool {
    int pick = forcedR;
    if (pick < 0 || !s.R[pick].cnt) {
      vector<std::pair<double, int>> cands;
      cands.reserve(s.used);
      int minCnt = INT32_MAX, minCntR = -1;
      for (int r = 0; r < n; r++) {
        if (!s.R[r].cnt) continue;
        double v = 0;
        for (int c = s.D[s.S(r)].nx; c != s.T(r); c = s.D[c].nx) v += (double)absCnt[c];
        v += (s.capTight ? 0.02 * s.R[r].load / avgQ : 0.05 * s.R[r].cnt) + 0.5 * s.rng.real();
        cands.push_back({v, r});
        int key = s.capTight ? s.R[r].load : s.R[r].cnt;
        if (key < minCnt) minCnt = key, minCntR = r;
      }
      if (cands.empty()) return false;
      int m = deepPick ? std::min((int)cands.size(), std::max(1, P.fpick)) : 1;
      std::partial_sort(cands.begin(), cands.begin() + m, cands.end());
      vector<int> tryList;
      for (int i = 0; i < m; i++) tryList.push_back(cands[i].second);
      if (deepPick && minCntR >= 0 && std::find(tryList.begin(), tryList.end(), minCntR) == tryList.end())
        tryList.push_back(minCntR);

      pick = tryList[0];
      if (tryList.size() > 1) {
        long long bestScore = INT64_MAX;
        int bestLeft = INT32_MAX;
        for (int r : tryList) {
          s.begin();
          s.absent.clear();
          while (s.R[r].cnt) { int c = s.D[s.S(r)].nx; s.remove(c); s.absent.push_back(c); }
          s.maxRoutes = s.used;
          std::sort(s.absent.begin(), s.absent.end(), [&](int a, int b) {
            if (absCnt[a] != absCnt[b]) return absCnt[a] > absCnt[b];
            if (s.capTight && s.N[a].q != s.N[b].q) return s.N[a].q > s.N[b].q;
            return (s.N[a].l - s.N[a].e) < (s.N[b].l - s.N[b].e);
          });
          long long sc = 0; int left = 0;
          for (int c : s.absent) {
            if (s.findInsertionDet(c, -1, s.K, false)) s.insertAfter(c, s.bestAfter);
            else sc += absCnt[c], left++;
          }
          if (left == 0) {
            s.absent.clear();
            s.commit();
            s.saveBest();
            s.maxRoutes = s.used;
            return true;
          }
          if (sc < bestScore || (sc == bestScore && left < bestLeft)) {
            bestScore = sc; bestLeft = left; pick = r;
          }
          s.rollback();
          s.absent.clear();
          s.maxRoutes = s.bUsed;
        }
      }
    }
    s.begin();
    s.absent.clear();
    while (s.R[pick].cnt) { int c = s.D[s.S(pick)].nx; s.remove(c); s.absent.push_back(c); }
    s.maxRoutes = s.used;
    std::sort(s.absent.begin(), s.absent.end(), [&](int a, int b) {
      if (absCnt[a] != absCnt[b]) return absCnt[a] > absCnt[b];
      if (s.capTight && s.N[a].q != s.N[b].q) return s.N[a].q > s.N[b].q;
      return (s.N[a].l - s.N[a].e) < (s.N[b].l - s.N[b].e);
    });
    vector<int> remAbs;
    for (int c : s.absent) {
      if (s.findInsertionDet(c, -1, s.K, false)) s.insertAfter(c, s.bestAfter);
      else remAbs.push_back(c);
    }
    s.absent.swap(remAbs);
    s.commit();
    if (s.absent.empty()) {
      s.saveBest();
      s.maxRoutes = s.used;
      return true;
    }
    return false;
  };

  // Executa um surto adaptativo de redução de frota (pode começar de um estado parcialmente drenado!)
  auto runFleetBurst = [&](int cycleId, double routeStall, double burstCap, bool deepPick, int startRoute, bool keepCurrentState) -> std::pair<int, int> {
    if (g_stop || s.bUsed <= lb || elapsed() >= limit) return {0, 1 << 30};
    s.drainR = -1;
    if (!keepCurrentState) s.restoreBest();
    s.absent.clear();
    updateRegime();
    if (cycleId > 0) {
      for (int c = 1; c <= n; c++) absCnt[c] = std::max(1LL, (absCnt[c] * 3 + 1) >> 2);
    }
    s.absW = &absCnt;
    s.setPhase(P.fblink, P.fcbar, P.flmax);
    s.P.gran = s.capTight ? std::min(50, s.K) : P.fgran;
    s.P.aseed = P.faseed;
    s.maxRoutes = s.used;

    double burstStart = elapsed();
    double burstDeadline = std::min(limit, burstStart + burstCap);
    int dropped = 0;
    long long it = 0;
    double routeStart = elapsed(), lastGain = routeStart;
    int bestAbs = 1 << 30;
    bool useDeep = deepPick;
    int forcedR = startRoute;
    vector<int> oldAbs, still, out;

    while (!g_stop && s.bUsed > lb && elapsed() < burstDeadline) {
      bool instant = dropRoute(useDeep, forcedR);
      forcedR = -1;
      if (instant) {
        dropped++;
        updateRegime();
        for (int c = 1; c <= n; c++) absCnt[c] = std::max(1LL, (absCnt[c] + 1) >> 1);
        routeStart = lastGain = elapsed();
        continue;
      }
      routeStart = lastGain = elapsed();
      bestAbs = (int)s.absent.size();
      int lastResetAbs = bestAbs;
      double routeHardCap = routeStart + 2.2 * routeStall;

      while (!s.absent.empty()) {
        if ((it & 63) == 0) {
          double t = elapsed();
          double capHere = (bestAbs <= 3) ? (routeStart + 3.0 * routeStall) : routeHardCap;
          if (g_stop || t >= burstDeadline || t >= capHere || (t - lastGain) >= routeStall) break;
        }
        it++;
        totFleetIt++;
        oldAbs = s.absent;
        s.begin();
        s.ruin();
        s.recreate();

        // 1) tentativa determinística rápida nos poucos ausentes restantes
        if (!s.absent.empty() && s.absent.size() <= 8) {
          still.clear();
          int sLim = (s.capTight || s.absent.size() <= 4) ? s.K : P.fgran;
          bool fullOk = (s.absent.size() <= 2) && ((it & 7) == 0);
          for (int c : s.absent) {
            if (s.findInsertionDet(c, -1, sLim, fullOk)) s.insertAfter(c, s.bestAfter);
            else still.push_back(c);
          }
          s.absent.swap(still);
        }
        // 2) caminho aumentante 1-ejeção + reinserção imediata
        if (P.eject > 0 && !s.absent.empty() && s.absent.size() <= 8) {
          still.clear();
          int augLim = s.capTight ? s.K : P.fgran;
          for (int c : s.absent) {
            if (!s.tryAugment1(c, augLim)) still.push_back(c);
          }
          s.absent.swap(still);
        }
        // 3) ejeção guiada por absCnt (>=1) + reinserção imediata dos ejetados
        if (P.eject > 0 && !s.absent.empty()) {
          still.clear(); out.clear();
          int curMaxK = (s.absent.size() > 12) ? std::min(P.elen, 2) : P.elen;
          for (int c : s.absent) {
            if (!s.tryEject(c, absCnt, out, curMaxK)) still.push_back(c);
          }
          if (!out.empty()) {
            int oLim = (s.capTight || out.size() + still.size() <= 4) ? s.K : P.fgran;
            for (int v : out) {
              if (s.findInsertionDet(v, -1, oLim, false)) s.insertAfter(v, s.bestAfter);
              else still.push_back(v);
            }
          }
          s.absent.swap(still);
        }
        // 4) LS leve periódica em fase de frota (mantém folga temporal!)
        if (P.fls && (it % std::max(1, P.flsEvery) == 0)) s.localSearch(s.order);

        long long sn = 0, so = 0;
        for (int c : s.absent) sn += absCnt[c];
        for (int c : oldAbs) so += absCnt[c];
        int szNew = (int)s.absent.size(), szOld = (int)oldAbs.size();
        bool capped = (szNew <= szOld + P.absGrow) && (szNew <= bestAbs + P.absMargin);
        bool accept = false;
        if (szNew < szOld) {
          accept = true;
        } else if (sn < so && capped) {
          accept = true;
        } else if (szNew == szOld && sn == so) {
          if (P.ftemp > 0) {
            double thr = -P.ftemp * std::log(s.rng.real() + 1e-300);
            accept = (s.total <= s.oTotal + thr);
          } else {
            accept = true;
          }
        }
        if (accept) s.commit();
        else { s.rollback(); s.absent = oldAbs; }

        for (int c : s.absent) absCnt[c]++;
        if (decayStep > 0 && (totFleetIt % decayStep) == 0) {
          for (int c = 1; c <= n; c++) absCnt[c] = std::max(1LL, (absCnt[c] * 3) >> 2);
        }

        if ((int)s.absent.size() < bestAbs) {
          bestAbs = (int)s.absent.size();
          // só estende o stall se realmente próximo de 0 (<=5) ou queda forte (>=35%)
          if (bestAbs <= 5 || bestAbs * 10 <= lastResetAbs * 6) {
            lastGain = elapsed();
            lastResetAbs = bestAbs;
          }
        }
        if (s.absent.empty()) {
          s.saveBest();
          dropped++;
          updateRegime();
          for (int c = 1; c <= n; c++) absCnt[c] = std::max(1LL, (absCnt[c] + 1) >> 1);
          double dt = elapsed() - routeStart;
          useDeep = deepPick || (dt > 0.15);
          break;
        }
      }
      if (!s.absent.empty()) break;
    }

    s.setPhase(baseBlink, baseCbar, baseLmax);
    s.P.gran = baseGran;
    s.P.aseed = baseAseed;
    s.absW = nullptr;
    s.restoreBest();
    s.absent.clear();
    s.maxRoutes = s.bUsed;
    fprintf(stderr, "frota[%d]: drop=%d rotas=%d dist=%lld bestAbs=%d it=%lld t=%.2f\n",
            cycleId, dropped, s.bUsed, s.bTotal, dropped > 0 ? 0 : bestAbs, it, elapsed());
    return {dropped, bestAbs};
  };

  // Executa SA + LS (com Soft-Drain opcional nos ciclos intermediários); devolve (rotasDerrubadas, rotaDrenadaOu-1)
  auto runSaBurst = [&](int cycleId, double saDur, double tStart, double tEnd, bool isFinal, bool enableDrain) -> std::pair<int, int> {
    if (g_stop || elapsed() >= limit) return {0, -1};
    double start = elapsed();
    double endT = isFinal ? limit : std::min(limit, start + saDur);
    double span = std::max(1e-9, endT - start);
    double T = tStart, ratio = std::max(1e-6, tEnd / std::max(1e-6, tStart));
    long long it2 = 0, chk = 0, sinceDiss = 0;
    int startUsed = s.bUsed;
    long long startDist = s.bTotal;
    int dissPeriod = std::max(P.dissolveEvery, 2 * n);
    double nextLog = start + limit / 20.0;
    s.maxRoutes = s.bUsed;

    updateRegime();
    s.drainR = (enableDrain && !isFinal && s.bUsed > lb) ? pickDrainRoute(-1) : -1;
    int initDrainMetric = (s.drainR >= 0) ? (s.capTight ? s.R[s.drainR].load : s.R[s.drainR].cnt) : 0;
    int bestDrainMetric = initDrainMetric;
    long long drainStallIt = 0;
    long long drainStallLim = std::max(16000LL, 6LL * n);
    double drainWeight = s.capTight ? (P.drainW / avgQ) : P.drainW;
    int drainedRotations = 0;

    while (!g_stop) {
      if ((it2 & 127) == 0) {
        double t = elapsed();
        double frac = (t - start) / span;
        if (frac >= 1.0) break;
        T = tStart * std::pow(ratio, frac);
        if (t > nextLog) {
          nextLog = t + limit / 20.0;
          fprintf(stderr, "dist[%d]: rotas=%d melhor=%lld atual=%lld T=%.1f dr=%d it=%lld t=%.2f\n",
                  cycleId, s.bUsed, s.bTotal, s.total, T, s.drainR >= 0 ? s.R[s.drainR].cnt : -1, it2, t);
        }
      }
      it2++;
      totSaIt++;
      int curDr = s.drainR;
      int oMetric = (curDr >= 0) ? (s.capTight ? s.R[curDr].load : s.R[curDr].cnt) : 0;

      s.begin();
      s.ruin();
      s.recreate();
      double thr = -T * std::log(s.rng.real() + 1e-300);
      if (s.P.lsk > 0 && s.absent.empty() && s.total < s.oTotal + thr + s.P.gate * T + (curDr >= 0 ? 2 * P.drainMove : 0)) {
        s.localSearch(s.order);
        if (P.ext) s.localSearch(s.scar);
      }
      int nMetric = (curDr >= 0) ? (s.capTight ? s.R[curDr].load : s.R[curDr].cnt) : 0;
      double potOld = (double)s.oTotal + (curDr >= 0 ? drainWeight * oMetric : 0.0);
      double potNew = (double)s.total + (curDr >= 0 ? drainWeight * nMetric : 0.0);
      bool ok = s.absent.empty() && (s.used < s.oUsed || potNew < potOld + thr);
      if (!ok) { s.rollback(); s.absent.clear(); continue; }
      s.commit();

      if (s.used < s.bUsed || (s.used == s.bUsed && s.total < s.bTotal)) {
        s.saveBest();
        s.maxRoutes = s.used;
      }

      // acompanha drenagem suave
      if (s.drainR >= 0) {
        if (s.R[s.drainR].cnt == 0) {
          // rota drenada até zero!
          updateRegime();
          s.drainR = (s.bUsed > lb) ? pickDrainRoute(-1) : -1;
          initDrainMetric = bestDrainMetric = (s.drainR >= 0) ? (s.capTight ? s.R[s.drainR].load : s.R[s.drainR].cnt) : 0;
          drainWeight = s.capTight ? (P.drainW / avgQ) : P.drainW;
          drainStallIt = 0;
        } else {
          int curM = s.capTight ? s.R[s.drainR].load : s.R[s.drainR].cnt;
          if (curM < bestDrainMetric) {
            bestDrainMetric = curM;
            drainStallIt = 0;
            // se ficou pequena o suficiente, tenta dissolver na hora!
            if (s.R[s.drainR].cnt <= 8) {
              int rTry = s.drainR;
              s.drainR = -1;
              bool dis = s.tryDissolveRoute(rTry);
              if (dis) {
                if (s.used < s.bUsed || (s.used == s.bUsed && s.total < s.bTotal)) {
                  s.saveBest();
                  s.maxRoutes = s.used;
                }
                updateRegime();
                s.drainR = (s.bUsed > lb) ? pickDrainRoute(-1) : -1;
                initDrainMetric = bestDrainMetric = (s.drainR >= 0) ? (s.capTight ? s.R[s.drainR].load : s.R[s.drainR].cnt) : 0;
                drainWeight = s.capTight ? (P.drainW / avgQ) : P.drainW;
              } else {
                s.drainR = rTry;
              }
            }
          } else if (++drainStallIt >= drainStallLim || s.total > s.bTotal * 1.035) {
            if (s.total > s.bTotal * 1.035) s.restoreBest();
            if (++drainedRotations >= 2 || s.bUsed <= lb) {
              s.drainR = -1;  // volta para distância pura no resto do bloco SA
            } else {
              s.drainR = pickDrainRoute(s.drainR);
              initDrainMetric = bestDrainMetric = (s.drainR >= 0) ? (s.capTight ? s.R[s.drainR].load : s.R[s.drainR].cnt) : 0;
              drainStallIt = 0;
            }
          }
        }
      }

      if (++sinceDiss >= dissPeriod && s.bUsed > lb) {
        sinceDiss = 0;
        int savedDr = s.drainR;
        s.drainR = -1;
        if (s.tryDissolveSmall(3, P.dissolveMax)) {
          if (s.used < s.bUsed || (s.used == s.bUsed && s.total < s.bTotal)) {
            s.saveBest();
            s.maxRoutes = s.used;
          }
          updateRegime();
          if (savedDr >= 0 && !s.R[savedDr].cnt) savedDr = (s.bUsed > lb) ? pickDrainRoute(-1) : -1;
        }
        s.drainR = savedDr;
      }
      if (++chk >= 20LL * n) {
        chk = 0;
        if (s.total > s.bTotal * 1.05 || s.used > s.bUsed) {
          s.restoreBest();
          if (s.drainR >= 0 && !s.R[s.drainR].cnt) s.drainR = -1;
        }
      }
    }

    // se a rota em drenagem encolheu bastante e o custo está próximo do melhor, preserva para entrega direta à frota!
    int handoffR = -1;
    if (!isFinal && s.drainR >= 0 && s.R[s.drainR].cnt > 0 && s.used == s.bUsed && s.total <= s.bTotal * 1.03) {
      int curM = s.capTight ? s.R[s.drainR].load : s.R[s.drainR].cnt;
      if (curM < initDrainMetric && (s.R[s.drainR].cnt <= 14 || curM * 10 <= initDrainMetric * 8)) {
        handoffR = s.drainR;
      }
    }
    s.drainR = -1;
    if (handoffR < 0) s.restoreBest();
    fprintf(stderr, "sa[%d]%s: rotas=%d(%+d) dist=%lld(%+lld) handoff=%d it=%lld t=%.2f\n",
            cycleId, isFinal ? "*" : "", s.bUsed, s.bUsed - startUsed, s.bTotal, s.bTotal - startDist,
            handoffR >= 0 ? s.R[handoffR].cnt : -1, it2, elapsed());
    return {startUsed - s.bUsed, handoffR};
  };

  // ---- Orquestrador Adaptativo Soft-Drain SA <-> Frota ----
  bool allowFleet = (!opt.count("init") && P.fleet > 0 && s.bUsed > lb);
  int cycle = 0;
  int failStreak = 0;
  int lastNearMiss = 1 << 30;
  long long distAtLastFail = INT64_MAX;
  int usedAtLastFail = INT32_MAX;

  if (allowFleet) {
    double stall0 = std::clamp(budget * P.fstall0, 0.25, 10.0);
    double cap0 = budget * P.fburst0;
    auto [d0, b0] = runFleetBurst(cycle, stall0, cap0, false, -1, false);
    if (d0 == 0) {
      failStreak++;
      lastNearMiss = b0;
      distAtLastFail = s.bTotal;
      usedAtLastFail = s.bUsed;
    }
    cycle++;

    while (!g_stop && s.bUsed > lb && prog() < 1.0 - P.tail) {
      double pNow = prog();
      double availBeforeTail = (1.0 - P.tail - pNow) * budget;
      double minFleetSlice = std::clamp(budget * 0.045, 0.25, 6.0);
      double minSaSlice = std::clamp(budget * 0.06, 0.35, 8.0);
      if (availBeforeTail < minSaSlice + minFleetSlice) break;

      double saFrac = P.sacycle * (1.0 + 0.35 * failStreak);
      double saDur = std::min(budget * saFrac, availBeforeTail - minFleetSlice);
      saDur = std::max(saDur, minSaSlice);

      double pEnd = std::min(0.95, (elapsed() + saDur - tBuild) / budget);
      double tHi = (failStreak == 0)
          ? std::max(40.0, P.t0 * std::pow(0.65, std::min(cycle - 1, 3)))
          : std::max(25.0, P.t0 * std::pow(P.tf / P.t0, pNow * 0.75));
      double tLo = std::max(P.tf * 2.0, P.t0 * std::pow(P.tf / P.t0, pEnd));
      // ativa Soft-Drain a partir do ciclo 2 (depois de SA[1] limpar o grosso da distância!)
      bool useDrain = (cycle >= 2 || failStreak > 0);
      auto [saDropped, handoffR] = runSaBurst(cycle, saDur, tHi, tLo, false, useDrain);
      if (saDropped > 0) {
        failStreak = 0;
        lastNearMiss = 1 << 30;
      }

      if (g_stop || s.bUsed <= lb || prog() >= 1.0 - P.tail) {
        s.restoreBest();
        break;
      }

      auto [slackRts, minCnt] = updateRegime();
      bool nearMiss = (lastNearMiss <= 4);
      // Portão adaptativo: em instância sem folga nem drenagem e falhas longe (>=10), evita sondas inúteis
      if (handoffR < 0 && failStreak >= 2 && !nearMiss && s.bUsed == usedAtLastFail &&
          ((distAtLastFail - s.bTotal) < 0.008 * (double)distAtLastFail ||
           (!s.capTight && slackRts < 0.85 && lastNearMiss >= 10 && minCnt > P.drainMaxCnt))) {
        s.restoreBest();
        break;
      }

      double remBeforeTail = std::max(0.0, (1.0 - P.tail - prog()) * budget);
      double stallK = std::clamp(budget * P.fstall1 / (1.0 + 0.45 * failStreak), 0.30, 16.0);
      double capK = std::min(remBeforeTail, budget * P.fburst1);
      if (capK < 0.25) { s.restoreBest(); break; }

      auto [dk, bk] = runFleetBurst(cycle, stallK, capK, true, handoffR, handoffR >= 0);
      if (dk > 0) {
        failStreak = 0;
        lastNearMiss = 1 << 30;
      } else {
        lastNearMiss = bk;
        if (bk <= 3) failStreak = std::min(failStreak + 1, 1);
        else failStreak++;
        distAtLastFail = s.bTotal;
        usedAtLastFail = s.bUsed;
      }
      cycle++;
    }
  }

  // ---- SA Final puro (polimento de distância até o limite) ----
  s.drainR = -1;
  s.restoreBest();
  if (!g_stop && elapsed() < limit) {
    double pNow = std::clamp(prog(), 0.0, 0.99);
    double tFinalStart = (failStreak == 0 && cycle > 0)
        ? std::max(30.0, P.t0 * std::pow(0.65, std::min(cycle, 4)))
        : std::max(15.0, P.t0 * std::pow(P.tf / P.t0, pNow * 0.75));
    runSaBurst(cycle, limit - elapsed(), tFinalStart, P.tf, true, false);
  }

  s.restoreBest();
  s.print();
  fprintf(stderr, "iter=%lld (frota=%lld sa=%lld) rotas=%d dist=%lld t=%.2f\n",
          totFleetIt + totSaIt, totFleetIt, totSaIt, s.bUsed, s.bTotal, elapsed());
  return 0;
}
