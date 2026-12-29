// Busca decomposta por rotas: re-otimiza o subproblema formado por K rotas vizinhas e guarda
// o ganho de cada região em separado (aceitação local, não global).
//   dec instancia tempo semente --init sol [--k K] [--iters_per_customer m] [--t0 T] [--tf T] [--trace 1]
#define main sisr_main
#include "sisr_v2.cpp"
#undef main
#include <unistd.h>

static long long routeDist(const Instance& in, const vector<int>& v) {
  long long d = 0;
  int p = 0;
  for (int c : v) d += in.d(p, c), p = c;
  return d + in.d(p, 0);
}

// tenta eliminar uma rota do subproblema (lista de ejeção por contadores de ausência)
static bool dropOne(Solver& S, long long maxIt, long long& iterations) {
  const Instance& in = S.in;
  auto before = S.snapshot();
  int k0 = S.used;
  std::vector<long long> absCnt(in.n + 1, 0);
  int pick = -1;
  double val = 1e300;
  for (int r = 0; r < (int)S.R.size(); r++) {
    if (S.R[r].v.empty()) continue;
    double s = S.R[r].v.size() + S.rng.real() * 8;
    if (s < val) val = s, pick = r;
  }
  S.begin();
  S.removeSegment(pick, 0, (int)S.R[pick].v.size(), 0, 0);
  S.commit();
  S.maxRoutes = k0 - 1;
  std::vector<int> oldAbs;
  for (long long it = 0; it < maxIt && !g_stop && !S.absent.empty(); it++, iterations++) {
    long long od = S.total;
    int ou = S.used;
    oldAbs = S.absent;
    S.begin();
    S.ruin();
    S.recreate();
    if (!S.absent.empty()) {
      std::vector<int> still, out;
      for (int c : S.absent)
        if (!S.tryEject(c, absCnt, out)) still.push_back(c);
      still.insert(still.end(), out.begin(), out.end());
      S.absent.swap(still);
    }
    long long sn = 0, so = 0;
    for (int c : S.absent) sn += absCnt[c];
    for (int c : oldAbs) so += absCnt[c];
    bool accept = S.absent.size() < oldAbs.size() || sn < so || (sn == so && S.absent.size() == oldAbs.size());
    for (int c : S.absent) absCnt[c]++;
    if (accept)
      S.commit();
    else
      S.rollback(od, ou, oldAbs);
  }
  if (S.absent.empty() && S.used < k0) return true;
  S.restore(before);
  S.maxRoutes = k0;
  return false;
}

int main(int argc, char** argv) {
  auto start = std::chrono::steady_clock::now();
  auto elapsed = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(); };
  if (argc < 4) return 2;
  std::signal(SIGTERM, on_term);
  std::signal(SIGINT, on_term);
  double limit = atof(argv[2]);
  uint64_t seed = strtoull(argv[3], nullptr, 10);
  std::map<std::string, std::string> opt;
  for (int i = 4; i + 1 < argc; i += 2) opt[argv[i] + 2] = argv[i + 1];
  auto num = [&](const char* k, double def) { return opt.count(k) ? atof(opt[k].c_str()) : def; };
  int kmin = (int)num("kmin", 8), kmax = (int)num("kmax", 16);
  double ipc = num("ipc", 250), t0 = num("t0", 200), tf = num("tf", 0.3);
  bool trace = num("trace", 0) > 0;
  double fleetIt = num("fleet_it", 100), pfleet = num("pfleet", 0.05);
  long long drops = 0;
  Instance in;
  in.load(argv[1]);
  vector<vector<int>> sol;
  if (opt.count("init"))
    sol = readSolution(opt["init"].c_str(), in.n);
  else {
    // sem solução inicial: o SISR global constrói uma na fração warm_frac do tempo
    FILE* tmp = tmpfile();
    fflush(stdout);
    int keep = dup(1);
    dup2(fileno(tmp), 1);
    std::string t = std::to_string(limit * num("warm_frac", 0.45));
    // a construção só reduz a frota (fleet = 1: todo o tempo); a distância fica para a decomposição
    // fleet_frac: fração do tempo total para a frota; o resto de warm_frac é SA global (distância)
    std::string fk = "--fleet", sk = "--stall",
                one = std::to_string(std::min(1.0, num("fleet_frac", 1) / num("warm_frac", 0.45)));
    char* a[] = {argv[0], argv[1], const_cast<char*>(t.c_str()), argv[3], const_cast<char*>(fk.c_str()),
                 const_cast<char*>(one.c_str()), const_cast<char*>(sk.c_str()), const_cast<char*>(one.c_str()), nullptr};
    sisr_main(num("pure", 1) > 0 ? 8 : 4, a);
    fflush(stdout);
    dup2(keep, 1);
    std::string path = "/proc/self/fd/" + std::to_string(fileno(tmp));
    sol = readSolution(path.c_str(), in.n);
    fclose(tmp);
  }
  Rng rng(seed);
  vector<uint32_t> tried(sol.size(), 0);
  long long total = 0;
  for (auto& r : sol) total += routeDist(in, r);
  long long initial = total, iterations = 0, subs = 0, wins = 0;
  bool usePool = opt.count("pool");  // rotas boas para a recombinação por particionamento
  Pool pool;
  if (usePool)
    for (auto& r : sol) pool.add(r, (int)routeDist(in, r));
  // controle online: braços que variam o tamanho e o esforço do subproblema em torno dos valores dados;
  // recompensa = ganho por iteração, com esquecimento (o que rende muda ao longo da corrida)
  struct Arm { int dk; double fipc, ft; double gain = 0, cost = 1; };
  bool bandit = num("bandit", 0) > 0;
  std::vector<Arm> arms{{0, 1, 1}};
  if (bandit) arms = {{0, 1, 1}, {-4, 1, 1}, {4, 1, 1}, {8, 1, 1}, {0, 0.25, 1}, {0, 4, 1}, {0, 1, 0.3}, {0, 1, 3}};
  while (!g_stop && elapsed() < limit) {
    int arm = 0;
    if (bandit) {
      double top = -1;
      for (int i = 0; i < (int)arms.size(); i++) {
        double v = arms[i].gain / arms[i].cost;
        if (v > top) top = v, arm = i;
      }
      if (rng.real() < 0.25 || top <= 0) arm = rng.below((int)arms.size());
    }
    long long itBefore = iterations, totalBefore = total;
    size_t routesBefore = sol.size();
    int m = (int)sol.size();
    // região: rota semente (a menos tentada entre 3 sorteios) e as rotas mais próximas
    int a = rng.below(m);
    for (int t = 0; t < 2; t++) {
      int b = rng.below(m);
      if (tried[b] < tried[a]) a = b;
    }
    tried[a]++;
    // proximidade entre rotas: menor distância de um cliente da rota a um cliente sorteado da semente
    int pivot = sol[a][rng.below((int)sol[a].size())];
    vector<std::pair<double, int>> order;
    for (int r = 0; r < m; r++) {
      double best = 1e18;
      for (int c : sol[r]) {
        int d = in.d(pivot, c);
        double gap = std::max(0, std::max(in.e[c] - in.l[pivot], in.e[pivot] - in.l[c]) - d);
        best = std::min(best, d + 0.2 * gap);
      }
      order.push_back({r == a ? -1.0 : best, r});
    }
    std::sort(order.begin(), order.end());
    int K = std::min(m, std::max(2, kmin + arms[arm].dk + rng.below(kmax - kmin + 1)));
    vector<int> pick, global{0};
    for (int i = 0; i < K; i++) {
      pick.push_back(order[i].second);
      for (int c : sol[order[i].second]) global.push_back(c);
    }
    Instance sub;
    sub.n = (int)global.size() - 1;
    sub.Q = in.Q;
    sub.H = in.H;
    for (int g : global) {
      sub.x.push_back(in.x[g]), sub.y.push_back(in.y[g]), sub.q.push_back(in.q[g]);
      sub.s.push_back(in.s[g]), sub.e.push_back(in.e[g]), sub.l.push_back(in.l[g]);
    }
    int N = sub.n + 1;
    // M1: a sub-matriz de 16 bits só existe se a matriz da instância também existe (distâncias couberam)
    if (!in.mat.empty()) {
      sub.mat.resize((size_t)N * N);
      for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++) sub.mat[(size_t)i * N + j] = (uint16_t)in.d(global[i], global[j]);
    }
    vector<vector<int>> init;
    int id = 1;
    long long before = 0;
    for (int r : pick) {
      vector<int> v;
      for (size_t i = 0; i < sol[r].size(); i++) v.push_back(id++);
      init.push_back(v);
      before += routeDist(in, sol[r]);
    }
    Params P;
    P.cbar = num("cbar", 6), P.lmax = num("lmax", 6), P.blink = num("blink", 0.003);
    Solver S(sub, P, rng.next());
    S.restore(init);
    S.maxRoutes = K;
    vector<vector<int>> best;
    long long bestD = before;
    int bestK = K;
    long long demand = 0;
    for (int c = 1; c <= sub.n; c++) demand += sub.q[c];
    if (fleetIt > 0 && (demand + sub.Q - 1) / sub.Q < K && rng.real() < pfleet && dropOne(S, (long long)(fleetIt * sub.n), iterations)) {
      bestK = S.used, bestD = S.total, best = S.snapshot(), drops++;
    }
    long long M = (long long)(ipc * arms[arm].fipc * sub.n);
    double T = t0 * arms[arm].ft, decay = std::pow(tf / (t0 * arms[arm].ft), 1.0 / std::max(1.0, M / 128.0));
    vector<int> none;
    for (long long it = 0; it < M && !g_stop; it++, iterations++) {
      if ((it & 127) == 127) {
        T *= decay;
        if (elapsed() >= limit) break;
      }
      long long od = S.total;
      int ou = S.used;
      S.begin();
      S.ruin();
      S.recreate();
      double thr = -T * std::log(S.rng.real() + 1e-300);
      if (!(S.absent.empty() && (S.used < ou || S.total < od + thr))) {
        S.rollback(od, ou, none);
        continue;
      }
      S.commit();
      if (S.used < bestK || (S.used == bestK && S.total < bestD)) {
        bestK = S.used, bestD = S.total, best = S.snapshot();
        S.maxRoutes = bestK;
      }
    }
    subs++;
    if (bandit && subs % 50 == 0)
      for (auto& a : arms) a.gain *= 0.7, a.cost = 1 + (a.cost - 1) * 0.7;
    arms[arm].cost += (double)(iterations - itBefore);
    if (!best.empty()) {
      wins++;
      for (auto& v : best)
        for (int& c : v) c = global[c];
      total += bestD - before;
      std::sort(pick.rbegin(), pick.rend());
      for (int r : pick) sol.erase(sol.begin() + r), tried.erase(tried.begin() + r);
      for (auto& v : best) sol.push_back(v), tried.push_back(0);
      if (usePool)
        for (auto& v : best) pool.add(v, (int)routeDist(in, v));
      arms[arm].gain += (double)(totalBefore - total) + 1000.0 * (double)(routesBefore - sol.size());
      if (trace) fprintf(stderr, "ganho t=%.1f K=%d n=%d delta=%lld rotas=%d total=%lld\n", elapsed(), K, sub.n, bestD - before, (int)sol.size(), total);
    }
  }
  if (usePool) pool.write(opt["pool"].c_str());
  long long cost = 0;
  int k = 1;
  if (trace)
    for (auto& a : arms) fprintf(stderr, "braco dk=%d ipc*%.2f t*%.1f ganho/iter=%.5f iters=%.0f\n", a.dk, a.fipc, a.ft, a.gain / a.cost, a.cost);
  for (auto& r : sol) {
    printf("Route #%d:", k++);
    for (int c : r) printf(" %d", c);
    printf("\n");
    cost += routeDist(in, r);
  }
  printf("Cost %lld\n", cost);
  fprintf(stderr, "iter=%lld subproblemas=%lld melhorados=%lld rotas_eliminadas=%lld rotas=%zu dist=%lld ganho=%lld t=%.1f\n", iterations, subs, wins, drops, sol.size(), cost, initial - cost, elapsed());
  return 0;
}
