"""Recalibra a tabela OP_NS do relógio virtual de workspace/exp/champion_seq.cpp.

Compila uma cópia que conta as operações (a trajetória não muda, porque o relógio virtual continua o mesmo), roda uma
execução por núcleo, ajusta custos não negativos por mínimos quadrados e mostra a razão virtual/real por fase.
Não altera o solver: a tabela impressa é uma proposta. Requer numpy.

  python research/clock_calibration/calibrate.py --data data/xltw_test --cores 0,2,4,6 [--seconds 20]
"""
import argparse
import re
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Queue

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "workspace/exp/champion_seq.cpp"
TICK = "static inline void tick(Op o, int64_t k = 1) { g_vns += k * OP_NS[o]; }"
COUNT = """static int64_t g_cnt[OP_N];
static void calDump() {
  static double last = 0;
  const double t = wall();
  if (t - last < 0.1) return;
  last = t;
  fprintf(stderr, "CAL %.6f %.6f", t, g_vns * 1e-9);
  for (auto c : g_cnt) fprintf(stderr, " %lld", (long long)c);
  fprintf(stderr, "\\n");
}
static inline void tick(Op o, int64_t k = 1) {
  g_vns += k * OP_NS[o];
  g_cnt[o] += k;
  if (o == OP_RUIN || o == OP_PACK) calDump();
}"""


def nnls(X, y):
    s = np.maximum(np.linalg.norm(X, axis=0), 1e-9)
    A = X / s
    G, b, w = A.T @ A, A.T @ y, np.zeros(X.shape[1])
    for _ in range(20000):
        for j in range(len(b)):
            if G[j, j] > 0:
                w[j] = max(0, w[j] + (b[j] - G[j] @ w) / G[j, j])
    return w / s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--cores", default="0")
    ap.add_argument("--seconds", type=float, default=20)
    ap.add_argument("--instances", default="1048,2028,2727,3408,5061,6445,8575,10001")
    ap.add_argument("--force-pack", action="store_true", help="dispara capPack sempre, para medir OP_PACK")
    a = ap.parse_args()
    src = SRC.read_text()
    ops = [o.strip()[3:] for o in re.search(r"enum Op \{(.*?)\}", src)[1].split(",") if o.strip() != "OP_N"]
    old = [int(x) for x in re.search(r"OP_NS\[OP_N\] = \{(.*?)\}", src)[1].split(",")]
    assert len(ops) == len(old)
    assert src.count(TICK) == 1, "tick() mudou: atualize este script"
    src = src.replace(TICK, COUNT)
    if a.force_pack:
        src, k = re.subn(r"CP_FR = [\d.]+;", "CP_FR = 1e9;", src)
        assert k == 1
    cores = Queue()
    for c in a.cores.split(","):
        cores.put(c)
    with tempfile.TemporaryDirectory() as tmp:
        cpp, exe = Path(tmp) / "cal.cpp", Path(tmp) / "cal"
        cpp.write_text(src)
        subprocess.run(["g++", "-O3", "-march=x86-64-v3", "-std=c++17", cpp, "-o", exe], check=True, timeout=300)

        def run(n):
            core = cores.get()
            try:
                p = subprocess.run(["taskset", "-c", core, exe, a.data / f"XLTW-Test-n{n}.vrp", str(a.seconds), "3"],
                                   capture_output=True, text=True, timeout=a.seconds + 30, check=True)
            finally:
                cores.put(core)
            fleet = next(float(m[1]) for m in re.finditer(r"^frota .*real=([\d.]+)", p.stderr, re.M))
            rows = np.array([[float(x) for x in l.split()[1:]] for l in p.stderr.splitlines() if l.startswith("CAL")])
            return n, fleet, rows

        with ThreadPoolExecutor(cores.qsize()) as pool:
            res = list(pool.map(run, a.instances.split(",")))
    d = [np.diff(r, axis=0) for _, _, r in res]
    w = nnls(np.vstack([x[:, 2:] for x in d]), np.concatenate([x[:, 0] for x in d]) * 1e9)
    uses = sum(r[-1, 2:] for _, _, r in res)
    print("op          atual  ajuste        usos  (poucos usos: ajuste nao confiavel)")
    for o, x, y, u in zip(ops, old, w, uses):
        print(f"{o:10} {x:6} {y:7.0f} {u:11.0f}")
    print("\nrazao virtual/real      tabela atual      ajuste\ninstancia            frota  distancia   total")
    for (n, fleet, r), x in zip(res, d):
        f = r[1:, 0] <= fleet
        ratio = lambda m: x[m, 1].sum() / x[m, 0].sum() if m.any() else float("nan")
        print(f"n{n:<18} {ratio(f):6.2f} {ratio(~f):10.2f} {(x[:, 2:] @ w).sum() / x[:, 0].sum() / 1e9:7.2f}")


if __name__ == "__main__":
    main()
