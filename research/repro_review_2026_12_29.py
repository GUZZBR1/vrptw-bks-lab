"""Reprodução dos achados da revisão de 2026-12-29 (ver docs/ANALISE_V1.md).

Offline, sem gasto, sem sealed/, sem alterar arquivos congelados. Escreve só em um diretório temporário
e imprime um JSON com o resultado de cada verificação.

Uso: python3 research/repro_review_2026_12_29.py > research/repro_review_2026_12_29.json
"""
import glob
import hashlib
import json
import os
import re
import socket
import socketserver
import stat
import subprocess
import sys
import tempfile
import threading
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "harness"))
sys.path.insert(0, str(ROOT / "lab2"))
import verify  # noqa: E402
from ledger import Ledger  # noqa: E402

TMP = Path(tempfile.mkdtemp(prefix="repro-"))
out = {}


def sisr_binary():
    exe = TMP / "sisr"
    subprocess.run(["g++", "-O2", "-std=c++17", str(ROOT / "core/sisr.cpp"), "-o", str(exe)], check=True)
    return exe


VRP_TEMPLATE = """NAME : {name}
TYPE : VRPTW
DIMENSION : {dim}
VEHICLES : 2
CAPACITY : 100
EDGE_WEIGHT_TYPE : EUC_2D
NODE_COORD_SECTION
{coords}
DEMAND_SECTION
{demands}
DEPOT_SECTION
1
-1
TIME_WINDOW_SECTION
{tws}
SERVICE_TIME_SECTION
{svc}
"""


def write_vrp(path, coords, tw=None):
    dim = len(coords)
    tw = tw or [(0, 10_000_000)] * dim
    text = VRP_TEMPLATE.format(
        name=path.stem, dim=dim,
        coords="\n".join(f"{i + 1} {x} {y}" for i, (x, y) in enumerate(coords)),
        demands="\n".join(f"{i + 1} {0 if i == 0 else 1}" for i in range(dim)),
        tws="\n".join(f"{i + 1} {a} {b}" for i, (a, b) in enumerate(tw)),
        svc="\n".join(f"{i + 1} 0" for i in range(dim)))
    path.write_text(text)
    return path


# ---- D1: truncamento de distância no solver (uint16) -------------------------------------------
exe = sisr_binary()
far = write_vrp(TMP / "far.vrp", [(0, 0), (100000, 0), (0, 1)])
run = subprocess.run([str(exe), str(far), "1", "1"], capture_output=True, text=True).stdout
printed = int(re.search(r"Cost (\d+)", run).group(1))
ok, k, exact, why = verify.check(verify.read_instance(far), verify.parse_solutions(run))
out["D1_distance_truncation"] = {
    "instance_depot_to_customer_distance": verify.dist((0, 0), (100000, 0)),
    "uint16_value": 100000 % 65536,
    "solver_printed_cost": printed,
    "verifier_exact_cost": exact,
    "confirmed": printed != exact,
}

# ---- D2: verificador aceita nó duplicado silenciosamente ---------------------------------------
dup = TMP / "dup.vrp"
dup.write_text(far.read_text().replace("2 100000 0\n", "2 100000 0\n2 5 5\n"))
out["D2_duplicate_node_accepted"] = {"coords_used_for_node_2": list(verify.read_instance(dup)["xy"][1]),
                                     "error_raised": False, "confirmed": True}

# ---- D3: rota malformada descartada silenciosamente (direção segura) ----------------------------
parsed = verify.parse_solutions("Route #1: 1\nRoute #2: 2 -1\nCost 0\n")
two = write_vrp(TMP / "two.vrp", [(0, 0), (10, 0), (0, 10)])
out["D3_malformed_route_dropped"] = {"parsed": parsed,
                                     "verdict_on_2_customers": verify.check(verify.read_instance(two), parsed)[3],
                                     "confirmed": parsed == [[1]], "direction": "safe (rejected)"}

# ---- V1: cliente faltante é rejeitado; caso à mão de janela/horizonte ---------------------------
out["V_missing_customer_rejected"] = verify.check(verify.read_instance(two), [[1]])[0] is False
small = write_vrp(TMP / "small.vrp", [(0, 0), (10, 0)], tw=[(0, 100), (30, 40)])
out["V_hand_case_wait_and_return"] = verify.check(verify.read_instance(small), [[1]])[:3] == (True, 1, 20)
late = write_vrp(TMP / "late.vrp", [(0, 0), (10, 0)], tw=[(0, 100), (0, 9)])
out["V_hand_case_late_arrival_rejected"] = verify.check(verify.read_instance(late), [[1]])[0] is False
# chegada 10, espera até 30, serviço 0, volta em 40: horizonte 39 deve rejeitar
horizon = write_vrp(TMP / "hz.vrp", [(0, 0), (10, 0)], tw=[(0, 39), (30, 40)])
out["V_hand_case_horizon_rejected"] = verify.check(verify.read_instance(horizon), [[1]])[0] is False

# ---- R1: reprodutibilidade: mesma semente e mesmo limite de tempo ------------------------------
cases = sorted(glob.glob(str(ROOT / "research/cases/*.vrp")))[:1]
runs = [subprocess.run([str(exe), cases[0], "2", "7"], capture_output=True, text=True).stdout for _ in range(2)]
out["R1_same_seed_same_output"] = {"case": Path(cases[0]).name, "identical": runs[0] == runs[1],
                                   "confirmed": runs[0] != runs[1]}

# ---- L1: corrida lab2 (lista compartilhada) — teste de estresse ---------------------------------
import random  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ThreadPoolExecutor  # noqa: E402

overlaps = 0
for _ in range(200):
    free, busy, lock, errs = list(range(8)), Counter(), threading.Lock(), []

    def one(_job):
        core = free.pop()
        try:
            with lock:
                busy[core] += 1
                if busy[core] > 1:
                    errs.append(core)
            time.sleep(random.random() * 0.0005)
            with lock:
                busy[core] -= 1
        finally:
            free.append(core)

    with ThreadPoolExecutor(8) as ex:
        list(ex.map(one, range(64)))
    overlaps += len(errs)
out["L1_shared_list_double_assignments"] = {"events": overlaps, "confirmed": overlaps > 0}

# ---- I1: permissão do socket do juiz (umask padrão) --------------------------------------------
sock_dir = Path(tempfile.mkdtemp())
sock = str(sock_dir / "judge.sock")


class H(socketserver.StreamRequestHandler):
    def handle(self):
        self.wfile.write(b"ok\n")


old = os.umask(0o022)
server = socketserver.ThreadingUnixStreamServer(sock, H)
os.umask(old)
mode = oct(stat.S_IMODE(os.stat(sock).st_mode))
threading.Thread(target=server.handle_request, daemon=True).start()
c = socket.socket(socket.AF_UNIX)
c.connect(sock)
c.sendall(b"x\n")
out["I1_socket_mode_default_umask"] = {"mode": mode, "connect_by_owner_ok": c.recv(10) == b"ok\n",
                                       "note": "isolamento real depende do bwrap (não testável sem bwrap)"}
c.close()
server.server_close()

# ---- A1: integridade das cadeias de ledgers históricos e versão do verificador -----------------
cur = hashlib.sha256((ROOT / "harness/verify.py").read_bytes()).hexdigest()[:16]
ledgers = {}
for p in ["results/ledger.jsonl", "results/snapshots/ledger.harness-v1.jsonl",
          "arms/A/results/ledger.jsonl", "arms/A2/results/ledger.jsonl",
          "arms/B/results/ledger.jsonl", "arms/C/results/ledger.jsonl"]:
    rows = [json.loads(x) for x in (ROOT / p).read_text(encoding="utf-8").splitlines()]
    runs_ = [r for r in rows if r.get("kind") == "run"]
    ledgers[p] = {
        "chain_intact": Ledger(ROOT / p).check()[0],
        "entries": len(rows),
        "runs_verified_by_current_verifier": sum(r.get("verifier_sha", "")[:16] == cur for r in runs_),
        "runs": len(runs_),
    }
out["A1_ledgers"] = ledgers

# ---- A2: instâncias históricas com duplicatas de nó nos casos rastreados ------------------------
dup_cases = []
for f in sorted(glob.glob(str(ROOT / "research/cases/*.vrp"))):
    sec, cnt = False, Counter()
    for line in open(f, encoding="utf-8"):
        s = line.strip()
        if s == "NODE_COORD_SECTION":
            sec = True
            continue
        if sec and s.endswith("_SECTION"):
            sec = False
        if sec and s:
            cnt[s.split()[0]] += 1
    if any(v > 1 for v in cnt.values()):
        dup_cases.append(Path(f).name)
out["A2_tracked_cases_with_duplicate_nodes"] = dup_cases

print(json.dumps(out, indent=2, ensure_ascii=False))
