"""Lotes remotos de exploração em paralelo usando Kaggle + Colab via lab2/cluster.py.

Não altera harness/ (congelado) nem lab2/. Toda solução que volta do remoto é
re-verificada localmente com harness/verify_v2.py; o custo declarado pelo worker é ignorado.
Instâncias de sealed/ são recusadas.

Uso:
  python3 research/remote_batch.py start-colab
  python3 research/remote_batch.py stop-colab
  python3 research/remote_batch.py submit --solver core/sisr.cpp --jobs jobs.json [--shards 7] [--timeout 600]
  python3 research/remote_batch.py collect lote001 [--wait 600]
  python3 research/remote_batch.py run --solver core/sisr.cpp --jobs jobs.json [--shards 7] [--timeout 600] [--wait 600]

Formato de jobs.json (lista JSON):
  [
    {"instance": "XLTW-Test-n1048", "time": 30, "seed": 1, "args": [], "tag": "A", "pair_id": 0},
    {"instance": "XLTW-Test-n1048", "time": 30, "seed": 1, "args": ["--chave", "1"], "tag": "B", "pair_id": 0}
  ]
Jobs com o mesmo "pair_id" sempre rodam no mesmo shard (mesma máquina remota).
"""
import argparse
import json
import shutil
import sys
import tempfile
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "harness"))
sys.path.insert(0, str(ROOT / "lab2"))

import cluster  # noqa: E402
import verify_v2   # noqa: E402  (V2: o remoto não usa mais o verificador V1)

DATA = ROOT / "data"
STATE = ROOT / "research" / "remote_state"
EMPTY_CASES = STATE / "empty_cases"
OUT_ROOT = ROOT / "research" / "remote_runs"

_sealed_file = ROOT / "sealed" / "sealed.json"
SEALED = set(json.loads(_sealed_file.read_text())["instances"]) if _sealed_file.exists() else set()

WORKER_SCRIPT = textwrap.dedent(r'''
    import json
    import os
    import shutil
    import subprocess
    import sys
    import time
    from concurrent.futures import ThreadPoolExecutor
    from pathlib import Path

    shard = int(sys.argv[1])
    shards = int(sys.argv[2])
    work = Path.cwd()
    out = work / "out"
    out.mkdir(exist_ok=True)

    meta = json.loads((work / "manifest.json").read_text())
    all_jobs = meta["jobs"]
    solver_name = meta["solver"]
    is_cpp = solver_name.endswith(".cpp")

    # Agrupa por pair_id (quando existe) para manter A e B na mesma máquina
    groups = {}
    for idx, job in enumerate(all_jobs):
        key = ("p", job["pair_id"]) if "pair_id" in job and job["pair_id"] is not None else ("i", idx)
        groups.setdefault(key, []).append((idx, job))
    ordered_groups = list(groups.values())
    my_jobs = [item for g in ordered_groups[shard::shards] for item in g]

    if not my_jobs:
        (out / "results.json").write_text(json.dumps({"shard": shard, "jobs": []}, indent=2))
        print(f"shard {shard}/{shards}: 0 jobs atribuídos")
        raise SystemExit(0)

    if is_cpp:
        exe = work / "solver_bin"
        t0 = time.monotonic()
        comp = subprocess.run(
            ["g++", "-O3", "-march=native", "-std=c++17", str(work / solver_name), "-o", str(exe)],
            capture_output=True, text=True, timeout=180
        )
        if comp.returncode != 0:
            (out / "compile_error.txt").write_text(comp.stderr[-4000:])
            print(f"ERRO de compilação:\n{comp.stderr[-1500:]}")
            raise SystemExit(2)
        print(f"shard {shard}: compilado em {time.monotonic() - t0:.2f}s")
        runner = [str(exe)]
    else:
        runner = [sys.executable, str(work / solver_name)]

    ncpu = os.cpu_count() or 1
    workers = max(1, ncpu // 2) if ncpu >= 4 else ncpu
    cores = list(range(0, ncpu, 2))[:workers] if ncpu >= 4 else list(range(workers))
    has_taskset = shutil.which("taskset") is not None
    print(f"shard {shard}/{shards}: {len(my_jobs)} jobs, cpus={ncpu}, workers={workers}, cores={cores}")

    import queue
    core_q = queue.Queue()
    for c in cores:
        core_q.put(c)

    def run_one(item):
        idx, job = item
        core = core_q.get()
        try:
            inst_file = work / "instances" / f"{job['instance']}.vrp"
            limit = float(job["time"])
            seed = int(job["seed"])
            args = [str(a) for a in job.get("args", [])]
            cmd = runner + [str(inst_file), str(limit), str(seed)] + args
            if has_taskset:
                cmd = ["taskset", "-c", str(core)] + cmd
            t0 = time.monotonic()
            try:
                p = subprocess.run(cmd, capture_output=True, text=True, timeout=limit + 45)
                wall = round(time.monotonic() - t0, 2)
                sol_name = f"job_{idx:04d}.sol"
                (out / sol_name).write_text(p.stdout)
                trace_name = None
                if p.stderr:
                    trace_name = f"job_{idx:04d}.log"
                    (out / trace_name).write_text(p.stderr[-20000:])
                return {
                    "idx": idx,
                    "job": job,
                    "core": core,
                    "code": p.returncode,
                    "wall": wall,
                    "sol_file": sol_name,
                    "trace_file": trace_name,
                }
            except subprocess.TimeoutExpired:
                return {
                    "idx": idx,
                    "job": job,
                    "core": core,
                    "code": -9,
                    "wall": round(time.monotonic() - t0, 2),
                    "sol_file": None,
                    "trace_file": None,
                }
        finally:
            core_q.put(core)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(run_one, my_jobs))

    (out / "results.json").write_text(json.dumps({"shard": shard, "cpus": ncpu, "workers": workers, "jobs": results}, indent=2))
    print(f"shard {shard}: concluído ({len(results)} jobs)")
''')


def make_farm():
    STATE.mkdir(parents=True, exist_ok=True)
    (STATE / "judge").mkdir(parents=True, exist_ok=True)
    EMPTY_CASES.mkdir(parents=True, exist_ok=True)
    return cluster.Cluster(STATE, EMPTY_CASES)


def resolve_instance(name):
    if name.endswith(".vrp"):
        name = name[:-4]
    if name in SEALED:
        raise ValueError(f"instância recusada (indisponível): {name}")
    for folder in ("xtw", "xltw_test"):
        p = DATA / folder / f"{name}.vrp"
        if p.name == f"{name}.vrp" and p.is_file():
            return name, p
    raise ValueError(f"instância não encontrada em data/xtw ou data/xltw_test: {name}")


def prepare_bundle_dir(tmp: Path, solver_path: Path, jobs: list):
    if not solver_path.is_file():
        raise FileNotFoundError(f"solver não encontrado: {solver_path}")
    if solver_path.suffix not in (".cpp", ".py"):
        raise ValueError("solver deve ser .cpp ou .py")

    solver_name = f"solver{solver_path.suffix}"
    shutil.copy2(solver_path, tmp / solver_name)

    inst_dir = tmp / "instances"
    inst_dir.mkdir(parents=True, exist_ok=True)
    rel_files = [solver_name, "manifest.json"]
    seen = set()
    clean_jobs = []
    for raw in jobs:
        name, src = resolve_instance(raw["instance"])
        if name not in seen:
            seen.add(name)
            shutil.copy2(src, inst_dir / f"{name}.vrp")
            rel_files.append(f"instances/{name}.vrp")
        j = {
            "instance": name,
            "time": float(raw["time"]),
            "seed": int(raw["seed"]),
            "args": [str(a) for a in raw.get("args", [])],
        }
        if "tag" in raw:
            j["tag"] = str(raw["tag"])
        if "pair_id" in raw:
            j["pair_id"] = raw["pair_id"]
        clean_jobs.append(j)

    (tmp / "manifest.json").write_text(json.dumps({"solver": solver_name, "jobs": clean_jobs}, indent=2))
    (tmp / "script.py").write_text(WORKER_SCRIPT)
    return rel_files


def cmd_submit(args):
    farm = make_farm()
    jobs = json.loads(Path(args.jobs).read_text())
    if not isinstance(jobs, list) or not jobs:
        raise SystemExit("jobs.json precisa ser uma lista JSON não vazia")
    solver_path = Path(args.solver)
    if not solver_path.is_absolute():
        solver_path = ROOT / solver_path
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        files = prepare_bundle_dir(tmp, solver_path, jobs)
        msg = farm.submit(tmp, "script.py", files=files, shards=args.shards, timeout=args.timeout)
    print(msg)
    return msg.split(":")[0] if msg.startswith("lote") else None


def verify_ticket(ticket: str):
    ticket_dir = STATE / "remote" / ticket
    if not ticket_dir.exists():
        raise SystemExit(f"nenhum resultado encontrado em {ticket_dir}")
    out_dir = OUT_ROOT / ticket
    out_dir.mkdir(parents=True, exist_ok=True)
    verified = []
    inst_cache = {}
    for shard_dir in sorted(ticket_dir.glob("shard*")):
        res_file = shard_dir / "results.json"
        if not res_file.exists():
            print(f"AVISO: {shard_dir.name} sem results.json")
            continue
        payload = json.loads(res_file.read_text())
        for item in payload.get("jobs", []):
            job = item["job"]
            name = job["instance"]
            if name not in inst_cache:
                _, p = resolve_instance(name)
                inst_cache[name] = verify_v2.read_instance(p)
            sol_name = item.get("sol_file")
            if sol_name and (shard_dir / sol_name).exists():
                sol_text = (shard_dir / sol_name).read_text(errors="replace")
                ok, k, d, why = verify_v2.check_text(inst_cache[name], sol_text)
            else:
                ok, k, d, why = False, None, None, "sem solução"
            verified.append({
                "shard": payload.get("shard"),
                "cpus": payload.get("cpus"),
                "idx": item["idx"],
                "instance": name,
                "tag": job.get("tag"),
                "pair_id": job.get("pair_id"),
                "seed": job["seed"],
                "time": job["time"],
                "args": job.get("args", []),
                "wall": item.get("wall"),
                "code": item.get("code"),
                "feasible": ok,
                "routes": k,
                "distance": d,
                "reason": why,
            })
    verified.sort(key=lambda r: r["idx"])
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(verified, indent=2))
    n_ok = sum(1 for r in verified if r["feasible"])
    print(f"Verificados {len(verified)} jobs ({n_ok} viáveis). Salvo em {summary_path}")


def cmd_collect(args):
    farm = make_farm()
    msg = farm.collect(args.ticket, wait=args.wait)
    print(msg)
    verify_ticket(args.ticket)


def main():
    ap = argparse.ArgumentParser(description="Execução remota em paralelo (Kaggle + Colab) fora do harness congelado")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("start-colab", help="Abre sessões CPU do Colab configuradas em lab2/cluster.py")
    sub.add_parser("stop-colab", help="Encerra as sessões do Colab abertas")

    p_sub = sub.add_parser("submit", help="Envia um lote para Kaggle + Colab")
    p_sub.add_argument("--solver", required=True, help="Caminho para solver .cpp ou .py")
    p_sub.add_argument("--jobs", required=True, help="Arquivo JSON com a lista de jobs")
    p_sub.add_argument("--shards", type=int, default=7, help="Número de máquinas (padrão: 7 = 5 Kaggle + 2 Colab)")
    p_sub.add_argument("--timeout", type=int, default=600, help="Limite por shard em segundos")

    p_col = sub.add_parser("collect", help="Coleta e re-verifica localmente um lote enviado")
    p_col.add_argument("ticket", help="Nome do lote (ex.: lote001)")
    p_col.add_argument("--wait", type=int, default=600, help="Espera máxima em segundos")

    p_run = sub.add_parser("run", help="Envia, espera, coleta e re-verifica localmente")
    p_run.add_argument("--solver", required=True)
    p_run.add_argument("--jobs", required=True)
    p_run.add_argument("--shards", type=int, default=7)
    p_run.add_argument("--timeout", type=int, default=600)
    p_run.add_argument("--wait", type=int, default=600)

    args = ap.parse_args()
    if args.cmd == "start-colab":
        print("Colab pronto:", make_farm().start_colab())
    elif args.cmd == "stop-colab":
        make_farm().stop_colab()
        print("Sessões do Colab encerradas.")
    elif args.cmd == "submit":
        cmd_submit(args)
    elif args.cmd == "collect":
        cmd_collect(args)
    elif args.cmd == "run":
        ticket = cmd_submit(args)
        if ticket:
            args.ticket = ticket
            cmd_collect(args)


if __name__ == "__main__":
    main()
