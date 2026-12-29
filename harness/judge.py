"""Juiz: único processo que compila, executa, verifica e grava resultados.

Roda FORA do sandbox do agente. O agente só fala com ele por um socket (uma linha JSON por pedido).
O solver é código não confiável: compila e roda em bwrap, sem rede e com o disco somente leitura.
Só o que o verificador confirma entra no placar; o custo declarado pelo solver é ignorado.
"""
import json
import os
import queue
import random
import shutil
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import procs
import safefs
import sandbox
import stats
import verify
from ledger import Ledger
from memory import Memory

ROOT = Path(__file__).resolve().parent.parent
STATE = Path(os.environ.get("LAB_STATE", ROOT)).resolve()  # um estado por braço de experimento
DATA, RESULTS, WORK = ROOT / "data", STATE / "results", STATE / "workspace"
CTL, IPC = STATE / "ctl", STATE / "ipc"
PROFILE = os.environ.get("LAB_PROFILE", "C")  # "B": o harness anterior, sem sonda nem arquivo de candidatos
_sealed = ROOT / "sealed" / "sealed.json"
SEALED = set(json.loads(_sealed.read_text())["instances"]) if _sealed.exists() else set()


# um núcleo físico fica fora do juiz: é onde rodam o kernel do agente e as compilações
_physical, _cores = procs.physical_cpus()
CPUS = _physical[:-1][:int(os.environ.get("LAB_CORES", len(_physical) - 1))]
SPARE = ",".join(map(str, _cores[-1]))
CORES = len(CPUS)
CXX = ["g++", "-O3", "-march=native", "-std=c++17"]
BUDGET = float(os.environ.get("LAB_BUDGET_CORE_H", "24")) * 3600  # segundos-núcleo deste estado
MAX_TIME = 3600.0
PUBLIC = json.loads((DATA / "xtw_bks_table.json").read_text())
_budget_file = RESULTS / "budget.json"  # o gasto sobrevive a reinicializações
_saved = json.loads(_budget_file.read_text()) if _budget_file.exists() else {}
spent = _saved.get("spent", 0.0) + _saved.get("kernel", 0.0)  # kernels de sessões anteriores já morreram
kernel_cpu = 0.0

free_cores = queue.Queue()
for c in CPUS:
    free_cores.put(c)
pool = ThreadPoolExecutor(CORES)
lock = threading.RLock()
ledger = Ledger(RESULTS / "ledger.jsonl")
memory = Memory(STATE / "memory", ledger)
memory_lock = threading.Lock()
tickets = {}


def jail(rw):
    """O solver vê o sistema e o diretório do trabalho; não vê data/, o projeto nem a pasta pessoal."""
    return sandbox.base() + ["--bind", str(rw), "/tmp/job", "--die-with-parent"]


def instance_path(name):
    if name in SEALED:  # mesma mensagem de instância inexistente: a recusa não revela o holdout
        raise ValueError("instância desconhecida ou indisponível")
    for folder in ("xtw", "xltw_test"):
        p = DATA / folder / f"{name}.vrp"
        if p.name == f"{name}.vrp" and p.is_file():
            return p
    raise ValueError("instância desconhecida ou indisponível")


def manifest():
    """Hashes dos dados, fixados na primeira execução. Dado alterado interrompe o juiz."""
    path = RESULTS / "manifest.json"
    now = {str(p.relative_to(ROOT)): verify.sha256(p) for p in sorted(DATA.rglob("*")) if p.is_file()}
    if not path.exists():
        path.write_text(json.dumps(now, indent=0))
    elif json.loads(path.read_text()) != now:
        raise SystemExit("data/ divergiu do manifesto; recuse os resultados até explicar a mudança")


def agent_bytes(rel):
    """Lê um caminho que o agente escolheu: workspace/ (sem seguir atalhos), o solver semente ou um
    fonte que o próprio juiz arquivou."""
    parts = Path(rel).parts
    if parts[:1] == ("workspace",):
        return safefs.read_bytes(WORK, Path(*parts[1:]))
    if parts == ("core", "sisr.cpp"):
        return (ROOT / rel).read_bytes()
    if parts[:2] == ("results", "bin") and len(parts) == 3 and parts[2].endswith((".cpp", ".py")):
        return safefs.read_bytes(RESULTS / "bin", parts[2])
    raise ValueError(f"arquivo fora de workspace/: {rel}")


def build(source):
    """Prepara um solver (.cpp compilado em sandbox ou .py interpretado) e devolve (caminho, hash, ext)."""
    text = agent_bytes(source)
    ext = ".py" if str(source).endswith(".py") else ".cpp"
    digest = verify.hashlib.sha256(text).hexdigest()
    out = RESULTS / "bin" / (digest[:16] + (".py" if ext == ".py" else ""))
    with lock:
        if not out.exists():
            out.parent.mkdir(parents=True, exist_ok=True)
            if ext == ".py":
                out.write_bytes(text)
            else:
                with tempfile.TemporaryDirectory() as tmp:
                    (Path(tmp) / "solver.cpp").write_bytes(text)
                    code, _, err = sandbox.run(sandbox.limits(cpu_s=120) + ["taskset", "-c", SPARE] + jail(tmp)
                                               + CXX + ["-o", "/tmp/job/solver", "/tmp/job/solver.cpp"], 300)
                    if code:
                        raise ValueError("falha de compilação:\n" + err[:3000])
                    out.with_suffix(".cpp").write_bytes(text)
                    out.write_bytes(safefs.read_bytes(tmp, "solver"))
                    out.chmod(0o755)
    return out, digest, ext


def place_init(spec, name, tmp):
    """Copia a solução inicial para o diretório do trabalho e devolve o hash."""
    if spec == "bks":
        data = (DATA / "xtw_bks" / f"{name}.sol").read_bytes()
    elif spec == "best":
        data = (RESULTS / "best" / f"{name}.sol").read_bytes()
    else:
        data = agent_bytes(spec)
    (tmp / "init.sol").write_bytes(data)
    return verify.sha256(tmp / "init.sol")


def record(name, routes, meta):
    """Verifica uma solução e, se viável, grava no ledger e atualiza o melhor conhecido do laboratório."""
    inst_file = instance_path(name)
    ok, k, d, why = verify.check(verify.read_instance(inst_file), routes)
    entry = dict(meta, instance=name, instance_sha=verify.sha256(inst_file), feasible=ok,
                 routes=k, distance=d, reason=why, verifier_sha=verify.sha256(verify.__file__))
    with lock:
        entry["id"] = ledger.next_id()
        if ok:
            text = verify.format_solution(routes, d)
            sol = RESULTS / "runs" / f"{entry['id']:06d}-{name}.sol"
            sol.parent.mkdir(exist_ok=True)
            sol.write_text(text)
            entry["solution_sha"] = verify.sha256(sol)
            best = RESULTS / "best" / f"{name}.sol"
            old = verify.parse_solutions(best.read_text()) if best.exists() else None
            entry["improved_lab"] = old is None or (k, d) < verify.check(verify.read_instance(inst_file), old)[1:3]
            ref = PUBLIC.get(name)
            entry["beats_public"] = bool(ref) and (k, d) < (ref["routes"], ref["distance"])
            if entry["improved_lab"]:
                best.parent.mkdir(exist_ok=True)
                best.write_text(text)
        ledger.append(entry)
    keys = ("id", "instance", "feasible", "routes", "distance", "reason", "improved_lab", "beats_public")
    return {x: entry[x] for x in keys if x in entry}


def run_job(build_info, job):
    binary, digest, ext = build_info
    name, limit, seed = job["instance"], float(job["time"]), int(job["seed"])
    args = [str(a) for a in job.get("args", [])]
    core = free_cores.get()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            target_name = "solver.py" if ext == ".py" else "solver"
            shutil.copy(binary, tmp / target_name)
            shutil.copy(instance_path(name), tmp / "instance.vrp")
            init_sha = None
            if job.get("init"):
                init_sha = place_init(job["init"], name, tmp)
                args += ["--init", "/tmp/job/init.sol"]
            if job.get("pool"):
                args += ["--pool", "/tmp/job/pool.txt"]
            runner = ["/usr/bin/python3", "/tmp/job/solver.py"] if ext == ".py" else ["/tmp/job/solver"]
            cmd = sandbox.limits(cpu_s=limit + 30) + ["taskset", "-c", str(core)] + jail(tmp) + runner + [
                "/tmp/job/instance.vrp", str(limit), str(seed)] + args
            start = time.monotonic()
            code, stdout, stderr = sandbox.run(cmd, limit + 30)
            wall = time.monotonic() - start
            meta = dict(kind="run", time_limit=limit, wall=round(wall, 2), seed=seed, args=job.get("args", []),
                        init=job.get("init"), init_sha=init_sha, source_sha=digest,
                        label=str(job.get("label", ""))[:60], returncode=code, stderr=stderr[-300:])
            res = record(name, verify.parse_solutions(stdout), meta)
            res["wall"] = meta["wall"]
            if stderr:
                tr = RESULTS / "traces" / f"{res['id']:06d}.log"
                tr.parent.mkdir(parents=True, exist_ok=True)
                tr.write_text(stderr[:1_000_000], errors="replace")
                res["trace"] = f"results/traces/{res['id']:06d}.log"
            if job.get("pool") and os.path.lexists(tmp / "pool.txt"):
                try:  # o solver controla este arquivo: nada de atalhos, e o destino é fora do seu alcance
                    data = safefs.read_bytes(tmp, "pool.txt")
                    dest = RESULTS / "pools" / name
                    dest.mkdir(parents=True, exist_ok=True)
                    (dest / f"{res['id']}.txt").write_bytes(data)
                except ValueError as exc:
                    res["pool_recusado"] = str(exc)
            return res
    except subprocess.TimeoutExpired:
        return {"instance": name, "feasible": False, "reason": "estourou o tempo"}
    finally:
        free_cores.put(core)


def account_kernel():
    """CPU gasta dentro do REPL do agente, lida de fora e somada ao orçamento."""
    global kernel_cpu
    try:
        kernel_cpu = max(kernel_cpu, procs.tree_cpu(json.loads((CTL / "pids.json").read_text())[1]))
    except (OSError, ValueError, IndexError):
        pass


def save_budget():
    _budget_file.write_text(json.dumps({"spent": spent, "kernel": kernel_cpu}))


def budget():
    with lock:
        account_kernel()
        save_budget()
        return {"gasto_nucleo_h": round((spent + kernel_cpu) / 3600, 4), "total_nucleo_h": round(BUDGET / 3600, 2),
                "kernel_nucleo_h": round(kernel_cpu / 3600, 4), "nucleos": CORES}


def positive_time(value):
    t = float(value)
    if not 0 < t <= MAX_TIME:  # também recusa NaN; tempo negativo devolveria orçamento
        raise ValueError(f"tempo fora de (0, {MAX_TIME:.0f}] s: {value}")
    return t


def charge(seconds):
    """Debita CPU do orçamento, persistindo antes de gastar."""
    global spent
    with lock:
        account_kernel()
        if spent + kernel_cpu + seconds > BUDGET:
            raise ValueError(f"orçamento de CPU esgotado: {budget()}")
        spent += seconds
        save_budget()


def champion():
    """Fonte do solver campeão. Só o juiz escreve esta escolha."""
    path = RESULTS / "champion.json"
    if not path.exists():
        return "core/sisr.cpp"
    digest = json.loads(path.read_text())["sha"]
    return str((RESULTS / "bin" / digest[:16]).with_suffix(".cpp").relative_to(STATE))


def prepare(items):
    """Valida, cobra e compila antes de executar."""
    for _, j in items:
        instance_path(j["instance"])
    charge(sum(positive_time(j["time"]) for _, j in items))
    return {src: build(src or champion()) for src in {src for src, _ in items}}


def run_batch(items):
    """items = [(fonte, job)]. Tudo no mesmo pool (A e B intercalados)."""
    infos = prepare(items)
    return list(pool.map(lambda it: run_job(infos[it[0]], it[1]), items))


def evaluate(jobs, source=None):
    return run_batch([(source, j) for j in jobs])


def submit_batch(jobs, source=None):
    """Lote assíncrono: cobra já, devolve um bilhete; o agente continua trabalhando."""
    infos = prepare([(source, j) for j in jobs])
    futures = [pool.submit(run_job, infos[source], j) for j in jobs]
    with lock:
        ticket = len(tickets) + 1
        tickets[ticket] = futures
    return ticket


def result(ticket, wait=False):
    futures = tickets[int(ticket)]
    if not wait and not all(f.done() for f in futures):
        return {"pronto": False, "concluidos": sum(f.done() for f in futures), "total": len(futures)}
    return {"pronto": True, "resultados": [f.result() for f in futures]}


def compare(a, b, instances=None, time_limit=30.0, repeats=3, early_stop=True):
    """Comparação pareada A x B. As sementes são sorteadas pelo juiz (o agente não as escolhe) e,
    por padrão, as instâncias são as de validação em data/holdout.json."""
    names = instances or json.loads((ROOT / "harness" / "holdout.json").read_text())
    seeds = [random.SystemRandom().randrange(1, 2**31) for _ in range(repeats)]
    # racing: blocos de CORES pares (A e B), com parada antecipada. Os pares são embaralhados pelo juiz.
    pairs = [(n, s) for n in names for s in seeds]
    random.SystemRandom().shuffle(pairs)
    out, stopped = {"A": [], "B": []}, None
    for i in range(0, len(pairs), CORES):
        block = pairs[i:i + CORES]
        res = run_batch([(cfg.get("source"), dict(instance=n, time=time_limit, seed=s, args=cfg.get("args", []),
                                                   label=f"compare-{tag}"))
                         for n, s in block for tag, cfg in (("A", a), ("B", b))])
        out["A"] += res[0::2]
        out["B"] += res[1::2]
        if not early_stop or i + CORES >= len(pairs):
            continue
        keys = [[(r["routes"], r["distance"]) if r["feasible"] else (10**9, 0) for r in out[t]] for t in "AB"]
        wa = sum(x < y for x, y in zip(*keys))
        wb = sum(y < x for x, y in zip(*keys))
        n_ = wa + wb
        if stats.sign_p(wa, wb) < stats.INTERIM:
            stopped = "diferença decidida"
        elif len(keys[0]) >= 2 * CORES and wb <= 0.3 * n_:
            stopped = "B sem chance"
        if stopped:
            break
    wins = {"A": 0, "B": 0, "empate": 0}
    gaps = []
    for ra, rb in zip(out["A"], out["B"]):
        ka = (ra["routes"], ra["distance"]) if ra["feasible"] else (10**9, 0)
        kb = (rb["routes"], rb["distance"]) if rb["feasible"] else (10**9, 0)
        wins["A" if ka < kb else "B" if kb < ka else "empate"] += 1
        if ra["feasible"] and rb["feasible"]:
            gaps.append((rb["routes"] - ra["routes"], 100 * (rb["distance"] / ra["distance"] - 1)))
    p = stats.sign_p(wins["A"], wins["B"])
    threshold = stats.final_threshold(len(pairs), CORES) if early_stop else 0.05
    significant = stopped == "diferença decidida" or (len(out["A"]) == len(pairs) and p < threshold)
    return {"pares": len(out["A"]), "pares_previstos": len(pairs), "parada": stopped, "vitorias": wins, "p_sinal": round(p, 4), "significativo": significant,
            "B_menos_A_rotas_media": round(sum(g[0] for g in gaps) / max(1, len(gaps)), 3),
            "B_menos_A_distancia_pct": round(sum(g[1] for g in gaps) / max(1, len(gaps)), 3),
            "ids": {t: [r.get("id") for r in out[t]] for t in out}}


def submit(path, instance, note=""):
    """Solução construída pelo agente (ex.: recombinação). Passa pelo mesmo verificador."""
    instance_path(instance)
    text = agent_bytes(str(path)).decode()
    return record(instance, verify.parse_solutions(text), {"kind": "submit", "label": note})


def test_solver(source, time_limit=20.0, repeats=2):
    """Como o test_world_model() do Seal: valida o contrato e, se passar, o próprio harness faz a busca
    (comparação pareada contra o campeão nas instâncias de validação) e promove o que for melhor."""
    small = ["XTW-n101", "XTW-n502", "XTW-n1001"]
    res = evaluate([dict(instance=n, time=10, seed=7, label="contrato") for n in small], source)
    fails = [f"{r['instance']}: {r['reason']}" for r in res if not r["feasible"]]
    fails += [f"{r['instance']}: estourou o tempo ({r['wall']}s)" for r in res if r.get("wall", 0) > 11.5]
    if fails:
        return {"contrato": "REPROVADO", "falhas": fails}
    cmp = compare({"source": champion()}, {"source": source}, time_limit=time_limit, repeats=repeats)
    cmp.pop("ids_", None)
    better = (cmp["significativo"] and cmp["vitorias"]["B"] > cmp["vitorias"]["A"]
              and cmp["B_menos_A_rotas_media"] <= 0)
    if better:
        digest = build(source)[1]
        with lock:
            (RESULTS / "champion.json").write_text(json.dumps({"sha": digest, "from": source}))
    if PROFILE != "B":
        archive(source, "testado por test_solver" + (" e promovido" if better else ""),
                {k: v for k, v in cmp.items() if k != "ids"})
    return {"contrato": "ok", "promovido": better, "contra_campeao": cmp}


def archive(source, note, measured=None):
    """Arquivo de candidatos: algoritmo não promovido também é material para descobertas futuras."""
    digest = build(source)[1]
    row = dict(sha=digest[:16], fonte=str((RESULTS / "bin" / digest[:16]).with_suffix(".cpp").relative_to(STATE)),
               nota=note, medido=measured, ts=round(time.time()))
    with lock, open(RESULTS / "candidates.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return row


def keep(source, note):
    return archive(source, note)


def candidates():
    path = RESULTS / "candidates.jsonl"
    return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []


def probe(source, instance, args=(), time_limit=10.0, init=None, seed=1):
    """Instrumento de investigação criado pelo agente: compila, roda num núcleo do juiz e devolve a saída
    crua. Cobra CPU, mas não entra no placar nem no ledger."""
    inst = instance_path(instance)
    time_limit = positive_time(time_limit)
    charge(time_limit)
    binary = build(source)[0]
    core = free_cores.get()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            shutil.copy(binary, tmp / "solver")
            shutil.copy(inst, tmp / "instance.vrp")
            argv = [str(a) for a in args]
            if init:
                place_init(init, instance, tmp)
                argv += ["--init", "/tmp/job/init.sol"]
            cmd = sandbox.limits(cpu_s=time_limit + 30) + ["taskset", "-c", str(core)] + jail(tmp) + [
                "/tmp/job/solver", "/tmp/job/instance.vrp", str(time_limit), str(int(seed))] + argv
            code, stdout, stderr = sandbox.run(cmd, time_limit + 30)
            return {"returncode": code, "stdout": stdout[-4000:], "stderr": stderr[-4000:]}
    finally:
        free_cores.put(core)


def campaign(wall_seconds=300, time_limit=60.0, instances=None, warm_public=True):
    """Busca automática com o solver campeão: amostragem de Thompson decide onde gastar CPU."""
    names = [n for n in (instances or [n for n, v in PUBLIC.items() if not v["optimal"]]) if n not in SEALED]
    stats = {n: [0, 0] for n in names}
    for e in ledger.entries():
        if e.get("label") == "campanha" and e["instance"] in stats:
            stats[e["instance"]][0 if e.get("improved_lab") else 1] += 1
    rng = random.SystemRandom()
    time_limit = positive_time(time_limit)
    end, done, gains = time.monotonic() + min(float(wall_seconds), 1800), 0, []
    while time.monotonic() + time_limit < end:
        order = sorted((n for n in names), key=lambda n: -rng.betavariate(1 + stats[n][0], 1 + stats[n][1]))
        jobs = []
        for n in order[:CORES]:
            have = (RESULTS / "best" / f"{n}.sol").exists()
            init = "best" if have else ("bks" if warm_public else None)
            if warm_public and have and rng.random() < 0.3:
                init = "bks"
            args = ["--warmfleet", "1", "--fleet", "0.3", "--t0", str(rng.choice([30, 100, 300]))] if init else []
            jobs.append(dict(instance=n, time=time_limit, seed=rng.randrange(1, 2**31), args=args, init=init,
                             pool=True, label="campanha"))
        for r in evaluate(jobs):
            done += 1
            stats[r["instance"]][0 if r.get("improved_lab") else 1] += 1
            if r.get("improved_lab") and r.get("beats_public"):
                gains.append((r["instance"], r["routes"], r["distance"]))
    best = {}
    for n, k, d in gains:
        best[n] = min(best.get(n, (k, d)), (k, d))
    return {"execucoes": done, "melhoraram_a_publica": best, "orcamento": budget()}


def remote_submit(source, jobs, shards=8, timeout=600):
    """Submete lote remoto (Kaggle + Colab) fora do sandbox, validando fonte e instâncias (nunca sealed/)."""
    text = agent_bytes(source or champion())
    ext = ".py" if str(source or champion()).endswith(".py") else ".cpp"
    for j in jobs:
        instance_path(j["instance"])
        positive_time(j["time"])
    with tempfile.TemporaryDirectory() as tmp:
        sp = Path(tmp) / f"solver{ext}"
        sp.write_bytes(text)
        jp = Path(tmp) / "jobs.json"
        jp.write_text(json.dumps(jobs))
        p = subprocess.run([sys.executable, str(ROOT / "research" / "remote_batch.py"), "submit",
                            "--solver", str(sp), "--jobs", str(jp),
                            "--shards", str(min(8, max(1, int(shards)))),
                            "--timeout", str(min(1800, max(60, int(timeout))))],
                           capture_output=True, text=True, timeout=180)
        if p.returncode:
            raise ValueError((p.stderr or p.stdout)[-1500:])
        return p.stdout.strip()


def remote_collect(ticket, wait=600):
    """Coleta e re-verifica localmente um lote remoto (Kaggle + Colab)."""
    t = str(ticket).strip().split(":")[0]
    p = subprocess.run([sys.executable, str(ROOT / "research" / "remote_batch.py"), "collect", t,
                        "--wait", str(min(1800, max(0, int(wait))))],
                       capture_output=True, text=True, timeout=int(wait) + 120)
    summary = ROOT / "research" / "remote_runs" / t / "summary.json"
    if summary.exists():
        return json.loads(summary.read_text())
    return (p.stdout + "\n" + p.stderr).strip()[-2000:]


OPS = {"budget": budget, "champion": champion, "test_solver": test_solver, "campaign": campaign,
       "evaluate": evaluate, "compare": compare, "submit": submit,
       "remote_submit": remote_submit, "remote_collect": remote_collect,
       "audit_chain": lambda: ledger.check(), "ping": lambda: "ok", "submit_batch": submit_batch, "result": result}


def memory_op(name):
    def call(*args):
        with memory_lock:
            return getattr(memory, name)(*args)
    return call


OPS.update({f"mem_{n}": (lambda f: lambda args=(): f(*args))(memory_op(n))
            for n in ("hypothesis", "conclude", "note", "recall", "log_cell")})
if PROFILE != "B":
    OPS.update(probe=probe, keep=keep, candidates=candidates)


class Handler(socketserver.StreamRequestHandler):
    def handle(self):
        start, mono, before, op, error = time.time(), time.monotonic(), spent, "?", None
        try:
            req = json.loads(self.rfile.readline(1 << 22))
            op = req.pop("op")
            reply = {"ok": OPS[op](**req)}
        except Exception as exc:  # o erro volta para o agente decidir
            error = f"{type(exc).__name__}: {exc}"
            reply = {"erro": error}
        if op not in ("budget", "champion", "ping", "result") and not op.startswith("mem_"):  # latência e uso de núcleos de cada ciclo experimental
            wall, core_s = time.monotonic() - mono, spent - before
            row = dict(ts=round(start), op=op, wall_s=round(wall, 1), core_s=round(core_s, 1),
                       uso_dos_nucleos=round(core_s / (wall * CORES), 3) if wall > 0 else 0, erro=error)
            with lock, open(RESULTS / "ops.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        self.wfile.write((json.dumps(reply) + "\n").encode())


class Server(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True


def main():
    for p in (RESULTS, WORK, CTL, IPC):
        p.mkdir(parents=True, exist_ok=True)
    manifest()
    sock = IPC / "judge.sock"
    sock.unlink(missing_ok=True)
    print("juiz pronto", file=sys.stderr, flush=True)
    Server(str(sock), Handler).serve_forever()


if __name__ == "__main__":
    main()
