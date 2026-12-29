"""Ambiente controlado de recuperação: ferramentas da LLM (MCP via stdio) e juiz, num processo confiável.

    python lab2/env.py prepare                 # separa casos de desenvolvimento e de confirmação (uma vez)
    python lab2/env.py baseline                # SISR nas duas partições, pelo mesmo juiz
    python lab2/env.py confirm arquivo_do_workspace nome  # avaliação confirmatória (fora do alcance do agente)

Sem argumentos, serve as ferramentas. O agente só tem estas ferramentas; todo código dele roda em sandbox,
sem rede, vendo apenas cases/ (instâncias e soluções antigas, nunca as soluções-alvo) e workspace/.
Fica fora de harness/, que continua congelado.
"""
import hashlib
import json
import os
import random
import secrets
import select
import shutil
import signal
import subprocess
import sys
import tempfile
import queue
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "harness"))
from persistence import save_json
import cluster  # noqa: E402
import infra_v2  # noqa: E402
import procs  # noqa: E402
import safefs  # noqa: E402
import sandbox  # noqa: E402
import verify  # noqa: E402

LAB = ROOT / "lab2"
STATE = Path(os.environ.get("LAB2_STATE", str(LAB / "state")))
CASES, WORK = STATE / "cases", STATE / "workspace"
SECRET = STATE / "judge"  # alvos, partição, log, binários: nunca montado no sandbox
_physical, _cores = procs.physical_cpus()
CPUS, SPARE = _physical[:-1], ",".join(map(str, _cores[-1]))
BUDGET = 4 * 3600  # segundos-núcleo do agente
CXX = ["g++", "-O3", "-march=native", "-std=c++17"]
REMOTE = STATE / "remote"


def jail(*binds):
    return sandbox.base() + list(binds) + ["--die-with-parent"]


def load(path, default):
    return json.loads(path.read_text()) if path.exists() else default


def budget_store():
    """Orçamento compartilhado (M8): pode apontar para o mesmo arquivo do juiz via LAB_SHARED_BUDGET."""
    path = Path(os.environ.get("LAB_SHARED_BUDGET", str(SECRET / "budget.json")))
    return infra_v2.SharedBudget(path, BUDGET)


def core_lock_path():
    """Trava de núcleos compartilhada (M7): pode apontar para a mesma trava do juiz via LAB_CORE_LOCK."""
    return Path(os.environ.get("LAB_CORE_LOCK", str(SECRET / "cores.lock")))


def spent():
    return budget_store().spent()


def spend(seconds):
    total = budget_store().adjust(seconds)
    save_json(SECRET / "spent.json", total)
    return total


def _sanitize_vrp(text, name):
    out = []
    for line in text.splitlines():
        if line.startswith("NAME"):
            out.append(f"NAME : {name}")
        elif line.startswith("COMMENT"):
            continue
        else:
            out.append(line)
    return "\n".join(out) + "\n"


def prepare():
    if STATE.exists():
        raise SystemExit("estado já existe")
    for d in (CASES / "dev", WORK, REMOTE, SECRET / "confirm", SECRET / "bin"):
        d.mkdir(parents=True)
    rows = {r["id"]: r for r in json.loads((ROOT / "research/recovery.json").read_text()) if r["kind"] == "histórico"}
    # um caso por instância (partições de instâncias disjuntas), estratificados por dificuldade e tamanho:
    # de cada três casos vizinhos nessa ordem, um sorteado vai para a confirmação
    sweep = json.loads((ROOT / "research/classic_sweep.json").read_text())
    ease = {c: [min(1, (rows[c]["antigo"][1] - r["d"]) / (rows[c]["antigo"][1] - rows[c]["alvo"][1]))
                for r in sweep if r["id"] == c] for c in rows}
    order = sorted(rows, key=lambda c: (sum(ease[c]) / len(ease[c]), rows[c]["rotas"], c))
    rng = random.Random(20261228)
    held = {rng.choice(order[i:i + 3]) for i in range(0, len(order), 3)}
    ids = sorted(rows)
    rng.shuffle(ids)
    meta = {}
    for i, cid in enumerate(ids):
        part = "confirm" if cid in held else "dev"
        name = f"caso{i:02d}"  # nome neutro: não revela a instância nem o passo
        folder = CASES / "dev" if part == "dev" else SECRET / "confirm"
        raw_vrp = (ROOT / "research/cases" / f"{cid}.vrp").read_text()
        (folder / f"{name}.vrp").write_text(_sanitize_vrp(raw_vrp, name))
        shutil.copy(ROOT / "research/cases" / f"{cid}.old.sol", folder / f"{name}.old.sol")
        meta[name] = dict(part=part, origem=cid, antigo=rows[cid]["antigo"], alvo=rows[cid]["alvo"])
    validate(meta)
    save_json(SECRET / "meta.json", meta)
    shutil.copy(ROOT / "core/sisr.cpp", WORK / "sisr.cpp")


def relabel(folder, name, tmp, rng):
    """Embaralha os números dos clientes: decorar uma solução pelo índice deixa de funcionar."""
    I = verify.read_instance(folder / f"{name}.vrp")
    old = verify.parse_solutions((folder / f"{name}.old.sol").read_text())
    order = list(range(1, I["n"] + 1))
    rng.shuffle(order)
    ids = [0] + order
    pos = {c: i for i, c in enumerate(ids)}
    head = _sanitize_vrp((folder / f"{name}.vrp").read_text().split("NODE_COORD_SECTION")[0], name)
    text = [head.rstrip("\n")]
    for sec, row in (("NODE_COORD_SECTION", lambda c: "%d %d" % tuple(I["xy"][c])), ("DEMAND_SECTION", lambda c: str(I["q"][c])),
                     ("SERVICE_TIME_SECTION", lambda c: str(I["s"][c])), ("TIME_WINDOW_SECTION", lambda c: "%d %d" % tuple(I["tw"][c]))):
        text += [sec] + [f"{k + 1} {row(c)}" for k, c in enumerate(ids)]
    (tmp / "instance.vrp").write_text("\n".join(text + ["DEPOT_SECTION", "1", "-1", "EOF"]) + "\n")
    routes = [[pos[c] for c in r] for r in old]
    J = verify.read_instance(tmp / "instance.vrp")
    ok, _, d, why = verify.check(J, routes)
    assert ok, why
    (tmp / "init.sol").write_text(verify.format_solution(routes, d))
    return J


def build(text):
    if len(text) > 200_000:
        raise ValueError("fonte acima de 200 KB")
    out = SECRET / "bin" / hashlib.sha256(text).hexdigest()[:16]
    if not out.exists():
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "solver.cpp").write_bytes(text)
            code, _, err = sandbox.run(sandbox.limits(cpu_s=120) + ["taskset", "-c", SPARE] + jail("--bind", tmp, "/tmp/job")
                                       + CXX + ["-o", "/tmp/job/solver", "/tmp/job/solver.cpp"], 300)
            if code:
                raise ValueError("falha de compilação:\n" + err[:3000])
            out.write_bytes(safefs.read_bytes(tmp, "solver"))
            out.chmod(0o755)
            out.with_suffix(".cpp").write_bytes(text)
    return out


def validate(meta):
    counts = {part: sum(m['part'] == part for m in meta.values()) for part in ('dev', 'confirm')}
    if len(meta) != 36 or counts != {'dev': 24, 'confirm': 12}:
        raise ValueError('partição incompleta: esperado 24 dev e 12 confirm')
    for m in meta.values():
        k, d = m['antigo']
        kt, dt = m['alvo']
        if k != kt or not 0 < dt < d:
            raise ValueError('alvo incompatível com recuperação de distância')
    return meta


def metadata():
    return validate(load(SECRET / 'meta.json', {}))


def evaluate(text, part, limit, seeds, *, replay=None, binary=None):
    seeds = tuple(seeds)
    meta = metadata()
    jobs = [(n, s) for n, m in sorted(meta.items()) if m["part"] == part for s in seeds]
    if not jobs or len(set(jobs)) != len(jobs):
        raise ValueError('lote vazio ou repetido')
    binary = binary or build(text)
    folder = CASES / "dev" if part == "dev" else SECRET / "confirm"
    # fila thread-safe: cada worker retira um núcleo exclusivo e o devolve ao terminar
    # (o kernel do agente está congelado: o juiz usa todos os núcleos físicos)
    free = queue.Queue()
    for c in _physical:
        free.put(c)

    def one(job):
        name, seed = job
        permutation = secrets.randbits(128) if replay is None else replay[job]
        core = free.get()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                tmp = Path(tmp)
                J = relabel(folder, name, tmp, random.Random(permutation))
                shutil.copy(binary, tmp / "solver")
                cmd = sandbox.limits(cpu_s=limit + 10) + ["taskset", "-c", str(core)] + jail("--bind", str(tmp), "/tmp/job") + [
                    "/tmp/job/solver", "/tmp/job/instance.vrp", str(limit), str(seed), "--init", "/tmp/job/init.sol"]
                start = time.monotonic()
                try:
                    code, out, err = sandbox.run(cmd, limit + 5)
                except subprocess.TimeoutExpired:
                    return dict(case=name, seed=seed, permutation=permutation, ok=False, why="estourou o tempo", wall=limit + 5)
                wall = time.monotonic() - start
                ok, k, d, why = verify.check(J, verify.parse_solutions(out))
                if wall > limit * 1.05 + 1:
                    ok, why = False, "estourou o tempo"
                return dict(case=name, seed=seed, permutation=permutation, ok=ok, k=k, d=d, why=why if ok or code == 0 else err[-200:], wall=wall)
        finally:
            free.put(core)

    with infra_v2.CoreLease(core_lock_path()):
        with ThreadPoolExecutor(len(_physical)) as ex:
            results = list(ex.map(one, jobs))
    if [(r['case'], r['seed']) for r in results] != jobs:
        raise ValueError('lote incompleto')
    return results


def score(results):
    """Parcela do ganho conhecido recuperada em cada caso (0 a 100%), com o mesmo peso para todos.
    O alvo de cada caso nunca é devolvido ao agente."""
    meta = metadata()
    if not results:
        raise ValueError('avaliação vazia')
    part = meta[results[0]['case']]['part']
    expected = {(name, r['seed']) for name, m in meta.items() if m['part'] == part for r in results}
    if len(results) != len(expected) or {(r['case'], r['seed']) for r in results} != expected:
        raise ValueError('cobertura incompleta ou repetida')
    rows, by = [], {}
    for r in results:
        m = meta[r["case"]]
        (k0, d0), (_, d1) = m["antigo"], m["alvo"]
        gain = part = 0
        if r["ok"] and (r["k"], r["d"]) < (k0, d0):
            gain = d0 - r["d"] if r["k"] == k0 else d0 - d1
            part = 1 if r["k"] < k0 else min(1, gain / (d0 - d1))
        by.setdefault(r["case"], []).append(part)
        rows.append(dict(r, antigo=[k0, d0], ganho=gain, parcela=part))
    return 100 * sum(sum(v) / len(v) for v in by.values()) / len(by), rows


def report(rows, pct):
    by = {}
    for r in rows:
        by.setdefault(r["case"], []).append(r)
    lines = [f"recuperação (média por caso): {pct:.1f}% | casos melhorados: {sum(any(x['ganho'] > 0 for x in v) for v in by.values())}/{len(by)}"
             f" | execuções inválidas: {sum(not r['ok'] for r in rows)}"]
    gains = [f"{c}:" + "/".join(str(x["ganho"]) for x in v) for c, v in sorted(by.items()) if any(x["ganho"] for x in v)]
    lines.append("ganho de distância por semente (os demais casos: 0): " + (" ".join(gains) or "nenhum"))
    bad = [f"{r['case']}: {r['why'][:80]}" for r in rows if not r["ok"]]
    if bad:
        lines.append("inválidas: " + "; ".join(bad[:3]))
    return "\n".join(lines)


def tool_evaluate(source, time_limit=10, seeds=2):
    time_limit, seeds = min(30.0, max(1.0, float(time_limit))), min(2, max(1, int(seeds)))
    text = safefs.read_bytes(WORK, source)
    n = sum(m["part"] == "dev" for m in metadata().values())
    reserve = n * seeds * (time_limit + 5)
    try:
        KERNEL.pause()
        store = budget_store()
        snap = store.snapshot()
        if snap["spent"] + reserve > snap["total"]:
            return "recusado: orçamento de CPU insuficiente"
        binary = build(text)
        try:
            # A failed/interrupted batch retains its reservation; never refund unknown work.
            total = store.charge(reserve)
        except ValueError:
            return "recusado: orçamento de CPU insuficiente"
        save_json(SECRET / "spent.json", total)
        results = evaluate(text, "dev", time_limit, range(1, seeds + 1), binary=binary)
        pct, rows = score(results)
        total = store.adjust(sum(r["wall"] for r in rows) - reserve)
        save_json(SECRET / "spent.json", total)
    finally:
        KERNEL.resume()
    digest = hashlib.sha256(text).hexdigest()[:16]
    with open(SECRET / "log.jsonl", "a") as f:
        f.write(json.dumps(dict(t=time.time(), source=source, sha=digest, time=time_limit, seeds=seeds, pct=pct, rows=rows)) + "\n")
    return report(rows, pct)


KERNEL_CODE = r"""
import json, os, sys, tempfile, traceback
ask, reply = os.fdopen(os.dup(0)), os.fdopen(os.dup(1), "w")
out = tempfile.TemporaryFile()
os.dup2(os.open(os.devnull, os.O_RDONLY), 0)
os.dup2(out.fileno(), 1); os.dup2(out.fileno(), 2)
sys.stdout = os.fdopen(1, "w", buffering=1, closefd=False); sys.stderr = os.fdopen(2, "w", buffering=1, closefd=False)
sys.path.insert(0, "/tmp/work")
main = type(sys)("__main__"); sys.modules["__main__"] = main  # multiprocessing acha as funções das células
space = main.__dict__
for line in ask:
    out.seek(0); out.truncate()
    try:
        exec(compile(json.loads(line), "<celula>", "exec"), space)
    except BaseException:
        traceback.print_exc()
    sys.stdout.flush(); sys.stderr.flush()
    size = out.seek(0, 2); out.seek(max(0, size - 8000))
    reply.write(json.dumps(out.read().decode(errors="replace")) + "\n"); reply.flush()
"""


class Kernel:
    """Python persistente em sandbox. Variáveis e processos sobrevivem entre chamadas."""
    proc, seen = None, 0.0

    def start(self):
        cpus = ",".join(str(c) for group in _cores for c in group)  # todos os processadores lógicos
        self.proc = subprocess.Popen(
            sandbox.limits(memory_gb=8, file_mb=256) + ["taskset", "-c", cpus] + jail(
                "--ro-bind", str(CASES / "dev"), "/tmp/cases", "--bind", str(WORK), "/tmp/work",
                "--ro-bind", str(REMOTE), "/tmp/remote")
            + ["--chdir", "/tmp/work", "/usr/bin/python3", "-u", "-c", KERNEL_CODE],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        self.seen = 0.0

    def pids(self):
        return procs.tree(self.proc.pid, procs.processes()) if self.proc else []

    def signal(self, sig):
        for pid in self.pids():
            try:
                os.kill(pid, sig)
            except ProcessLookupError:
                pass

    def account(self):
        if self.proc:
            total = procs.tree_cpu(self.proc.pid)
            spend(max(0.0, total - self.seen))
            self.seen = max(self.seen, total)

    def pause(self):
        self.signal(signal.SIGSTOP)
        self.signal(signal.SIGSTOP)  # segunda passada: filhos criados durante a primeira
        self.account()

    def resume(self):
        self.signal(signal.SIGCONT)

    def stop(self):
        self.account()
        self.signal(signal.SIGKILL)
        if self.proc:
            self.proc.wait()
            self.proc = None

    def run(self, code, timeout):
        if not self.proc or self.proc.poll() is not None:
            self.start()
        try:
            self.proc.stdin.write(json.dumps(code) + "\n")
            self.proc.stdin.flush()
            fd, data, end = self.proc.stdout.fileno(), b"", time.monotonic() + timeout
            while not data.endswith(b"\n"):
                if not select.select([fd], [], [], max(0, end - time.monotonic()))[0]:
                    self.stop()
                    return f"estourou {timeout}s: o kernel foi reiniciado (variáveis perdidas; arquivos em /tmp/work continuam)"
                chunk = os.read(fd, 1 << 16)
                if not chunk or len(data) > 1 << 20:
                    raise ValueError("kernel encerrou")
                data += chunk
            out = json.loads(data)
        except (OSError, ValueError):
            self.stop()
            return "o kernel morreu e será reiniciado (variáveis perdidas)"
        self.account()
        return str(out)[-8000:]


KERNEL = Kernel()


def tool_python(code, timeout=120):
    if spent() >= BUDGET:
        return "recusado: orçamento de CPU esgotado"
    return KERNEL.run(code, min(900, max(5, int(timeout)))) or "(sem saída)"


def farm():
    return cluster.Cluster(STATE, CASES / "dev")


def tool_cluster_submit(script, files=(), shards=8, timeout=600):
    return farm().submit(WORK, script, files, shards, timeout)


def tool_cluster_collect(ticket, wait=600):
    return farm().collect(ticket, wait)


def tool_memory(text):
    with open(SECRET / "notes.md", "a") as f:
        f.write(f"- {text[:2000]}\n")
    return "registrado"


S = {"type": "string"}
TOOLS = [
    dict(name="python", description="Executa código no seu kernel Python 3 persistente (variáveis e funções sobrevivem), em "
         "sandbox sem rede, com 8 núcleos físicos. cwd=/tmp/work (gravável); /tmp/cases tem os casos de desenvolvimento (somente "
         "leitura). numpy, scipy, multiprocessing e g++ disponíveis. timeout até 900 s.", inputSchema=dict(type="object", properties={"code": S, "timeout": {"type": "integer"}},
                                                                 required=["code"])),
    dict(name="evaluate", description="Juiz: compila um .cpp de workspace (caminho relativo), roda em todos os casos de "
         "desenvolvimento (8 núcleos) e devolve a parcela recuperada do ganho conhecido. time_limit 1..30 s (padrão 10), seeds 1..2. 48 execuções de 10 s levam ~1 min; de 30 s, ~3 min.",
         inputSchema=dict(type="object", properties={"source": S, "time_limit": {"type": "number"}, "seeds": {"type": "integer"}},
                          required=["source"])),
    dict(name="cluster_submit", description="Roda um script seu (arquivo .py em workspace) em até 8 máquinas remotas ao mesmo tempo, sem rede: 5 com 4 "
         "vCPUs, 2 com 2 vCPUs e 1 com 24 vCPUs (a última da lista); use os.cpu_count() para ocupar cada uma por inteiro. Cada máquina executa `python3 script.py i n` com "
         "cwd=/tmp/work, contendo só os `files` que você listar, e os casos em /tmp/cases; o que for gravado em /tmp/work/out "
         "volta (até 2 MB). Assíncrono: ida e volta leva ~30 s além da execução; continue trabalhando e colete depois. "
         "Máquina diferente da local: compare sempre com a referência rodada no mesmo lote.",
         inputSchema=dict(type="object", properties={"script": S, "files": {"type": "array", "items": S},
                                                     "shards": {"type": "integer"}, "timeout": {"type": "integer"}},
                          required=["script"])),
    dict(name="cluster_collect", description="Espera até `wait` segundos (0..900) e devolve saída e arquivos de um lote remoto.",
         inputSchema=dict(type="object", properties={"ticket": S, "wait": {"type": "number"}}, required=["ticket"])),
    dict(name="memory", description="Grava uma descoberta durável, reapresentada nas próximas sessões.",
         inputSchema=dict(type="object", properties={"text": S}, required=["text"])),
]


def serve():
    for line in sys.stdin:
        msg = json.loads(line)
        method, mid = msg.get("method"), msg.get("id")
        if mid is None:
            continue
        result = {}
        if method == "initialize":
            result = {"protocolVersion": msg["params"].get("protocolVersion", "2025-06-18"),
                      "capabilities": {"tools": {}}, "serverInfo": {"name": "lab", "version": "2"}}
        elif method == "tools/list":
            result = {"tools": TOOLS}
        elif method == "tools/call":
            try:
                fn = {"python": tool_python, "evaluate": tool_evaluate, "memory": tool_memory,
                      "cluster_submit": tool_cluster_submit, "cluster_collect": tool_cluster_collect}[msg["params"]["name"]]
                text = fn(**msg["params"].get("arguments", {}))
                text += f"\n[custos] CPU usada {spent() / 3600:.2f} de {BUDGET / 3600:.2f} núcleo-h"
                result = {"content": [{"type": "text", "text": text}]}
            except Exception as exc:
                result = {"content": [{"type": "text", "text": f"erro: {exc}"}], "isError": True}
        print(json.dumps({"jsonrpc": "2.0", "id": mid, "result": result}), flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "prepare":
        prepare()
    elif cmd == "baseline":
        text = (SECRET / "reference.cpp").read_bytes()
        for part, seeds in (("dev", (1, 2)), ("confirm", (1, 2, 3, 4))):
            pct, rows = score(evaluate(text, part, 30, seeds))
            save_json(SECRET / f"baseline-{part}.json", dict(pct=pct, rows=rows))
            print(part, report(rows, pct).splitlines()[0])
    elif cmd == "confirm":
        pct, rows = score(evaluate(safefs.read_bytes(WORK, sys.argv[2]), "confirm", 30, (1, 2, 3, 4)))
        save_json(SECRET / f"confirm-{sys.argv[3]}.json", dict(pct=pct, rows=rows))
        print(report(rows, pct))
    elif not cmd:
        serve()
    else:
        raise SystemExit(__doc__)
