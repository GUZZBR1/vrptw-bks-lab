"""Juiz V2: compila, executa, verifica (verify_v2) e grava resultados sob o Protocolo V2.

Arquivo NOVO: não altera harness/judge.py (V1 congelada) e nunca importa verify (V1).
Implementa de ponta a ponta M5–M9 de docs/PROTOCOLO_V2.md usando harness/infra_v2.py:
  - M5: verifica data/ contra o manifesto versionado docs/MANIFEST_DATA_V2.sha256 ao iniciar.
  - M6: dois sockets Unix 0600 (ipc/agent.sock para o agente; ctl/operator.sock só para o operador).
  - M7: adquire CoreLease (flock exclusivo) em toda medição local (compartilhável com lab2).
  - M8: usa SharedBudget atômico e travado (compartilhável com lab2 via LAB_SHARED_BUDGET).
  - M9: grava metadados obrigatórios (infra_v2.run_metadata) e protocol="V2" em todo registro.
"""
import hashlib
import json
import os
import queue
import random
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "harness") not in sys.path:
    sys.path.insert(0, str(ROOT / "harness"))

import infra_v2  # noqa: E402
import procs  # noqa: E402
import safefs  # noqa: E402
import sandbox  # noqa: E402
import stats  # noqa: E402
import verify_v2  # noqa: E402
from ledger import Ledger  # noqa: E402
from memory import Memory  # noqa: E402

CXX = ["g++", "-O3", "-march=native", "-std=c++17"]


class JudgeV2:
    """Instância isolável do juiz V2 (permite testes offline sem tocar no estado real)."""

    def __init__(
        self,
        state=None,
        data=None,
        manifest=None,
        budget_path=None,
        core_lock=None,
        budget_core_h=None,
        max_time=3600.0,
        profile=None,
        cores=None,
    ):
        self.root = ROOT
        self.state = Path(state or os.environ.get("LAB_STATE", ROOT)).resolve()
        self.data = Path(data or (ROOT / "data")).resolve()
        self.manifest = Path(manifest or os.environ.get("LAB_DATA_MANIFEST", infra_v2.MANIFEST)).resolve()
        self.results = self.state / "results"
        self.work = self.state / "workspace"
        self.ctl = self.state / "ctl"
        self.ipc = self.state / "ipc"
        for p in (self.results, self.work, self.ctl, self.ipc):
            p.mkdir(parents=True, exist_ok=True)

        self.protocol = "V2"
        self.profile = profile or os.environ.get("LAB_PROFILE", "C")
        self.max_time = float(max_time)

        sealed_file = self.root / "sealed" / "sealed.json"
        self.sealed = set(json.loads(sealed_file.read_text())["instances"]) if sealed_file.exists() else set()
        table = self.data / "xtw_bks_table.json"
        self.public = json.loads(table.read_text()) if table.exists() else {}

        physical, grouped = procs.physical_cpus()
        if cores is not None:
            self.cpus = list(cores)
        else:
            avail = physical[:-1] or physical
            limit = int(os.environ.get("LAB_CORES", len(avail)))
            self.cpus = avail[:max(1, limit)]
        self.spare = ",".join(map(str, grouped[-1]))
        self.cores = len(self.cpus)

        budget_total_s = float(budget_core_h if budget_core_h is not None else os.environ.get("LAB_BUDGET_CORE_H", "24")) * 3600
        self.budget_path = Path(budget_path or os.environ.get("LAB_SHARED_BUDGET", self.results / "budget.json"))
        self.budget_store = infra_v2.SharedBudget(self.budget_path, budget_total_s)
        self.core_lock = Path(core_lock or os.environ.get("LAB_CORE_LOCK", self.ctl / "cores.lock"))

        self.free_cores = queue.Queue()
        for c in self.cpus:
            self.free_cores.put(c)
        self.pool = ThreadPoolExecutor(self.cores)
        self.lock = threading.RLock()
        self.memory_lock = threading.Lock()
        self.ledger = Ledger(self.results / "ledger.jsonl")
        self.memory = Memory(self.state / "memory", self.ledger)
        self.tickets = {}
        self._servers = []

    def verify_data(self):
        """M5: valida data/ contra o manifesto versionado no Git."""
        return infra_v2.data_manifest_check(self.data, self.manifest)

    def jail(self, rw):
        return sandbox.base() + ["--bind", str(rw), "/tmp/job", "--die-with-parent"]

    def instance_path(self, name):
        if name in self.sealed:
            raise ValueError("instância desconhecida ou indisponível")
        for folder in ("xtw", "xltw_test"):
            p = self.data / folder / f"{name}.vrp"
            if p.name == f"{name}.vrp" and p.is_file():
                return p
        raise ValueError("instância desconhecida ou indisponível")

    def agent_bytes(self, rel):
        parts = Path(rel).parts
        if parts[:1] == ("workspace",):
            return safefs.read_bytes(self.work, Path(*parts[1:]))
        if parts in (("core", "sisr_v2.cpp"), ("core", "dec_v2.cpp")):
            return (self.root / rel).read_bytes()
        if parts[:2] == ("results", "bin") and len(parts) == 3 and parts[2].endswith((".cpp", ".py")):
            return safefs.read_bytes(self.results / "bin", parts[2])
        raise ValueError(f"arquivo fora do escopo V2: {rel}")

    def build(self, source):
        text = self.agent_bytes(source)
        ext = ".py" if str(source).endswith(".py") else ".cpp"
        digest = hashlib.sha256(text).hexdigest()
        out = self.results / "bin" / (digest[:16] + (".py" if ext == ".py" else ""))
        with self.lock:
            if not out.exists():
                out.parent.mkdir(parents=True, exist_ok=True)
                if ext == ".py":
                    out.write_bytes(text)
                else:
                    with tempfile.TemporaryDirectory() as tmp:
                        (Path(tmp) / "solver.cpp").write_bytes(text)
                        code, _, err = sandbox.run(
                            sandbox.limits(cpu_s=120) + ["taskset", "-c", self.spare] + self.jail(tmp)
                            + CXX + ["-o", "/tmp/job/solver", "/tmp/job/solver.cpp"], 300
                        )
                        if code:
                            raise ValueError("falha de compilação:\n" + err[:3000])
                        out.with_suffix(".cpp").write_bytes(text)
                        out.write_bytes(safefs.read_bytes(tmp, "solver"))
                        out.chmod(0o755)
        return out, digest, ext

    def place_init(self, spec, name, tmp):
        if spec == "bks":
            data = (self.data / "xtw_bks" / f"{name}.sol").read_bytes()
        elif spec == "best":
            data = (self.results / "best" / f"{name}.sol").read_bytes()
        else:
            data = self.agent_bytes(spec)
        (tmp / "init.sol").write_bytes(data)
        return verify_v2.sha256(tmp / "init.sol")

    def positive_time(self, value):
        t = float(value)
        if not 0 < t <= self.max_time:
            raise ValueError(f"tempo fora de (0, {self.max_time:.0f}] s: {value}")
        return t

    def record(self, name, solution_text, meta):
        """Verifica com verify_v2 (estrito) e grava no ledger com protocol='V2'."""
        inst_file = self.instance_path(name)
        inst = verify_v2.read_instance(inst_file)
        ok, k, d, why = verify_v2.check_text(inst, solution_text)
        entry = dict(
            meta,
            protocol=self.protocol,
            instance=name,
            instance_sha=verify_v2.sha256(inst_file),
            feasible=ok,
            routes=k,
            distance=d,
            reason=why,
            verifier_sha=verify_v2.sha256(verify_v2.__file__),
        )
        with self.lock:
            entry["id"] = self.ledger.next_id()
            if ok:
                routes = verify_v2.parse_solutions(solution_text)
                text = verify_v2.format_solution(routes, d)
                sol = self.results / "runs" / f"{entry['id']:06d}-{name}.sol"
                sol.parent.mkdir(exist_ok=True)
                sol.write_text(text)
                entry["solution_sha"] = verify_v2.sha256(sol)
                best = self.results / "best" / f"{name}.sol"
                if best.exists():
                    old_ok, ok_k, ok_d, _ = verify_v2.check_text(inst, best.read_text())
                    entry["improved_lab"] = (not old_ok) or (k, d) < (ok_k, ok_d)
                else:
                    entry["improved_lab"] = True
                ref = self.public.get(name)
                entry["beats_public"] = bool(ref) and (k, d) < (ref["routes"], ref["distance"])
                if entry["improved_lab"]:
                    best.parent.mkdir(exist_ok=True)
                    best.write_text(text)
            self.ledger.append(entry)
        keys = ("id", "protocol", "instance", "feasible", "routes", "distance", "reason", "improved_lab", "beats_public")
        return {x: entry[x] for x in keys if x in entry}

    def run_job(self, build_info, job):
        binary, digest, ext = build_info
        name, limit, seed = job["instance"], self.positive_time(job["time"]), int(job["seed"])
        iter_limit = job.get("iters")
        args = [str(a) for a in job.get("args", [])]
        if iter_limit is not None:
            args += ["--iters", str(int(iter_limit))]
        inst_file = self.instance_path(name)
        m9 = infra_v2.run_metadata(binary, inst_file, seed, limit, iter_limit=iter_limit)
        core = self.free_cores.get()
        try:
            with infra_v2.CoreLease(self.core_lock):
                with tempfile.TemporaryDirectory() as tmp:
                    tmp = Path(tmp)
                    target_name = "solver.py" if ext == ".py" else "solver"
                    shutil.copy(binary, tmp / target_name)
                    shutil.copy(inst_file, tmp / "instance.vrp")
                    init_sha = None
                    if job.get("init"):
                        init_sha = self.place_init(job["init"], name, tmp)
                        args += ["--init", "/tmp/job/init.sol"]
                    if job.get("pool"):
                        args += ["--pool", "/tmp/job/pool.txt"]
                    runner = ["/usr/bin/python3", "/tmp/job/solver.py"] if ext == ".py" else ["/tmp/job/solver"]
                    cmd = (
                        sandbox.limits(cpu_s=limit + 30) + ["taskset", "-c", str(core)] + self.jail(tmp)
                        + runner + ["/tmp/job/instance.vrp", str(limit), str(seed)] + args
                    )
                    start = time.monotonic()
                    code, stdout, stderr = sandbox.run(cmd, limit + 30)
                    wall = time.monotonic() - start
                    meta = dict(
                        m9,
                        kind="run",
                        time_limit=limit,
                        wall=round(wall, 2),
                        args=job.get("args", []),
                        init=job.get("init"),
                        init_sha=init_sha,
                        source_sha=digest,
                        label=str(job.get("label", ""))[:60],
                        returncode=code,
                        stderr=stderr[-300:],
                    )
                    res = self.record(name, stdout, meta)
                    res["wall"] = meta["wall"]
                    if stderr:
                        tr = self.results / "traces" / f"{res['id']:06d}.log"
                        tr.parent.mkdir(parents=True, exist_ok=True)
                        tr.write_text(stderr[:1_000_000], errors="replace")
                        res["trace"] = f"results/traces/{res['id']:06d}.log"
                    if job.get("pool") and os.path.lexists(tmp / "pool.txt"):
                        try:
                            data = safefs.read_bytes(tmp, "pool.txt")
                            dest = self.results / "pools" / name
                            dest.mkdir(parents=True, exist_ok=True)
                            (dest / f"{res['id']}.txt").write_bytes(data)
                        except ValueError as exc:
                            res["pool_recusado"] = str(exc)
                    return res
        except subprocess.TimeoutExpired:
            return {"protocol": self.protocol, "instance": name, "feasible": False, "reason": "estourou o tempo"}
        finally:
            self.free_cores.put(core)

    def budget(self):
        snap = self.budget_store.snapshot()
        return {
            "protocol": self.protocol,
            "gasto_nucleo_h": round(snap["spent"] / 3600, 4),
            "total_nucleo_h": round(snap["total"] / 3600, 2),
            "gasto_s": round(snap["spent"], 2),
            "total_s": round(snap["total"], 2),
            "nucleos": self.cores,
        }

    def champion(self):
        path = self.results / "champion.json"
        if not path.exists():
            return "core/sisr_v2.cpp"
        digest = json.loads(path.read_text())["sha"]
        return str((self.results / "bin" / digest[:16]).with_suffix(".cpp").relative_to(self.state))

    def prepare(self, items):
        for _, j in items:
            self.instance_path(j["instance"])
        self.budget_store.charge(sum(self.positive_time(j["time"]) for _, j in items))
        return {src: self.build(src or self.champion()) for src in {src for src, _ in items}}

    def run_batch(self, items):
        infos = self.prepare(items)
        return list(self.pool.map(lambda it: self.run_job(infos[it[0]], it[1]), items))

    def evaluate(self, jobs, source=None):
        return self.run_batch([(source, j) for j in jobs])

    def submit_batch(self, jobs, source=None):
        infos = self.prepare([(source, j) for j in jobs])
        futures = [self.pool.submit(self.run_job, infos[source], j) for j in jobs]
        with self.lock:
            ticket = len(self.tickets) + 1
            self.tickets[ticket] = futures
        return ticket

    def result(self, ticket, wait=False):
        futures = self.tickets[int(ticket)]
        if not wait and not all(f.done() for f in futures):
            return {"pronto": False, "concluidos": sum(f.done() for f in futures), "total": len(futures)}
        return {"pronto": True, "resultados": [f.result() for f in futures]}

    def compare(self, a, b, instances=None, time_limit=30.0, repeats=3, early_stop=True, iters=None):
        names = instances or json.loads((self.root / "harness" / "holdout.json").read_text())
        seeds = [random.SystemRandom().randrange(1, 2**31) for _ in range(repeats)]
        pairs = [(n, s) for n in names for s in seeds]
        random.SystemRandom().shuffle(pairs)
        out, stopped = {"A": [], "B": []}, None
        for i in range(0, len(pairs), self.cores):
            block = pairs[i:i + self.cores]
            res = self.run_batch([
                (cfg.get("source"), dict(instance=n, time=time_limit, seed=s, args=cfg.get("args", []),
                                         iters=cfg.get("iters", iters), label=f"compare-{tag}"))
                for n, s in block for tag, cfg in (("A", a), ("B", b))
            ])
            out["A"] += res[0::2]
            out["B"] += res[1::2]
            if not early_stop or i + self.cores >= len(pairs):
                continue
            keys = [[(r["routes"], r["distance"]) if r["feasible"] else (10**9, 0) for r in out[t]] for t in "AB"]
            wa = sum(x < y for x, y in zip(*keys))
            wb = sum(y < x for x, y in zip(*keys))
            n_ = wa + wb
            if stats.sign_p(wa, wb) < stats.INTERIM:
                stopped = "diferença decidida"
            elif len(keys[0]) >= 2 * self.cores and wb <= 0.3 * n_:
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
        threshold = stats.final_threshold(len(pairs), self.cores) if early_stop else 0.05
        significant = stopped == "diferença decidida" or (len(out["A"]) == len(pairs) and p < threshold)
        return {
            "protocol": self.protocol,
            "pares": len(out["A"]),
            "pares_previstos": len(pairs),
            "parada": stopped,
            "vitorias": wins,
            "p_sinal": round(p, 4),
            "significativo": significant,
            "B_menos_A_rotas_media": round(sum(g[0] for g in gaps) / max(1, len(gaps)), 3),
            "B_menos_A_distancia_pct": round(sum(g[1] for g in gaps) / max(1, len(gaps)), 3),
            "ids": {t: [r.get("id") for r in out[t]] for t in out},
        }

    def submit(self, path, instance, note=""):
        self.instance_path(instance)
        text = self.agent_bytes(str(path)).decode()
        return self.record(instance, text, {"kind": "submit", "label": note})

    def test_solver(self, source, time_limit=20.0, repeats=2):
        small = ["XTW-n101", "XTW-n502", "XTW-n1001"]
        res = self.evaluate([dict(instance=n, time=10, seed=7, label="contrato") for n in small], source)
        fails = [f"{r['instance']}: {r['reason']}" for r in res if not r["feasible"]]
        fails += [f"{r['instance']}: estourou o tempo ({r['wall']}s)" for r in res if r.get("wall", 0) > 11.5]
        if fails:
            return {"contrato": "REPROVADO", "falhas": fails}
        cmp = self.compare({"source": self.champion()}, {"source": source}, time_limit=time_limit, repeats=repeats)
        better = (cmp["significativo"] and cmp["vitorias"]["B"] > cmp["vitorias"]["A"]
                  and cmp["B_menos_A_rotas_media"] <= 0)
        if better:
            digest = self.build(source)[1]
            with self.lock:
                (self.results / "champion.json").write_text(json.dumps({"sha": digest, "from": source, "protocol": self.protocol}))
        if self.profile != "B":
            self.archive(source, "testado por test_solver" + (" e promovido" if better else ""),
                         {k: v for k, v in cmp.items() if k != "ids"})
        return {"contrato": "ok", "promovido": better, "contra_campeao": cmp}

    def archive(self, source, note, measured=None):
        digest = self.build(source)[1]
        row = dict(
            sha=digest[:16],
            protocol=self.protocol,
            fonte=str((self.results / "bin" / digest[:16]).with_suffix(".cpp").relative_to(self.state)),
            nota=note,
            medido=measured,
            ts=round(time.time()),
        )
        with self.lock, open(self.results / "candidates.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        return row

    def keep(self, source, note):
        return self.archive(source, note)

    def candidates(self):
        path = self.results / "candidates.jsonl"
        return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []

    def probe(self, source, instance, args=(), time_limit=10.0, init=None, seed=1):
        inst = self.instance_path(instance)
        time_limit = self.positive_time(time_limit)
        self.budget_store.charge(time_limit)
        binary = self.build(source)[0]
        core = self.free_cores.get()
        try:
            with infra_v2.CoreLease(self.core_lock):
                with tempfile.TemporaryDirectory() as tmp:
                    tmp = Path(tmp)
                    shutil.copy(binary, tmp / "solver")
                    shutil.copy(inst, tmp / "instance.vrp")
                    argv = [str(a) for a in args]
                    if init:
                        self.place_init(init, instance, tmp)
                        argv += ["--init", "/tmp/job/init.sol"]
                    cmd = (
                        sandbox.limits(cpu_s=time_limit + 30) + ["taskset", "-c", str(core)] + self.jail(tmp)
                        + ["/tmp/job/solver", "/tmp/job/instance.vrp", str(time_limit), str(int(seed))] + argv
                    )
                    code, stdout, stderr = sandbox.run(cmd, time_limit + 30)
                    return {"returncode": code, "stdout": stdout[-4000:], "stderr": stderr[-4000:]}
        finally:
            self.free_cores.put(core)

    def remote_submit(self, source, jobs, shards=8, timeout=600):
        src = source or self.champion()
        text = self.agent_bytes(src)
        ext = ".py" if str(src).endswith(".py") else ".cpp"
        for j in jobs:
            self.instance_path(j["instance"])
            self.positive_time(j["time"])
        with tempfile.TemporaryDirectory() as tmp:
            sp = Path(tmp) / f"solver{ext}"
            sp.write_bytes(text)
            jp = Path(tmp) / "jobs.json"
            jp.write_text(json.dumps(jobs))
            p = subprocess.run(
                [sys.executable, str(self.root / "research" / "remote_batch.py"), "submit",
                 "--solver", str(sp), "--jobs", str(jp),
                 "--shards", str(min(8, max(1, int(shards)))),
                 "--timeout", str(min(1800, max(60, int(timeout))))],
                capture_output=True, text=True, timeout=180,
            )
            if p.returncode:
                raise ValueError((p.stderr or p.stdout)[-1500:])
            return p.stdout.strip()

    def remote_collect(self, ticket, wait=600):
        t = str(ticket).strip().split(":")[0]
        p = subprocess.run(
            [sys.executable, str(self.root / "research" / "remote_batch.py"), "collect", t,
             "--wait", str(min(1800, max(0, int(wait))))],
            capture_output=True, text=True, timeout=int(wait) + 120,
        )
        summary = self.root / "research" / "remote_runs" / t / "summary.json"
        if summary.exists():
            return json.loads(summary.read_text())
        return (p.stdout + "\n" + p.stderr).strip()[-2000:]

    # ---------------------------------------------------------------- M6: operações exclusivas do operador
    def set_limits(self, max_time=None):
        if max_time is not None:
            t = float(max_time)
            if not t > 0:
                raise ValueError(f"max_time inválido: {max_time}")
            self.max_time = t
        return {"max_time": self.max_time}

    def set_budget_total(self, total_core_h):
        return self.budget_store.set_total(float(total_core_h) * 3600)

    def set_protocol(self, protocol):
        if protocol != "V2":
            raise ValueError("juiz V2 não pode retroceder para outro protocolo")
        self.protocol = protocol
        return {"protocol": self.protocol}

    def set_permissions(self, profile):
        if profile not in ("B", "C"):
            raise ValueError(f"perfil inválido: {profile}")
        self.profile = profile
        return {"profile": self.profile}

    def audit_chain(self):
        return self.ledger.check()

    def _memory_op(self, name):
        def _call(args=()):
            with self.memory_lock:
                return getattr(self.memory, name)(*args)
        return _call

    def ops(self):
        table = {
            "ping": lambda: "ok",
            "budget": self.budget,
            "champion": self.champion,
            "evaluate": self.evaluate,
            "submit_batch": self.submit_batch,
            "result": self.result,
            "compare": self.compare,
            "submit": self.submit,
            "test_solver": self.test_solver,
            "archive": self.archive,
            "keep": self.keep,
            "candidates": self.candidates,
            "probe": self.probe,
            "remote_submit": self.remote_submit,
            "remote_collect": self.remote_collect,
            # operador
            "set_limits": self.set_limits,
            "set_budget_total": self.set_budget_total,
            "set_protocol": self.set_protocol,
            "set_permissions": self.set_permissions,
            "audit_chain": self.audit_chain,
        }
        for name in ("hypothesis", "conclude", "note", "recall", "log_cell"):
            table[f"mem_{name}"] = self._memory_op(name)
        return table

    def start_servers(self):
        """Abre ipc/agent.sock e ctl/operator.sock com permissão 0600 (M6) em threads daemon."""
        ops = self.ops()
        agent_srv = infra_v2.open_socket_0600(
            self.ipc / infra_v2.AGENT_SOCKET, infra_v2.make_handler("agent", ops)
        )
        op_srv = infra_v2.open_socket_0600(
            self.ctl / infra_v2.OPERATOR_SOCKET, infra_v2.make_handler("operator", ops)
        )
        self._servers = [agent_srv, op_srv]
        for srv in self._servers:
            threading.Thread(target=srv.serve_forever, daemon=True).start()
        return self.ipc / infra_v2.AGENT_SOCKET, self.ctl / infra_v2.OPERATOR_SOCKET

    def stop_servers(self):
        for srv in self._servers:
            srv.shutdown()
            srv.server_close()
        self._servers = []
        self.pool.shutdown(wait=False)


def main():
    judge = JudgeV2()
    judge.verify_data()
    agent_sock, op_sock = judge.start_servers()
    print(f"juiz V2 pronto: agent={agent_sock} operator={op_sock}", file=sys.stderr, flush=True)
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        judge.stop_servers()


if __name__ == "__main__":
    main()
