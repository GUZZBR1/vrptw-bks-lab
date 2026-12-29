"""Execução distribuída em kernels de CPU do Kaggle e sessões do Colab, por baixo do ambiente de recuperação.

Cada lote roda o MESMO script do agente em 1..5 kernels privados e sem internet, com `script.py i n`. Sobem
somente os casos de desenvolvimento e os arquivos do workspace que o agente escolheu; alvos, casos de confirmação
e credenciais ficam aqui. O que volta é saída não confiável: serve à pesquisa do agente, não conta como resultado.
"""
import base64
import io
import math
import secrets
import json
import shutil
import subprocess
import tempfile
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

import safefs
from persistence import save_json

KAGGLE = shutil.which("kaggle") or str(Path.home() / ".local/bin/kaggle")
COLAB = shutil.which("colab") or str(Path.home() / ".local/bin/colab")
SLOTS = 5  # kernels do Kaggle, 2 núcleos físicos (4 vCPUs) cada
CORES = 2
COLAB_SLOTS = 2  # limite da conta: 2 sessões de CPU (2 vCPUs); uma de TPU (24 vCPUs) é aberta à parte
BUDGET = 30 * 3600  # segundos de núcleo físico
MAX_FILES = 700_000

NO_NET = r'''
import ctypes, os, struct
def confine():
    ins = lambda code, jt, jf, k: struct.pack("HBBI", code, jt, jf, k)
    LD, JEQ, JGE, RET = 0x20, 0x15, 0x35, 0x06
    ALLOW, DENY, KILL = 0x7FFF0000, 0x00050001, 0x80000000
    code = b"".join([ins(LD, 0, 0, 4), ins(JEQ, 1, 0, 0xC000003E), ins(RET, 0, 0, KILL),  # só x86_64
                     ins(LD, 0, 0, 0), ins(JGE, 6, 0, 0x40000000), ins(JEQ, 5, 0, 425),  # x32 e io_uring: não
                     ins(JEQ, 0, 3, 41), ins(LD, 0, 0, 16), ins(JEQ, 1, 0, 1), ins(RET, 0, 0, DENY),  # socket: só AF_UNIX
                     ins(RET, 0, 0, ALLOW), ins(RET, 0, 0, DENY)])
    class Prog(ctypes.Structure):
        _fields_ = [("len", ctypes.c_ushort), ("filter", ctypes.c_char_p)]
    prog = Prog(len(code) // 8, code)
    os.setgroups([]); os.setgid(65534); os.setuid(65534)
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(38, 1, 0, 0, 0) or libc.prctl(22, 2, ctypes.byref(prog), 0, 0):
        raise OSError(ctypes.get_errno(), "seccomp")
'''

WORKER = r'''
import base64, io, json, os, shutil, signal, subprocess, sys, time, zipfile
JOB = __JOB__
colab = JOB["colab"]
if colab:
    for d in ("/tmp/cases", "/tmp/work"):
        shutil.rmtree(d, ignore_errors=True)
def safe_extract(z, dest):
    # recusa membros com caminho absoluto ou que saiam de dest (Zip Slip)
    root = os.path.realpath(dest)
    for m in z.namelist():
        target = os.path.realpath(os.path.join(root, m))
        if os.path.isabs(m) or not target.startswith(root + os.sep):
            raise SystemExit(f"caminho inválido no lote: {m!r}")
    z.extractall(dest)
safe_extract(zipfile.ZipFile(io.BytesIO(base64.b64decode(JOB["zip"]))), "/tmp")
os.makedirs("/tmp/work/out", exist_ok=True)
extra = {}
if colab:
    exec(JOB["no_net"])
    for folder, _, names in os.walk("/tmp/work"):
        for path in [folder] + [os.path.join(folder, n) for n in names]:
            os.chown(path, 65534, 65534)
    extra = dict(preexec_fn=confine, env={"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": "/tmp"})
    check = subprocess.run([sys.executable, "-c", "import socket\ntry: socket.socket(); print('ABERTA')\nexcept OSError: print('FECHADA')"],
                           capture_output=True, text=True, **extra).stdout
    if check.strip() != "FECHADA":
        raise SystemExit("rede não foi fechada; o script não será executado")
start = time.monotonic()
with open("/tmp/stdout", "w") as out:
    p = subprocess.Popen([sys.executable, "-u", "script.py", str(JOB["shard"]), str(JOB["shards"])], cwd="/tmp/work",
                         stdout=out, stderr=subprocess.STDOUT, start_new_session=True, **extra)
    try:
        code = p.wait(JOB["timeout"])
    except subprocess.TimeoutExpired:
        code = -9
    try:
        os.killpg(p.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
files, total = {}, 0
for folder, _, names in os.walk("/tmp/work/out"):
    for name in sorted(names):
        path = os.path.join(folder, name)
        if os.path.isfile(path) and not os.path.islink(path) and total + os.path.getsize(path) <= 2 << 20:
            total += os.path.getsize(path)
            files[os.path.relpath(path, "/tmp/work/out")] = base64.b64encode(open(path, "rb").read()).decode()
text = open("/tmp/stdout", errors="replace").read()[-20000:]
result = dict(run=JOB["run"], code=code, seconds=time.monotonic() - start, stdout=text, files=files, cpus=os.cpu_count())
if colab:
    for pid in os.listdir("/proc"):  # nada do lote sobrevive para o próximo
        try:
            if pid.isdigit() and os.stat("/proc/" + pid).st_uid == 65534:
                os.kill(int(pid), signal.SIGKILL)
        except OSError:
            pass
    print("@@RESULTADO@@" + base64.b64encode(json.dumps(result).encode()).decode() + "@@FIM@@")
else:
    for name in os.listdir("/kaggle/working"):
        path = os.path.join("/kaggle/working", name)
        shutil.rmtree(path) if os.path.isdir(path) and not os.path.islink(path) else os.remove(path)
    json.dump(result, open("/kaggle/working/result.json", "w"))
'''


def finished(status):
    return any(f"kernelworkerstatus.{x}" in status.lower() for x in ("complete", "error", "cancel"))


def validate_result(r, run, timeout):
    if not isinstance(r, dict) or r.get('run') != run or type(r['code']) is not int:
        raise ValueError('resultado inesperado')
    seconds, cpus = r['seconds'], r['cpus']
    if (type(seconds) not in (float, int) or not math.isfinite(seconds) or not 0 <= seconds <= timeout + 180
            or type(cpus) is not int or not 1 <= cpus <= 256 or not isinstance(r['stdout'], str)
            or not isinstance(r['files'], dict)):
        raise ValueError('medição inválida')
    files, total = {}, 0
    for rel, data in list(r['files'].items())[:200]:
        path = PurePosixPath(rel)
        if (not path.parts or path.is_absolute() or '..' in path.parts or '\0' in rel
                or path.parts[0] == 'stdout.txt' or not isinstance(data, str)
                or any(p == path or p in path.parents or path in p.parents for p in files)):
            raise ValueError('arquivo inválido')
        files[path] = base64.b64decode(data, validate=True)
        total += len(files[path])
        if total > 2 << 20:
            raise ValueError('saída grande demais')
    return files


class Cluster:
    def __init__(self, state, cases):
        self.dir = state / "remote"  # montado somente leitura no kernel local, em /tmp/remote
        self.book = state / "judge" / "cluster.json"
        self.cases = cases
        self.dir.mkdir(exist_ok=True)

    def load(self):
        return json.loads(self.book.read_text()) if self.book.exists() else {"tickets": {}, "spent": 0.0, "owner": None}

    def save(self, book):
        save_json(self.book, book)

    def cli(self, *args):
        p = subprocess.run([KAGGLE, *args], capture_output=True, text=True, timeout=180)
        return "\n".join(x for x in (p.stdout + p.stderr).splitlines() if "outdated" not in x)

    def start_colab(self):
        """Abre as sessões (chamado antes da rodada, fora do alcance do agente)."""
        listed = subprocess.run([COLAB, "sessions"], capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL).stdout
        have = [x.split("]")[0][1:] for x in listed.splitlines() if x.startswith("[lab-")]

        def new(name):
            p = subprocess.run([COLAB, "new", "-s", name], capture_output=True, text=True, timeout=240, stdin=subprocess.DEVNULL)
            return name if "READY" in p.stdout + p.stderr else None

        with ThreadPoolExecutor(COLAB_SLOTS) as ex:
            ready = have + [n for n in ex.map(new, [f"lab-{i}" for i in range(COLAB_SLOTS) if f"lab-{i}" not in have]) if n]
        book = self.load()
        book["colab"] = ready
        self.save(book)
        return ready

    def stop_colab(self):
        book = self.load()
        for name in book.get("colab", []):
            subprocess.run([COLAB, "stop", "-s", name], capture_output=True, timeout=90, stdin=subprocess.DEVNULL)
        book["colab"] = []
        self.save(book)

    def owner(self, book):
        if not book["owner"]:
            line = next(x for x in self.cli("config", "view").splitlines() if "username:" in x)
            book["owner"] = line.split("username:")[1].strip()
        return book["owner"]

    def bundle(self, work, script, files):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            for case in sorted(self.cases.glob("caso*")):
                z.writestr(f"cases/{case.name}", case.read_bytes())
            z.writestr("work/script.py", safefs.read_bytes(work, script))
            for rel in files:
                z.writestr(f"work/{PurePosixPath(rel)}", safefs.read_bytes(work, rel))
        if buf.tell() > MAX_FILES:
            raise ValueError("lote grande demais; envie menos arquivos")
        return base64.b64encode(buf.getvalue()).decode()

    def submit(self, work, script, files=(), shards=SLOTS, timeout=600):
        book = self.load()
        every = [f"kaggle-{i}" for i in range(SLOTS)] + book.get("colab", [])
        shards, timeout = min(len(every), max(1, int(shards))), min(1800, max(30, int(timeout)))
        busy = {s["slot"] for t in book["tickets"].values() for s in t["shards"] if not s.get("done")}
        free = [x for x in every if x not in busy]
        if len(free) < shards:
            return f"só há {len(free)} kernel(s) livre(s); colete lotes anteriores (cluster_collect) ou peça menos shards"
        reserved = sum(t["timeout"] * CORES for t in book["tickets"].values() for s in t["shards"] if not s.get("done"))
        if book["spent"] + reserved + shards * timeout * CORES > BUDGET:
            return f"recusado: orçamento remoto. Gasto {book['spent'] / 3600:.2f} de {BUDGET / 3600:.0f} núcleo-h"
        data, owner = self.bundle(work, script, files), self.owner(book)
        ticket = f"lote{len(book['tickets']) + 1:03d}"
        entry = book["tickets"][ticket] = dict(timeout=timeout, script=script, t=time.time(), shards=[])
        errors = []

        for shard, slot in enumerate(free[:shards]):
            slug = (f"{owner}/lab-worker-{slot.split('-')[1]}" if slot.startswith('kaggle') else
                    str(self.book.parent / 'colab' / f'{ticket}-{shard}.log'))
            entry['shards'].append(dict(shard=shard, slot=slot, slug=slug, done=False,
                                        run=secrets.token_hex(16), status='reserved'))
        self.save(book)

        def push(item):
            shard, slot = item['shard'], item['slot']
            job = dict(run=item['run'], zip=data, shard=shard, shards=shards, timeout=timeout, colab=not slot.startswith("kaggle"), no_net=NO_NET)
            if job["colab"]:
                folder = self.book.parent / "colab"
                folder.mkdir(exist_ok=True)
                script_file, log = folder / f"{ticket}-{shard}.py", folder / f"{ticket}-{shard}.log"
                script_file.write_text(WORKER.replace("__JOB__", repr(job)))
                with open(log, "w") as f:
                    subprocess.Popen([COLAB, "exec", "-s", slot, "-f", str(script_file), "--timeout", str(timeout + 120)],
                                     stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
                return "successfully pushed"
            with tempfile.TemporaryDirectory() as tmp:
                (Path(tmp) / "run.py").write_text(WORKER.replace("__JOB__", repr(job)))
                number = slot.split("-")[1]
                slug = f"{owner}/lab-worker-{number}"
                (Path(tmp) / "kernel-metadata.json").write_text(json.dumps(dict(
                    id=slug, title=f"lab-worker-{number}", code_file="run.py", language="python", kernel_type="script",
                    is_private="true", enable_gpu="false", enable_internet="false", dataset_sources=[],
                    competition_sources=[], kernel_sources=[])))
                return self.cli("kernels", "push", "-p", tmp, "--timeout", str(timeout + 180))

        with ThreadPoolExecutor(SLOTS + COLAB_SLOTS) as ex:
            futures = [(item, ex.submit(push, item)) for item in entry['shards']]
            for item, future in futures:
                try:
                    out = future.result()
                except (OSError, subprocess.SubprocessError) as exc:
                    out = type(exc).__name__
                if "successfully pushed" in out:
                    item['status'] = 'submitted'
                else:
                    item['status'] = 'unknown'
                    errors.append(out[-200:])
                self.save(book)
        return f"{ticket}: {shards - len(errors)} de {shards} kernels lançados" + (f"; incertos: {errors}" if errors else "")

    def fetch(self, shard, ticket, book, timeout):
        dest = self.dir / ticket / f"shard{shard['shard']}"
        dest.mkdir(parents=True, exist_ok=True)
        lost = dict(code=None, seconds=timeout, stdout="(o kernel não devolveu resultado)", files={})
        if shard["slot"].startswith("kaggle"):
            with tempfile.TemporaryDirectory() as tmp:
                try:
                    self.cli("kernels", "output", shard["slug"], "-p", tmp)
                    r = json.loads(safefs.read_bytes(tmp, "result.json"))
                except (OSError, ValueError, subprocess.SubprocessError):
                    r = lost
        else:
            log = Path(shard["slug"])
            text = log.read_text(errors="replace") if log.exists() else ""
            try:
                r = json.loads(base64.b64decode(text.split("@@RESULTADO@@")[1].split("@@FIM@@")[0].replace("\n", "")))
            except (IndexError, ValueError):
                r = dict(lost, stdout="(a sessão não devolveu resultado)\n" + text[-1500:])
        try:
            files = validate_result(r, shard.get('run'), timeout)
        except (KeyError, TypeError, ValueError, OverflowError):
            r, files = lost, {}
        saved = []
        for rel, data in files.items():
            (dest / rel).parent.mkdir(parents=True, exist_ok=True)
            (dest / rel).write_bytes(data)
            saved.append(str(rel))
        (dest / "stdout.txt").write_text(r["stdout"])
        shard.update(done=True, status="lost" if r is lost else "completed", code=r["code"], seconds=r["seconds"], files=saved)
        book["spent"] += r["seconds"] * max(1, r.get("cpus", 2 * CORES) // 2)  # núcleos físicos

    def ready(self, shard, ticket_entry):
        late = time.time() - ticket_entry["t"] > ticket_entry["timeout"] + 180
        if shard["slot"].startswith("kaggle"):
            try:
                status = self.cli("kernels", "status", shard["slug"])
                return finished(status) or (late and 'kernelworkerstatus.' not in status.lower())
            except (OSError, subprocess.SubprocessError):
                return late
        log = Path(shard["slug"])
        return late or (log.exists() and "@@FIM@@" in log.read_text(errors="replace"))

    def collect(self, ticket, wait=600):
        book = self.load()
        t = book["tickets"].get(ticket)
        if not t:
            return f"lote desconhecido; existentes: {sorted(book['tickets'])}"
        end = time.monotonic() + min(900, max(0, float(wait)))
        while True:
            pending = [s for s in t["shards"] if not s["done"]]
            with ThreadPoolExecutor(SLOTS) as ex:
                states = list(ex.map(lambda s: self.ready(s, t), pending))
            for shard, done in zip(pending, states):
                if done:
                    self.fetch(shard, ticket, book, t["timeout"])
                    self.save(book)
            if all(s["done"] for s in t["shards"]) or time.monotonic() >= end:
                break
            time.sleep(5)
        lines = [f"{ticket}: {sum(s['done'] for s in t['shards'])}/{len(t['shards'])} kernels prontos; remoto gasto "
                 f"{book['spent'] / 3600:.2f} de {BUDGET / 3600:.0f} núcleo-h"]
        for s in t["shards"]:
            if s["done"]:
                text = (self.dir / ticket / f"shard{s['shard']}" / "stdout.txt").read_text()
                lines.append(f"--- shard {s['shard']} (código {s['code']}, {s['seconds']:.0f}s, arquivos em /tmp/remote/{ticket}/"
                             f"shard{s['shard']}/: {s['files'][:8]})\n{text[-2500:]}")
        return "\n".join(lines)
