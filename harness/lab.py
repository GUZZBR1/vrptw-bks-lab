"""Controle do laboratório.

    python harness/lab.py start          # sobe o juiz e o REPL em sandbox
    python harness/lab.py exec < cel.py  # executa uma célula no REPL
    python harness/lab.py stop
    python harness/lab.py audit          # reverifica tudo do zero

Pastas do estado: workspace/ é a ÚNICA gravável pelo agente; memory/ e results/ são somente leitura para
ele; ipc/ guarda o socket do juiz; ctl/ (pids, logs, socket do REPL) nunca é montada no sandbox.
"""
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import procs
import sandbox

ROOT = Path(__file__).resolve().parent.parent
STATE = Path(os.environ.get("LAB_STATE", ROOT)).resolve()
PROFILE = os.environ.get("LAB_PROFILE", "C")
CTL, IPC = STATE / "ctl", STATE / "ipc"
PY = str(ROOT / ".venv" / "bin" / "python")


def data_view():
    """Cópia (por hardlink) de data/ sem o holdout lacrado: é tudo que o REPL enxerga dos dados."""
    sealed_file = ROOT / "sealed" / "sealed.json"
    sealed = set(json.loads(sealed_file.read_text())["instances"]) if sealed_file.exists() else set()
    view = CTL / "data_view"
    shutil.rmtree(view, ignore_errors=True)
    for src in (ROOT / "data").rglob("*"):
        if src.is_file() and src.stem not in sealed:
            dst = view / src.relative_to(ROOT / "data")
            dst.parent.mkdir(parents=True, exist_ok=True)
            os.link(src, dst)
    table = view / "xtw_bks_table.json"
    kept = {k: v for k, v in json.loads(table.read_text()).items() if k not in sealed}
    table.unlink()  # era hardlink: não escrever por cima do original
    table.write_text(json.dumps(kept))
    return view


def repl_box(fd):
    """O que o REPL enxerga: python, o código do próprio REPL, os dados abertos e o estado deste braço."""
    # o venv aponta para um python gerido pelo uv através de um diretório que é atalho: monta os dois
    link = os.path.dirname(os.path.dirname(os.readlink(PY)))
    real = os.path.dirname(os.path.dirname(os.path.realpath(PY)))
    box = sandbox.base() + ["--setenv", "LAB_PROFILE", PROFILE, "--setenv", "LAB_FD", str(fd), "--new-session",
                            "--die-with-parent", "--ro-bind", real, real, "--ro-bind", real, link,
                            "--ro-bind", str(ROOT / ".venv"), str(ROOT / ".venv")]
    for rel in ("harness/repl.py", "harness/verify.py", "harness/ledger.py", "core/sisr.cpp"):
        box += ["--ro-bind", str(ROOT / rel), str(ROOT / rel)]
    box += ["--ro-bind", str(data_view()), str(ROOT / "data"), "--bind", str(STATE / "workspace"), str(ROOT / "workspace")]
    for d in ("memory", "results", "ipc"):
        box += ["--ro-bind", str(STATE / d), str(ROOT / d)]
    return box


def kill_tree(root):
    """O bwrap abre sessão própria por dentro: matar o grupo não basta, é preciso matar a árvore."""
    for pid in procs.tree(root, procs.processes()):
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def judge(op, **kw):
    """Fala direto com o juiz. Quem está fora do sandbox nunca pergunta o estado ao REPL do agente."""
    with socket.socket(socket.AF_UNIX) as s:
        s.connect(str(IPC / "judge.sock"))
        s.sendall((json.dumps(dict(kw, op=op)) + "\n").encode())
        reply = json.loads(s.makefile().readline())
    if "erro" in reply:
        raise RuntimeError(reply["erro"])
    return reply["ok"]


def start():
    for d in ("workspace", "memory", "results", "ctl", "ipc"):
        (STATE / d).mkdir(parents=True, exist_ok=True)
    (IPC / "judge.sock").unlink(missing_ok=True)
    (CTL / "repl.sock").unlink(missing_ok=True)
    (CTL / "pids.json").unlink(missing_ok=True)
    server = subprocess.Popen([PY, str(ROOT / "harness" / "judge.py")], stderr=open(CTL / "judge.log", "w"),
                              start_new_session=True)
    for _ in range(200):
        if (IPC / "judge.sock").exists() or server.poll() is not None:
            break
        time.sleep(0.1)
    if not (IPC / "judge.sock").exists():
        kill_tree(server.pid)
        raise SystemExit(f"juiz não subiu; veja {CTL}/judge.log")
    # o socket do REPL nasce aqui fora e é herdado: o agente não tem caminho para trocá-lo
    listener = socket.socket(socket.AF_UNIX)
    listener.bind(str(CTL / "repl.sock"))
    listener.listen(8)
    listener.set_inheritable(True)
    fd = listener.fileno()
    _, cores = procs.physical_cpus()
    pin = ["taskset", "-c", ",".join(map(str, cores[-1]))]  # núcleo reservado: o kernel não perturba o juiz
    repl = subprocess.Popen(["setsid", "--wait"] + pin + repl_box(fd) + [PY, "-B", str(ROOT / "harness" / "repl.py")],
                            stderr=open(CTL / "repl.log", "w"), start_new_session=True, pass_fds=[fd])
    listener.close()
    (CTL / "pids.json").write_text(json.dumps([server.pid, repl.pid]))
    try:
        send("1")
    except (OSError, ValueError):
        stop()
        raise SystemExit(f"REPL não subiu; veja {CTL}/repl.log")
    print("laboratório no ar")


def send(code, timeout=2400):
    with socket.socket(socket.AF_UNIX) as s:
        s.settimeout(timeout)
        s.connect(str(CTL / "repl.sock"))
        s.sendall((json.dumps({"code": code}) + "\n").encode())
        return str(json.loads(s.makefile().readline(1 << 20))["out"])


def stop():
    pids = CTL / "pids.json"
    if not pids.exists():
        return
    saved = json.loads(pids.read_text())
    try:
        judge("budget")  # contabiliza e persiste a CPU do kernel antes de matá-lo
    except (OSError, RuntimeError, ValueError):
        pass
    for pid in reversed(saved):
        kill_tree(pid)
    pids.unlink()


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "start":
        start()
    elif cmd == "stop":
        stop()
    elif cmd == "exec":
        print(send(sys.stdin.read()), end="")
    elif cmd == "audit":
        sys.exit(subprocess.call([PY, str(ROOT / "harness" / "audit.py")]))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
