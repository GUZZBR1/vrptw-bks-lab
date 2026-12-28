"""REPL Python persistente do agente (CodeAct, no espírito dos harnesses Duck/Seal da Tufa Labs).

Roda DENTRO de um bwrap: só workspace/, memory/ e run/ são graváveis, sem rede.
Variáveis, funções e imports sobrevivem entre células. Tudo que mede desempenho passa pelo juiz.
"""
import ast
import contextlib
import io
import json
import os
import socket
import socketserver
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "harness"), str(ROOT / "workspace")]

import verify  # noqa: E402
from ledger import Ledger  # noqa: E402

MAX_OUTPUT = 6000


def judge(op, **kw):
    with socket.socket(socket.AF_UNIX) as s:
        s.connect(str(ROOT / "ipc" / "judge.sock"))
        s.sendall((json.dumps(dict(kw, op=op)) + "\n").encode())
        reply = json.loads(s.makefile().readline())
    if "erro" in reply:
        raise RuntimeError(reply["erro"])
    return reply["ok"]


BKS = json.loads((ROOT / "data" / "xtw_bks_table.json").read_text())
XLTW = sorted(p.stem for p in (ROOT / "data" / "xltw_test").glob("*.vrp")) if (ROOT / "data" / "xltw_test").exists() else []
ledger = Ledger(ROOT / "results" / "ledger.jsonl")


def trace(run_id, tail=200):
    """Lê o stderr completo (trace) gravado pelo juiz para um id do ledger."""
    p = ROOT / "results" / "traces" / f"{int(run_id):06d}.log"
    if not p.exists():
        return "(sem trace para este id)"
    lines = p.read_text(errors="replace").splitlines()
    return "\n".join(lines[-tail:] if tail else lines)


class RemoteMemory:
    """A memória pertence ao juiz; aqui só se pede."""

    def __getattr__(self, name):
        if name not in ("hypothesis", "conclude", "note", "recall", "log_cell"):
            raise AttributeError(name)
        return lambda *args: judge(f"mem_{name}", args=list(args))


memory = RemoteMemory()


def evaluate_async(jobs, source=None):
    """Submete e volta na hora; use result(bilhete) enquanto investiga outra coisa."""
    return judge("submit_batch", jobs=jobs, source=source)


def result(ticket, wait=False):
    return judge("result", ticket=ticket, wait=wait)


def remote_submit(source, jobs, shards=8, timeout=600):
    """Submete lote remoto em paralelo no Kaggle (5 máquinas) + Colab (3 máquinas), assíncrono."""
    return judge("remote_submit", source=source, jobs=jobs, shards=shards, timeout=timeout)


def remote_collect(ticket, wait=600):
    """Coleta e devolve resultados re-verificados localmente de um lote remoto."""
    return judge("remote_collect", ticket=ticket, wait=wait)


def evaluate(jobs, source=None):
    return judge("evaluate", jobs=jobs, source=source)


def run(instance, time=30, seed=1, args=(), init=None, source=None, pool=False):
    job = dict(instance=instance, time=time, seed=seed, args=list(args), init=init, pool=pool)
    return evaluate([job], source)[0]


def compare(a, b, instances=None, time_limit=30, repeats=3):
    return judge("compare", a=a, b=b, instances=instances, time_limit=time_limit, repeats=repeats)


def submit(path, instance, note=""):
    return judge("submit", path=str(path), instance=instance, note=note)


def test_solver(source="workspace/solver.cpp", time_limit=20, repeats=2):
    return judge("test_solver", source=source, time_limit=time_limit, repeats=repeats)


def campaign(wall_seconds=300, time_limit=60, instances=None, warm_public=True):
    return judge("campaign", wall_seconds=wall_seconds, time_limit=time_limit, instances=instances,
                 warm_public=warm_public)


def probe(source, instance, args=(), time=10, init=None, seed=1):
    return judge("probe", source=source, instance=instance, args=list(args), time_limit=time, init=init, seed=seed)


def keep(source, note):
    return judge("keep", source=source, note=note)


def candidates():
    return judge("candidates")


def budget():
    return judge("budget")


def champion():
    return judge("champion")


def inside_workspace(path):
    p = (ROOT / "workspace" / path).resolve()
    if not p.is_relative_to(ROOT / "workspace"):
        raise ValueError("só dentro de workspace/")
    return p


def view_file(path, start=1, end=200):
    """Lê um arquivo do projeto (caminho relativo à raiz), com números de linha."""
    lines = (ROOT / path).read_text().splitlines()
    print("\n".join(f"{i}: {t}" for i, t in enumerate(lines[start - 1 : end], start)))
    print(f"[{len(lines)} linhas]")


def create_file(path, text):
    p = inside_workspace(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)


def str_replace(path, old, new):
    p = inside_workspace(path)
    text = p.read_text()
    if text.count(old) != 1:
        raise ValueError(f"o trecho aparece {text.count(old)} vezes; precisa ser exatamente 1")
    p.write_text(text.replace(old, new))


def scoreboard(only_better=False):
    """Melhor solução do laboratório contra a melhor pública (XTW), reverificada a partir do arquivo."""
    rows = []
    for f in sorted((ROOT / "results" / "best").glob("XTW-*.sol"), key=lambda p: int(p.stem.split("-n")[1])):
        name = f.stem
        inst = verify.read_instance(ROOT / "data" / "xtw" / f"{name}.vrp")
        ok, k, d, _ = verify.check(inst, verify.parse_solutions(f.read_text()))
        ref = BKS[name]
        mine, pub = (k, d), (ref["routes"], ref["distance"])
        status = "MELHOR" if mine < pub else "igual" if mine == pub else "pior"
        if ok and (not only_better or status == "MELHOR"):
            rows.append(dict(instance=name, lab=mine, publico=pub, status=status, otimo=ref["optimal"]))
    return rows


def execute(env, code):
    buf = io.StringIO()
    start = time.time()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        try:
            tree = ast.parse(code)
            # como num notebook: o valor da última expressão é impresso
            last = tree.body.pop() if tree.body and isinstance(tree.body[-1], ast.Expr) else None
            exec(compile(tree, "<célula>", "exec"), env)
            if last:
                value = eval(compile(ast.Expression(last.value), "<célula>", "eval"), env)
                if value is not None:
                    print(repr(value))
        except BaseException:
            traceback.print_exc(limit=4)
    out = buf.getvalue()
    if len(out) > MAX_OUTPUT:
        out = out[: MAX_OUTPUT // 2] + f"\n…[{len(out) - MAX_OUTPUT} caracteres cortados]…\n" + out[-MAX_OUTPUT // 2 :]
    memory.log_cell(code, out, round(time.time() - start, 1))
    return out


def main():
    profile_b = os.environ.get("LAB_PROFILE") == "B"
    env = dict(ROOT=ROOT, WORK=ROOT / "workspace", BKS=BKS, memory=memory, evaluate=evaluate, run=run,
               compare=compare, submit=submit, test_solver=test_solver, campaign=campaign, budget=budget,
               champion=champion, evaluate_async=evaluate_async, result=result, probe=probe, keep=keep, candidates=candidates, view_file=view_file, create_file=create_file, str_replace=str_replace, scoreboard=scoreboard, verify=verify, ledger=ledger)
    if profile_b:
        for name in ("probe", "keep", "candidates"):
            env.pop(name)

    class Handler(socketserver.StreamRequestHandler):
        def handle(self):
            code = json.loads(self.rfile.readline())["code"]
            self.wfile.write((json.dumps({"out": execute(env, code)}) + "\n").encode())

    # o soquete de escuta foi criado fora do sandbox e herdado
    server = socketserver.UnixStreamServer("", Handler, bind_and_activate=False)
    server.socket = socket.socket(fileno=int(os.environ["LAB_FD"]))
    print("repl pronto", file=sys.stderr, flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
