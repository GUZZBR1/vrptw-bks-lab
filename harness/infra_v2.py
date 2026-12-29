"""Infraestrutura V2 (docs/PROTOCOLO_V2.md, M5 a M9 e verificação de trajetória).

Módulo NOVO: não altera harness/judge.py, lab2/env.py nem nada congelado. A V1 continua intacta
e não importa este módulo. Um juiz V2 deve usar estas peças em conjunto; nenhuma delas é ligada
silenciosamente ao juiz V1.

Conteúdo:
  M6  dois sockets com permissão 0600 e umask 077: `ipc/agent.sock` (montado no REPL do agente) e
      `ctl/operator.sock` (diretório que nunca é montado no sandbox). Operações que mudam limites,
      permissões ou protocolo existem SÓ no canal do operador. Operações que gastam orçamento
      continuam disponíveis ao agente, limitadas pelo orçamento compartilhado (M8).
  M7  trava exclusiva `flock` de núcleos (`ctl/cores.lock`) segurada durante toda medição.
  M8  um só arquivo de orçamento, com trava e escrita atômica, usado por quem cobra CPU.
  M9  metadados obrigatórios de cada execução.
  M5  manifesto de dados verificado contra um arquivo versionado no Git (`docs/MANIFEST_DATA_V2.sha256`).
  Trajetória: verificação de consistência antes da submissão ao CVRPLib, respeitando o limite oficial.
"""
import fcntl
import hashlib
import json
import math
import os
import platform
import re
import socket
import socketserver
import subprocess
import threading
import time
from pathlib import Path

import verify_v2

ROOT = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------- M6: canais e permissões
AGENT_SOCKET = "agent.sock"
OPERATOR_SOCKET = "operator.sock"

# Só o canal do operador altera limites, permissões, protocolo ou roda campanhas/auditoria.
OPERATOR_ONLY = frozenset({
    "set_limits", "set_permissions", "set_protocol", "set_budget_total",
    "campaign", "audit_chain",
})

# Operações de uso que o agente pode chamar. Gastar CPU continua permitido, dentro do orçamento (M8).
AGENT_OPS = frozenset({
    "ping", "budget", "champion", "result", "candidates",
    "evaluate", "compare", "submit", "submit_batch", "test_solver", "archive", "keep", "probe",
    "remote_submit", "remote_collect",
    "mem_hypothesis", "mem_conclude", "mem_note", "mem_recall", "mem_log_cell",
})


class ChannelError(PermissionError):
    pass


def check_op(op, channel):
    """Autoriza uma operação no canal dado. Negação explícita; operação desconhecida é recusada."""
    if channel == "operator":
        if op in OPERATOR_ONLY or op in AGENT_OPS:
            return
        raise ChannelError(f"operação desconhecida: {op}")
    if channel == "agent":
        if op in AGENT_OPS:
            return
        if op in OPERATOR_ONLY:
            raise ChannelError(f"operação '{op}' só existe no canal do operador")
        raise ChannelError(f"operação desconhecida: {op}")
    raise ChannelError(f"canal desconhecido: {channel}")


def open_socket_0600(path, handler_cls):
    """Cria o socket Unix com umask 077 e confirma permissão 0600 antes de servir."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    old = os.umask(0o077)
    try:
        server = _UnixServer(str(path), handler_cls)
    finally:
        os.umask(old)
    os.chmod(path, 0o600)
    mode = path.stat().st_mode & 0o777
    if mode != 0o600:
        server.server_close()
        raise PermissionError(f"socket {path} com modo {oct(mode)}, esperado 0600")
    return server


class _UnixServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True


def make_handler(channel, ops):
    """Handler de uma linha JSON por pedido. `ops` é um dict nome -> função."""

    class Handler(socketserver.StreamRequestHandler):
        def handle(self):
            try:
                req = json.loads(self.rfile.readline(1 << 22))
                op = req.pop("op")
                check_op(op, channel)
                if op not in ops:
                    raise ChannelError(f"operação não implementada neste juiz: {op}")
                reply = {"ok": ops[op](**req)}
            except Exception as exc:  # erro volta ao cliente, sem derrubar o servidor
                reply = {"erro": f"{type(exc).__name__}: {exc}"}
            try:
                self.wfile.write((json.dumps(reply, ensure_ascii=False) + "\n").encode())
            except OSError:  # cliente saiu antes da resposta: não é erro do juiz
                pass

    return Handler


def call(path, op, **kwargs):
    """Cliente de uma linha. Usado pelo REPL do agente e pelo operador."""
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.settimeout(3600)
        s.connect(str(path))
        s.sendall((json.dumps(dict(op=op, **kwargs)) + "\n").encode())
        data = b""
        while not data.endswith(b"\n"):
            chunk = s.recv(1 << 16)
            if not chunk:
                break
            data += chunk
    reply = json.loads(data or b"{}")
    if "erro" in reply:
        raise RuntimeError(reply["erro"])
    return reply.get("ok")


# ---------------------------------------------------------------- M7: trava de núcleos
class CoreLease:
    """Trava exclusiva de medição. Um processo por vez mede tempo de parede; juiz e lab2 usam o mesmo arquivo."""

    def __init__(self, path, timeout=None):
        self.path, self.timeout, self._fd = Path(path), timeout, None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o600)
        deadline = None if self.timeout is None else time.monotonic() + self.timeout
        while True:
            try:
                fcntl.flock(self._fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return self
            except BlockingIOError:
                if deadline is not None and time.monotonic() > deadline:
                    os.close(self._fd)
                    self._fd = None
                    raise TimeoutError(f"trava de núcleos ocupada: {self.path}")
                time.sleep(0.05)

    def __exit__(self, *exc):
        fcntl.flock(self._fd, fcntl.LOCK_UN)
        os.close(self._fd)
        self._fd = None
        return False


# ---------------------------------------------------------------- M8: orçamento único
class SharedBudget:
    """Um arquivo, uma trava, escrita atômica. Juiz e lab2 apontam para o mesmo caminho."""

    def __init__(self, path, total_s):
        self.path, self.total_s = Path(path), float(total_s)
        self._mutex = threading.Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _locked(self):
        fd = os.open(str(self.path) + ".lock", os.O_RDWR | os.O_CREAT, 0o600)
        fcntl.flock(fd, fcntl.LOCK_EX)
        return fd

    def _read_state(self):
        if not self.path.exists():
            return 0.0, self.total_s
        data = json.loads(self.path.read_text())
        return float(data["spent"]), float(data.get("total", self.total_s))

    def _read(self):
        return self._read_state()[0]

    def _write(self, spent, total=None):
        total = self.total_s if total is None else float(total)
        tmp = self.path.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"spent": spent, "total": total}, f, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.path)  # atômico: ninguém lê arquivo pela metade

    def snapshot(self):
        with self._mutex:
            fd = self._locked()
            try:
                spent, total = self._read_state()
                self.total_s = total
                return {"spent": spent, "total": total}
            finally:
                fcntl.flock(fd, fcntl.LOCK_UN)
                os.close(fd)

    def spent(self):
        return self.snapshot()["spent"]

    def set_total(self, total_s):
        total_s = float(total_s)
        if not (total_s > 0 and math.isfinite(total_s)):
            raise ValueError(f"total inválido: {total_s}")
        with self._mutex:
            fd = self._locked()
            try:
                spent, _ = self._read_state()
                self.total_s = total_s
                self._write(spent, total_s)
                return {"spent": spent, "total": total_s}
            finally:
                fcntl.flock(fd, fcntl.LOCK_UN)
                os.close(fd)

    def charge(self, seconds):
        """Debita antes de gastar. Recusa se ultrapassar o total; não há débito parcial."""
        seconds = float(seconds)
        if not (seconds > 0 and math.isfinite(seconds)):
            raise ValueError(f"custo inválido: {seconds}")
        with self._mutex:
            fd = self._locked()
            try:
                spent, total = self._read_state()
                self.total_s = total
                if spent + seconds > total:
                    raise ValueError(f"orçamento esgotado: gasto {spent:.1f}s de {total:.1f}s")
                self._write(spent + seconds, total)
                return spent + seconds
            finally:
                fcntl.flock(fd, fcntl.LOCK_UN)
                os.close(fd)

    def adjust(self, delta):
        """Ajusta o gasto após medição real (ex.: reconciliar reserva). Nunca fica negativo."""
        delta = float(delta)
        if not math.isfinite(delta):
            raise ValueError(f"ajuste inválido: {delta}")
        with self._mutex:
            fd = self._locked()
            try:
                spent, total = self._read_state()
                self.total_s = total
                new_spent = max(0.0, spent + delta)
                self._write(new_spent, total)
                return new_spent
            finally:
                fcntl.flock(fd, fcntl.LOCK_UN)
                os.close(fd)


# ---------------------------------------------------------------- M9: metadados obrigatórios
REQUIRED_META = ("binary_sha", "compiler", "cpu_model", "loadavg_1m", "seed", "time_limit_s",
                 "iter_limit", "instance", "instance_sha")


def cpu_model():
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def compiler_version(cxx="g++"):
    try:
        out = subprocess.run([cxx, "--version"], capture_output=True, text=True, timeout=30).stdout
        return out.splitlines()[0].strip() if out else "desconhecido"
    except (OSError, subprocess.SubprocessError):
        return "desconhecido"


def run_metadata(binary, instance_path, seed, time_limit_s, iter_limit=None, cxx="g++"):
    """Metadados completos de uma execução. Falta de campo levanta erro: nada de registro parcial."""
    instance_path = Path(instance_path)
    meta = dict(
        binary_sha=verify_v2.sha256(binary),
        compiler=compiler_version(cxx),
        cpu_model=cpu_model(),
        loadavg_1m=round(os.getloadavg()[0], 2),
        seed=int(seed),
        time_limit_s=float(time_limit_s),
        iter_limit=None if iter_limit is None else int(iter_limit),
        instance=instance_path.stem,
        instance_sha=verify_v2.sha256(instance_path),
    )
    missing = [k for k in REQUIRED_META if k not in meta or meta[k] is None and k != "iter_limit"]
    if missing:
        raise ValueError(f"metadados ausentes: {missing}")
    return meta


# ---------------------------------------------------------------- M5: manifesto versionado
MANIFEST = ROOT / "docs" / "MANIFEST_DATA_V2.sha256"


def data_manifest_check(data_dir, manifest=MANIFEST):
    """Compara os hashes de data/ com o manifesto versionado no Git. Diferença interrompe."""
    data_dir, manifest = Path(data_dir), Path(manifest)
    if not manifest.exists():
        raise FileNotFoundError(f"manifesto versionado ausente: {manifest}")
    expected = {}
    for line in manifest.read_text().splitlines():
        if line.strip():
            digest, _, rel = line.partition("  ")
            expected[rel] = digest
    actual = {}
    for p in sorted(data_dir.rglob("*")):
        if p.is_file():
            actual[str(p.relative_to(data_dir.parent))] = verify_v2.sha256(p)
    diff = sorted(set(expected) ^ set(actual)) + sorted(k for k in expected.keys() & actual.keys() if expected[k] != actual[k])
    if diff:
        raise SystemExit(f"data/ diverge do manifesto versionado ({len(diff)} itens): {diff[:5]}")
    return len(actual)


# ---------------------------------------------------------------- trajetória
def trajectory_check(inst, solution_text, trajectory, official_limit_s):
    """Verifica a trajetória reportada pelo solver antes de submeter ao CVRPLib.

    trajectory: lista de (t_s, rotas, distancia) em ordem de tempo, cada um um melhoramento.
    Exige: tempos não decrescentes e dentro do limite oficial; (rotas, distância) estritamente
    melhorando (lexicográfico); último ponto igual à solução final verificada.
    Devolve (ok, motivo, verificado) onde verificado = (rotas, distância) da verificação independente.
    """
    ok, k, d, why = verify_v2.check_text(inst, solution_text)
    if not ok:
        return False, f"solução inviável: {why}", None
    if not trajectory:
        return False, "trajetória vazia", (k, d)
    prev_t, prev_key = -1.0, None
    for i, point in enumerate(trajectory):
        t, rk, rd = point
        if not (isinstance(t, (int, float)) and math.isfinite(t)):
            return False, f"tempo inválido no ponto {i}", (k, d)
        if t < prev_t:
            return False, f"tempo decrescente no ponto {i}", (k, d)
        if t > official_limit_s:
            return False, f"ponto {i} em {t:.2f}s passa do limite oficial de {official_limit_s:.0f}s", (k, d)
        key = (rk, rd)
        if prev_key is not None and not key < prev_key:
            return False, f"trajetória não melhora no ponto {i}: {prev_key} -> {key}", (k, d)
        prev_t, prev_key = t, key
    if tuple(trajectory[-1][1:]) != (k, d):
        return False, f"último ponto {tuple(trajectory[-1][1:])} difere da verificação {(k, d)}", (k, d)
    return True, "consistente", (k, d)
