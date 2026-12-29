"""Testes da infraestrutura V2 (harness/infra_v2.py): M5 a M9, trajetória, canais e isolamento.

O teste de isolamento roda o bwrap real quando ele existe no PATH; sem bwrap ele é pulado com aviso.
"""
import json
import multiprocessing
import os
import shutil
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "harness"))
sys.path.insert(0, str(ROOT / "research"))
import infra_v2 as infra  # noqa: E402
import verify_v2  # noqa: E402

INST = """NAME : t
COMMENT : t
TYPE : CVRP
DIMENSION : 3
EDGE_WEIGHT_TYPE : EUC_2D
CAPACITY : 10
NODE_COORD_SECTION
1 0 0
2 3 4
3 0 1
DEMAND_SECTION
1 0
2 5
3 5
SERVICE_TIME_SECTION
1 0
2 0
3 0
TIME_WINDOW_SECTION
1 0 100000
2 0 100000
3 0 100000
DEPOT_SECTION
1
-1
EOF
"""
ROUTES_SOL = "Route #1: 1 2\nCost 0\n"


def _tmpdir():
    return Path(tempfile.mkdtemp(prefix="v2infra-"))


def _instance(d):
    p = d / "t.vrp"
    p.write_text(INST)
    return p


class TestChannels(unittest.TestCase):
    def test_agent_cannot_reach_operator_ops(self):
        for op in infra.OPERATOR_ONLY:
            with self.assertRaises(infra.ChannelError):
                infra.check_op(op, "agent")
            infra.check_op(op, "operator")

    def test_unknown_op_refused_on_both_channels(self):
        for ch in ("agent", "operator"):
            with self.assertRaises(infra.ChannelError):
                infra.check_op("drop_database", ch)

    def test_spend_ops_remain_available_to_agent(self):
        # autonomia dentro do orçamento: gastar não é privilégio de operador
        for op in ("evaluate", "compare", "submit_batch", "test_solver", "remote_submit", "probe"):
            infra.check_op(op, "agent")

    def test_socket_is_0600_and_umask_restored(self):
        d = _tmpdir()
        old = os.umask(0o022)
        try:
            srv = infra.open_socket_0600(d / "agent.sock", infra.make_handler("agent", {"ping": lambda: "pong"}))
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            try:
                self.assertEqual(stat.S_IMODE((d / "agent.sock").stat().st_mode), 0o600)
                self.assertEqual(infra.call(d / "agent.sock", "ping"), "pong")
                self.assertEqual(os.umask(0o022), 0o022)
            finally:
                srv.shutdown()
                srv.server_close()
        finally:
            os.umask(old)

    def test_channel_refusal_over_socket(self):
        d = _tmpdir()
        ops = {"ping": lambda: "pong", "set_limits": lambda **k: "mudou"}
        srv = infra.open_socket_0600(d / "agent.sock", infra.make_handler("agent", ops))
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            with self.assertRaises(RuntimeError) as cm:
                infra.call(d / "agent.sock", "set_limits", memory_gb=99)
            self.assertIn("só existe no canal do operador", str(cm.exception))
        finally:
            srv.shutdown()
            srv.server_close()


class TestCoreLease(unittest.TestCase):
    def test_second_holder_times_out(self):
        d = _tmpdir()
        lock = d / "cores.lock"
        with infra.CoreLease(lock):
            t0 = time.monotonic()
            with self.assertRaises(TimeoutError):
                with infra.CoreLease(lock, timeout=0.3):
                    pass
            self.assertGreaterEqual(time.monotonic() - t0, 0.25)
        with infra.CoreLease(lock, timeout=0.3):  # liberada ao sair
            pass


def _charge_many(path, total, n, q):
    b = infra.SharedBudget(path, total)
    ok = 0
    for _ in range(n):
        try:
            b.charge(1.0)
            ok += 1
        except ValueError:
            pass
    q.put(ok)


class TestSharedBudget(unittest.TestCase):
    def test_across_processes_never_exceeds_total(self):
        d = _tmpdir()
        path = d / "budget.json"
        q = multiprocessing.Queue()
        procs = [multiprocessing.Process(target=_charge_many, args=(path, 50.0, 40, q)) for _ in range(5)]
        for p in procs:
            p.start()
        for p in procs:
            p.join(60)
        total_ok = sum(q.get(timeout=5) for _ in procs)
        self.assertEqual(total_ok, 50)
        self.assertAlmostEqual(infra.SharedBudget(path, 50.0).spent(), 50.0)

    def test_rejects_invalid_and_non_debited_on_refusal(self):
        d = _tmpdir()
        b = infra.SharedBudget(d / "b.json", 10.0)
        for bad in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                b.charge(bad)
        b.charge(9.0)
        with self.assertRaises(ValueError):
            b.charge(2.0)
        self.assertAlmostEqual(b.spent(), 9.0)  # recusa não debita parcialmente

    def test_atomic_write_leaves_no_partial_file(self):
        d = _tmpdir()
        b = infra.SharedBudget(d / "b.json", 100.0)
        b.charge(1.5)
        self.assertEqual(json.loads((d / "b.json").read_text())["spent"], 1.5)
        self.assertFalse((d / "b.tmp").exists())


class TestMetadata(unittest.TestCase):
    def test_all_fields_present(self):
        d = _tmpdir()
        inst = _instance(d)
        binary = d / "solver"
        binary.write_bytes(b"\x7fELF-fake")
        meta = infra.run_metadata(binary, inst, seed=7, time_limit_s=10, iter_limit=None)
        for k in infra.REQUIRED_META:
            self.assertIn(k, meta)
        self.assertEqual(meta["seed"], 7)
        self.assertEqual(meta["instance"], "t")
        self.assertIsNone(meta["iter_limit"])
        self.assertTrue(meta["cpu_model"])
        self.assertEqual(meta["binary_sha"], verify_v2.sha256(binary))

    def test_missing_binary_is_error_not_partial_record(self):
        d = _tmpdir()
        with self.assertRaises(FileNotFoundError):
            infra.run_metadata(d / "nao_existe", _instance(d), seed=1, time_limit_s=1)


class TestManifest(unittest.TestCase):
    def test_match_and_divergence(self):
        d = _tmpdir()
        data = d / "data"
        (data / "xtw").mkdir(parents=True)
        (data / "xtw" / "a.vrp").write_text("x")
        man = d / "m.sha256"
        man.write_text(f"{verify_v2.sha256(data / 'xtw' / 'a.vrp')}  data/xtw/a.vrp\n")
        self.assertEqual(infra.data_manifest_check(data, man), 1)
        (data / "xtw" / "a.vrp").write_text("y")
        with self.assertRaises(SystemExit):
            infra.data_manifest_check(data, man)
        (data / "xtw" / "b.vrp").write_text("novo")
        with self.assertRaises(SystemExit):
            infra.data_manifest_check(data, man)

    def test_missing_manifest_refuses(self):
        d = _tmpdir()
        (d / "data").mkdir()
        with self.assertRaises(FileNotFoundError):
            infra.data_manifest_check(d / "data", d / "ausente.sha256")


class TestTrajectory(unittest.TestCase):
    def setUp(self):
        self.d = _tmpdir()
        self.inst = verify_v2.read_instance(_instance(self.d))
        self.k, self.dist = verify_v2.check(self.inst, [[1, 2]])[1:3]

    def test_consistent_trajectory_accepted(self):
        traj = [(0.5, 2, self.dist + 10), (1.0, self.k, self.dist)]
        ok, why, verified = infra.trajectory_check(self.inst, ROUTES_SOL, traj, 10)
        self.assertTrue(ok, why)
        self.assertEqual(verified, (self.k, self.dist))

    def test_point_past_official_limit_refused(self):
        traj = [(0.5, self.k, self.dist + 1), (11.0, self.k, self.dist)]
        ok, why, _ = infra.trajectory_check(self.inst, ROUTES_SOL, traj, 10)
        self.assertFalse(ok)
        self.assertIn("limite oficial", why)

    def test_non_monotone_and_decreasing_time_refused(self):
        bad_order = [(2.0, self.k, self.dist + 1), (1.0, self.k, self.dist)]
        self.assertFalse(infra.trajectory_check(self.inst, ROUTES_SOL, bad_order, 10)[0])
        not_improving = [(0.5, self.k, self.dist), (1.0, self.k, self.dist + 5)]
        ok, why, _ = infra.trajectory_check(self.inst, ROUTES_SOL, not_improving, 10)
        self.assertFalse(ok)
        self.assertIn("não melhora", why)

    def test_final_point_must_match_verifier(self):
        traj = [(0.5, self.k, self.dist + 3)]  # declarou custo diferente do verificado
        ok, why, _ = infra.trajectory_check(self.inst, ROUTES_SOL, traj, 10)
        self.assertFalse(ok)
        self.assertIn("difere da verificação", why)

    def test_infeasible_solution_refused(self):
        ok, why, _ = infra.trajectory_check(self.inst, "Route #1: 1 1\nCost 0\n", [(0.1, 1, 1)], 10)
        self.assertFalse(ok)
        self.assertIn("inviável", why)

    def test_malformed_route_line_is_infeasible_not_crash(self):
        ok, why, _ = infra.trajectory_check(self.inst, "Route #1 lixo\nCost 0\n", [(0.1, 1, 1)], 10)
        self.assertFalse(ok)


class TestRemoteUsesV2(unittest.TestCase):
    def test_remote_batch_binds_v2_verifier(self):
        import remote_batch  # noqa: WPS433 (import local do pacote de pesquisa)
        self.assertIs(remote_batch.verify_v2, verify_v2)
        self.assertFalse(hasattr(remote_batch, "verify"))

    def test_remote_verify_turns_malformed_output_into_infeasible(self):
        # check_text é o caminho usado pelo remoto: formato ruim não derruba o lote
        inst = verify_v2.read_instance(_instance(_tmpdir()))
        ok, _, _, why = verify_v2.check_text(inst, "Route #1 ruim\n")
        self.assertFalse(ok)


@unittest.skipUnless(shutil.which("bwrap") and Path("/usr/bin/python3").exists(), "bwrap ou /usr/bin/python3 ausente")
class TestIsolationRealBwrap(unittest.TestCase):
    """M6 no bwrap real: o REPL alcança só o socket do agente; ipc/ é somente leitura; ctl/ e data/ invisíveis."""

    PROBE = r"""
import json, os, socket, sys
res = {}
def can_connect(p):
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        s.connect(p); return True
    except OSError as e:
        return type(e).__name__
    finally:
        s.close()
res["agent_connect"] = can_connect("/work/ipc/agent.sock")
res["operator_connect"] = can_connect("/work/ctl/operator.sock")
try:
    open("/work/ipc/escrita.txt", "w").write("x"); res["write_ipc"] = "ok"
except OSError as e:
    res["write_ipc"] = e.errno
res["data_visible"] = os.path.exists("/work/data")
res["ctl_visible"] = os.path.exists("/work/ctl")
print(json.dumps(res))
"""

    def test_agent_socket_only(self):
        d = _tmpdir()
        ipc, ctl, work = d / "ipc", d / "ctl", d / "work"
        for p in (ipc, ctl, work):
            p.mkdir()
        probe = work / "probe.py"
        probe.write_text(self.PROBE)
        srv_agent = infra.open_socket_0600(ipc / "agent.sock", infra.make_handler("agent", {"ping": lambda: "pong"}))
        srv_op = infra.open_socket_0600(ctl / "operator.sock", infra.make_handler("operator", {"ping": lambda: "pong"}))
        threads = [threading.Thread(target=s.serve_forever, daemon=True) for s in (srv_agent, srv_op)]
        for t in threads:
            t.start()
        try:
            box = [
                "bwrap", "--unshare-all", "--clearenv", "--setenv", "PATH", "/usr/bin:/bin",
                "--ro-bind", "/usr", "/usr", "--symlink", "usr/bin", "/bin", "--symlink", "usr/lib", "/lib",
                "--symlink", "usr/lib64", "/lib64", "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp",
                "--ro-bind", str(work), "/work/work", "--ro-bind", str(ipc), "/work/ipc",
                "--die-with-parent", "--new-session",
                "/usr/bin/python3", "/work/work/probe.py",
            ]
            out = subprocess.run(box, capture_output=True, text=True, timeout=60)
            self.assertEqual(out.returncode, 0, out.stderr[-800:])
            res = json.loads(out.stdout.strip().splitlines()[-1])
            self.assertIs(res["agent_connect"], True, res)            # o agente fala com o próprio canal
            self.assertIsNot(res["operator_connect"], True, res)      # o canal do operador não é alcançável
            self.assertEqual(res["write_ipc"], 30, res)               # EROFS: ipc/ é somente leitura
            self.assertFalse(res["data_visible"], res)
            self.assertFalse(res["ctl_visible"], res)
        finally:
            for s in (srv_agent, srv_op):
                s.shutdown()
                s.server_close()


if __name__ == "__main__":
    unittest.main()
