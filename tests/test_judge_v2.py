"""Testes ponta a ponta do Juiz V2 (harness/judge_v2.py) e integração M5–M9 com lab2."""
import json
import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "harness"))
sys.path.insert(0, str(ROOT / "lab2"))

import env as lab2_env  # noqa: E402
import infra_v2  # noqa: E402
import judge_v2  # noqa: E402
import verify_v2  # noqa: E402

INST = """NAME : t1
COMMENT : test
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


def _make_manifest(data_dir, out_file):
    lines = []
    for p in sorted(data_dir.rglob("*")):
        if p.is_file():
            lines.append(f"{verify_v2.sha256(p)}  {p.relative_to(data_dir.parent)}")
    out_file.write_text("\n".join(lines) + "\n")


class TestJudgeV2(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="judge-v2-")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.state = self.root / "state"
        self.data = self.root / "data"
        (self.data / "xtw").mkdir(parents=True)
        (self.data / "xtw" / "T1.vrp").write_text(INST)
        (self.data / "xtw_bks_table.json").write_text(json.dumps({"T1": {"routes": 1, "distance": 20, "optimal": False}}))
        self.manifest = self.root / "MANIFEST.sha256"
        _make_manifest(self.data, self.manifest)
        self.budget_path = self.root / "shared_budget.json"
        self.lock_path = self.root / "shared_cores.lock"
        self.judge = judge_v2.JudgeV2(
            state=self.state,
            data=self.data,
            manifest=self.manifest,
            budget_path=self.budget_path,
            core_lock=self.lock_path,
            budget_core_h=1.0,
            cores=[0],
        )
        self.addCleanup(self.judge.stop_servers)

    def test_v2_does_not_import_v1_verify_or_allow_v1_source(self):
        self.assertNotIn("verify", judge_v2.__dict__)
        self.assertEqual(self.judge.champion(), "core/sisr_v2.cpp")
        with self.assertRaises(ValueError):
            self.judge.agent_bytes("core/sisr.cpp")
        self.assertTrue(len(self.judge.agent_bytes("core/sisr_v2.cpp")) > 0)

    def test_m5_manifest_verification_detects_tampering(self):
        self.assertEqual(self.judge.verify_data(), 2)
        (self.data / "xtw" / "T1.vrp").write_text(INST + "\n")
        with self.assertRaises(SystemExit):
            self.judge.verify_data()

    def test_m6_dual_sockets_channel_split(self):
        agent_sock, op_sock = self.judge.start_servers()
        self.assertEqual(stat.S_IMODE(agent_sock.stat().st_mode), 0o600)
        self.assertEqual(stat.S_IMODE(op_sock.stat().st_mode), 0o600)
        self.assertEqual(infra_v2.call(agent_sock, "ping"), "ok")
        self.assertEqual(infra_v2.call(agent_sock, "champion"), "core/sisr_v2.cpp")
        with self.assertRaises(RuntimeError) as cm:
            infra_v2.call(agent_sock, "set_budget_total", total_core_h=999)
        self.assertIn("só existe no canal do operador", str(cm.exception))
        with self.assertRaises(RuntimeError):
            infra_v2.call(agent_sock, "set_limits", max_time=99999)
        # operador consegue alterar limite e orçamento; protocolo não retrocede
        res = infra_v2.call(op_sock, "set_budget_total", total_core_h=2.0)
        self.assertEqual(res["total"], 7200.0)
        self.assertEqual(infra_v2.call(op_sock, "set_limits", max_time=120)["max_time"], 120.0)
        with self.assertRaises(RuntimeError):
            infra_v2.call(op_sock, "set_protocol", protocol="V1")

    def test_strict_verify_v2_and_m9_metadata_in_ledger(self):
        # submit válido e malformado via canal do agente
        (self.state / "workspace" / "ok.sol").write_text("Route #1: 1 2\nCost 10\n")
        (self.state / "workspace" / "bad.sol").write_text("Route #1: 1 x\nCost 10\n")
        r_ok = self.judge.submit("workspace/ok.sol", "T1", note="ok")
        self.assertTrue(r_ok["feasible"])
        self.assertEqual(r_ok["protocol"], "V2")
        self.assertEqual(r_ok["distance"], 10)
        self.assertTrue(r_ok["beats_public"])
        r_bad = self.judge.submit("workspace/bad.sol", "T1", note="bad")
        self.assertFalse(r_bad["feasible"])

        # run_job com sandbox simulado: verifica M7, M8 e M9 completo no ledger
        fake_bin = self.state / "results" / "bin" / "fake.py"
        fake_bin.parent.mkdir(parents=True, exist_ok=True)
        fake_bin.write_text("print('Route #1: 1 2')\n")
        with patch.object(self.judge, "build", return_value=(fake_bin, "a" * 64, ".py")), \
                patch.object(judge_v2.sandbox, "run", return_value=(0, "Route #1: 1 2\nCost 10\n", "")):
            res = self.judge.evaluate([{"instance": "T1", "time": 10, "seed": 7, "iters": 500}], source="workspace/s.py")
        self.assertTrue(res[0]["feasible"])
        self.assertEqual(self.judge.budget()["gasto_s"], 10.0)
        entries = list(self.judge.ledger.entries())
        last = entries[-1]
        self.assertEqual(last["protocol"], "V2")
        self.assertEqual(last["iter_limit"], 500)
        for field in infra_v2.REQUIRED_META:
            self.assertIn(field, last)
            if field != "iter_limit":
                self.assertIsNotNone(last[field])
        self.assertEqual(last["verifier_sha"], verify_v2.sha256(verify_v2.__file__))

    def test_m7_m8_shared_budget_and_core_lock_with_lab2(self):
        # juiz e lab2 apontando para o mesmo SharedBudget e CoreLease
        self.judge.budget_store.charge(100.0)
        with patch.dict(os.environ, {
            "LAB_SHARED_BUDGET": str(self.budget_path),
            "LAB_CORE_LOCK": str(self.lock_path),
        }), patch.object(lab2_env, "SECRET", self.state / "lab2_judge"):
            (self.state / "lab2_judge").mkdir(parents=True, exist_ok=True)
            self.assertEqual(lab2_env.spent(), 100.0)
            lab2_env.spend(25.0)
            self.assertEqual(self.judge.budget_store.spent(), 125.0)
            # CoreLease compartilhado bloqueia segundo detentor
            with infra_v2.CoreLease(self.lock_path):
                with self.assertRaises(TimeoutError):
                    with infra_v2.CoreLease(lab2_env.core_lock_path(), timeout=0.15):
                        pass

    def test_real_data_manifest_when_present(self):
        data_dir = ROOT / "data"
        if not data_dir.exists():
            self.skipTest("data/ ausente neste ambiente")
        n = infra_v2.data_manifest_check(data_dir, infra_v2.MANIFEST)
        self.assertGreater(n, 0)
