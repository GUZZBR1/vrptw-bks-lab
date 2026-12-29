"""Equivalência e regressão V1 x V2 (docs/PROTOCOLO_V2.md). Offline; compila os solvers em um diretório temporário.

- Solver: distâncias idênticas à V1 em todas as instâncias rastreadas (a matriz de 16 bits é a mesma).
- Overflow: V2 imprime o custo exato; a V1 imprime o custo truncado (defeito D1, documentado aqui).
- M2: com --iters, a saída é reprodutível byte a byte.
- Verificador: V2 concorda com a V1 em todas as soluções rastreadas; difere só nos casos de defeito.
- dec: o caminho decomposto também fica exato em overflow.
"""
import glob
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "harness"))
import verify  # noqa: E402
import verify_v2  # noqa: E402

BIN = Path(tempfile.mkdtemp(prefix="v2bin-"))
CASES = sorted(glob.glob(str(ROOT / "research/cases/*.vrp")))

VRP = """NAME : {name}
TYPE : VRPTW
DIMENSION : {dim}
VEHICLES : 2
CAPACITY : 100
EDGE_WEIGHT_TYPE : EUC_2D
NODE_COORD_SECTION
{coords}
DEMAND_SECTION
{demands}
DEPOT_SECTION
1
-1
TIME_WINDOW_SECTION
{tws}
SERVICE_TIME_SECTION
{svc}
"""


def make_vrp(path, coords, tw=None):
    dim = len(coords)
    tw = tw or [(0, 10_000_000)] * dim
    path.write_text(VRP.format(
        name=path.stem, dim=dim,
        coords="\n".join(f"{i + 1} {x} {y}" for i, (x, y) in enumerate(coords)),
        demands="\n".join(f"{i + 1} {0 if i == 0 else 1}" for i in range(dim)),
        tws="\n".join(f"{i + 1} {a} {b}" for i, (a, b) in enumerate(tw)),
        svc="\n".join(f"{i + 1} 0" for i in range(dim))))
    return path


def run(binary, *args):
    return subprocess.run([str(BIN / binary), *map(str, args)], capture_output=True, text=True, timeout=120)


def printed_cost(stdout):
    return int(re.search(r"^Cost (\d+)", stdout, re.M).group(1))


class SolverV2(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        subprocess.run([str(ROOT / "tests/solver/build.sh"), str(BIN)], check=True, timeout=600)
        cls.work = Path(tempfile.mkdtemp(prefix="v2case-"))
        cls.far = make_vrp(cls.work / "far.vrp", [(0, 0), (100000, 0), (0, 1)])

    def test_distance_hash_equal_on_all_fitting_cases(self):
        self.assertTrue(CASES)
        for f in CASES:
            a = run("hash_v1", f).stdout.split()
            b = run("hash_v2", f).stdout.split()
            self.assertEqual(a, b, Path(f).name)

    def test_overflow_v2_exact_v1_truncated(self):
        exact = verify.dist((0, 0), (100000, 0)) + verify.dist((100000, 0), (0, 1)) + verify.dist((0, 1), (0, 0))
        v2 = run("sisr_v2", self.far, 1, 1)
        self.assertEqual(printed_cost(v2.stdout), exact)
        self.assertIn("cálculo exato", v2.stderr)
        v1 = run("sisr_v1", self.far, 1, 1)
        self.assertNotEqual(printed_cost(v1.stdout), exact, "V1 deveria reproduzir o defeito D1")

    def test_dec_overflow_exact(self):
        exact = verify.dist((0, 0), (100000, 0)) + verify.dist((100000, 0), (0, 1)) + verify.dist((0, 1), (0, 0))
        out = run("dec_v2", self.far, 2, 1)
        ok, k, d, why = verify.check(verify.read_instance(self.far), verify.parse_solutions(out.stdout))
        self.assertTrue(ok, why)
        self.assertEqual(printed_cost(out.stdout), d)
        self.assertEqual(d, exact)

    def test_iters_mode_is_reproducible(self):
        case = CASES[0]
        a = run("sisr_v2", case, 600, 5, "--iters", 20000).stdout
        b = run("sisr_v2", case, 600, 5, "--iters", 20000).stdout
        c = run("sisr_v2", case, 600, 6, "--iters", 20000).stdout
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)
        ok, _, _, why = verify.check(verify.read_instance(case), verify.parse_solutions(a))
        self.assertTrue(ok, why)

    def test_time_mode_still_feasible(self):
        case = CASES[0]
        out = run("sisr_v2", case, 2, 3).stdout
        ok, _, d, why = verify.check(verify.read_instance(case), verify.parse_solutions(out))
        self.assertTrue(ok, why)
        self.assertEqual(printed_cost(out), d)


class VerifierV2(unittest.TestCase):
    def test_equal_to_v1_on_tracked_solutions(self):
        for f in CASES:
            inst = verify.read_instance(f)
            inst2 = verify_v2.read_instance(f)
            self.assertEqual(inst, inst2, Path(f).name)
            sol_path = Path(f).with_suffix(".old.sol")
            if not sol_path.exists():
                continue
            text = sol_path.read_text()
            self.assertEqual(verify.parse_solutions(text), verify_v2.parse_solutions(text))
            self.assertEqual(verify.check(inst, verify.parse_solutions(text)),
                             verify_v2.check_text(inst2, text))

    def test_duplicate_node_rejected_v2_accepted_v1(self):
        work = Path(tempfile.mkdtemp())
        f = make_vrp(work / "d.vrp", [(0, 0), (10, 0), (0, 10)])
        f.write_text(f.read_text().replace("2 10 0\n", "2 10 0\n2 5 5\n"))
        self.assertEqual(list(verify.read_instance(f)["xy"][1]), [5, 5])  # V1: último vence, sem erro
        with self.assertRaises(ValueError):
            verify_v2.read_instance(f)

    def test_malformed_route_v2_rejected_v1_dropped(self):
        text = "Route #1: 1\nRoute #2: 2 -1\nCost 0\n"
        self.assertEqual(verify.parse_solutions(text), [[1]])  # V1: descarta em silêncio
        with self.assertRaises(ValueError):
            verify_v2.parse_solutions(text)
        work = Path(tempfile.mkdtemp())
        inst = verify_v2.read_instance(make_vrp(work / "t.vrp", [(0, 0), (10, 0), (0, 10)]))
        ok, _, _, why = verify_v2.check_text(inst, text)
        self.assertFalse(ok)
        self.assertIn("linha de rota inválida", why)

    def test_hand_computed_cases(self):
        work = Path(tempfile.mkdtemp())
        base = [(0, 0), (10, 0)]
        ok = make_vrp(work / "a.vrp", base, tw=[(0, 100), (30, 40)])
        self.assertEqual(verify_v2.check(verify_v2.read_instance(ok), [[1]])[:3], (True, 1, 20))
        late = make_vrp(work / "b.vrp", base, tw=[(0, 100), (0, 9)])
        self.assertFalse(verify_v2.check(verify_v2.read_instance(late), [[1]])[0])
        horizon = make_vrp(work / "c.vrp", base, tw=[(0, 39), (30, 40)])
        self.assertFalse(verify_v2.check(verify_v2.read_instance(horizon), [[1]])[0])
        self.assertFalse(verify_v2.check(verify_v2.read_instance(ok), [])[0])


class Python311(unittest.TestCase):
    def test_v2_python_files_compile(self):
        for rel in ("harness/agent_v2.py", "harness/verify_v2.py"):
            src = (ROOT / rel).read_bytes()
            compile(src, rel, "exec", dont_inherit=True)  # levanta SyntaxError se não compilar


if __name__ == "__main__":
    unittest.main()
