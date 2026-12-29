import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from harness import verify


ROOT = Path(__file__).resolve().parent.parent


class FastSolver(unittest.TestCase):
    def test_variant_compiles_and_returns_viable_solution(self):
        cxx = shutil.which("g++")
        if cxx is None:
            self.skipTest("g++ indisponivel")

        instance = ROOT / "research/cases/XTW-n837-s0-0.vrp"
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            binary = tmp / "sisr-fast"
            subprocess.run(
                [cxx, "-O3", "-march=native", "-std=c++17",
                 str(ROOT / "workspace/exp/sisr_fast.cpp"), "-o", str(binary)],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=120,
            )
            completed = subprocess.run(
                [str(binary), str(instance), "1", "1"],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=15,
            )

        inst = verify.read_instance(instance)
        routes = verify.parse_solutions(completed.stdout)
        feasible, _, distance, reason = verify.check(inst, routes)
        self.assertTrue(feasible, reason)
        self.assertGreater(distance, 0)


if __name__ == "__main__":
    unittest.main()
