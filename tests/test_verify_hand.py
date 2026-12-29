"""Casos de verificação calculados à mão (docs/ANALISE_V1.md §1). Só acrescentam cobertura: não alteram o verificador."""
import tempfile
import unittest
from pathlib import Path

from harness import verify

TEMPLATE = """NAME : t
TYPE : VRPTW
DIMENSION : 2
VEHICLES : 1
CAPACITY : 10
EDGE_WEIGHT_TYPE : EUC_2D
NODE_COORD_SECTION
1 0 0
2 10 0
DEMAND_SECTION
1 0
2 1
DEPOT_SECTION
1
-1
TIME_WINDOW_SECTION
1 0 {depot_due}
2 {c_open} {c_due}
SERVICE_TIME_SECTION
1 0
2 0
"""


def instance(depot_due=100, c_open=30, c_due=40):
    path = Path(tempfile.mkdtemp()) / "t.vrp"
    path.write_text(TEMPLATE.format(depot_due=depot_due, c_open=c_open, c_due=c_due))
    return verify.read_instance(path)


class HandComputed(unittest.TestCase):
    def test_wait_for_window_then_return(self):
        # chega em 10, espera até 30, volta em 40 <= 100; distância 10 + 10
        self.assertEqual(verify.check(instance(), [[1]]), (True, 1, 20, "ok"))

    def test_late_arrival_rejected(self):
        self.assertFalse(verify.check(instance(c_open=0, c_due=9), [[1]])[0])

    def test_return_after_depot_horizon_rejected(self):
        # volta em 40 > horizonte 39
        self.assertFalse(verify.check(instance(depot_due=39), [[1]])[0])

    def test_missing_customer_rejected(self):
        self.assertFalse(verify.check(instance(), [])[0])


if __name__ == "__main__":
    unittest.main()
